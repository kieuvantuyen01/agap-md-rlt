"""Isolated subprocess for one preassigned pair. Run via batch.py on C4 only."""
import os,sys,json,math,time,hashlib,resource
from pathlib import Path
from time import perf_counter as now
assert __debug__ and os.environ['PYTHONHASHSEED']=='0'
assert '8581C' in Path('/proc/cpuinfo').read_text()
from agap_sat.instance import load_instance
from agap_sat.bounds import compute_bound_report,compute_karsu_terminal_remote_optima
from agap_sat.heuristics import karsu_upper_bound,_is_feasible,_terminal_remote_counts
from agap_sat.model import MaxSATModel
from models import gp,GRB,base,passenger_flow,corridor
def sha(b): return hashlib.sha256(b).hexdigest()
def dump(p,v):
    f=p.with_suffix('.tmp')
    f.write_text(json.dumps(v,sort_keys=True,allow_nan=False))
    f.replace(p)
def number(z):
    return float(z) if math.isfinite(z) and abs(z)<1e30 else None
def check(x):
    assert _is_feasible(inst,x) and _terminal_remote_counts(inst,x)==limits
    return ev.evaluate(x).total
def pct(u,l):return 100*(u-l)/u
def solve(j):
    start=now()
    def clock():return pre+now()-start
    ans=dict(job=j,pre_solve_s=pre,limits=limits,init_hash=shared.get('init_hash'),U0=U0,L0=L0)
    events=[]; cb_errors=[]; root=[]; messages=[]
    left=54-pre
    margin=min(2.,.05*max(left,0.))
    deadline=start+left-margin
    if mip:
        events.append([pre,L0,U0])
        ans.update(margin=margin,budget_for_build_solve=left-margin)
    def cb(m,where):
        try:
            ts=clock()
            if now()>=deadline:
                m.terminate()
                return
            if where==GRB.Callback.MIP:
                l=number(m.cbGet(GRB.Callback.MIP_OBJBND))
                u=number(m.cbGet(GRB.Callback.MIP_OBJBST))
                lnew=max(events[-1][1],math.ceil(l-1e-5)) if l is not None else events[-1][1]
                unew=min(events[-1][2],round(u)) if u is not None else events[-1][2]
                if (lnew,unew)!=tuple(events[-1][1:]):
                    events.append([ts,lnew,unew])
            elif where==GRB.Callback.MIPNODE and not root:
                if m.cbGet(GRB.Callback.MIPNODE_NODCNT)<.5:
                    root.append([ts,number(m.cbGet(GRB.Callback.MIPNODE_OBJBND))])
            elif where==GRB.Callback.MESSAGE:
                msg=m.cbGet(GRB.Callback.MSG_STRING).strip()
                if any(t in msg.lower() for t in ('mip start','root relaxation','warning:')):
                    messages.append([ts,msg[:250]])
        except Exception as e:
            cb_errors.append(repr(e));m.terminate()
    with gp.Env(empty=True) as env:
        env.setParam('OutputFlag',0)
        env.start()
        with gp.Model(env=env) as model:
            params={'Threads':1,'Seed':int(j['seed']),'Method':-1,'MIPFocus':0,
                    'MIPGap':0.,'MIPGapAbs':0.,'LogToConsole':0,'OutputFlag':int(mip)}
            for k,v in params.items():model.setParam(k,v)
            tb=now()
            x,signature=base(model,inst,limits,mip)
            if j['method']=='FC-Control':obj,ys=passenger_flow(model,inst,x)
            else:obj,ys=corridor(model,inst,x,limits)
            if mip:
                model.addConstr(obj>=L0)
                for (i,k),v in x.items():v.Start=float(x0[i]==k)
            model.setObjective(obj,GRB.MINIMIZE)
            model.update()
            ans.update(build_s=now()-tb,params=params,base_signature=signature,products=ys,
                       variables=model.NumVars,rows=model.NumConstrs,nonzeros=model.NumNZs,
                       binary=model.NumBinVars,fingerprint=model.Fingerprint)
            assert model.NumBinVars==(len(x) if mip else 0)
            allowed=deadline-now() if mip else 600.
            ans.update(solve_start=clock(),solver_limit=allowed)
            chosen=x0
            if allowed>0:
                model.Params.TimeLimit=allowed
                t=now()
                if mip:model.optimize(cb)
                else:model.optimize()
                duration=now()-t
                assert not cb_errors,cb_errors
                status=model.Status
                assert status in (GRB.OPTIMAL,GRB.TIME_LIMIT,GRB.INTERRUPTED),status
                raw=number(model.ObjBound)
                val=number(model.ObjVal) if model.SolCount else None
                ans.update(solve_wall_s=duration,runtime=model.Runtime,status=status,
                           iterations=model.IterCount,barrier_iters=model.BarIterCount,
                           nodes=model.NodeCount,raw_bound=raw,raw_obj=val,
                           violation=model.ConstrVio if val is not None else None,
                           root=root,messages=messages)
                if mip:
                    if val is not None:
                        xm={i:k for (i,k),v in x.items() if v.X>.5}
                        cost=check(xm)
                        # A time-limited feasible flow can be more expensive than its decoded plan.
                        assert cost<=val+1e-3,(cost,val)
                        if cost<U0:chosen=xm
                    U=check(chosen)
                    L=max(L0,math.ceil(raw-1e-5) if raw is not None else L0,events[-1][1])
                    assert L<=U<=events[-1][2] and all(q[1]<=q[2] for q in events),(L,U,events[-1])
                    if status==GRB.OPTIMAL:assert U==L
                else:
                    ans['lp_obj']=val if status==GRB.OPTIMAL else None
                    ans['lp_optimal']=status==GRB.OPTIMAL
            else:
                ans.update(status='BUDGET_USED',solve_wall_s=0,runtime=0,nodes=0,raw_bound=None,raw_obj=None)
                U,L=U0,L0
            if mip:
                events.append([clock(),L,U])
                ans.update(assignments=chosen,LB=L,UB=U,proof=(U==L),gap=pct(U,L),events=events)
    ans.update(arm_s=now()-start,total_s=clock(),maxrss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return ans
if __name__=='__main__':
    jobs=json.loads(sys.argv[1]);launched=float(sys.argv[2]);out=Path(sys.argv[3])
    first=jobs[0];mip=first['phase']=='B'
    file=Path('../factorial_20261221/inputs')/(first['id']+'.json')
    assert sha(file.read_bytes())==first['sha256']
    a=now()
    inst=load_instance(file);ev=MaxSATModel(inst)
    limits=compute_karsu_terminal_remote_optima(inst)
    assert sum(limits.values())==inst.remote_limit
    shared=dict(id=first['id'],pair=first['pair'],seed=first['seed'],sha256=first['sha256'],
                limits=limits,load_quota_s=now()-a,startup_s=a-launched)
    U0=L0=x0=None
    if mip:
        t=now();bounds=compute_bound_report(inst);L0=bounds.walking_lb
        shared.update(bound_s=now()-t,bounds=bounds.to_dict())
        t=now();h=karsu_upper_bound(inst);assert h
        x0=h.assignments;U0=check(x0)
        assert U0==h.objective.total and 0<=L0<=U0
        shared.update(initial=x0,U0=U0,L0=L0,init_s=now()-t,method=h.method,
                      init_hash=sha(json.dumps(x0,sort_keys=True,separators=(',',':')).encode()))
    dump(out/'shared.json',shared)
    pre=now()-launched
    for job in jobs:
        t=now()
        result=solve(job)
        dest=out/(job['order']+'.json')
        dump(dest,result)
        elapsed=pre+now()-t
        result.update(return_s=elapsed,late=bool(mip and elapsed>60))
        dump(dest,result)
        print(job['pair'],job['method'],result['status'],round(elapsed,3),result.get('gap',result.get('lp_obj')),flush=True)
