"""Generate a balanced 2 x 2 design and a single-module overlay at the pinned upstream commit."""
from pathlib import Path
import csv,random,sys,hashlib,difflib
d=Path(__file__).resolve().parent
def read(name):
    with (d/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def generate():
    cases=[r for r in read('inputs.csv') if r['group']!='ICN']
    assert len(cases)==74
    blocks=[(r,s) for r in cases for s in range(1,4)]
    random.Random(23122026).shuffle(blocks)
    for i,key in enumerate(['parallel_m18_n30_set1_seed1001','opposed_m18_n50_set1_seed2006','parallel_m18_n150_set2_seed1032','sim38_n150_set1_seed4013']):
        j=next(j for j,(r,s) in enumerate(blocks) if r['id']==key and s==1)
        blocks[i],blocks[j]=blocks[j],blocks[i]
    plan=[]
    for i,(r,s) in enumerate(blocks):
        for pos,k in enumerate([0,1,3,2]):
            a=(i+k)%4
            plan.append(dict(job=len(plan)+1,block=i+1,position=pos+1,arm='C'+str(a),fast=a%2,lp=a//2,id=r['id'],seed=s,n=r['n'],group=r['group'],apron=r['apron'],sha256=r['sha256'],threads=1,seconds=60))
    assert len(set((r['arm'],r['id'],r['seed']) for r in plan))==888
    with (d/'plan.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=plan[0]);w.writeheader();w.writerows(plan)
def overlay(repo):
    src=Path(repo)/'src/agap_sat/metric_rlt.py'
    assert hashlib.sha256(src.read_bytes()).hexdigest()=='a53c1385b40ba255aeb0cdc1c7aab3b8019736d767dc133d422148dd43ad6365'
    orig=src.read_text()
    text=orig.replace('def _solve_structured_k21(', 'C_RECORD = {}\n\ndef _solve_structured_k21(')
    start=text.index('        # PHASE 2: Fast Multi-Start')
    end=text.index('        # Compact 1D contact-only',start)
    a=text.index('    if m1.Status == GRB.OPTIMAL:',text.index('    padberg_cuts_list:'))
    text=text[:a]+'''    import os
    arm = os.environ['C_ARM']
    assert arm in ('C0','C1','C2','C3') and not C_RECORD
    assert threads==1 and keep_full_y and not any((use_probing,use_padberg,use_apron_rlt,use_clique_cuts_sep))
    assert contact_mode=='auto' and use_rc_apron
    use_lp = arm in ('C2','C3')
    use_fast = arm in ('C1','C3')
    C_RECORD.update(arm=arm, root_status=m1.Status, root_n=m1.NumVars, root_rows=m1.NumConstrs,
             root_lp=float(m1.ObjVal) if m1.Status==GRB.OPTIMAL else None,
             root_method=m1.Params.Method, root_s=root_lp_time, lp_used=False,
             polish=False, lp_fractional=None, fast=use_fast, seed=seed,
             clique_rlt=use_clique_rlt, focus=mip_focus, timeout=timeout)
    def capture(key,x,cost):
        C_RECORD[key]=dict(x)
        C_RECORD[key+'_cost']=int(cost)
    def initial_candidates(r_values):
        nonlocal best_ub, best_assign, heuristic_method, time_to_best
        h0=perf_counter()
        kh=karsu_upper_bound(instance)
        assert kh is not None
        capture('k_raw',kh.assignments,kh.objective.total)
        C_RECORD['k_base_s']=perf_counter()-h0
        C_RECORD['k_method']=kh.method
        best_ub,best_assign=kh.objective.total,dict(kh.assignments)
        heuristic_method=kh.method
        if use_fast:
            best_ub,best_assign=_fast_local_search(instance,best_assign,
                max_time=min(0.45,max(0.08,(hard_deadline-perf_counter())*0.02)))
            heuristic_method+='+fast-ls'
        time_to_best=perf_counter()-started
        capture('k',best_assign,best_ub)
        C_RECORD.update(k_s=perf_counter()-h0, source='K',tie=False)
        if use_lp and r_values is not None:
            t_lp=perf_counter()
            C_RECORD['lp_used']=True
            frac=any(1e-5<v<1-1e-5 for v in r_values.values())
            C_RECORD['lp_fractional']=frac
            r_int=(_nearest_feasible_r(instance,r_values,tlimits,env) if frac else
                   {fid:int(round(v)) for fid,v in r_values.items()})
            y=_greedy_contact_from_r(instance,r_int)
            val=ev.evaluate(y).total
            capture('lp_raw',y,val)
            C_RECORD['lp_base_s']=perf_counter()-t_lp
            if use_fast:
                val,y=_fast_local_search(instance,y,
                    max_time=min(0.65,max(0.1,(hard_deadline-perf_counter())*0.03)))
            capture('lp',y,val)
            C_RECORD.update(lp_s=perf_counter()-t_lp,tie=bool(val==best_ub))
            if val<=best_ub:
                best_assign,best_ub=y,val
                C_RECORD['source']='LP'
                heuristic_method='lp-apron'+('+fast-ls' if use_fast else '')
                time_to_best=perf_counter()-started
        capture('initial',best_assign,best_ub)
        C_RECORD.update(init_s=perf_counter()-h0,selected_at=perf_counter()-started)
''' +text[a:start]+'''        # Both factors end at the point of selection, before common refinement.
        h_started=perf_counter()
        r_vals={fid:float(x1[fid,remote].X) for fid in fids}
        initial_candidates(r_vals)
''' +text[end:]
    a=text.index('    else:\n        r_vals = {fid: 0.0 for fid in fids}',text.index('        # Compact 1D contact-only'))
    b=text.index('    # PHASE 3:',a)
    text=text[:a]+'''    else:
        r_vals={fid:0.0 for fid in fids}
        initial_candidates(None)
        heuristic_time=C_RECORD['init_s']
        capture('refined',best_assign,best_ub)
        C_RECORD['refined_at']=perf_counter()-started
''' +text[b:]
    text=text.replace('            p_ub, p_assign = _polish_contact_assignment(', "            C_RECORD['polish']=True\n            p_ub, p_assign = _polish_contact_assignment(",1)
    text=text.replace('        heuristic_time = perf_counter() - h_started',"""        heuristic_time = perf_counter() - h_started
        capture('refined',best_assign,best_ub)
        C_RECORD['refined_at']=perf_counter()-started""",1)
    text=text.replace('    def run_mip_with_callback(model_mip, x_map, apron_set):',"""    def run_mip_with_callback(model_mip, x_map, apron_set):
        capture('premip',best_assign,best_ub)
        C_RECORD['premip_at']=perf_counter()-started""",1)
    compile(text,'overlay','exec')
    (d/'overlay.py').write_text(text)
    (d/'initialization.patch').write_text(''.join(difflib.unified_diff(orig.splitlines(True),text.splitlines(True),'a/src/agap_sat/metric_rlt.py','b/src/agap_sat/metric_rlt.py')))
if __name__=='__main__':
    generate()
    overlay(sys.argv[1])
