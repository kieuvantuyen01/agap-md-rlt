"""Paired schedule-level estimates. Standard library, no solver."""
from pathlib import Path
import csv, random, sys
from collections import defaultdict,Counter
from statistics import mean,median
d=Path(__file__).resolve().parent
FC,MD='FC-Control','MD-Base'
def read(n):
    with (d/(n+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(n,rows):
    with (d/(n+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def group(rows,k):
    g=defaultdict(list)
    for r in rows:g[r[k]].append(r)
    return g
def avg(t,k):return mean(float(r[k]) for r in t)
def median_of(t,k):return median(float(r[k]) for r in t)
def subsets(t):
    yield 'All',t
    for g in ['Parallel, zero','Parallel, positive','Opposed, zero','Opposed, positive']:
        yield g,[r for r in t if r['stratum']==g]
    yield 'Without Sim38-150',[r for r in t if not (r['dataset']=='Sim38' and str(r['n'])=='150')]
    for g in ['K21','Extra8','Sim38','Sim38-150']:
        yield g,[r for r in t if (r['dataset'].startswith(g) or (g=='Sim38-150' and r['dataset']=='Sim38' and str(r['n'])=='150'))]
def spec(r):
    st={'parallel-arm':'Parallel','opposed-arm':'Opposed'}[r['layout']]+(', positive' if int(r['apron']) else ', zero')
    return dict(id=r['id'],dataset=r['dataset'],n=r['n'],apron=r['apron'],stratum=st)
def arms(t):
    assert len(t)==2
    f,m=sorted(t,key=lambda x:x['method'])
    assert (f['method'],m['method'])==(FC,MD) and f['id']==m['id'] and f['seed']==m['seed']
    return f,m
def bootstrap(t,k):
    rng=random.Random(23122026)
    x=[r[k] for r in t]
    z=sorted(sum(rng.choices(x,k=len(x)))/len(x) for _ in range(10000))
    return z[249],z[9749]
def run():
    assert __debug__
    p=read('plan')
    assert len(p)==len({(x['phase'],x['id'],x['seed'],x['method']) for x in p})==592
    lp=read('LP')
    assert len(lp)==148 and all(r['optimal']=='1' and r['status']=='2' for r in lp)
    ref=read('old_vs_new')
    prior={r['instance_checksum']:r for r in read('reference')}
    sha={r['id']:r['sha256'] for r in p}
    saved={(x['id'],x['method']):x for x in ref}
    assert len(saved)==112 and len(prior)==56 and len(sha)==74
    for r in lp:
        if sha[r['id']] in prior:
            v=prior[sha[r['id']]]['lp_fc_base' if r['method']==FC else 'lp_m1_base']
            assert round(float(r['lp_obj']),4)==float(v)==float(saved[r['id'],r['method']]['prior'])
    assert len(ref)==112 and all(x['passed']=='1' for x in ref)
    a=[]
    for i,t in group(lp,'id').items():
        f,m=arms(t)
        x=spec(f)
        for k in ['variables','rows','nonzeros','build_s','solve_wall_s','lp_obj']:
            x['fc_'+k],x['md_'+k]=float(f[k]),float(m[k])
        diff=x['md_lp_obj']-x['fc_lp_obj']
        x.update(delta=diff,lift=100*diff/x['fc_lp_obj'],higher=int(diff>.001),lower=int(diff<-.001))
        a.append(x)
    assert len(a)==74
    save('lp_pairs',a)
    tab=[]
    for g,t in subsets(a):
        r=dict(group=g,N=len(t),higher=sum(x['higher'] for x in t),lower=sum(x['lower'] for x in t),median_lift=median_of(t,'lift'),mean_lift=avg(t,'lift'))
        for k in ['variables','rows','nonzeros','build_s','solve_wall_s']:
            for j in ['fc_','md_']:r[j+k]=median_of(t,j+k)
        tab.append(r)
        print(g,len(t),r['higher'],r['lower'],round(r['median_lift'],4),*[round(x,4) for x in list(r.values())[6:]])
    save('lp_summary',tab)
    if '--lp' in sys.argv:return
    b=[];c=[];by_id={x['id']:x for x in a}
    runs=read('MIP')
    for w in read('warnings'):
        if 'exceeds tolerance' in w['message']:
            matching=[r for r in runs if r['id']==w['id'] and r['method']==w['method']]
            assert len(matching)==3 and all(x['UB']==x['LB']==w['UB'] for x in matching)
    assert len(runs)==444 and all(x['late']=='False' and float(x['return_s'])<=60 for x in runs)
    assert {(x['pair'],x['method'],x['id'],x['seed'],x['order']) for x in lp+runs}=={(x['pair'],x['method'],x['id'],x['seed'],x['order']) for x in p}
    def effect(f,m,u):
        a,b=float(f['gap']),float(m['gap'])
        lf,lm=float(f['LB']),float(m['LB'])
        uf,um=float(f['UB']),float(m['UB'])
        assert abs(a-100*(1-lf/uf))<1e-8 and abs(b-100*(1-lm/um))<1e-8
        q=100*(lm-lf)/u
        return dict(fc_gap=a,md_gap=b,change=a-b,bound=q,plan=a-b-q,saving=100*(1-um/uf))
    for pair,t in group(runs,'pair').items():
        f,m=arms(t)
        assert all(f[k]==m[k] for k in ['init_hash','L0','U0','pre_solve_s'])
        x=spec(f);x.update(pair=pair,seed=f['seed'],first='FC' if f['order']=='1' else 'MD',U0=f['U0'])
        x.update(effect(f,m,int(f['U0'])))
        for j,r in [('fc',f),('md',m)]:
            assert int(r['LB'])<=int(r['UB'])<=int(r['U0']) and int(r['LB'])>=int(r['L0'])
            x[j+'_proof']=int(r['proof']=='True')
            x[j+'_improved']=int(int(r['UB'])<int(r['U0']))
            x[j+'_raised']=int(int(r['LB'])>int(r['L0']))
        b.append(x)
    save('mip_pairs',b)
    for i,t in group(b,'id').items():
        assert len(t)==3 and set(x['seed'] for x in t)=={'1','2','3'}
        r={k:t[0][k] for k in ('id','dataset','n','apron','stratum')}
        for k in ['fc_gap','md_gap','change','bound','plan','saving']:r[k]=avg(t,k)
        for j in ['fc','md']:
            for k in ['proof','improved','raised']:r[j+'_'+k]=sum(x[j+'_'+k] for x in t)
        c.append(r)
    assert len(c)==74 and {x['id'] for x in c}==set(by_id)
    save('mip_schedules',c)
    tab=[]
    for g,t in subsets(c):
        r=dict(group=g,N=len(t))
        for k in ['fc_gap','md_gap','change','bound','plan','saving']:r[k]=avg(t,k)
        r.update(median_saving=median_of(t,'saving'),gap_won=sum(x['change']>1e-9 for x in t),gap_lost=sum(x['change']< -1e-9 for x in t),cost_won=sum(x['saving']>1e-9 for x in t),cost_lost=sum(x['saving']< -1e-9 for x in t))
        for j in ['fc','md']:
            r[j+'_all']=sum(x[j+'_proof']==3 for x in t)
            for k in ['proof','improved','raised']:r[j+'_'+k]=sum(x[j+'_'+k] for x in t)
        r['low'],r['high']=bootstrap(t,'change')
        tab.append(r)
        print(g,*[round(v,4) for v in list(r.values())[1:]])
    save('mip_summary',tab)
    z=read('checkpoints');assert len(z)==2664
    base={r['pair']:int(r['U0']) for r in b}
    marks=[]
    for m,t in group(z,'mark').items():
        assert len(t)==444
        a=[]
        for pair,y in group(t,'pair').items():
            f,h=arms(y)
            if not f['UB'] or not h['UB']:continue
            a.append(dict(id=f['id'],**effect(f,h,base[pair])))
        by=group(a,'id')
        row=dict(mark=m,pairs=len(a),schedules=len(by))
        for k in ['fc_gap','md_gap','change','bound','plan','saving']:
            row[k]=mean(avg(t,k) for t in by.values())
            if m=='end':assert abs(row[k]-tab[0][k])<1e-8
        marks.append(row)
    assert [x['mark'] for x in marks]==['5','10','20','30','45','end']
    save('trajectory',marks)
if __name__=='__main__':run()
