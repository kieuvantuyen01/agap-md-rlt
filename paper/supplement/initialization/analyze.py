"""Rebuild Experiment C tables with the Python standard library. Requires no optimizer."""
from pathlib import Path
import csv,random,statistics as st,sys
from collections import Counter,defaultdict
d=Path(__file__).resolve().parent
arms=['C0','C1','C2','C3']
def read(f):
    with (d/(f+'.csv')).open(encoding='utf-8-sig') as a:return list(csv.DictReader(a))
def save(f,r):
    with (d/(f+'.csv')).open('w',newline='',encoding='utf-8-sig') as a:
        w=csv.DictWriter(a,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
def group(t,key):
    g=defaultdict(list)
    for r in t:g[r[key]].append(r)
    return g
def avg(t,k):return st.mean(float(r[k]) for r in t)
def stats(x):
    g=random.Random(23122026)
    b=sorted(sum(g.choices(x,k=len(x)))/len(x) for _ in range(10000))
    return dict(mean=st.mean(x),median=st.median(x),low=b[249],high=b[9749],positive=sum(v>1e-9 for v in x),negative=sum(v< -1e-9 for v in x))
def subsets(t):
    yield 'All',t
    for n in [30,50,100,150]:
        x=[r for r in t if int(r['n'])==n]
        if x:yield 'n'+str(n),x
    for k in [False,True]:
        x=[r for r in t if (int(r['apron'])>0)==k]
        if x:yield 'positive' if k else 'zero',x
def run():
    assert __debug__
    a=read('runs');p=read('plan')
    assert len(a)==len(p)==888 and len({(r['id'],r['seed'],r['arm']) for r in a})==888
    assert len({r['id'] for r in a})==74 and all(r['late']=='0' and max(float(r['elapsed']),float(r['wall']))<=60 for r in a)
    for r,j in zip(a,p):
        assert all(j[k]==r[k] for k in ('job','block','arm','id','group','seed','fast','lp','n','apron','position'))
        assert r['arm']=='C'+str(int(r['fast'])+2*int(r['lp']))
        assert r['seed'] in ('1','2','3') and r['arm'] in arms
        assert 0<=int(r['LB'])<=int(r['UB'])<=int(r['refined_cost'])<=int(r['initial_cost'])<=int(r['k_cost'])<=int(r['k_raw_cost'])
        assert int(r['initial_cost'])==min(int(r['k_cost']),int(r['lp_cost'] or 10**14))
        assert (r['lp_used']=='True')==(r['root_status']=='2' and r['lp']=='1')
        if r['lp_used']=='True':
            assert int(r['lp_raw_cost'])>=int(r['lp_cost'])
            assert (r['tie']=='True')==(r['k_cost']==r['lp_cost'])
        if r['fast']=='0':assert r['k_raw_cost']==r['k_cost'] and r['lp_raw_cost']==r['lp_cost']
        assert abs(100*(1-int(r['LB'])/int(r['UB']))-float(r['gap']))<1e-8
        assert (r['proof']=='1')==(r['status']=='OPTIMUM')
        if r['proof']=='1':assert r['UB']==r['LB']
        if r['premip_cost']:assert r['premip_cost']==r['refined_cost']
    for i,t in group(a,'id').items():
        assert len(t)==12 and max(int(x['LB']) for x in t)<=min(int(x['UB']) for x in t)
    metrics=['initial','refined','final','gap','bound','init_s']
    blocks=[];c3pairs=[]
    for b,t in group(a,'block').items():
        assert len(t)==4 and {r['arm'] for r in t}==set(arms)
        for k in ('id','seed','n','apron','k_raw_hash','k_raw_cost','root_n','root_rows','root_method'):
            assert len({x[k] for x in t})==1,(b,k)
        t.sort(key=lambda r:r['arm'])
        ref=t[0];u0=int(ref['k_raw_cost'])
        for j,r in enumerate(t):
            for k,column in [('initial','initial_cost'),('refined','refined_cost'),('final','UB')]:
                r[k]=100*(1-int(r[column])/u0)
                r[k+'_C0']=100*(1-int(r[column])/int(ref[column]))
            r['bound']=100*int(r['LB'])/u0
            r['gap']=float(r['gap']);r['init_s']=float(r['init_s'])
            r['post']=int(int(r['UB'])<int(r['initial_cost']))
            r['mip_improved']=int(r['premip_cost']!='' and int(r['UB'])<int(r['premip_cost']))
        c3pairs.append(dict(id=ref['id'],seed=ref['seed'],n=ref['n'],apron=ref['apron'],saving=t[3]['final_C0'],change=ref['gap']-t[3]['gap'],initial=t[3]['initial']))
        v={k:ref[k] for k in ('block','id','group','seed','n','apron')}
        for k in metrics:
            x,y,z,w=[r[k]*(-1 if k=='gap' else 1) for r in t]
            v.update({k+'_fast':(y-x+w-z)/2,k+'_lp':(z-x+w-y)/2,k+'_interaction':(w-z)-(y-x),k+'_fast_only':y-x,k+'_lp_only':z-x,k+'_fast_given_lp':w-z,k+'_lp_given_fast':w-y,k+'_both':w-x})
        blocks.append(v)
    assert len(blocks)==222
    save('contrasts',blocks)
    by_schedule=[]
    for i,t in group(blocks,'id').items():
        assert len(t)==3
        v={k:t[0][k] for k in ('id','group','n','apron')}
        for k in list(t[0])[6:]:v[k]=avg(t,k)
        by_schedule.append(v)
    save('schedule_effects',by_schedule)
    summary=[];effects=[]
    for label,t in subsets(a):
        for arm,z in sorted(group(t,'arm').items()):
            raw=group(z,'id')
            assert all(len(w)==3 for w in raw.values())
            r=dict(subset=label,arm=arm,N=len(raw),runs=len(z))
            for k in ['initial','refined','final','final_C0','gap','bound','init_s','selected_at','LB','UB','initial_cost','refined_cost','wall']:
                r[k]=st.mean(avg(w,k) for w in raw.values())
            for k in ['init_s','selected_at','final_C0']:r['median_'+k]=st.median(avg(w,k) for w in raw.values())
            for k in ['proof','post','mip_improved']:r[k]=sum(int(w[k]) for w in z)
            r['all_seeds']=sum(all(x['proof']=='1' for x in w) for w in raw.values())
            for k in ['lp_used','lp_fractional','polish','tie']:r[k]=sum(w[k]=='True' for w in z)
            r['lp_strict']=sum(w['source']=='LP' and w['tie']=='False' for w in z)
            r['K_strict']=sum(w['source']=='K' and w['lp_used']=='True' for w in z)
            r['mip_reached']=sum(bool(w['premip_cost']) for w in z)
            r['M2']=sum(w['route'].endswith('clqrlt') for w in z)
            assert r['lp_used']==r['lp_strict']+r['K_strict']+r['tie']
            summary.append(r)
            if label in ['All','n150']:print(label,arm,*[k+'='+str(round(r[k],5)) for k in ('initial','refined','final','final_C0','gap','proof','init_s','post','lp_strict','tie','mip_improved')])
    for label,t in subsets(by_schedule):
        if label not in ('All','n150'):continue
        rand=random.Random(23122026)
        samples=[rand.choices(range(len(t)),k=len(t)) for _ in range(10000)]
        for k in list(t[0])[4:]:
            x=[w[k] for w in t]
            b=sorted(sum(map(x.__getitem__,p))/len(t) for p in samples)
            effects.append(dict(subset=label,N=len(t),contrast=k,mean=st.mean(x),median=st.median(x),low=b[249],high=b[9749],positive=sum(v>1e-9 for v in x),negative=sum(v< -1e-9 for v in x)))
    save('effects',effects);save('summary',summary)
    save('C3_vs_C0',c3pairs)
    for k in ['initial','saving','change']:print('C3 vs C0',k,stats([avg(t,k) for t in group(c3pairs,'id').values()]))
    print('Karsu hash matches within 222 blocks, output pairs',len(c3pairs))
if __name__=='__main__':run()
