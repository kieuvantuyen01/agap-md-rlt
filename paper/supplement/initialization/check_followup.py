"""Independent paired checks on the published observations. Run after analyze.py."""
from pathlib import Path
import csv,statistics as st
from collections import Counter,defaultdict
d=Path(__file__).resolve().parent
def rows(n):
    with (d/(n+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(n,a):
    with (d/(n+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=a[0].keys());w.writeheader();w.writerows(a)
r=rows('runs')
D={(x['id'],int(x['seed']),int(x['arm'][1])):x for x in r}
schedules=sorted({x[0] for x in D})
assert len(D)==888 and len(schedules)==74
z=[]; per_schedule=[]
for i in schedules:
    for s in [1,2,3]:
        a,b,c,e=[D[i,s,j] for j in range(4)]
        q=[a,b,c,e]
        assert len(set(x['k_raw_hash'] for x in q))==1 and a['initial_hash']==a['k_raw_hash']
        assert len(set(x['root_n'] for x in q))==1 and len(set(x['root_rows'] for x in q))==1
        v=dict(id=i,seed=s,n=int(a['n']),apron=int(a['apron']),same_root=int(len(set(x['root_lp'] for x in q))==1),same_lp_assignment=int(c['lp_raw_hash']==e['lp_raw_hash'] and bool(c['lp_raw_hash'])),same_fast_K_cost=int(b['k_cost']==e['k_cost']),same_polish_flag=int(len(set(x['polish'] for x in q))==1))
        for endpoint,col in [('selection','initial_cost'),('refinement','refined_cost'),('return','UB')]:
            u=[int(x[col]) for x in q]
            for key,l,h in [('C0_C1',0,1),('C0_C2',0,2),('C0_C3',0,3),('C1_C3',1,3),('C2_C3',2,3)]:
                v[endpoint+'_'+key]=100*(u[l]-u[h])/u[l]
            v[endpoint+'_fast']=50*((u[0]-u[1])+(u[2]-u[3]))/int(a['k_raw_cost'])
            v[endpoint+'_lp']=50*((u[0]-u[2])+(u[1]-u[3]))/int(a['k_raw_cost'])
        v['gap_C0_C3']=100*(int(e['LB'])/int(e['UB'])-int(a['LB'])/int(a['UB']))
        z.append(v)
    per_schedule.append(dict(id=i,n=v['n'],apron=v['apron'],**{k:st.mean(w[k] for w in z[-3:]) for k in list(v)[8:]}))
save('checks',z);save('relative',per_schedule)
print('Paired checks', {k:sum(x[k] for x in z) for k in list(z[0])[4:8]})
eff={r['contrast']:float(r['mean']) for r in rows('effects') if r['subset']=='All'}
assert all(abs(eff[m+'_'+k]-st.mean(x[n+'_'+k] for x in per_schedule))<1e-8 for n,m in [('selection','initial'),('refinement','refined'),('return','final')] for k in ['fast','lp'])
assert abs(eff['gap_both']-st.mean(x['gap_C0_C3'] for x in z))<1e-8
assert abs(float(rows('summary')[3]['final_C0'])-st.mean(x['return_C0_C3'] for x in z))<1e-8
samples=[('All',per_schedule),('n150',[x for x in per_schedule if x['n']==150]),('No150',[x for x in per_schedule if x['n']<150]),('NoRetry',[x for x in per_schedule if x['id']!='opposed_m18_n150_set2_seed2016'])]
res=[]
for name,t in samples:
    for k in list(per_schedule[0])[3:]:
        x=[a[k] for a in t];w=sum(v>1e-9 for v in x);l=sum(v< -1e-9 for v in x)
        res.append(dict(group=name,contrast=k,schedules=len(t),mean=st.mean(x),median=st.median(x),wins=w,ties=len(x)-w-l,losses=l))
        if k in ('return_C0_C3','return_fast','return_lp','gap_C0_C3'):print(name,k,round(st.mean(x),5),round(st.median(x),5),w,len(x)-w-l,l)
save('sensitivity',res)
