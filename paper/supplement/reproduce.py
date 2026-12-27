"""Rebuild the numerical tables and figures from archived data. Python 3.9+ and matplotlib."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,itertools,statistics as st,math,random,sys
S=Path(__file__).resolve().parent
def read(p):
 with (S/(p+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,rows):
 with (S/(p+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def group(a,key):
 z=defaultdict(list)
 for r in a:z[r[key]].append(r)
 return z
def load(p,n):
 rr=read(p)
 for r in rr:
  for k in ('n','seed','ub','lb','proof','late','initial','initial_lb','vars','rows','apron'):
   r[k]=int(r[k]) if r[k] else None
  for k in ('gap','wall','elapsed'):r[k]=float(r[k]) if r[k] else None
  assert r['late']==(max(r['wall'],r['elapsed'])>60) and r['proof']==(r['status']=='OPTIMUM' and not r['late'])
  if r['lb']!=None:
   assert 0<=r['lb']<=r['ub'] and abs(r['gap']-100*(1-r['lb']/r['ub']))<1e-9
  assert (r['lb']==None)==('rfh' in r['method'])
 assert len(rr)==len({x['job'] for x in rr})==len({(x['id'],x['seed'],x['method']) for x in rr})==n
 return {r['job']:r for r in rr}
a=load('checked',4902);b=load('checked234',234)
I={r['id']:r for r in read('inputs')}
assert {r['id'] for r in a.values()}==set(I) and len(I)==94
plan={r['job']:r for r in read('plan')}
assert set(plan)==set(a)
for j,r in a.items():
 p=plan[j]
 assert (p['id'],p['config'],int(p['seed']),p['sha256'])==(r['id'],r['method'],r['seed'],I[r['id']]['sha256'])
 assert p['seconds']=='60' and p['threads']=='1' and p['git'].startswith('4ac6809')
md='metric_rlt_auto';fc='karsu23_fc';rf='karsu23_rfh'
methods=[md,fc,'okur25_mip','okur25_sg','okur25_bundle',rf]
names=['MD-RLT','FC','OK-MIP','OK-LR-SG','OK-LR-B','RFH']
late={r['id'] for r in a.values() if r['late']}
assert len(late)==13 and sum(x['late'] for x in a.values())==114 and not any(x['late'] for x in b.values())
assert set(b)=={j for j,r in a.items() if r['id'] in late and r['method'] in methods}
for j,r in b.items():
 assert all(r[t]==a[j][t] for t in ('id','method','seed','ub','group'))
assert Counter(r['method'] for j,r in b.items() if r['lb']!=a[j]['lb'])==Counter({md:5,'okur25_sg':11})
for rr in group(list(a.values())+list(b.values()),'id').values():
 assert max(r['lb'] or 0 for r in rr)<=min(r['ub'] for r in rr)
paired=[dict(b.get(j,r),batch='repeat' if j in b else 'initial') for j,r in a.items() if r['method'] in methods]
assert len(paired)==1332 and not any(r['late'] for r in paired)
B=defaultdict(dict)
for r in paired:B[r['id'],r['seed']][r['method']]=r
assert len(B)==222 and all(set(x)==set(methods) for x in B.values())
def best(r):return int(r['ub']==min(x['ub'] for x in B[r['id'],r['seed']].values()))
def stats(rr,sub):
 out=[]
 for m in methods:
  v=[r for r in rr if r['method']==m]
  by=group(v,'id');assert all(sorted(x['seed'] for x in lst)==[1,2,3] for lst in by.values())
  costs=[st.mean(100*(1-B[r['id'],r['seed']][md]['ub']/r['ub']) for r in x) for x in by.values()]
  gaps=[st.mean(r['gap'] for r in x) for x in by.values()] if m!=rf else []
  size=m in methods[:3]
  out.append(dict(dataset=sub,method=m,schedules=len(by),runs=len(v),best=sum(map(best,v)),proofs=sum(r['proof'] for r in v) if gaps else '',all_seeds=sum(all(r['proof'] for r in x) for x in by.values()) if gaps else '',mean_gap=st.mean(gaps) if gaps else '',median_gap=st.median(gaps) if gaps else '',md_wins=sum(x>1e-10 for x in costs),md_ties=sum(abs(x)<=1e-10 for x in costs),md_losses=sum(x< -1e-10 for x in costs),median_saving=st.median(costs),variables=st.median(r['vars'] for r in v) if size else '',constraints=st.median(r['rows'] for r in v) if size else ''))
 return out
res=stats(paired,'All')
for g in ['K21','Extra8','Sim38']:
 sub=[r for r in paired if r['group']==g]
 res+=stats(sub,g)
 for n in sorted({r['n'] for r in sub}):res+=stats([r for r in sub if r['n']==n],g+'_'+str(n))
res+=stats([r for r in paired if r['batch']=='repeat'],'repeat')
res+=stats([r for r in paired if r['batch']=='initial' and r['group']=='K21'],'original47')
write('overall',res)
write('six_methods',paired)
for v in B.values():
 if v[md]['group']=='Sim38' and v[md]['n']==150:
  assert all(v[fc][t]==v['okur25_mip'][t] for t in ('lb','ub'))
assert not any(r['proof'] for r in paired if r['group']=='K21' and r['n']>=100)
for r in res:
 if r['method']==md or r['dataset'] in ('K21','Sim38','Extra8'):
  print(r['dataset'],r['method'],r['best'],r['proofs'],r['all_seeds'],round(r['mean_gap'],4) if r['mean_gap']!='' else '-',r['variables'],r['constraints'])
keys=['apron_rlt','triangle','clique_sep','probing']
codes={r['config']:tuple(int(r[k]) for k in keys) for r in read('matrix_25') if r['apron_rlt']}
assert len(set(codes.values()))==16
F=defaultdict(dict)
for r in a.values():
 if r['method'] in codes:
  assert not r['late']
  F[r['id'],r['seed']][codes[r['method']]]=r
assert len(F)==222 and all(len(t)==16 for t in F.values())
effects=[];variants=[];inter=[]
for name,code in codes.items():
 v=[x[code] for x in F.values()]
 variants.append(dict(code=''.join(map(str,code)),method=name,proofs=sum(r['proof'] for r in v),all_seeds=sum(all(r['proof'] for r in sub) for sub in group(v,'id').values()),mean_gap=st.mean(r['gap'] for r in v),detailed=sum((r['route'] or '').endswith('clqrlt') for r in v)))
write('configurations',variants)
for i in sorted({i for i,s in F}):
 w={c:st.mean(F[i,s][c]['gap'] for s in (1,2,3)) for c in codes.values()}
 for ix,k in enumerate(keys):
  gain=st.mean(x for c,x in w.items() if not c[ix])-st.mean(x for c,x in w.items() if c[ix])
  off=w[tuple(int(j!=ix) for j in range(4))]-w[1,1,1,1]
  effects.append(dict(id=i,group=F[i,1][1,1,1,1]['group'],apron=int(I[i]['apron']),factor=k,avg=gain,off=off))
 inter.append([st.mean(x for c,x in w.items() if c[0]==v and not c[1])-st.mean(x for c,x in w.items() if c[0]==v and c[1]) for v in (0,1)])
print('triangle gain without/with quota equations',list(map(st.mean,zip(*inter))))
assert len(effects)==296
write('effects',effects)
rng=random.Random(22122026)
fac=[]
for sub in ['all','positive','zero','K21','Extra8','Sim38']:
 for f in keys:
  rr=[r for r in effects if r['factor']==f and (sub=='all' or sub==r['group'] or sub==('positive' if r['apron'] else 'zero'))]
  v=[r['avg'] for r in rr];o=[r['off'] for r in rr]
  z=sorted(sum(rng.choices(v,k=len(v)))/len(v) for _ in range(10000))
  fac.append(dict(sub=sub,factor=f,n=len(v),effect=st.mean(v),low=z[249],high=z[9749],median=st.median(v),remove=st.mean(o)))
write('factorial',fac)
cost={r['job']:r for r in read('icn_costs')}
IC=defaultdict(dict)
for j,c in cost.items():
 r=a[j].copy()
 for k in ['local','transfer','init_local','init_transfer']:r[k]=int(c[k]) if c[k] else None
 assert r['ub']==r['local']+r['transfer'] and not r['late']
 if r['method'].endswith('matched'):
  assert r['wall']+float(c['load'])<=60 and r['init_local']+r['init_transfer']==r['initial']
 IC[r['id'],r['seed']][r['method']]=r
assert len(IC)==60
days=[];icn=[]
for (i,s),v in IC.items():
 assert len(v)==4 and len({(x['initial'],x['initial_lb'],cost[x['job']]['init_sha256'],cost[x['job']]['solve_remaining']) for m,x in v.items() if m!='icn_rfh'})==1
 m,f,h=v['md_rlt_matched'],v['fc_matched'],v['icn_rfh']
 days.append(dict(id=i,day=i[:-2],seed=s,gap_difference=f['gap']-m['gap'],bound_part=100*(m['lb']-f['lb'])/m['initial'],saving=100*(1-m['ub']/m['initial']),relative_to_rfh=100*(1-m['ub']/h['ub']),transfer_saving=h['transfer']-m['transfer'],local_increase=m['local']-h['local']))
for m in ('fc_matched','gc_flow_matched','md_rlt_matched'):
 v=[x[m] for x in IC.values()]
 icn.append(dict(method=m,variables=st.median(x['vars'] for x in v),constraints=st.median(x['rows'] for x in v),raised=sum(x['lb']>x['initial_lb'] for x in v),reduced=sum(x['ub']<x['initial'] for x in v),gap=st.mean(x['gap'] for x in v),saving=st.mean(100*(1-x['ub']/x['initial']) for x in v)))
write('incheon',icn);write('matched_pairs',days)
print(icn)
for k in list(days[0])[3:]:
 vals=[r[k] for r in days]
 print(k,'mean',st.mean(vals),'day mean',st.mean(st.mean(x[k] for x in z) for z in group(days,'day').values()),'positive pairs',sum(x>0 for x in vals),'positive scenarios',sum(st.mean(x[k] for x in z)>0 for z in group(days,'id').values()))
print('LP increments')
lp=[x for x in read('ctrl_lp_ladder') if x['group']!='ablation8']
assert {x['instance_checksum'] for x in lp}=={r['sha256'] for r in I.values() if r['group'].startswith('K21')}
for before,after,v in [('lp_fc_base','lp_m1_base',lp),('lp_m1_base','lp_m1_apron_rlt',[x for x in lp if int(x['R_star'])]),('lp_m1_apron_rlt','lp_m1_padberg',[x for x in lp if int(x['R_star'])]),('lp_m2_base','lp_m2_clique_rlt',[x for x in lp if x['lp_m2_base']])]:
 print(after,sum(float(r[after])-float(r[before])>0.001 for r in v),len(v),st.median(100*(float(r[after])/float(r[before])-1) for r in v))
for name in ('limit2_reversed48','limit2_mct24'):
 for m in ('fc','md'):
  v=read(name);k=('rev_' if 'reversed' in name else '')+m
  print(name,k,sum(r[k+'_status']=='OPTIMUM' for r in v),st.mean(100*(1-int(r[k+'_LB'])/int(r[k+'_UB'])) for r in v))
for name,key,fields in [('icn_buffer','buffer_min',['satellite_flights']),('k21_buffer','buffer_min',['R_star']),('icn_pareto','alpha',['local_cost','transfer_cost','gap_pct'])]:
 for value,rr in group(read('optionA_'+name),key).items():
  print(name,value,*(st.mean(float(x[t]) for x in rr) for t in fields))
assert not any(r['proof'] for v in IC.values() for r in v.values())
print('Scenarios with higher mean cost than RFH', [i for i,v in group(days,'id').items() if st.mean(r['transfer_saving']-r['local_increase'] for r in v)<0])
print('timing')
times=[]
for m in methods:
 ids=[j for j in b if a[j]['method']==m]
 times.append(dict(method=m,n=len(ids),prior_late=sum(a[j]['late'] for j in ids),late=sum(b[j]['late'] for j in ids),median_old=st.median(a[j]['wall'] for j in ids),median_new=st.median(b[j]['wall'] for j in ids),max_new=max(b[j]['wall'] for j in ids)))
 print(m,len(ids),sum(a[j]['late'] for j in ids),max(b[j]['wall'] for j in ids))
write('time_check',times)
assert sum(r['elapsed']>60 for r in a.values())==18
if '--figures' in sys.argv:
 from plots import draw
 draw(S,paired,days,fac,methods,names)


import subprocess
subprocess.run([sys.executable, '-B', str(S/'controls'/'analyze.py')],check=True)
subprocess.run([sys.executable, '-B', str(S/'controls'/'bridge.py')],check=True)

for script in ['analyze.py','check_followup.py']:
    subprocess.run([sys.executable,'-B',str(S/'initialization'/script)],check=True)

subprocess.run([sys.executable,'-B',str(S/'time_sensitivity_600'/'report600.py')],check=True)
