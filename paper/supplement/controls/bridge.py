"""Post hoc description. Links two separate batches by schedule and seed."""
from analyze import d,read,save,group,avg,MD
from pathlib import Path
import csv
q=d.parent/'checked.csv'
with q.open(encoding='utf-8-sig') as f:
    old={(r['id'],r['seed']):r for r in csv.DictReader(f) if r['method']=='factor_0000'}
assert len(old)==222
a=[]
for t in read('MIP'):
    if t['method']!=MD:continue
    z=old[t['id'],t['seed']]
    assert z['late']=='0' and t['late']=='False'
    la,ua,lb,ub=int(t['LB']),int(t['UB']),int(z['lb']),int(z['ub'])
    assert max(la,lb)<=min(ua,ub)
    bound=50*(lb-la)*(1/ua+1/ub)
    cost=50*(la+lb)*(1/ub-1/ua)
    diff=float(t['gap'])-float(z['gap'])
    assert abs(diff-bound-cost)<1e-8
    a.append(dict(id=t['id'],seed=t['seed'],n=t['n'],M2=int(z['route'].endswith('clqrlt')),base=float(t['gap']),off=float(z['gap']),gap_difference=diff,bounds=bound,plans=cost,saving=100*(1-ub/ua)))
assert len(a)==222 and sum(r['M2'] for r in a)==120
save('bridge_pairs',a)
rows=[]
for name,t in [('All',a)]+[('M2='+str(k),v) for k,v in group(a,'M2').items()]+[('n='+k,v) for k,v in group(a,'n').items()]:
    r=dict(group=name,runs=len(t),schedules=len(group(t,'id')),contribution=sum(x['gap_difference'] for x in t)/222)
    for k in ['base','off','gap_difference','bounds','plans','saving']:r[k]=avg(t,k)
    rows.append(r)
save('bridge_summary',rows)
