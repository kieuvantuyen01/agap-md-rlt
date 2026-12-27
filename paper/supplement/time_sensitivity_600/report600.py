import tarfile,csv,json,statistics as st,hashlib
from pathlib import Path
from collections import Counter,defaultdict
root=Path(__file__).resolve().parent

def read_csv(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write_csv(p,rows):
    if not rows:return
    with open(p,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
plan=read_csv(root/'plan_factorial.csv'); cases={r['sha256']:r for r in read_csv(root/'cases.csv')}
old={(r['id'],r['config'],r['seed']):r for r in read_csv(root/'prior_60s.csv')}
def job_key(r):
    return r['id'], r['config'], r['seed']
assert __debug__ and len(plan)==len(old)==len(read_csv(root/"prior_60s.csv"))==432
assert {job_key(j) for j in plan}==set(old)
ref={(r['id'],r['method'],r['seed']):r for r in read_csv(root.parent/'six_methods.csv')}
for k,v in old.items():
    for a,b in [('job','job'),('UB','ub'),('LB','lb'),('gap_pct','gap'),('proof_60s','proof'),('late','late')]:
        assert v[a]==ref[k][b], (k,a)
    assert v['late']=='0'
with tarfile.open(root/'time_sensitivity_600_records.tgz') as archive:
    members=[m for m in archive if m.isfile() and m.name.endswith('.json')]
    records={m.name:json.load(archive.extractfile(m)) for m in members}
assert len(members)==len(records)==432
rows=[]; missing=[]; seen=set()
for j in plan:
    r=records['records/%04d.json'%int(j['job'])]
    assert r['instance_checksum']==j['sha256'] and r['git_commit'] in (j['git'],j['git'][:7])
    assert r['timeout']==600 and r['threads']==1 and r['assignments']
    assert (r['config_id'],str(r['seed']))==(j['config'],j['seed'])
    assert r['matrix']==j and r['validated']
    key=(j['id'],j['config'],j['seed']); assert key not in seen;seen.add(key)
    c=cases[j['sha256']]; ub=r.get('UB_W'); is_rfh=(j['config']=='karsu23_rfh')
    # RFH is a feasible-plan heuristic. Its solver record may carry a diagnostic
    # bound, but that value is not a global lower bound and is excluded from gaps.
    lb=None if is_rfh else r.get('LB_W')
    gap=None if ub is None or lb is None else 100*(ub-lb)/ub
    wall=float(r.get('process_wall_time',r.get('total_time',0)))
    late=int(wall>600.0 or float(r.get('total_time',0))>600.0)
    assert not late and ub>0 and (is_rfh or 0<=lb<=ub)
    rows.append(dict(job=j['job'],group=j['group'],id=j['id'],n=c['n'],apron=c['apron'],config=j['config'],seed=j['seed'],status=r['status'],UB=ub,LB=lb,gap_pct=gap,wall=wall,late=late,proof_600s=None if is_rfh else int(r['status']=='OPTIMUM' and not late),prior_gap_pct=None if is_rfh or not old[key]['gap_pct'] else float(old[key]['gap_pct']),prior_UB=int(old[key]['UB']) if old[key]['UB'] else None,prior_proof_60s=None if is_rfh else int(old[key]['proof_60s']) if old[key]['proof_60s'] else 0))
write_csv(root/'runs600.csv',rows);write_csv(root/'pending.csv',missing)
progress={'scheduled':len(plan),'validated':len(rows),'missing':len(missing),'errors':len(list((root/'errors').glob('*.json'))),'late':sum(x['late'] for x in rows),'proofs_600s':sum(x['proof_600s'] or 0 for x in rows)}
(root/'progress600.json').write_text(json.dumps(progress,indent=2)+'\n');print(progress)
assert not missing and not progress['errors']
# method-level summary, retaining the two generator groups
summary=[]
for (g,m),rr in __import__('itertools').groupby(sorted(rows,key=lambda x:(x['group'],x['config'])),key=lambda x:(x['group'],x['config'])):
    rr=list(rr); gaps=[x['gap_pct'] for x in rr if x['gap_pct'] is not None and not x['late']]
    deltas=[x['prior_gap_pct']-x['gap_pct'] for x in rr if x['prior_gap_pct'] is not None and x['gap_pct'] is not None]
    summary.append(dict(group=g,config=m,scheduled=len(rr),proofs_600s=sum(x['proof_600s'] or 0 for x in rr),time_limits=sum(x['status']=='TIME_LIMIT' for x in rr),late=sum(x['late'] for x in rr),mean_gap_pct=st.mean(gaps) if gaps else None,median_gap_pct=st.median(gaps) if gaps else None,mean_gap_reduction_60_to_600_pp=st.mean(deltas) if deltas else None,median_gap_reduction_60_to_600_pp=st.median(deltas) if deltas else None,mean_wall_s=st.mean(x['wall'] for x in rr)))
write_csv(root/'summary600.csv',summary)
paired=[]
for x in rows:
    if x['gap_pct'] is not None and x['prior_gap_pct'] is not None:
        paired.append(dict(group=x['group'],id=x['id'],config=x['config'],seed=x['seed'],gap_60s=x['prior_gap_pct'],gap_600s=x['gap_pct'],gap_reduction_pp=x['prior_gap_pct']-x['gap_pct'],ub_60s=x['prior_UB'],ub_600s=x['UB'],proof_60s=x['prior_proof_60s'],proof_600s=x['proof_600s']))
write_csv(root/'paired_60_vs_600.csv',paired)
# compact audit with exact file hash
sha=hashlib.sha256((root/'runs600.csv').read_bytes()).hexdigest() if (root/'runs600.csv').exists() else None
(root/'audit600.json').write_text(json.dumps({'progress':progress,'runs_sha256':sha,'unique_jobs':len(seen),'unique_pairs':len({(x['id'],x['config'],x['seed']) for x in rows})},indent=2)+'\n')
print('SUMMARY_WRITTEN',len(summary),len(paired))

table=[]
for m,label in [('metric_rlt_auto','MD-RLT'),('karsu23_fc','FC'),('okur25_mip','OK-MIP'),
                ('okur25_sg','OK-LR-SG'),('okur25_bundle','OK-LR-B'),('karsu23_rfh','RFH')]:
    rr=[x for x in rows if x['config']==m]
    assert len(rr)==72 and len(set(x['id'] for x in rr))==24
    bounded=label!='RFH'
    changes=[x for x in paired if x['config']==m]
    def avg(col):
        return format(st.mean(x[col] for x in changes), '.3f') if bounded else '--'
    lower=sum(x['UB'] < x['prior_UB'] for x in rr)
    table.append(dict(method=label,gap60=avg('gap_60s'),gap600=avg('gap_600s'),
                      reduction=avg('gap_reduction_pp'),cost_lower=f'{lower}/72',
                      proofs=sum(x['proof_600s'] for x in rr) if bounded else '--'))
write_csv(root/'summary_table.csv',table)
