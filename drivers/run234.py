"""C4 validation run. Isolated patched copy, original input bytes, one timed subprocess per job."""
import csv, hashlib, json, os, sys, time, subprocess, fcntl, threading, traceback, shlex, platform
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from contextlib import nullcontext
base=Path(__file__).resolve().parent
repo=base/'solver'
orig=base.parent/'factorial_20261221'
assert __debug__ and base==Path.cwd() and os.environ['PYTHONHASHSEED']=='0'
assert '8581C' in Path('/proc/cpuinfo').read_text()
lock=open('batch.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
sys.path[:0]=[str(repo/'scripts'),str(repo/'src')]
os.environ['PYTHONPATH']=str(repo/'src')
import run_v6_controlled_diagnostics as b
import agap_sat.cli as cli
import gurobipy as gp
commit='4ac68092a3ac8be1395fe3e500a265fda92f194a'
assert b.ROOT==repo and b._git_state()==(commit,True) and b._gurobi_version()=='12.0.3'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
 with open(p,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(p,r):
 p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(r,sort_keys=True)+'\n');t.replace(p)
def log(*args):
 with printer:print(time.strftime('%FT%TZ',time.gmtime()),*args,flush=True)
printer=threading.Lock()
jobs=read('repair_234.csv')
cfg={r['config']:r['arguments'] for r in read('configs.csv')}
old={r['job']:r for r in read(orig/'plan_factorial.csv')}
seen=set();methods={'karsu23_fc','karsu23_rfh','metric_rlt_auto','okur25_mip','okur25_sg','okur25_bundle'}
def inp(j):return orig/'inputs'/(j['id']+'.json')
def args(j):return [str(inp(j)),'--config-id',j['config'],'--seed',j['seed'],'--lean-report',*shlex.split(cfg[j['config']])]
for j in jobs:
 assert old[j['job']]==j and j['git']==commit and j['config'] in methods
 assert sha(inp(j))==j['sha256']
 a=cli.build_parser().parse_args(args(j))
 assert a.threads==1 and a.timeout==60 and a.lean_report and a.seed in [1,2,3]
 seen.add((j['id'],j['config'],j['seed']))
assert len(jobs)==len(seen)==234 and len(set(j['id'] for j in jobs))==13
assert sha('configs.csv')==sha(orig/'configs.csv')
hashes={k:sha(k) for k in ['repair_234.csv','configs.csv','lean-report.patch','run234.py','solver/src/agap_sat/cli.py','solver/src/agap_sat/lagrangian.py']}
for k,v in json.loads(Path('expected.json').read_text()).items():assert hashes[k]==v,(k,v)
with gp.Env(empty=True) as env:
 env.setParam('OutputFlag',0);env.start()
save('metadata.json',dict(git=commit,patched=True,hashes=hashes,python=platform.python_version(),solver=b._gurobi_version(),threads=1,workers=4,seed=[1,2,3],host=platform.node(),budget_s=60,reporting_reserve_s=6,guard_s=75))
for p in ['records','errors']:Path(p).mkdir(exist_ok=True)
log('plan OK',len(seen),'Gurobi',b._gurobi_version())
if sys.argv[1]=='check':sys.exit()
mem=threading.Semaphore(1)
def path(j):return Path('records')/('%04d.json'%int(j['job']))
def worker(j):
 m=j['config'];i=j['job'];f=path(j)
 if f.exists():
  r=json.loads(f.read_text());assert r['matrix']==j and r['validated'];return r
 with (mem if m=='okur25_mip' else nullcontext()):
  log('start',i,m,j['id'],j['seed'])
  cmd=[sys.executable,'-m','agap_sat',*args(j)]
  t=time.monotonic_ns()
  p=subprocess.run(cmd,cwd=repo,capture_output=True,text=True,timeout=75)
  wall=(time.monotonic_ns()-t)/1e9
 if p.returncode or not p.stdout.strip():raise RuntimeError((p.returncode,p.stderr[-1000:]))
 r=json.loads(p.stdout.strip().splitlines()[-1])
 assert r['git_commit']==commit and r['git_dirty'] and r['lean_report']
 assert (r['config_id'],r['seed'],r['threads'],r['timeout'],r['instance_checksum'])==(m,int(j['seed']),1,60,j['sha256'])
 assert r['status'] in ('TIME_LIMIT','FEASIBLE','OPTIMUM')
 assert r['variables_before_preprocess'] is None and r['variables_after_preprocess'] is None
 inst=b.load_instance(inp(j));x=r['assignments']
 assert x and b._is_feasible(inst,x) and b._terminal_remote_counts(inst,x)==b.compute_karsu_terminal_remote_optima(inst)
 assert b.MaxSATModel(inst).evaluate(x).total==r['UB_W']
 if 'rfh' not in m:
  assert 0<=r['LB_W']<=r['UB_W']
  if r['status']=='OPTIMUM':assert r['LB_W']==r['UB_W']
 r.update(matrix=j,process_wall_time=wall,over60=max(wall,r['total_time'])>60,validated=True,patch_sha256=hashes['lean-report.patch'],pythonhashseed='0')
 save(f,r);return r
# Run every method first on a previously late 150-flight timetable. No duplicate jobs.
first=[j for j in jobs if j['id'].endswith('4018') and j['seed']=='1']
assert len(first)==6
done=[];bad=[]
def status():
 save('progress.json',dict(ok=len(done),late=sum(r['over60'] for r in done),errors=bad,remaining=234-len(done),max_wall=max((r['process_wall_time'] for r in done),default=0),counts=dict(Counter(r['config_id'] for r in done)),time=time.strftime('%FT%TZ',time.gmtime())))
def batch(lst):
 with ThreadPoolExecutor(max_workers=4) as pool:
  futures={pool.submit(worker,j):j for j in lst}
  for future in as_completed(futures):
   if future.cancelled():continue
   j=futures[future]
   try:
    r=future.result();done.append(r)
    log('done',j['job'],j['config'],r['status'],round(r['process_wall_time'],4),'late',r['over60'])
   except Exception as exc:
    bad.append(j['job']);save('errors/'+j['job']+'.json',dict(matrix=j,detail=traceback.format_exc()))
    log('error',j['job'],type(exc).__name__)
    if len(bad)>=4:
     for other in futures:other.cancel()
   status()
status();batch(first)
assert not bad and len(done)==6
log('six checks passed')
batch([j for j in jobs if j not in first])
assert not bad and len(done)==234 and all(sha(k)==v for k,v in hashes.items())
log('COMPLETE',len(done),'late',sum(r['over60'] for r in done))
