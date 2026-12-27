"""C4 only. Launch with the AGAP venv, current directory next to ../sat_agap."""
from pathlib import Path
import csv,sys,os,json,shlex,subprocess,time,threading,fcntl,traceback,hashlib
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import Counter,defaultdict
from contextlib import nullcontext
root=Path(__file__).resolve().parent
repo=root.parent/'sat_agap'
assert Path.cwd()==root and os.environ['PYTHONHASHSEED']=='0' and __debug__
os.environ['PYTHONPATH']=str(repo/'src')
sys.path[:0]=[str(repo/'scripts'),str(repo/'src')]
import run_v6_controlled_diagnostics as bench
fd=open('runner.lock','a')
fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
git='4ac68092a3ac8be1395fe3e500a265fda92f194a'
assert bench._git_state()==(git,False) and bench._gurobi_version()=='12.0.3'
assert '8581C' in Path('/proc/cpuinfo').read_text()
def read(name):
 with open(name+'.csv',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def dump(p,r):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(r,sort_keys=True)+'\n');t.replace(p)
for d in ['shared','records','errors']:Path(d).mkdir(exist_ok=True)
jobs=read('plan_factorial')
cases={a['sha256']:a for a in read('cases')}
configs={a['config']:a for a in read('configs') if a['factorial']=='1'}
inputs={h:root/'inputs'/(a['id']+'.json') for h,a in cases.items()}
assert len(inputs)==94 and all(bench._sha256_file(p)==h for h,p in inputs.items())
assert len(jobs)==4902==len({(j['sha256'],j['config'],j['seed']) for j in jobs})
assert len({j['job'] for j in jobs})==len(jobs)
slots=defaultdict(list)
for j in jobs:
 a=cases[j['sha256']];cf=configs[j['config']]
 assert j['id']==a['id'] and j['group']==a['group'] and j['git']==git and j['seed'] in ['1','2','3']
 assert j['threads']=='1' and j['seconds']=='60' and (a['group']=='ICN')==(cf['block']!='synthetic')
 if cf['runner']=='expQ':slots[j['id'],j['seed']].append(j['config'])
assert len(slots)==60 and all(sorted(x)==sorted(bench.EXPQ_ARMS) for x in slots.values())
mem=threading.Semaphore(1)
locks=defaultdict(threading.Lock)
def target(j):return Path('records')/('%04d.json'%int(j['job']))
def process(j):
 m=j['config'];seed=int(j['seed']);h=j['sha256'];p=inputs[h];cf=configs[m];k=(j['id'],j['seed'])
 if target(j).exists():
  r=json.loads(target(j).read_text())
  assert r['matrix']==j and r['validated']
  return r
 with (mem if m=='fc_matched' or (m=='okur25_mip' and int(cases[h]['potential_pairs'])>850000) else nullcontext()):
  print('start',time.strftime('%FT%T'),j['job'],m,j['id'],seed,flush=True)
  if cf['runner']=='expQ':
   d=root/'shared'/str(seed)
   with locks[k]:
    sf=d/(p.stem+'_shared_init.json')
    if not sf.exists():sf=bench._prepare_expQ_shared(p,60.,seed,d)
    init=json.loads(sf.read_text())
    assert init['seed']==seed and init['instance_checksum']==h
   r=bench._run_expQ_subproc((str(sf),m,slots[k].index(m),60.,git,False))
   assert r['init_assignments_sha256']==init['init_assignments_sha256'] and r['LB_ts']==init['LB_ts']
  else:
   cmd=[sys.executable,'-m','agap_sat',str(p),'--config-id',m,'--seed',str(seed),*shlex.split(cf['arguments'])]
   t=time.monotonic()
   proc=subprocess.run(cmd,cwd=repo,capture_output=True,text=True,timeout=75)
   wall=time.monotonic()-t
   if proc.returncode not in (0,2) or not proc.stdout.strip():raise ValueError((proc.returncode,proc.stderr[-1300:]))
   r=json.loads(proc.stdout.strip().splitlines()[-1])
   r.update(process_wall_time=round(wall,5),pythonhashseed='0')
 assert (r['config_id'],r['seed'],r['instance_checksum'],r['threads'],r['timeout'])==(m,seed,h,1,60)
 assert r['git_commit'] in (git,git[:7]) and r['git_dirty'] is False
 assert r['status'] in ('OPTIMUM','FEASIBLE','TIME_LIMIT'), r['status']
 inst=bench.load_instance(p);x=r.get('assignments')
 if x:
  assert bench._is_feasible(inst,x)
  if j['group']!='ICN':assert bench._terminal_remote_counts(inst,x)==bench.compute_karsu_terminal_remote_optima(inst)
  assert bench.MaxSATModel(inst).evaluate(x).total==r['UB_W']
  if 'rfh' not in m:
   assert r['LB_W'] is not None and 0<=r['LB_W']<=r['UB_W']
   if r['status']=='OPTIMUM':assert r['LB_W']==r['UB_W']
 else:
  assert r['status']=='TIME_LIMIT' and r['UB_W'] is None
 r.update(matrix=j,validated=True,has_assignment=bool(x),over60=r['process_wall_time']>60,runner_sha=bench._sha256_file(Path(__file__)))
 dump(target(j),r)
 return r
def execute(batch):
 failures=streak=0
 with ThreadPoolExecutor(max_workers=4) as pool:
  fs={pool.submit(process,j):j for j in batch if not target(j).exists()}
  for f in as_completed(fs):
   j=fs[f]
   if f.cancelled():continue
   try:
    r=f.result();streak=0
    print('done',j['job'],j['config'],r['status'],r['UB_W'],r['LB_W'],r['process_wall_time'],flush=True)
   except Exception as ex:
    failures+=1;streak+=1
    details=dict(job=j,trace=traceback.format_exc(),stderr=str(getattr(ex,'stderr',''))[-1600:])
    dump(Path('errors')/(j['job']+'_'+str(time.time_ns())+'.json'),details)
    print('error',j['job'],type(ex).__name__,flush=True)
    if streak>=5 or failures>=35:
     for other in fs:other.cancel()
 return failures
# First block is inside the frozen plan. Cover every configuration once.
pilot=[j for j in jobs if j['seed']=='1' and j['id'] in ('parallel_m18_n30_set1_seed1001','friday10')]
assert len(pilot)==25 and {j['config'] for j in pilot}==set(configs)
print('verified',len(jobs),'pilot',len(pilot),flush=True)
if sys.argv[1]=='check':sys.exit()
if sys.argv[1]=='pilot':sys.exit(bool(execute(pilot)))
assert sys.argv[1]=='full'
if execute(pilot):sys.exit(2)
if execute(jobs):sys.exit(3)
assert bench._git_state()==(git,False)
for j in jobs:process(j)
print('COMPLETE',len(jobs),flush=True)
