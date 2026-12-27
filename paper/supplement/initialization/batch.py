import csv,hashlib,json,os,sys,time,platform,subprocess,traceback,shlex,fcntl
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock,Event
import gurobipy as gp
from agap_sat.instance import load_instance
from agap_sat.bounds import compute_karsu_terminal_remote_optima
from agap_sat.model import MaxSATModel
from agap_sat.heuristics import _is_feasible,_terminal_remote_counts
from prepare import read
d=Path.cwd()
repo=d.parent/'sat_agap'
assert d.name=='initialization888_20261223' and __debug__ and os.environ['PYTHONHASHSEED']=='0'
assert '8581C' in Path('/proc/cpuinfo').read_text()
assert gp.gurobi.version()==(12,0,3)
guard=open('batch.lock','a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,r):
    temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(r,sort_keys=True,allow_nan=False)+'\n');temp.replace(p)
def git(*args):return subprocess.check_output(['git','-C',str(repo),*args],text=True).strip()
commit=git('rev-parse','HEAD')
assert commit=='4ac68092a3ac8be1395fe3e500a265fda92f194a' and not git('status','--porcelain')
assert sha(repo/'src/agap_sat/metric_rlt.py')=='a53c1385b40ba255aeb0cdc1c7aab3b8019736d767dc133d422148dd43ad6365'
files=['plan.csv','inputs.csv','configs.csv','prepare.py','overlay.py','worker.py','batch.py','launch.sh','protocol.md','initialization.patch']
meta=dict(hashes={k:sha(k) for k in files},base=commit,host=platform.node(),os=platform.platform(),python=platform.python_version(),solver=gp.gurobi.version(),parallel=4,utc=time.strftime('%FT%TZ',time.gmtime()))
if Path('meta.json').exists():assert json.loads(Path('meta.json').read_text())['hashes']==meta['hashes']
else:save(Path('meta.json'),meta)
jobs=read('plan.csv')
args=shlex.split(next(x['arguments'] for x in read('configs.csv') if x['config']=='factor_0000'))
paths={x['id']:d.parent/'factorial_20261221'/'inputs'/(x['id']+'.json') for x in jobs}
assert len(paths)==74
hashes={k:sha(v) for k,v in paths.items()}
assert len(jobs)==888==len(set((x['id'],x['seed'],x['arm']) for x in jobs))
for i,j in enumerate(jobs):
    assert hashes[j['id']]==j['sha256'] and int(j['job'])==i+1 and j['seed'] in ['1','2','3']
    assert j['arm']=='C'+str(int(j['fast'])+2*int(j['lp'])) and int(j['block'])==i//4+1
with gp.Env(empty=True) as env:
    env.setParam('OutputFlag',0);env.start()
for k in ['records','errors']:Path(k).mkdir(exist_ok=True)
def file(j):return Path('records')/(j['job'].zfill(4)+'.json')
def log(*args):print(time.strftime('%FT%TZ',time.gmtime()),*args,flush=True)
lock=Lock();stop=Event();active=set();errors=[];done=set();late=[]
def report():
    save(Path('progress.json'),dict(done=len(done),active=sorted(active),errors=errors,late=late,utc=time.strftime('%FT%TZ',time.gmtime())))
def validate(j,r):
    assert r['matrix']==j and r['config_id']==j['arm'] and r['instance_checksum']==j['sha256']
    assert r['git_commit']==commit and r['git_dirty']==False and r['overlay_sha']==meta['hashes']['overlay.py']
    assert (r['threads'],r['timeout'],r['seed'])==(1,60,int(j['seed']))
    assert r['status'] in ('OPTIMUM','FEASIBLE','TIME_LIMIT') and 0<=r['LB_W']<=r['UB_W']
    c=r['C']
    assert c['arm']==j['arm'] and c['fast']==bool(int(j['fast']))
    assert c['lp_used']==(j['lp']=='1' and c['root_status']==2)
    b=load_instance(paths[j['id']]);q=compute_karsu_terminal_remote_optima(b);ev=MaxSATModel(b)
    def check(x,u):
        assert _is_feasible(b,x) and _terminal_remote_counts(b,x)==q and ev.evaluate(x).total==u
    for k in ['k_raw','k','lp_raw','lp','initial','refined','premip']:
        if k in c:check(c[k],c[k+'_cost'])
    check(r['assignments'],r['UB_W'])
    assert c['k_raw_cost']>=c['k_cost']>=c['initial_cost']>=c['refined_cost']>=r['UB_W']
    assert c['initial_cost']==min(c['k_cost'],c.get('lp_cost',float('inf')))
    if c['lp_used']:assert c['lp_raw_cost']>=c['lp_cost']
    if not c['fast']:assert c['k']==c['k_raw'] and c.get('lp')==c.get('lp_raw')
    if int(j['n'])>120:assert not c['polish'] and c['initial_cost']==c['refined_cost']
    if 'premip' in c:assert c['premip_cost']==c['refined_cost']
def run(j):
    no=j['job']
    if stop.is_set():return
    proc=None
    try:
        if file(j).exists():
            r=json.loads(file(j).read_text())
        else:
            with lock:active.add(no);report()
            cmd=[sys.executable,str(d/'worker.py'),str(paths[j['id']]),'--config-id',j['arm'],'--seed',j['seed'],*args]
            t=time.monotonic()
            proc=subprocess.run(cmd,cwd=repo,env=dict(os.environ,C_ARM=j['arm']),timeout=78,capture_output=True,text=True)
            wall=time.monotonic()-t
            assert proc.returncode in [0,2] and proc.stdout
            a,b=proc.stdout.strip().splitlines()[-2:]
            r=json.loads(a);r.update(C=json.loads(b),matrix=j,wall=wall,overlay_sha=meta['hashes']['overlay.py'],stderr=proc.stderr[-1000:])
        validate(j,r)
        if not file(j).exists():save(file(j),r)
        with lock:
            done.add(no)
            if max(r['wall'],r['total_time'])>60:late.append(no)
            log(no,'OK',j['arm'],r['status'],round(r['wall'],3),r['C']['initial_cost'],r['UB_W'])
    except Exception:
        stop.set()
        err=dict(matrix=j,trace=traceback.format_exc(),stderr=proc.stderr[-2400:] if proc else '',stdout=proc.stdout[-450:] if proc else '')
        save(Path('errors')/(no+'.json'),err)
        with lock:errors.append(no);log('ERROR',err)
    finally:
        with lock:active.discard(no);report()
mode=sys.argv[1]
assert mode in ('check','pilot','full')
log('verified',mode)
if mode=='check':sys.exit(0)
for stage in ([jobs[:8],jobs[8:16]] if mode=='pilot' else [jobs[:8],jobs[8:16],jobs[16:]]):
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(run,stage))
    assert not errors,errors
assert len(done)==(16 if mode=='pilot' else 888)
log('complete',mode,len(done),late)
