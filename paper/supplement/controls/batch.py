import csv,fcntl,hashlib,json,os,sys,subprocess,platform,time,traceback
from collections import defaultdict,Counter
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Lock,Event
from time import perf_counter as now
root=Path.cwd()
assert __debug__ and root.name=='controls592_20261223' and os.environ['PYTHONHASHSEED']=='0'
assert '8581C' in Path('/proc/cpuinfo').read_text()
fd=open('lock','a')
fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
import gurobipy as gp
def read(n):
    with open(n+'.csv',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,sort_keys=True)+'\n');t.replace(p)
def git(*args):return subprocess.check_output(['git','-C','../sat_agap',*args],text=True).strip()
def log(*args):print(time.strftime('%FT%TZ',time.gmtime()),*args,flush=True)
commit=git('rev-parse','HEAD')
assert commit=='4ac68092a3ac8be1395fe3e500a265fda92f194a' and not git('status','--porcelain')
assert gp.gurobi.version()==(12,0,3)
jobs=read('plan');pairs=defaultdict(list)
products={x['id']:x for x in read('products')}
ref={x['instance_checksum']:x for x in read('reference')}
assert len(jobs)==len({(r['phase'],r['method'],r['seed'],r['id']) for r in jobs})==592
assert len(products)==74
for i,x in products.items():
    assert sha(Path('../factorial_20261221/inputs')/(i+'.json'))==x['sha256']
for j in jobs:
    assert j['sha256']==products[j['id']]['sha256'] and j['threads']=='1'
    pairs[j['pair']].append(j)
assert len(pairs)==296
for k,jj in pairs.items():
    assert len(jj)==2 and {j['method'] for j in jj}=={'MD-Base','FC-Control'}
    assert len({(j['id'],j['phase'],j['seed']) for j in jj})==1
    assert [j['order'] for j in jj]==['1','2']
with gp.Env(empty=True) as env:
    env.setParam('OutputFlag',0);env.start()
files=['plan.csv','products.csv','reference.csv','models.py','worker.py','batch.py','launch.sh']
meta=dict(commit=commit,hashes={n:sha(n) for n in files},host=platform.node(),os=platform.platform(),
          python=platform.python_version(),solver=list(gp.gurobi.version()),parallel=4,threads=1,
          mem=Path('/proc/meminfo').read_text().splitlines()[0])
if Path('metadata.json').exists():assert json.loads(Path('metadata.json').read_text())['hashes']==meta['hashes']
else:write(Path('metadata.json'),meta)
records=Path('records');records.mkdir(exist_ok=True)
lock=Lock();stop=Event()
def verify(k):
    r=records/k
    ab=[json.loads((r/(j['order']+'.json')).read_text()) for j in pairs[k]]
    a,b=ab
    assert a['base_signature']==b['base_signature'] and a['pre_solve_s']==b['pre_solve_s']
    assert (a['init_hash'],a['L0'],a['U0'])==(b['init_hash'],b['L0'],b['U0'])
    for v,j in zip(ab,pairs[k]):
        assert v['job']==j
        x=products[j['id']]
        assert v['products']==(0 if j['method']=='FC-Control' else int(x['sparse_y']))
        if k[0]=='A':
            if not v['lp_optimal']:
                log('LP incomplete',k,j['method']);continue
            if j['sha256'] in ref:
                target=float(ref[j['sha256']]['lp_fc_base' if j['method']=='FC-Control' else 'lp_m1_base'])
                if abs(v['lp_obj']-target)>0.00005+1e-8*max(abs(target),abs(v['lp_obj']),1):
                    log('LP numerical review',k,j['method'],v['lp_obj'],target)
        else:
            assert 0<=v['L0']<=v['LB']<=v['UB']<=v['U0']
            if v['late']:log('DEADLINE',k,j['method'],v['return_s'])
    if k[0]=='B':assert max(a['LB'],b['LB'])<=min(a['UB'],b['UB'])
    elif x['layout']=='parallel-arm' and int(x['quota'])==0 and a['lp_optimal'] and b['lp_optimal']:
        assert abs(a['lp_obj']-b['lp_obj'])<=.0001+1e-7*max(a['lp_obj'],b['lp_obj'])
    return ab
def progress():
    done=sorted(p.parent.name for p in records.glob('*/ok'))
    write(Path('progress.json'),dict(done=len(done)*2,A=2*sum(x[0]=='A' for x in done),B=2*sum(x[0]=='B' for x in done),active=sorted(active),errors=failures,utc=time.strftime('%FT%TZ',time.gmtime())))
active=set();failures=[]
def run(k):
    if stop.is_set():return
    r=records/k
    if (r/'ok').exists():verify(k);return
    try:
        r.mkdir()
        with lock:active.add(k);progress()
        with (r/'output.log').open('w') as f:
            subprocess.run([sys.executable,'-u','worker.py',json.dumps(pairs[k]),str(now()),str(r)],
                           check=True,stdout=f,stderr=subprocess.STDOUT,timeout=1280 if k.startswith('A') else 165)
        ab=verify(k)
        (r/'ok').touch()
        log(k,'OK',*[round(v['return_s'],3) for v in ab])
    except Exception:
        stop.set()
        with lock:failures.append(k);log(k,traceback.format_exc())
    finally:
        with lock:active.discard(k);progress()
pilot=['A001','A005','A036','B003','B010']
log('preflight passed',sys.argv[1],len(jobs))
if sys.argv[1]=='check':sys.exit(0)
assert sys.argv[1] in ('pilot','full')
stages=[pilot] if sys.argv[1]=='pilot' else [pilot,[k for k in pairs if k[0]=='A' and k not in pilot],[k for k in pairs if k[0]=='B' and k not in pilot]]
for stage in stages:
    with ThreadPoolExecutor(max_workers=4) as ex:list(ex.map(run,stage))
    assert not failures,failures
progress()
if sys.argv[1]=='full':assert len(list(records.glob('*/ok')))==296
log('finished',sys.argv[1])
