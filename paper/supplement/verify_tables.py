"""Check the numeric body of every table against the reconstructed CSVs."""
from pathlib import Path
from collections import Counter
import re,csv
S=Path(__file__).resolve().parent
if not __debug__:
    raise SystemExit("Use Python without -O")
source=S.parent/'main.tex'
tex=(source if source.is_file() else S/'numeric_tables.tex').read_text()
def read(n):
 with (S/(n+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def check(name,rows,label=None):
 table=tex.split(r'\label{tab:'+(label or name)+'}')[1].split(r'\end{table}')[0]
 body=table.split(r'\midrule')[-1].split(r'\bottomrule')[0]
 found=[[c.strip() for c in line.split('&')] for line in body.split(r'\\') if line.strip()]
 expected=[[str(x) for x in line] for line in rows]
 assert found==expected,(name,found,expected)
 print(name, len(rows), 'rows verified')
def fmt(val,d=2):return f'{float(val):.{d}f}'
def size(v):return f'{float(v):,.1f}'.removesuffix('.0')
I=read('inputs')
n=Counter(x['group'] for x in I)
assert n=={'K21-P':32,'K21-O':16,'Extra8':8,'Sim38':18,'ICN':20}
rows=[]
for group,label,layout in [('K21-P','K21','Parallel'),('K21-O','','Opposed'),('Extra8','Extra8','Both'),('Sim38','Sim38','Opposed'),('ICN','Incheon','Six zones')]:
 r=[x for x in I if x['group']==group]
 gates,={x['contact'] for x in r}
 flights=sorted({int(x['n']) for x in r})
 rows.append([label,layout,len(r),gates,', '.join(map(str,flights)) if group!='ICN' else f'{min(flights)}--{max(flights)}',sum(int(x['apron'] or 0)>0 for x in r)])
check('datasets',rows)
names=dict(zip(['metric_rlt_auto','karsu23_fc','okur25_mip','okur25_sg','okur25_bundle','karsu23_rfh'],['MD-RLT','FC','OK-MIP','OK-LR-SG','OK-LR-B','RFH']))
o={(r['dataset'],r['method']):r for r in read('overall')}
def result(g,m):
 r=o[g,m]
 return [r['best'],r['proofs'] or '--',r['all_seeds'] or '--',fmt(r['mean_gap']) if r['mean_gap'] else '--']
def relative(m):
 r=o['All',m]
 if names[m]=='MD-RLT':return ['--']*4
 return [r['md_wins'],r['md_ties'],r['md_losses'],fmt(r['median_saving'],3)]
check('all',[[n]+result('All',m)+relative(m) for m,n in names.items()])
check('overall',[[n]+result('K21',m)+result('Sim38',m) for m,n in names.items()])
check('size',[[n]+[size(o[g,m][k]) for g in ['K21','Extra8','Sim38'] for k in ('variables','constraints')] for m,n in names.items() if o['K21',m]['variables']])
v={x['code']:x for x in read('configurations')}
effects={x['factor']:x for x in read('factorial') if x['sub']=='all'}
rows=[]
for code,lab,k in [('1111','Full',None),('0111','Without A','apron_rlt'),('1011','Without T','triangle'),('1101','Without C','clique_sep'),('1110','Without P','probing'),('0000','All four off',None)]:
 x=v[code]
 delta=float(x['mean_gap'])-float(v['1111']['mean_gap'])
 c=[lab,x['proofs'],fmt(x['mean_gap'],3),fmt(delta,3) if code!='1111' else '--']
 if k:
  f=effects[k]
  assert abs(float(f['remove'])-delta)<1e-9
  c+=[fmt(f['effect'],3),'$['+fmt(f['low'],3)+','+fmt(f['high'],3)+']$']
 else:c+=['--','--']
 rows.append(c)
check('ablate',rows)
check('icn',[[n,size(x['variables']),size(x['constraints']),x['raised'],x['reduced'],fmt(x['saving'],3),fmt(x['gap'])] for n,x in zip(['FC','GC-Flow','MD-RLT'],read('incheon'))])
check('time',[[names[x['method']],x['prior_late']]+[fmt(x[k],3) for k in ('median_old','median_new','max_new')] for x in read('time_check')])
def cfg(i):
 code=format(i,'04b')
 x=v[code]
 return [r'\texttt{'+code+'}',x['proofs'],x['all_seeds'],fmt(x['mean_gap'],3),x['detailed']]
check('matrix',[cfg(i+8)+cfg(i) for i in range(7,-1,-1)])
t600_table=read('time_sensitivity_600/summary_table')
check('time_sensitivity_600/summary_table',[[x['method'],x['gap60'],x['gap600'],x['reduction'],x['cost_lower'],x['proofs']] for x in t600_table], 't600')
# Reconstruct the five bounded-method rows directly from the paired records.
# This prevents a stale hand-edited summary table from passing verification.
paired=read('time_sensitivity_600/paired_60_vs_600')
method_order=[('metric_rlt_auto','MD-RLT'),('karsu23_fc','FC'),('okur25_mip','OK-MIP'),('okur25_sg','OK-LR-SG'),('okur25_bundle','OK-LR-B')]
for config,label in method_order:
    rr=[r for r in paired if r['config']==config]
    assert len(rr)==72,(config,len(rr))
    assert len({(r['id'],r['seed']) for r in rr})==72
    assert all(abs(float(r['gap_60s'])-float(r['gap_600s'])-float(r['gap_reduction_pp']))<1e-9 for r in rr)
    gap60=fmt(sum(float(r['gap_60s']) for r in rr)/len(rr),3)
    gap600=fmt(sum(float(r['gap_600s']) for r in rr)/len(rr),3)
    reduction=fmt(sum(float(r['gap_reduction_pp']) for r in rr)/len(rr),3)
    lower=sum(float(r['ub_600s']) < float(r['ub_60s']) for r in rr)
    table_row=next(r for r in t600_table if r['method']==label)
    assert [table_row['gap60'],table_row['gap600'],table_row['reduction'],table_row['cost_lower'],table_row['proofs']]==[gap60,gap600,reduction,f'{lower}/72',str(sum(int(x['proof_600s']) for x in rr))],(label,table_row,[gap60,gap600,reduction,f'{lower}/72',str(sum(int(x['proof_600s']) for x in rr))])
rfh=read('time_sensitivity_600/runs600')
rfh=[r for r in rfh if r['config']=='karsu23_rfh']
assert len(rfh)==72
rfh_lower=sum(float(r['UB']) < float(r['prior_UB']) for r in rfh)
rfh_row=next(r for r in t600_table if r['method']=='RFH')
assert [rfh_row['gap60'],rfh_row['gap600'],rfh_row['reduction'],rfh_row['cost_lower'],rfh_row['proofs']]==['--','--','--',f'{rfh_lower}/72','--']
if source.is_file():
    labels=re.findall(r'\\label\{(tab:[^}]+)\}',tex)
    assert len(labels)==len(set(labels))==tex.count(r'\begin{table}')==13
    assert all(r'\ref{'+lab+'}' in tex for lab in labels)
    lit=tex.split(r'\label{tab:position}')[1].split(r'\end{table}')[0]
    assert len(re.findall(r'\\citet\{',lit))==6 and 'This study &' in lit
    print('position: seven rows and all table references checked structurally')
else:
    assert tex.count(r'\begin{table}')==12

def signed(x,r=2):
    v=fmt(x,r)
    if not float(v):return v.lstrip('-')
    return '$'+v+'$' if float(v)<0 else v
def ordered(name):
    t=read('controls/'+name)
    assert t[0]['group']=='All' and sum(int(x['N']) for x in t[1:5])==74
    return t[1:5]+t[:1]
check('controlLP',[[x['group'],x['N'],x['higher'],fmt(x['median_lift']).replace('-0.00','0.00')]+[fmt(x[k],3) for k in ['fc_build_s','md_build_s','fc_solve_wall_s','md_solve_wall_s']] for x in ordered('lp_summary')])
check('controlMIP',[[x['group'],fmt(x['fc_gap']),fmt(x['md_gap']),signed(x['change']),signed(x['saving'],3),x['fc_proof'],x['md_proof']] for x in ordered('mip_summary')])

init=[r for r in read('initialization/summary') if r['subset']=='All']
assert len(init)==4 and sum(int(r['runs']) for r in init)==888
check('init',[[lab,fmt(r['init_s'],3),fmt(r['initial'],3),fmt(r['refined'],3),fmt(r['final'],3),fmt(r['gap'],3),r['proof']] for lab,r in zip(['C0, standard start','C1, extra search only','C2, LP candidate only','C3, full $\\texttt{0000}$'],init)])
