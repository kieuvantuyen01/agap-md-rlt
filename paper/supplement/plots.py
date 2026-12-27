import statistics as st
from collections import defaultdict

def draw(S,paired,days,fac,methods,names):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 import numpy as np
 out=S.parent/'figures'
 out.mkdir(exist_ok=True)
 plt.rcParams.update({'font.size':9,'font.family':'serif','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True})
 colors=['#005F73','#BB481F','#674A8B','#347D3A','#655844']
 fig,axs=plt.subplots(1,2,figsize=(7.15,2.95),sharey=True)
 for ax,g,title in zip(axs,['K21','Sim38'],['K21 (48 schedules)','Sim38 (18 schedules)']):
  for j,m in enumerate(methods[:-1]):
   v=defaultdict(list)
   for r in paired:
    if r['group']==g and r['method']==m:v[r['id']].append(r['gap'])
   x=sorted(st.mean(z) for z in v.values())
   t=np.array(sorted(set(x+[0,100])))
   ax.step(np.log1p(t),100*np.searchsorted(x,t,'right')/len(x),where='post',color=colors[j],lw=1.6 if j==0 else 1.25,label=names[j],linestyle=['-','--','-.',':',(0,(5,2,1,2))][j])
  ticks=[0,1,3,10,30,100]
  ax.set_xticks(np.log1p(ticks),ticks)
  ax.set(xlim=(-.03,np.log1p(100)),ylim=(-2,104),xlabel='Mean gap threshold (%)',title=title)
  ax.grid(color='.90',lw=.6)
 axs[0].set_ylabel('Schedules at or below threshold (%)')
 fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=5,frameon=False)
 fig.tight_layout(rect=[0,0,1,.91])
 fig.savefig(out/'thresholds.pdf',bbox_inches='tight',metadata={'CreationDate':None})
 plt.close(fig)
 v=defaultdict(list)
 for r in days:v[r['id']].append(r)
 fig,ax=plt.subplots(figsize=(5.65,2.95))
 for j,p in enumerate(['10','30','50']):
  pts=[(i,tuple(st.mean(x[k] for x in group)/1000 for k in ('local_increase','transfer_saving'))) for i,group in v.items() if i.endswith(p)]
  xy=[z for i,z in pts]
  ax.scatter(*zip(*xy),color=colors[j],marker=['o','s','^'][j],s=34,edgecolor='white',linewidth=.55,label=r'$\pi=$'+str(int(p)/100))
  for i,(x,y) in pts:
   if y < x:
    label=i.replace('friday','Fri ').replace('sunday','Sun ').replace('monday','Mon ').replace('tuesday','Tue ').replace('wednesday','Wed ').replace('saturday','Sat ').replace('10','0.1').replace('30','0.3').replace('50','0.5')
    ax.annotate(label,(x,y),xytext=(4,-10),textcoords='offset points',fontsize=7,ha='left',va='top')
 ax.set(xlim=(0,ax.get_xlim()[1]*1.06),ylim=(0,ax.get_ylim()[1]*1.04),xlabel='Extra cost for arriving and departing passengers (thousands)',ylabel='Transfer savings (thousands)')
 ax.axline((0,0),slope=1,ls='--',color='.4',lw=1,label='Equal total cost')
 ax.grid(color='.90',lw=.6)
 ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,.99),columnspacing=1,frameon=False)
 fig.savefig(out/'passengers.pdf',bbox_inches='tight',metadata={'CreationDate':None})
 plt.close(fig)
