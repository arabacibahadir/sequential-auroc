from pathlib import Path
import numpy as np,pandas as pd,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
P=Path(__file__).resolve().parent
R=P.parents[1]/'experiments/sequential_auc/results'
def read(n):return pd.read_csv(R/'summary'/f'{n}.csv')
ink,blue,red,green,purple='#172D40','#155C9A','#BD481C','#007364','#755299'
mpl.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#A6B6BE','axes.titlelocation':'left','axes.titlesize':10,'axes.titleweight':'bold','axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'xtick.labelsize':9,'ytick.labelsize':9,'legend.frameon':False,'pdf.fonttype':42,'axes.axisbelow':True})
def save(k):
 if isinstance(k,int):k+=1
 title = 'Four-period rolling forecast' if k==1 else ('Weekly reference and correction ranges' if k==5 else f'Within-group AUROC - Figure {k}')
 for ext in ['pdf','png']:
  plt.savefig(P/'figures'/f'Figure{k}.{ext}',dpi=450,bbox_inches='tight',pad_inches=.09,metadata={'Title':title})
 (P/'preview').mkdir(exist_ok=True)
 plt.savefig(P/'preview'/f'Figure{k}.png',dpi=158,bbox_inches='tight',pad_inches=.12)
 plt.close()
def legend(f,a,n=4):f.legend(*a.get_legend_handles_labels(),loc='lower center',ncol=n,fontsize=9.5,bbox_to_anchor=(.5,-.02))
from matplotlib.patches import Rectangle
fig,a=plt.subplots(figsize=(7.65,3.6))
fig.subplots_adjust(0,0,1,1)
a.set(xlim=(0,780),ylim=(0,367));a.axis('off')
muted='#52697B';rule='#CBD6DF'
def text(x,y,s,c=ink,sz=10,weight='normal',align='left'):
 a.text(x,y,s,color=c,fontsize=sz,weight=weight,ha=align,va='center')
def line(x,y,u,v,c=rule,lw=.75,ls='-'):
 a.plot([x,u],[y,v],color=c,lw=lw,ls=ls,solid_capstyle='butt')
def box(x,y,w,h,fc,ec='none',lw=1):
 a.add_patch(Rectangle((x,y),w,h,facecolor=fc,edgecolor=ec,lw=lw))
xs=np.arange(8)*40+202
for x,h in [(0,'Observation'),(182,'Outcome history'),(534,'Forecast'),(685,'Pair credit')]:
 text(x,345,h,sz=10.4,weight='bold')
line(0,325,775,325,ink,1.1)
for x1,x2,word in [(184,340,'Shared past'),(344,500,'Continuation')]:
 text((x1+x2)/2,304,word,muted,9,align='center');line(x1,290,x2,290)
for x,t in zip(xs,['i−4','i−3','i−2','i−1','i','i+1','i+2','j']):
 text(x,272,t,ink if t in ['i','j'] else muted,9,'bold' if t in ['i','j'] else 'normal','center')
line(342,290,342,62,muted,.85,'--')
for y in [190,121]:line(0,y,775,y)
for r,(name,sub,ys,col,light,score,credit,kind) in enumerate([
 ('Early event','Original path',[0,0,0,1,1],blue,'#E6F0FA',.25,'','Reference'),
 ('A    Later non-event','Original path',[0,0,0,1,1,0,0,0],blue,'#E6F0FA',.50,'0','Discordant'),
 ('B    Later non-event','Replica path',[0,0,0,1,0,0,0,0],green,'#DFF2ED',.25,'½','Tie')]):
 y=225-69*r
 text(0,y+9,name,ink,9.5,'bold');text(0,y-11,sub,col,9)
 start=len(ys)-5
 box(xs[start]-18,y-19,156,38,light)
 line(xs[start]-18,y-19,xs[start]+138,y-19,col,1.6)
 for t,v in enumerate(ys):
  x=xs[t];target=t==len(ys)-1
  if target:box(x-16,y-19,32,38,col)
  c='white' if target else (red if t==4 else ink if t>=start else '#8695A1')
  text(x,y,str(v),c,11,'bold' if target or t==4 else 'normal','center')
  if t==4 and r>0:box(x-13,y-14,26,28,'none',red,1.15)
 text(535,y+8,f'{int(4*score)}/4 = {score:.2f}',col,10.3,'bold')
 for b in range(4):box(535+b*25,y-13,22,7,col if b<4*score else '#DFE6EB')
 if r:
  text(727,y+9,credit,ink,13,'bold','center');text(727,y-12,kind,muted,9,align='center')
 else:text(727,y,'—',muted,12,align='center')
line(0,51,775,51,ink,1.05)
for x,fc,ec,lab in [(0,'#E6F0FA','none','Four-period window'),(275,blue,'none','Scored outcome'),(510,'none',red,'Early value in window')]:
 box(x,13,15,15,fc,ec,1.25);text(x+24,20,lab,ink,9.2)
save(0)
fig,ax=plt.subplots(1,2,figsize=(7.3,4.1),sharey=True)
d=pd.read_csv(R/'theory/closed_form.csv')
for a,s,x,tt in zip(ax,['rolling','beta11'],['T','burn'],['A   Rolling frequency, m = 12','B   Posterior mean, T = 13']):
 a.set_title(tt);a.grid(axis='y',alpha=.22);a.axhline(.5,color=ink,ls='--',lw=1)
 for p,c,m in zip([.03,.1,.3,.5],[red,green,blue,purple],'os^D'):
  z=d[(d.scorer==s)&(d.p==p)&((d.memory==12) if s=='rolling' else (d['T']==13))].sort_values(x)
  a.plot(range(len(z)),z.theta_A,marker=m,color=c,ms=4,label=f'p = {p:.2f}')
 a.set_xticks(range(len(z)),z[x].astype(int));a.set_xlabel('Evaluation periods' if x=='T' else 'Prior observations');a.set_ylim(0,.57);a.text(.02,.945,'Replica reference = 0.50',ha='left',va='center',fontsize=8.5,transform=a.transAxes,color=muted)
ax[0].set_ylabel('Realized concordance');legend(fig,a);fig.subplots_adjust(bottom=.235,wspace=.13);save(1)
d=read('elr_synthetic_labels');v=read('elr_synthetic_labels_coverage');assert d.config.equals(v.config)
fig,ax=plt.subplots(1,2,figsize=(7.4,7.15),sharey=True)
for a,dat,cols,tt in zip(ax,[d,v],[['naive','rhr_pool','elr_lrq','elr_oracle'],['naive','rhr_pool','elr_lrq']],['A   Mean absolute bias','B   Interval coverage']):
 a.set_title(tt);a.grid(axis='x',alpha=.25)
 for i in range(0,13,2):a.axhspan(i-.5,i+.5,color='#F0F4F7',zorder=-3)
 for j,(col,c,m,l) in enumerate(zip(cols,[red,green,blue,purple],'^soD',['Standard','RHR pool','ELR logistic','ELR oracle'])):
  a.scatter(dat[col],np.arange(13)+(j-(len(cols)-1)/2)*.215,s=20,color=c,marker=m,label=l)
ax[0].set_xscale('log');ax[0].set_xlim(.00018,.32);ax[0].set_xticks([.001,.01,.1],['0.001','0.01','0.10']);ax[0].set_yticks(range(13),['S1   .03 / 13','S1   .03 / 26','S1   .03 / 52','S1   .10 / 26','S1   .30 / 26','S2   Groups','S3   Beta','S4   Negative','S4   Positive','S5   Logistic','S6   26 periods','S6   52 periods','S7   Regime'])
ax[1].axvline(.95,ls='--',color=ink,lw=1,zorder=1);ax[1].set_xticks([0,.25,.5,.75,1],['0%','25%','50%','75%','100%']);ax[1].set_xlim(0,1.04);ax[1].set_ylim(12.55,-.55);fig.subplots_adjust(left=.16,bottom=.14,wspace=.1);legend(fig,ax[0]);save(2)
kinds=['lr','hgb','mlp']
e=read('real_memory_profiles');e=e[e.tag.str.endswith('_A_gt')].copy();e['dataset']=e.tag.str.split('_').str[0]
both=pd.concat([e,read('confirm_profiles')])
names={'Ausgrid3':'Ausgrid year 3','London2':'London part 2'}
ranges=[]
def profile(a,name,m):
 z=both[(both.dataset==name)&(both.memory==m)]
 a.axvspan(1.5,m+.5,color='#E8F0F6');a.axvline(m+.5,color='#7F97A9',lw=.9)
 a.axhline(0,color=ink,lw=.85);a.grid(axis='y',alpha=.2)
 for kind,c,ls in zip(kinds,[blue,red,green],['-','--',(0,(1,1.25))]):
  r=z[z.kind==kind].sort_values('gap')
  a.plot(r.gap,r['diff'],lw=1.65,ls=ls,c=c,label=kind.upper())
 low,high=z['diff'].min(),z['diff'].max()
 if m==26:
  floor,ceiling=-.065,.055
  ticks=[-.05,-.025,0,.025,.05]
 else:
  floor=-.05 if low>=-.048 else (-.1 if low>=-.098 else -.13)
  ceiling=.05
  ticks=[-.05,-.025,0,.025,.05] if floor==-.05 else ([-.13,-.1,-.05,0,.05] if floor==-.13 else [-.1,-.05,0,.05])
 a.set_xlim(1.5,z.gap.max()+.5)
 a.set_yticks(ticks);a.set_ylim(floor,ceiling)
 a.tick_params(axis='both',labelsize=7.9,pad=2,length=2.5)
 a.set_xticks([2,4,8,12,15] if name.startswith('London') else ([2,8,16,24,32,39] if m<26 else [2,6,10,14,18,22,26,30,34,39]))
 assert z['diff'].between(floor,ceiling).all()
 assert len(z)==3*(z.gap.max()-1)
 ranges.append((name,m,len(z),low,high,floor,ceiling))
for k,ds in [(3,['Ausgrid','London','ECL']),(5,['Ausgrid3','London2'])]:
 h=len(ds)*2.58+1
 fig,ax=plt.subplots(len(ds),3,figsize=(7.6,h),sharey=False)
 for i,name in enumerate(ds):
  for j,m in enumerate([4,8,12]):
   a=ax[i,j];profile(a,name,m)
   if not i:a.set_title(f'{m}-week window',loc='center')
   if not j:a.set_ylabel(names.get(name,name)+'\nΔAUROC',weight='bold',fontsize=10)
 fig.subplots_adjust(left=.133,right=.99,top=1-.35/h,hspace=.24,wspace=.43,bottom=.95/h)
 fig.text(.56,.48/h,'Pair gap (weeks)',ha='center');legend(fig,a);save(k)
fig,ax=plt.subplots(3,1,figsize=(7.3,8.15),sharey=True)
for a,name in zip(ax,['Ausgrid','Ausgrid3','ECL']):
 profile(a,name,26);a.set_title(names.get(name,name));a.set_ylabel('ΔAUROC')
fig.subplots_adjust(top=.94,hspace=.45,bottom=.15);ax[-1].set_xlabel('Pair gap (weeks)');legend(fig,a);save('A1')
pd.DataFrame(ranges,columns=['dataset','weeks','points','minimum','maximum','axis_min','axis_max']).to_csv(P/'audit/axis_limits.csv',index=False)
d=read('elr_band_coverage');assert len(d)==54 and (d.naive<d.truth).all() and d.groupby('rho').covered.sum().tolist()==[26,1]
fig,ax=plt.subplots(1,2,figsize=(7.6,6.8),sharex=True,sharey=True)
for a,(rho,z) in zip(ax,d.groupby('rho')):
 z=z.sort_values(['dataset','kind','seed']);y=np.arange(27)
 a.set_title(('A   Independent' if rho==0 else 'B   Persistent')+f'   ({z.covered.sum()}/27)')
 a.axvline(0,color=ink,lw=.8,ls='--');a.axhspan(8.5,17.5,color='#F0F4F7');a.grid(axis='x',alpha=.25)
 for boundary in np.arange(2.5,26,3):a.axhline(boundary,c='#CCD8DF',lw=.6,zorder=-1)
 a.hlines(y,z.band_lo,z.band_hi,color=green,lw=2.2,label='Correction range');a.scatter(z.naive,y,color=red,s=20,marker='^',label='Standard');a.scatter(z.truth,y,color=ink,edgecolors='white',lw=.5,s=28,label='Weekly reference',zorder=4)
 a.set_yticks([1,4,7,10,13,16,19,22,25],[f'{n}   {k}' for n in z.dataset.unique() for k in ['HGB','LR','MLP']]);a.set_ylim(26.6,-.6);a.set_xlabel('ΔAUROC');a.set_xticks([-.12,-.08,-.04,0,.04])
fig.subplots_adjust(wspace=.08,bottom=.17,left=.19);legend(fig,a);save(4)
ds=['Ausgrid3','London2'];d=read('confirm_K3');assert len(d)==24
fig,ax=plt.subplots(1,2,figsize=(7.35,4.2),sharex=True,sharey=True)
for a,name,tt in zip(ax,ds,['A   Ausgrid year 3','B   London part 2']):
 a.set_title(tt);a.axvline(0,color=ink,ls='--',lw=.9);a.grid(axis='x',alpha=.22)
 for i,kind in enumerate(kinds):
  for j,model in enumerate(['lr','hgb']):
   z=d[(d.dataset==name)&(d.kind==kind)].set_index('estimator')['diff'];xx=[z[f'elr_xf_{model}F{u}'] for u in [2,4]]
   y=i*3+j;a.plot(xx,[y,y],color='#9DAFBD',lw=2.25)
   for x,c,m,l in zip(xx,[red,blue],'oD',['Auxiliary F2','Auxiliary F4']):a.plot(x,y,marker=m,color=c,ms=6,ls='',label=l if i+j==0 else None)
 a.set_yticks([0,1,3,4,6,7],[k.upper()+'  /  '+m for k in kinds for m in ['LR','HGB']]);a.set_ylim(7.6,-.6);a.set_xlabel('ELR ΔAUROC');a.set_xticks([-.02,-.01,0,.01])
fig.subplots_adjust(bottom=.25,wspace=.08);legend(fig,a);save(6)
ds=['Ausgrid','Ausgrid3','London','London2','ECL'];rows=[]
for name in ds:
 path=R/'real'/(name+'_A_gt_elr')
 v=pd.read_csv(path/'summary.csv').query("estimator=='naive'").set_index('scorer').join(pd.read_csv(path/'brier.csv').set_index('scorer'))
 for seed in [101,202,303]:
  suf='' if seed==101 else f'_s{seed}'
  t=v.loc['mlp_F3m12'+suf,['value_le14','logloss','brier']]-v.loc['mlp_F2'+suf,['value_le14','logloss','brier']]
  rows.append([name,seed,*t])
d=pd.DataFrame(rows,columns=['panel','seed','auc','logloss','brier']);d.to_csv(P/'audit/mlp_seeds.csv',index=False);print(d)
fig,ax=plt.subplots(1,3,figsize=(7.5,4.2),sharey=True)
for a,met,tt,f in zip(ax,['auc','logloss','brier'],['A   ΔAUROC','B   ΔLog loss × 10³','C   ΔBrier × 10³'],[1,1000,1000]):
 a.set_title(tt,fontsize=10);a.axvline(0,ls='--',color=ink,lw=.8);a.grid(axis='x',alpha=.22)
 for i,(seed,z) in enumerate(d.groupby('seed')):
  a.scatter(z[met]*f,np.arange(5)+(i-1)*.17,color=[ink,green,red][i],marker='os^'[i],s=24,label=f'Seed {seed}')
 a.set_yticks(range(5),['Ausgrid','Ausgrid year 3','London','London part 2','ECL']);a.set_ylim(4.5,-.5)
fig.subplots_adjust(left=.21,bottom=.19,wspace=.22);legend(fig,a);save(7)
d=read('e7_variants')
fig,axes=plt.subplots(3,2,figsize=(7.5,6.6),sharex='row',sharey=True)
for i,name in enumerate(['Ausgrid','London','ECL']):
 for j,q in enumerate(['Q48','Q812']):
  a=axes[i,j];a.axvline(0,color=ink,lw=.85,ls='--');a.grid(axis='x',alpha=.22)
  a.set_title(name+'    '+['Q(4, 8)','Q(8, 12)'][j])
  for k,kind in enumerate(kinds):
   z=d[(d.dataset==name)&(d.kind==kind)].set_index('variant').loc[['q95','q97 (primary)','q99','frozen 720 h']]
   if i<2:assert (z[q+'_hi']<0).all()
   a.errorbar(z[q],np.arange(4)+(k-1)*.22,xerr=[z[q]-z[q+'_lo'],z[q+'_hi']-z[q]],fmt='os^'[k],ms=4,color=[blue,red,green][k],lw=1.2,label=kind.upper())
  lim={'London':(-.12,.012),'Ausgrid':(-.06,.015),'ECL':(-.012,.012)}[name]
  ticks={'London':[-.12,-.09,-.06,-.03,0],'Ausgrid':[-.06,-.04,-.02,0],'ECL':[-.01,-.005,0,.005,.01]}[name]
  panel=d[d.dataset==name]
  assert panel[q+'_lo'].min()>lim[0] and panel[q+'_hi'].max()<lim[1]
  a.set_xticks(ticks);a.set_xlim(lim);a.tick_params(axis='x',labelsize=8.5)
  a.set_yticks(range(4),['95th','97th','99th','Frozen 97th']);a.set_ylim(3.55,-.55)
fig.subplots_adjust(wspace=.13,hspace=.56,bottom=.16);legend(fig,a);fig.text(.5,.065,'Adjacent-window contrast (AUROC units)',ha='center');save(8)
