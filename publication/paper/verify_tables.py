from pathlib import Path
import re, numpy as np,pandas as pd, json
P=Path(__file__).resolve().parent
R=P.parents[1]/'experiments/sequential_auc/results'
def d(n):return pd.read_csv(R/'summary'/f'{n}.csv')
s=(P/'tables.md').read_text()
tabs={i:[r.strip('|').split('|') for r in re.search(r'(?m)^Table '+str(i)+r'\..*?\n\n((?:\|.*\n)+)',s)[1].splitlines()[2:]] for i in range(1,12)}
loss=pd.read_csv(P/'audit/v7_loss.csv')
qs=pd.read_csv(P/'audit/v7_q.csv',dtype={'rho':str})
lags=pd.read_csv(P/'audit/v7_lag.csv').rename(columns={'1':1})
assert len(qs)==108
for rho,est,neg in [('0.7','truthB',27),('0','truthB',13),('0.7','naive',27),('0','naive',27)]:
 vals=qs.query('rho==@rho and est==@est').Q
 assert len(vals)==27 and (vals<0).sum()==neg
 if rho=='0.7' and est=='truthB':assert np.allclose([vals.min(),vals.max()],[-.0694,-.0054],atol=.00005)
assert (lags[1]<0).all() and (lags.mean248>0).sum()==12 and (lags.mean1248>0).sum()==9
assert (loss.lo<0).all() and (loss.hi>0).all()
N=0
def chk(i,r,c,vals):
 global N
 x=re.findall(r'[+−-]?\d+\.\d+',tabs[i][r][c])
 assert len(x)==len(vals),(i,r,c,x,vals)
 for a,b in zip(x,vals):
  N+=1
  assert abs(float(a.replace('−','-'))-b)<=0.50001*10**(-len(a.split('.')[1])),(i,r,c,a,b)
for j,p in enumerate([.03,.1]):
 t=pd.read_csv(R/'theory/closed_form.csv');b=pd.read_csv(R/'theory/brier_vs_auc.csv')
 for i,m in enumerate([4,8,12]):chk(1,i,2+j*2,t[(t.p==p)&(t.scorer=='rolling')&(t['T']==13)&(t.memory==m)].theta_A)
 for i,(_,r) in enumerate(b[b.p==p].iterrows()):
  chk(1,i+2,3+j*2,[r.brier]);chk(1,i+2,2+j*2,[r.theta_A])
for i,row in enumerate([1,5,6,7,8,9,10,12]):
 for j,c in enumerate(['naive','rhr_pool','elr_oracle','elr_markov','elr_lrq','elr_pool']):chk(2,i,j+1,[d('elr_synthetic_labels').iloc[row][c]])
for i,row in enumerate([1,3,2,0]):
 for j,c in enumerate(['naive','rhr_pool','elr_oracle','elr_lrF2']):chk(3,i,j+1,[d('elr_synthetic_contrasts').iloc[row][c]])
ds=['Ausgrid','London','ECL','Ausgrid3','London2']
for j,name in enumerate(ds):
 for k,kind in enumerate(['lr','hgb','mlp']):
  i=j*3+k
  if j<3:
   r=d('e7_variants').query("dataset==@name and kind==@kind and variant=='q97 (primary)'").iloc[0]
   chk(4,i,2,[r.auc_diff,r.auc_lo,r.auc_hi]);chk(4,i,3,[r.ll_diff,r.ll_lo,r.ll_hi])
   for u,m in enumerate([4,8]):
    tag=name+'_A_gt';end=m+4
    q=d('real_memory_Q').query('tag==@tag and kind==@kind and m1==@m and m2==@end').set_index('interval')
    chk(5,i,2+2*u,[q.loc['cluster','Q'],*q.loc['cluster',['lo','hi']]]);chk(5,i,3+2*u,q.loc['twoway',['lo','hi']])
  else:
   i-=9
   r=d('confirm_K2').query('dataset==@name and kind==@kind').iloc[0]
   chk(8,i,4,[r.auc_diff,r.auc_lo,r.auc_hi]);chk(8,i,5,[r.logloss_diff,r.ll_lo,r.ll_hi])
   for u,m in enumerate([4,8]):
    q=d('confirm_K1').query('dataset==@name and kind==@kind and m1==@m').iloc[0]
    chk(8,i,2+u,[q.Q,q.lo,q.hi])
  lag=lags.query('dataset==@name and kind==@kind').iloc[0]
  for col,key in enumerate([1,'mean248','mean1248'],2):chk(9,j*3+k,col,[lag[key]])
  if j<3:
   f=d('real_rhr_contrasts').query("tag==@tag and kind==@kind and fs=='F7' and interval=='cluster'").set_index('estimator')
   for col,est in enumerate(['naive','rhr_pool'],2):chk(10,i,col,f.loc[est,['contrast','lo','hi']])
  else:
   l=loss.query('dataset==@name and kind==@kind').iloc[0]
   assert abs(l['diff']-r.logloss_diff)<1e-10
   chk(11,i,2,[r.logloss_diff]);chk(11,i,3,[r.ll_lo,r.ll_hi]);chk(11,i,4,[l.lo,l.hi])
  chk(9,j*3+k,5,[d('real_memory_Q').query("tag==@tag and kind==@kind and m1==4 and m2==8 and interval=='cluster'").Q.iloc[0] if j<3 else d('confirm_K1').query('dataset==@name and kind==@kind and m1==4').Q.iloc[0]])
 if j<3:
  for u,nu in enumerate(['pool','xf_lrF4']):
   tag=name+'_A_gt_elr';null=name+'_A_gt_null1_elr'
   a=d('real_persistence').query('tag==@tag and nuisance==@nu').set_index('lag')
   for lag,c in [(1,2),(4,4)]:chk(6,j*2+u,c,a.loc[lag,['rho','lo','hi']])
   chk(6,j*2+u,3,d('real_persistence').query('tag==@null and nuisance==@nu and lag==1').rho)
for j,(rho,t) in enumerate(d('elr_band_coverage').groupby('rho')):
 for i,c in enumerate(['truth','naive']):chk(7,i,j+1,[t[c].min(),t[c].max()])
 for i,c in enumerate(['err_rhr_pool','err_elr_xf_lrF2','err_elr_xf_lrF4','err_naive']):chk(7,i+4,j+1,[t[c].mean()])
 assert (t.band_lo<0).all() and (t.band_hi>0).all() and t.covered.sum()==[26,1][j]
from decimal import Decimal, ROUND_HALF_UP
for j,prob in enumerate(['0.03','0.10']):
 p=Decimal(prob)
 for i,m in enumerate([4,8]):
  b=(p*(1-p)*(1+Decimal(1)/m)).quantize(Decimal('0.0001'),rounding=ROUND_HALF_UP)
  chk(1,i,3+2*j,[float(b)])
print(N,'numeric comparisons')
k=d('confirm_K1_twoway')
assert len(k)==12 and (k.hi<0).all()
e=d('synthetic_labels_estimators').query("estimator=='rhr_pool'").set_index(['config','scorer']).bias.abs()
assert [round(e[c,'beta'],3) for c in ['S4pos_T26','S4neg_T26']]==[.071,.018]
for c in ['S4pos_T26','S4neg_T26','S5_T26']:assert e[c].max()>.01
for c in ['S6_T26','S6_T52','S7_T26']:assert e[c].max()<.01
g=d('confirm_profiles').query("dataset=='Ausgrid3' and gap>28 and memory<26")
assert (g.gap.min(),g.gap.max())==(29,39)
g=g.groupby(['memory','kind'])['diff'].mean()
assert [round(x,3) for x in [g[[8,12]].min(),g[[8,12]].max(),g[4].min(),g[4].max()]]==[-.067,-.040,-.013,.001]
print('Section 5.1 and 6.5 statements verified')
