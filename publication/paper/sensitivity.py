from pathlib import Path
import sys
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent
ROOT=P.parents[1]/"experiments/sequential_auc"
sys.path.insert(0,str(ROOT))
from sauc.bootstrap import week_multiplicity
R=ROOT/"results"
def compute():
    rows=[]
    for ds in ['Ausgrid3','London2']:
        z=np.load(R/'real'/f'{ds}_A_gt_elr/arrays.npz')
        y,a,c=z['y'].astype(float),z['act'].astype(float),z['cluster']
        T=len(y)
        C=c.max()+1
        rng=np.random.default_rng(20261221)
        w=rng.multinomial(C,np.ones(C)/C,2000)
        v=week_multiplicity(rng,T,2000,4)
        def agg(x):
            return np.array([np.bincount(c,r,minlength=C) for r in x])
        def ll(m):
            p=z['s_'+k+'_'+m].astype(float).clip(1e-6,1-1e-6)
            return -a*(y*np.log(p)+(1-y)*np.log(1-p))
        for k in ['lr','hgb','mlp']:
            n,d=agg(ll('F3m12')-ll('F2')),agg(a)
            boots=((v@n)*w).sum(1)/((v@d)*w).sum(1)
            rows.append([ds,k,n.sum()/d.sum(),*np.quantile(boots,[.025,.975])])
    loss=pd.DataFrame(rows,columns=['dataset','kind','diff','lo','hi'])
    rows=[]
    for rho in ['0.7','0']:
        for f in sorted((R/'real').glob('*null*_p'+rho+'_elr_lite/tensors.npz')):
            with np.load(f) as z:
                for k in ['lr','hgb','mlp']:
                    for est in ['truthB','naive']:
                        def curve(m):
                            n,d=[z[f'{k}_F3m{m}|{est}|{x}'].astype(float).sum(0) for x in ['num','den']]
                            return np.array([n.diagonal(i).sum()/d.diagonal(i).sum() for i in range(5,15)])
                        t=curve(12)-curve(4)
                        rows.append([rho,f.parent.name,k,est,t[:8].mean()-t[8:].mean()])
    q=pd.DataFrame(rows,columns=['rho','run','kind','est','Q'])
    lag=pd.read_csv(R/'summary/e9_feedback.csv').pivot(index=['dataset','kind'],columns='lag',values='corr')
    lag['mean248']=lag[[2,4,8]].mean(axis=1)
    lag['mean1248']=lag[[1,2,4,8]].mean(axis=1)
    return loss,q,lag.reset_index()
if __name__=='__main__':
    for name,t in zip(['loss','q','lag'],compute()):
        t.to_csv(P/'audit'/f'v7_{name}.csv',index=False)
