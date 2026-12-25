import numpy as np,pandas as pd,zipfile
def prepare():
 z=zipfile.ZipFile('aus.zip')
 a=[]
 for year,fmt in [('2010-2011','%d-%b-%y'),('2011-2012','%d/%m/%Y')]:
  df=pd.read_csv(z.open('Solar home '+year+'.csv'),skiprows=1,encoding='latin1',low_memory=False)
  df=df[df['Consumption Category']=='GC'].copy()
  df.date=pd.to_datetime(df.date,format=fmt)
  assert not df.duplicated(['Customer','date']).any()
  df=df.set_index(['date','Customer']).iloc[:,3:51]
  print(df.columns[[0,-1]],df.shape)
  a.append(df.unstack().to_numpy().reshape(-1,48,300))
 au=np.concatenate(a)
 assert len(au)==731
 valid=np.isfinite(au).all((0,1))
 print('valid AU',valid.sum())
 au=au[:,:,valid].reshape(len(au),24,2,-1).sum(2)
 uk=np.stack([np.fromstring(line.strip().split('\t')[1][1:-1],sep=',') for line in open('london.tsv')],1).reshape(365,24,2,-1).sum(2)
 pt=pd.read_csv('../budget_validation/Electricity.train.csv').iloc[22:,1:].to_numpy()
 pt=pt[:len(pt)//24*24].reshape(-1,24,321)
 for name,x in [('ECL',pt),('Ausgrid',au),('London',uk)]:
  print(name,x.shape,x.min(),x.max(),np.mean(x==0))
  assert np.isfinite(x).all()
  np.save(name+'.npy',x)
if __name__=='__main__':prepare()
