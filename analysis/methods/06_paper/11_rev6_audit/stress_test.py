"""Optional audit-only tests. First import reruns audit.py. No model selection."""
from audit import *
from zipfile import ZipFile
import hashlib,io
from xml.etree import ElementTree as ET
rows=[];bridge=[]
for row in par.itertuples():
 b=row.Basin_ID;g=d[d.Basin_ID==b].sort_values('Date')
 q=g.Observed_Runoff_Rate.to_numpy()
 B=g.Demand_Rate_Conserving.to_numpy()
 Q=row.Q;x=np.log(q/B)
 geo0=geom(x)
 for e in [.1,.2]:
  # At fixed lambda the score decreases with the shift in requirement.
  # The lowest and highest possible reference rates thus enclose ALL shifts.
  low=geom(np.log(q/(B-e*Q)));high=geom(np.log(q/(B+e*Q)))
  neg=low=='Negative';non=high=='Nonnegative'
  assert np.all(~neg|(geo0=='Negative')) and np.all(~non|(geo0=='Nonnegative'))
  rows.append(dict(Basin=b,e=e,AlwaysNegative=sum(neg),AlwaysNonnegative=sum(non),Variable=sum(~(neg|non)),NewlyVariable=sum((geo0!='Variable')&~(neg|non)),BaseNegLost=sum((geo0=='Negative')&~neg)))
 z0=old(x,row.a,row.c);z1=z0.copy();z1[:2]=[x[0],x[1]+row.a*x[0]]
 z2=np.convolve(x,[1,.5,.25])[:480];z3=sm(x)
 for i,z in enumerate((z0,z1,z2,z3)):
  bridge.append(dict(Basin=b,Stage=i,Count=sum(z<0),Lost=sum((last<0)&(z>=0)) if i else 0,Added=sum((last>=0)&(z<0))if i else 0))
  last=z
save(rows,'joint_audit');save(bridge,'algorithm_bridge')
print(pd.DataFrame(rows).groupby('e').sum(numeric_only=True))
print(pd.DataFrame(bridge).groupby('Stage').sum(numeric_only=True))
p=load(A/'common_cells.csv').query('p==0 and Probe<=0.5')
for k in ('Months','MeanDuration'):
 for z in p.groupby(['Left','Right','Probe']):
  y=z[1].set_index('Basin')[k]
  assert len(y)==6 and y.nlargest(2).iloc[0]>y.nlargest(2).iloc[1] and y.idxmax()=='Dongjiang' and y.idxmin()=='Beijiang' and y.nsmallest(2).iloc[0]<y.nsmallest(2).iloc[1]
print('Common evaluation points',len(p)//6)
