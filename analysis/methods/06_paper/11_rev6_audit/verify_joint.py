"""Outward-rounded interval Horner check for the joint audit, conditional on stored log ratios."""
from pathlib import Path
import numpy as np,pandas as pd
O=Path(__file__).resolve().parent
g=pd.read_csv(O.parents[1]/'01_inputs/data/monthly_master.csv',float_precision='round_trip')
j=pd.read_csv(O/'joint_audit.csv')
def certify(x):
 # For k >= 64 and lambda <= 1/2 the residual in the FULL polynomial is bounded
 # by 2^-63 max |x|, including finite histories shorter than 64 months.
 tail=np.nextafter(np.ldexp(max(abs(x)),-63),np.inf)
 X=np.lib.stride_tricks.sliding_window_view(np.pad(x,(63,0)),64)
 flags=np.zeros(len(x),np.int8)
 ix=np.arange(len(x));a=np.zeros(len(x));b=a+.5
 for depth in range(45):
  lo=np.zeros(len(a));hi=lo.copy()
  for c in X[ix].T:
   lo=np.nextafter(np.nextafter(lo*np.where(lo<0,b,a),-np.inf)+c,-np.inf)
   hi=np.nextafter(np.nextafter(hi*np.where(hi>0,b,a),np.inf)+c,np.inf)
  neg=hi < -tail;pos=lo>tail
  flags[ix[neg]]|=1;flags[ix[pos]]|=2
  rem=~(neg|pos)&(flags[ix]!=3)
  if not rem.any():break
  mid=(a[rem]+b[rem])*.5
  ix=np.tile(ix[rem],2);a,b=np.r_[a[rem],mid],np.r_[mid,b[rem]]
 else:raise ArithmeticError('unresolved sign')
 assert flags.min()>0
 return flags
rows=[]
for basin,frame in g.groupby('Basin_ID',sort=False):
 q=frame.Observed_Runoff_Rate.to_numpy()
 V=frame.Annual_Water_Use.to_numpy()
 B=frame.Accounting_Offset.to_numpy()+V/(86400*frame.Days_In_Year.to_numpy())
 Q=frame.Instream_Flow_Requirement.to_numpy()
 domain={e:certify(np.log(q/(B+e*Q))) for e in [-.2,-.1,0,.1,.2]}
 for e in [0,.1,.2]:
  neg=domain[-e]==1;pos=domain[e]==2
  assert not (neg&pos).any()
  counts=[sum(neg),sum(pos),sum(~(neg|pos))]
  if e:
   assert counts==j[(j.Basin==basin)&(j.e==e)].iloc[0,2:5].tolist()
  rows.append([basin,e,*counts])
df=pd.DataFrame(rows,columns=['Basin','e','Negative','Nonnegative','Variable'])
df.to_csv(O/'joint_verified.csv',index=False,encoding='utf-8-sig')
print(df.groupby('e').sum(numeric_only=True))
