"""Independent audit of published counts. Run from any directory with Python, pandas, NumPy, SciPy."""
from pathlib import Path
import numpy as np,pandas as pd, scipy,sys
from scipy.stats import t,rankdata,norm
from scipy.signal import lfilter
O=Path(__file__).resolve().parent
R=O.parents[1]; A=R/'05_results/0cd7fb9a9b10';M=R/'02_models/final_v1/8241e124c7ba'
def load(f):return pd.read_csv(f,float_precision='round_trip')
def save(x,f):pd.DataFrame(x).to_csv(O/(f+'.csv'),index=False,encoding='utf-8-sig')
d=load(R/'01_inputs/data/monthly_master.csv');par=load(R/'01_inputs/data/basin_parameters.csv')
m=load(M/'monthly.csv')
s=load(O.parent/'02_ssi/16e6cb84e4cb/monthly.csv')
sec=load(A/'sector_year.csv').query("Model=='P0_50'")
reg=load(A/'regression.csv').query("Model=='P0_50' and Spec=='Level' and Response=='ExtraMonths'").set_index('Basin')
tr=load(A/'trend.csv').query("Model=='P0_50' and Block==3").set_index(['Basin','Metric'])
assert len(d)==2880 and d.Basin_ID.nunique()==6
def sm(x,l=.5):return lfilter([1],[1,-l],x)
def runs(a):return np.count_nonzero(a & ~np.r_[False,a[:-1]])
def old(x,a,c):
 z=np.r_[0.,0.,x[2:]+a*x[1:-1]+c*x[:-2]]
 return np.where(z>2,z/2,z)
def labels(lo,hi):return np.where(hi<0,'Negative',np.where(lo>=0,'Nonnegative','Variable'))
# Independent numerical sign check. For each interval use a Lipschitz bound
# for the prefix and a geometric upper bound on the entire omitted tail.
def geom(z):
 k=np.arange(60);lags=np.lib.stride_tricks.sliding_window_view(np.pad(z,(59,0)),60)[:,::-1].copy()
 rem=max(abs(z))*2**(-59)
 limits=np.abs(lags)@(k*.5**(k-1))
 low=z.copy();high=z.copy()
 stack=[(0.,.5,np.arange(len(z)),0)]
 while stack:
  a,b,ix,depth=stack.pop()
  mid=(a+b)/2
  val=lags[ix]@(mid**k)
  low[ix]=np.minimum(low[ix],val);high[ix]=np.maximum(high[ix],val)
  rad=limits[ix]*(b-a)/2+rem+1e-13*(abs(val)+max(abs(z)))
  need=ix[(abs(val)<=rad)&~((low[ix]<0)&(high[ix]>=0))]
  if len(need):
   if depth>48:raise ValueError('unresolved interval')
   stack.extend([(a,mid,need,depth+1),(mid,b,need,depth+1)])
 return labels(low,high)
def ssi(x):
 out=np.full(480,np.nan)
 for i in range(12):
  ix=np.flatnonzero((np.arange(480)%12==i)&np.isfinite(x))
  out[ix]=norm.ppf((rankdata(x[ix])-.44)/(len(ix)+.12))
 return out
def match(a,b):
 n=a.sum()
 if not n:return 0.
 lim=np.sort(b)[n-1];tie=(b==lim)
 return a[b<lim].sum()+a[tie].sum()*(n-(b<lim).sum())/tie.sum()
rng=np.random.default_rng(71209)
perm=np.vstack([np.arange(39),*[np.arange(39).reshape(13,3)[rng.permutation(13)].ravel() for _ in range(4999)]])
ii,jj=np.triu_indices(39,1)
def trend(x):
 y=x[perm]
 mk=np.abs(np.sign(y[:,jj]-y[:,ii]).sum(axis=1))
 pk=np.abs(np.cumsum((2*rankdata(x)-40)[perm],axis=1)[:,:-1]).max(axis=1)
 return [np.median((x[jj]-x[ii])/(jj-ii))*10,(mk>=mk[0]).mean(),(pk>=pk[0]).mean()]
out=[]; monthly=[];stats=[];contrasts=[];cut=[];diag=[];checks=[]
for row in par.itertuples():
 b=row.Basin_ID
 g=d[d.Basin_ID==b].sort_values('Date')
 base=m[m.Basin==b].sort_values('Date');ref=s[s.Basin==b].sort_values('Date')
 dt=pd.DatetimeIndex(g.Date);assert dt.equals(pd.date_range('1979-01-01',periods=480,freq='MS'))
 assert list(base.Date)==list(ref.Date)==list(dt.strftime('%Y-%m'))
 h=dt.days_in_month.to_numpy()*86400.; q=g.Observed_Runoff_Rate.to_numpy();S=q*h
 Q,C=row.Q,row.C
 assert C==Q+row.Adjustment and Q==max(row.Quality,row.Ecology,row.Navigation,row.Salinity)
 V=g.Annual_Water_Use.to_numpy()
 B=C+V/(86400*(365+dt.is_leap_year.astype(int)))
 E=C+V/12/h;A0=g.Demand_Rate_Original.to_numpy()
 assert np.allclose(B,g.Demand_Rate_Conserving,atol=1e-9,rtol=0) and np.allclose(E,g.Demand_Rate_EqualMonth,atol=1e-9,rtol=0)
 for z in [B,E]:
  assert np.max(abs(((z-C)*h).reshape(40,12).sum(1)-V[::12])/V[::12])<1e-12
 x=np.log(q/B);xa=np.log(q/A0)
 oa=old(xa,row.a,row.c);ob=old(x,row.a,row.c);listed=old(xa,row.Table_a,row.Table_c)
 U=lambda rate:sm(np.log(q/rate))/sm(np.ones(480))
 u=U(B);j=np.log(sm(S)/sm(B*h));a=oa<0;f=u<0
 assert max(abs(u-base.B0_H1))<1e-12 and max(abs(j-base.B1_H1))<1e-12
 # Verify geometric sign sets, step cap and current-share families independently.
 geo=geom(x);gj=geom(S-B*h)
 assert (geo==base.B0_geometric).all() and (gj==base.B1_geometric).all()
 cap=[];broad=[]
 for i in range(480):
  hist=x[i::-1];vals=np.cumsum(hist*.5**np.arange(i+1))
  cat=np.r_[hist[0],(hist[0]+np.cumsum(hist[1:])/np.arange(1,i+1))/2]
  cap.append(vals.min()<0<=vals.max());broad.append(cat.min()<0<=cat.max())
 var=geo=='Variable';assert np.all(~var|cap) and np.all(~np.array(cap)|broad)
 changes=np.diff((x<0).astype(int))
 ep=((x<0)!=f)
 for tag,rate in [('A',A0),('B',B)]:
  z=(q-rate)*h;full=sm(z,row.r**2)
  cut.append(dict(Basin=b,Input=tag,**{f'm{k}':int(np.sum((np.convolve(z,row.r**(2*np.arange(k)))[:480]<0)!=(full<0))) for k in (3,6)}))
 for tag,rate in [('Q',Q),('C',C),*[(str(i),B+Q*i/100)for i in (-20,-10,0,10,20)]]:
  neg=U(rate)<0;contrasts.append(dict(Basin=b,Baseline=tag,Months=neg.sum(),Runs=runs(neg)))
 y1=ssi(q);y3=ssi(np.r_[np.nan,np.nan,np.convolve(S,np.ones(3),'valid')/np.convolve(h,np.ones(3),'valid')])
 assert np.allclose(y1,ref.SSI1) and np.allclose(y3[2:],ref.SSI3.values[2:])
 js=np.arange(2,480)
 diag.append(dict(Basin=b,GeoNeg=(geo=='Negative').sum(),GeoVar=var.sum(),Jneg=(gj=='Negative').sum(),Jvar=(gj=='Variable').sum(),Step=sum(cap),Share=sum(broad),EndpointMiss=(var&~ep).sum(),Onsets=sum(changes==1),OnVar=sum((changes==1)&var[1:]),Ends=sum(changes==-1),EndVar=sum((changes==-1)&var[1:]),JanMar=sum(f&(dt.month<=3)),Matched=match(f[js],y1[js]),Seasonal=sum(match(f[js[i::12]],y1[js[i::12]])for i in range(12)),SSI1=sum(f[js]&(y1[js]<=-1)),SSI3=sum(f[js]&(y3[js]<=-1)),Common=sum(f[js]),WetShare=sum(S[(dt.month>=4)&(dt.month<=9)])/sum(S)))
 g1=sec[sec.Basin==b].sort_values('Year')
 extra=(f.astype(int)-(U(Q)<0)).reshape(40,12).sum(1)[:35]
 assert np.array_equal(extra,g1.ExtraMonths)
 Z=V[:420:12];assert np.allclose(Z*1e-9,g1.Use_billion_m3)
 X=np.column_stack([np.ones(35),10*g1.NonIrrigationShare,(Z-Z.mean())/Z.std(),np.arange(35)-17])
 inv=np.linalg.inv(X.T@X);beta=inv@X.T@extra
 w=(X@inv[:,1])*(extra-X@beta)
 se=np.sqrt(35/31*(w@w+sum(2*(1-k/3)*(w[:-k]@w[k:]) for k in [1,2])))
 lo,hi=beta[1]+se*t.ppf([.025,.975],31)
 assert np.allclose([beta[1],lo,hi],reg.loc[b,['Beta10','Low95','High95']].to_numpy(float))
 hy=u[3:-9].reshape(39,12)
 for nm,y in [('Months',(hy<0).sum(1)),('Peak',np.maximum(-hy.min(1),0))]:
  slope,pm,pp=trend(y)
  assert np.allclose([slope,pm,pp],tr.loc[(b,nm),['Sen10','MKp','PettittP']].to_numpy(float))
  stats.append(dict(Basin=b,Metric=nm,Sen10=slope,MKp=pm,PettittP=pp,Beta10=beta[1],Low=lo,High=hi))
 out.append(dict(Basin=b,Station=row.Station,Old_A=sum(a),Old_B=sum(ob<0),New_A=sum(U(A0)<0),New_B=sum(f),New_C=sum(U(E)<0),Lost=sum(a&~f),Added=sum(~a&f),Shared=sum(a&f),OldRuns=runs(a),NewRuns=runs(f),OldMin=oa.min(),NewMin=u.min(),NewPeak=dt[u.argmin()].strftime('%Y-%m'),Listed=sum(listed<0),Q=sum(U(Q)<0),C=sum(U(C)<0),DeltaRate=B[-1]-B[0],Qmin=B.min(),J=sum(j<0),Instant=sum(x<0),EqualWeight=sum(sm(x,1)<0),FlipBC=sum((U(E)<0)!=f),FlipListed=sum(a!=(listed<0))))
 monthly.append(pd.DataFrame(dict(Basin=b,Month=dt.strftime('%Y-%m'),OldA=oa,NewB=u,OldB=ob,NewA=U(A0),Changed=a!=f,Geo=geo,EndpointMiss=var&~ep)))
st=pd.DataFrame(stats)
p=st[['MKp','PettittP']].values.ravel();idx=np.argsort(p)
st[['MKHolm','PettittHolm']]=np.minimum(1,np.maximum.accumulate(p[idx]*np.arange(24,0,-1)))[idx.argsort()].reshape(-1,2)
for row in st.itertuples():
 assert np.allclose([row.MKHolm,row.PettittHolm],tr.loc[(row.Basin,row.Metric),['MKholm','Pholm']].to_numpy(float))
for data,n in [(out,'comparison'),(pd.concat(monthly),'paired_months'),(st,'statistics'),(diag,'stability'),(contrasts,'thresholds'),(cut,'truncation')]:save(data,n)
print(sys.version.split()[0],np.__version__,pd.__version__,scipy.__version__)
print(pd.DataFrame(out).round(3).to_string(index=False))
print(pd.DataFrame(out).sum(numeric_only=True).round(3).to_dict())
print(pd.DataFrame(diag).sum(numeric_only=True).round(4).to_dict())
print(pd.DataFrame(contrasts).groupby('Baseline')[['Months','Runs']].sum())
print(pd.DataFrame(cut).groupby('Input')[['m3','m6']].sum())
