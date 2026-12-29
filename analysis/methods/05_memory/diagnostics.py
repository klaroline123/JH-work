"""Paired diagnostics on a frozen run. No parameter selection."""
import sys,json,hashlib,itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm,rankdata
import scipy
P=Path(__file__).resolve().parent
R=P.parent
run=P/'runs'/sys.argv[1]
assert run.resolve().parent==(P/'runs').resolve()
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
a=json.loads((run/'audit.json').read_text(encoding='utf8'))
assert all(sha(run/f)==h for f,h in a['outputs'].items())
assert all(sha(R/f)==h for f,h in a['inputs'].items())
dest=run/('diagnostics_'+sha(Path(__file__))[:10])
dest.mkdir(exist_ok=True)
def save(df,name):
    f=dest/(name+'.csv')
    buf=df.to_csv(index=False,lineterminator='\n').encode('utf-8-sig')
    if f.exists():
        assert f.read_bytes()==buf
    else:
        f.write_bytes(buf)
def read(n):
    return pd.read_csv(run/(n+'.csv'))
yr=read('annual')
# Drop a common pair of years for all stations. Recompute denominators each time.
scores=[]
for start in [0,2009,2011,2013,2015,2017]:
    sub=yr[~yr.Year.isin([start,start+1])]
    tab=sub.groupby(['p','Basin_ID','Model']).MSE.mean().unstack()
    for p in [0,1]:
        t=tab.loc[p].dropna(axis=1)
        for m in t:
            rel=(t[m]/t.Season).mean()
            scores.append([start,p,m,rel,rel/(t.M0/t.Season).mean()-1,(t[m]<t.M0).sum()])
sc=pd.DataFrame(scores,columns='OmitFirstYear p Model RelativeMSE ChangeVsM0 StationsBetter'.split())
save(sc,'paired')
print(sc[sc.Model.isin(['M1','M3','M4','AR1'])].groupby(['p','Model']).ChangeVsM0.agg(['min','max']))
# Empirical normal scores by ending month. Fixed historical reference 1980-1998.
data=pd.read_csv(R/'01_inputs/data/monthly_master.csv')
idx=read('monthly_B')
checks=[]; arr=[]; changes=[]
for b,g in data.groupby('Basin_ID',sort=False):
    t=idx[idx.Basin_ID==b].pivot(index='Month',columns=['p','Model'],values='Index').sort_index()
    assert t.index.tolist()==g.Date.str[:7].tolist()
    q=g.Observed_Runoff_Volume.reset_index(drop=True)
    for n in (1,3):
        vol=q.rolling(n).sum().to_numpy()
        z=np.full(480,np.nan)
        for i in range(12):
            ref=np.sort(vol[12+i:240:12])
            assert len(ref)==19 and np.isfinite(ref).all()
            v=vol[i::12]
            mid=(np.searchsorted(ref,v,'left')+np.searchsorted(ref,v,'right'))/2
            z[i::12]=norm.ppf((mid+.5)/20)
        z[~np.isfinite(vol)]=np.nan
        t[(-1,'SSI'+str(n))]=z
    arr.append(pd.DataFrame(dict(Basin_ID=b,Month=t.index,SSI1=t[-1,'SSI1'],SSI3=t[-1,'SSI3'])))
    for (p,m),x in t.items():
        if p!=-1:
            for i in np.flatnonzero((x<0)!=(t[0,'M0']<0)):
                changes.append([b,t.index[i],p,m,t[0,'M0'].iat[i],x.iat[i]])
        # Top 12 of 120 most adverse months. Ties enter fractionally.
        def weight(v):
            cutoff=np.sort(v)[11]
            return (v<cutoff).astype(float)+(v==cutoff)*(12-(v<cutoff).sum())/(v==cutoff).sum()
        w=weight(x.values[-120:])
        assert np.isclose(w.sum(),12)
        for j in (1,3):
            y=t[-1,'SSI'+str(j)].values[-120:]
            checks.append([b,p,m,j,(x.values[-120:]<0).sum(),(y<=-1).sum(),
                           np.minimum(w,weight(y)).sum()/12])
save(pd.concat(arr),'ssi')
save(pd.DataFrame(checks,columns='Basin_ID p Model SSIscale NegativeOrBelowMedian SSIleMinus1 Overlap'.split()),'ssi_overlap')
save(pd.DataFrame(changes,columns='Basin_ID Month p Model M0 Index'.split()),'changes')
print('B',len(changes),dest.name,scipy.__version__)
print(sc[(sc.OmitFirstYear==0)&(sc.p==1)])
print(pd.DataFrame(checks).groupby([1,2,3])[6].mean().unstack().round(3))
