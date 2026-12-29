"""Equivalent first recovery threshold for isolated runs. No observed impacts."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
import scipy
if not __debug__: raise RuntimeError()
P=Path(__file__).resolve().parent
O=P/sys.argv[1]
W=P.parents[3]
def read(f):return pd.read_csv(f,float_precision='round_trip')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
m=json.loads((O/'audit.json').read_bytes())
for k,h in m['inputs'].items():assert sha(W/k)==h
for k,h in m['outputs'].items():assert sha(O/k)==h
R=P.parents[1]
master=read(R/'01_inputs/data/monthly_master.csv')
par=read(R/'01_inputs/data/basin_parameters.csv')
mask=read(O/'monthly.csv')
# On the first surplus month after an isolated negative run, match the volume
# of surplus necessary to reach a zero index, not observed recovery timing.
items=[]
for b,r in zip(par.Basin_ID,par.r):
    g=master[master.Basin_ID==b]
    prior=mask[mask.Basin==b]
    s=g.Observed_Runoff_Volume.to_numpy()
    d=g.Demand_Volume_Conserving.to_numpy()
    x=s-d
    dates=g.Date.str[:7].to_numpy()
    neg=x<0
    delta=np.diff(np.r_[0,neg,0])
    assert np.array_equal(neg,prior.Instant)
    for i,t in zip(np.where(delta==1)[0],np.where(delta==-1)[0]):
        if i==0 or t==len(x): continue
        a=-x[i:t][::-1]
        ell=np.log(d[i:t]/s[i:t])[::-1]
        power=np.arange(1,len(a)+1)
        target=r*a.sum()
        def match(coeff,limit):
            f=lambda l:coeff@(l**power)-limit
            if f(1)<0:return np.nan
            l=brentq(f,0.,1.,xtol=1e-14)
            assert abs(f(l))<1e-11*limit
            return l
        v=match(a,target)
        z=match(ell,np.log1p(target/d[t]))
        assert abs(v-r)<1e-12 if t-i==1 else v>r
        assert v<=r**(1/(t-i))+1e-12
        v23=a@(r**(power+1))
        v2=a@((r*r)**power)
        z2=d[t]*np.expm1(ell@((r*r)**power))
        assert 0<v2<=v23*(1+1e-12) and v23<=r*target*(1+1e-12)
        if np.isfinite(z):
            np.testing.assert_allclose(d[t]*np.expm1(ell@(z**power)),target,rtol=1e-11)
        else:assert d[t]*np.expm1(ell.sum())<target
        clear=not prior.DebtAtTableR.iloc[i-1]
        if clear:assert (target>x[t])==prior.DebtAtTableR.iloc[t]
        items.append([b,dates[i],dates[t],t-i,clear,r,target,x[t],v,z,v2/target,v23/target,z2/target,
                      x[t]<target,x[t]<v2,x[t]<z2])
p=pd.DataFrame(items,columns='Basin Start FirstSurplus N ClearBeforeRun r RequiredSurplus_m3 ObservedMargin_m3 Lambda1 Lambda0 Ratio1_R2 Ratio1_R23 Ratio0_R2 DebtStillNegative VolumeR2Negative LogR2Negative'.split())
assert len(p)==249-5-3
rows=[]
for key,g in [('All',p),*p.groupby('Basin',sort=False),('Clear',p[p.ClearBeforeRun])]:
    rows.append([key,len(g),int(sum(g.N==1)),g.Lambda1.min(),g.Lambda1.median(),g.Lambda1.max(),
                 g.Lambda0.isna().sum(),g.Lambda0.min(),g.Lambda0.median(),g.Lambda0.max(),
                 g.Ratio1_R2.min(),g.Ratio1_R2.median(),g.Ratio1_R2.max(),
                 sum(g.DebtStillNegative!=g.VolumeR2Negative),sum(g.DebtStillNegative!=g.LogR2Negative)])
a=pd.DataFrame(rows,columns='Basin Runs Single Vmin Vmedian Vmax LogUnattainable Lmin Lmedian Lmax RatioMin RatioMedian RatioMax DifferenceV DifferenceL'.split())
# Rebuild classification intersections from sorted switch events, without model evaluation.
roots=read(P.parent/'synthesis_v6/b0ec4e6e8bc8/roots.csv')
switches=read(O/'switches.csv')
fam=read(O/'families.csv')
for u in fam.itertuples():
    b=u.Basin
    g=mask[mask.Basin==b]
    initial=frozenset(g.Date[g.Instant])
    A={initial}
    cur=initial
    for date in switches[switches.Basin==b].sort_values('Threshold').Date:
        cur=cur|{date}
        A.add(cur)
    assert cur==set(g.Date[g.DebtAtOne])
    cur=initial
    G={initial}
    for date in roots[(roots.Basin_ID==b)&(roots.p==u.p)].sort_values('Root').Date:
        cur=cur^{date}
        G.add(cur)
    assert (len(A),len(G),len(A&G))==(u.DebtPatterns,u.GeoPatterns,u.Shared)
    assert min(len(sel^set(g.Date[g.DebtAtTableR])) for sel in G)==u.MinMismatchToDebtAtTableR
out=O/('mapping_'+sha(Path(__file__))[:10])
out.mkdir(exist_ok=True)
def save(f,blob):
    if f.exists():assert f.read_bytes()==blob
    else:f.write_bytes(blob)
report=dict(status='PASS',script=sha(Path(__file__)),scipy=scipy.__version__,parent=sha(O/'audit.json'),outputs={})
for k,y in dict(runs=p,summary=a).items():
    f=out/(k+'.csv')
    save(f,y.to_csv(index=False,lineterminator='\n').encode('utf-8-sig'))
    report['outputs'][f.name]=sha(f)
save(out/'verification.json',json.dumps(report,indent=2).encode())
print(out.name)
print(a.round(5).to_string(index=False))
