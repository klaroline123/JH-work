"""Supplementary mechanism checks, not used to fit primary estimates."""
from pathlib import Path
import hashlib,sys,json
import pandas as pd
import numpy as np
P=Path(__file__).resolve().parent
R=P.parents[1]
O=P/sys.argv[1]
assert O.resolve().parent==P and __debug__
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
audit=json.loads((O/'audit.json').read_bytes())
assert all(sha(O/f)==h for f,h in audit['outputs'].items())
assert all(sha(R/f)==h for f,h in audit['inputs'].items())
df=pd.read_csv(R/'01_inputs/data/monthly_master.csv')
tr=pd.read_csv(O/'transitions.csv').query("Input=='B' and Period=='Dev'").set_index('Basin_ID')
params=pd.read_csv(O/'seasonal.csv')
examples=[]; stats=[]; diagnostic=[]
for b,g in df.groupby('Basin_ID'):
    s=g.Observed_Runoff_Volume.values
    d=g.Demand_Volume_Conserving.values
    z=s<d
    tab=pd.crosstab(z[:359],z[1:360],normalize='index')
    np.testing.assert_allclose([tab.loc[True,False],tab.loc[False,True]],[tr.loc[b,'R'],tr.loc[b,'E']])
    monthly=params[params.Basin_ID==b].sort_values('TargetMonth')
    q=np.tile(1-monthly.SmoothedR.values,40)
    for mode in ['SeasonSym','SeasonDebt']:
        a=h=f=0.
        F=[];I=[]
        for i,(s0,d0) in enumerate(zip(s,d)):
            retention=q[i] if mode=='SeasonSym' or f<0 else 0.
            a=s0+retention*a
            h=d0+retention*h
            f=s0-d0+retention*f
            assert abs(f-(a-h))<1e-12*(a+h)
            if mode=='SeasonSym' and i in [0,18,211,479]:
                weights=np.r_[1.,np.cumprod(q[i:0:-1])]
                np.testing.assert_allclose(a,weights@s[:i+1][::-1],rtol=1e-12)
            F.append(f);I.append(np.log(a/h))
        n=np.array(F)<0
        assert np.array_equal(n,np.array(I)<0)
        stats.append([b,mode,n.sum(),(n&~z).sum(),(~n&z).sum(),n[360:].sum()])
        examples.append(pd.DataFrame(dict(Basin_ID=b,Date=g.Date,Mode=mode,q=q,Net=F,Index=I)))
    # Paired deletion across stations and prior sensitivity for sparse cells.
    train=np.arange(1,360)
    train=train[z[train-1]]
    for skip in [0,2009,2011,2013,2015,2017]:
        t=np.arange(360,480)
        t=t[z[t-1]&~np.isin(1979+t//12,[skip,skip+1])]
        for prior in [.5,1.,2.]:
            def estimate(ix):return (z[ix].sum()+prior)/(len(ix)+2*prior)
            pred=np.array([estimate(train[train%12==j%12]) for j in t])
            diagnostic.append([b,skip,prior,len(t),np.mean((estimate(train)-z[t])**2),np.mean((pred-z[t])**2)])
diag=pd.DataFrame(diagnostic,columns='Basin_ID OmitStart Pseudocount N Chain SeasonChain'.split())
base=diag.query("OmitStart==0 and Pseudocount==0.5").set_index('Basin_ID')
ref=pd.read_csv(O/'brier.csv').query("Target=='Recovery'").pivot(index='Basin_ID',columns='Model',values='Brier')
for name in ['Chain','SeasonChain']:np.testing.assert_allclose(base[name],ref.loc[base.index,name])
comp=pd.DataFrame(stats,columns='Basin_ID Mode Negative Extended Offset TestNegative'.split())
out=O/('extra_'+sha(Path(__file__))[:10])
out.mkdir(exist_ok=True)
for name,t in [('seasonal_metrics',comp),('monthly',pd.concat(examples)),('deletion',diag)]:
    f=out/(name+'.csv')
    buf=t.to_csv(index=False,lineterminator='\n').encode('utf-8-sig')
    if f.exists():assert f.read_bytes()==buf
    else:f.write_bytes(buf)
print(out.name,comp.groupby('Mode').sum(numeric_only=True))
a=diag.groupby(['Pseudocount','OmitStart'])[['Chain','SeasonChain']].mean()
print((100*(a.SeasonChain/a.Chain-1)).unstack().round(2))
print('empty',sum(params.AtRisk==0),'under5',sum(params.AtRisk<5))
