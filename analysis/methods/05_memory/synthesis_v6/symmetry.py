"""Diagnostic for data-dependent weights. No fitting to impact records."""
import sys, json, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
P=Path(__file__).resolve().parent
O=P/sys.argv[1]
f=P.parent/'recovery_v4/84cb37483d0d/transitions.csv'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
assert sha(f)==json.loads((f.parent/'audit.json').read_bytes())['outputs'][f.name]
a=O/'monthly.csv'
assert sha(a)==json.loads((O/'audit.json').read_bytes())['outputs'][a.name]
def read(path):return pd.read_csv(path,float_precision='round_trip')
m=read(a)
old=read(f).query("Input=='B' and Period=='Dev'").set_index('Basin_ID')
v4=P.parent/'recovery_v4/84cb37483d0d/monthly_index.csv'
assert sha(v4)==json.loads((f.parent/'audit.json').read_bytes())['outputs'][v4.name]
baseline=read(v4).query("Model=='Survival' and p==0")
def transition(x):
    assert not (x==0).any()
    z=x<0
    return (z[1:][z[:-1]]==False).mean(), z[1:][~z[:-1]].mean()
def smooth(x,l):
    w=l**np.arange(len(x))
    return np.convolve(x,w)[:len(x)]/np.cumsum(w)
data=[];mismatches=[]
for b,g in m.groupby('Basin_ID',sort=False):
    x=g.Instant.values
    train=x[:360]
    assert g.Date.iloc[359]=='2008-12'
    r,e=transition(train)
    re,ee=transition(-train)
    np.testing.assert_allclose([r,e,re,ee],[old.loc[b,'R'],old.loc[b,'E'],e,r],atol=1e-15,rtol=0)
    q=1-r
    flipped=1-re
    assert q!=flipped
    delta=1-r-e
    u=smooth(x,q)
    z=-smooth(-x,flipped)
    np.testing.assert_allclose(u,-smooth(-x,q),atol=1e-13,rtol=0)
    np.testing.assert_allclose(smooth(x,delta),-smooth(-x,1-re-ee),atol=1e-13,rtol=0)
    np.testing.assert_array_equal(u<0,baseline[baseline.Basin_ID==b].Negative.to_numpy())
    diff=(u<0)!=(z<0)
    for j in np.flatnonzero(diff):
        mismatches.append([b,g.Date.iloc[j],u[j],z[j]])
    data.append([b,r,e,q,flipped,delta,sum(u<0),sum(z<0),diff.sum(),diff[360:].sum(),abs(u-z).max()])
res=pd.DataFrame(data,columns='Basin_ID R_exit E_entry q q_swapped delta Negative NegativeSwapRestored Changed Changed2009_2018 MaxAbsGap'.split())
assert res.Negative.sum()==430
print(res.to_string(index=False))
print(res.iloc[:,6:10].sum())
dest=O/('swap_'+sha(Path(__file__))[:10])
dest.mkdir(exist_ok=True)
print(dest.name)
for name,obj in [('swap',res),('changed',pd.DataFrame(mismatches,columns='Basin_ID Date Original Restored'.split()))]:
    target=dest/(name+'.csv')
    blob=obj.to_csv(index=False,lineterminator='\n').encode('utf-8-sig')
    if target.exists():assert target.read_bytes()==blob
    else:target.write_bytes(blob)
