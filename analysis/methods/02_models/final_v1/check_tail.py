"""Supplementary diagnostics. No data-dependent kernel is used as an index."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd
sys.dont_write_bytecode=True
from utwdbi import models
if not __debug__:raise RuntimeError('Assertions required')
P=Path(__file__).resolve().parent
O=P/sys.argv[1]
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
meta=json.loads((O/'audit.json').read_bytes())
for k,v in meta['outputs'].items():assert sha(O/k)==v
for k,v in meta['inputs'].items():assert sha(P.parents[1]/k)==v
a=pd.read_csv(O/'monthly.csv',float_precision='round_trip')
def bounds(y,u):
    # Bound the unnormalized signed numerator. Extremes correspond to a cut
    # after m months of maximal retention, including m=1 and all history.
    a=b=0.
    rows=[]
    for x in y:
        a=x+u*min(a,0.)
        b=x+u*max(b,0.)
        rows.append((a,b))
    return np.asarray(rows).T
def status(a,b):return np.where(b<0,'Negative',np.where(a>=0,'Nonnegative','Variable'))
def inside(x,y):return np.all((x==y)|(y=='Variable'))
outrows=[];checks=0;minabs=1.
for basin,g in a.groupby('Basin',sort=False):
    z=g[['Basin','Date']].copy()
    s=g.Supply_m3.to_numpy()
    for inp in ['B','C']:
        d=g['Demand_'+inp+'_m3'].to_numpy()
        for p in [0,1]:
            name=inp+str(p)
            y=models.log_ratio(s,d) if p==0 else s-d
            lo,hi=bounds(y,.5)
            # Verify all endpoints by explicitly expanding all truncated series.
            for t in range(len(y)):
                v=np.cumsum(y[t::-1]*.5**np.arange(t+1))
                np.testing.assert_allclose([v.min(),v.max()],[lo[t],hi[t]],atol=1e-12,rtol=2e-11)
                checks+=len(v)
            scale=1 if p==0 else d
            minabs=min(minabs,np.min(np.abs(lo/scale)),np.min(np.abs(hi/scale)))
            z[name]=status(lo,hi)
            assert inside(z[name],g[name+'_status'])
            if inp=='B':assert inside(g[name+'_geometric'],z[name])
    for col,names in [('B_both',['B0','B1']),('BC_p0',['B0','C0']),('BC_both',['B0','B1','C0','C1'])]:
        vals=z[names]
        z[col]=np.where(vals.eq('Negative').all(axis=1),'Negative',
                        np.where(vals.eq('Nonnegative').all(axis=1),'Nonnegative','Variable'))
        assert inside(z[col],g[col])
    outrows.append(z)
assert minabs>1e-12
frame=pd.concat(outrows)
sums=[]
for b,g in [('All',frame),*frame.groupby('Basin')]:
    for col in g.columns[2:]:
        sums.append([b,col,*[(g[col]==k).sum() for k in ['Negative','Nonnegative','Variable']]])
summary=pd.DataFrame(sums,columns='Basin Scope Negative Nonnegative Variable'.split())
dest=O/('tail_'+sha(Path(__file__))[:10])
dest.mkdir(exist_ok=True)
def save(f,blob):
    if f.exists():assert f.read_bytes()==blob
    else:f.write_bytes(blob)
report=dict(status='PASS',parent=sha(O/'audit.json'),script=sha(Path(__file__)),prefixes=checks,outputs={})
for k,z in dict(status=frame,summary=summary).items():
    f=dest/(k+'.csv')
    save(f,z.to_csv(index=False,lineterminator='\n').encode('utf-8-sig'))
    report['outputs'][f.name]=sha(f)
save(dest/'checks.json',json.dumps(report,indent=2).encode())
print(dest.name,checks)
print(summary[summary.Basin=='All'].to_string(index=False))
