"""Independently expand all lagged sums. No model or root-finder imports."""
import hashlib, json, sys, itertools
from pathlib import Path
from decimal import Decimal as D, getcontext
import numpy as np
import pandas as pd
from scipy.linalg import toeplitz

if not __debug__:raise RuntimeError("Run with assertions")
P=Path(__file__).resolve().parent
O=P/sys.argv[1]
A=json.loads((O/'audit.json').read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return pd.read_csv(f,float_precision='round_trip')
def check():
    for k,v in A['inputs'].items():assert sha(P.parents[2]/k)==v
    for k,v in A['outputs'].items():assert sha(O/k)==v
check()
base=read(P.parents[1]/'01_inputs/data/monthly_master.csv')
m=read(O/'monthly.csv')
z=read(O/'roots.csv')
cells=read(O/'common_scale.csv')
ids=list(cells.columns[5:])
assert len(ids)==6 and m.Basin_ID.unique().tolist()==ids
base.Date=base.Date.str[:7]
m=m.merge(base,how='left',on=['Basin_ID','Date'],validate='1:1')
assert len(m)==2880 and not m.Observed_Runoff_Volume.isna().any()
# Both orders are checked at identical probes. Include every intervening cell.
rs=z.sort_values('Root')
assert np.all(rs.Upper.values[:-1]<rs.Lower.values[1:])
edges=np.r_[0,rs.Root.values,1]
points=(edges[1:]+edges[:-1])/2
anchors=np.array([0,.125,.25,.5,2**(-.5),1.])
probes=np.r_[points,anchors,cells.InteriorLambda]
weights=probes[:,None]**np.arange(480)
flags=np.empty((2,len(probes),6,480),bool)
getcontext().prec=55
near=[]
for k,b in enumerate(ids):
    g=m[m.Basin_ID==b]
    s=g.Observed_Runoff_Volume.values
    d=g.Demand_Volume_Conserving.values
    r=g.RefLambda.iloc[0]
    assert (s>0).all() and (d>0).all()
    # Original coefficients for decimal checks. Direct probes use an independent log.
    for p,x in enumerate([np.log(s/d),s-d]):
        mat=toeplitz(np.r_[x[0],np.zeros(479)],x)
        sums=weights@mat
        flags[p,:,k]=sums<0
        np.testing.assert_array_equal((r**np.arange(480)@mat)<0,(g.Ref if p==0 else g.Volume)<0)
        q=z[(z.p==p)&(z.Basin_ID==b)].sort_values('Root')
        near.append([b,p,r,q[q.Root<r].Root.max(),q[q.Root>r].Root.min()])
        coeff=list(map(D.from_float,(g.Instant.values if p==0 else x).tolist()))
        for a in q.itertuples():
            assert g.Date.iloc[a.Step]==a.Date
            for ell,sign in [(a.Lower,a.LeftSign),(a.Upper,a.RightSign)]:
                f=D(0)
                L=D.from_float(ell)
                for v in coeff[:a.Step+1]:f=f*L+v
                assert f*sign>0
        # Rebuild classifications from the crossing table and check every probe.
        for t in range(480):
            rr=q[q.Step==t]
            parity=np.searchsorted(rr.Root.values,probes)%2
            assert np.array_equal(flags[p,:,k,t],(x[t]<0)^(parity==1))
counts=flags.sum(axis=3)
for j,a in enumerate(cells.itertuples()):
    observed=counts[a.p,j+len(points)+len(anchors)]
    assert list(observed)==list(a[6:]) and observed.sum()==a.Total
# Joint partitions let us compare p=0 and p=1 at the very same lambda.
n=len(points)+len(anchors)
t=pd.DataFrame({'LeftApprox':np.r_[edges[:-1],anchors],'RightApprox':np.r_[edges[1:],anchors],
                'Lambda':probes[:n],'Type':['Cell']*len(points)+['Anchor']*len(anchors)})
for p in (0,1):
    u=flags[p,:n]
    starts=u.copy()
    starts[:,:,1:] &= ~u[:,:,:-1]
    age=np.zeros((n,6),int)
    longest=np.zeros(n,int)
    for j in range(480):
        age=(age+1)*u[:,:,j]
        longest=np.maximum(longest,age.max(axis=1))
    t[f'Negative{p}']=u.sum(axis=(1,2))
    t[f'Runs{p}']=starts.sum(axis=(1,2))
    t[f'Longest{p}']=longest
    for j,b in enumerate(ids):t[f'p{p}_{b}']=counts[p,:n,j]
t['Only0']=(flags[0,:n]&~flags[1,:n]).sum(axis=(1,2))
t['Only1']=(flags[1,:n]&~flags[0,:n]).sum(axis=(1,2))
t['Disagree']=t.Only0+t.Only1
pair=[]
for name,hi in [('Short',.5),('All',1.)]:
    use=t.LeftApprox<hi
    for p in (0,1):
        for a,b in itertools.combinations(ids,2):
            diff=t.loc[use,f'p{p}_{a}']-t.loc[use,f'p{p}_{b}']
            pair.append([name,p,a,b,diff.min(),diff.max(),diff.min()<0<diff.max(),(diff==0).any()])
    print(name,t.loc[use,['Negative0','Negative1','Runs0','Runs1','Longest0','Longest1','Only0','Only1','Disagree']].agg(['min','max']).to_string())
pair=pd.DataFrame(pair,columns='Band p A B MinDiff MaxDiff Reverses CanTie'.split())
print(pair[pair.Reverses & (pair.Band=='Short')].to_string(index=False))
print(t.tail(len(anchors)).to_string(index=False))
for p in (0,1):
    y=m[f'p{p}_crossings']
    print('p',p,'root frequencies',y.value_counts().to_dict(),'missed',sum((y>0)&(y%2==0)))
    print(z[(z.p==p)&(z.Basin_ID==m.loc[y.idxmax(),'Basin_ID'])&(z.Date==m.loc[y.idxmax(),'Date'])].to_string(index=False))
series=m['Basin_ID Basin_Name Station Date Observed_Runoff_Volume Demand_Volume_Conserving Data_Quality_Flag Instant RefLambda Ref Volume HistoryEffect Direction p0_crossings p0_GeoShort p0_GeoAll p0_GeoHistorical p0_Monotone480'.split()]
near=pd.DataFrame(near,columns='Basin_ID p Reference LowerApprox UpperApprox'.split())
dest=O/('checks_'+sha(Path(__file__))[:10])
dest.mkdir(exist_ok=True)
def save(file,blob):
    if file.exists():assert file.read_bytes()==blob
    else:file.write_bytes(blob)
results={}
for name,data in dict(same_scale=t,pairs=pair,reference_neighborhood=near,primary_series=series).items():
    file=dest/(name+'.csv')
    save(file,data.to_csv(index=False,lineterminator='\n').encode('utf-8-sig'))
    results[file.name]=sha(file)
check()
report=dict(status='PASS',script=sha(Path(__file__)),parent=sha(O/'audit.json'),brackets=len(z),
            checked_probes=len(probes),checked_signs=flags.size,outputs=results)
save(dest/'checks.json',json.dumps(report,indent=2).encode())
print(dest.name,report['status'],flags.size)
