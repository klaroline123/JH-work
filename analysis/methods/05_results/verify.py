"""Independent verification and supplementary continuous peak comparison."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from scipy.stats import theilslopes

P=Path(__file__).resolve().parent
O=P/sys.argv[1]
def read(f):return pd.read_csv(f,float_precision='round_trip')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def get(k):return read(O/(k+'.csv'))
meta=json.loads((O/'audit.json').read_bytes())
if not __debug__:raise RuntimeError('Assertions required')
for k,v in meta['inputs'].items():assert sha(P.parents[2]/k)==v
for k,v in meta['outputs'].items():assert sha(O/k)==v
ms=read(P.parent/'01_inputs/data/monthly_master.csv')
prior=read(P.parent/'05_memory/synthesis_v6/b0ec4e6e8bc8/monthly.csv')
par=read(P.parent/'01_inputs/data/basin_parameters.csv')
ids=list(par.Basin_ID)
assert ms.Basin_ID.unique().tolist()==ids and np.array_equal(ms.Date.str[:7],prior.Date)
def values(k):return ms[k].to_numpy().reshape(6,480)
s=values('Observed_Runoff_Volume')
d=values('Demand_Volume_Conserving')
h=values('Days_In_Month')*86400.
q=values('Instream_Flow_Requirement')*h
c=values('Accounting_Offset')*h
x=prior.Instant.values.reshape(6,480)
np.testing.assert_allclose(x,np.log(s/d),atol=1e-14)
# Bound the minimum across all 2880 observations without interpolating a plotted curve.
# Use monotonic positive-lambda Horner intervals, with outward rounding.
def enclosure(p,l,r):
    num,den=(x,np.ones_like(x)) if p==0 else (s,d)
    down,up=-np.inf,np.inf
    lo=np.zeros((480,6))
    hi=lo.copy()
    dl=lo.copy()
    dh=lo.copy()
    for k in range(480):
        z=lo[k-1]
        w=hi[k-1]
        lo[k]=np.nextafter(num[:,k]+np.nextafter(z*np.where(z<0,r,l),down),down)
        hi[k]=np.nextafter(num[:,k]+np.nextafter(w*np.where(w<0,l,r),up),up)
        dl[k]=np.nextafter(den[:,k]+np.nextafter(dl[k-1]*l,down),down)
        dh[k]=np.nextafter(den[:,k]+np.nextafter(dh[k-1]*r,up),up)
    return np.nextafter(lo/np.where(lo<0,dl,dh),down),np.nextafter(hi/np.where(hi<0,dh,dl),up)
cert=[]
def check_peak(p,l,r,depth=0):
    low,high=enclosure(p,l,r)
    j=ids.index('Panjiang')
    t=12*(2011-1979)+10
    a=high[t,j]
    low[t,j]=np.inf
    if a<low.min():
        cert.append([p,l,r,a,low.min()])
        return
    if depth>20:raise ValueError((p,l,r))
    mid=(l+r)/2
    check_peak(p,l,mid,depth+1)
    check_peak(p,mid,r,depth+1)
for p in (0,1):check_peak(p,0.,.5)
proof=pd.DataFrame(cert,columns='p Left Right TargetUpper OthersLower'.split())
print(proof.groupby('p').size())
# Recover signs from explicit lag matrices, independently of polynomial root tracing.
cells=get('common_cells')
def direct(x,w):return w@toeplitz(np.r_[x[0],np.zeros(479)],x)
events=[];checked=0
for (p,b),g in cells.groupby(['p','Basin']):
    j=ids.index(b)
    powers=g.Probe.values[:,None]**np.arange(480)
    for f,field in [(d,'Months'),(q,'Q'),(c,'C')]:
        z=np.log(s[j]/f[j]) if p==0 else s[j]-f[j]
        n=direct(z,powers)<0
        checked+=n.size
        assert np.array_equal(n.sum(1),g[field])
        if field!='Months':continue
        assert np.array_equal(((np.diff(np.pad(n.astype(int),((0,0),(1,0))),axis=1))==1).sum(1),g.Runs)
        for y in (2004,2011):
            k=12*(y-1979)+3
            assert np.array_equal(n[:,k:k+12].sum(1),g[f'HY{y}'])
        if b in ['Panjiang','Dongjiang']:
            yr=2011 if b=='Panjiang' else 2004
            k=12*(yr-1979)+10
            z=n[g.Probe.values<=.5]
            assert z[:,k].all()
            left=k-np.cumprod(z[:,k-1::-1],axis=1).sum(1)
            right=k+np.cumprod(z[:,k+1:],axis=1).sum(1)
            dates=prior.Date.iloc[:480].values
            for u,v in sorted(set(zip(left,right))):
                events.append([b,p,dates[k],dates[u],dates[v],v-u+1])
# Independently recover the scenario contrast using demand alone, including memory.
sy=get('sector_year')
recon=[]
for (label,b),g in sy.groupby(['Model','Basin']):
    j=ids.index(b)
    p=1 if label.startswith('P1') or label=='Ref1' else 0
    if label.startswith('Ref'):l=par.r.iloc[j]**2
    elif label=='Instant':l=0.
    else:l={'125':.125,'25':.25,'50':.5,'H2':np.sqrt(.5),'100':1}[label.split('_')[1]]
    w=l**np.arange(420)
    def avg(y):return np.convolve(y[j,:420],w)[:420]/w.cumsum()
    gap=avg(np.log(d/q)) if p==0 else np.log(avg(d)/avg(q))
    error=max(abs(gap.reshape(35,12).mean(1)-g.MeanGap.values))
    assert error<1e-12
    recon.append([label,b,error])
ann=get('annual')
tests=get('trend').query('Block==3')
for a in tests.itertuples():
    y=ann[(ann.Basin==a.Basin)&(ann.Model==a.Model)][a.Metric].values
    assert abs(10*theilslopes(y).slope-a.Sen10)<1e-12
    pair=np.sign(y[:,None]-y)
    assert np.tril(pair,-1).sum()==a.MK_S
    assert max(abs(pair[:k,k:].sum()) for k in range(1,39))==a.Pettitt
out=O/('checks_'+sha(Path(__file__))[:10])
out.mkdir(exist_ok=True)
def save(f,blob):
    if f.exists():assert f.read_bytes()==blob
    else:f.write_bytes(blob)
outputs={}
for name,t in dict(peak_bound=proof,spells=pd.DataFrame(events,columns='Basin p Anchor First Last Duration'.split()),
                   identity=pd.DataFrame(recon,columns='Model Basin MaxAbsError'.split())).items():
    file=out/(name+'.csv')
    save(file,t.to_csv(index=False,lineterminator='\n').encode('utf-8-sig'))
    outputs[file.name]=sha(file)
report=dict(status='PASS',script=sha(Path(__file__)),audit=sha(O/'audit.json'),checked_signs=checked,
            trend_statistics=len(tests),max_gap_error=max(t[-1] for t in recon),outputs=outputs)
save(out/'verification.json',json.dumps(report,indent=2).encode())
print(out.name,report)
print(events)
