"""python -B estimate.py. Source files always read-only."""
import sys, json, hashlib, platform
from pathlib import Path
import pandas as pd
import numpy as np
sys.dont_write_bytecode=True
P=Path(__file__).resolve().parent
R=P.parents[1]
I=R/'01_inputs'
sys.path.insert(0,str(R/'02_models'))
import models
if not __debug__: raise RuntimeError('Do not use -O')
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
files=[I/'data/monthly_master.csv',I/'data/basin_parameters.csv',R/'02_models/models.py',P/'design.md',P/'estimate.py']
checks=json.loads((I/'results/runtime.json').read_text())['sha256']
for f in files[:2]: assert sha(f)==checks[f.relative_to(I).as_posix()]
finger={f.relative_to(R).as_posix():sha(f) for f in files}
out=P/hashlib.sha256(json.dumps(finger).encode()).hexdigest()[:12]
df,pars=[pd.read_csv(f,float_precision='round_trip') for f in files[:2]]
keys=pars.Basin_ID.tolist()
assert len(df)==2880 and len(keys)==6
D={}
for b in keys:
    g=df[df.Basin_ID==b]
    assert list(g.Date)==list(pd.date_range('1979-01','2018-12',freq='MS').strftime('%Y-%m-%d'))
    S=g.Observed_Runoff_Volume.to_numpy()
    for v,name in zip('ABC',['Original','Conserving','EqualMonth']):
        d=g['Demand_Volume_'+name].to_numpy()
        D[b,v]=S,d
n=360
starts=np.random.default_rng(20261215).integers(0,28,(1000,10))
def center(x):
    clim=x[:n].reshape(-1,12).mean(0)
    return x-np.tile(clim,len(x)//12)
def slope(a,b):
    den=np.sum(a*a,axis=-1)
    if np.any(den==0): raise ValueError('No lag energy')
    return np.sum(a*b,axis=-1)/den
def fit(x):
    u=center(x)
    return slope(u[:-1],u[1:])
def boot(x):
    y=x[:n].reshape(30,12)[starts[:,:,None]+np.arange(3)]
    u=(y-y.mean((1,2),keepdims=True)).reshape(1000,10,36)
    return slope(u[:,:,:-1].reshape(1000,-1),u[:,:,1:].reshape(1000,-1))
def clip(x):return np.clip(x,0,1)
def bridge(z,x):
    # t-1 information only. Training and test split by target month.
    lag=z[11:-1].reshape(-1,12)
    y=x[12:].reshape(-1,12)
    lag=lag-lag[:29].mean(0)
    y=y-y[:29].mean(0)
    c=slope(lag[:29].ravel(),y[:29].ravel())
    return (y[29:]-c*lag[29:]).ravel()
def marks(z):
    a=z<0
    return np.stack([a,np.r_[False,~a[:-1]&a[1:]],np.r_[False,a[:-1]&~a[1:]]])
def stats(z,instant):
    e=models.runs(z)
    return [sum(z<0),len(e),max(e[:,1]-e[:,0],default=0),
            sum((instant<0)&(z>=0)),sum((instant>=0)&(z<0)),
            *(marks(z)!=marks(instant)).sum(1)]
parameters=[]; scores=[]; annual=[]; counts=[]; monthly=[]; capacity=[]
for p in (0,1):
    X={key:(s-d if p else models.log_ratio(s,d)) for key,(s,d) in D.items()}
    raw={b:fit(X[b,'B'][:n]) for b in keys}
    shared=clip(np.mean(list(raw.values())))
    draws={b:boot(X[b,'B']) for b in keys}
    pooled=np.mean(list(draws.values()),axis=0)
    quant=lambda vals:np.quantile(clip(vals),[.025,.975])
    parameters.append([p,'Shared',np.mean(list(raw.values())),shared,*quant(pooled),
        *[clip(np.mean([fit(X[b,'B'][i:j]) for b in keys])) for i,j in [(0,180),(180,360)]],
        None,None,*[clip(np.mean([fit(X[b,v][:n]) for b in keys])) for v in 'AC']])
    for row in pars.itertuples():
        b,r=row.Basin_ID,row.r
        x=X[b,'B']
        u=center(x)
        a,c=u[:n-1],u[1:n]
        pos=a>=0
        plus,minus=[clip(slope(a[m],c[m])) for m in (pos,~pos)]
        local=clip(raw[b])
        parameters.append([p,b,raw[b],local,*quant(draws[b]),clip(fit(x[:180])),clip(fit(x[180:n])),
                         plus,minus,clip(fit(X[b,'A'][:n])),clip(fit(X[b,'C'][:n]))])
        assert np.isclose(fit(x[:n]*1e-6),raw[b])
        targets=u[n:]
        lag=u[n-1:-1]
        def score(task,m,e):
            yr=e.reshape(10,12)
            scores.append([p,b,task,m,e@e/(targets@targets)])
            annual.extend([[p,b,task,m,year,np.sum(z*z),np.sum(t*t)] for year,z,t in zip(range(2009,2019),yr,targets.reshape(10,12))])
        score('AR','Split',targets-lag*np.where(lag>=0,plus,minus))
        for m,l in {'M0':0.,'R2':r*r,'R':r,'Shared':shared,'Local':local}.items():
            score('AR',m,targets-l*lag)
            for v in 'BAC':
                s,d=D[b,v]
                z,state=models.index(s,d,l,l,p)
                ref=models.log_ratio(s,d)
                counts.append([v,p,b,m,l,*stats(z,ref)])
                if v!='B':continue
                score('Index',m,bridge(z,x))
                first,h=models.index(s[:n],d[:n],l,l,p)
                second,_=models.index(s[n:],d[n:],l,l,p,state=h)
                np.testing.assert_allclose(np.r_[first,second],z,rtol=1e-12,atol=1e-13)
                if p:
                    f=models.aggregate(s-d,l,l)[0]
                    assert np.array_equal(f<0,z<0)
                    carry=np.r_[0.,l*f[:-1]]
                    capacity.append([b,m,max(0,carry.max()),max(0,-carry.min()),
                                    max(0,carry.max())/d.mean()])
                monthly.append(pd.DataFrame(dict(Basin_ID=b,Date=df.loc[df.Basin_ID==b,'Date'].values,p=p,Model=m,Index=z)))
        if p:
            for v in 'ABC':
                s,d=D[b,v]
                f=models.recovery_balance(s,d,r*r)
                assert np.all(f[s<d]<0)
                counts.append([v,p,b,'Recovery',r*r,*stats(f,s-d)])
                if v=='B':
                    monthly.append(pd.DataFrame(dict(Basin_ID=b,Date=df.loc[df.Basin_ID==b,'Date'].values,p=p,Model='Recovery',Index=np.nan,Balance_m3=f)))
def frame(data,cols):return pd.DataFrame(data,columns=cols.split())
est=frame(parameters,'p Basin_ID Raw Lambda Q025 Q975 Early Late Positive Negative FitA FitC')
perf=frame(scores,'p Basin_ID Task Model RelativeMSE')
ann=frame(annual,'p Basin_ID Task Model Year SSE BaselineSSE')
mt=frame(counts,'Input p Basin_ID Model Coefficient Negative Runs Longest Offset Extended Flips StartDiff RecoveryDiff')
assert (mt.Offset+mt.Extended==mt.Flips).all()
summary=mt.groupby(['Input','p','Model'],as_index=False).agg({k:'max' if k=='Longest' else 'sum' for k in mt.columns[5:]})
assert summary.query("Input=='B' and p==1 and Model=='R2'").Negative.item()==756
assert (summary.query("Input=='B' and Model=='M0'").Negative==868).all()
assert len(ann)==1320 and len(est)==14
avg=perf.groupby(['p','Task','Model'],as_index=False).RelativeMSE.mean()
out.mkdir(exist_ok=True)
results=dict(parameters=est,performance=perf,average=avg,annual=ann,events=mt,totals=summary,
             monthly=pd.concat(monthly),carry=frame(capacity,'Basin_ID Model MaxSurplusCarry_m3 MaxDeficitCarry_m3 SurplusInMeanDemandMonths'))
for name,table in results.items():
    path=out/(name+'.csv')
    blob=table.to_csv(index=False,lineterminator='\n').encode('utf-8-sig')
    if path.exists():assert path.read_bytes()==blob
    else:path.write_bytes(blob)
assert all(sha(R/k)==v for k,v in finger.items())
log=dict(status='PASS',python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,inputs=finger,
         outputs={f.name:sha(f) for f in out.glob('*.csv')})
if not (out/'audit.json').exists():(out/'audit.json').write_text(json.dumps(log,indent=2),encoding='utf8')
print(out.name)
print(est.iloc[:,:8].round(4).to_string(index=False))
print(avg.pivot(index='Model',columns=['Task','p'],values='RelativeMSE').round(5))
print(summary[summary.Input=='B'].to_string(index=False))

