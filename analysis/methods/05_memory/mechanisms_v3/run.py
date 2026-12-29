"""Run python -B run.py from any working directory. No event labels used."""
from pathlib import Path
import sys,json,hashlib,platform
import pandas as pd
import numpy as np
sys.dont_write_bytecode=True
P=Path(__file__).resolve().parent
R=P.parents[1]
sys.path.insert(0,str(R/'02_models'))
import models
if not __debug__:raise RuntimeError('Enable assertions')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
audit=json.loads((P.parent/'balance_v2/aaa72d1600b8/audit.json').read_bytes())
files=[R/f for f in list(audit['inputs'])[:3]]
for f in files:assert sha(f)==audit['inputs'][f.relative_to(R).as_posix()]
files+=[P/'design.md',P/'run.py']
source={f.relative_to(R).as_posix():sha(f) for f in files}
out=P/hashlib.sha256(json.dumps(source).encode()).hexdigest()[:12]
df,pars=[pd.read_csv(f,float_precision='round_trip') for f in files[:2]]
dates=pd.date_range('1979-01','2018-12',freq='MS').strftime('%Y-%m').to_numpy()
inf=np.inf
def path(s,d,u,v,k=inf):
    assert 0<=u<=1 and 0<=v<=1 and k>=0
    s,d=models.vectors(s,d)
    f=a=b=0.
    F=[];A=[];B=[]
    for x,y in zip(s,d):
        g=min(u,k/f) if f>0 else (v if f<0 or u==v else 0.)
        a,b,f=x+g*a,y+g*b,(x-y)+g*f
        A.append(a);B.append(b);F.append(f)
    A,B,F=map(np.asarray,(A,B,F))
    assert np.all(abs(A-B-F)<1e-12*(A+B))
    z=models.log_ratio(A,B)
    mask=abs(F)<.5*B
    z[mask]=np.log1p(F[mask]/B[mask])
    assert np.array_equal(z<0,F<0)
    return F,z
def net(x,u,v,k):
    # Vectorized over all grid settings. Store monthly net volumes only.
    f=np.zeros(len(u))
    buf=[]
    for val in x:
        f=val+np.where(f>0,np.minimum(u*f,k),v*f)
        buf.append(f)
    return np.asarray(buf).T
def loss(z,x,train,last):
    # train and last in target years starting January 1980
    lag=np.atleast_2d(z)[:,11:11+12*last].reshape(-1,last,12)
    y=x[12:12+12*last].reshape(last,12)
    lag=lag-lag[:,:train].mean(axis=1,keepdims=True)
    y=y-y[:train].mean(0)
    w=lag[:,:train]
    coef=(w*y[:train]).sum((1,2))/(w*w).sum((1,2))
    e=y[train:]-lag[:,train:]*coef[:,None,None]
    return (e*e).sum((1,2))/(y[train:]**2).sum()
def marks(f):
    n=f<0
    return np.stack([n,np.r_[False,~n[:-1]&n[1:]],np.r_[False,n[:-1]&~n[1:]]])
def frame(rows,cols):return pd.DataFrame(rows,columns=cols.split())
rates=np.arange(19)/20
grid=np.array([(u,v,c) for c in [inf,0,.25,.5,1,2] for u in rates for v in rates])
u,v,c=grid.T
un=np.isinf(c)
# At K=0 all positive rates lead to the same net sequence. Keep one representation for fitting.
groups={'Instant':un&(u==0)&(v==0),'Symmetric':un&(u==v),'DebtOnly':un&(u==0),
        'SymCap':u==v,'Dual':un,'DualCap':(c!=0)|(u==0)}
inputs={};dev={}
for row in pars.itertuples():
    b=row.Basin_ID
    g=df[df.Basin_ID==b]
    assert list(g.Date.str[:7])==list(dates)
    s=g.Observed_Runoff_Volume.to_numpy()
    dem={j:g['Demand_Volume_'+name].to_numpy() for j,name in zip('ABC',['Original','Conserving','EqualMonth'])}
    h=dem['B'][:240].mean()
    inputs[b]=(s,dem,h,row.r)
    # December 2008 is the last development target. Exclude all later inputs.
    x=(s-dem['B'])[:360]
    dev[b]=loss(net(x[:-1],u,v,c*h),x,19,29)
avg=np.mean(list(dev.values()),axis=0)
chosen={};near=[]
for label,mask in groups.items():
    idx=np.flatnonzero(mask)
    best=idx[avg[idx].argmin()]
    within=idx[avg[idx]<=avg[best]*1.01]
    chosen[label]=grid[best]
    near.append([label,*grid[best],avg[best],len(idx),len(within),u[within].min(),u[within].max(),
                 v[within].min(),v[within].max(),','.join(map(str,np.unique(c[within])))])
scores=[];metrics=[];series=[];edges=[];events=[];stress=[]
for b,(s,dem,h,r) in inputs.items():
    l=r*r
    fixed={'Instant':(0,0,inf),'R2':(l,l,inf),'DebtOnly':(0,l,inf),
           'LongDebt':(l,r,inf),'LongSurplus':(r,l,inf)}
    fixed.update({'Cap'+str(cap):(l,l,cap) for cap in [.25,.5,1,2]})
    fixed.update({'Fit'+key:val for key,val in chosen.items() if key!='Instant'})
    x=s-dem['B']
    fgrid=net(x,u,v,c*h)
    neg=fgrid<0
    stress.append(pd.DataFrame(dict(Basin_ID=b,u=u,v=v,cap=c,Negative=neg.sum(1),
                       Runs=neg[:,0].astype(int)+((~neg[:,:-1])&neg[:,1:]).sum(1),DevLoss=dev[b])))
    for label,lo,hi in [('Wide',0,.9),('R2toR',l,r)]:
        lower=path(s,dem['B'],lo,hi)[0]
        upper=path(s,dem['B'],hi,lo)[0]
        assert (lower<=upper).all()
        if label=='Wide':
            assert np.array_equal(neg.all(0),upper<0) and np.array_equal(neg.any(0),lower<0)
        edges.append(pd.DataFrame(dict(Basin_ID=b,Date=dates,Range=label,MinF=lower,MaxF=upper,
                        Status=np.where(upper<0,'negative',np.where(lower>=0,'nonnegative','variable')))))
    for ver,d in dem.items():
        x=s-d
        seq={m:path(s,d,a,t,cap*h) for m,(a,t,cap) in fixed.items()}
        seq['Recovery']=(models.recovery_balance(s,d,l),np.full(len(s),np.nan))
        np.testing.assert_allclose(seq['R2'][1],models.index(s,d,l,l,1)[0],atol=1e-13)
        np.testing.assert_allclose(seq['DebtOnly'][0],path(s,d,l,l,0)[0],atol=1e-4)
        assert (seq['LongDebt'][0]<=seq['R2'][0]).all()
        assert (seq['LongSurplus'][0]>=seq['R2'][0]).all()
        prev=seq['DebtOnly'][0]
        for key in ('Cap0.25','Cap0.5','Cap1','Cap2','R2'):
            assert np.all(seq[key][0]>=prev-1e-4)
            prev=seq[key][0]
        for m,(f,z) in seq.items():
            ev=models.runs(f)
            delta=(marks(f)!=marks(x)).sum(1)
            off=sum((x<0)&(f>=0));ext=sum((x>=0)&(f<0))
            assert off+ext==delta[0] and sum(f<0)==sum(x<0)-off+ext
            metrics.append([ver,b,m,*fixed.get(m,(np.nan,l,np.nan)),sum(f<0),len(ev),
                            max(ev[:,1]-ev[:,0],default=0),off,ext,*delta])
            if ver!='B':continue
            if m!='Recovery':
                a,t,cap=fixed[m]
                f2,z2=path(s*1e-6,d*1e-6,a,t,cap*h*1e-6)
                np.testing.assert_allclose(z2,z,atol=1e-12)
                if m.startswith('Fit'):
                    j=np.flatnonzero((u==a)&(v==t)&(c==cap))[0]
                    np.testing.assert_allclose(f,fgrid[j],rtol=1e-11,atol=.001)
                for how,y in [('Net',f),('Log',z)]:
                    scores.append([b,m,how,loss(y,x,19,29)[0],loss(y,x,29,39)[0]])
            series.append(pd.DataFrame(dict(Basin_ID=b,Date=dates,Model=m,Net_m3=f,Index=z,
                       InstantNegative=x<0,Negative=f<0,Changed=(x<0)!=(f<0))))
            for i,j in ev:
                events.append([b,m,dates[i],dates[j-1],dates[j] if j<len(x) else '',j-i,i==0,j==len(x)])
mt=frame(metrics,'Input Basin_ID Model u v CapFactor Negative Runs Longest Offset Extended Flips StartDiff RecoveryDiff')
total=mt.groupby(['Input','Model'],as_index=False).agg({k:'max' if k=='Longest' else 'sum' for k in mt.columns[6:]})
for m,n in [('Instant',868),('R2',756),('DebtOnly',898),('Recovery',936)]:
    assert total.query("Input=='B' and Model==@m").Negative.item()==n
events=frame(events,'Basin_ID Model First Last Recovery Months Left Right')
year=events.Basin_ID.map({'Dongjiang':'2004','Panjiang':'2011'}).fillna('0000')
cases=events[(events.First.str[:4]<=year)&(events.Last.str[:4]>=year)]
scores=frame(scores,'Basin_ID Model Predictor Dev Test')
av=scores.groupby(['Model','Predictor']).Test.mean().unstack()
est=frame(near,'Model u v CapFactor Loss GridN NearN uMin uMax vMin vMax Caps')
for row in est.itertuples():
    label='Fit'+row.Model if row.Model!='Instant' else 'Instant'
    assert np.isclose(scores.query("Model==@label and Predictor=='Net'").Dev.mean(),row.Loss)
bounds=pd.concat(edges)
summary=bounds.groupby(['Range','Basin_ID','Status']).size().unstack(fill_value=0)
monthly=pd.concat(series)
assert len(monthly)==2880*15 and len(bounds)==5760
tables=dict(parameters=est,grid=pd.concat(stress),metrics=mt,totals=total,monthly=monthly,
            events=events,typical=cases,performance=scores,average=av.reset_index(),bounds=bounds,
            robustness=summary.reset_index(),changed=monthly[monthly.Changed])
out.mkdir(exist_ok=True)
for name,t in tables.items():
    pathfile=out/(name+'.csv')
    buf=t.to_csv(index=False,lineterminator='\n').encode('utf-8-sig')
    if pathfile.exists():assert pathfile.read_bytes()==buf
    else:pathfile.write_bytes(buf)
assert all(sha(R/f)==h for f,h in source.items())
log=dict(status='PASS',inputs=source,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,outputs={f.name:sha(f) for f in out.glob('*.csv')})
if not (out/'audit.json').exists():(out/'audit.json').write_text(json.dumps(log,indent=2),encoding='utf8')
print(out.name,est.to_string(index=False),total[total.Input=='B'].to_string(index=False),av.round(6),summary,sep='\n')
