"""python -B run.py. All inputs frozen. No Table 3 or impact data."""
from pathlib import Path
import json,sys,hashlib,platform
import numpy as np
import pandas as pd
sys.dont_write_bytecode=True
if not __debug__:raise RuntimeError('Run with assertions enabled')
P=Path(__file__).resolve().parent
R=P.parents[1]
sys.path.insert(0,str(R/'02_models'))
import models
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
prev=json.loads((P.parent/'mechanisms_v3/d2d7daf541c8/audit.json').read_bytes())
files=[R/'01_inputs/data/monthly_master.csv',R/'01_inputs/data/basin_parameters.csv',R/'02_models/models.py']
for f in files:assert sha(f)==prev['inputs'][f.relative_to(R).as_posix()]
files.extend([P/'protocol.md',P/'run.py'])
sources={f.relative_to(R).as_posix():sha(f) for f in files}
out=P/hashlib.sha256(json.dumps(sources).encode()).hexdigest()[:12]
data,params=[pd.read_csv(f,float_precision='round_trip') for f in files[:2]]
dates=pd.date_range('1979-01','2018-12',freq='MS').strftime('%Y-%m').to_numpy()
starts=np.random.default_rng(20261215).integers(0,28,(2000,10))
def rates(z):
    # Last two axes are blocks and months; forbid synthetic block joins.
    a,b=z[...,:-1],z[...,1:]
    count=lambda m:m.sum(axis=(-2,-1))
    n10,n11,n01,n00=map(count,[a&~b,a&b,~a&b,~a&~b])
    def fraction(x,n):
        return np.divide(x,n,out=np.full(np.shape(n),np.nan),where=n>0)
    r=fraction(n10,n10+n11)
    e=fraction(n01,n00+n01)
    return n10,n11,n01,n00,r,e,1-r,1-r-e
def smooth(z,idx):
    return (z[idx].sum()+.5)/(len(idx)+1)
def score(e):return np.mean(e**2)
def frame(rows,cols):return pd.DataFrame(rows,columns=cols.split())
rates_rows=[]; intervals=[];season=[];warnings=[];probs=[];scores=[];surv=[];cases=[];indexes=[];metrics=[]
for par in params.itertuples():
    b=par.Basin_ID
    g=data[data.Basin_ID==b]
    assert list(g.Date.str[:7])==list(dates)
    S=g.Observed_Runoff_Volume.values
    Ds={v:g['Demand_Volume_'+name].values for v,name in zip('ABC',['Original','Conserving','EqualMonth'])}
    for v,D in Ds.items():
        z=S<D
        for period,i,j in [('Dev',0,360),('Early',0,180),('Late',180,360),('Full',0,480),('TestInternal',360,480)]:
            vals=rates(z[None,i:j])
            assert sum(vals[:4])==j-i-1
            assert vals[0]==len(models.runs(S[i:j]-D[i:j]))-int(z[j-1])
            rates_rows.append([b,v,period,*vals])
    D=Ds['B'];x=S-D;z=x<0
    *_,rho,en,q,delta=rates(z[None,:360])
    assert np.isfinite([rho,en,q,delta]).all()
    # One-step transition matrix and propagation identity.
    T=np.array([[1-en,en],[rho,q]])
    for k in [1,2,3,6,12]:
        power=np.linalg.matrix_power(T,k)
        assert abs(power[1,1]-power[0,1]-delta**k)<1e-12
    blocks=z[:360].reshape(30,12)[starts[:,:,None]+np.arange(3)].reshape(2000,10,36)
    for name,val,vec in zip(['R','E','q','delta'],[rho,en,q,delta],rates(blocks)[4:]):
        intervals.append([b,name,val,*np.nanquantile(vec,[.025,.975]),np.isfinite(vec).sum()])
    # Each index is the target month. Predictors end at t-1.
    train=np.arange(1,360);test=np.arange(360,480)
    prev=z[np.arange(480)-1].astype(int);prev[0]=0
    age=prev.copy();age[2:]+=z[1:-1]&z[:-2]
    # First exposure is left censored if January 1979 is in deficit.
    mon=np.arange(480)%12
    forecasts={}
    for name,group in [('Season',mon),('Chain',prev),('SeasonChain',mon+12*prev),('SeasonAge',mon+12*age)]:
        forecasts[name]=np.array([smooth(z,train[group[train]==group[t]]) for t in test])
    cont=[]
    for m in range(12):
        ix=train[(mon[train]==m)&(prev[train]==1)]
        p=smooth(z,ix);cont.append(p)
        season.append([b,m+1,len(ix),int((~z[ix]).sum()),1-p])
    for name,pred in forecasts.items():
        for t,y in zip(test,pred):probs.append([b,dates[t],name,prev[t],int(z[t]),y,(z[t]-y)**2])
        for subset,sel in [('All',test>=0),('Recovery',prev[test]==1)]:
            scores.append([b,name,subset,sum(sel),score(pred[sel]-z[test[sel]])])
    at_risk=test[prev[test]==1]
    for name,pr in [('RawQ',q),('OldR2asQ',par.r**2)]:
        scores.append([b,name,'Recovery',len(at_risk),score(pr-z[at_risk])])
    for k in [1,2,3,6]:
        origin=np.arange(359,480-k)
        origin=origin[z[origin]]
        future=origin[:,None]+np.arange(1,k+1)
        ok=z[future].all(axis=1)
        p=np.prod(np.array(cont)[future%12],axis=1)
        surv.append([b,k,len(ok),ok.sum(),ok.mean(),q**k,p.mean(),par.r**(2*k),
                     score(q**k-ok),score(p-ok),score(par.r**(2*k)-ok)])
    for i,j in models.runs(x):
        if i==0 or j==480:continue
        gap=-x[i:j].sum()
        cases.append([b,dates[i],dates[j-1],dates[j],j-i,gap,x[j],min(1,x[j]/gap),x[j]>=gap])
    for v,D in Ds.items():
        s0=S<D
        for p in (0,1):
            for name,l in [('Instant',0.),('R2',par.r**2),('Survival',q),('Contrast',delta),('DebtQ',q)]:
                if name=='DebtQ':
                    if p==0:continue
                    carry=0.;a=[]
                    for y in S-D:
                        carry=y+l*min(0.,carry);a.append(carry)
                    f=np.array(a);idx=np.full(len(x),np.nan)
                    assert np.all(f[s0]<0)
                else:
                    if l<0:
                        warnings.append([b,v,p,name,l]);continue
                    f=models.index(S,D,l,l,p)[0];idx=f
                    np.testing.assert_allclose(f,models.index(S/1e6,D/1e6,l,l,p)[0],atol=1e-12)
                n=f<0;ev=models.runs(f)
                offset=(s0&~n).sum();extension=(~s0&n).sum()
                assert n.sum()==s0.sum()-offset+extension
                metrics.append([b,v,p,name,l,n.sum(),len(ev),max(ev[:,1]-ev[:,0],default=0),offset,extension,n[360:].sum()])
                if v=='B':
                    indexes.append(pd.DataFrame(dict(Basin_ID=b,Date=dates,p=p,Model=name,Index=idx,Negative=n)))
rates_df=frame(rates_rows,'Basin_ID Input Period N10 N11 N01 N00 R E q delta')
sc=frame(scores,'Basin_ID Model Target N Brier')
sv=frame(surv,'Basin_ID k N Continued Observed Geometric Seasonal R2 BrierQ BrierSeason BrierR2')
ca=frame(cases,'Basin_ID First Last Exit Duration Gap_m3 ExitSurplus_m3 Fraction FullOffset')
mt=frame(metrics,'Basin_ID Input p Model Lambda Negative Events Longest Offset Extension TestNegative')
total=mt.groupby(['Input','p','Model'],as_index=False).agg(dict(Basin_ID='size',Negative='sum',Events='sum',Longest='max',Offset='sum',Extension='sum',TestNegative='sum'))
summary=total.query("Input=='B'")
assert summary.query("p==1 and Model=='R2'").Negative.item()==756
assert summary.query("p==0 and Model=='Instant'").Negative.item()==868
assert len(probs)==2880 and len(rates_df)==90
tables=dict(transitions=rates_df,bootstrap=frame(intervals,'Basin_ID Parameter Estimate Q025 Q975 Valid'),
    seasonal=frame(season,'Basin_ID TargetMonth AtRisk Exits SmoothedR'),brier=sc,survival=sv,
    monthly_probabilities=frame(probs,'Basin_ID Month Model Previous Observed Pdeficit SquaredError'),
    exits=ca,model_metrics=mt,summary=total,monthly_index=pd.concat(indexes),
    skipped=frame(warnings,'Basin_ID Input p Model Lambda'))
out.mkdir(exist_ok=True)
for name,table in tables.items():
    path=out/(name+'.csv')
    buf=table.to_csv(index=False,lineterminator='\n').encode('utf-8-sig')
    if path.exists():assert path.read_bytes()==buf
    else:path.write_bytes(buf)
assert all(sha(R/f)==h for f,h in sources.items())
record=dict(status='PASS',inputs=sources,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,outputs={f.name:sha(f) for f in out.glob('*.csv')})
if not (out/'audit.json').exists():(out/'audit.json').write_text(json.dumps(record,indent=2),encoding='utf8')
print(out.name)
print(rates_df.query("Input=='B' and Period=='Dev'").round(4).to_string(index=False))
print(sc.groupby(['Target','Model']).Brier.mean())
print(sv.groupby('k').mean(numeric_only=True).round(4).to_string())
print(summary.to_string(index=False))
print(ca.FullOffset.agg(['size','sum','mean']),ca.Fraction.median())
