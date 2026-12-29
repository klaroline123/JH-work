"""Run python -B run.py. Immutable, content-addressed experiment folders."""
from pathlib import Path
import sys, hashlib, json, platform
import numpy as np
import pandas as pd
sys.dont_write_bytecode=True
P=Path(__file__).resolve().parent
R=P.parent
I=R/'01_inputs'
M=R/'02_models'
V=R/'04_validation'
sys.path.insert(0,str(M))
import models as mod

def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

db=I/'data/monthly_master.csv'
pr=I/'data/basin_parameters.csv'
old=I/'results/original_reproduction.csv'
ref=I/'results/monthly_indices.csv'
files=[db,pr,old,ref,M/'models.py',P/'run.py',P/'protocol.md',V/'local_months.csv',V/'table3_review.csv',V/'sources.csv']
hashes={str(f.relative_to(R).as_posix()):digest(f) for f in files}
for f in [db,pr,old,ref]:
    assert digest(f)==json.loads((I/'results/runtime.json').read_text())['sha256'][f.relative_to(I).as_posix()]
run=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()[:12]
out=P/'runs'/run
def read(f):
    return pd.read_csv(f,float_precision='round_trip')
data=read(db)
pars=read(pr).set_index('Basin_ID')
legacy=read(old)
prior=read(ref)
local=read(V/'local_months.csv')
assert len(data)==2880 and not data.isna().any().any()
assert list(data.Basin_ID.unique())==list(pars.index)
grid=np.arange(100)/100
names={'A':'Original','B':'Conserving','C':'EqualMonth'}
dates=pd.date_range('1979-01','2018-12',freq='MS')
months=dates.strftime('%Y-%m')
def get(b):
    g=data[data.Basin_ID==b]
    assert list(g.Date)==list(dates.strftime('%Y-%m-%d'))
    return g.Observed_Runoff_Volume.to_numpy(),{v:g['Demand_Volume_'+n].to_numpy() for v,n in names.items()},np.log(g.Observed_Runoff_Rate.to_numpy())
def calc(s,d,l,p):
    return mod.index(s,d,l,l,p)[0]
def predict(z,q,cut,end):
    # Target months Jan 1980 onward, regress on immediately preceding month.
    # Center both response and predictor per target calendar month in training.
    x=z[11:12*(end-1978)-1].reshape(-1,12)
    y=q[12:12*(end-1978)].reshape(-1,12)
    n=cut-1979
    xm,ym=x[:n].mean(0),y[:n].mean(0)
    a=x[:n]-xm
    den=(a*a).sum()
    slope=(a*(y[:n]-ym)).sum()/den if den else 0.
    fit=ym+slope*(x[n:]-xm)
    return fit-y[n:],ym-y[n:],slope
def loss(e,base):
    return np.mean(e**2)/np.mean(base**2)
def summary(z):
    events=mod.runs(z)
    return [int((z<0).sum()),len(events),max(events[:,1]-events[:,0],default=0),max(0,-z.min())]
def flags(z):
    neg=z<0
    return np.array([neg,np.r_[False,neg[1:]&~neg[:-1]],np.r_[False,~neg[1:]&neg[:-1]]])
def calibration(s,d,q,p):
    # Even the last index supplied to the grid omits December 2008 and all test data.
    rows=[]
    for l in grid:
        z=calc(s[:359],d[:359],l,p)
        e,c,_=predict(z,q[:360],1998,2008)
        rows.append([loss(e,c),loss(e[:5],c[:5]),loss(e[5:],c[5:])])
    return np.array(rows)
def choose(L):
    ok=grid[L[:,0]<=1.01*L[:,0].min()]
    return [*grid[L.argmin(0)],L[:,0].min(),len(ok),'|'.join(f'{v:.2f}' for v in ok)]
curves,params,metrics,tests,annual,series,sensitivity=[],[],[],[],[],[],[]
for p in (0,1):
    cv={}
    for b in pars.index:
        s,D,q=get(b)
        cv[b]=calibration(s,D['B'],q,p)
    cv['Shared']=np.mean(list(cv.values()),axis=0)
    for b,L in cv.items():
        params.append([p,b,*choose(L)])
        curves.extend([[p,b,l,*row] for l,row in zip(grid,L)])
    for b,k in pars.iterrows():
        s,D,q=get(b)
        lams={'M0':0.,'M1':k.r**2,'M2':k.r,'M3':choose(cv['Shared'])[0],'M4':choose(cv[b])[0]}
        assert np.isclose(lams['M1'],k.Lambda)
        # Sensitivity assessed after proxy selection, never used as a fit criterion.
        anchor=calc(s,D['B'],lams['M1'],p)
        for l in grid:
            z=calc(s,D['B'],l,p)
            sensitivity.append([p,b,l,*summary(z),sum((z<0)!=(anchor<0))])
        for v,d in D.items():
            models={key:calc(s,d,l,p) for key,l in lams.items()}
            np.testing.assert_allclose(models['M0'],np.log(s/d),atol=1e-13)
            a=prior[(prior.Basin_ID==b)&(prior.p==p)&(prior.Version==v)]
            assert list(a.Date)==list(months)
            np.testing.assert_allclose(models['M1'],a.Index,atol=1e-13)
            # Replicate archived transformation for the legacy comparison only.
            if p==0:
                x=models['M0']
                z=np.r_[0.,0.,x[2:]+k.a*x[1:-1]+k.c*x[:-2]]
                models['AB3']=np.where(z>2,z/2,z)
                if v=='A':
                    np.testing.assert_allclose(models['AB3'],legacy[legacy.Basin_ID==b].Original,atol=1e-13)
            for m,z in models.items():
                delta=(flags(z)!=flags(models['M0'])).sum(axis=1)
                metrics.append([v,b,p,m,lams.get(m),*summary(z),*delta])
                if v=='B':
                    series.append(pd.DataFrame(dict(Basin_ID=b,Month=months,p=p,Model=m,Index=z)))
            if v!='B':
                continue
            for m,z in {**models,'AR1':q,'Season':np.zeros_like(q)}.items():
                e,c,slope=predict(z,q,2008,2018)
                assert e.shape==(10,12) and np.isfinite(e).all()
                tests.append([p,b,m,slope,np.sqrt(np.mean(e**2)),np.mean(abs(e)),loss(e,c)])
                annual.extend([[p,b,m,year,np.mean(row**2)] for year,row in enumerate(e,2009)])
def frame(rows,cols):
    return pd.DataFrame(rows,columns=cols.split())
mt=frame(metrics,'Version Basin_ID p Model Lambda Negative Runs Longest Peak Flips StartDiff RecoveryDiff')
assert mt.query("Version=='A' and Model=='AB3'").Negative.sum()==797
assert mt.query("Version=='B' and p==1 and Model=='M1'").Negative.sum()==756
scores=frame(tests,'p Basin_ID Model Slope RMSE MAE RelativeMSE')
yr=frame(annual,'p Basin_ID Model Year MSE')
base=yr[yr.Model=='M0'].set_index(['p','Basin_ID','Year']).MSE
yr['DeltaMSE_vs_M0']=yr.MSE-base.reindex(pd.MultiIndex.from_frame(yr[['p','Basin_ID','Year']])).values
month=pd.concat(series,ignore_index=True)
assert not month.duplicated(['Basin_ID','Month','p','Model']).any()
# Preserve original evidence scope. No generated absence labels.
diag=local.merge(month,left_on=['候选流域','月份'],right_on=['Basin_ID','Month'],how='left')
assert len(diag)==len(local)*11 and diag.Index.notna().all()
total=mt.groupby(['Version','p','Model'],as_index=False).agg(dict(Negative='sum',Runs='sum',Longest='max',Peak='max',Flips='sum',StartDiff='sum',RecoveryDiff='sum'))
fit=frame(params,'p Basin_ID Lambda Early Late MinimumRelativeMSE Within1pctN Within1pctGrid')
avg=scores.groupby(['p','Model'],as_index=False).RelativeMSE.mean()
avg['SkillVsSeason']=1-avg.RelativeMSE
result=dict(parameters=fit,development=frame(curves,'p Basin_ID Lambda Loss Early Late'),
 sensitivity=frame(sensitivity,'p Basin_ID Lambda Negative Runs Longest Peak FlipsVsM1'),
 metrics=mt,totals=total,proxy_test=scores,proxy_average=avg,annual=yr,monthly_B=month,local_review=diag)
assert all(digest(f)==hashes[f.relative_to(R).as_posix()] for f in files)
out.mkdir(exist_ok=True,parents=True)
for name,df in result.items():
    f=out/(name+'.csv')
    buf=df.to_csv(index=False,lineterminator='\n').encode('utf-8-sig')
    if f.exists():
        assert f.read_bytes()==buf,name
    else:
        f.write_bytes(buf)
if not (out/'audit.json').exists():
    (out/'audit.json').write_text(json.dumps(dict(inputs=hashes,python=platform.python_version(),
        pandas=pd.__version__,numpy=np.__version__,tests='PASS',outputs={f.name:digest(f) for f in out.glob('*.csv')}),indent=2,ensure_ascii=False),encoding='utf8')
print(out.name)
print(fit.iloc[:,:7].to_string(index=False))
print(avg.to_string(index=False))
print(total[total.Version=='B'].to_string(index=False))
