"""Recompute the 1.0 application and critical invariants. Run with python -B run.py."""
from pathlib import Path
import json,hashlib,sys,platform
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import linprog
sys.dont_write_bytecode=True
from utwdbi import calculate,retention,max_retention,envelope,models
if not __debug__:raise RuntimeError("Assertions required")
P=Path(__file__).resolve().parent
R=P.parents[1]
d6=R/'05_memory/synthesis_v6/b0ec4e6e8bc8'
d7=R/'05_results/0cd7fb9a9b10'
d8=R/'05_memory/identification_v8/be8650cf3baf'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return pd.read_csv(f,float_precision='round_trip')
files=[P/'specification.md',P/'utwdbi.py',P/'run.py',P.parent/'models.py',
       R/'01_inputs/data/monthly_master.csv',R/'01_inputs/data/basin_parameters.csv',
       d6/'monthly.csv',d7/'metrics.csv',d8/'monthly.csv',P.parent/'example.csv']
for folder in [d6,d7,d8]:
    log=folder/'audit.json'
    files.append(log)
    audit=json.loads(log.read_bytes())
    for f in files:
        if f.parent==folder and f.suffix=='.csv': assert sha(f)==audit['outputs'][f.name]
        if f in files[3:6]:
            entries=[v for k,v in audit['inputs'].items() if k.endswith(f.relative_to(R).as_posix())]
            if f!=files[3] or folder!=d8:assert entries==[sha(f)]
finger={f.relative_to(R).as_posix():sha(f) for f in files}
out=P/hashlib.sha256(json.dumps(finger).encode()).hexdigest()[:12]
m,par,prev,metrics,debt,example=map(read,files[4:10])
def check(x,y):np.testing.assert_allclose(x,y,rtol=1e-12,atol=1e-12)
def counts(a):return [(a==z).sum() for z in ['Negative','Nonnegative','Variable']]
def classify(low,high):return np.where(high<0,'Negative',np.where(low>=0,'Nonnegative','Variable'))
def make(rows,cols):return pd.DataFrame(rows,columns=cols.split())
dates=pd.date_range('1979-01-01',periods=480,freq='MS')
assert len(m)==2880 and m.Basin_ID.unique().tolist()==par.Basin_ID.tolist()
assert len(m[m.Complete_HY])==6*39*12
assert np.array_equal(m.Hydrological_Year,m.Year-(m.Month<4).astype(int))
assert np.array_equal(m.Basin_ID,prev.Basin_ID) and np.array_equal(m.Date.str[:7],prev.Date)
assert (debt.Instant.sum(),debt.Ref0.sum(),debt.Ref1.sum())==(868,806,756)
for p in [0,1]:
    check(calculate(dates[:5],example.S,example.D,.5,p),example['I'+str(p)])
for bad in [['1999-10','1999-12'],['1999-01','1999-01'],['NaT','1999-02']]:
    try:calculate(bad,[1,1],[1,1],.5)
    except ValueError:pass
    else:raise AssertionError('accepted invalid months')
for n in [1,2,3,6,12]:
    for a in [.5,.8,.95,1.]:
        l=max_retention(n,a)
        check(1-l**n,a)
        for t in [1,n,n+1,120,480]:
            w=l**np.arange(t)
            w=w/w.sum()
            assert w[:n].sum()>=a-1e-13
            x=np.ones(t)
            x[-n:]*=np.exp(-.2)
            check(models.index(x,np.ones(t),l,l,0)[0][-1],-.2*w[:n].sum())
# Independent LP check, including linear fractional p=1 via a scale transformation.
def lp_check(s,d,p,bounds):
    for t in (2,5,12,48,120):
        u,v=s[:t][::-1],d[:t][::-1]
        mat=np.diff(np.eye(t),axis=0)
        mat=np.vstack([mat,np.full(t,.5)-np.eye(t)[0]])
        if p==0:c=np.log(u/v);eq=np.ones(t)
        else:c=u/v.mean();eq=v/v.mean()
        for k,sign in enumerate([1,-1]):
            res=linprog(sign*c,A_ub=mat,b_ub=np.zeros(t),A_eq=eq[None,:],b_eq=[1.],
                        bounds=(0,None),method='highs')
            assert res.success
            x=sign*res.fun
            if p==1:x=np.log(x)
            assert abs(x-bounds[k][t-1])<1e-8

anchors=[('Instant',0.),('L125',.125),('L25',.25),('H1',.5),('H2',retention(2)),
         ('H3',retention(3)),('H6',retention(6)),('H12',retention(12)),('All',1.)]
table=[];permonth=[];err=[];mass=[];minabs=[]
for row in par.itertuples():
    b=row.Basin_ID
    g=m[m.Basin_ID==b]
    assert np.array_equal(pd.to_datetime(g.Date),dates)
    assert (g.Station==row.Station).all() and (g.Basin_Name==row.Name).all()
    assert row.Q==max(row.Quality,row.Ecology,row.Navigation,row.Salinity)
    assert row.C==row.Q+row.Adjustment
    assert (g.Accounting_Offset==row.C).all() and (g.Instream_Flow_Requirement==row.Q).all()
    assert np.array_equal(g.Days_In_Month,dates.days_in_month)
    assert np.array_equal(g.Days_In_Year,365+dates.is_leap_year.astype(int))
    h=g.Days_In_Month.to_numpy()*86400.
    s=g.Observed_Runoff_Volume.to_numpy()
    check(s,h*g.Observed_Runoff_Rate)
    v=g.Annual_Water_Use.to_numpy()
    assert np.all(v>0) and np.array_equal(v,np.repeat(v[::12],12))
    prior=prev[prev.Basin_ID==b]
    z=pd.DataFrame(dict(Basin=b,Date=dates.strftime('%Y-%m'),Supply_m3=s,Instant=prior.Instant.to_numpy()))
    for name,col in [('B','Conserving'),('C','EqualMonth')]:
        d=g['Demand_Volume_'+col].to_numpy()
        z['Demand_'+name+'_m3']=d
        check(d,h*row.C+(v*h/(86400*g.Days_In_Year.to_numpy()) if name=='B' else v/12))
        back=(d-h*row.C).reshape(-1,12).sum(1)
        check(back,v[::12])
        mass.extend(abs(back/v[::12]-1))
        for p in (0,1):
            prefix=f'{name}{p}'
            bounds=envelope(s,d,p)
            lp_check(s,d,p,bounds)
            low,high,j,k=bounds
            minabs.extend(np.abs(np.r_[low,high]))
            z[prefix+'_min']=low;z[prefix+'_max']=high
            z[prefix+'_argmin']=j;z[prefix+'_argmax']=k
            z[prefix+'_status']=classify(low,high)
            if name=='C':continue
            geo=prior[f'p{p}_GeoShort'].to_numpy()
            z[prefix+'_geometric']=geo
            assert np.all((z[prefix+'_status']=='Variable')|(z[prefix+'_status']==geo))
            check(calculate(dates,s,d,row.r**2,p),prior['Ref' if p==0 else 'Volume'])
            for label,l in anchors:
                y=calculate(dates,s,d,l,p)
                z[prefix+'_'+label]=y
                # Independent explicit summation of all available lagged values.
                t=np.arange(480)
                u=t[:,None]-t
                K=l**np.maximum(0,u)*(u>=0)
                direct=(K@np.log(s/d))/K.sum(1) if p==0 else np.log((K@s)/(K@d))
                check(y,direct)
                err.append(abs(y-direct).max())
                assert np.array_equal(y<0,direct<0)
                if l<=.5:
                    assert np.all((y>=low-1e-12)&(y<=high+1e-12))
                runs=models.runs(y)
                longest=max((end-start for start,end in runs),default=0)
                n=int(sum(y<0))
                key={'Instant':'Instant','L125':f'P{p}_125','L25':f'P{p}_25','H1':f'P{p}_50',
                     'H2':f'P{p}_H2','All':f'P{p}_100'}.get(label)
                if key:
                    ref=metrics[(metrics.Model==key)&(metrics.Basin==b)].iloc[0]
                    assert [n,len(runs),longest]==[ref.Months,ref.Runs,ref.Longest]
                table.append([b,p,label,l,n,len(runs),longest,max(0.,-y.min()),dates[y.argmin()].strftime('%Y-%m') if n else ''])
    for key,group in [('B_both',['B0','B1']),('BC_p0',['B0','C0']),('BC_both',['B0','B1','C0','C1'])]:
        z[key]=classify(z[[x+'_min' for x in group]].min(axis=1),z[[x+'_max' for x in group]].max(axis=1))
    permonth.append(z)
monthly=pd.concat(permonth,ignore_index=True)
assert min(minabs)>1e-12
summary=[]
for b,g in [('All',monthly),*monthly.groupby('Basin')]:
    for col in monthly:
        if col.endswith(('_geometric','_status')) or col in ('B_both','BC_p0','BC_both'):
            summary.append([b,col,*counts(g[col])])
summary=make(summary,'Basin Scope Negative Nonnegative Variable')
stats=make(table,'Basin p Scale Lambda Months Runs Longest Peak PeakDate')
totals=stats.groupby(['p','Scale','Lambda'],as_index=False).agg(Months=('Months','sum'),Runs=('Runs','sum'),Longest=('Longest','max')).sort_values(['p','Lambda'])
assert np.array_equal(counts(monthly.B0_geometric),[604,1943,333])
assert np.array_equal(counts(monthly.B1_geometric),[504,1966,410])
assert all(sha(R/k)==v for k,v in finger.items())
out.mkdir(exist_ok=True)
def save(f,blob):
    if f.exists():assert f.read_bytes()==blob
    else:f.write_bytes(blob)
audit=dict(result='PASS',python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
           annual_checks=len(mass),max_relative_error=max(mass),direct_months=len(err)*480,
           max_absolute_error=max(err),min_absolute_envelope=min(minabs),lp_extrema=240,inputs=finger,outputs={})
for key,y in dict(monthly=monthly,robustness=summary,by_scale=stats,totals=totals).items():
    f=out/(key+'.csv')
    save(f,y.to_csv(index=False,lineterminator='\n').encode('utf-8-sig'))
    audit['outputs'][f.name]=sha(f)
save(out/'audit.json',json.dumps(audit,indent=2,ensure_ascii=False).encode('utf8'))
print(out.name)
print(summary[summary.Basin=='All'].to_string(index=False))
print(totals.to_string(index=False))
