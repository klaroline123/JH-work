"""Audit the five manuscript claims. Run with python -B run.py."""
from pathlib import Path
import hashlib,json,sys,platform
import numpy as np
import pandas as pd
import scipy,statsmodels
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests
from statsmodels.api import OLS
from statsmodels.stats.sandwich_covariance import cov_hac
from scipy.stats import t as student

if not __debug__:raise RuntimeError("Assertions required")
sys.dont_write_bytecode=True
P=Path(__file__).resolve().parent
R=P.parent
H=R.parent
W=H.parent
V=R/'05_memory/synthesis_v6'
V6=V/'b0ec4e6e8bc8'
sys.path[:0]=[str(R/'02_models'),str(V)]
from models import index,log_ratio
from crossings import crossings,locate

def interior_roots(y):
    if not (y==0).any():return crossings(y)
    # An exact zero coefficient at lag 0 gives F_t = lambda F_{t-1}.
    # Keep the previous interior roots and handle lambda=0 separately.
    assert y[0]!=0
    lo=hi=y[:1]
    rr=[[]]
    for n,v in enumerate(y[1:],1):
        q=np.arange(1,n+1)/n
        a,b=np.nextafter(q,-np.inf),np.nextafter(q,np.inf)
        lo=np.r_[v,np.nextafter(v+np.nextafter(lo*np.where(lo>=0,a,b),-np.inf),-np.inf)]
        hi=np.r_[v,np.nextafter(v+np.nextafter(hi*np.where(hi>=0,b,a),np.inf),np.inf)]
        rr.append(rr[-1] if v==0 else locate(y[:n+1],lo,hi,0.,1.))
    return rr

def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return pd.read_csv(f,float_precision='round_trip')
a=json.loads((V6/'audit.json').read_bytes())
for k,v in a['inputs'].items():assert sha(H/k)==v
for k,v in a['outputs'].items():assert sha(V6/k)==v
inputs=[R/'01_inputs/data/monthly_master.csv',R/'01_inputs/data/basin_parameters.csv',
        V6/'monthly.csv',V6/'roots.csv',W/'JHchugao/修改/训练数据2.csv',H/'monthly.csv',H/'summary.csv',
        R/'01_inputs/results/original_reproduction.csv',V6/'audit.json',V/'crossings.py',R/'02_models/models.py',
        W/'MS_0527.docx',W/'Abstract_0527(1).docx',W/'JH-审稿意见.docx',H/'sources/GRL2.txt',
        R/'04_validation/table3_review.csv',R/'04_validation/local_city_review.csv',
        H/'workflow_v2/审稿意见逐条清单.csv',P/'protocol.md',P/'run.py']
hashes={f.relative_to(W).as_posix():sha(f) for f in inputs}
out=P/hashlib.sha256(json.dumps(hashes).encode()).hexdigest()[:12]
master,par,m,roots,sector,legacy,old,archive=map(read,inputs[:8])
dates=pd.date_range('1979-01','2018-12',freq='MS').strftime('%Y-%m').to_numpy()
years=np.arange(1979,2018)
ids=par.Basin_ID.tolist()
def table(rows,cols):return pd.DataFrame(rows,columns=cols.split())
def hy(x):return x[...,3:471].reshape(*x.shape[:-1],39,12)
def corr(x,y):
    if min(np.std(x),np.std(y))<1e-13:return np.nan
    return np.corrcoef(x,y)[0,1]
def holm(x):
    ok=np.isfinite(x)
    return np.where(ok,multipletests(np.where(ok,x,1.),method='holm')[1],np.nan)
def runbounds(n):
    edge=np.diff(np.r_[0,n,0])
    return np.where(edge==1)[0],np.where(edge==-1)[0]
def divide(x,y):return x/y if y else np.nan
def fit(x,v,y,dy):
    # Estimate the effect per 10 percentage points, conditional on volume and time.
    if dy:x,v,y=map(np.diff,[x,v,y])
    control=[np.ones(len(y)),(v-v.mean())/v.std()]
    if not dy:control.append(np.arange(len(y))-len(y)/2)
    X=np.column_stack([*control,x*10])
    assert np.linalg.matrix_rank(X)==X.shape[1]
    f=OLS(y,X).fit()
    se=np.sqrt(cov_hac(f,nlags=2,use_correction=True)[-1,-1])
    z=student.ppf(.975,f.df_resid)
    b=f.params[-1]
    r=OLS(x,X[:,:-1]).fit()
    resid=OLS(y,X[:,:-1]).fit().resid
    return [len(y),corr(x,y),corr(x,y)**2,1/(1-r.rsquared),corr(r.resid,resid),
            b,b-z*se,b+z*se,2*student.sf(abs(b/se),f.df_resid) if se>0 else np.nan]
def labels(r):
    yield 'Instant',0,0.
    for p in [0,1]:
        yield f'Ref{p}',p,r*r
        for n,l in [('125',.125),('25',.25),('50',.5),('H2',2**-.5),('100',1.)]:
            yield f'P{p}_{n}',p,l

metrics=[];cases=[];annual=[];scenarios=[];components=[];sector_year=[];reg=[];hist=[];changes=[]
# Combined Q/C/full sign partitions for every basin.
parts={0:[],1:[]}
for j,row in enumerate(par.itertuples()):
    b=row.Basin_ID
    g=master[master.Basin_ID==b]
    prior=m[m.Basin_ID==b]
    og=legacy[legacy.basin==b]
    ar=archive[archive.Basin_ID==b]
    for key in [g.Date,prior.Date,og.date,ar.Date]:assert np.array_equal(key.str[:7],dates)
    s=g.Observed_Runoff_Volume.values
    d=g.Demand_Volume_Conserving.values
    h=g.Days_In_Month.values*86400.
    q=h*row.Q
    c=h*row.C
    volume=g.Annual_Water_Use.values[::12]
    rate=volume/(g.Days_In_Year.values[::12]*86400)
    np.testing.assert_allclose(d,c+np.repeat(rate,12)*h,rtol=1e-13)
    assert (d>q).all() and (d>c).all() and (s>0).all()
    changes.append([b,rate[0]+row.C,rate[-1]+row.C,rate[-1]-rate[0],rate.max()-rate[0],1979+rate.argmax()])
    # Reconstruct the old selected-month regression without using it as a target.
    w=sector[(sector.City_ID==b)&sector.Year.between(1979,2013)].sort_values('Year')
    assert np.array_equal(w.Year,np.arange(1979,2014))
    np.testing.assert_allclose(w['Total water use']*1e9,volume[:35],rtol=1e-12)
    non=(w.IND+w.URB+w.RUR).values
    share=non/(non+w.IRR.values)
    assert ((share>0)&(share<1)).all()
    full,base=og.code.values,og.base.values
    np.testing.assert_allclose(full,ar.Original,atol=1e-12)
    np.testing.assert_allclose(base,ar.MinimumOnly,atol=1e-12)
    select=(full[:420]<0)&(base[:420]<0)
    diff=base[:420]-full[:420]
    assert (diff[select]>=0).all()
    r2=corr(share.repeat(12)[select],diff[select])**2
    ref=old[old.basin==b].iloc[0]
    np.testing.assert_allclose([select.sum(),select.reshape(-1,12).any(1).sum(),r2],[ref.n,ref.years,ref.R2])
    hist.append([b,select.sum(),int(ref.years),r2,(full<0).sum(),(base<0).sum()])
    for p in [0,1]:
        for name,f in [('B',d),('Q',q),('C',c)]:
            if name=='B':
                for z in roots[(roots.p==p)&(roots.Basin_ID==b)].itertuples():
                    parts[p].append((z.Root,z.Lower,z.Upper,j,name,z.Step,z.LeftSign,z.RightSign))
            elif name=='C' and row.C==row.Q:continue
            else:
                y=log_ratio(s,f) if p==0 else s-f
                # If S=Q exactly, classify lambda=0 separately and factor powers out.
                for k,rr in enumerate(interior_roots(y)):
                    for val,lo,hi,le,ri in rr:parts[p].append((val,lo,hi,j,name,k,le,ri))
    for label,p,l in [('OldA',-1,np.nan),*labels(row.r)]:
        if p==-1:
            y,yq=full,base
            yc=None
        else:
            def apply(f):return index(s,f,l,l,p)[0]
            y,yq,yc=map(apply,[d,q,c])
            if label in ('Instant','Ref0','Ref1'):
                np.testing.assert_allclose(y,prior[dict(Instant='Instant',Ref0='Ref',Ref1='Volume')[label]],atol=1e-13)
            assert (y<=yq+1e-12).all() and (y<=yc+1e-12).all()
            # Exact additive log decomposition after normalizing the memory weights.
            def term(f):
                weights=l**np.arange(480)
                avg=np.convolve(np.log(f) if p==0 else f,weights)[:480]/np.cumsum(weights)
                return avg if p==0 else np.log(avg)
            ts,td=term(s),term(d)
            np.testing.assert_allclose(ts-td,y,atol=2e-13,rtol=0)
            def change(v):return hy(v)[-19:].mean(axis=0)-hy(v)[:19].mean(axis=0)
            for month,a1,a2,a3 in zip([4,5,6,7,8,9,10,11,12,1,2,3],change(ts),-change(td),change(y)):
                components.append([b,label,month,a1,a2,a3])
            gap=yq-y
            if label=='Instant':
                np.testing.assert_allclose(gap,np.log((row.C+rate)/row.Q).repeat(12),atol=1e-13)
            ag=gap[:420].reshape(35,12).mean(1)
            am=((y[:420]<0).astype(int)-(yq[:420]<0)).reshape(35,12).sum(1)
            for k in range(35):
                sector_year.append([b,label,1979+k,volume[k]/1e9,share[k],ag[k],am[k]])
            for response,values in [('MeanGap',ag),('ExtraMonths',am)]:
                for dy in [False,True]:
                    reg.append([b,label,response,'Diff' if dy else 'Level',*fit(share,volume[:35]/1e9,values,dy)])
        n=y<0
        i,end=runbounds(n)
        length=end-i
        complete=length[(i>0)&(end<480)]
        deepest=int(y.argmin())
        metrics.append([b,label,p,l,n.sum(),n.mean(),len(i),len(complete),sum(i>0),
                        length.mean() if len(i) else np.nan,max(length,default=0),max(complete,default=0),
                        max(-y.min(),0),dates[deepest] if n.any() else '',-y[n].mean() if n.any() else np.nan,
                        np.maximum(-y,0).mean(),(length>3).sum(),(length<7).sum()])
        count=hy(n).sum(1)
        peak=np.maximum(-hy(y).min(1),0)
        for yr,nn,pk in zip(years,count,peak):annual.append([b,label,yr,nn,pk])
        for yr in ([2004] if b=='Dongjiang' else [2011] if b=='Panjiang' else []):
            for mode in ['HY','CY']:
                start=(yr-1979)*12+3*(mode=='HY')
                k=start+np.argmin(y[start:start+12])
                hit=np.flatnonzero((i<=k)&(end>k))
                if len(hit):
                    u,v=i[hit[0]],end[hit[0]]
                    item=[dates[k],-y[k],1+sum(y<y[k]),dates[u],dates[v-1],v-u,u==0 or v==480]
                else:item=['',0,np.nan,'','',0,False]
                cases.append([b,label,mode,yr,n[start:start+12].sum(),*item])
        nb,nq=n.sum(),sum(yq<0)
        nc=sum(yc<0) if yc is not None else np.nan
        scenarios.append([b,label,nq,nc,nb,nc-nq,nb-nc,nb-nq,divide(nb,nq),
                          np.mean(yq-y),np.mean(yq-yc) if yc is not None else np.nan,
                          np.mean(yc-y) if yc is not None else np.nan,
                          -yq[yq<0].mean() if nq else np.nan,-y[n].mean() if nb else np.nan])
print('inputs and scenarios checked',flush=True)

summary=table(metrics,'Basin Model p Lambda Months Fraction Runs CompleteRuns ObservedStarts MeanDuration Longest LongestComplete Peak PeakDate MeanNegative MeanAll Over3 Below7')
events=table(cases,'Basin Model Calendar Year Months PeakDate Peak StationMonthRank Start End Duration Censored')
ann=table(annual,'Basin Model HY Months Peak')
sc=table(scenarios,'Basin Model Q C Full CminusQ FullMinusC Extra Ratio Gap QtoC CtoFull MeanNegQ MeanNegFull')
decomp=table(components,'Basin Model CalendarMonth Supply Demand Net')
np.testing.assert_allclose(decomp.Supply+decomp.Demand,decomp.Net,atol=2e-13)
sy=table(sector_year,'Basin Model Year Use_billion_m3 NonIrrigationShare MeanGap ExtraMonths')
fits=table(reg,'Basin Model Response Spec N r R2 VIF PartialR Beta10 Low95 High95 HACp')
fits['Holm6']=fits.groupby(['Model','Spec','Response']).HACp.transform(holm)
fits['HolmAll']=holm(fits.HACp)
hist=table(hist,'Basin SelectedMonths Years R2 OldFull OldQ')
changes=table(changes,'Basin Rate1979 Rate2018 Change PeakMinus1979 PeakYear')
# For original-claim auditing, also reproduce the old annual grouping and MK approximation.
from scipy.stats import norm
ii,jj=np.triu_indices(39,1)
def slopes(y):
    dif=y[...,jj].astype(float)-y[...,ii]
    return np.sign(dif).sum(-1),np.median(dif/(jj-ii),axis=-1)*10
legacy_trend=[]
for b in ids:
    z=m[m.Basin_ID==b].LegacyA.to_numpy()
    padded=np.pad(z[3:],(0,3)).reshape(40,12)
    for measure,y in [('Months',(padded<0).sum(1)),('Peak',np.maximum(-padded.min(1),0))]:
        for k in [39,40]:
            a1,a2=np.triu_indices(k,1)
            s=np.sign(y[a2]-y[a1]).sum()
            pval=2*norm.sf(abs(s)/np.sqrt(k*(k-1)*(2*k+5)/18))
            legacy_trend.append([b,measure,k,s,pval])
legacy_trend=table(legacy_trend,'Basin Metric N MK_S OldUntiedP')
# Evaluate all joint sign cells directly, including Q and C scenarios.
detail=[];bands=[];extra_roots=[]
for p in [0,1]:
    e=sorted(parts[p])
    for u,v in zip(e,e[1:]):
        if u[0]==v[0]:
            assert u[6:]==v[6:]  # simultaneous transitions share the nonnegative side
        else:assert u[2]<v[1]
    extra_roots.extend([[p,ids[u[3]],u[4],dates[u[5]],*u[:3],*u[6:]] for u in e if u[4]!='B'])
    edges=np.unique([0.,.5,1.]+[u[0] for u in e])
    grid=np.r_[0.,(edges[:-1]+edges[1:])/2,.5,1.]
    for u in e:
        k=grid[1:-2].searchsorted(u[0])
        assert (k==0 or grid[k]<u[1]) and (k==len(edges)-1 or grid[k+1]>u[2])
    store=[]
    for j,b in enumerate(ids):
        g=master[master.Basin_ID==b]
        def flag(d):
            s=g.Observed_Runoff_Volume.values
            x=log_ratio(s,d) if p==0 else s-d
            signs=np.empty((len(grid),480),bool)
            acc=np.zeros(len(grid))
            for k,v in enumerate(x):
                acc=acc*grid+v
                signs[:,k]=acc<0
            return signs
        h=g.Days_In_Month.values*86400.
        B=flag(g.Demand_Volume_Conserving.values)
        Q=flag(g.Instream_Flow_Requirement.values*h)
        C=flag(g.Accounting_Offset.values*h)
        assert not np.any((Q|C)&~B)
        for sid,z in [('B',B),('C',C),('Q',Q)]:
            source='Q' if sid=='C' and par.C.iloc[j]==par.Q.iloc[j] else sid
            rr=[u for u in e if u[3]==j and u[4]==source]
            assert np.sum(z[2:-2]!=z[1:-3])==len(rr)
            for u in rr:
                ix=edges.searchsorted(u[0])
                assert z[ix,u[5]]==(u[6]<0) and z[ix+1,u[5]]==(u[7]<0)
        nb,nq,nc=[z.sum(1) for z in [B,Q,C]]
        runs=B[:,0].astype(int)+(B[:,1:]&~B[:,:-1]).sum(1)
        longest=np.zeros_like(nb)
        age=np.zeros_like(nb)
        for t0 in range(480):
            age=(age+1)*B[:,t0]
            longest=np.maximum(age,longest)
        yearcount=hy(B).sum(2)
        mk,sen=slopes(yearcount)
        t=pd.DataFrame(dict(p=p,Basin=b,Left=np.r_[0,edges[:-1],.5,1],Right=np.r_[0,edges[1:],.5,1],
                            Probe=grid,Months=nb,Runs=runs,Closed=runs-B[:,0]-B[:,-1],Longest=longest,
                            MeanDuration=np.divide(nb,runs,out=np.full_like(grid,np.nan),where=runs>0),
                            HY2004=yearcount[:,25],HY2011=yearcount[:,32],MK_S=mk,Sen10=sen,
                            Q=nq,C=nc,Extra=nb-nq,Ratio=np.divide(nb,nq,out=np.full_like(grid,np.nan),where=nq>0)))
        store.append(t)
    for col in ['Months','Runs','Closed','Longest','MeanDuration']:
        vals=np.stack([t[col] for t in store])
        for j,t in enumerate(store):
            t[col+'Rank']=np.where(np.isfinite(vals[j]),1+(vals>vals[j]).sum(0),np.nan)
            t[col+'Tied']=(vals==vals[j]).sum(0)>1
    detail+=store
    for t in store:
        for band,limit in [('Short',.5),('Full',1.)]:
            sel=t[t.Probe<=limit]
            for field in t.columns[5:]:
                bands.append([p,t.Basin.iloc[0],band,field,sel[field].min(),sel[field].max(),sel[field].isna().any()])
cells=pd.concat(detail,ignore_index=True)
ranges=table(bands,'p Basin Band Metric Min Max SomeUndefined')
extra_roots=table(extra_roots,'p Basin Scenario Date Root Lower Upper LeftSign RightSign')
print('all sign intervals checked',flush=True)

key=[];Y=[]
for (label,b),g in ann.groupby(['Model','Basin']):
    assert np.array_equal(g.HY,years)
    for meas in ('Months','Peak'):
        key.append([label,b,meas])
        Y.append(g[meas].to_numpy())
Y=np.array(Y)
S,sen=slopes(Y)
D=np.sign(Y[:,jj]-Y[:,ii])
U=2*rankdata(Y,axis=1)-40
K=np.abs(U.cumsum(axis=1)[:,:-1])
T=K.max(1)
splits=['/'.join(map(str,years[1:][k==v])) if v>0 else '' for k,v in zip(K,T)]
test=[]
for L in (3,1,5):
    rng=np.random.default_rng(71209+L-3)
    blocks=[np.arange(39)[k:k+L] for k in range(0,39,L)]
    order=np.stack([np.concatenate([blocks[j] for j in rng.permutation(len(blocks))]) for _ in range(4999)])
    inv=np.argsort(order,axis=1)
    randomized=np.sign(inv[:,jj]-inv[:,ii]).astype(float)@D.T
    assert np.array_equal(randomized[:5],slopes(Y[:,order[:5]])[0].T)
    prob=(1+(np.abs(randomized)>=np.abs(S)).sum(0))/5000
    pett=[]
    for u,obs in zip(U,T):
        boot=np.max(abs(np.cumsum(u[order],axis=1)[:,:-1]),axis=1)
        pett.append((1+sum(boot>=obs))/5000)
    res=table(key,'Model Basin Metric')
    res['Block']=L
    res['MK_S']=S
    res['Sen10']=sen
    res['MKp']=prob
    res['Pettitt']=T
    res['NewStart']=splits
    res['PettittP']=pett
    for _,g in res.groupby('Model'):
        res.loc[g.index,['MKholm','Pholm']]=holm(g[['MKp','PettittP']].to_numpy().ravel()).reshape(-1,2)
    res[['MKglobal','Pglobal']]=holm(res[['MKp','PettittP']].to_numpy().ravel()).reshape(-1,2)
    test.append(res)
tests=pd.concat(test,ignore_index=True)
assert hist.OldFull.sum()==797
assert np.allclose(summary.query("Model=='Ref0'").Months.sum(),806)
assert np.allclose(summary.query("Model=='Ref1'").Months.sum(),756)
assert len(sy)==35*6*13 and len(ann)==39*6*14
assert all(sha(W/k)==v for k,v in hashes.items())
results=dict(metrics=summary,cases=events,annual=ann,scenario=sc,seasonal_decomposition=decomp,
             sector_year=sy,regression=fits,legacy_regression=hist,rate_change=changes,
             legacy_trend=legacy_trend,trend=tests,common_cells=cells,range_summary=ranges,scenario_roots=extra_roots)
out.mkdir(exist_ok=True)
def save(f,blob):
    if f.exists():assert f.read_bytes()==blob
    else:f.write_bytes(blob)
for name,obj in results.items():
    save(out/(name+'.csv'),obj.to_csv(index=False,lineterminator='\n').encode('utf-8-sig'))
meta=dict(status='PASS',python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
          scipy=scipy.__version__,statsmodels=statsmodels.__version__,inputs=hashes,
          outputs={k+'.csv':sha(out/(k+'.csv')) for k in results})
save(out/'audit.json',json.dumps(meta,indent=2,ensure_ascii=False).encode('utf8'))
print(out.name)
print(tests.query("Block==3 and Model in ['Instant','Ref0','Ref1'] and Basin=='Dongjiang'").to_string(index=False))
