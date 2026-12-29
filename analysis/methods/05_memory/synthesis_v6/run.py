"""Stage 3 synthesis. python -B run.py. Inputs and earlier studies are read-only."""
import sys,hashlib,platform,json
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
sys.dont_write_bytecode=True
from crossings import crossings
if not __debug__:raise RuntimeError("Run with assertions")
P=Path(__file__).resolve().parent
M=P.parent
R=M.parent
sys.path.insert(0,str(R/'02_models'))
import models
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
paths=['runs/e1783327c6c6','balance_v2/aaa72d1600b8','mechanisms_v3/d2d7daf541c8',
       'recovery_v4/84cb37483d0d','repayment_v5/e8265c8c00bb']
names=['monthly_B.csv','monthly.csv','monthly.csv','monthly_index.csv','monthly.csv']
files=[P/'decision.md',P/'run.py',P/'crossings.py']
def read(f):return pd.read_csv(f,float_precision='round_trip')
stages=[]
for i,(path,name) in enumerate(zip(paths,names),1):
    f=M/path/'audit.json'
    audit=json.loads(f.read_bytes())
    g=f.parent/name
    assert sha(g)==audit['outputs'][name]
    files.extend([f,g])
    if i==1:
        base=[R/k for k in audit['inputs'] if k.startswith(('01_inputs/','02_models/'))]
        for key in base:assert sha(key)==audit['inputs'][key.relative_to(R).as_posix()]
        files+=base
    w=read(g).rename(columns={'Month':'Date'})
    w.Date=w.Date.str[:7]
    if i==1:w=w[w.Model.isin(['M3','M4'])].copy()
    elif i==2:w=w[w.Model.isin(['Local','Shared'])].copy()
    elif i==3:w=w[w.Model.isin(['LongDebt','LongSurplus','DebtOnly','Cap0.25','Cap1','Recovery','FitDualCap'])].copy()
    elif i==4:w=w[w.Model.isin(['Survival','Contrast','DebtQ'])].copy()
    else:
        w=w[(w.Input=='B')&(w.Theta>0)].copy()
        w['Model']=w.Scope+w.Theta.astype(str)
    w['Key']='V'+str(i)+'_'+w.Model
    if 'p' in w:w['Key']+='_p'+w.p.astype(str)
    w['N']=w.Negative if 'Negative' in w else w.Index<0
    assert w.N.dtype==bool
    stages.append(w.pivot(index=['Basin_ID','Date'],columns='Key',values='N'))
previous=pd.concat(stages,axis=1)
assert len(previous)==2880 and not previous.isna().any().any()
hist=R.parent/'method_v2/table3_length.csv'
files.append(hist)
finger={f.relative_to(R.parent).as_posix():sha(f) for f in files}
out=P/hashlib.sha256(json.dumps(finger).encode()).hexdigest()[:12]
df,pars,old,check=map(read,base[:4])
keys=list(pars.Basin_ID)
dt=pd.date_range('1979-01','2018-12',freq='MS').strftime('%Y-%m').to_numpy()
periods={'Full':slice(None),'After1979':slice(12,None),'CompleteHY':slice(3,471)}
def frame(rows,cols):return pd.DataFrame(rows,columns=cols.split())
def events(n):
    edges=np.diff(np.r_[0,n,0])
    return np.where(edges==1)[0],np.where(edges==-1)[0]
def marks(n):
    return np.array([n,np.r_[False,n[1:]&~n[:-1]],np.r_[False,~n[1:]&n[:-1]]])
def stats(n):
    i,j=events(n)
    return [n.sum(),len(i),max(j-i,default=0)]
def idx(s,d,l,p):return models.index(s,d,l,l,p)[0]
def status(low,high):
    return np.where(high<0,'Negative',np.where(low>=0,'Nonnegative','Variable'))
comp=[];rootrows=[];allrows=[];part=[];cases=[];by_p={0:[],1:[]}
for row in pars.itertuples():
    b=row.Basin_ID
    g=df[df.Basin_ID==b]
    assert list(g.Date.str[:7])==list(dt) and len(g)==480
    s=g.Observed_Runoff_Volume.values
    d=g.Demand_Volume_Conserving.values
    r=row.r; l=r*r
    vals={'Instant':idx(s,d,0.,0),'Ref':idx(s,d,l,0),'Volume':idx(s,d,l,1),
          'LegacyA':old[old.Basin_ID==b].Original.values}
    for p in [0,1]:
        vals['R_p'+str(p)]=idx(s,d,r,p)
        vals['R23_p'+str(p)]=models.index(s,d,l,r,p)[0]
        vals['AB_p'+str(p)]=models.index(s,d,row.a,row.c/row.a,p)[0]
        for w in [3,6]:vals[f'R2win{w}_p{p}']=models.index(s,d,l,l,p,w)[0]
        for label,v in [('A','Original'),('B','Conserving'),('C','EqualMonth')]:
            z=idx(s,g['Demand_Volume_'+v].values,l,p)
            a=check[(check.Basin_ID==b)&(check.Version==label)&(check.p==p)]
            assert list(a.Date)==list(dt)
            np.testing.assert_allclose(z,a.Index,rtol=0,atol=1e-12)
            if label!='B':vals[f'{label}_p{p}']=z
    vals['AB3norm']=models.index(s,d,row.a,row.c/row.a,0,3)[0]
    x=vals['Instant']
    orig=np.r_[0.,0.,x[2:]+row.a*x[1:-1]+row.c*x[:-2]]
    vals['LegacyB']=np.where(orig>2,orig/2,orig)
    np.testing.assert_allclose(vals['AB3norm'][2:]*(1+row.a+row.c),orig[2:],atol=1e-12)
    scale=np.linspace(.1,2,len(s))
    np.testing.assert_allclose(idx(s*scale,d*scale,l,0),vals['Ref'],atol=1e-12)
    np.testing.assert_allclose(idx(d,s,l,0),-vals['Ref'],atol=1e-12)
    np.testing.assert_allclose(idx(2*d,d,l,0),np.log(2),atol=1e-12)
    for t in range(480):
        wt=l**np.arange(t+1)
        np.testing.assert_allclose(vals['Ref'][t],wt@x[t::-1]/wt.sum(),atol=1e-12)
    oldclass=previous.loc[b].loc[dt]
    signs={k:y<0 for k,y in vals.items()}
    signs.update({k:oldclass[k].values for k in oldclass})
    for name,n in signs.items():
        for window,sl in periods.items():
            y=n[sl];ref=signs['Ref'][sl];z=signs['Instant'][sl]
            # Compare only observed transitions with both adjacent months inside the window.
            comp.append([b,name,window,len(y),*stats(y),int(y[0]),int(y[-1]),sum(z&~y),sum(~z&y),
                         *(marks(ref)!=marks(y)).sum(axis=1)])
        if name in ('Ref','Instant','Volume','LegacyA'):
            for i,j in zip(*events(n)):
                cases.append([b,name,dt[i],dt[j-1],dt[j] if j<480 else '',j-i,i==0,j==480])
    m=pd.DataFrame(dict(Basin_ID=b,Date=dt,r=r,RefLambda=l,**vals))
    m['HistoryEffect']=m.Ref-m.Instant
    m['Direction']=np.select([(x<0)&(m.Ref>=0),(x>=0)&(m.Ref<0)],['Offset','Extended'],default='Unchanged')
    for p in (0,1):
        # The denominator is positive. Only these fixed binary64 coefficients determine signs.
        coeff=models.log_ratio(s,d) if p==0 else s-d
        roots=crossings(coeff)
        by_p[p].append(coeff)
        for t,rs in enumerate(roots):
            for root,lo,hi,sa,sb in rs:
                rootrows.append([p,b,t,dt[t],root,lo,hi,sa,sb])
        m[f'p{p}_crossings']=[len(rs) for rs in roots]
        for band,lower,upper in [('All',0.,1.),('Short',0.,.5),('Historical',l,r)]:
            test=idx(s,d,lower,p)
            vary=[]
            for rs in roots:
                assert all(not(a<=lower<=c or a<=upper<=c) for _,a,c,_,_ in rs)
                vary.append(any(lower<a<upper for _,a,_,_,_ in rs))
            m[f'p{p}_Geo{band}']=np.where(vary,'Variable',status(test,test))
        # Any non-increasing weights are mixtures of uniform prefixes (newest first).
        for length in (3,6,480):
            limits=[]
            for t in range(480):
                w=slice(max(0,t+1-length),t+1)
                if p==0:y=np.cumsum(x[w][::-1])/np.arange(1,len(x[w])+1)
                else:y=np.log(s[w][::-1].cumsum()/d[w][::-1].cumsum())
                limits.append((y.min(),y.max(),y.argmin()+1,y.argmax()+1))
            a,c,imin,imax=map(np.array,zip(*limits))
            m[f'p{p}_Monotone{length}']=status(a,c)
            if length==480:
                m[f'p{p}_min']=a;m[f'p{p}_max']=c
                m[f'p{p}_minWindow']=imin;m[f'p{p}_maxWindow']=imax
                assert np.all((m[f'p{p}_GeoAll']!='Variable')|(status(a,c)=='Variable'))
    allrows.append(m)
monthly=pd.concat(allrows,ignore_index=True)
roots=frame(rootrows,'p Basin_ID Step Date Root Lower Upper LeftSign RightSign')
# Walk the root-separated open cells. A simple root has the same nonnegative
# classification as one of its neighbors, because root enclosures are disjoint.
for p in (0,1):
    cr=roots[roots.p==p].sort_values('Root').reset_index(drop=True)
    assert (cr.Upper.values[:-1]<cr.Lower.values[1:]).all()
    x=np.array(by_p[p])
    neg=x<0
    for j,a in enumerate([*cr.itertuples(),None]):
        low=cr.Root.iloc[j-1] if j else 0.
        high=a.Root if a else 1.
        probe=(low+high)/2
        assert (not j or probe>cr.Upper.iloc[j-1]) and (not a or probe<a.Lower)
        # Check all open cells by vectorized Horner below.
        n=neg.sum(axis=1)
        part.append([p,low,high,probe,n.sum(),*n,*(np.packbits(neg,axis=1).tobytes().hex(),)])
        if a:
            k=keys.index(a.Basin_ID)
            assert neg[k,a.Step]==(a.LeftSign<0)
            neg[k,a.Step]=a.RightSign<0
    selected=part[-(len(cr)+1):]
    lam=np.array([a[3] for a in selected])[:,None]
    f=np.zeros((len(lam),6))
    flags=np.empty((len(lam),6,480),bool)
    for i in range(480):
        f=x[:,i]+lam*f
        flags[:,:,i]=f<0
    assert [r.tobytes().hex() for r in np.packbits(flags,axis=2)]==[a[-1] for a in selected]
    assert np.array_equal(neg,x.cumsum(axis=1)<0)
partition=frame([row[:-1] for row in part],'p LeftRootApprox RightRootApprox InteriorLambda Total '+' '.join(keys))
comparison=frame(comp,'Basin_ID Model Window N Negative Runs Longest LeftCensored RightCensored Offset Extended FlipsVsRef StartDiff RecoveryDiff')
summary=comparison.groupby(['Window','Model'],as_index=False).agg({k:'max' if k=='Longest' else 'sum' for k in comparison.columns[3:]})
full=summary.query("Window=='Full'").set_index('Model')
assert full.loc[['LegacyA','Instant','Ref','Volume'],'Negative'].tolist()==[797,868,806,756]
rob=[]
for col in monthly:
    if '_Geo' in col or '_Monotone' in col:
        for b,t in [('All',monthly),*monthly.groupby('Basin_ID')]:
            rob.append([b,col,*[(t[col]==z).sum() for z in ['Negative','Nonnegative','Variable']]])
rob=frame(rob,'Basin_ID Scenario Negative Nonnegative Variable')
events=frame(cases,'Basin_ID Model First Last Recovery Duration LeftCensored RightCensored')
h=read(hist)
gap=(h['已记载受灾月数']-h['旧表模拟历时']).clip(lower=0)
assert gap.equals(h['长度短缺_月']) and len(h)==27 and sum(gap>0)==6
out.mkdir(exist_ok=True)
for name,t in dict(monthly=monthly,roots=roots,common_scale=partition,comparison=comparison,summary=summary,
                   robustness=rob,events=events,legacy_duration_check=h).items():
    f=out/(name+'.csv')
    blob=t.to_csv(index=False,lineterminator='\n').encode('utf-8-sig')
    if f.exists():assert f.read_bytes()==blob
    else:f.write_bytes(blob)
assert all(sha(R.parent/f)==v for f,v in finger.items())
log=dict(status='PASS',python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
         scipy=scipy.__version__,inputs=finger,outputs={f.name:sha(f) for f in out.glob('*.csv')})
if not (out/'audit.json').exists():(out/'audit.json').write_text(json.dumps(log,indent=2,ensure_ascii=False),encoding='utf8')
print(out.name)
print(rob[rob.Basin_ID=='All'].to_string(index=False))
print(full.loc[['Instant','Ref','Volume','LegacyA','A_p0','C_p0','AB3norm','AB_p0','R23_p0','R2win3_p0','R2win6_p0']].to_string())
print(roots.groupby('p').size())
