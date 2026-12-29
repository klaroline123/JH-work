"""Retrospective SSI comparison. Run with python -B run.py."""
from pathlib import Path
import sys, json, hashlib, platform
import numpy as np
import pandas as pd
import scipy
from scipy.special import ndtri
from scipy.stats import rankdata

if not __debug__:
    raise RuntimeError("Checks require assertions")
sys.dont_write_bytecode = True
P = Path(__file__).resolve().parent
R = P.parents[1]
M = R/'02_models/final_v1'
F = M/'8241e124c7ba'
G = R/'05_memory/synthesis_v6/b0ec4e6e8bc8'
SITES = ['Dongjiang','Yujiang','Xijiang','Beijiang','Hongliu','Panjiang']
dates = pd.date_range('1979-01-01',periods=480,freq='MS')
period = dates.strftime('%Y-%m').to_numpy()[2:]
LAM = dict(L125=.125,L25=.25,H1=.5,H2=2**-.5,All=1.)
models = ['X']+[p+k for p in 'IJ' for k in LAM]
out = {}
inputs = {}


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def pin(path,expected=None):
    h = sha(path)
    if expected:
        assert h==expected,path
    inputs[str(path.relative_to(R)).replace('\\','/')] = h


def source(folder,name,log):
    pin(folder/name,log['outputs'][name])
    return pd.read_csv(folder/name,float_precision='round_trip')


def store(path,data):
    if path.exists():
        assert path.read_bytes()==data, f'Existing file differs: {path}'
    else:
        with path.open('xb') as w:
            w.write(data)


def save(name,rows):
    df = pd.DataFrame(rows)
    out[name+'.csv']=df.to_csv(index=False,lineterminator='\n').encode('utf-8-sig')


def standard(q,first=0):
    # Rank within end calendar month. First two trailing windows are incomplete.
    rank, n = np.full(480,np.nan),np.zeros(480,dtype=int)
    for m in range(12):
        ix = np.arange(m,480,12)
        ix = ix[ix>=first]
        rank[ix] = rankdata(q[ix],method='average')
        n[ix] = len(ix)
    return ndtri((rank-.44)/(n+.12)),rank,n


def blocks(flag):
    edge = np.diff(np.r_[0,flag.astype(int),0])
    return list(zip(np.flatnonzero(edge==1),np.flatnonzero(edge==-1)))


def match(z,negative):
    # Exact interval over all size-k subsets of the tied boundary group.
    k = int(negative.sum())
    if not k:
        return np.nan,0,0,0,0,0.
    cut = np.partition(z,k-1)[k-1]
    lo,tie = z<cut,z==cut
    slots = k-lo.sum()
    both = (negative & lo).sum()
    hits = (negative & tie).sum()
    size = tie.sum()
    return cut,size,slots,both+max(0,slots-size+hits),both+min(hits,slots),both+slots*hits/size


def compare(z,flag,t=-1):
    dry = z<=t
    joint = int((flag & dry).sum())
    k,l = int(flag.sum()),int(dry.sum())
    cut,size,slots,a,b,e = match(z,flag)
    return dict(N=len(z),Stress=k,Low=l,Both=joint,StressOnly=k-joint,LowOnly=l-joint,
                Neither=len(z)-k-l+joint,MatchedMin=a,MatchedMax=b,MatchedMean=e,
                Cut=cut,TieSize=size,Slots=slots)


def ratios(frame):
    frame['Jaccard'] = frame.Both/(frame.Stress+frame.Low-frame.Both)
    for k in ['Min','Max','Mean']:
        frame['Share'+k] = frame['Matched'+k]/frame.Stress
    return frame


def comparison_table(rows,keys):
    df = pd.DataFrame(rows)
    cols = ['N','Stress','Low','Both','StressOnly','LowOnly','Neither','MatchedMin','MatchedMax','MatchedMean']
    total = df.groupby(keys,sort=False,as_index=False)[cols].sum()
    total['Basin']='All'
    return ratios(pd.concat([df,total],ignore_index=True))


def monthly():
    pin(P/'protocol.md','4572bd6e367095ee64aab35a43dc1b51f4e920009a63f45bb4bbfea8ad7348bd')
    pin(P/'run.py')
    pin(F/'audit.json')
    base=json.loads((F/'audit.json').read_text())
    assert base['result']=='PASS'
    for path,h in base['inputs'].items():
        pin(R/path,h)
    sys.path.insert(0,str(M))
    import utwdbi
    master = pd.read_csv(R/'01_inputs/data/monthly_master.csv',float_precision='round_trip')
    frozen = source(F,'monthly.csv',base)
    assert len(master)==len(frozen)==2880
    items=[]
    for b in SITES:
        g=master.loc[master.Basin_ID==b]
        prev=frozen.loc[frozen.Basin==b]
        assert (g.Date==dates.strftime('%Y-%m-%d')).all() and (prev.Date==dates.strftime('%Y-%m')).all()
        q=g.Observed_Runoff_Rate.to_numpy()
        s=g.Observed_Runoff_Volume.to_numpy()
        d=g.Demand_Volume_Conserving.to_numpy()
        sec=g.Days_In_Month.to_numpy()*86400
        np.testing.assert_allclose(s,q*sec,rtol=1e-13)
        np.testing.assert_allclose(d/sec,g.Accounting_Offset+g.Annual_Water_Use/(86400*g.Days_In_Year),rtol=1e-13)
        assert (np.isfinite(q)&(q>0)&np.isfinite(d)&(d>0)).all()
        assert np.array_equal(s,prev.Supply_m3) and np.array_equal(d,prev.Demand_B_m3)
        win=lambda a:np.convolve(a,np.ones(3),'valid')
        q3=np.r_[np.nan,np.nan,win(s)/win(sec)]
        z1,r1,n1=standard(q)
        z3,r3,n3=standard(q3,2)
        fixed=d.sum()/sec.sum()
        data=dict(Basin=b,Date=prev.Date.to_numpy(),Evaluate=np.arange(480)>=2,
                  Q=q,Q3=q3,D=d/sec,FixedD=fixed,FixedX=np.log(q/fixed),
                  Rank1=r1,Ref1=n1,SSI1=z1,Rank3=r3,Ref3=n3,SSI3=z3,
                  SSI1Common=standard(q,2)[0],SSI3Simple=standard(np.r_[np.nan,np.nan,win(q)/3],2)[0],
                  X=np.log(s/d),ClassI=prev.B0_geometric.to_numpy(),ClassJ=prev.B1_geometric.to_numpy())
        for p,prefix in enumerate('IJ'):
            for k,lam in LAM.items():
                v=utwdbi.calculate(dates,s,d,lam,p)
                np.testing.assert_allclose(v,prev[f'B{p}_{k}'],atol=1e-12,rtol=0)
                data[prefix+k]=v
        items.append(pd.DataFrame(data))
    return pd.concat(items,ignore_index=True)


def analyze(df):
    summary,events,cases,pairs,tests,components,discord,alternatives=[],[],[],[],[],[],[],[]
    for b,g in df.groupby('Basin',sort=False):
        y={k:g[k].to_numpy() for k in g.columns}
        x=y['X']<0
        fixed=y['FixedX']<0
        for scale in ['SSI1','SSI3']:
            z=y[scale]
            low=z<=-1
            for k in ['FixedX']+models:
                f=y[k]<0
                for t in [-1,-.5,-1.5]:
                    tests.append(dict(Basin=b,SSI=scale,Model=k,Threshold=t,**compare(z,f,t)))
                if k=='FixedX':
                    continue
                for lowflag in [True,False]:
                    ix=low==lowflag
                    components.append(dict(Basin=b,SSI=scale,Model=k,Low=lowflag,N=ix.sum(),
                        Fixed=(fixed&ix).sum(),UseAdds=(~fixed&x&ix).sum(),UseRemoves=(fixed&~x&ix).sum(),
                        Instant=(x&ix).sum(),MemoryAdds=(~x&f&ix).sum(),MemoryRemoves=(x&~f&ix).sum(),
                        Final=(f&ix).sum()))
            for p in 'IJ':
                for status in ['Negative','Variable','Nonnegative']:
                    for v in [True,False]:
                        ix=(y['Class'+p]==status)&(low==v)
                        discord.append(dict(Basin=b,SSI=scale,Index=p,Status=status,Low=v,N=ix.sum(),
                            Qmedian=np.median(y['Q'][ix]) if ix.any() else np.nan,
                            Dmedian=np.median(y['D'][ix]) if ix.any() else np.nan,
                            RatioMedian=np.median(np.exp(y['X'][ix])) if ix.any() else np.nan))
            alt=y[scale+('Common' if scale=='SSI1' else 'Simple')]
            alternatives.append(dict(Basin=b,SSI=scale,Changed=((alt<=-1)!=low).sum(),
                                     AlternativeLow=(alt<=-1).sum(),PrimaryLow=low.sum(),
                                     BothInstant=((alt<=-1)&x).sum(),BothI05=((alt<=-1)&(y['IH1']<0)).sum()))
        # All endpoint-truncated spells kept. Each records overlap, not one-to-one matching.
        for k in ['SSI1','SSI3','FixedX']+models:
            a=y[k]
            f=a<=-1 if k.startswith('SSI') else a<0
            runs=blocks(f)
            summary.append(dict(Basin=b,Model=k,Months=f.sum(),Runs=len(runs),
                Mean=f.sum()/len(runs) if runs else np.nan,Longest=max([j-i for i,j in runs],default=0),
                Minimum=a.min(),AllMinDates='|'.join(period[a==a.min()])))
            for i,j in runs:
                events.append(dict(Basin=b,Model=k,Start=period[i],End=period[j-1],Months=j-i,
                    Left=i==0,Right=j==478,Minimum=a[i:j].min(),
                    **{ref:int(((y[ref][i:j]<=-1) if 'SSI' in ref else (y[ref][i:j]<0)).sum())
                       for ref in ['SSI1','SSI3','X','IH1','JH1']}))
            if b in ('Dongjiang','Panjiang'):
                start,end = ('2004-04','2005-03') if b=='Dongjiang' else ('2011-08','2012-05')
                ix=(period>=start)&(period<=end)
                overlap=[(i,j) for i,j in runs if period[i]<=end and period[j-1]>=start]
                cases.append(dict(Basin=b,Model=k,Start=start,End=end,Months=f[ix].sum(),
                                  Min=a[ix].min(),Dates='|'.join(period[ix&(a==a[ix].min())]),
                                  Intersecting='|'.join(period[i]+'..'+period[j-1] for i,j in overlap)))
        # Pairwise rank reversals only within a site and calendar month.
        for m in range(1,13):
            idx=np.flatnonzero(g.Date.str.endswith(f'-{m:02d}').to_numpy())
            i,j=np.triu_indices(len(idx),1)
            i,j=idx[i],idx[j]
            dq=y['Q'][j]-y['Q'][i]
            dx=y['X'][j]-y['X'][i]
            strict=(dq*dx<0)&(abs(dx)>1e-12)
            split=x[i]!=x[j]
            pairs.append(dict(Basin=b,Month=m,N=len(i),FlowTies=(dq==0).sum(),RatioTies=(abs(dx)<=1e-12).sum(),
                              Reversed=strict.sum(),Straddle=split.sum(),ReversedStraddle=(strict&split).sum()))
    save('metrics',summary)
    save('spells',events)
    save('cases',cases)
    save('ranks',pairs)
    save('comparison',comparison_table(tests,['SSI','Model','Threshold']))
    save('decomposition',components)
    save('robust',discord)
    save('alternative',alternatives)


def continuous(df):
    roots=source(G,'roots.csv',json.loads((G/'audit.json').read_text()))
    # One root per global breakpoint. At a simple isolated root, zero takes
    # the nonnegative side, so adjacent cells cover all attainable signs.
    rows=[]
    for p,code in enumerate('IJ'):
        r=roots[(roots.p==p)&(roots.Root.between(0,.5))].sort_values('Root')
        assert r.Lower.min()>0 and r.Upper.max()<.5
        assert np.all(r.Lower.to_numpy()[1:]>r.Upper.to_numpy()[:-1])
        bounds=[0,*r.Root,.5]
        flag=(df.X<0).to_numpy(copy=True)
        seen=flag.copy()
        always=flag.copy()
        for step,(left,right) in enumerate(zip(bounds,bounds[1:])):
            if step:
                u=r.iloc[step-1]
                idx=SITES.index(u.Basin_ID)*478+int(u.Step)-2
                assert u.Step>=2 and df.Date.iloc[idx]==u.Date and flag[idx]==(u.LeftSign<0)
                assert u.LeftSign*u.RightSign==-1
                flag[idx]=u.RightSign<0
                seen|=flag
                always&=flag
            for scale in ['SSI1','SSI3']:
                z=df[scale].to_numpy()
                comps=[compare(z[i:i+478],flag[i:i+478]) for i in range(0,len(df),478)]
                totals={key:sum(c[key] for c in comps) for key in comps[0] if key not in ('Cut','Slots','TieSize')}
                rows.append(dict(Index=code,SSI=scale,Left=left,Right=right,Probe=(left+right)/2,**totals))
        assert np.array_equal(flag,df[code+'H1']<0)
        assert np.array_equal(np.where(always,'Negative',np.where(seen,'Variable','Nonnegative')),df['Class'+code])
    cells=ratios(pd.DataFrame(rows))
    save('cells',cells)
    save('ranges',[dict(Index=code,SSI=s,Metric=k,Min=g[k].min(),Max=g[k].max())
                   for (code,s),g in cells.groupby(['Index','SSI'])
                   for k in ['Stress','Both','StressOnly','LowOnly','Jaccard','ShareMin','ShareMax','ShareMean']])


if __name__=='__main__':
    data=monthly()
    save('monthly',data)
    sample=data[data.Evaluate].reset_index(drop=True)
    assert len(sample)==2868 and not sample.isna().any().any()
    analyze(sample)
    continuous(sample)
    meta=dict(inputs=inputs,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
              pandas=pd.__version__,outputs={k:hashlib.sha256(v).hexdigest() for k,v in out.items()})
    digest=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()[:12]
    folder=P/digest
    folder.mkdir(exist_ok=True)
    for f,blob in out.items():
        store(folder/f,blob)
    store(folder/'audit.json',json.dumps(meta,ensure_ascii=False,indent=2).encode())
    print('PASS',digest,len(sample),'paired months')
