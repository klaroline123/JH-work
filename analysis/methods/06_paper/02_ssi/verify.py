"""Independent checks, supplemental diagnostics. No re-fitting or label inputs."""
import csv, sys, json, hashlib, io, calendar
from pathlib import Path
from statistics import NormalDist
from itertools import combinations,groupby
import numpy as np
import pandas as pd

if not __debug__:
    raise RuntimeError("Run without -O")
P=Path(__file__).resolve().parent
R=P.parents[1]
F=P/sys.argv[1]
digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
a=json.loads((F/'audit.json').read_text())
for group,parent in [('inputs',R),('outputs',F)]:
    for name,h in a[group].items():
        assert digest(parent/name)==h,name
read=lambda s:pd.read_csv(F/(s+'.csv'),float_precision='round_trip')
d=read('monthly')
m=pd.read_csv(R/'01_inputs/data/monthly_master.csv',float_precision='round_trip')
cells=read('cells')
metrics=read('metrics')
spells=read('spells')
test=read('comparison')
sample=d[d.Evaluate]
assert len(sample)==2868
ranks=read('ranks')
# Recompute the SSI using counts rather than rankdata, and statistics.NormalDist.
errors=[]
inverse=[]
joint=[]
for b,g in d.groupby('Basin',sort=False):
    raw=m[m.Basin_ID==b]
    assert len(g)==480 and g.SSI3.isna().sum()==2 and g.SSI1.notna().all()
    q=raw.Observed_Runoff_Rate.to_numpy()
    days=raw.Days_In_Month.to_numpy()
    # Reconstruct via monthly rate and days. Check if rounding changes any tie.
    agg=[np.nan,np.nan]+[sum(q[j]*days[j] for j in range(i-2,i+1))/sum(days[i-2:i+1]) for i in range(2,480)]
    for k,x in [(1,q),(3,agg)]:
        for i in range(k-1,480):
            sub=[v for v in x[i%12::12] if np.isfinite(v)]
            r=sum(v<x[i] for v in sub)+(1+sum(v==x[i] for v in sub))/2
            z=NormalDist().inv_cdf((r-.44)/(len(sub)+.12))
            errors.append(abs(z-g[f'SSI{k}'].iloc[i]))
    g=g.iloc[2:]
    # Month-pair diagnostic, recomputed from raw rates and reported annual use.
    # Separate the tiny leap-year contribution with a common 365.25-day year.
    y=raw.Annual_Water_Use.to_numpy()
    flow=raw.Accounting_Offset.to_numpy()
    den=flow+y/(raw.Days_In_Year.to_numpy()*86400)
    common=flow+y/(365.25*86400)
    rev=0
    for i,j in combinations(range(2,480),2):
        if (i-j)%12 or q[i]==q[j]:
            continue
        if q[i]>q[j]:
            i,j=j,i
        if q[i]/den[i]>q[j]/den[j]:
            rev+=1
            inverse.append(dict(Basin=b,LowerFlowDate=raw.Date.iloc[i][:7],HigherFlowDate=raw.Date.iloc[j][:7],
                 Qlow=q[i],Qhigh=q[j],Dlow=den[i],Dhigh=den[j],Vlow=y[i],Vhigh=y[j],
                 ReversedAtCommonYear=q[i]/common[i]>q[j]/common[j],
                 CrossesBalance=q[i]>=den[i] and q[j]<den[j]))
    assert rev==ranks[ranks.Basin==b].Reversed.sum()
    both=(g.SSI1<=-1)&(g.SSI3<=-1)
    neither=(g.SSI1>-1)&(g.SSI3>-1)
    for label,mask in [('Both',both),('Neither',neither),('One',~(both|neither))]:
        joint.append(dict(Basin=b,SSI=label,N=mask.sum(),AlwaysI=((g.ClassI=='Negative')&mask).sum(),
                          NeverI=((g.ClassI=='Nonnegative')&mask).sum(),VariableI=((g.ClassI=='Variable')&mask).sum(),
                          AlwaysJ=((g.ClassJ=='Negative')&mask).sum(),NeverJ=((g.ClassJ=='Nonnegative')&mask).sum(),
                          Fixed=((g.FixedX<0)&mask).sum(),Instant=((g.X<0)&mask).sum()))
    for row in metrics[metrics.Basin==b].itertuples():
        z=g[row.Model].to_numpy()
        f=z<=-1 if row.Model.startswith('SSI') else z<0
        intervals=[list(items) for flag,items in groupby(range(len(f)),key=lambda i:f[i]) if flag]
        assert (sum(f),len(intervals),max(map(len,intervals),default=0))==(row.Months,row.Runs,row.Longest)
        listed=spells[(spells.Basin==b)&(spells.Model==row.Model)]
        assert [(g.Date.iloc[h[0]],g.Date.iloc[h[-1]]) for h in intervals]==list(zip(listed.Start,listed.End))
    for row in test[test.Basin==b].itertuples():
        f=g[row.Model].to_numpy()<0
        z=g[row.SSI].to_numpy()
        count=int(f.sum())
        hit=(z<=row.Threshold)
        assert (f&hit).sum()==row.Both and (f&~hit).sum()==row.StressOnly
        assert (~f&hit).sum()==row.LowOnly and (~f&~hit).sum()==row.Neither
        # Sort tied SSI values first against and then in favour of overlap.
        assert f[np.lexsort((f,z))[:count]].sum()==row.MatchedMin
        assert f[np.lexsort((~f,z))[:count]].sum()==row.MatchedMax
assert max(errors)<1e-12,max(errors)
assert sum(row['CrossesBalance'] for row in inverse)==ranks.ReversedStraddle.sum()
dec=read('decomposition')
assert (dec.Fixed+dec.UseAdds-dec.UseRemoves==dec.Instant).all()
assert (dec.Instant+dec.MemoryAdds-dec.MemoryRemoves==dec.Final).all()
# Independent sign computation at every shared interval probe by convolution.
# For I use log ratios, for J net volume. Check spatial ranks on the shorter period.
s=m.Observed_Runoff_Volume.to_numpy().reshape(6,480)
v=m.Demand_Volume_Conserving.to_numpy().reshape(6,480)
spatial=[]
for code,input_values in [('I',np.log(s/v)),('J',s-v)]:
    selected=cells[cells['Index']==code]
    for lam,group in selected.groupby('Probe'):
        kernel=lam**np.arange(480)
        flags=np.array([np.convolve(series,kernel)[:480][2:]<0 for series in input_values])
        for row in group.itertuples():
            z=sample[row.SSI].to_numpy()
            assert flags.sum()==row.Stress
            assert ((z<=-1)&flags.ravel()).sum()==row.Both
        n=flags.sum(axis=1)
        runs=(flags&~np.c_[np.zeros(6,bool),flags[:,:-1]]).sum(axis=1)
        for i,b in enumerate(d.Basin.unique()):
            spatial.append(dict(Basin=b,Index=code,Probe=lam,Months=n[i],Runs=runs[i],
                                Duration=n[i]/runs[i],TopMonths=n[i]>np.delete(n,i).max(),
                                TopDuration=n[i]/runs[i]>np.delete(n/runs,i).max()))
outdir=F/('checks_'+digest(P/'verify.py')[:10])
outdir.mkdir(exist_ok=True)
def save(name,body):
    file=outdir/name
    if file.exists():
        assert file.read_bytes()==body
    else:
        with file.open('xb') as handle:
            handle.write(body)

hashes={}
for name,rows in [('paired_reversals',inverse),('joint',joint),('spatial',spatial)]:
    body=pd.DataFrame(rows).to_csv(index=False,lineterminator='\n').encode('utf-8-sig')
    save(name+'.csv',body)
    hashes[name]=hashlib.sha256(body).hexdigest()
status=dict(status='PASS',code=digest(P/'verify.py'),audit=digest(F/'audit.json'),outputs=hashes,
            max_SSI_error=max(errors),SSI_checks=len(errors),common_probes=len(spatial)//6,
            independent_classifications=len(spatial)*478,anchor_pairs=len(test[test.Basin!='All']))
save('checks.json',json.dumps(status,indent=2).encode())
print(outdir.name,status)
