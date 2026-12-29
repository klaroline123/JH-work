"""Run python -B run.py. No impact labels or fitted retention parameters."""
from pathlib import Path
import sys,json,platform,hashlib
import numpy as np
import pandas as pd
sys.dont_write_bytecode=True
P=Path(__file__).resolve().parent
R=P.parents[1]
sys.path.insert(0,str(R/'02_models'))
import models
if not __debug__: raise RuntimeError("Assertions required")
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
old=P.parent/'recovery_v4/84cb37483d0d'
audit=json.loads((old/'audit.json').read_bytes())
db=R/'01_inputs/data/monthly_master.csv'
mod=R/'02_models/models.py'
for f in [db,mod]:
    assert sha(f)==audit['inputs'][f.relative_to(R).as_posix()]
assert sha(old/'exits.csv')==audit['outputs']['exits.csv']
files=[db,mod,old/'exits.csv',P/'run.py',P/'design.md']
hashes={f.relative_to(R).as_posix():sha(f) for f in files}
out=P/hashlib.sha256(json.dumps(hashes).encode()).hexdigest()[:12]
df=pd.read_csv(db,float_precision='round_trip')
assert len(df)==2880
dates=pd.date_range('1979-01','2018-12',freq='MS').strftime('%Y-%m').to_numpy()
def ledger(s,d,h,t):
    s,d=models.vectors(s,d)
    gap=np.maximum(d-s,0.)
    assert 0<=t<=1 and np.all((h>=0)&(h<=gap))
    plus=np.maximum(s-d,0.)
    new=h*t
    close=np.zeros(len(s)+1)
    paid=np.zeros(len(s))
    for i in range(len(s)):
        paid[i]=min(plus[i],close[i])
        close[i+1]=(close[i]-paid[i])+new[i]
    z=models.log_ratio(s,d+close[:-1])
    assert np.all(close>=0) and np.all(new*paid==0)
    np.testing.assert_allclose(close[1:],np.cumsum(new-paid),atol=.01,rtol=1e-12)
    np.testing.assert_allclose(gap+close[:-1]-plus,close[1:]+(gap-new)-(plus-paid),atol=.001)
    assert np.array_equal(z<0,(gap>0)|(close[:-1]>plus))
    return new,paid,close[:-1],close[1:],z
def critical(h,plus):
    # All suffixes ending at each t. Reversed sums reduce cancellation.
    hs=[];ps=[];th=[]
    for i in range(len(h)):
        a=h[i::-1].cumsum();b=plus[i::-1].cumsum()
        hs.append(a);ps.append(b)
        th.append(np.min(b[a>0]/a[a>0],initial=np.inf))
    return np.array(th),hs,ps
def check_examples():
    s=np.array([5.,10.,8.,14.,12.,10.]);d=np.full(6,10.)
    h=np.maximum(d-s,0.)
    _,_,_,end,z=ledger(s,d,h,1.)
    np.testing.assert_array_equal(end,[5,5,7,3,1,1])
    assert np.all(z<0)
    s[4]=13
    assert ledger(s,d,h,1.)[-1][4]==0
    assert ledger(s,d,h,0.)[-1][1]==0
    a=np.array([3.,9.,10.]);b=np.array([7.,7.,7.])
    h=np.array([4.,0.,0.])
    assert critical(h,np.maximum(a-b,0))[0][1]==.5
    assert ledger(a,b,h,.5)[-1][1]==0 and ledger(a,b,h,.51)[-1][1]<0
    assert ledger(a,b,h,1.)[3][-1]==0
check_examples()
thresholds=[];months=[];summary=[];events=[];delays=[]
for b,g in df.groupby('Basin_ID',sort=False):
    assert list(g.Date.str[:7])==list(dates)
    s=g.Observed_Runoff_Volume.values
    for ver,label in zip('ABC',['Original','Conserving','EqualMonth']):
        d=g['Demand_Volume_'+label].values
        V=d-g.Accounting_Offset.values*g.Days_In_Month.values*86400.
        assert np.all(V>0)
        if ver!='A':
            np.testing.assert_allclose(V.reshape(40,12).sum(1),g.Annual_Water_Use.values[::12],rtol=1e-14)
        gap=np.maximum(d-s,0.);plus=np.maximum(s-d,0.)
        immediate=models.runs(s-d)
        reference={}
        for scope,h in [('Use',np.minimum(gap,V)),('All',gap)]:
            th,hs,ps=critical(h,plus)
            state=np.where(gap>0,'Immediate',np.where(th<1,'Conditional','Clear'))
            thresholds.append(pd.DataFrame(dict(Basin_ID=b,Input=ver,Scope=scope,Date=dates,
                Status=state,CriticalTheta=np.where(gap>0,np.nan,th))))
            last=np.zeros(len(s))
            for t in [0.,.25,.5,.75,1.]:
                new,paid,opening,end,z=ledger(s,d,h,t)
                neg=z<0
                assert np.array_equal(neg,(gap>0)|(t>th))
                np.testing.assert_allclose(end,[max(0,(t*a-c).max()) for a,c in zip(hs,ps)],atol=.002,rtol=1e-12)
                np.testing.assert_allclose(z,ledger(s/1e6,d/1e6,np.minimum(h/1e6,np.maximum(d/1e6-s/1e6,0)),t)[-1],atol=1e-12)
                assert np.all(end>=last-.001)
                last=end
                if scope=='Use':reference[t]=end
                else:assert np.all(end>=reference[t]-.001)
                if not t:np.testing.assert_allclose(z,np.log(s/d),atol=1e-12)
                if scope=='All' and t==1:
                    f=models.recovery_balance(s,d,1)
                    np.testing.assert_allclose(np.minimum(f,0),-end,atol=.001)
                labelrow=[b,ver,scope,t]
                ev=models.runs(z)
                merged=0
                for i,j in ev:
                    linked=int(((immediate[:,0]>=i)&(immediate[:,0]<j)).sum())
                    assert linked>0
                    merged+=linked-1
                    events.append(labelrow+[dates[i],dates[j-1],dates[j] if j<480 else '',j-i,linked,i==0,j==480])
                assert merged==len(immediate)-len(ev)
                summary.append(labelrow+[neg.sum(),len(ev),max(ev[:,1]-ev[:,0],default=0),
                    (neg&(gap==0)).sum(),merged,gap.sum(),new.sum(),paid.sum(),end[-1],end.max()])
                months.append(pd.DataFrame(dict(Basin_ID=b,Input=ver,Scope=scope,Theta=t,Date=dates,
                    Gap=gap,Surplus=plus,Opening=opening,New=new,NotCarried=gap-new,Paid=paid,
                    Unused=plus-paid,Closing=end,Index=z,Negative=neg)))
                if t==0:continue
                # FIFO: the first payment date at which all debt through event end is covered.
                for i,j in immediate:
                    if i==0 or j==len(s):continue
                    rem=end[j-1]
                    k=j
                    while k<len(s) and rem>0:
                        rem=max(0,rem-paid[k]);k+=1
                    idx=k-1 if rem==0 else None
                    if idx is not None:
                        assert idx>=j and plus[idx]>0
                    delays.append(labelrow+[dates[i],dates[j-1],dates[j],gap[i:j].sum(),new[i:j].sum(),
                                  opening[i],plus[j],dates[idx] if idx is not None else '',
                                  idx-j if idx is not None else np.nan,idx is None])
def frame(rows,cols):
    return pd.DataFrame(rows,columns=('Basin_ID Input Scope Theta '+cols).split())
mt=frame(summary,'Negative Runs Longest Extended Merged Gap New Paid Final Peak')
ev=frame(events,'First Last Exit Duration Linked Left Right')
dl=frame(delays,'First Last Exit Gap Added Prior ExitSurplus Settled Delay Censored')
total=mt.groupby(['Input','Scope','Theta'],as_index=False).agg({c:'max' if c in ['Longest','Peak'] else 'sum' for c in mt.columns[4:]})
# Volumes must not be spatially summed across nested stations.
total=total.drop(columns=['Gap','New','Paid','Final','Peak'])
cases=dl.query("Input=='B' and Scope=='All' and Theta==1").reset_index(drop=True)
prev=pd.read_csv(old/'exits.csv')
assert len(cases)==len(prev)==241
for c in ['Basin_ID','First','Last','Exit']:assert cases[c].equals(prev[c])
np.testing.assert_allclose(cases.Gap,prev.Gap_m3,rtol=1e-12)
assert (cases.ExitSurplus>=cases.Gap).sum()==86
assert total.query("Input=='B' and Theta==0").Negative.eq(868).all()
year=ev.Basin_ID.map({'Dongjiang':'2004','Panjiang':'2011'}).fillna('0000')
typical=ev[(ev.First.str[:4]<=year)&(ev.Last.str[:4]>=year)]
ms=pd.concat(months,ignore_index=True)
assert len(ms)==86400 and not ms.duplicated(['Basin_ID','Input','Scope','Theta','Date']).any()
tables=dict(metrics=mt,counts=total,monthly=ms,events=ev,typical=typical,settlement=dl,critical=pd.concat(thresholds))
out.mkdir(exist_ok=True)
for name,table in tables.items():
    f=out/(name+'.csv')
    buf=table.to_csv(index=False,lineterminator='\n').encode('utf-8-sig')
    if f.exists():assert f.read_bytes()==buf
    else:f.write_bytes(buf)
assert all(sha(R/k)==v for k,v in hashes.items())
record=dict(status='PASS',inputs=hashes,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,outputs={f.name:sha(f) for f in out.glob('*.csv')})
if not (out/'audit.json').exists():(out/'audit.json').write_text(json.dumps(record,indent=2),encoding='utf8')
print(out.name)
print(total.query("Input=='B'").to_string(index=False))
print(dl.query("Input=='B'").groupby(['Scope','Theta']).Delay.agg(['count','median','max',lambda v:sum(v==0)]))
print(typical.query("Input=='B' and Scope=='Use'").to_string(index=False))

