"""Reproduce response checks from observed monthly flow, annual use and fixed requirements.
From the project root run python rev9_1_work/recalculate.py. No plot is generated.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import lfilter
W=Path(__file__).resolve().parent
R=W.parent/'JH-R1/UTWDBI重构'
P=R/'06_paper'
read=lambda path:pd.read_csv(path,float_precision='round_trip')
inputs=R/'01_inputs/data'
m=read(inputs/'monthly_master.csv')
params=read(inputs/'basin_parameters.csv')
names=read(W.parent/'rigidity_baseline_check.csv').set_index('basin').station
archive=read(R/'03_tests/truncation.csv').query("input=='conserve_days' and kernel=='R2'")
ref=read(P/'11_rev6_audit/thresholds.csv')
model=read(R/'02_models/final_v1/8241e124c7ba/monthly.csv')
def H(x,l):return lfilter([1.],[1.,-l],x)
def metrics(u):
    f=u<0
    return int(f.sum()),int((np.diff(np.r_[0,f.astype(int)])==1).sum())
def curve(s,d,l,k):
    weights=l**np.arange(k)
    agg=lambda v:np.convolve(v,weights)[:len(s)]
    return agg(np.log(s/d))/agg(np.ones_like(s)),np.log(agg(s)/agg(d))
def spells(q):
    a=np.flatnonzero(np.diff(np.r_[False,q,False]))
    return list(zip(a[::2],a[1::2]))
def save(d,s):
    d.to_csv(W/(s+'.csv'),index=False,encoding='utf-8-sig')
    return d
sens=[];cuts=[];checks=[];cases=[];changes=[];series=[]
for z in params.itertuples():
    b=z.Basin_ID;n=names[b]
    g=m[m.Basin_ID==b].sort_values('Date')
    dates=g.Date.str[:7].to_numpy()
    assert (pd.date_range('1979-01',periods=480,freq='MS').strftime('%Y-%m')==dates).all()
    assert max(z.Quality,z.Ecology,z.Navigation,z.Salinity)==z.Q and z.C==z.Q+z.Adjustment
    h=g.Days_In_Month.to_numpy()*86400.
    S=g.Observed_Runoff_Rate.to_numpy()*h
    B=z.C+g.Annual_Water_Use.to_numpy()/(g.Days_In_Year.to_numpy()*86400)
    D=B*h
    np.testing.assert_allclose(D,g.Demand_Volume_Conserving,rtol=1e-12)
    np.testing.assert_allclose(S,g.Observed_Runoff_Volume,rtol=1e-12)
    series.append((S,D))
    for e in [-20,-10,0,10,20]:
        u=H(np.log(S/(h*(B+z.Q*e/100))),.5)/H(np.ones(480),.5)
        count,runs=metrics(u)
        rec=ref[(ref.Basin==b)&(ref.Baseline==str(e))].iloc[0]
        assert (count,runs)==(rec.Months,rec.Runs)
        sens.append([n,e,count,runs])
    l=z.r**2
    assert abs(l-z.Lambda)<1e-14
    full=[H(np.log(S/D),l)/H(np.ones(480),l),np.log(H(S,l)/H(D,l))]
    np.testing.assert_allclose(full,curve(S,D,l,480),atol=1e-13)
    for k in [3,6]:
        short=curve(S,D,l,k)
        for p,tag in enumerate(['UTWDBI','J']):
            x=short[p];v=full[p];ix=np.flatnonzero((x<0)!=(v<0))
            old=archive[(archive.basin==b)&(archive.p==p)&(archive.window==str(k))]
            assert len(old)==1 and int(old.iloc[0].flip)==len(ix)
            cuts.append([n,tag,z.r,l,k,len(ix),int((v<0).sum()),int((x<0).sum())])
            for j in ix:changes.append([n,tag,k,dates[j],v[j],x[j]])
    tab=model[model.Basin==b].sort_values('Date')
    for lab,lam,cc in [('instant',0,'Instant'),('one',.5,'H1'),('two',.5**.5,'H2'),('all',1,'All')]:
        for p,v in enumerate(curve(S,D,lam,480)):
            col='Instant' if lam==0 else f'B{p}_'+cc
            np.testing.assert_allclose(v,tab[col],atol=1e-12)
            checks.append([n,['UTWDBI','J'][p],lab,*metrics(v)])
            if lab=='one' and p==0:
                a,c=next((a,c) for a,c in spells(v<0) if a<=v.argmin()<c)
                year={'Dongjiang':2004,'Panjiang':2011}.get(b)
                inside=sum(f'{year}-04'<=t<=f'{year+1}-03' for t in dates[a:c]) if year else None
                cases.append([n,dates[a],dates[c-1],c-a,year,inside,dates[v.argmin()],v.min()])
a=pd.DataFrame(sens,columns=['station','offset_pct','months','spells'])
for e,g in a.groupby('offset_pct'):
    assert g.loc[g.months.idxmax(),'station']=='Boluo' and g.loc[g.months.idxmin(),'station']=='Shijiao'
    assert g.months.value_counts().max()==1
tot=a.groupby('offset_pct',as_index=False)[['months','spells']].sum()
assert tot.months.tolist()==[476,574,668,791,897] and tot.spells.tolist()==[152,164,180,191,203]
save(pd.concat([a,tot.assign(station='All')]),'thresholds')
t=pd.DataFrame(cuts,columns=['station','index','historical_coefficient','lambda','months_retained','class_changes','N_full','N_short'])
tt=t.groupby(['index','months_retained'],as_index=False)[['class_changes','N_full','N_short']].sum()
save(pd.concat([t,tt.assign(station='All')]),'truncation')
save(pd.DataFrame(changes,columns=['station','index','months_retained','date','full','short']),'changed_months')
a=pd.DataFrame(checks,columns=['station','index','half_life','months','spells'])
save(pd.concat([a,a.groupby(['index','half_life'],as_index=False)[['months','spells']].sum().assign(station='All')]),'memory')
events=pd.DataFrame(cases,columns=['station','first','last','duration','hydrological_year','within_year','peak_date','minimum'])
for c in ['within_year','hydrological_year']:events[c]=events[c].astype('Int64')
save(events,'extremes')
# For every subinterval, bound each polynomial by summing its positive and
# negative coefficients at opposite endpoints. Compare the target with all
# 2879 competitors, including those at the same gauge. J is monotone in its ratio.
S,D=map(np.stack,zip(*series));X=np.log(S/D)
target=(list(params.Basin_ID).index('Panjiang'),np.where(dates=='2011-11')[0][0])
evidence=[]
def certify(lo,hi):
    mid=(lo+hi)/2
    pos=np.maximum(X,0.);neg=np.minimum(X,0.)
    lower=H(pos,lo)+H(neg,hi);upper=H(pos,hi)+H(neg,lo)
    small=H(np.ones_like(X),lo);big=H(np.ones_like(X),hi)
    umin=np.minimum(lower/small,lower/big);umax=np.maximum(upper/small,upper/big)
    jmin=np.log(H(S,lo)/H(D,hi));jmax=np.log(H(S,hi)/H(D,lo))
    bounds=[]
    for mi,ma in [(umin,umax),(jmin,jmax)]:
        mi[target]=np.inf
        bounds.extend([ma[target],mi.min()])
    if min(bounds[1]-bounds[0],bounds[3]-bounds[2])>1e-10:
        evidence.append([lo,hi,*bounds])
    else:
        assert hi-lo>1e-9
        certify(lo,mid);certify(mid,hi)
certify(0.,.5)
save(pd.DataFrame(evidence,columns=['left','right','U_target_upper','U_others_lower','J_target_upper','J_others_lower']),'peak_certificate')
# Bound the episode with two flanking wet months and an invariant negative
# interior. Use the archived exact sign partition for the possible edge pairs.
ar=read(R/'05_results/0cd7fb9a9b10/checks_95d794e9dd/spells.csv')
for b,hy,minlen,maxlen,within in [('Dongjiang',2004,18,19,12),('Panjiang',2011,10,10,8)]:
    g=ar[(ar.Basin==b)&(ar.p==0)]
    assert (g.Duration.min(),g.Duration.max())==(minlen,maxlen)
    for r in g.itertuples():
        assert sum(r.First<=d<=r.Last and f'{hy}-04'<=d<=f'{hy+1}-03' for d in dates)==within
    i=list(params.Basin_ID).index(b)
    ix=lambda s:int(np.flatnonzero(dates==s)[0])
    a,c=ix(g.First.max()),ix(g.Last.min())
    assert (a,c)==(ix(g.First.min())+(b=='Dongjiang'), ix(g.Last.max())-(b=='Dongjiang'))
    def bound_series(lo,hi):
        mn=H(np.maximum(X[i],0.),lo)+H(np.minimum(X[i],0.),hi)
        mx=H(np.maximum(X[i],0.),hi)+H(np.minimum(X[i],0.),lo)
        flank=[ix(g.First.min())-1,ix(g.Last.max())+1]
        middle=(mx[a:c+1]<-1e-10).all()
        ends=(mn[flank]>1e-10).all()
        both_edges=b!='Dongjiang' or max(mn[a-1],mn[c+1])>1e-10
        if middle and ends and both_edges:return
        assert hi-lo>1e-10
        mid=(lo+hi)/2
        bound_series(lo,mid);bound_series(mid,hi)
    bound_series(0.,.5)
    observed=set()
    for l in np.linspace(0,.5,101):
        a0,c0=next((x,y) for x,y in spells(H(X[i],l)<0) if x<=a<y)
        observed.add((dates[a0],dates[c0-1]))
    assert observed==set(zip(g.First,g.Last))
tr=read(P/'01_structure/transition_months.csv')
v=tr[tr.State.isin(['Entry','Return'])]
i=v.B0=='Variable';j=v.B1=='Variable'
assert [len(v),i.sum(),j.sum(),(i&j).sum(),(i&~j).sum(),(~i&j).sum()]==[490,265,265,246,19,19]
assert (v.loc[i&~j,'State']=='Return').all() and (v.loc[j&~i,'State']=='Entry').all()
print(tt.to_string(index=False));print(tot.to_string(index=False));print(events.to_string(index=False))
print('Continuous upper and lower bounds passed on',len(evidence),'subintervals')

