"""Run with python Rev9_2_SI/code/run_rigidity_stress_test.py from the project root.
Requires numpy, pandas, and scipy. Input units are checked below.
The sign classifier bounds the whole continuous interval, not a lambda grid.
"""
from pathlib import Path
import os, sys
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.stats import t
from threadpoolctl import threadpool_limits

OUT=Path(__file__).resolve().parent
PROJECT=Path(os.environ.get('UTWDBI_PROJECT',Path.cwd()))
R=PROJECT/'JH-R1/UTWDBI重构'
INPUT=R/'01_inputs/data'
names=['Boluo','Guigang','Gaoyao','Shijiao','Wuxuan','Tianshengqiao']
grid=[0.,.2,.4,.6,.8,1.]
theta_values=[0.,.1,.2,.3,.4]
read=lambda f:pd.read_csv(f,float_precision='round_trip')
def save(rows,name):
    df=pd.DataFrame(rows)
    df.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
    return df

def H(x,lam=.5):
    return lfilter([1.],[1.,-lam],x)
def index(q,rate):
    x=np.log(q/rate)
    return H(x)/H(np.ones_like(x))

def signs(x):
    """Bound F(lambda) via the mean value theorem at interval midpoints.
    Keep 64 terms, bounding the tail incl. k=64 by max|x|*2^-63.
    A class change requires two witnesses. One-signed intervals are certified
    by a derivative bound plus floating point allowance. Fail on ambiguity.
    """
    z=np.asarray(x,float)
    scale=max(abs(z))
    K=64
    k=np.arange(K)
    a=np.lib.stride_tricks.sliding_window_view(np.pad(z,(K-1,0)),K)[:,::-1].copy()
    # If the constant coefficient vanishes, factor out lambda for lambda>0.
    for i in np.flatnonzero(z==0):
        j=i
        while j>=0 and z[j]==0: j-=1
        if j<0: raise ArithmeticError('Zero initial history')
        a[i]=a[j]
    L=abs(a)@(k*.5**(k-1))
    pad=scale*(2.**(1-K)+1e-13)
    end=H(z)
    neg=(z<0)|(end < -pad)
    pos=(z>=0)|(end > pad)
    stack=[(0.,.5,np.where(~(neg&pos))[0],0)]
    while stack:
        left,right,i,depth=stack.pop()
        mid=(left+right)*.5
        v=a[i]@(mid**k)
        neg[i]|=v < -pad
        pos[i]|=v > pad
        unresolved=(abs(v)<=L[i]*(right-left)*.5+pad)&~(neg[i]&pos[i])
        ix=i[unresolved]
        if len(ix):
            if depth>48: raise ArithmeticError('Unresolved near-zero interval')
            stack.extend([(left,mid,ix,depth+1),(mid,right,ix,depth+1)])
    assert np.all(neg|pos)
    return ~pos, neg&pos

def metrics(q,h,T,C,V,P,theta,r):
    # r is applied even when theta=0 in the factorial sensitivity test.
    eff=V*(1-theta*(1-P)-r*P)
    D=h*(C+eff/T)
    np.testing.assert_allclose((D-C*h).reshape(-1,12).sum(1),eff,atol=1e-4,rtol=1e-12)
    x=np.log(q*h/D)
    u=H(x)/H(np.ones_like(x))
    f=u<0
    loc=np.flatnonzero(np.diff(np.r_[False,f,False]))
    dur=loc[1::2]-loc[::2]
    inv,sens=signs(x)
    assert np.all(~inv|f) and np.all(~f|inv|sens)
    return dict(Vref_m3=V,P=P,effective_offstream_m3=eff,months=len(x),N=f.sum(),
                dry_N=f.reshape(-1,12)[:,[9,10,11,0,1,2]].sum(),
                spells=len(dur),longest=dur.max(initial=0),peak_abs_drought=max(0.,-u.min()),
                invariant=inv.sum(),sensitive=sens.sum(),invariant_non_drought=(~(inv|sens)).sum())

def baseline(g,row,w,name):
    dt=pd.DatetimeIndex(g.Date)
    assert dt.equals(pd.date_range('1979-01',periods=480,freq='MS'))
    assert np.array_equal(w.Year,np.arange(1979,2014))
    Q,C=row.Q,row.C
    assert Q==max(row.Quality,row.Ecology,row.Navigation,row.Salinity) and C==Q+row.Adjustment
    h=dt.days_in_month.to_numpy()*86400.
    T=(365+dt.is_leap_year.astype(int))*86400.
    q=g.Observed_Runoff_Rate.to_numpy()
    V=g.Annual_Water_Use.to_numpy()
    assert (q>0).all() and (V>0).all()
    np.testing.assert_allclose(q*h,g.Observed_Runoff_Volume)
    np.testing.assert_allclose(V,np.repeat(V[::12],12))
    np.testing.assert_allclose(w['Total water use']*1e9,V[:420:12],rtol=1e-12)
    non=w.IND+w.URB+w.RUR
    np.testing.assert_allclose(non+w.IRR,w['Total water use'],rtol=0,atol=1e-8)
    P=(non/(non+w.IRR)).to_numpy()
    B=C+V/T
    np.testing.assert_allclose(B,g.Demand_Rate_Conserving)
    f=index(q,B)<0
    fq=index(q,Q)<0
    inv,sens=signs(np.log(q/B))
    annual=(f.astype(int)-fq).reshape(-1,12).sum(1)[:35]
    Z=V[:420:12]
    X=np.column_stack((np.ones(35),10*P,(Z-Z.mean())/Z.std(),np.arange(-17,18)))
    ix=np.linalg.inv(X.T@X)
    b=np.linalg.lstsq(X,annual,rcond=None)[0]
    score=(X@ix[:,1])*(annual-X@b)
    se=np.sqrt((score@score+sum(2*(1-k/3)*(score[k:]@score[:-k]) for k in (1,2)))*35/31)
    low,high=b[1]+t.ppf([.025,.975],31)*se
    info=dict(station=name,basin=row.Basin_ID,Q=Q,Delta=row.Adjustment,C=C,Q_N=fq.sum(),
        C_N=(index(q,C)<0).sum(),B_N=f.sum(),equal_N=(index(q,C+V/12/h)<0).sum(),
        invariant=inv.sum(),sensitive=sens.sum(),V2013=Z[-1],Vmean=Z.mean(),
        P1979=P[0],P2013=P[-1],industry2013=w.IND.iloc[-1]/(non+w.IRR).iloc[-1],
        correlation=np.corrcoef(Z,P)[0,1],VIF=ix[1,1]*np.sum((X[:,1]-X[:,1].mean())**2),
        beta10=b[1],low95=low,high95=high)
    return info,(q,h,T,C)

def run():
    if not __debug__: raise RuntimeError('Do not disable assertions')
    monthly=read(INPUT/'monthly_master.csv')
    params=read(INPUT/'basin_parameters.csv')
    sectors=read(PROJECT/'JHchugao/修改/训练数据2.csv')
    assert list(params.Basin_ID)==['Dongjiang','Yujiang','Xijiang','Beijiang','Hongliu','Panjiang']
    data={}; info=[]
    for name,row in zip(names,params.itertuples()):
        g=monthly[monthly.Basin_ID==row.Basin_ID].sort_values('Date')
        w=sectors[(sectors.City_ID==row.Basin_ID)&sectors.Year.between(1979,2013)].sort_values('Year')
        audit,data[name]=baseline(g,row,w,name)
        info.append(audit)
    hist=save(info,'rigidity_baseline_check').set_index('station')
    assert list(hist[['Q_N','C_N','B_N','equal_N','invariant','sensitive']].sum())==[241,274,668,667,604,333]
    print(hist.round(4).to_string())
    rows=[]; cache={}
    for ref in ('V2013','Vmean'):
        for r in (0.,.05):
            for theta in theta_values:
                for key in [*(f'{p:.1f}' for p in grid),'P1979','P2013']:
                    group=[]
                    meta=dict(reference=ref,rigid_cut=r,theta=theta,share_case=key)
                    for name in names:
                        P=hist.at[name,key] if key.startswith('P') else float(key)
                        V=hist.at[name,ref]
                        ck=(name,V,theta*(1-P)+r*P)
                        if ck not in cache: cache[ck]=metrics(*data[name],V,P,theta,r)
                        group.append(dict(meta,station=name,**{**cache[ck],'P':P}))
                    rows.extend(group)
                    total=dict(meta,station='All',P=np.nan if key.startswith('P') else float(key))
                    # Do not sum withdrawals across nested basins.
                    for k in ['months','N','dry_N','spells','invariant','sensitive','invariant_non_drought']:
                        total[k]=sum(d[k] for d in group)
                    for k in ['longest','peak_abs_drought']: total[k]=max(d[k] for d in group)
                    rows.append(total)
    df=pd.DataFrame(rows)
    df['mean_duration']=df.N/df.spells
    df['invariant_pct_all']=100*df.invariant/df.months
    df['invariant_pct_N']=100*df.invariant/df.N
    df['sensitive_pct_all']=100*df.sensitive/df.months
    zero=df.query('theta==0 and rigid_cut==0 and share_case=="P1979"')
    df=df.merge(zero[['station','reference','N']].rename(columns={'N':'N0'}),
                on=['station','reference'],how='left',validate='m:1')
    assert (df.N<=df.N0).all()
    assert (df.query('theta==0 and rigid_cut==0').eval('N==N0')).all()
    df['mitigation']=df.N0-df.N
    df['mitigation_pct']=100*df.mitigation/df.N0
    df['mit_vs_theta0_same_r']=df.groupby(['station','reference','share_case','rigid_cut']).N.transform('first')-df.N
    df['pct_vs_theta0_same_r']=100*df.mit_vs_theta0_same_r/(df.N+df.mit_vs_theta0_same_r)
    assert (df.invariant+df.invariant_non_drought+df.sensitive==df.months).all()
    assert (df.groupby(['reference','rigid_cut','station','share_case']).N.diff().dropna()<=0).all()
    save(df,'rigidity_stress_test_results')
    shifts=[]; marginal=[]
    for keys,g in df.groupby(['station','reference','rigid_cut','theta'],sort=False):
        meta=dict(zip(['station','reference','rigid_cut','theta'],keys))
        by=g.set_index('share_case')
        a,b=by.loc['P1979'],by.loc['P2013']
        shifts.append(dict(meta,Vref_m3=a.Vref_m3,P1979=a.P,P2013=b.P,N0=a.N0,
            N1979=a.N,N2013=b.N,loss=b.N-a.N,relative_pct=100*(b.N-a.N)/a.N,
            dry_loss=b.dry_N-a.dry_N,mit1979=a.mitigation,mit2013=b.mitigation,
            pct1979=a.mitigation_pct,pct2013=b.mitigation_pct,
            invariant2013=b.invariant,sensitive2013=b.sensitive,
            invariant_pct_N2013=b.invariant_pct_N,invariant_pct_all2013=b.invariant_pct_all))
        vals=by.iloc[:6].N.to_numpy()
        assert (np.diff(vals)*np.sign(keys[3]-keys[2])>=0).all()
        if keys[2]==0: assert vals[-1]==a.N0
        for i,j in [(0,5),*((i,i+1) for i in range(5))]:
            slope=(vals[j]-vals[i])/(2*(j-i))
            marginal.append(dict(meta,P_from=grid[i],P_to=grid[j],N_from=vals[i],N_to=vals[j],
                per10pp_40y=slope,per10pp_year=slope/40))
    shift=save(shifts,'rigidity_historical_shift_summary')
    save(marginal,'rigidity_marginal_sensitivity')
    print(shift.query('theta in [.2,.3] and (station=="All" or (reference=="V2013" and rigid_cut==0))').round(3).to_string(index=False))

if __name__=='__main__':
    with threadpool_limits(1):
        run()
