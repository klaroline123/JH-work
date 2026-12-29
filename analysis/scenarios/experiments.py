"""Experiment definitions, seasonal contrasts and continuous sign tests."""
from run_experiments import (O,ROOT,np,pd,sys,names,rev,read,save,scales,cuts,periods)

from crossings import locate

monthcols=[f'N_{k:02d}' for k in range(1,13)]
add=['months','N','dry_N','wet_N','spells','S_cum','invariant','sensitive','invariant_non_drought']+monthcols
def div(x,y):
    return x/y if y else np.nan
def ratios(d):
    d.update(N_pct=100*d['N']/d['months'],I_mean=div(d['S_cum'],d['N']),
        mean_duration=div(d['N'],d['spells']),invariant_pct_all=100*d['invariant']/d['months'],
        invariant_pct_N=100*div(d['invariant'],d['N']))
    return d
def stats(x):
    u=rev.H(x)/rev.H(np.ones(len(x)))
    f=u<0
    L=np.diff(np.flatnonzero(np.diff(np.r_[False,f,False])).reshape(-1,2)).ravel()
    inv,sens=rev.signs(x)
    assert np.all(~inv|f) and np.all(~f|inv|sens)
    v=np.maximum(-u,0)
    n=f.reshape(-1,12).sum(0)
    wet=n[3:9].sum()
    return ratios(dict(months=len(x),N=n.sum(),dry_N=n.sum()-wet,wet_N=wet,spells=len(L),
        longest=L.max(initial=0),S_cum=v.sum(),I_max=v.max(),invariant=inv.sum(),
        sensitive=sens.sum(),invariant_non_drought=(~(inv|sens)).sum(),**dict(zip(monthcols,n))))
def pooled(rows):
    d={k:sum(r[k] for r in rows) for k in add}
    for k in ('longest','I_max'):d[k]=max(r[k] for r in rows)
    return ratios(d)
def balance(a,V):
    h=a['h'];D=h*(a['C']+V/a['T'])
    np.testing.assert_allclose((D-h*a['C']).reshape(-1,12).sum(1),np.broadcast_to(V,h.shape)[::12],rtol=1e-12,atol=1e-4)
    return np.log(a['q']*h/D)

def grid(stations):
    out=[];shift=[];cache={}
    def deficit(a,vol):
        x=balance(a,vol)
        return np.maximum(-rev.H(x)/rev.H(np.ones(x.size)),0.)
    for scale in scales+['Vmax']:
        for theta,r in cuts:
            meta=dict(volume_case='Vmax' if scale=='Vmax' else 'scaled',theta=theta,r=r)
            cases={}
            for key in [*rev.grid,'P1979','P2013']:
                group={}
                for name,a in stations.items():
                    s=a['s_max'] if scale=='Vmax' else scale
                    V=a['Vmax'] if scale=='Vmax' else a['V2013']*s
                    P=a[key] if isinstance(key,str) else key
                    eff=V*(1-theta*(1-P)-r*P)
                    if (name,eff) not in cache:cache[name,eff]=stats(balance(a,eff))
                    group[name]=dict(station=name,s=s,V_ref_m3=V,P=P,V_eff_m3=eff,**cache[name,eff])
                group['All']=dict(station='All',s=np.nan if scale=='Vmax' else scale,
                    P=np.nan if isinstance(key,str) else key,V_ref_m3=np.nan,V_eff_m3=np.nan,**pooled(group.values()))
                cases[key]=group
                out.extend(dict(meta,share_case=str(key),**z) for z in group.values())
            parts=[]
            for name in names+['All']:
                a,b=cases['P1979'][name],cases['P2013'][name]
                z=dict(meta,station=name,s=a['s'],V_ref_m3=a['V_ref_m3'],P1979=a['P'],P2013=b['P'])
                for k in ['N','S_cum','I_mean','I_max','spells','mean_duration','longest','dry_N','wet_N','invariant','sensitive']:
                    z[k+'_1979']=a[k];z[k+'_2013']=b[k]
                z.update(delta_N_loss=b['N']-a['N'],delta_S_loss=b['S_cum']-a['S_cum'],delta_I_mean=b['I_mean']-a['I_mean'],
                         dry_loss=b['dry_N']-a['dry_N'],wet_loss=b['wet_N']-a['wet_N'])
                z['delta_N_pct']=100*div(z['delta_N_loss'],a['N'])
                z['delta_S_pct']=100*div(z['delta_S_loss'],a['S_cum'])
                for k in monthcols:z['loss_'+k[2:]]=b[k]-a[k]
                z['Oct_Nov_loss']=z['loss_10']+z['loss_11']
                z['dry_occupancy_2013_pct']=200*b['dry_N']/b['months']
                z['dry_occupancy_1979_pct']=200*a['dry_N']/a['months']
                if name!='All':
                    before=deficit(stations[name],a['V_eff_m3'])
                    after=deficit(stations[name],b['V_eff_m3'])
                    assert np.all(after>=before-1e-12)
                    parts.append([(after-before)[before>0].sum(),after[before==0].sum()])
                    z['S_existing'],z['S_new']=parts[-1]
                else:
                    z['S_existing'],z['S_new']=np.sum(parts,axis=0)
                np.testing.assert_allclose(z['S_existing']+z['S_new'],z['delta_S_loss'],atol=1e-10)
                z['S_existing_pct']=100*div(z['S_existing'],z['delta_S_loss'])
                assert z['delta_N_loss']==z['dry_loss']+z['wet_loss'] and z['delta_S_loss']>=-1e-10
                shift.append(z)
    df=save(out,'exp1_vp_grid_results')
    ds=save(shift,'exp1_vp_shift_summary')
    assert len(df)==1792 and len(ds)==224
    return df,ds

def roots(x):
    """Bernstein coefficients on [0,.5] for F_t=x_t+lambda*F_(t-1).
    Reuse the project root isolator. An exact zero at lambda=0 is handled
    separately. Positive interior roots are inherited when x_t=0.
    """
    lo=hi=x[:1]
    rr=[];result=[]
    assert x[0]!=0
    for n,v in enumerate(x[1:],1):
        q=.5*np.arange(1,n+1)/n
        l=np.nextafter(q,-np.inf);h=np.nextafter(q,np.inf)
        lo=np.r_[v,np.nextafter(v+np.nextafter(lo*np.where(lo>=0,l,h),-np.inf),-np.inf)]
        hi=np.r_[v,np.nextafter(v+np.nextafter(hi*np.where(hi>=0,h,l),np.inf),np.inf)]
        if v!=0:rr=locate(x[:n+1],lo,hi,0.,.5)
        for center,left,right,sa,sb in rr:
            result.append((center,left,right,n,sa,sb))
    return result

def ranges(xs,rr,limit):
    """Use all distinct roots at a COMMON lambda across gauges. Evaluate
    signs in each open cell, at zero, at 0.5 and exactly at each root.
    Also supply numerical extrema for severity using a dense supplementary
    grid plus roots and both one-sided limits for the conditional mean.
    """
    X=np.vstack([x[:limit] for x in xs])
    events=sorted((c,lo,hi,i,t,sa,sb) for i,rs in enumerate(rr) for c,lo,hi,t,sa,sb in rs if t<limit)
    groups=[]
    for ev in events:
        if groups and groups[-1][0][2]>=ev[1]:
            prev=groups[-1][0]
            assert ev[0]==prev[0] and ev[3]==prev[3] and np.all(X[ev[3],prev[4]+1:ev[4]+1]==0)
            groups[-1].append(ev)
        else:groups.append([ev])
    cs=np.array([g[0][0] for g in groups])
    edges=np.r_[0,cs,.5]
    mids=(edges[1:]+edges[:-1])/2
    lam=np.unique(np.r_[np.linspace(0,.5,5001),mids,cs])
    N=np.zeros(len(lam),int);sp=N.copy();longest=N.copy()
    S=np.zeros_like(lam);peak=S.copy()
    always=[];variable=[]
    for i,x in enumerate(X):
        agg=np.zeros_like(lam);den=np.zeros_like(lam);run=np.zeros_like(N)
        taps={t:[] for t in range(limit)}
        for c,lo,hi,j,t,sa,sb in events:
            if j==i:taps[t].append(np.searchsorted(lam,c))
        for t,v in enumerate(x):
            agg=agg*lam+v;den=den*lam+1
            u=agg/den
            for at in taps[t]:
                assert abs(u[at])<1e-11
                u[at]=0.
            neg=u<0
            always.append(neg.all());variable.append(neg.any() and not neg.all())
            sp+=neg&(run==0);run=(run+1)*neg
            longest=np.maximum(longest,run);N+=neg
            z=np.maximum(-u,0);S+=z;peak=np.maximum(peak,z)
    means=np.divide(S,N,out=np.full_like(S,np.nan),where=N>0)
    ii=np.searchsorted(lam,cs)
    for side in [-1,1]:
        j=ii[N[ii+side]>0]
        means=np.r_[means,S[j]/N[j+side]]
    res={'lambda_root_count':len(cs),'check_invariant':sum(always),'check_sensitive':sum(variable)}
    for k,arr in [('N',N),('spells',sp),('longest',longest),('mean_duration',np.divide(N,sp,out=np.full_like(S,np.nan),where=sp>0)),
                  ('S_cum_num',S),('I_mean_num',means),('I_max_num',peak)]:
        res[k+'_min']=np.nanmin(arr) if np.isfinite(arr).any() else np.nan
        res[k+'_max']=np.nanmax(arr) if np.isfinite(arr).any() else np.nan
    for k,ix in [('min',N.argmin()),('max',N.argmax())]:
        # Prefer an interior witness or an endpoint to a root rounded for CSV.
        j=np.searchsorted(lam,np.r_[0,.5,mids])
        j=j[N[j]==N[ix]]
        res['lambda_N_'+k]=lam[j[0] if j.size else ix]
    return res

def controls(stations):
    rows=[];saved={};control={}
    for case in ['Q','C','B_hist','V2013','cut_P1979','cut_P2013']:
        xs=[];rr=[]
        for name,a in stations.items():
            if case=='Q':x=np.log(a['q']/a['Q'])
            elif case=='C':x=np.log(a['q']/a['C'])
            elif case=='B_hist':x=balance(a,a['V'])
            else:
                v=a['V2013']
                if case.startswith('cut'):v*=1-.3*(1-a[case[4:]])
                x=balance(a,v)
            if x.tobytes() not in saved:saved[x.tobytes()]=roots(x)
            xs.append(x);rr.append(saved[x.tobytes()])
            control[name,case]=rev.H(x)/rev.H(np.ones(len(x)))
        for period,m in periods.items():
            single=[stats(x[:m]) for x in xs]
            for i,(name,d) in enumerate(zip(names+['All'],single+[pooled(single)])):
                ran=ranges(xs,rr,m) if name=='All' else ranges([xs[i]],[rr[i]],m)
                assert d['invariant']==ran.pop('check_invariant') and d['sensitive']==ran.pop('check_sensitive')
                rows.append(dict(period=period,station=name,baseline=case,**d,**ran))
        print('control',case,flush=True)
    df=pd.DataFrame(rows)
    summary=[]
    for (period,station),g in df.groupby(['period','station'],sort=False):
        z=g.set_index('baseline')
        h,c,q,b=[z.loc[k] for k in ('B_hist','C','Q','V2013')]
        info=dict(period=period,station=station)
        for k,short in [('N','N'),('S_cum','S'),('I_mean','I_mean')]:
            for label,ref in [('C',c),('Q',q)]:
                info['delta_'+short+'_off_'+label]=h[k]-ref[k]
                info['decline_'+short+'_'+label+'_pct']=100*div(h[k]-ref[k],h[k])
            info['delta_'+short+'_allocation']=c[k]-q[k]
            info[short+'_2013_minus_C']=b[k]-c[k]
            for p in ['P1979','P2013']:
                cut=z.loc['cut_'+p]
                info[short+'_saved_'+p]=b[k]-cut[k]
                if k!='I_mean':
                    info['offset_'+short+'_'+p+'_pct']=100*div(b[k]-cut[k],b[k]-c[k])
        summary.append(info)
    att=save(summary,'exp2_attribution')
    df=df.merge(att,on=['period','station'],how='left',validate='m:1')
    save(df,'exp2_offstream_removal_control')
    return df,att,control

def execute(stations):
    grid(stations)
    controls(stations)
