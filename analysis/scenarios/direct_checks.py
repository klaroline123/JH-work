"""Independent checks of classification, intensity and pooled metrics."""
from collections import deque
import numpy as np
import pandas as pd

def certify(x):
    k=np.arange(80)
    a=np.lib.stride_tricks.sliding_window_view(np.pad(x,(79,0)),80)[:,::-1].copy()
    # Preserve x_t=0 as an exact nonnegative endpoint, factor for positive lambda.
    for i in np.flatnonzero(x==0):
        assert i
        a[i]=a[i-1]
    plus=np.maximum(a,0);minus=np.minimum(a,0)
    # Conservative bound includes 2^-79 max |x| for omitted terms.
    eps=max(abs(x))*1e-12
    neg=x<0;pos=x>=0
    queue=deque([(0.,.5,np.arange(len(x)),0)])
    while queue:
        l,h,j,depth=queue.popleft()
        lo=l**k;hi=h**k
        low=plus[j]@lo+minus[j]@hi;high=plus[j]@hi+minus[j]@lo
        end=a[j]@hi
        neg[j]|=end < -eps;pos[j]|=end > eps
        active=j[(low<=eps)&(high>=-eps)&~(pos[j]&neg[j])]
        if active.size:
            assert depth<44
            m=(l+h)/2
            queue.extend([(l,m,active,depth+1),(m,h,active,depth+1)])
    return (~pos).sum(),(neg&pos).sum()

def direct(x,lam=.5):
    w=lam**np.arange(len(x))
    return np.convolve(x,w)[:len(x)]/w.cumsum()

def verify_row(row,x):
    u=direct(x)
    f=u<0
    counts=f.reshape(-1,12).sum(0)
    assert [getattr(row,f'N_{i:02d}') for i in range(1,13)]==list(counts)
    durations=[len(s) for s in ''.join(f.astype(int).astype(str)).split('0') if s]
    assert (row.N,row.spells,row.longest)==(sum(durations),len(durations),max(durations,default=0))
    np.testing.assert_allclose([row.S_cum,row.I_max],[-u[f].sum(),max(0.,-u.min())],atol=1e-10)
    assert certify(x)==(row.invariant,row.sensitive)

def aggregate(df,cols):
    assert (df.N==df.dry_N+df.wet_N).all()
    assert (df.months==df.invariant+df.sensitive+df.invariant_non_drought).all()
    np.testing.assert_allclose(df.S_cum/df.N,df.I_mean,equal_nan=True)
    np.testing.assert_allclose(df.N/df.spells,df.mean_duration,equal_nan=True)
    np.testing.assert_allclose(df.invariant*100/df.N,df.invariant_pct_N,equal_nan=True)
    for k,g in df.groupby(cols,sort=False):
        assert len(g)==7
        a=g[g.station=='All'].iloc[0];q=g[g.station!='All']
        for key in ['N','S_cum','invariant','sensitive','dry_N','wet_N','spells']:
            np.testing.assert_allclose(a[key],q[key].sum())
        assert a.longest==q.longest.max() and a.I_max==q.I_max.max()
