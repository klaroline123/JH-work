"""Recovery thresholds and partitions for sequences of net monthly balances."""
import numpy as np
from decimal import Decimal as D, getcontext
getcontext().prec=60

def debt(x,r):
    v=np.zeros_like(r,dtype=float)
    ans=[]
    for u in x:
        v=np.maximum(0.,(v if u<0 else v*r)-u)
        ans.append(v)
    return np.stack(ans,axis=-1)

def exact(x,r):
    v=D(0)
    result=[]
    for u in x.tolist():
        v=max(D(0),(v if u<0 else v*D.from_float(float(r)))-D.from_float(u))
        result.append(v>0)
    return np.array(result)

def partition(x):
    # H_t is continuous nondecreasing in r. A changing month has one switch.
    a,b=debt(x,0.)>0,debt(x,1.)>0
    assert np.array_equal(a,x<0) and np.all(b>=a)
    changed=np.where(b&~a)[0]
    lo=np.zeros(len(changed))
    hi=np.ones(len(changed))
    for _ in range(42):
        mid=(lo+hi)/2
        yes=debt(x,mid)[np.arange(len(mid)),changed]>0
        hi=np.where(yes,mid,hi)
        lo=np.where(yes,lo,mid)
    center=(lo+hi)/2
    order=center.argsort()
    cut=center[order]
    assert np.min(np.diff(np.r_[0.,cut,1.]))>5e-11
    for k,r in zip(changed,center):
        assert not exact(x[:k+1],r-1e-11)[-1] and exact(x[:k+1],r+1e-11)[-1]
    e=np.r_[0.,cut,1.]
    probe=(e[:-1]+e[1:])/2
    masks=debt(x,probe)>0
    assert np.array_equal(masks.sum(1),a.sum()+np.arange(len(probe)))
    assert np.array_equal(masks[0],a) and np.array_equal(masks[-1],b)
    assert np.array_equal(np.where(masks[1:]!=masks[:-1])[1],changed[order])
    return e,changed[order],masks
