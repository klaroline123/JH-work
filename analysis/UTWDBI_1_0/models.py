"""Log supply-demand balance, fixed kernels and positive monthly volumes.
All periods must be contiguous. Data gaps must be handled before calling.
The two implemented orders are p=0 and p=1. No annual input data are edited.
"""
import math
import numpy as np


def vectors(S, D):
    s, d = np.asarray(S, float), np.asarray(D, float)
    if s.ndim != 1 or not s.size or s.shape != d.shape:
        raise ValueError("Expected aligned nonempty one-dimensional vectors")
    if not all(np.all(np.isfinite(x) & (x > 0)) for x in (s,d)):
        raise ValueError("Zero, negative and missing data outside common positive domain")
    return s,d


def validate(alpha, beta):
    if not (0 <= alpha <= 1 and 0 <= beta <= 1):
        raise ValueError("Retention outside [0,1]")


def kernel(size, alpha, beta):
    validate(alpha,beta)
    if not isinstance(size,(int,np.integer)) or size < 1:
        raise ValueError("Need a positive integer window")
    return np.r_[1.,alpha*beta**np.arange(size-1,dtype=int)]


def log_ratio(a,b):
    """Stable log ratio around equality, no explicit ratio at extremes."""
    a,b = vectors(a,b)
    y = np.log(a)-np.log(b)
    mask = np.abs(y)<0.5
    y[mask] = np.log1p((a[mask]-b[mask])/b[mask])
    return y


def aggregate(x, alpha, beta, window=None, history=0.):
    """Returns C_t and last H_t. H contains the beta-filtered *entire* past.
    A scalar H is not enough to restart a finite window, so reject that case.
    """
    validate(alpha,beta)
    if window is not None:
        if history != 0.:
            raise ValueError("Finite-window restart requires input overlap")
        return np.convolve(x,kernel(window,alpha,beta))[:len(x)], None
    y=np.empty(len(x))
    h=history
    with np.errstate(over="raise",invalid="raise"):
        for t,v in enumerate(x):
            y[t]=v+alpha*h
            h=v+beta*h
    if not (np.isfinite(h) and np.isfinite(y).all()):
        raise ArithmeticError("Rescale both input series by a common factor")
    return y,h


def index(S,D,alpha,beta,p,window=None,state=None):
    """For untruncated recursion state is (H_S,H_D,H_balance) or (H_log_ratio,H_1).
    Reuse only for the same p, units and kernel on the next contiguous block.
    Returns index and final state. No clipping or artificial initial months.
    """
    s,d=vectors(S,D)
    if p not in (0,1):
        raise ValueError("Only the two preregistered orders 0,1 are implemented")
    if state is not None and window is not None:
        raise ValueError("Use overlap for a finite window")
    if state is None:
        state=(0.,0.,0.) if p==1 else (0.,0.)
    if len(state)!=(3 if p==1 else 2) or not np.isfinite(state).all():
        raise ValueError("Invalid state")
    hs,hd=state[:2]
    if not np.isfinite([hs,hd]).all() or hd<0 or (p==1 and hs<0):
        raise ValueError("Invalid initial state")
    x,y=(s,d) if p==1 else (log_ratio(s,d),np.ones_like(d))
    a,ha=aggregate(x,alpha,beta,window,hs)
    b,hb=aggregate(y,alpha,beta,window,hd)
    end=(ha,hb)
    if p==1:
        f,hf=aggregate(s-d,alpha,beta,window,state[2])
        end=(ha,hb,hf)
        result=log_ratio(a,b)
        near=np.abs(f)<0.5*b
        result[near]=np.log1p(f[near]/b[near])
        if np.any(np.sign(f)!=np.sign(result)):
            raise ArithmeticError("Unresolved floating-point sign")
    else:
        result=a/b
    if not np.isfinite(result).all():
        raise ArithmeticError("Invalid result")
    return result,None if window is not None else end


def direct_at(S,D,alpha,beta,p):
    """Independent reference for one finite history. Inputs ordered oldest first.
    General p for testing only. Centering and expm1 avoid cancellation near p=0.
    """
    s,d=vectors(S,D)
    w=kernel(len(s),alpha,beta)[::-1]
    keep=w>0
    w=w[keep]
    w=w/math.fsum(w)
    def logmean(x):
        u=np.log(x[keep])
        center=math.fsum(w*u)
        if p==0:
            return center
        z=p*(u-center)
        if np.max(np.abs(z))<0.25:
            return center + math.log1p(math.fsum(w*np.expm1(z)))/p
        z=z+np.log(w)
        return center+float(np.logaddexp.reduce(z))/p
    return logmean(s)-logmean(d)


def runs(x):
    """Half-open [start, stop). At series boundaries a run may be censored."""
    if not np.isfinite(x).all():
        raise ValueError("Do not join events across missing values")
    b=np.r_[False,np.asarray(x)<0,False]
    return np.flatnonzero(b[:-1]!=b[1:]).reshape(-1,2)


def recovery_balance(S,D,rho):
    """Diagnostic only. Returns signed volume, not an index on the same scale."""
    if not 0<=rho<=1:
        raise ValueError("Recovery retention outside [0,1]")
    s,d=vectors(S,D)
    f=0.
    out=[]
    for x in s-d:
        f=x+min(f,0.)*(1. if x<0 else rho)
        out.append(f)
    return np.array(out)

