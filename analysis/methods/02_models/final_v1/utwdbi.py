"""UTWDBI 1.0. Monthly, fixed-scale, positive volumes. See the standalone methods."""
from pathlib import Path
import sys
import math
import numpy as np
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import models

def retention(half_life):
    """Half-life is in monthly steps. 0 and +inf denote the two limiting cases."""
    h=float(half_life)
    if math.isnan(h) or h<0:
        raise ValueError("Expected a nonnegative half-life")
    if h==0:return 0.
    if math.isinf(h):return 1.
    r=math.exp(-math.log(2)/h)
    if r==0 or r==1:raise ValueError("Requested scale outside floating-point resolution")
    return r

def max_retention(months,coverage):
    """Largest lambda giving at least coverage in the latest months for all record lengths."""
    if not isinstance(months,(int,np.integer)) or months<1 or not 0<coverage<=1:
        raise ValueError("Expected positive integer months and 0 < coverage <= 1")
    if coverage==1:return 0.
    r=math.exp(math.log1p(-coverage)/months)
    if r==1:raise ValueError("Scale not representable")
    return r

def calculate(dates,supply,demand,lam,p=0):
    """A single contiguous basin block in chronological order. Split at gaps externally."""
    s,d=models.vectors(supply,demand)
    dt=np.asarray(dates,dtype='datetime64[M]')
    if dt.shape!=s.shape or np.isnat(dt).any() or np.any(np.diff(dt.astype(np.int64))!=1):
        raise ValueError("Require aligned consecutive, unique months for one basin")
    return models.index(s,d,lam,lam,p)[0]

def envelope(supply,demand,p=0):
    """Sharp pointwise range under w0>=1/2 and monotone weights. j=0 denotes instant."""
    s,d=models.vectors(supply,demand)
    if p not in (0,1):raise ValueError("Supported orders are 0 and 1")
    x=models.log_ratio(s,d)
    lo=x.copy()
    hi=x.copy()
    arglo=np.zeros(len(x),int)
    arghi=arglo.copy()
    for t in range(1,len(x)):
        past=slice(t-1,None,-1)
        j=np.arange(1,t+1,dtype=float)
        if p==0:
            y=(x[t]+x[past].cumsum()/j)*.5
        else:
            # w0=1/2, remaining half equally distributed over the previous j months.
            sn=s[t]+s[past].cumsum()/j
            dn=d[t]+d[past].cumsum()/j
            y=models.log_ratio(sn,dn)
            f=(s[t]-d[t])+(s[past]-d[past]).cumsum()/j
            near=abs(f)<.5*dn
            y[near]=np.log1p(f[near]/dn[near])
            if np.any(np.sign(f)!=np.sign(y)):raise ArithmeticError("Check balance in higher precision")
        vertices=np.r_[x[t],y]
        if not np.isfinite(vertices).all():raise ArithmeticError("Check units and numerical range")
        arglo[t]=vertices.argmin()
        arghi[t]=vertices.argmax()
        lo[t]=vertices[arglo[t]]
        hi[t]=vertices[arghi[t]]
    return lo,hi,arglo,arghi
