"""Certify simple roots on [0,1] for fixed binary64 coefficients."""
import math
import numpy as np
from scipy.optimize import brentq
down,up=-math.inf,math.inf
def signed_value(x,l):
    # Outward-rounded Horner. Input l is nonnegative.
    a=b=float(x[0])
    for v in x[1:]:
        a=math.nextafter(math.nextafter(a*l,down)+float(v),down)
        b=math.nextafter(math.nextafter(b*l,up)+float(v),up)
    return 1 if a>0 else (-1 if b<0 else 0)
def split(lo,hi):
    # de Casteljau at 1/2; multiplications by 1/2 are exact at these magnitudes.
    n=len(lo)
    a,b,c,d=[np.empty(n) for _ in range(4)]
    for j in range(n):
        a[j],b[j]=lo[0],hi[0]
        c[-1-j],d[-1-j]=lo[-1],hi[-1]
        lo=np.nextafter((lo[:-1]+lo[1:])*.5,down)
        hi=np.nextafter((hi[:-1]+hi[1:])*.5,up)
    return (a,b),(c,d)
def locate(x,lo,hi,left,right,depth=0):
    if depth>48: raise ArithmeticError('unresolved interval')
    assert np.all(lo<=hi)
    if lo.min()>0 or hi.max()<0:return []
    if np.all((lo>0)|(hi<0)):
        changes=(np.diff(lo>0)).sum()
        if changes==1:
            # Bernstein variation gives at most one interior root;
            # strict opposite endpoint signs supply existence.
            guess=brentq(lambda l:np.polyval(x,l),left,right,xtol=1e-14)
            for eps in [1e-12,1e-11,1e-10,1e-9]:
                a,b=max(left,guess-eps),min(right,guess+eps)
                sa,sb=signed_value(x,a),signed_value(x,b)
                if sa*sb==-1:return [(guess,a,b,sa,sb)]
            raise ArithmeticError('uncertified root')
    if not ((lo[0]>0 or hi[0]<0) and (lo[-1]>0 or hi[-1]<0)):
        raise ArithmeticError('zero at subdivision boundary or unresolved sign')
    L,H=split(lo,hi)
    mid=(left+right)/2
    return locate(x,*L,left,mid,depth+1)+locate(x,*H,mid,right,depth+1)
def crossings(x):
    # F_t = x_t + lambda F_{t-1}. Multiply each degree n-1 basis
    # polynomial by lambda before adding the degree n constant.
    lo=hi=np.array([x[0]])
    if x[0]==0:raise ArithmeticError('zero initial value')
    result=[[]]
    for n,v in enumerate(x[1:],1):
        if v==0:raise ArithmeticError('zero at lambda=0')
        q=np.arange(1,n+1,dtype=float)/n
        qa=np.nextafter(q,down);qb=np.nextafter(q,up)
        lo=np.r_[v,np.nextafter(v+np.nextafter(lo*np.where(lo>=0,qa,qb),down),down)]
        hi=np.r_[v,np.nextafter(v+np.nextafter(hi*np.where(hi>=0,qb,qa),up),up)]
        result.append(locate(x[:n+1],lo,hi,0.,1.))
    return result
if __name__=='__main__':
    roots=crossings(np.array([1.,-.46,.048]))[-1]
    np.testing.assert_allclose([v[0] for v in roots],[.16,.30])
    print('PASS')

