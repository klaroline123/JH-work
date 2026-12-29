import unittest, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'02_models'))
from models import index,kernel,runs,direct_at,recovery_balance,aggregate

def same(x,y):
    np.testing.assert_allclose(x,y,rtol=1e-10,atol=1e-10)

class Models(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(20261214)
        self.s,self.d=np.exp(rng.normal(0,2,(2,47)))
    def test_full_and_finite_against_definition(self):
        for a,b in [(0,0),(0,1),(.58**2,.58),(.8,0),(1,1),(.99,.99),(.32,.32)]:
            for p in [0,1]:
                for m in [1,3,6,None]:
                    s,d=self.s,self.d
                    y,_=index(s,d,a,b,p,m)
                    z=[direct_at(s[max(0,t-(m or t)):t],d[max(0,t-(m or t)):t],a,b,p)
                       for t in range(1,len(s)+1)]
                    same(y,z)
                    if m==1 or a==0:same(y,np.log(s/d))
    def test_fixed_kernel_properties(self):
        s,d=self.s,self.d
        for p in [0,1]:
            f=lambda x,y:index(x,y,.36,.55,p)[0]
            y=f(s,d)
            same(f(s,s),0);same(f(3*d,d),np.log(3))
            same(f(d,s),-y);same(f(s*1e8,d*1e8),y)
            for i in [0,20,45]:
                t=s.copy();t[i]*=2
                self.assertTrue((f(t,d)>=y-1e-12).all())
                self.assertGreater(f(t,d)[i+1],y[i+1])
            self.assertTrue((y>=np.minimum.accumulate(np.log(s/d))-1e-12).all())
            self.assertTrue((y<=np.maximum.accumulate(np.log(s/d))+1e-12).all())
    def test_restart(self):
        for p in [0,1]:
            for a,b in [(.3,.3),(.3,.57),(1.,1.)]:
                f=lambda s,d,h=None:index(s,d,a,b,p,state=h)
                x,h=f(self.s[:21],self.d[:21])
                y,_=f(self.s[21:],self.d[21:],h)
                same(np.r_[x,y],f(self.s,self.d)[0])
    def test_zeros_bounds_missing(self):
        for bad in [np.nan,0,-1,np.inf]:
            for p in [0,1]:
                with self.assertRaises(ValueError):index([bad],[1],.5,.5,p)
                with self.assertRaises(ValueError):index([1],[bad],.5,.5,p)
        for a,b in [(-.5,0),(0,1.1),(1.1,0)]:
            with self.assertRaises(ValueError):kernel(3,a,b)
        with self.assertRaises(ValueError):kernel(0,1,1)
        with self.assertRaises(ValueError):index([1,2],[1],.2,.2,1)
    def test_limit(self):
        s,d=self.s,self.d
        for p in [1.e-12,-1.e-12,1.e-15]:
            same(direct_at(s,d,.5,.5,p),index(s,d,.5,.5,0)[0][-1])
        for p in [0,1]:
            self.assertLess(index([1e9-1.e-6],[1e9],.2,.2,p)[0][0],0)
    def test_no_order_in_p(self):
        for s,d in [([1,1],[.5,1.8]),([.5,1.8],[1,1])]:
            x,y=[index(s,d,1,1,p)[0][-1] for p in [0,1]]
            self.assertLess(x*y,0)
    def test_retention_is_not_ordered(self):
        z=[index([2,.54,1.048],[1]*3,l,l,1)[0][-1] for l in [.13,.23,.33]]
        self.assertEqual(list(np.sign(z)),[1,-1,1])
    def test_status_not_intensity(self):
        self.assertGreater(np.log(149/200),np.log(50/100))
        for s in ([99,50],[100,50]):
            self.assertLess(recovery_balance(s,[100,100],.5)[-1],0)
        x=recovery_balance([160,80,80,115,110],[100]*5,.5)
        same(x,[60,-20,-40,-5,7.5]);same(runs(x),[[1,4]])
        same(runs([-1,0,-1,-1,2,-1]),[[0,1],[2,4],[5,6]])
    def test_strict_balance_and_units(self):
        s=np.array([160,80,80,115,110.])
        d=np.ones_like(s)*100
        f=aggregate(s-d,.5,.5)[0]
        same(f,[60,10,-15,7.5,13.75])
        for p in [0,1]:
            same(index(s,d,.5,.5,p)[0][:2],index(s[:2],d[:2],.5,.5,p)[0])
        self.assertLess(index([2,.48],[1,1],.5,.5,1)[0][-1],0)
        self.assertGreater(index([62,.48*28],[31,28],.5,.5,1)[0][-1],0)
    def test_legacy_identity(self):
        a,b=.26,.133
        y=index(self.s,self.d,a,b/a,0,3)[0]
        x=np.log(self.s/self.d)
        same(y[2:]*(1+a+b),x[2:]+a*x[1:-1]+b*x[:-2])
        self.assertGreater(2,2.01/2)

if __name__=='__main__':
    unittest.main(verbosity=2)

