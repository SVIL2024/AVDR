import unittest
import numpy as np
from avdr.model import ROOT,decision,calibrate,K,CAL,curves,anomaly
from train_gain import loss
class Reproduction(unittest.TestCase):
    def test_exports(self):
        for case,want in zip('abcd',[[150,150,150,150],[112,None,None,59],[12,12,116,116],[564,564,595,None]]):
            z=np.genfromtxt(ROOT/'examples'/(case+'.csv'),delimiter=',',names=True)
            got=[]
            for method in ['loose_joint','window_dual','window_guided','reference']:
                ref=method=='reference'
                loc=decision(z['anomaly'],z['matched_query'] if ref else z['query'],'window_guided' if ref else method)
                got.append(loc[0] if loc else None)
            self.assertEqual(got,want)
    def test_missing(self):
        v=np.arange(10)/10
        z=dict(v=v,a=v,p=v,b=v,active=np.zeros(10,bool),offsets=[0,10])
        d,_=curves(z,0)
        np.testing.assert_array_equal(d,anomaly(v,np.zeros_like(v)))
    def test_cutoffs(self):
        self.assertEqual(len(CAL['budgets']),15)
        self.assertAlmostEqual(K,1.1874024394063616)
        rows=[(np.full(8,i/100),np.full(8,i/100),k) for k in [0,1] for i in range(100)]
        np.testing.assert_allclose(calibrate(rows),(.89,.94),rtol=0,atol=1e-14)
    def test_gradient(self):
        p=np.arange(16,dtype=float).reshape(2,-1)/16
        data=dict(b=p,p=p,m=p>=0,y=p>.5,donor=np.tile(np.roll(np.arange(8),4),(2,1)))
        def f(x):return loss('scalar',{'log_scale':np.array([x])},data)
        self.assertAlmostEqual(f(0)[1]['log_scale'][0],(f(1e-6)[0]-f(-1e-6)[0])/2e-6,places=6)

