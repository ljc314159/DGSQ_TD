import unittest
from unittest.mock import patch
import numpy as np
from Code.Method.Baselines.crh import (initialize_truth, compute_distance, compute_source_weights, weighted_median, crh_online, crh_batch, _truth)
C = dict(eps=1e-8, delta=.001, max_iter=500, crh_loss='absolute')

class CRHOnlineTests(unittest.TestCase):
    def test_max_and_count_normalization(self):
        w = compute_source_weights([35,17.5,20,0], [70,35,10,0], C['eps'])
        np.testing.assert_allclose(w,[np.log(4),np.log(4),0,0])
        np.testing.assert_array_equal(compute_source_weights([0,0,0],[1,1,0],C['eps']),[1,1,0])
    def test_distance_and_median(self):
        x=np.array([[1.,3.,999.]]); a=np.array([[True,True,False]])
        t=initialize_truth(x,a); np.testing.assert_equal(t,[2.])
        for absolute in [True,False]:
            np.testing.assert_equal(compute_distance(x,a,t,np.array([2.]),absolute),[[.5,.5,0.]])
        self.assertEqual(weighted_median([18,19,20,22,50],[2,3,4,2,1]),20)
        self.assertEqual(weighted_median([1,3],[1,1]),3)
    def test_prefix_invariance(self):
        rng=np.random.default_rng(17); x=rng.normal(size=(20,8)); a=rng.random(x.shape)>.4
        for mode in ['absolute','squared']:
            c=dict(C,crh_loss=mode); full=crh_online(x,a,c)
            for k in [1,5,12]:
                prefix=crh_online(x[:k],a[:k],c); altered,mask=x.copy(),a.copy()
                altered[k:]=rng.normal(10000,500,size=altered[k:].shape); mask[k:]=~mask[k:]
                changed=crh_online(altered,mask,c)
                for other in [prefix,changed]:
                    np.testing.assert_equal(full.estimates[:k],other.estimates[:k])
                    self.assertEqual(full.traces[:k],other.traces[:k])
    def test_mask_and_no_double_counting(self):
        x=np.array([[1.,2.,200.],[7.,9.,10.],[4.,6.,8.]])
        a=np.array([[1,1,0],[0,1,1],[1,0,1]],bool); r=crh_online(x,a,C)
        x[~a]=np.nan; hidden=crh_online(x,a,C)
        np.testing.assert_equal(r.estimates,hidden.estimates); self.assertEqual(r.traces,hidden.traces)
        for j,rec in enumerate(r.traces): self.assertEqual(rec['counts'],a[:j+1].sum(0).tolist())
    def test_empty_single_and_equal(self):
        x=np.array([[1.,2.],[3.,4.],[5.,5.],[8.,9.]])
        a=np.array([[1,0],[0,1],[1,1],[0,0]],bool)
        for f in [crh_online,crh_batch]:
            r=f(x,a,C); np.testing.assert_equal(r.estimates,[1.,4.,5.,np.nan]); np.testing.assert_equal(r.covered,[True,True,True,False])
    def test_iteration_cap(self):
        x=np.array([[1.,2.,9.]])
        with patch("Code.Method.Baselines.crh._truth", wraps=_truth) as estimate:
            r=crh_online(x,np.ones_like(x,bool),dict(C,max_iter=1))
        self.assertEqual(estimate.call_count,1); self.assertTrue(r.covered[0])
