import json, unittest
from pathlib import Path
import numpy as np
from Code.Method.Baselines.crh import crh_batch
from Code.Method.Baselines.prtd import prtd_numeric
from Code.Method.Baselines.etbp_td import etbp_periods
from Code.Experiment.environment import default_user_allocation
C=json.loads((Path(__file__).resolve().parents[1]/'configs/default.json').read_text())

class CurrentBaselines(unittest.TestCase):
    def test_crh_weighted_median_and_hidden_reports(self):
        x=np.array([[1.,1.,100.,999.],[2.,2.,200.,999.]])
        mask=np.tile([True,True,True,False],(2,1)); a=crh_batch(x,mask,C); x[:,3]=-1e10
        b=crh_batch(x,mask,C); np.testing.assert_equal(a.estimates,[1.,2.]); np.testing.assert_equal(a.estimates,b.estimates)
    def test_crh_one_worker_and_empty(self):
        x=np.array([[1.,2.],[3.,4.],[5.,6.]]); mask=np.array([[1,0],[0,1],[0,0]],bool)
        r=crh_batch(x,mask,C); np.testing.assert_equal(r.estimates,[1.,4.,np.nan]); self.assertFalse(r.covered[-1])
    def test_prtd_no_eligible_is_not_imputed(self):
        x=np.tile([1.,2.,3.],(5,1)); r=prtd_numeric(x,np.ones_like(x,bool),C,17,initial_rep=[.1,.2,.29]); self.assertFalse(r.covered.any()); self.assertEqual(r.used.sum(),0)
    def test_prtd_coverage_and_hidden_reports(self):
        x=np.array([[1.,2.,3.],[1.,2.,3.],[1.,2.,3.]]); mask=np.array([[1,0,1],[0,1,1],[1,0,0]],bool)
        a=prtd_numeric(x,mask,C,17,initial_rep=[.8,.1,.1],block_size=3); x[~mask]=1e10; b=prtd_numeric(x,mask,C,17,initial_rep=[.8,.1,.1],block_size=3)
        np.testing.assert_equal(a.estimates,[1.,np.nan,1.]); np.testing.assert_equal(a.estimates,b.estimates); self.assertEqual(a.used.sum(),2)
    def test_etbp_frozen_period_and_hidden_reports(self):
        x=np.array([[1.,1.1,100.],[2.,2.1,100.],[3.,3.1,100.]])
        mask=np.tile([1,1,0],(3,1)).astype(bool); c=dict(C,etbp_dmax=10,etbp_period_tasks=2); ini=np.array([1,0,0],bool)
        a=etbp_periods(x,mask,c,17,initial_trusted=ini); x[:,2]=-10000; b=etbp_periods(x,mask,c,17,initial_trusted=ini); np.testing.assert_equal(a.estimates,b.estimates)
        self.assertEqual(a.traces[0]['trust_before'],a.traces[1]['trust_before']); self.assertTrue(a.covered.all())
    def test_etbp_native_cap(self):
        x=np.tile(np.arange(6.)+1.,(5,1)); r=etbp_periods(x,np.ones_like(x,bool),dict(C,etbp_dmax=10),17,native=True,cap=3)
        self.assertTrue(all(len(z['reported_ids'])<=3 for z in r.traces))
if __name__=='__main__': unittest.main()
