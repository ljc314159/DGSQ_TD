import json,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from Code.Method.dgsq import QPolicy
from Tests import generate
from Tests import run_protocol
from Code.Experiment.environment import default_user_allocation
from Code.Method.dgsq_recruitment import recruit_by_reputation
from Code.Method.Baselines.crh import crh_online
from Code.Method.Baselines.prtd import prtd_numeric
from Code.Method.Baselines.etbp_td import etbp_periods
C=json.loads((Path(__file__).resolve().parents[1]/'configs'/'default.json').read_text())
class Recruitment(unittest.TestCase):
    def test_rank_refresh_and_actual_reports(self):
        c=dict(C,tasks=5,recruit_count=1)
        d=dict(truth=np.full(5,10.),reports=np.tile([11.,12.,13.],(5,1)),initial_truth=10.,initial_reports=np.array([10.,11.,12.]),gold_reports=np.full((5,3),100.),gold_truth=np.full(5,10.),gold_source_pool_row=np.arange(6,11),initial_gold_index=0,gold_order=np.tile(np.arange(1,5)[:,None],(1,3)))
        with patch.object(QPolicy,'action',lambda self,s:(1,np.array([0.,1.]))): s,f,e,g,q=run_protocol(d,c,4.,17,dynamic=False)
        self.assertEqual(e[e.gsq==0].user.tolist(),[0,1,2]); self.assertEqual(g.user.tolist(),[0,1]); np.testing.assert_allclose(f.estimate,[11.,12.,13.]); self.assertEqual(s['regular_user_reports'],3)
    def test_top10_and_random10(self):
        d=generate(np.linspace(5,25,20),20,.2,17); c=dict(C,tasks=20)
        s,f,e,g,q=run_protocol(d,c,3.5,17,budget=0,dynamic=False)
        from Code.Method.dgsq import reputation
        ids=recruit_by_reputation(reputation(d['initial_reports'],d['initial_truth'],3.5,c['rmin']),10)
        self.assertEqual(e.groupby('task').user.apply(list).tolist(),[ids.tolist()]*20)
        mask=default_user_allocation(20,20,10,17); self.assertTrue((mask.sum(1)==10).all()); self.assertGreater(len(np.unique(mask,axis=0)),1)
        for strategy in ('Fixed Low','Fixed High','Random','None','CrowdDQS'):
            s,f,e,g,q=run_protocol(d,c,3.5,17,strategy,budget=0,dynamic=False)
            self.assertEqual(s['regular_user_reports'],200); self.assertEqual(e.groupby('task').user.apply(list).tolist(),[np.flatnonzero(row).tolist() for row in mask])
    def test_all_eligible(self):
        x=np.ones((10,4)); mask=np.ones_like(x,bool); c=dict(C,etbp_dmax=35)
        for fn,args in [(crh_online,()),(prtd_numeric,(17,)),(etbp_periods,(17,))]:
            result=fn(x,mask,c,*args)
            self.assertTrue(result.covered.all())
            np.testing.assert_allclose(result.estimates,1.)
    def test_hidden_reports_invariant(self):
        x=generate(np.linspace(5,10,10),20,.2,17)['reports']; mask=default_user_allocation(10,20,10,17); changed=x.copy(); changed[~mask]=1e12; c=dict(C,etbp_dmax=35)
        for fn,args in [(crh_online,()),(prtd_numeric,(17,)),(etbp_periods,(17,))]:
            a=fn(x,mask,c,*args); b=fn(changed,mask,c,*args)
            np.testing.assert_array_equal(a.estimates,b.estimates)
            np.testing.assert_array_equal(a.used,b.used)
            self.assertEqual(a.traces,b.traces)
    def test_invalid_count(self):
        d=generate(np.arange(1.,11.),4,.2,17)
        for count in (0,-1,2.5):
            with self.assertRaises(ValueError): run_protocol(d,dict(C,tasks=10,recruit_count=count),3.5,17)
if __name__=='__main__': unittest.main()
