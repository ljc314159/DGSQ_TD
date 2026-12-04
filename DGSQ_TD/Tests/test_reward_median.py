"""Regression checks for the median-fit reward and its frozen provenance."""
import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from Code.CreateData.reference_data import load_partition, load_gsq_pool
from Code.Experiment.fit_zeta import median_zeta
from Code.Method.dgsq import reward, reward_components

ROOT=Path(__file__).resolve().parents[1]
C=json.loads((ROOT/'configs/default.json').read_text())

class RewardMedian(unittest.TestCase):
    def test_pilot_provenance(self):
        folder=ROOT/'configs/zeta_calibration'
        m=json.loads((folder/'zeta_fit.json').read_text())
        p=folder/'pilot_gsq_changes.csv'
        log=pd.read_csv(p,float_precision='round_trip')
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),m['pilot_log_sha256'])
        self.assertEqual(len(log),m['n'])
        self.assertEqual(int((log.delta_E==0).sum()),m['zero_count'])
        np.testing.assert_allclose(log.delta_E,abs(log.new_rep-log.old_rep),rtol=0,atol=1e-15)
        self.assertEqual(C['zeta'],median_zeta(log.delta_E,C['rmin']))
        self.assertEqual(C['zeta'],m['zeta'])
        self.assertGreater(C['zeta'],0)
        self.assertLessEqual(C['zeta'],1-C['rmin'])
        for name,g in log.groupby('dataset'):
            _,ids=load_partition(name,'train')
            self.assertTrue(np.isin(g.source_pool_row,ids).all())
            _, gold_ids = load_gsq_pool(name)
            self.assertTrue(np.isin(g.gsq_source_pool_row,gold_ids).all())
            self.assertFalse(g.duplicated(['seed','user','gsq_source_pool_row']).any())
            self.assertFalse(g.duplicated(['seed','task','user']).any())
        self.assertAlmostEqual(m['phi'],1/C['zeta'])
        self.assertEqual(m['beta'],C['zeta'])
        self.assertEqual(m['psi'],(C['n2']-C['n1'])/2)

    def test_piecewise_reward(self):
        z=C['zeta']
        for de in (0.,z/2,z,.99):
            p=reward_components(1,0.01,0.01+de,3,.2,C)
            expected=1-np.exp(-(z-de)/z) if de<=z else -(1-np.exp(-(de-z)/z))
            self.assertAlmostEqual(p['base'],expected)
            self.assertAlmostEqual(p['effectiveness'],min(1,de/z) if de else -1)
            self.assertEqual(p['frequency'],1)
            self.assertAlmostEqual(p['stability'],np.exp(-C['stability_lambda']*.2**2))
            self.assertAlmostEqual(reward(1,.01,.01+de,3,.2,C),sum(p[k] for k in ('base','effectiveness','frequency','stability')))
        self.assertLess(reward_components(1,.01,1,3,0.,C)['base'],0)
        p=reward_components(0,.01,1,3,.2,C)
        self.assertEqual(p['delta_E'],0)
        self.assertEqual(p['effectiveness'],0)
        self.assertEqual(p['frequency'],0)
        self.assertAlmostEqual(p['base'],1-np.exp(-1))
        self.assertEqual(reward_components(1,.01,1,2,0,C)['frequency'],0)
        self.assertEqual(reward_components(1,.01,1,9,0,C)['frequency'],1)
        self.assertAlmostEqual(reward_components(1,.01,1,10,0,C)['frequency'],-1/3.5)

    def test_zero_and_invalid_medians(self):
        self.assertEqual(median_zeta([0,.2,.4],.01),.2)
        for bad in ([],[0,0,.3],[float('nan')],[1.0],[-.1]):
            with self.assertRaises(ValueError): median_zeta(bad,.01)
        for bad in (0,-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError): reward(1,.01,1,3,0,dict(C,zeta=bad))
        # Explicit sensitivity value is legal; it is not a fitted median.
        self.assertGreater(reward_components(1,.01,1,3,0,dict(C,zeta=1.0))['base'],0)
