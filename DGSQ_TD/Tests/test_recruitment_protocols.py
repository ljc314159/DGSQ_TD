"""Verify method/environment separation and the paired recruitment control."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from Tests import generate
from Code.Experiment.environment import default_user_allocation
from Code.Experiment.publication_protocols import PUBLICATION_PROTOCOLS
from Code.Experiment.run_recruitment_control import main
from Code.Method.dgsq import DGSQTD, reputation
from Code.Method.Baselines.crowddqs import run as run_crowddqs
from Code.Method.dgsq_recruitment import recruit_by_reputation

C = json.loads((Path(__file__).resolve().parents[1]/'configs/default.json').read_text())


class RecruitmentProtocols(unittest.TestCase):
    def setUp(self):
        self.c = dict(C, tasks=12, recruit_count=3)
        self.d = generate(np.linspace(10., 20., 12), 8, .2, 17)
        self.mask = default_user_allocation(12, 8, 3, 17)

    def test_native_selection_independent_of_environment(self):
        model = DGSQTD(self.c, 3.5, 17)
        with patch('Code.Experiment.environment.default_user_allocation', side_effect=AssertionError('environment allocation')):
            a = model.run(self.d, budget=0)
        expected = recruit_by_reputation(reputation(self.d['initial_reports'], self.d['initial_truth'], 3.5, self.c['rmin']), 3)
        self.assertEqual(a[2].groupby('task').user.apply(list).tolist(), [expected.tolist()]*12)
        np.testing.assert_array_equal(recruit_by_reputation([.5, .9, .9, .1], 2), [1, 2])

    def test_external_consumers_use_exact_common_allocation(self):
        for name in ('Fixed Low', 'Fixed High', 'Random', 'None', 'CrowdDQS', 'DGSQ-TD-random-recruit'):
            with self.subTest(name=name), patch('Code.Method.dgsq.recruit_by_reputation', side_effect=AssertionError('native recruitment')):
                result = PUBLICATION_PROTOCOLS[name].run(DGSQTD(self.c, 3.5, 17), self.d, self.mask, budget=0)
                self.assertEqual(result[2].groupby('task').user.apply(list).tolist(), [np.flatnonzero(row).tolist() for row in self.mask])
        for name in ('DGSQ-TD', 'No-Dynamic', 'No-Obf'):
            self.assertFalse(PUBLICATION_PROTOCOLS[name].external_allocation)

    def test_crowddqs_independent_execution(self):
        with patch.object(DGSQTD, 'run', side_effect=AssertionError('DGSQTD.run')):
            direct = run_crowddqs(self.d, self.c, 3.5, 17, allocation=self.mask)
            protocol = PUBLICATION_PROTOCOLS['CrowdDQS'].run(
                DGSQTD(self.c, 3.5, 17), self.d, self.mask)
        pd.testing.assert_series_equal(pd.Series(direct[0]), pd.Series(protocol[0]), check_exact=True)
        for a, b in zip(direct[1:4], protocol[1:4]):
            pd.testing.assert_frame_equal(a, b, check_exact=True)
        self.assertEqual(direct[2].attrs, protocol[2].attrs)
        self.assertIsNone(direct[4]); self.assertIsNone(protocol[4])
        self.assertEqual(direct[0]['q_decisions'], 0)

    def test_external_allocation_validation(self):
        model = DGSQTD(self.c, 3.5, 17)
        for mask in (self.mask[:-1], self.mask.astype(int), np.ones_like(self.mask)):
            with self.assertRaises(ValueError):
                model.run(self.d, allocation=mask)
        with self.assertRaises(ValueError):
            model.run(self.d, strategy='Fixed Low')
        with self.assertRaises(ValueError):
            PUBLICATION_PROTOCOLS['DGSQ-TD-random-recruit'].run(model, self.d, None)

    def test_paired_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'paired.csv'
            args = ['control', '--dataset', 'intel', '--out', str(out), '--tasks', '12', '--users', '8', '--recruit-count', '3', '--seeds', '17', '42', '--save-logs']
            with patch('sys.argv', args):
                main()
            frame = pd.read_csv(out)
            self.assertEqual(len(frame), 4)
            self.assertEqual(set(frame.method), {'DGSQ-TD', 'DGSQ-TD-random-recruit'})
            self.assertTrue((frame.regular_tasks==12).all())
            self.assertTrue((frame.regular_user_reports==36).all())
            self.assertFalse({'iterations','nonconverged','converged','iteration_unit'} & set(frame.columns))
            for seed in (17,42):
                folder = Path(tmp)/'paired_logs'/str(seed)
                a = pd.read_csv(folder/'DGSQ-TD'/'predictions.csv')
                b = pd.read_csv(folder/'DGSQ-TD-random-recruit'/'predictions.csv')
                pd.testing.assert_frame_equal(a[['task','truth','source_pool_row']], b[['task','truth','source_pool_row']])
                r = pd.read_csv(folder/'DGSQ-TD-random-recruit'/'recruitment.csv')
                mask = default_user_allocation(12, 8, 3, seed)
                self.assertEqual(r.groupby('task').user.apply(list).tolist(), [np.flatnonzero(row).tolist() for row in mask])


if __name__=='__main__':
    unittest.main()
