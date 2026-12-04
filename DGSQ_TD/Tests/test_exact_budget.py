"""Exact quota tests: real calibrations, fixed regular horizon, no consecutive GSQs."""
import json
from pathlib import Path
import unittest
import numpy as np
from Tests import generate
from Code.Method.dgsq import DGSQTD
from Code.Experiment.publication_protocols import PUBLICATION_PROTOCOLS
from Code.Experiment.environment import default_user_allocation

C = json.loads((Path(__file__).resolve().parents[1] / 'configs/default.json').read_text())

class ExactBudget(unittest.TestCase):
    def test_exact_quota(self):
        c = dict(C, tasks=20, recruit_count=4, dynamic=False)
        d = generate(np.linspace(5, 25, 20), 4, .2, 17)
        mask = default_user_allocation(20, 4, 4, 17)
        for name in ('Fixed Low', 'Fixed High', 'Random', 'CrowdDQS'):
            for b in (0, 3, 19):
                with self.subTest(method=name, budget=b):
                    s, f, e, g, q = PUBLICATION_PROTOCOLS[name].run(
                        DGSQTD(c, 3.5, 17), d, mask, budget=b,
                        total_slots=False, exact_budget=True)
                    self.assertEqual(s['GSQ'], b)
                    self.assertEqual(len(g), b)
                    self.assertEqual(int(e.gsq.sum()), b)
                    self.assertEqual(len(f), 20)
                    self.assertEqual(s['total_tasks'], 20+b)
                    self.assertTrue(g.task.is_unique)
                    self.assertTrue((g.task.between(1,19)).all())
                    np.testing.assert_array_equal(f.truth, d['truth'])
    def test_impossible_quota_rejected(self):
        c = dict(C, tasks=20, recruit_count=4)
        d = generate(np.linspace(5,25,20), 4, .2, 17)
        mask = default_user_allocation(20,4,4,17)
        for name in ('Fixed Low','Fixed High','Random','CrowdDQS'):
            with self.assertRaises(ValueError):
                PUBLICATION_PROTOCOLS[name].run(DGSQTD(c,3.5,17),d,mask,
                    budget=20,total_slots=False,exact_budget=True)

    def test_cli_outputs(self):
        import tempfile
        from unittest.mock import patch
        import pandas as pd
        from Code.Experiment.run_experiments import main
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            args = ['experiment', '--dataset', 'intel', '--experiment', 'budget',
                    '--users', '10', '--recruit-count', '10', '--tasks', '30',
                    '--seeds', '17', '--out', tmp, '--save-logs']
            with patch('sys.argv', args):
                main()
            runs = pd.read_csv(out/'runs.csv', keep_default_na=False)
            self.assertEqual(len(runs), 6)
            self.assertTrue((runs.equal_budget_member == (runs.method != 'None')).all())
            self.assertTrue(runs.budget_matched.all())
            self.assertTrue((runs.loc[runs.equal_budget_member, 'GSQ'] == runs.loc[runs.equal_budget_member, 'budget_reference']).all())
            self.assertTrue((out/'summary.csv').is_file())
            self.assertFalse((out/'performance_runs.csv').exists())
            self.assertFalse((out/'performance_summary.csv').exists())
            for folder in (out/'logs').iterdir():
                is_q = folder.name.endswith('_DGSQ-TD')
                self.assertEqual((folder/'q.npy').is_file(), is_q)
                self.assertEqual((folder/'decisions.csv').is_file(), is_q)
                if is_q:
                    decisions = pd.read_csv(folder/'decisions.csv')
                    self.assertTrue({'candidate_count','issue_probability','no_issue_probability','q_advantage'} <= set(decisions.columns))
                    np.testing.assert_allclose(decisions.issue_probability + decisions.no_issue_probability, 1.)
