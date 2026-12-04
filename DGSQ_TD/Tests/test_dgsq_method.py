"""Regression checks for the independent DGSQ-TD method entry point."""
import copy
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from Tests import generate
from Code.Method.dgsq import DGSQTD
from Code.Experiment.publication_protocols import PUBLICATION_PROTOCOLS
from Code.Experiment.environment import default_user_allocation


class DGSQMethod(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(
            (Path(__file__).resolve().parents[1] / 'configs/default.json').read_text()
        )
        self.config.update(tasks=40, recruit_count=5)
        self.data = generate(np.linspace(5., 25., 40), 8, .2, 17)

    def assert_same_result(self, actual, expected):
        pd.testing.assert_series_equal(pd.Series(actual[0]), pd.Series(expected[0]), check_exact=True)
        for a, b in zip(actual[1:4], expected[1:4]):
            pd.testing.assert_frame_equal(a, b, check_exact=True)
        self.assertEqual(actual[2].attrs['decisions'], expected[2].attrs['decisions'])
        if expected[4] is None:
            self.assertIsNone(actual[4])
        else:
            np.testing.assert_array_equal(actual[4], expected[4])

    def test_method_and_publication_protocol(self):
        model = DGSQTD(self.config, 3.5, 17)
        mask = default_user_allocation(40, 8, 5, 17)
        for name, options in [('DGSQ-TD', {}), ('No-Dynamic', {'dynamic': False}),
                              ('No-Obf', {'obfuscate': False}), ('Random', {'strategy': 'Random', 'budget': 3}),
                              ('DGSQ-TD-random-recruit', {}), ('DGSQ-TD', {'total_slots': False, 'enforce_money': True})]:
            with self.subTest(name=name, options=options):
                protocol = PUBLICATION_PROTOCOLS[name]
                native_options = dict(options)
                if protocol.external_allocation:
                    native_options['allocation'] = mask
                runtime_options = {k: v for k, v in options.items() if k not in ('strategy', 'dynamic', 'obfuscate')}
                self.assert_same_result(model.run(self.data, **native_options),
                                        protocol.run(model, self.data, mask, **runtime_options))

    def test_fresh_run_and_unmodified_config(self):
        before = copy.deepcopy(self.config)
        model = DGSQTD(self.config, 3.5, 17)
        self.assert_same_result(model.run(self.data), model.run(self.data))
        self.assertEqual(self.config, before)


if __name__ == '__main__':
    unittest.main()
