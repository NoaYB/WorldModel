import unittest

import numpy as np

from synthetic_reconstruction import benchmark as b
from synthetic_reconstruction import decomposition as d


class DecompositionTests(unittest.TestCase):
    def test_conditional_oracles_against_full_state_space(self):
        checks = d.verify_oracles()
        self.assertEqual(len(checks), 12)
        self.assertLess(max(checks.values()), 1e-10)

    def test_masked_prefix_and_correlated_oracle(self):
        condition = b.Condition(False, False, True)
        bits = np.ones((1, 16), dtype=bool)
        visible = np.ones_like(bits)
        visible[:, 0] = False
        x = b.representations(condition, bits, visible)
        self.assertEqual(d.oracle('iid', condition, 2, 'prefix_256', x['prefix_256'])[0, 0], .2)
        self.assertAlmostEqual(d.oracle('correlated', condition, 2, 'raw', x['raw'])[0, 0], .9)

    def test_imputed_emissions_and_visible_channel_posterior(self):
        condition = b.Condition(True, False, True)
        x = np.ones((1, 32))
        x[0, 16] = 0
        result = d.oracle('iid', condition, 2, 'emitted', x)
        self.assertAlmostEqual(result[0, 0], .05)
        self.assertAlmostEqual(result[0, 1], .18 / (.18+.08))
        x[0, 0] = 0
        np.testing.assert_array_equal(result, d.oracle('iid', condition, 2, 'emitted', x))

    def test_paired_brier_contrasts_preserve_negative_values(self):
        bits = np.array([[1], [0]])
        raw = np.array([[.5], [.5]])
        intermediate = np.array([[.8], [.5]])
        fitted = np.array([[.9], [.5]])
        mask = np.array([[True], [False]])
        result = d.decompose(bits, raw, intermediate, fitted, mask)
        self.assertAlmostEqual(result['overall']['information_loss'], -.105)
        self.assertAlmostEqual(result['visible']['excess_readout'], -.03)
        self.assertAlmostEqual(result['overall']['residual'], 0)

    def test_summary_weights_generators_then_fits_then_draws(self):
        rows = []
        for generator, fit, values in [(1, 1, [1., 3.]), (1, 2, [0.]), (2, 1, [5.])]:
            for value in values:
                metrics = dict.fromkeys(('raw_oracle', 'interface_oracle', 'readout', *d.CONTRASTS), value)
                rows.append(dict(track='iid', condition='clean', interface='raw', family='linear',
                                 generator_seed=generator, fit_seed=fit,
                                 metrics={'overall': {'count': 1, **metrics},
                                          'visible': {'count': 0}, 'masked': {'count': 0}}))
        result = d.summarize(rows)['iid/clean/raw/linear']['overall']['readout']
        self.assertEqual(result['by_generator'], {1: 1., 2: 5.})
        self.assertEqual(result['mean'], 3.)

    def test_state_disjoint_parity_and_reproducibility(self):
        condition = b.Condition(False, False, True)
        splits = [d.generate('disjoint', condition, 1103, i, 500) for i in range(3)]
        for i, (bits, mask) in enumerate(splits):
            repeated = d.generate('disjoint', condition, 1103, i, 500)
            np.testing.assert_array_equal((bits, mask), repeated)
            for group, parity in enumerate(d.PARITIES[i]):
                if parity is not None:
                    self.assertTrue(np.all(bits[:, group*8:group*8+8].sum(axis=1) % 2 == parity))
        self.assertFalse(any(b.split_evidence(splits)['common_source_states'].values()))


if __name__ == '__main__':
    unittest.main()
