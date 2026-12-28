import unittest

import numpy as np

from synthetic_reconstruction import benchmark as b


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.condition = b.Condition(True, True, True)

    def test_split_and_seed_reproducibility(self):
        train = b.generate(self.condition, 1103, 0, 200)
        repeat = b.generate(self.condition, 1103, 0, 200)
        validation = b.generate(self.condition, 1103, 1, 200)
        np.testing.assert_array_equal(train, repeat)
        self.assertFalse(np.array_equal(train, validation))
        manifest = b.split_evidence((train, validation, repeat))
        self.assertEqual(manifest['duplicate_record_ids'], 0)
        self.assertEqual(manifest['splits'][0]['payload_sha256'], manifest['splits'][2]['payload_sha256'])
        self.assertNotEqual(manifest['splits'][0]['identity_sha256'], manifest['splits'][2]['identity_sha256'])

    def test_mask_and_inverse(self):
        bits, mask = b.generate(self.condition, 2207, 0, 2000)
        self.assertAlmostEqual(mask.mean(), .75, delta=.015)
        data = b.representations(self.condition, bits, mask)
        np.testing.assert_array_equal(data['encoder'][:, :16], bits & mask)
        np.testing.assert_array_equal(data['encoder'][:, 16:], mask)
        self.assertLessEqual(np.unique(data['prefix_256'], axis=0).shape[0], 256)

    def test_oracle_and_metric_calculation(self):
        bits = np.array([[0]*16, [1]*16], dtype=bool)
        visible = np.ones_like(bits)
        visible[:, 0] = False
        y = b.targets(bits)
        reference = b.oracle(bits, visible, np.full(16, .5))
        np.testing.assert_array_equal(reference[:, 0], [.5, .5])
        np.testing.assert_array_equal(reference[:, 16:20], [[.5, 0, .5, 0], [0, .5, 0, .5]])
        score = b.score(reference, y, visible, np.ones(4), reference)
        self.assertAlmostEqual(score['overall']['macro_binary_brier'], .25/16)
        self.assertEqual(score['visible']['macro_binary_brier'], 0)
        self.assertEqual(score['masked']['macro_binary_brier'], .25)
        self.assertEqual(score['masked']['macro_binary_balanced_accuracy'], .5)
        self.assertEqual(score['masked']['oracle_excess_brier'], 0)
        self.assertEqual(score['masked']['whole_vector_exact_recovery'], .5)
        self.assertEqual(score['visible']['continuous_support'], 0)
        self.assertIsNone(score['visible']['continuous_mae'])

    def test_exhaustive_controls(self):
        controls = b.analytic_controls()
        b.validate_controls(controls)
        self.assertEqual(controls['prefix_codes'], 256)
        self.assertEqual(controls['xor_linear_accuracy'], .75)
        self.assertEqual(controls['xor_nonlinear_accuracy'], 1.)
        self.assertEqual(controls['drop_four_brier'], .0625)

    def test_fitting_and_sampling_seeds(self):
        bits, mask = b.generate(self.condition, 2207, 0, 300)
        pre = b.representations(self.condition, bits, mask)['pre_sampling']
        y = b.targets(bits)
        x = b.emit(pre, 101)
        np.testing.assert_array_equal(x, b.emit(pre, 101))
        self.assertFalse(np.array_equal(x, b.emit(pre, 202)))
        first = b.fit(x, y, b.feature_map(17, True))(x)
        repeat = b.fit(x, y, b.feature_map(17, True))(x)
        np.testing.assert_array_equal(first, repeat)
        self.assertFalse(np.array_equal(first, b.fit(x, y, b.feature_map(29, True))(x)))


if __name__ == '__main__':
    unittest.main()
