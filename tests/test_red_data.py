import tempfile
import unittest
from pathlib import Path
import numpy as np
from sim.paired_roles import RoleView
from red_world_model.data import encode_red, RedTransition, RedReplay, episode_arrays


def frame(discovered=False, kind=0):
    return encode_red(RoleView(np.array([kind, 1, 0, int(discovered), 1, 0, 0] + [-1]*7 + [-1]), np.array([True, False, True])))


class RedDataTests(unittest.TestCase):
    def test_unknown_padding_and_known_zero_are_distinct(self):
        f = frame(kind=7)
        self.assertFalse(f.known[0])
        self.assertEqual(f.values[0], 0)
        self.assertTrue(f.known[2])
        self.assertEqual(f.values[2], 0)
        self.assertFalse(f.known[7:].any())
        self.assertEqual(frame(True, 7).values[0], 7)
        self.assertEqual(f.features.shape, (30,))

    def test_hidden_type_does_not_change_features(self):
        np.testing.assert_array_equal(frame(kind=8).features, frame(kind=99).features)

    def test_alignment_flags_roundtrip_and_no_overwrite(self):
        a, b = frame(), frame(True, 2)
        transitions = [RedTransition(a, 0, -10., b, False, False),
                       RedTransition(b, 2, 3., b, False, True)]
        e = episode_arrays(transitions)
        np.testing.assert_array_equal(e['action'].argmax(-1), [0, 0, 2])
        self.assertEqual(e['action'][0].sum(), 0)
        np.testing.assert_array_equal(e['reward'], [0, -10, 3])
        self.assertTrue(e['cont'][-1])
        self.assertTrue(e['truncated'][-1])
        self.assertFalse(e['reward_valid'][0])
        replay = RedReplay(); replay.add(transitions)
        batch = replay.sample(np.random.default_rng(5), 2)
        self.assertEqual(batch['values'].shape, (2, 3, 15))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'replay.npz'
            replay.save(path)
            restored = RedReplay.load(path)
            for k in e:
                np.testing.assert_array_equal(e[k], restored.episodes[0][k])
            with self.assertRaises(FileExistsError): replay.save(path)

    def test_rejects_illegal_nonfinite_and_broken_episodes(self):
        a, b = frame(), frame(True, 2)
        with self.assertRaises(ValueError): RedTransition(a, 1, 0, b, False, False)
        with self.assertRaises(ValueError): RedTransition(a, 0, np.nan, b, False, False)
        t = RedTransition(a, 0, 0, b, True, False)
        self.assertEqual(episode_arrays([t])['cont'][-1], 0)
        with self.assertRaises(ValueError): episode_arrays([t, t])
        with self.assertRaises(ValueError): episode_arrays([RedTransition(a, 0, 0, b, False, False)]*2)


if __name__ == '__main__': unittest.main()
