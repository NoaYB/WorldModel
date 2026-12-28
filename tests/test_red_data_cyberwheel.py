import tempfile
import unittest
from pathlib import Path
import numpy as np
from red_world_model.environment import RedEnvironment
from red_world_model.data import encode_red, RedTransition, RedReplay


class RedDataCyberWheelTests(unittest.TestCase):
    def test_real_collection_replay_and_sampling(self):
        env = RedEnvironment(steps=8)
        replay = RedReplay()
        try:
            for seed in (20261116, 20261117):
                current = encode_red(env.reset(seed))
                transitions = []
                for i in range(8):
                    legal = np.flatnonzero(current.legal)
                    # Fixed wiring probe, not a learner: discovery first, then
                    # scan/discovery slots where the native mask allows them.
                    proposal = i if i < 3 else int(legal[i % len(legal)])
                    action = proposal if current.legal[proposal] else int(legal[0])
                    step = env.step(action)
                    after = encode_red(step.red)
                    transitions.append(RedTransition(current, action, step.reward,
                                                     after, step.terminated, step.truncated))
                    current = after
                replay.add(transitions)
                self.assertTrue(transitions[-1].truncated)
                self.assertFalse(transitions[-1].terminated)
                self.assertGreaterEqual(env.metrics()['blue_responses'], 1)
                with self.assertRaises(RuntimeError): env.step(0)
            batch = replay.sample(np.random.default_rng(3), 2)
            self.assertEqual(batch['values'].shape[:2], (2, 9))
            self.assertTrue(np.isfinite(batch['values']).all())
            for episode in replay.episodes:
                for t in range(1, len(episode['valid'])):
                    a = int(episode['action'][t].argmax())
                    self.assertTrue(episode['mask'][t-1, a])
                self.assertTrue(episode['cont'][-1])
                self.assertEqual(set(episode), {'values','known','mask','action','reward',
                    'reward_valid','terminated','truncated','cont','valid'})
            with tempfile.TemporaryDirectory() as d:
                path = Path(d)/'real_red_replay.npz'
                replay.save(path)
                loaded = RedReplay.load(path)
                np.testing.assert_array_equal(loaded.episodes[0]['reward'], replay.episodes[0]['reward'])
        finally:
            env.close()


if __name__ == '__main__': unittest.main()
