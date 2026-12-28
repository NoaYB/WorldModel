import tempfile
import unittest
from pathlib import Path

from red_world_model.rq1_pilot import run


class RQ1PilotContractTests(unittest.TestCase):
    def test_rejects_overlapping_training_and_evaluation_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'run'
            with self.assertRaisesRegex(ValueError, 'overlap'):
                run(target, training_seeds=[100], evaluation_seed=101,
                    evaluation_episodes=2, prefill_episodes=2,
                    policy_episodes=2, steps=50, wm_updates_per_episode=1)
            self.assertFalse(target.exists())

    def test_rejects_training_runs_with_shared_episode_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'run'
            with self.assertRaisesRegex(ValueError, 'share episode seeds'):
                run(target, training_seeds=[100, 102], evaluation_seed=200,
                    evaluation_episodes=2, prefill_episodes=2,
                    policy_episodes=2, steps=50, wm_updates_per_episode=1)
            self.assertFalse(target.exists())


if __name__ == '__main__':
    unittest.main()
