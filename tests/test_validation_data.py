import unittest
import json
import tempfile
from pathlib import Path

import numpy as np

from red_world_model.data import RedReplay
from red_world_model.validation_data import (
    ValidationPlan,
    collect_validation_data,
    random_legal_policy,
)


class ValidationPlanTests(unittest.TestCase):
    def test_default_split_is_exact_disjoint_and_reproducible(self):
        first = ValidationPlan().split_seeds()
        second = ValidationPlan().split_seeds()
        self.assertEqual(first, second)
        self.assertEqual({name: len(seeds) for name, seeds in first.items()},
                         {"train": 20, "validation": 5, "test": 5})
        flattened = [seed for seeds in first.values() for seed in seeds]
        self.assertEqual(len(flattened), len(set(flattened)))

    def test_rejects_empty_split_or_invalid_step_limit(self):
        with self.assertRaises(ValueError):
            ValidationPlan(max_steps=0)
        with self.assertRaises(ValueError):
            ValidationPlan(test_episodes=0)

    def test_random_policy_selects_only_live_legal_action(self):
        class Frame:
            legal = np.array([False, True, False, True])

        policy = random_legal_policy(np.random.default_rng(7))
        self.assertIn(policy(Frame()), (1, 3))

    def test_bounded_real_collection_keeps_evaluator_data_out_of_replay(self):
        plan = ValidationPlan(base_seed=20261119, max_steps=4,
                              train_episodes=1, validation_episodes=1,
                              test_episodes=1)
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir, summary = collect_validation_data(Path(temp_dir), plan=plan)
            self.assertEqual(summary["status"], "COLLECTED")
            self.assertEqual(summary["environment_steps"], 12)
            self.assertEqual(summary["split_episode_counts"],
                             {"train": 1, "validation": 1, "test": 1})
            self.assertEqual(summary["actor_critic_updates"], 0)
            self.assertIn("task_success", summary["episode_records"][0])
            self.assertTrue((run_dir / "plan.json").is_file())
            self.assertTrue((run_dir / "collection_summary.json").is_file())
            for split in ("train", "validation", "test"):
                replay = RedReplay.load(run_dir / f"{split}.npz")
                self.assertEqual(len(replay.episodes), 1)
                self.assertNotIn("task_success", replay.episodes[0])
                episode = replay.episodes[0]
                for t in range(1, len(episode["valid"])):
                    action = int(episode["action"][t].argmax())
                    self.assertTrue(episode["mask"][t - 1, action])
            saved = json.loads((run_dir / "collection_summary.json").read_text())
            self.assertEqual(saved["prediction_metrics"],
                             "NOT_COMPUTED_REQUIRES_TRAINED_WORLD_MODEL")


if __name__ == "__main__":
    unittest.main()