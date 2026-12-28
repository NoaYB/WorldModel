import unittest

import numpy as np
import torch

from red_world_model.client import SimulatorClient
from red_world_model.data import RedReplay
from red_world_model.learner import RedLearner
from red_world_model.model import RedModelConfig
from red_world_model.validation_metrics import score_model


class ValidationMetricsTests(unittest.TestCase):
    def test_metrics_use_prior_and_report_unobserved_termination_class(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(20261119)
        with SimulatorClient(steps=4) as client:
            replay = RedReplay()
            replay.add(client.collect(
                lambda frame: int(rng.choice(np.flatnonzero(frame.legal))),
                seed=20261119))

        episode = replay.episodes[0]
        model = RedLearner(RedModelConfig(
            observation_dim=episode["values"].shape[-1],
            action_dim=episode["mask"].shape[-1])).model
        result = score_model(model, replay, seed=19)
        self.assertTrue(result["finite_outputs"])
        self.assertEqual(result["episodes"], 1)
        self.assertEqual(result["one_step_forecast_observations"], 4)
        self.assertEqual(result["prior_one_step_reward_prediction"]["count"], 4)
        self.assertIn("persistence_observation_baseline", result)
        self.assertEqual(result["persistence_observation_baseline"]["prediction_scope"],
                 "copy previous observed Red vector; t=0 omitted")
        self.assertEqual(result["termination_flags"], {"terminated": 0, "truncated": 1})
        self.assertFalse(result["prior_continuation_prediction"]
                         ["termination_discrimination_estimable"])
        self.assertIn("type", result["prior_one_step_observation_prediction"]
                      ["values"]["fields"])
        self.assertIn("kl_raw", result["rssm_prior_posterior_dynamics"])


if __name__ == "__main__":
    unittest.main()