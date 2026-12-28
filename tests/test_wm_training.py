import unittest
from pathlib import Path

import numpy as np
import torch

from red_world_model.data import RedReplay
from red_world_model.model import RedModelConfig, RedWorldModel, tensor_batch
from red_world_model.validation_data import ROOT
from red_world_model.wm_training import prior_forecast_loss, sha256
from online.wm_step import WorldModelStepper


DATASET = (ROOT / "outputs/red_world_model/validation/"
           "red-vector15-validation-4e4465b44cbd")


class WorldModelTrainingTests(unittest.TestCase):
    def test_train_batch_updates_wm_and_validation_score_is_finite(self):
        torch.set_num_threads(1)
        train = RedReplay.load(DATASET / "train.npz")
        validation = RedReplay.load(DATASET / "validation.npz")
        test_path = DATASET / "test.npz"
        test_hash = sha256(test_path)
        rng = np.random.default_rng(20261119)
        example = train.episodes[0]
        model = RedWorldModel(RedModelConfig(
            observation_dim=example["values"].shape[-1],
            action_dim=example["mask"].shape[-1]))
        stepper = WorldModelStepper(model, warmup_steps=20)
        before = {name: parameter.detach().clone()
                  for name, parameter in model.named_parameters()}
        logs = stepper.step(tensor_batch(train.sample(rng, 4)))
        self.assertTrue(all(np.isfinite(value) for value in logs.values()))
        self.assertTrue(any(not torch.equal(before[name], parameter)
                            for name, parameter in model.named_parameters()))
        metric = prior_forecast_loss(model, validation, seed=20261139)
        self.assertTrue(np.isfinite(metric["prior_forecast_loss"]))
        self.assertFalse(metric["continuation_in_checkpoint_selection"])
        self.assertEqual(metric["true_termination_examples"], 0)
        self.assertEqual(sha256(test_path), test_hash)


if __name__ == "__main__":
    unittest.main()