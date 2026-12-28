"""Existing train/validation replay integration; backward checks, no optimizer."""
import hashlib
import json
import unittest
from pathlib import Path

import torch
from red_world_model.data import RedReplay
from red_world_model.model import RedModelConfig, RedWorldModel
from red_world_model.validation_metrics import batch_all_episodes, score_model
from red_world_model.client import ROOT


CHECKPOINT = ROOT/'outputs/red_world_model/training/red-vector15-wm-fit-3a3d75345554/best_model.pt'
DATASET = ROOT/'outputs/red_world_model/validation/red-vector15-validation-4309d9f62fa8'


class PriorLossIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.saved = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
        cls.validation = RedReplay.load(DATASET/'validation.npz')
        cls.train = RedReplay.load(DATASET/'train.npz')

    def model(self, weight):
        model = RedWorldModel(RedModelConfig(**{**self.saved['model_config'],
                                               'prior_prediction_weight': weight}))
        model.load_state_dict(self.saved['model'], strict=True)
        return model

    def test_existing_checkpoint_predictions_are_unchanged_without_training(self):
        baseline, candidate = self.model(0.), self.model(1.)
        a = score_model(baseline, self.validation, seed=20261119)
        b = score_model(candidate, self.validation, seed=20261119)
        self.assertEqual(a, b)
        self.assertEqual(a['episodes'], 5)
        self.assertEqual(a['one_step_forecast_observations'], 250)
        for model in (baseline, candidate):
            for key, value in self.saved['model'].items():
                torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)
        print(json.dumps({'integration': 'validation_predictions_equal_without_training',
                          'observation_mae': a['prior_one_step_observation_prediction']['values']['overall_mae_on_known_values'],
                          'known_brier': a['prior_one_step_observation_prediction']['known_mask']['brier'],
                          'reward_mae': a['prior_one_step_reward_prediction']['mae_native_reward'],
                          'optimizer_steps': 0}))

    def test_real_train_data_has_finite_auxiliary_backward_no_parameter_updates(self):
        baseline, candidate = self.model(0.), self.model(1.)
        # First two stored training episodes, without stochastic replay sampling.
        replay = RedReplay(); replay.episodes = self.train.episodes[:2]
        batch = batch_all_episodes(replay)
        self.assertEqual(batch['values'].shape, (2, 51, 701))
        self.assertEqual(batch['action'].shape, (2, 51, 1200))
        before = {k:v.detach().clone() for k,v in candidate.state_dict().items()}
        checkpoint_hash = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
        torch.manual_seed(58); _, old_logs = baseline.loss(batch)
        torch.manual_seed(58); loss, logs = candidate.loss(batch)
        self.assertEqual(old_logs['loss'], logs['base_loss'])
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in logs.values()))
        loss.backward()
        gradients = [p.grad for p in candidate.rssm.prior_net.parameters()]
        self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
        self.assertGreater(sum(float(g.abs().sum()) for g in gradients), 0)
        for key, value in before.items():
            torch.testing.assert_close(value, candidate.state_dict()[key], rtol=0, atol=0)
        self.assertEqual(hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(), checkpoint_hash)
        print(json.dumps({'integration': 'real_replay_backward_without_optimizer',
                          'base_loss': logs['base_loss'], 'total_loss': logs['loss'],
                          'prior_observation': logs['prior_observation'], 'prior_known': logs['prior_known'],
                          'parameters_unchanged': True, 'optimizer_steps': 0}))


if __name__ == '__main__': unittest.main()
