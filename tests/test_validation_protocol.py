"""Validation regressions: pure synthetic fixtures; no fitting or simulator."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from red_world_model.data import RedReplay
from red_world_model.validation_metrics import batch_all_episodes, score_model
from red_world_model.wm_training import prior_forecast_loss


def episode(marker, length):
    values = np.full((length, 8), marker, np.float32)
    return {'values': values, 'known': np.ones_like(values, np.bool_),
            'valid': np.ones(length, np.bool_),
            'reward_valid': np.ones(length, np.bool_),
            'reward': np.zeros(length, np.float32),
            'cont': np.ones(length, np.float32),
            'terminated': np.zeros(length, np.bool_),
            'truncated': np.zeros(length, np.bool_),
            'mask': np.ones((length, 3), np.bool_),
            'action': np.zeros((length, 3), np.float32)}


class CaptureHead:
    def __init__(self): self.valid = None
    def loss(self, feat, target, valid):
        self.valid = valid.clone()
        return (target.abs() * valid).sum() / valid.sum().clamp_min(1)
    def __call__(self, feat): return torch.zeros(feat.shape[0])


class ScoringModel(nn.Module):
    """Constant forecasts isolate target scoring from recurrent context."""
    def __init__(self):
        super().__init__()
        self.observation_head = nn.Identity()
        self.known_head = nn.Identity()
        self.reward_head = CaptureHead()
        self.cont_head = CaptureHead()
        self.rssm = SimpleNamespace(kl_stats=lambda *args: {})
        self.seen = None
        self.reset_prediction = 0.
    def observe(self, batch):
        self.seen = batch
        b, t, fields = batch['values'].shape
        feature = torch.zeros(b, t, fields)
        feature[:, 0] = self.reset_prediction
        state = SimpleNamespace(feat=feature.reshape(b*t, fields))
        return state, state


class ValidationBatchTests(unittest.TestCase):
    def setUp(self):
        self.replay = RedReplay()
        self.replay.episodes = [episode(11, 3), episode(22, 5), episode(33, 2)]

    def test_each_episode_once_in_order_with_ragged_padding(self):
        with patch.object(self.replay, 'sample', side_effect=AssertionError('sampling forbidden')):
            batch = batch_all_episodes(self.replay)
            self.assertEqual(batch['values'].shape, (3, 5, 8))
            self.assertEqual(batch['values'][:, 0, 0].tolist(), [11, 22, 33])
            self.assertEqual(batch['valid'].sum(1).tolist(), [3, 5, 2])
            model = ScoringModel()
            result = prior_forecast_loss(model, self.replay, seed=7)
        self.assertEqual(model.seen['values'][:, 0, 0].tolist(), [11, 22, 33])
        self.assertEqual(result['episodes'], 3)
        self.assertEqual(result['forecast_transitions'], 7)
        # All post-reset frames count once, not equally weighted episode means.
        expected = (2*(11-.5) + 4*(22-.5) + 1*(33-.5))/7
        self.assertAlmostEqual(result['terms']['observation_smooth_l1'], expected, places=5)

    def test_reset_and_padding_excluded_from_every_forecast_target(self):
        for ep in self.replay.episodes:
            ep['values'][0] = 99999
            ep['known'][0] = False
            ep['reward'][0] = 99999
            ep['cont'][0] = 0
            # Deliberately incorrect reset reward flag tests defensive masking.
            self.assertTrue(ep['reward_valid'][0])
        model = ScoringModel()
        model.reset_prediction = 99999
        result = prior_forecast_loss(model, self.replay, seed=7)
        self.assertEqual(result['true_termination_examples'], 0)
        self.assertEqual(result['time_limit_or_continuation_examples'], 7)
        self.assertEqual(result['terms']['native_reward_two_hot_ce'], 0)
        self.assertLess(result['terms']['observation_smooth_l1'], 100)
        self.assertAlmostEqual(result['terms']['known_mask_bce'], np.log(2), places=6)
        self.assertFalse(model.reward_head.valid.reshape(3, 5)[:, 0].any())
        self.assertEqual(int(model.reward_head.valid.sum()), 7)
        self.assertIsNone(result['terms']['continuation_bce'])
        result = score_model(model, self.replay, seed=7)
        self.assertEqual(result['one_step_forecast_observations'], 7)
        self.assertEqual(result['prior_one_step_reward_prediction']['count'], 7)
        self.assertEqual(result['prior_continuation_prediction']['terminated'], 0)

    def test_all_episode_permutations_keep_deterministic_target_mean(self):
        original = prior_forecast_loss(ScoringModel(), self.replay, seed=0)
        self.replay.episodes.reverse()
        other = prior_forecast_loss(ScoringModel(), self.replay, seed=999)
        self.assertAlmostEqual(original['prior_forecast_loss'], other['prior_forecast_loss'], places=5)

    def test_empty_split_rejected(self):
        with self.assertRaisesRegex(ValueError, 'empty replay'):
            batch_all_episodes(RedReplay())


class SelectionModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.register_buffer('sentinel', torch.tensor([1.]))
    def config_dict(self): return dict(self.config.__dict__)


class CheckpointIsolationTests(unittest.TestCase):
    def test_real_trainer_control_flow_seals_validation_before_test_no_optimizer(self):
        """Exercise fit orchestration with mocked updates, never fitting a model."""
        import json
        import red_world_model.wm_training as training
        original_hash = training.sha256
        original_selector = training.ValidationCheckpointSelector
        train, validation, test = RedReplay(), RedReplay(), RedReplay()
        train.episodes = [episode(1, 2) for _ in range(20)]
        validation.episodes = [episode(2, 3) for _ in range(5)]
        test.episodes = [episode(999, 4) for _ in range(5)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ('train', 'validation', 'test'):
                (root/(split+'.npz')).write_bytes(b'synthetic fixture; loader mocked')
            (root/'plan.json').write_text(json.dumps({'split_seeds': {
                'train': list(range(20)), 'validation': list(range(20, 25)),
                'test': list(range(25, 30))}}))
            for test_score in (-10000., 10000.):
                with self.subTest(test_score=test_score):
                    events = []
                    class TracedSelector(original_selector):
                        def seal(self):
                            result = super().seal()
                            events.append('sealed')
                            return result
                    def checked_hash(path):
                        if Path(path).name == 'test.npz':
                            self.assertIn('sealed', events)
                            events.append('test_hash')
                        return original_hash(path)
                    def checked_load(path):
                        name = Path(path).stem
                        if name == 'test':
                            self.assertIn('sealed', events)
                            events.append('test_load')
                        return {'train': train, 'validation': validation, 'test': test}[name]
                    def checked_score(model, replay, *, seed):
                        if replay is validation:
                            self.assertNotIn('sealed', events)
                            events.append('validation_score')
                            return {'prior_forecast_loss': 100.-events.count('validation_score')}
                        self.assertIs(replay, test)
                        self.assertIn('sealed', events)
                        events.append('test_score')
                        return {'prior_forecast_loss': test_score}
                    with patch.object(training, 'ValidationCheckpointSelector', TracedSelector), \
                         patch.object(training, 'sha256', side_effect=checked_hash), \
                         patch.object(training.RedReplay, 'load', side_effect=checked_load), \
                         patch.object(training, 'RedWorldModel', SelectionModel), \
                         patch.object(training, 'prior_forecast_loss', side_effect=checked_score), \
                         patch.object(training, 'score_model', return_value={}), \
                         patch.object(training, 'WorldModelStepper') as mock_stepper:
                        # Pure no-op test double: no optimizer is constructed,
                        # no parameter update or actual training is performed.
                        mock_stepper.return_value.step.return_value = {'loss': 0.}
                        run, report = training.fit_world_model(root, root/'new_outputs')
                        self.assertEqual(mock_stepper.return_value.step.call_count, 200)
                    self.assertEqual(events.count('validation_score'), 11)
                    self.assertEqual(events.count('test_load'), 1)
                    self.assertEqual(report['selected_update'], 200)
                    self.assertEqual(report['selected_validation_prior_forecast_loss'], 89.)
                    self.assertEqual(report['test_prior_forecast_loss_once_after_selection']['prior_forecast_loss'], test_score)
                    saved = torch.load(run/'best_model.pt', weights_only=True)
                    self.assertEqual(saved['update'], 200)
                    self.assertEqual(set(saved['input_sha256']), {'train', 'validation'})

    def test_selection_cannot_reopen_after_seal_or_overwrite_existing_file(self):
        from red_world_model.model import RedModelConfig
        from red_world_model.wm_training import ValidationCheckpointSelector
        validation = RedReplay(); validation.episodes = [episode(1, 3)]
        model = SelectionModel(RedModelConfig(8, 3))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'best.pt'
            with patch('red_world_model.wm_training.prior_forecast_loss',
                       return_value={'prior_forecast_loss': 1.}) as scorer:
                selector = ValidationCheckpointSelector(model, validation, path,
                            seed=1, input_hashes={'train': 'a', 'validation': 'b'})
                selector.consider(0)
                selected = selector.seal()
                before = path.read_bytes()
                with self.assertRaisesRegex(RuntimeError, 'sealed'):
                    selector.consider(1)
                self.assertEqual(scorer.call_count, 1)
                self.assertEqual(selected.update, 0)
                self.assertEqual(path.read_bytes(), before)
                with self.assertRaises(FileExistsError):
                    ValidationCheckpointSelector(model, validation, path, seed=1,
                        input_hashes={'train': 'a', 'validation': 'b'})
            with self.assertRaisesRegex(ValueError, 'train/validation'):
                ValidationCheckpointSelector(model, validation, Path(directory)/'new.pt',
                    seed=1, input_hashes={'train':'a', 'validation':'b', 'test':'c'})


if __name__ == '__main__': unittest.main()
