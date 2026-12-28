"""Prior-loss unit tests: forward/backward only, never optimizer steps."""
import math
import subprocess
import sys
import tempfile
import types
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F
from red_world_model.model import RedModelConfig, RedWorldModel


def configuration(weight=0.):
    return RedModelConfig(8, 4, embed_dim=8, deter_dim=8, groups=2, classes=3,
                          hidden=12, prior_prediction_weight=weight)


def batch():
    torch.manual_seed(7)
    values = torch.randint(0, 2, (2, 5, 8)).float()
    values[..., 0] = 1
    values[..., -1] = 2
    actions = F.one_hot(torch.randint(0, 4, (2, 5)), 4).float()
    actions[:, 0] = 0
    valid = torch.ones(2, 5, dtype=torch.bool)
    return {'values': values, 'known': torch.ones_like(values, dtype=torch.bool),
            'valid': valid, 'action': actions, 'mask': torch.ones_like(actions, dtype=torch.bool),
            'reward': torch.zeros(2, 5), 'cont': torch.ones(2, 5),
            'reward_valid': valid & (torch.arange(5) > 0),
            'terminated': torch.zeros_like(valid), 'truncated': torch.zeros_like(valid)}


def auxiliary(model, data, prior):
    a, b = model.prior_prediction_losses(data, prior)
    return a+b


class BaselineCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        # Execute the exact frozen source from the preserved baseline commit,
        # without creating/editing a baseline file or running a training loop.
        source = subprocess.check_output(['git', 'show',
            '69a9077:src/red_world_model/model.py'], text=True)
        cls.legacy = types.ModuleType('_prior_loss_legacy_69a9077')
        sys.modules[cls.legacy.__name__] = cls.legacy
        exec(compile(source, '<git:69a9077:model.py>', 'exec'), cls.legacy.__dict__)

    @classmethod
    def tearDownClass(cls): sys.modules.pop(cls.legacy.__name__, None)

    def test_default_and_explicit_zero_match_legacy_loss_rng_logs_and_gradients(self):
        data = batch()
        for explicit in (False, True):
            with self.subTest(explicit_zero=explicit):
                args = dict(observation_dim=8, action_dim=4, embed_dim=8,
                            deter_dim=8, groups=2, classes=3, hidden=12)
                torch.manual_seed(14)
                old = self.legacy.RedWorldModel(self.legacy.RedModelConfig(**args))
                torch.manual_seed(14)
                new = RedWorldModel(RedModelConfig(**args, **({'prior_prediction_weight': 0.} if explicit else {})))
                self.assertEqual(set(old.state_dict()), set(new.state_dict()))
                for key, value in old.state_dict().items():
                    torch.testing.assert_close(value, new.state_dict()[key], rtol=0, atol=0)
                torch.manual_seed(31); old_loss, old_logs = old.loss(data)
                old_rng = torch.get_rng_state().clone()
                torch.manual_seed(31)
                with patch.object(new, 'prior_prediction_losses', side_effect=AssertionError('zero must bypass auxiliary')):
                    new_loss, new_logs = new.loss(data)
                torch.testing.assert_close(old_loss, new_loss, rtol=0, atol=0)
                self.assertEqual(old_logs, new_logs)
                self.assertTrue(torch.equal(old_rng, torch.get_rng_state()))
                old_loss.backward(); new_loss.backward()
                for (name, p), (other, q) in zip(old.named_parameters(), new.named_parameters()):
                    self.assertEqual(name, other)
                    if p.grad is None: self.assertIsNone(q.grad)
                    else: torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)

    def test_legacy_checkpoint_loads_strictly_without_new_parameters(self):
        args = configuration().__dict__.copy(); args.pop('prior_prediction_weight')
        old = self.legacy.RedWorldModel(self.legacy.RedModelConfig(**args))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'synthetic.pt'
            torch.save({'config': old.config_dict(), 'model': old.state_dict()}, path)
            saved = torch.load(path, weights_only=True)
            new = RedWorldModel(RedModelConfig(**saved['config']))
            new.load_state_dict(saved['model'], strict=True)
            self.assertEqual(new.cfg.prior_prediction_weight, 0.)
            self.assertEqual(set(new.state_dict()), set(saved['model']))


class PriorTargetTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(12)
        self.model = RedWorldModel(configuration(1.))

    def test_invalid_weight_rejected(self):
        for value in (-1., float('nan'), float('inf')):
            with self.subTest(weight=value), self.assertRaisesRegex(ValueError, 'finite and non-negative'):
                configuration(value)

    def test_weighted_total_is_exact_sum_and_has_finite_backward(self):
        data = batch()
        torch.manual_seed(41)
        loss, logs = self.model.loss(data)
        self.assertAlmostEqual(float(loss.detach()), logs['base_loss']+logs['prior_prediction_loss'], places=6)
        self.assertAlmostEqual(logs['prior_prediction_loss'], logs['prior_observation']+logs['prior_known'], places=6)
        before = {n:p.detach().clone() for n,p in self.model.named_parameters()}
        loss.backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in self.model.parameters()))
        self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in self.model.rssm.prior_net.parameters()))
        for name, p in self.model.named_parameters():
            torch.testing.assert_close(p, before[name], rtol=0, atol=0)

    def test_reset_padding_and_post_boundary_excluded_but_terminal_target_kept(self):
        data = batch()
        data['valid'][0, 2:] = False
        data['truncated'][0, 1] = True
        data['terminated'][1, 3] = True
        data['known'][1, 2, 0] = False
        feature = torch.zeros(10, self.model.rssm.cfg.feat_dim, requires_grad=True)
        prior = SimpleNamespace(feat=feature)
        with torch.no_grad():
            self.model.observation_head.weight.zero_(); self.model.observation_head.bias.zero_()
            self.model.known_head.weight.fill_(.1); self.model.known_head.bias.zero_()
        obs, known = self.model.prior_prediction_losses(data, prior)
        keep = torch.tensor([[False,True,False,False,False], [False,True,True,True,False]])
        obs_keep = data['known'] & keep[...,None]
        expected = F.smooth_l1_loss(torch.zeros_like(data['values']), data['values'], reduction='none')[obs_keep].mean()
        torch.testing.assert_close(obs, expected, rtol=0, atol=0)
        self.assertAlmostEqual(float(known.detach()), math.log(2), places=6)
        first = (obs+known).detach().clone()
        data['values'][~keep] = 10000
        data['known'][~keep] = False
        data['values'][1, 2, 0] = 99999  # unknown target must not count
        other = auxiliary(self.model, data, prior)
        torch.testing.assert_close(first, other, rtol=0, atol=0)
        other.backward()
        self.assertTrue(torch.equal(feature.grad.reshape(2,5,-1)[~keep], torch.zeros_like(feature.grad.reshape(2,5,-1)[~keep])))
        self.assertGreater(float(feature.grad.reshape(2,5,-1)[1,3].abs().sum()), 0)

    def test_reset_only_has_zero_auxiliary_loss_and_gradients(self):
        data = {k:v[:, :1] for k,v in batch().items()}
        feature = torch.randn(2, self.model.rssm.cfg.feat_dim, requires_grad=True)
        loss = auxiliary(self.model, data, SimpleNamespace(feat=feature))
        self.assertEqual(float(loss.detach()), 0.)
        loss.backward()
        self.assertEqual(float(feature.grad.abs().sum()), 0.)

    def test_nonunit_weight_scales_only_auxiliary(self):
        data = batch()
        scaled = RedWorldModel(replace(self.model.cfg, prior_prediction_weight=.25))
        scaled.load_state_dict(self.model.state_dict(), strict=True)
        torch.manual_seed(61); _, full_logs = self.model.loss(data)
        torch.manual_seed(61); loss, logs = scaled.loss(data)
        self.assertEqual(full_logs['base_loss'], logs['base_loss'])
        self.assertEqual(full_logs['prior_prediction_loss'], logs['prior_prediction_loss'])
        self.assertAlmostEqual(float(loss.detach()), logs['base_loss']+.25*logs['prior_prediction_loss'], places=6)


class PriorCausalityTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(13)
        self.model = RedWorldModel(configuration(1.))

    def test_current_and_future_observations_cannot_change_current_prior(self):
        data = batch(); changed = {k:v.clone() for k,v in data.items()}
        changed['values'][:, 2:] += 50
        changed['known'][:, 2:, ::2] = False
        torch.manual_seed(9); post, prior = self.model.observe(data)
        torch.manual_seed(9); post_other, prior_other = self.model.observe(changed)
        def time(x): return x.reshape(2, 5, *x.shape[1:])
        torch.testing.assert_close(time(prior.feat)[:, :3], time(prior_other.feat)[:, :3], rtol=0, atol=0)
        self.assertFalse(torch.equal(time(post.logits)[:, 2], time(post_other.logits)[:, 2]))
        self.assertFalse(torch.equal(time(prior_other.feat)[:, 3:], time(prior.feat)[:, 3:]))

    def test_prediction_gradient_reaches_past_but_not_current_or_future_input(self):
        data = batch(); data['values'] = data['values'].clone().requires_grad_()
        _, prior = self.model.observe(data)
        forecast = self.model.observation_head(prior.feat).reshape(2,5,8)[:, 2].sum()
        gradient = torch.autograd.grad(forecast, data['values'])[0]
        self.assertGreater(float(gradient[:, :2].abs().sum()), 0.)
        self.assertEqual(float(gradient[:, 2:].abs().sum()), 0.)

    def test_auxiliary_uses_prior_not_current_posterior_and_reaches_both_heads(self):
        data = {k:v[:, :2].clone() for k,v in batch().items()}
        current = data['values'][:, 1].clone().requires_grad_()
        embed = self.model.encode(current, data['known'][:, 1])
        state = self.model.rssm.initial(2)
        _, prior = self.model.rssm.obs_step(state, data['action'][:, 1], embed)
        # Score only the second timestep; targets are separate detached labels.
        feat = torch.stack((torch.zeros_like(prior.feat), prior.feat), 1).reshape(4,-1)
        loss = auxiliary(self.model, data, SimpleNamespace(feat=feat))
        self.model.zero_grad(set_to_none=True)
        loss.backward()
        self.assertIsNone(current.grad)
        self.assertTrue(all(p.grad is None for p in self.model.rssm.post_net.parameters()))
        for module in (self.model.rssm.prior_net, self.model.observation_head, self.model.known_head):
            self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in module.parameters()))

    def test_action_t_conditions_prior_t_but_future_action_does_not(self):
        data = batch(); future = {k:v.clone() for k,v in data.items()}
        future['action'][:, 3] = torch.roll(future['action'][:, 3], 1, -1)
        torch.manual_seed(18); _, before = self.model.observe(data)
        torch.manual_seed(18); _, after = self.model.observe(future)
        torch.testing.assert_close(before.feat.reshape(2,5,-1)[:, :3], after.feat.reshape(2,5,-1)[:, :3], rtol=0, atol=0)
        self.assertFalse(torch.equal(before.deter.reshape(2,5,-1)[:,3], after.deter.reshape(2,5,-1)[:,3]))

    def test_historical_posterior_remains_trainable_through_recurrence(self):
        data = batch()
        _, prior = self.model.observe(data)
        auxiliary(self.model, data, prior).backward()
        # This is legitimate past-observation conditioning, not leakage from
        # the current posterior. No blanket posterior detach is introduced.
        self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum() > 0)
                            for p in self.model.rssm.post_net.parameters()))

    def test_current_known_mask_alone_cannot_change_current_prior(self):
        data = batch(); changed = {k:v.clone() for k,v in data.items()}
        changed['known'][:, 2] = False
        torch.manual_seed(77); post, prior = self.model.observe(data)
        torch.manual_seed(77); other_post, other_prior = self.model.observe(changed)
        torch.testing.assert_close(prior.feat.reshape(2,5,-1)[:,2],
                                   other_prior.feat.reshape(2,5,-1)[:,2], rtol=0, atol=0)
        self.assertFalse(torch.equal(post.logits.reshape(2,5,*post.logits.shape[1:])[:,2],
                                     other_post.logits.reshape(2,5,*other_post.logits.shape[1:])[:,2]))


if __name__ == '__main__': unittest.main()
