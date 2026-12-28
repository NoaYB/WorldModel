import unittest
import numpy as np
import torch
from red_world_model.client import SimulatorClient
from red_world_model.data import RedReplay
from red_world_model.model import RedWorldModel, RedModelConfig, tensor_batch
from online.wm_step import WorldModelStepper


class RedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        rng = np.random.default_rng(21)
        with SimulatorClient(steps=8) as client:
            replay = RedReplay()
            replay.add(client.collect(lambda f: int(rng.choice(np.flatnonzero(f.legal)))))
        cls.batch = tensor_batch(replay.sample(rng, 2))

    def model(self):
        batch = self.batch
        return RedWorldModel(RedModelConfig(batch['values'].shape[-1], batch['mask'].shape[-1]))

    def test_real_rssm_forward_backward_and_parameter_update(self):
        model = self.model()
        before = {k:v.detach().clone() for k,v in model.named_parameters()}
        stepper = WorldModelStepper(model, warmup_steps=1)
        logs = stepper.step(self.batch)
        self.assertTrue(all(np.isfinite(x) for x in logs.values()))
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertTrue(any(not torch.equal(before[k], p) for k,p in model.named_parameters()))
        post, prior = model.observe(self.batch)
        self.assertEqual(post.feat.shape, (18, model.rssm.cfg.feat_dim))
        self.assertEqual(prior.feat.shape, post.feat.shape)

    def test_encoder_cannot_read_targets_or_unknown_values(self):
        model = self.model()
        values = self.batch['values'].clone()
        values[~self.batch['known']] = 123456
        a = model.encode(self.batch['values'], self.batch['known'])
        b = model.encode(values, self.batch['known'])
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        with self.assertRaises(TypeError):
            model.encode(self.batch['values'], self.batch['known'], reward=self.batch['reward'])

    def test_padded_steps_do_not_change_loss(self):
        model = self.model()
        b = {k:v.clone() for k,v in self.batch.items()}
        b['valid'][:, -1] = False
        b['reward_valid'][:, -1] = False
        torch.manual_seed(8); loss, _ = model.loss(b)
        b['values'][:, -1] = 99
        b['reward'][:, -1] = 999
        torch.manual_seed(8); other, _ = model.loss(b)
        torch.testing.assert_close(loss, other, rtol=0, atol=0)

    def test_multistep_transition_objective_updates_open_loop_dynamics(self):
        batch = self.batch
        model = RedWorldModel(RedModelConfig(
            batch['values'].shape[-1], batch['mask'].shape[-1],
            imagination_horizon=5, multistep_transition_weight=.2,
            multistep_transition_horizon=4))
        loss, logs = model.loss(batch)
        self.assertTrue(np.isfinite(logs['multistep_transition_loss']))
        loss.backward()
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all()
                            and p.grad.abs().sum() > 0
                            for p in model.rssm.prior_net.parameters()))
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all()
                            and p.grad.abs().sum() > 0
                            for p in model.transition_head.parameters()))


if __name__ == '__main__': unittest.main()
