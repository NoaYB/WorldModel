import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from red_world_model.client import SimulatorClient
from red_world_model.data import RedReplay
from red_world_model.model import RedModelConfig, tensor_batch
from red_world_model.learner import RedLearner


class RedLearnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        rng = np.random.default_rng(22)
        with SimulatorClient(steps=8) as client:
            replay = RedReplay()
            transitions = client.collect(lambda f: int(rng.choice(np.flatnonzero(f.legal))))
            replay.add(transitions)
            cls.frame = transitions[0].before
        cls.batch = tensor_batch(replay.sample(rng, 2))

    def learner(self):
        return RedLearner(RedModelConfig(self.batch['values'].shape[-1], self.batch['mask'].shape[-1]))

    def test_real_imagined_update_and_parameter_isolation(self):
        learner = self.learner()
        learner.wm.step(self.batch)
        before_wm = {k:v.detach().clone() for k,v in learner.model.named_parameters()}
        before_a = [p.detach().clone() for p in learner.actor.parameters()]
        before_c = [p.detach().clone() for p in learner.critic.net.parameters()]
        with self.assertRaisesRegex(RuntimeError, 'fidelity'):
            learner.update_actor_critic(self.batch)
        logs = learner.update_actor_critic(self.batch, integration_only=True)
        self.assertTrue(all(np.isfinite(v) for v in logs.values()))
        self.assertTrue(logs['native_mask_legal'])
        for key, p in learner.model.named_parameters():
            self.assertTrue(torch.equal(before_wm[key], p))
            self.assertIsNone(p.grad)
        for module, before in ((learner.actor, before_a), (learner.critic.net, before_c)):
            self.assertTrue(any(not torch.equal(a,b) for a,b in zip(before, module.parameters())))
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in module.parameters()))
        self.assertTrue(self.frame.legal[learner.act(self.frame)])

    def test_checkpoint_roundtrip_and_resume(self):
        learner = self.learner()
        learner.wm.step(self.batch)
        learner.update_actor_critic(self.batch, integration_only=True)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'red.pt'; learner.save(path)
            restored = RedLearner.load(path)
            self.assertEqual(restored.wm.steps, 1)
            self.assertEqual(restored.ac_steps, 1)
            for first, second in ((learner.model, restored.model), (learner.actor, restored.actor), (learner.critic, restored.critic)):
                for key, value in first.state_dict().items():
                    torch.testing.assert_close(value, second.state_dict()[key], rtol=0, atol=0)
            self.assertTrue(restored.actor_opt.state)
            self.assertTrue(restored.wm.opt.state)
            learner.reset_policy(); restored.reset_policy()
            self.assertEqual(learner.act(self.frame, sample=False), restored.act(self.frame, sample=False))
            with self.assertRaises(FileExistsError): learner.save(path)
            logs = restored.wm.step(self.batch)
            self.assertTrue(np.isfinite(logs['loss']))
            restored.update_actor_critic(self.batch, integration_only=True)
            self.assertEqual(restored.ac_steps, 2)


if __name__ == '__main__': unittest.main()
