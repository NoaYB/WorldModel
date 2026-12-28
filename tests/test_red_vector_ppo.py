import unittest

import torch

from red_world_model.ppo import VectorPPOAgent


class RedVectorPPOTests(unittest.TestCase):
    def test_policy_samples_only_from_native_legal_mask_and_updates(self):
        torch.manual_seed(17)
        agent = VectorPPOAgent(7, 12)
        observation = torch.randn(5, 14)
        mask = torch.zeros(5, 12, dtype=torch.bool)
        mask[:, 4] = True
        action, _, _ = agent.act(observation[:1], mask[:1])
        self.assertEqual(action, 4)
        log_prob, entropy, value = agent.evaluate(
            observation, mask, torch.full((5,), 4))
        self.assertTrue(torch.isfinite(value).all())
        self.assertTrue(torch.allclose(log_prob, torch.zeros_like(log_prob)))
        loss = value.square().mean() + entropy.mean()
        loss.backward()
        self.assertTrue(any(parameter.grad is not None for parameter in agent.parameters()))


if __name__ == '__main__':
    unittest.main()
