import unittest

import numpy as np
import torch

from red_world_model.client import SimulatorClient
from red_world_model.legal import semantic_mask_torch


class RedSemanticMaskTests(unittest.TestCase):
    def test_tensor_and_frame_masks_agree_on_real_episodes(self):
        rng = np.random.default_rng(911)
        with SimulatorClient(steps=20, reward_mode='first_escalation',
                             semantic_actions=True) as client:
            for seed in (911, 912, 913):
                frame = client.reset(seed)
                for _ in range(20):
                    policy = frame.policy_legal
                    tensor = semantic_mask_torch(
                        torch.as_tensor(frame.values.copy())[None],
                        torch.as_tensor(frame.known.copy())[None],
                        torch.as_tensor(frame.legal.copy())[None])
                    np.testing.assert_array_equal(tensor[0].numpy(), policy)
                    self.assertTrue(policy[-1])
                    action = int(rng.choice(np.flatnonzero(policy)))
                    frame = client.step(frame, action).after


if __name__ == '__main__':
    unittest.main()
