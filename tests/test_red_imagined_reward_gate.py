import unittest

import torch

from red_world_model.client import SimulatorClient
from red_world_model.learner import RedLearner
from red_world_model.model import RedModelConfig


class ImaginedRewardGateTests(unittest.TestCase):
    def test_native_legal_escalation_without_prerequisites_has_zero_eligibility(self):
        with SimulatorClient(steps=4, reward_mode='first_escalation') as client:
            frame = client.reset(731)
            learner = RedLearner(RedModelConfig(len(frame.values), len(frame.legal),
                                                escalation_reward=True))
            self.assertTrue(frame.legal[4])
            self.assertTrue(frame.policy_legal[4])  # native policy mode
            from red_world_model.legal import semantic_mask_from_frame
            semantic = torch.as_tensor(semantic_mask_from_frame(frame).copy())[None]
            self.assertFalse(learner.eligible_escalation(torch.tensor([4]), semantic)[0])
            semantic[0, 4] = True
            self.assertTrue(learner.eligible_escalation(torch.tensor([4]), semantic)[0])
            self.assertFalse(learner.eligible_escalation(torch.tensor([0]), semantic)[0])


if __name__ == '__main__':
    unittest.main()
