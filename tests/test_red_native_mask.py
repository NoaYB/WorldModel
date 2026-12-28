import unittest

import numpy as np

from red_world_model.client import SimulatorClient
from red_world_model.legal import native_mask_from_frame


class RedNativeMaskTests(unittest.TestCase):
    def test_reconstructs_real_mask_through_discovery(self):
        rng = np.random.default_rng(713)
        with SimulatorClient(steps=50, reward_mode='first_escalation') as client:
            for seed in (713, 714, 715):
                frame = client.reset(seed)
                for _ in range(50):
                    np.testing.assert_array_equal(native_mask_from_frame(frame), frame.legal)
                    action = int(rng.choice(np.flatnonzero(frame.legal)))
                    frame = client.step(frame, action).after


if __name__ == '__main__':
    unittest.main()
