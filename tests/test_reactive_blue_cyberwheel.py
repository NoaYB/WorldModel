"""Bounded real episodes for scripted Blue; the Red probe is not a learner."""

import unittest

import numpy as np

from red_world_model.blue import ReactiveBlueDefender
from sim.blue_policies import action_semantics
from sim.env_factory import RunConfig
from sim.paired_roles import PairedRoleSession


class ReactiveBlueCyberWheelTests(unittest.TestCase):
    def test_reactive_policy_is_legal_deterministic_and_resettable(self):
        cfg = RunConfig(run_id="phase5_2_blue_smoke", seed=20261116,
                        num_steps=4, num_episodes=1,
                        network_config="15-host-network.yaml")
        session = PairedRoleSession.build(cfg)
        try:
            semantics = action_semantics(session._env)
            policy = ReactiveBlueDefender(semantics, alert_slots=15)
            traces = []
            for _episode in range(3):
                current = session.reset(seed=20261116)
                policy.reset()
                self.assertEqual(policy.responses_used, 0)
                trace = []
                initial_hosts = len(session._env.network.hosts)
                for step in range(4):
                    # Policy receives exactly the Blue RoleView, not env or info.
                    blue_action = policy.act(current.blue)
                    self.assertTrue(current.blue.legal_action_mask[blue_action])
                    # A fixed Red ping-sweep probe elicits a genuine visible
                    # alert at t=1. It is not the research attacker policy.
                    red_action = 0
                    self.assertTrue(current.red.legal_action_mask[red_action])
                    result = session.step(blue_action=blue_action, red_action=red_action)
                    trace.append(blue_action)
                    self.assertTrue(np.isfinite(result.red_reward))
                    self.assertTrue(np.isfinite(result.blue_reward))
                    self.assertTrue(np.isfinite(result.observation.blue.observation).all())
                    self.assertTrue(np.isfinite(result.observation.red.observation).all())
                    self.assertFalse(result.terminated)
                    self.assertEqual(result.truncated, step == 3)
                    current = result.observation
                self.assertEqual(semantics[trace[0]], "nothing")
                self.assertEqual(semantics[trace[1]], "deploy_decoy")
                self.assertEqual([semantics[i] for i in trace[2:]], ["nothing", "nothing"])
                self.assertEqual(policy.responses_used, 1)
                self.assertEqual(len(session._env.network.hosts), initial_hosts + 1)
                traces.append(trace)
            self.assertEqual(traces[0], traces[1])
            self.assertEqual(traces[1], traces[2])
        finally:
            session.close()


if __name__ == "__main__":
    unittest.main()
