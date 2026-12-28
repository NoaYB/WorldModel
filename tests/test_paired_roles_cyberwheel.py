"""Bounded real CyberWheel wiring smoke for paired and legacy role setup.

Run only in the existing CyberWheel Python 3.10 environment:
    PYTHONPATH=src .venvs/cyberwheel/bin/python tests/test_paired_roles_cyberwheel.py
"""

from __future__ import annotations

import unittest
from functools import wraps

import numpy as np

from sim.blue_policies import action_semantics
from sim.env_factory import RunConfig, build_env
from sim.paired_roles import PairedRoleSession


def smoke_config(run_id: str) -> RunConfig:
    return RunConfig(
        run_id=run_id,
        seed=20261116,
        num_steps=2,
        num_episodes=1,
        network_config="15-host-network.yaml",
        red_entry_host="random",
        red_leader="random_server",
        red_reward_function="reward_decoy_hits",
    )


class CyberWheelRoleSetupSmokeTests(unittest.TestCase):
    def test_deployment_preserves_red_candidates_until_observed(self):
        session = PairedRoleSession.build(smoke_config("phase5_1_deploy_smoke"))
        try:
            current = session.reset(seed=20261116)
            env = session._env
            semantics = action_semantics(env)
            deploy = min(i for i in np.flatnonzero(current.blue.legal_action_mask)
                         if semantics[int(i)] == "deploy_decoy")
            red_space = env.red_agent.action_space
            known_before = tuple(red_space.hosts)
            # The simulator-defined final action is Red's no-op. This isolates
            # Blue's network change from Red's own discovery in this step.
            red_noop = red_space.max_size - 1
            result = session.step(blue_action=int(deploy), red_action=red_noop)
            self.assertEqual(len(env.network.hosts), 16)
            self.assertEqual(tuple(red_space.hosts), known_before)
            self.assertTrue(result.observation.red.legal_action_mask[red_noop])
            np.testing.assert_array_equal(result.observation.red.legal_action_mask,
                                          current.red.legal_action_mask)
            # Execute a real discovery step after the deployment. Candidates
            # may grow only through Red's simulator observation path.
            blue_noop = min(i for i in np.flatnonzero(result.observation.blue.legal_action_mask)
                            if semantics[int(i)] == "nothing")
            result = session.step(blue_action=int(blue_noop), red_action=0)
            self.assertGreater(len(red_space.hosts), len(known_before))
            for action in np.flatnonzero(result.observation.red.legal_action_mask):
                _verb, target = red_space.select_action(int(action))
                self.assertTrue(target == "nothing" or target in env.red_agent.observation.obs)
            self.assertTrue(np.isfinite(result.red_reward))
        finally:
            session.close()

    def test_time_limit_is_truncation(self):
        session = PairedRoleSession.build(smoke_config("phase5_1_time_limit_smoke"))
        try:
            current = session.reset(seed=20261116)
            semantics = action_semantics(session._env)
            for index in range(2):
                blue_noop = min(i for i in np.flatnonzero(current.blue.legal_action_mask)
                                if semantics[int(i)] == "nothing")
                red_noop = session._env.red_agent.action_space.max_size - 1
                result = session.step(blue_action=int(blue_noop), red_action=red_noop)
                self.assertFalse(result.terminated)
                self.assertEqual(result.truncated, index == 1)
                current = result.observation
        finally:
            session.close()

    def test_paired_joint_step_keeps_roles_separate(self):
        session = PairedRoleSession.build(smoke_config("phase5_1_paired_smoke"))
        env = session._env
        try:
            self.assertTrue(env.args.agent_config["blue"]["rl"])
            self.assertTrue(env.args.agent_config["red"]["rl"])
            self.assertFalse(env.evaluation)
            self.assertEqual(len(env.network.hosts), 15)

            current = session.reset(seed=20261116)
            self.assertTrue(current.blue.legal_action_mask.any())
            self.assertTrue(current.red.legal_action_mask.any())
            semantics = action_semantics(env)
            blue_legal = np.flatnonzero(current.blue.legal_action_mask)
            noops = [int(i) for i in blue_legal
                     if semantics.get(int(i)) == "nothing"]
            blue_action = noops[0] if noops else int(blue_legal[0])
            red_action = int(np.flatnonzero(current.red.legal_action_mask)[0])

            call_order = []
            for role, agent in (("blue", env.blue_agent), ("red", env.red_agent)):
                original_act = agent.act

                @wraps(original_act)
                def tracked_act(*args, _role=role, _original=original_act,
                                **kwargs):
                    call_order.append(_role)
                    return _original(*args, **kwargs)

                agent.act = tracked_act

            result = session.step(blue_action=blue_action, red_action=red_action)
            self.assertEqual(call_order, ["blue", "red"])
            self.assertTrue(np.isfinite(result.blue_reward))
            self.assertTrue(np.isfinite(result.red_reward))
            self.assertTrue(result.observation.blue.legal_action_mask.any())
            self.assertTrue(result.observation.red.legal_action_mask.any())
            self.assertFalse(hasattr(result, "info"))
        finally:
            session.close()

    def test_default_factory_preserves_original_roles(self):
        env, _network = build_env(smoke_config("phase5_1_legacy_smoke"))
        try:
            self.assertTrue(env.args.agent_config["blue"]["rl"])
            self.assertFalse(env.args.agent_config["red"]["rl"])
            self.assertTrue(env.evaluation)
            obs, _info = env.reset(seed=20261116)
            self.assertIsNotNone(obs["blue"])
            self.assertIsNone(obs["red"])
            semantics = action_semantics(env)
            legal = np.flatnonzero(env.blue_action_mask)
            noops = [int(i) for i in legal
                     if semantics.get(int(i)) == "nothing"]
            action = noops[0] if noops else int(legal[0])
            next_obs, _reward, _terminated, _truncated, _info = env.step(
                {"blue": action})
            self.assertIsNotNone(next_obs["blue"])
            self.assertIsNone(next_obs["red"])
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
