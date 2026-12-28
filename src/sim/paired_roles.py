"""Role-separated adapter for the isolated Phase 5 paired environment.

This module exposes only each role's own observation and legal-action mask.
It deliberately drops Gym's aggregate reward and ``info`` payload: CyberWheel
puts simulator internals and evaluator-only data in ``info`` when evaluation
mode is enabled. No policy or learner is implemented here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RoleView:
    """Policy-visible data for one role; arrays are private copies."""

    observation: np.ndarray
    legal_action_mask: np.ndarray


@dataclass(frozen=True)
class PairedObservation:
    blue: RoleView
    red: RoleView


@dataclass(frozen=True)
class PairedStep:
    observation: PairedObservation
    blue_reward: float
    red_reward: float
    terminated: bool
    truncated: bool


def _role_view(observation, mask, role: str) -> RoleView:
    if observation is None:
        raise ValueError(f"CyberWheel did not return a {role} observation")
    obs = np.array(observation, copy=True)
    legal = np.asarray(mask, dtype=np.bool_).copy()
    if legal.ndim != 1 or legal.size == 0:
        raise ValueError(f"{role} action mask must be a non-empty vector")
    if not legal.any():
        raise ValueError(f"{role} action mask has no legal actions")
    return RoleView(observation=obs, legal_action_mask=legal)


class PairedRoleSession:
    """Thin joint-step adapter; never exposes simulator ``info`` to policies.

    The CyberWheel runtime executes Blue before Red. Both policies select from
    their current role-specific views, then this adapter submits both actions
    together. A Blue response is therefore based on its latest observation,
    not on the Red action being submitted in the same call.
    """

    def __init__(self, env, *, cyberwheel_time_limit: int | None = None) -> None:
        self._env = env
        self._cyberwheel_time_limit = cyberwheel_time_limit
        self._steps = 0

    @classmethod
    def build(cls, cfg):
        """Construct the isolated paired environment without evaluator info."""
        from sim.env_factory import build_env

        env, _network = build_env(cfg, paired_roles=True, evaluation=False)
        # The installed CyberwheelRL ends solely at max_steps, but returns that
        # limit in Gym's terminated position. Normalize only this known backend;
        # arbitrary environments passed to __init__ keep their native flags.
        return cls(env, cyberwheel_time_limit=env.max_steps)

    def _observation(self, obs) -> PairedObservation:
        masks = self._env.action_mask
        return PairedObservation(
            blue=_role_view(obs.get("blue"), masks.get("blue"), "Blue"),
            red=_role_view(obs.get("red"), masks.get("red"), "Red"),
        )

    def reset(self, seed: int | None = None) -> PairedObservation:
        obs, _reset_info = self._env.reset(seed=seed)
        self._steps = 0
        return self._observation(obs)

    def step(self, *, blue_action: int, red_action: int) -> PairedStep:
        actions = {"blue": int(blue_action), "red": int(red_action)}
        current_masks = self._env.action_mask
        for role, action in actions.items():
            mask = np.asarray(current_masks.get(role), dtype=np.bool_)
            if action < 0 or action >= mask.size or not mask[action]:
                raise ValueError(f"illegal {role} action {action}")

        obs, _aggregate_reward, terminated, truncated, info = self._env.step(actions)
        self._steps += 1
        if (self._cyberwheel_time_limit is not None
                and self._steps == self._cyberwheel_time_limit and terminated):
            terminated, truncated = False, True
        # These are native role reward channels, not a split or sign-flip of the
        # aggregate Gym reward. Do not return or retain `info` in the policy API.
        try:
            blue_reward = float(info["blue_reward"])
            red_reward = float(info["red_reward"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("CyberWheel omitted separate role rewards") from exc
        if not np.isfinite(blue_reward) or not np.isfinite(red_reward):
            raise ValueError("CyberWheel returned a non-finite role reward")
        return PairedStep(
            observation=self._observation(obs),
            blue_reward=blue_reward,
            red_reward=red_reward,
            terminated=bool(terminated),
            truncated=bool(truncated),
        )

    def close(self) -> None:
        self._env.close()
