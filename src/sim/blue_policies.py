"""Scripted blue policies. RUNS ONLY IN .venvs/cyberwheel. No torch, ever.

CLAUDE.md wants DIVERSITY OVER QUALITY: a single competent policy undersamples
exactly the transitions the gate needs. So blue is scripted, not trained -- an
untrained/varied blue produces more varied decoy placements, and decoy placement
is blue's only real effect on state.

Every policy MUST respect the action mask. Cyberwheel declares Discrete(30) but
only 7 actions are legal on a 3-subnet network; DiscreteActionSpace.select_action
falls off its loop and returns None for anything out of range, which then crashes
in RLBlueAgent.act (rl_blue_agent.py:175). See ARCHITECTURE.md 1.3(f).
"""

from __future__ import annotations

import random
from typing import Callable


def action_semantics(env) -> dict[int, str]:
    """action id -> action name ('nothing' | 'deploy_decoy' | 'remove_decoy').

    Read off the live action space rather than assumed, because the id layout is
    assigned in YAML declaration order (discrete.py:64-87) and would silently
    shift if the blue agent config changed.
    """
    out: dict[int, str] = {}
    space = env.blue_agent.action_space
    checkers = getattr(space, "_action_checkers", None)
    if not checkers:
        return out
    for ac in checkers:
        name = getattr(ac, "name", None)
        lo = getattr(ac, "lower_bound", None)
        hi = getattr(ac, "upper_bound", None)
        if name is None or lo is None or hi is None:
            continue
        for i in range(int(lo), int(hi)):
            out[i] = str(name)
    return out


def _legal(mask) -> list[int]:
    return [i for i, m in enumerate(mask) if m]


class BluePolicy:
    """Base. act() returns a legal action id."""
    name = "base"

    def reset(self, env, rng: random.Random) -> None:
        self.semantics = action_semantics(env)
        self.max_steps = int(getattr(env, "max_steps", 50))

    def observe(self, env, obs, info: dict | None, step: int) -> None:
        """Hook for policies that CONDITION on the observation, called once per
        step immediately before `act`.

        Every policy in this module is scripted and open-loop, so the default is
        a no-op and `act(step, mask, rng)` keeps its narrow signature. Gate G5
        evaluates closed-loop policies -- Cyberwheel's PPO and our world-model
        actor -- which need the observation; they override this rather than
        widening `act` for the four policies that will never use it.
        """

    def act(self, step: int, mask, rng: random.Random) -> int:
        raise NotImplementedError

    def _ids_named(self, legal: list[int], want: str) -> list[int]:
        return [i for i in legal if self.semantics.get(i) == want]


class Inactive(BluePolicy):
    """Always 'nothing'. The control arm: no decoys ever, so red is unimpeded
    and the TRUE channel moves as fast as the environment allows."""
    name = "inactive"

    def act(self, step, mask, rng):
        legal = _legal(mask)
        nothing = self._ids_named(legal, "nothing")
        return nothing[0] if nothing else legal[0]


class RandomLegal(BluePolicy):
    """Uniform over legal actions. Maximum decoy-placement diversity."""
    name = "random_legal"

    def act(self, step, mask, rng):
        return rng.choice(_legal(mask))


class DecoyHeavy(BluePolicy):
    """Strongly prefers deploying decoys, occasionally removes one.

    Produces the densest is_decoy/num_decoys_deployed dynamics, and (via the
    decoy detector configs) the most decoy-triggered alerts.
    """
    name = "decoy_heavy"

    def act(self, step, mask, rng):
        legal = _legal(mask)
        deploy = self._ids_named(legal, "deploy_decoy")
        remove = self._ids_named(legal, "remove_decoy")
        r = rng.random()
        if deploy and r < 0.75:
            return rng.choice(deploy)
        if remove and r < 0.85:
            return rng.choice(remove)
        nothing = self._ids_named(legal, "nothing")
        return nothing[0] if nothing else rng.choice(legal)


class LateDecoy(BluePolicy):
    """Idle for the first half of the episode, then deploy.

    Gives a clean within-episode contrast: the same red strategy running against
    an undefended then defended network, which is where decoy deployment should
    visibly bend red's trajectory.
    """
    name = "late_decoy"

    def act(self, step, mask, rng):
        legal = _legal(mask)
        if step < self.max_steps // 2:
            nothing = self._ids_named(legal, "nothing")
            return nothing[0] if nothing else legal[0]
        deploy = self._ids_named(legal, "deploy_decoy")
        return rng.choice(deploy) if deploy else rng.choice(legal)


class DeployThenStop(BluePolicy):
    """Deploy `k` decoys, then do nothing forever. THE CONTROL FOR GATE G5.

    Not a data-diversity policy like the others -- this one exists to make the
    G5 result falsifiable. Under `reward_red_delay` the upside is PASSIVE (blue
    earns +100 whenever red attacks a decoy, whatever blue is doing at the time)
    and the only large downside is deploying past `max_decoys`, which costs
    -5000 per attempt. So "put down a few decoys and then stop touching
    anything" is close to optimal, and it takes two lines to write.

    If a learned policy cannot beat this, then what it learned is the single
    fact that the cap exists, and reporting it as evidence that the world model
    captured Cyberwheel's dynamics would be overclaiming. `k` defaults to 3 to
    sit near the 2.8 decoys the Phase-1 actor deploys, so the comparison is
    about WHEN and WHERE rather than how many.
    """
    name = "deploy_then_stop"
    k = 3

    def act(self, step, mask, rng):
        legal = _legal(mask)
        nothing = self._ids_named(legal, "nothing")
        if step >= self.k:
            return nothing[0] if nothing else legal[0]
        deploy = self._ids_named(legal, "deploy_decoy")
        if not deploy:
            return nothing[0] if nothing else legal[0]
        # Spread across subnets rather than stacking one: ids are assigned in
        # (verb, subnet) order (discrete.py:64-87), so stepping through them
        # walks the subnets.
        return deploy[step % len(deploy)]


POLICIES: dict[str, Callable[[], BluePolicy]] = {
    "inactive": Inactive,
    "random_legal": RandomLegal,
    "decoy_heavy": DecoyHeavy,
    "late_decoy": LateDecoy,
    "deploy_then_stop": DeployThenStop,
}


def make(name: str) -> BluePolicy:
    if name not in POLICIES:
        raise ValueError(f"unknown blue policy {name!r}; valid: {sorted(POLICIES)}")
    return POLICIES[name]()
