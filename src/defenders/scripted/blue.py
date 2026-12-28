"""Fixed Blue controller using only Blue-visible alerts and legal actions."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from sim.paired_roles import RoleView


class ReactiveBlueDefender:
    """Deploy once for newly observed alert slots, up to an episode budget.

    The approved prototype budget is three deployment selections. A slot can
    trigger at most once per episode; simultaneous new alerts cause one response.
    An unavailable response is not queued. Repeated alerts on a seen slot do not
    trigger again. These rules use no target identity, topology, Red data, or info.

    ``alert_slots`` is the static size of the native current-alert block (15 in
    the initial scenario). History, padding, and decoy-count fields are ignored.
    Action names describe the static Blue action vocabulary, not network state.
    A deployment consumes budget when selected, even if execution later fails;
    the controller never inspects privileged action-success metadata.
    """

    version = "new-alert-decoy-v1"

    def __init__(self, action_names: Mapping[int, str], *, alert_slots: int,
                 response_budget: int = 3) -> None:
        if alert_slots <= 0 or response_budget < 0:
            raise ValueError("invalid alert slots or response budget")
        self.alert_slots = alert_slots
        self.response_budget = response_budget
        self._deploy = tuple(sorted(i for i, name in action_names.items()
                                    if name == "deploy_decoy"))
        self._noop = tuple(sorted(i for i, name in action_names.items()
                                  if name == "nothing"))
        if not self._noop or not self._deploy:
            raise ValueError("Blue vocabulary requires deploy_decoy and nothing")
        if any(i < 0 for i in self._noop + self._deploy):
            raise ValueError("negative Blue action ID")
        self.reset()

    def reset(self) -> None:
        self._seen: set[int] = set()
        self.responses_used = 0

    def act(self, blue: RoleView) -> int:
        obs = np.asarray(blue.observation)
        mask = np.asarray(blue.legal_action_mask, dtype=np.bool_)
        if obs.ndim != 1 or obs.size < 2 * self.alert_slots + 1:
            raise ValueError("invalid native Blue observation layout")
        alerts = obs[:self.alert_slots]
        if not np.isfinite(obs).all() or not np.isin(alerts, (0, 1)).all():
            raise ValueError("invalid Blue alert values")
        if mask.ndim != 1 or not mask.size:
            raise ValueError("invalid Blue action mask")
        if max(self._noop + self._deploy) >= mask.size:
            raise ValueError("Blue vocabulary exceeds action mask")
        noops = [i for i in self._noop if mask[i]]
        if not noops:
            raise ValueError("no legal Blue no-op fallback")
        current = set(int(i) for i in np.flatnonzero(alerts))
        new = current - self._seen
        self._seen.update(current)
        deploy = [i for i in self._deploy if mask[i]]
        if new and deploy and self.responses_used < self.response_budget:
            self.responses_used += 1
            return deploy[0]
        return noops[0]
