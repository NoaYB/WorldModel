"""Evaluator-only escalation tracking for completed simulator steps."""
from __future__ import annotations


class EscalationTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.hosts: set[str] = set()
        self.first_step: int | None = None

    def observe(self, observation, step: int):
        if step < 1:
            raise ValueError('step must be positive')
        known_hosts = getattr(observation, 'obs', {}) or {}
        current = {name for name, info in known_hosts.items()
                   if bool(info.get('escalated', False))}
        if current and self.first_step is None:
            self.first_step = step
        self.hosts.update(current)

    def report(self):
        return {'escalation_observed': bool(self.hosts),
                'escalated_hosts': sorted(self.hosts),
                'first_escalation_step': self.first_step}
