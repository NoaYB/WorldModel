"""Simulator-side Red-only bridge. Run with the existing CyberWheel Python."""
from __future__ import annotations
import argparse
import contextlib
import json
import sys
from dataclasses import dataclass
from sim.env_factory import RunConfig
from sim.paired_roles import PairedRoleSession, RoleView
from sim.blue_policies import action_semantics
from defenders.scripted.blue import ReactiveBlueDefender
from red_world_model.outcomes import EscalationTracker
from cyberwheel.red_actions.actions import ARTPingSweep, ARTPortScan


@dataclass(frozen=True)
class RedStep:
    red: RoleView
    reward: float
    terminated: bool
    truncated: bool


class RedEnvironment:
    def __init__(self, *, steps=12, seed=20261116, reward_mode='native'):
        if reward_mode not in ('native', 'first_escalation'):
            raise ValueError('unsupported Red reward mode')
        self.reward_mode = reward_mode
        self.session = PairedRoleSession.build(RunConfig(
            run_id='red_vector15_prototype', seed=seed, num_steps=steps,
            num_episodes=1, network_config='15-host-network.yaml',
            valid_targets='servers', red_reward_function='reward_decoy_hits'))
        self.blue = ReactiveBlueDefender(action_semantics(self.session._env), alert_slots=15)
        self.current = None
        self.finished = True
        self.success = False
        self.escalation = EscalationTracker()
        self.step_count = 0
        self.blue_trace = []
        self.blue_deployments = []
        # Evaluator-only instrumentation. Its result is never included in reset
        # or step responses, observations, replay, or model inputs/targets.
        env = self.session._env
        original = env.red_agent.act
        def evaluated_act(action):
            result = original(action)
            target = result.target_host
            if (result.success and result.action.get_name() == 'impact'
                    and getattr(target, 'name', None) in env.network.server_hosts.data_set
                    and not target.decoy):
                self.success = True
            return result
        env.red_agent.act = evaluated_act
        original_blue_act = env.blue_agent.act
        def evaluated_blue_act(action):
            result = original_blue_act(action)
            if result.name == 'deploy_decoy':
                self.blue_deployments.append({
                    'step': self.step_count + 1,
                    'success': bool(result.success),
                    'decoy_id': str(result.id) if result.success else None,
                    'target': str(result.target) if result.target is not None else None,
                    'present_after_blue_action': bool(result.success and result.id in env.network.decoys),
                })
            return result
        env.blue_agent.act = evaluated_blue_act

    def red_view(self):
        """Repair mapping for already observed hosts, preserving the native mask."""
        original = self.current.red
        red = self.session._env.red_agent
        mapped_actions = [action for action in red.action_space.actions
                          if action not in (ARTPingSweep, ARTPortScan)]
        for host in red.observation.obs:
            if host not in red.service_mapping:
                red.service_mapping[host] = red.get_valid_techniques_by_host(
                    red.network.hosts[host], mapped_actions)
        return original

    def reset(self, seed=20261116):
        self.current = self.session.reset(seed=seed)
        self.blue.reset()
        self.finished = False
        self.success = False
        self.escalation.reset()
        self.step_count = 0
        self.blue_trace = []
        self.blue_deployments = []
        return self.red_view()

    def step(self, action):
        if self.finished:
            raise RuntimeError('reset required before next Red step')
        blue_action = self.blue.act(self.current.blue)
        result = self.session.step(blue_action=blue_action, red_action=action)
        self.blue_trace.append(blue_action)
        self.current = result.observation
        # Evaluator-only outcome. Keep it out of the Red step response.
        had_escalation = bool(self.escalation.hosts)
        self.step_count += 1
        self.escalation.observe(self.session._env.red_agent.observation, self.step_count)
        self.finished = result.terminated or result.truncated
        reward = (float(bool(self.escalation.hosts) and not had_escalation)
                  if self.reward_mode == 'first_escalation' else result.red_reward)
        return RedStep(self.red_view(), reward, result.terminated, result.truncated)

    def metrics(self):
        if not self.finished:
            raise RuntimeError('evaluator metrics are available only after the episode ends')
        return {'task_success': self.success, **self.escalation.report(),
                'blue_responses': self.blue.responses_used,
                'blue_actions': list(self.blue_trace),
                'blue_deployments': list(self.blue_deployments),
                'blue_deploy_successes': sum(item['success'] for item in self.blue_deployments)}

    def close(self):
        self.session.close()


def pack(view):
    return {'observation': view.observation.tolist(), 'legal_action_mask': view.legal_action_mask.tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=12)
    parser.add_argument('--reward-mode', choices=('native', 'first_escalation'), default='native')
    args = parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        env = RedEnvironment(steps=args.steps, reward_mode=args.reward_mode)
    try:
        for line in sys.stdin:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                if request['cmd'] == 'reset':
                    result = pack(env.reset(request.get('seed', 20261116)))
                elif request['cmd'] == 'step':
                    step = env.step(int(request['action']))
                    result = {**pack(step.red), 'reward': step.reward,
                              'terminated': step.terminated, 'truncated': step.truncated}
                elif request['cmd'] == 'metrics':
                    result = env.metrics()
                elif request['cmd'] == 'close':
                    break
                else:
                    raise ValueError('unknown Red bridge command')
            print(json.dumps(result, allow_nan=False), flush=True)
    finally:
        env.close()


if __name__ == '__main__': main()
