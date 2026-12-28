"""JSON-lines bridge between existing Python 3.12 learner and 3.10 simulator."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from sim.paired_roles import RoleView
from red_world_model.data import encode_red, RedTransition

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SIM_PYTHON = ROOT.parent.parent / 'CyberWorld/CyberWorld-768Dnotzip/.venvs/cyberwheel/bin/python'


class SimulatorClient:
    def __init__(self, steps=12, python=DEFAULT_SIM_PYTHON, reward_mode='native',
                 semantic_actions=False):
        if reward_mode not in ('native', 'first_escalation'):
            raise ValueError('unsupported Red reward mode')
        self.stderr = tempfile.TemporaryFile(mode='w+t')
        self.semantic_actions = bool(semantic_actions)
        env = dict(os.environ, PYTHONPATH=str(ROOT/'src'), PYTHONDONTWRITEBYTECODE='1')
        self.process = subprocess.Popen([str(python), '-B', '-m', 'red_world_model.environment',
                    '--steps', str(steps), '--reward-mode', reward_mode], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=self.stderr, text=True, env=env, cwd=ROOT)

    def request(self, cmd, **kwargs):
        self.process.stdin.write(json.dumps({'cmd': cmd, **kwargs})+'\n')
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            self.stderr.seek(0)
            raise RuntimeError('simulator bridge stopped: '+self.stderr.read()[-6000:])
        return json.loads(line)

    def frame(self, message):
        return encode_red(RoleView(np.array(message['observation']),
                                    np.array(message['legal_action_mask'])),
                          semantic_actions=self.semantic_actions)

    def reset(self, seed=20261116):
        return self.frame(self.request('reset', seed=seed))

    def step(self, before, action):
        result = self.request('step', action=int(action))
        return RedTransition(before, int(action), result['reward'], self.frame(result),
                             result['terminated'], result['truncated'])

    def collect(self, policy, seed=20261116):
        frame = self.reset(seed)
        transitions = []
        while True:
            transition = self.step(frame, policy(frame))
            transitions.append(transition)
            frame = transition.after
            if transition.terminated or transition.truncated:
                return transitions

    def close(self):
        try:
            if self.process.poll() is None:
                self.process.stdin.write('{"cmd":"close"}\n')
                self.process.stdin.flush()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.terminate()
                    self.process.wait(timeout=5)
        finally:
            self.process.stdin.close()
            self.process.stdout.close()
            self.stderr.close()

    def __enter__(self): return self
    def __exit__(self, *args): self.close()
