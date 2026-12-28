# Red World Model — bounded 15-host Vector prototype

Use the isolated feature worktree, not the original source/runtime directories.
The fixed scripted Blue rule and Red information/reward contract were approved
by the user. No new environment or package installation is required.

## Run the integration smoke

From `/home/noayo/noa_t/phase5_isolated/CyberWorld-red-wm-feature`:

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' PYTHONPATH=src \
  /home/noayo/noa_t/CyberWorld/CyberWorld-768Dnotzip/.venvs/modeling/bin/python \
  -B -m red_world_model.smoke --integration-smoke --steps 12
```

A unique directory under `outputs/red_world_model/` contains `report.json`,
`simulator.log`, `checkpoint.pt`, `replay.npz`, and
`loaded_policy_replay.npz`. Existing files are never overwritten. The simulator
subprocess uses the existing CyberWheel Python 3.10 environment; the model uses
the existing Python 3.12 modeling environment. The process boundary carries only
Red observation/mask and native reward/termination flags. Evaluator success and
Blue trace travel only on a separate metrics command, outside model data.

The smoke runs two prefill episodes, two episodes with the updated Red actor,
and one episode after checkpoint load. It executes three WM and three imagined
AC updates on CPU. Blue responds to first-seen alert slots, at most three times
per episode, with lowest legal deployment ID and legal no-op fallback. Native
Red reward is `reward_decoy_hits`, with `valid_targets=servers`. Evaluator success
means a successful impact on at least one real non-decoy server.

## Scope and limits

This is integration evidence, not a trained or effective attacker. Predictive
fidelity/G3 has not been established. Imagination is deliberately **one prior
step from a real posterior**, so its action is checked against an exact observed
native mask. Multi-step imagination and guesses about future masks are not
implemented. A normal AC-training call is rejected; the smoke explicitly enables
integration-only updates. The objective and small architecture are prototype
settings, not tuned research hyperparameters.

The actual initial network has 15 hosts. Native capacity is 100 padded host
slots: 701 observation values and 1200 action slots. Type is masked unknown until
`discovered`, padding is separately masked, and no full-network graph is given
to Red. Native masks are structural: an accepted action may still fail simulator
preconditions and receive the native unsuccessful-action penalty. Unknown
candidates appear only through native Red discovery. Blue removes no hosts in
this approved rule; general host-removal synchronization is not validated.

Checkpoint load restores parameters, optimizer states, counters and RNG states.
It starts a fresh policy episode; it does not restore simulator state mid-episode
or promise bit-identical full-run continuation. Replay is saved separately.
Graph encoders, 25/50/100-host runs, model-free Red baseline and long experiments
are deferred. No expensive GPU job or original runtime modification is needed
for this smoke.

See `PHASE5_PROGRESS.md` for milestone commands, failures, results and artifacts.
