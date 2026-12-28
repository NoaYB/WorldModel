# `src/online/` — the concurrent (DreamerV3-style) arm

This package trains the world model, the actor-critic, **and** collects
environment data at the same time, from a replay buffer that grows as the policy
improves. That is what DreamerV3 does; the offline pipeline in `wm.sh` does not.

## Which arm is authoritative?

**Both, for different claims.** They are not versions of each other.

| arm | driver | data | claim it supports |
|---|---|---|---|
| **offline** | `wm.sh train` / `ac` | 100,750 transitions, collected once by *scripted* policies, fixed | a defender learned with **zero** environment interaction |
| **online** (this package) | `wm.sh dreamer` | grows; the policy collects its own | adaptation — how fast a defender recovers against a new attacker |

The offline arm is the baseline and **must keep reproducing its current numbers**.
If a change here moves `wm.sh train` or `wm.sh ac`, the change is wrong.

## Running it

### Prerequisites

The loop warm-starts from the offline arm, so these must exist first:

| artifact | produced by |
|---|---|
| `<ckpt_dir>/phase1/<run>.pt` | `bash scripts/wm.sh train -c <run>` |
| `<ckpt_dir>/phase1/<run>_actorcritic.pt` | `bash scripts/wm.sh ac -c <run>` |
| `<data_dir>/phase1/arrays.npz` + `meta.json` | `bash scripts/wm.sh frames` |

Without the actor checkpoint the loop still runs but logs
`collecting with an UNTRAINED actor` and its first episodes will be garbage —
under this reward an untrained policy spams deploys into the −5000 cap and
poisons the buffer. Check for that warning in the first three lines of output.

### Step 0 — smoke (always first, ~1 minute)

```bash
bash scripts/dreamer.sh smoke -c base
```

Two iterations, `train_ratio=0`, no behaviour steps: it collects and appends but
takes no gradient. It proves the pipe, the warm-start and the buffer append work
before any compute is committed. Expect:

```
seeded 5795 episodes, 100750 transitions, 7 actions
warm-started the world model from base.pt
warm-started the actor/critic from base_actorcritic.pt
it    0  return    3180.0  buffer  5796 eps
it    1  return     878.0  buffer  5797 eps
```

Returns should sit in the offline actor's per-episode range (roughly 300–3,200
on `sd_perfect_random`). Five-figure negatives mean the actor did not warm-start.

### Step 1 — the loop in-distribution (the CONTROL — do not skip)

```bash
bash scripts/dreamer.sh run -c base --iterations 200
```

This runs against `sd_perfect_random`, the attacker everything was trained on.
It looks like a sanity check and it is not: **it is the control that makes the
BFS result interpretable.**

Suppose Step 2 shows BFS return climbing past 1,013. Two explanations fit:

1. the loop taught the policy something new about BFS — adaptation;
2. the loop overwrote what the policy knew, and BFS improved because
   ServerDowntime got worse — catastrophic forgetting.

Those are opposite conclusions and BFS numbers alone cannot separate them. Only
running the loop in-distribution, and watching whether it *holds*, can.

**The bars here** (measured, 30 episodes, same seeds):

| policy | return on ServerDowntime |
|---|---:|
| offline world-model actor | **1,643** |
| deploy-then-stop | 1,210 |
| Cyberwheel PPO | 798 |
| do nothing | 0 |

**How to read it**

| outcome | meaning |
|---|---|
| return holds around 1,643 or rises | the loop is safe; a Step-2 gain is real adaptation |
| return drifts down while `g3` holds | behaviour learning is degrading — try a lower `--train-ratio` |
| return AND `g3` both fall | the world model is being dragged off-distribution by its own data. This is the failure mode the offline arm cannot exhibit and the main reason this arm exists — **record it, do not tune it away** |
| `decoy_limit_exceeded` climbs from 0 | the policy is degenerating toward the −5000 cliff; the clearest early signal |
| `ac_return` rises while `return` falls | the actor is optimising a reward head that no longer matches reality. This exact divergence appeared offline (imagined 7,419 vs measured 1,643) |

**Sweep `--train-ratio` here, not on BFS.** It is DreamerV3's replay ratio and
the one knob that decides whether the loop is stable. Finding a ratio that holds
1,643 costs a few runs in-distribution; discovering instability on BFS wastes
the experiment, because you cannot tell instability from failure to adapt.

Keep this run's `dreamer.json`. Step 2 is reported *against* it.

### Step 2 — the actual experiment: adaptation to an unseen attacker

```bash
bash scripts/dreamer.sh bfs -c base --iterations 200
```

`bfssd_perfect_late` is BFSServerDowntime — a traversal order no offline
checkpoint ever trained on. The measured baselines there:

| policy | return on BFS |
|---|---:|
| deploy-then-stop *(strategy-agnostic control)* | **1,013** |
| offline world-model actor | 766 |
| Cyberwheel PPO | 324 |
| do nothing | 0 |

**The question is how many collected episodes it takes to cross 1,013.** The
offline arm cannot cross it at all — it has no mechanism to collect BFS data.

### Reading the output

`results/<run>/dreamer.json` gets one row per iteration:

```json
{"iteration": 12, "return": 1180.0, "episodes": 5807, "collected": 12,
 "steps": 50, "decoy_limit_exceeded": 0,
 "wm_total": 1.83, "wm_grad_norm": 4.1, "ac_return": 812.4, "ac_entropy": 1.31,
 "g3": 0.8471, "g3_gate": "pass"}
```

- `return` — measured in the real env, the only number that settles anything
- `ac_return` — IMAGINED; the model scoring its own policy, never evidence
- `g3` — imagination quality, re-measured every `--eval-every`. **Watch it fall.**
  In a concurrent loop G3 moves as the policy drags the data distribution, and a
  drop is the early warning that behaviour learning is optimising against a
  fantasy. `g3_gate: FAIL` means it crossed below 0.20.
- `decoy_limit_exceeded` — cliff hits; a rising count means the policy is
  degenerating

### Knobs

| flag | default | what it does |
|---|---|---|
| `--train-ratio` | 8 | gradient steps per collected episode (DreamerV3's replay ratio) |
| `--iterations` | 200 | episodes collected |
| `--eval-every` | 25 | iterations between G3 re-measurement and checkpointing |
| `--capacity` | unbounded | max episodes retained; set it to force forgetting of old scripted data |
| `--no-behaviour` | off | world-model steps only |
| `--from-scratch` | off | ignore the offline checkpoints |
| `--run-id` | `*sd_perfect_random` | which sweep arm the env child runs |

### If it hangs

The child writes protocol on stdout and logs on stderr. A hang almost always
means something printed to stdout on the cyberwheel side. Check with
`pgrep -af entrypoints.env_server`; the driver kills the child in a `finally`,
so a surviving process means the driver itself died first.

## Why this duplicates code instead of reusing it

Every file here mirrors one in the offline path. The originals were not
refactored, because refactoring them risks the baseline. For each mirror, the
specific reason reuse was impossible:

| offline (untouched) | mirror here | why |
|---|---|---|
| `training/wm_trainer.py::fit` | `wm_step.py` | builds `AdamW` **and `OneCycleLR(total_steps=…)`** inside itself (`:99-103`) — fixed-length semantics. It also resets `TrainState`, so epoch 0 of every call overwrites the checkpoint regardless of quality (`:157-164`). |
| `training/ac_trainer.py::fit_actor_critic` | `behaviour_step.py` | constructs Actor/Critic internally (`:85-87`), and calls `requires_grad_(False)` on **every** world-model parameter permanently (`:80-82`). In one process that stops the world model training forever. |
| `entrypoints/render_frames.py` | `replay.py` | re-adapts all 5,795 episodes (1.5 GB of JSONL) per call (`:66`) and writes `arrays.npz` wholesale with no append. `--runs new_run` *overwrites* the file with only that run. |
| `sim/rollout.py` | `sim/env_server.py` | cannot drive a learned policy — never calls `policy.observe()` (`:136-141`). `TrajectoryWriter` opens `"w"` (`io.py:96`), so a run_id cannot be appended to. |
| `eval/policy_server.py` | `sim/env_server.py` | same protocol, opposite direction. |

## What is shared, and must never be forked

The **objectives**. Both arms call the same functions:

`WorldModel.loss(batch)` · `WorldModel.observe(...)` · `RSSM.img_step(...)` ·
`actor_critic_loss(...)` · `build_worldmodel(...)` · `episode_arrays(...)` ·
`collate_windows(...)`

Only the *drivers* differ — who owns the optimiser, when a step happens, where
the data comes from. If the two arms ever disagree on a loss, a KL weight, or a
λ-return, that is a bug, not a design choice. Nothing in `models/` is imported
from here in a modified form.

## Two traps that corrupt a run silently

**1. The action vocabulary is FROZEN.** `data/sequences.build_action_vocab`
returns `tuple(sorted(keys))` over the union of whatever episodes it is handed.
Append an episode containing an action id not previously seen and **every index
shifts**, silently invalidating the world model's action embedding and the
actor's output head. `replay.py` reads the vocab from `meta.json` once and
**raises** on an unseen key; it never extends and never recomputes.

**2. Never call `requires_grad_(False)` on the world model.** Correct in
`ac_trainer`, where behaviour learning is a separate process. Fatal here: the
same model object must keep training. `behaviour_step.py` wraps imagination in
`torch.no_grad()` per rollout instead, leaving parameters trainable.

## The process boundary

CLAUDE.md: no single process loads two component stacks. Cyberwheel pins torch
2.2.1; `models/blocks.py` needs `nn.RMSNorm` from 2.4.

```
.venvs/modeling                        .venvs/cyberwheel
  online/driver.py        spawn          sim/env_server.py
    replay buffer        -------->         CyberwheelRL env
    world model          {"cmd":"step",    adapter -> [N,5]
    actor + critic        "action":j}      legal mask
    optimisers           <--------
                          {"vector":…, "reward":…, "done":…}
```

Newline-delimited JSON over stdin/stdout. **stdout is protocol-only on both
sides**; all logging goes to stderr. One stray `print` deadlocks the run.

`action` crosses as a **vocabulary index**. The env side owns the vocab→env-id
map and the mask, because only it can see `env.blue_action_mask`.

## One correctness difference from `policy_eval`

`env_server` gives the model **s_t**, the state the environment is in right now.
`eval/policy_eval.py::WorldModelPolicy.observe` gives it **s_{t-1}** — it adapts
the completed prefix, whose last `.state` is one step behind. Training pairs
`vector[t] = s_t` with `action[t] = a_{t-1}`, so this arm matches training and
the offline G5 harness does not. See OBSERVATION ALIGNMENT in
`sim/env_server.py`. Not fixed there, per the mirror rule.
