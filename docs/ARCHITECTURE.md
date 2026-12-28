# CyberWorld — Architecture

**Goal:** a world model of cyber telemetry dynamics, VLM-fronted, that reads a rendered
IMAGE and/or NATURAL-LANGUAGE view of each timestep.

**Status:** Phase 0 (learnability gate) passed. The world model is **not built**.

---

## 1. THE OBSERVATION — what the model may actually see

This is the section everything else depends on. Cyberwheel is a **POMDP** from the blue
(defender) side.

**Blue observes, per host:**

| field | channel | dynamic? |
| --- | --- | --- |
| `alert_now` | observed | yes — cleared every step |
| `alert_ever` | observed | yes — sticky within episode |
| `present` | structural | yes — decoys appear/disappear |
| `is_decoy` | structural | yes — blue's own action |
| `isolated` | structural | yes (unused by current blue policy) |
| `os`, `host_type`, `subnet` | structural | **no** — fixed at build |

plus one global: `num_decoys_deployed`.

**So blue's observation is 5 dynamic fields per host + 1 global.** That is the entire sensory
stream. At most **one alert bit flips per step**, and it is keyed to the host red acted
*from*, not the victim.

**Blue does NOT observe** (these live in `red_agent.history`, the simulator's internals):

- `known`, `sweeped`, `scanned`, `discovered`, `escalated`, `impacted`, `on_host`,
  `killchain_step`, `known_type` — 9 fields of attacker progress.

> **These 9 are the HIDDEN state, not the observation.** Phase 0 predicts them from the
> observation. That is **state estimation**, not world modelling. A world model in the
> DreamerV3 / Motus sense predicts the **next observation**.

---

## 2. Three views of the same timestep

All keyed to `(episode_id, t)`. Same information, three encodings:

- **STRUCT** — `data/trajectories/{run}/ep*.jsonl`; per-host dict of the 17 fields.
- **TEXT** — `data/text/{run}/ep*_t*.txt`; NL telemetry document. Median **412 tokens**,
  max 675. Trident-Fig.10-inspired, full-state (not differential).
- **IMAGE** — `data/frames/{run}/ep*_t*.png`; deterministic network render.
  Fill = decoy/idle, outline = alert state, dashed = isolated.

Channel gating is enforced on both renderings: with `input_channels = [observed, structural]`
the attacker's position and progress are **absent** from text and image alike.

**See it:** `notebooks/01_renderer_walkthrough.ipynb` renders blue's view and the oracle view
side by side and shows the guard rejecting the oracle text.
`notebooks/02_killchain_incident.ipynb` walks a 15-step intrusion frame by frame.

---

## 3. What to predict — the open question

| option | target | closed? | status |
| --- | --- | --- | --- |
| **A. hidden state** (Phase 0) | 9 `true` fields | ❌ output ≠ input | **done**, 71.04% |
| **B. observation** | 5 dynamic observed+structural fields | ✅ | not built |
| **C. rendered text** | next telemetry document | ✅ | not built |
| **D. rendered frame** | next PNG | ✅ | not built |

- **A is not a world model.** Its output variables differ from its input variables, so it
  cannot consume its own prediction and cannot be rolled forward.
- **B, C, D are closed** — output is the same kind of object as input, so they can be
  iterated, which is what makes multi-step imagination possible.
- **D is the project's premise** (`CLAUDE.md`: the image channel is *"first-class"*), and it
  is the direct analogue of Motus's video expert predicting future frames.

---

## 4. Current pipeline

| stage | script | venv | output |
| --- | --- | --- | --- |
| env ×2 | `env_setup_*.sh` | — | `.venvs/{cyberwheel,modeling}` |
| smoke | `00_smoke_cyberwheel.sh` | cyberwheel | API invariants |
| rollout | `01_generate_trajectories.sh` | cyberwheel | 8,250 transitions, 345 episodes |
| render | `02_render_image_text.sh` | cyberwheel | 8,250 text · **600 frames (7.3%)** |
| vlm encode | `02b_encode_vlm.sh` | modeling | Qwen3-VL cache — **text only** |
| baselines | `03_baselines.sh` | modeling | gate bar **14.41%** |
| train | `04_train_predictor.sh` | modeling | decoder + legacy arms |
| verdict | `05_evaluate.sh` | modeling | `RESULTS.md` |
| **G5 policy** | `wm.sh g5` | cyberwheel **+ modeling child** | `results/<run>/g5.json` |

**Venv rule:** no process loads two component stacks. `sim/` imports Cyberwheel, `model*/`
imports torch, neither imports the other. Only files cross — JSONL / npz / PNG / txt. No pickle.

### The one live boundary: G5

Every stage above is OFFLINE — a stage writes files, the next stage reads them. G5 is not: the
policy's action changes the next observation, so the model and the simulator have to talk *during*
an episode. It is the case CLAUDE.md set aside as "later in-the-loop planning".

The rule still holds, because it is two processes:

```
.venvs/cyberwheel                       .venvs/modeling
  eval/policy_eval.py      spawn          eval/policy_server.py
    CyberwheelRL env      -------->         WorldModel + Actor
    adapter -> [N,5]     {"cmd":"act",      RSSM posterior state
    action mask           "vector":[[..]],
    vocab -> env id       "prev_action":j}
    PPO (cyberwheel's    <--------
     own RLPolicy)         {"probs":[...]}
```

Newline-delimited JSON over stdin/stdout. No shared objects, no pickle, no cross-component import,
each process loading exactly one stack. The env side owns every environment concern (mask, vocab →
action id, adapter replay); the model side is pure inference.

**This was first built the wrong way and the rule caught it.** Importing the world model into the
cyberwheel process raised `AttributeError: module 'torch.nn' has no attribute 'RMSNorm'` —
cyberwheel pins torch 2.2.1, `models/blocks.py` needs ≥ 2.4. The argument that "torch is already a
cyberwheel dependency, so the intent is satisfied" ignored that the PINNED VERSIONS are the
conflict. That is why the rule is absolute rather than a guideline.

Two consequences worth recording: the checkpoint is now read by the same torch that wrote it, and
the child is seeded per episode (`{"cmd":"reset","seed":N}`) because `RSSM.obs_step` samples the
posterior — unseeded, the same checkpoint on the same env seeds scored 590, 757 and 790.

---

## 5. Phase 0 result

Predicting the 9 hidden fields from blue's observation:

| | changed-field acc |
| --- | --- |
| baseline bar (`marginal`) | 14.41% |
| numeric | 47.06% |
| text (from scratch) | 68.63% |
| **VLM (frozen Qwen3-VL, text-only)** | **71.04%** |
| oracle ceiling | 97.71% |

- Whole-state exact match only **5.15%** — independent per-field heads cannot make fields
  mutually consistent.
- VLM's advantage is almost entirely `on_host` (89.4% vs 58.0%); on `impacted`/`escalated`
  the from-scratch text arm is **better**.
- `inactive_control` (red does nothing) reports **0.0%** changed — confirms the metric tracks
  real attacker activity, not extraction noise.

---

## 6. Known gaps

**Blocking a world model**

- No closure — see §3.
- No recurrence. DreamerV3's `h_t = f(h_{t-1}, z_{t-1}, a_{t-1})` has no counterpart here;
  every transition is encoded independently.
- No dynamics predictor `p(ẑ_t | h_t)`, no reward head, no continue head.
- Never rolled forward; no compounding-error curve.

**Data / representation**

- **VLM has never seen an image** — `vlm_encode.py` encodes text only.
- Only **600 of 8,250 frames** rendered (`FRAMES=capped`).
- Frames are **not fixed-size** (`bbox_inches="tight"` → 4 distinct heights).
- Frames leak the future: absent-host ghost markers pre-draw next step's decoy; layout
  geometry is computed from the episode-wide host union.
- State drops rich Cyberwheel fields: `command_history` (actual ART commands), `services`,
  `vulnerabilities`, `is_leader`, subnet-level state, topology edges.
- `discovered` and `known_type` appear redundant (identical change counts and accuracies).

**Method**

- Train/test share the same red strategies — no test of generalization to unseen attackers
  (`data.split_by: run` exists but has never been run).
- `change_weight = 5.0` never swept.

---

## 7. Ground truth about Cyberwheel (verified, `path:line`)

- `Host.is_compromised` is **dead state** — written `False` only; setter called nowhere
  outside `legacy/`. The evolving state is `red_agent.history` → `KnownHostInfo`.
- Blue's raw observation is `Box(-1, max_decoys+2, (201,))` = N instantaneous alert bits +
  N sticky + decoy count, zero-padded (`observation/blue_observation.py:23-61`).
- Alert bits key on `alert.src_host` — where red acted **from** (`blue_observation.py:48`).
- `detector_config` takes a **handler DAG**, not a probability table; no stock DAG wires a
  `ProbabilityDetector`, so noisy detection is synthesized at runtime.
- Red strategies crash when their target pool empties — `HybridSetList.get_random` is a bare
  `random.choice` with no empty guard. Treated as episode termination.
- `InactiveRedAgent.reset()` signature mismatches its caller; patched at runtime.
- `cyberwheel.utils` must be imported **before** `cyberwheel.network` — latent circular import.
- `pyproject.toml` under-declares six core imports; `requirements.txt` is stale.

---

## 8. Guards (things that would silently invalidate results)

- `assert_no_leak` — nothing from `next_state` in the model's input (**temporal**).
- `assert_observability` — no `true`-channel phrase when `true` is not an input channel
  (**epistemic**). Both run on every transition at render time.
- `forward()` raises without targets; evaluation must call `generate()` (free-running).
- Selection is on validation **changed-field accuracy**, never loss — they disagreed by 7.6
  points in the Phase-0 run.
- Split is by **episode**, never by step.
- Oracle runs are stamped `"oracle": true` and excluded from passing the gate.
