# Phase 4 — Paired Attacker/Defender Adaptation Design

**Design date:** 2026-11-15  
**Status:** Design proposal only; implementation requires separate approval.  
**Scope:** Reverse both agent roles in CyberWheel: a learning Red policy using the CyberWorld world-model pipeline versus a scripted, active Blue defender. This is limited to the isolated simulator; it does not specify real-world attack procedures or an operational attack policy.

## 1. Required outcome

This is not a relabeling of the original learner or a reward-sign flip:

- **Red attacker:** the policy optimized by the World Model and Actor-Critic, using only Red's own simulator-provided observation and legal-action mask.
- **Blue defender:** a fixed, non-learning scripted controller that chooses legal defensive responses from Blue's own observation and mask. Its version/configuration stays fixed across RQ1 and RQ2.
- **Shared episodes:** both roles act in the same CyberWheel episode and receive separate policy observations/reward channels.

CyberWheel remains the preferred simulator for comparability with the paper. No technical case for switching to CyberBattleSim is established here.

## 2. Current interfaces and feasibility

### The checked-in CyberWorld wrapper still uses the original roles

The source in this checkout hard-codes Blue as RL-enabled and Red as scripted. Its online driver collects a Blue vector/mask; its action vocabulary, transition arrays and reward target are defender-specific. See [env_factory.py](../src/sim/env_factory.py#L230-L310), [driver.py](../src/online/driver.py#L103-L165), and [sequences.py](../src/data/sequences.py#L122-L150).

The simulator is **not vendored** in this source checkout. The installed CyberWheel runtime inspected for this design is in the sibling workspace tree [CyberWheel checkout](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel). That runtime has a red-side `RLARTAgent`/`RedObservation` interface and `CyberwheelRL.step()` accepts both role actions. The environment executes **Blue first, then Red**, calculates both rewards, and returns both observations. Relevant runtime source: [CyberwheelRL](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/cyberwheel_envs/cyberwheel_rl.py#L60-L150), [RLARTAgent](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/red_agents/rl_red_agent.py#L25-L83), and [RedObservation](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/observation/red_observation.py#L1-L72). `RLARTAgent` is a simulator-facing adapter, not the CyberWorld World Model or a trained policy.

The target checkout has no-Torch scripted Blue policy helpers in [blue_policies.py](../src/sim/blue_policies.py#L24-L176). An active static control exists, but it does not respond to attacker observations. Its `BluePolicy.observe()` hook is not called by the existing offline trajectory collector; see [rollout.py](../src/sim/rollout.py#L100-L145). A responsive script is feasible, but a paired runner must explicitly supply Blue's allowed observation/mask.

### Timing and information boundaries

At each decision point, Red and Blue each use the latest observation available to that role. The simulator then executes Blue before Red. Blue therefore reacts on a later decision to previously observed attacker behavior, not to the Red action that executes next in the current call. Preserve and document this one-turn feedback timing.

The runtime wrapper uses `evaluation=True`, whose `info` contains simulator-side objects/history as well as scores. It must not be forwarded wholesale to either policy. Each agent receives only its own policy observation and legal mask; the complete environment/network, hidden history, and evaluator-only annotations remain on the harness side. See runtime [environment construction](../../../CyberWorld/CyberWorld-768Dnotzip/src/sim/env_factory.py#L285-L310) and [evaluation info](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/cyberwheel_envs/cyberwheel_rl.py#L120-L150).

## 3. Proposed paired architecture and transition contract

```mermaid
flowchart LR
    RESET[CyberWheel reset] --> OBS[Separate Red and Blue observations]
    OBS --> R[Red World Model actor<br/>Red observation + Red mask]
    OBS --> B[Fixed Blue script<br/>Blue observation + Blue mask]
    R -->|Red decision| ENV[One CyberWheel step<br/>Blue first, then Red]
    B -->|Blue decision| ENV
    ENV -->|Red next observation, reward,<br/>terminal status and filtered mask| BUF[Red replay]
    ENV -->|Blue next observation| B
    BUF --> WM[RSSM + prediction heads]
    WM --> AC[Imagined Actor-Critic update]
    AC --> R
```

This is a design diagram, not implemented code. Both policies choose from their own pre-step observations. After the joint step, the learner records the Red transition; Blue updates its fixed script state from Blue-visible history only.

Store the learner transition as $(o^R_t, a^R_t, r^R_{t+1}, o^R_{t+1}, terminated_{t+1}, truncated_{t+1})$. The RSSM conditioning action is the Red action that led to the current Red observation, following the existing previous-action convention. Keep true termination distinct from any externally imposed time-limit truncation. Log Blue actions/rewards for controlled evaluation, but do not feed them into Red's model unless Red's legitimate observation reveals that information.

CyberWheel's Gym reward may aggregate both sides. The Red learner must use the **separate native Red reward**, not the aggregate and not the negated Blue reward. Track simulator-defined task completion separately from per-step reward.

## 4. Learning Red design

### Observation and partial observability

- Use the red-side observation returned by the configured CyberWheel red interface. It is padded and based on Red's tracked/known information; it is not the Blue `[N,5]` tensor or a complete view of the network.
- Preserve unknown/padding distinctions with explicit validity masks. Do not treat unknown fields as known negatives.
- Do not feed `ARTAgent.history`, the full `Network`, unobserved host metadata, evaluator `info`, or hidden labels into the encoder/policy. Such records, if needed, remain isolated to the evaluation harness.
- The current `RLARTAgent.handle_network_change()` helper reads the full simulator network. Do not reuse it in a Red input path until synchronization has been reviewed for information leakage. The current paired wrapper has not established how Red's candidate set stays correct after Blue changes the environment while remaining partially observed.

### Action and legality

- Use the simulator's Red-side action bounds and current legal-action mask; Blue's fixed action vocabulary is not interchangeable.
- Preserve the simulator's stable action-index contract, verify each selection against the live mask, and record the action actually executed. The mask means “legal to attempt,” not “will succeed.”
- Candidate/action counts may vary with Red's observed state and network size. The precise Actor factorization/embedding is unresolved and must be designed/tested inside CyberWheel. This document deliberately does not enumerate attack actions or prescribe action sequences.

### Reward and prediction targets

The local `RunConfig` defaults the Red reward function to `reward_decoy_hits` ([env_factory.py](../src/sim/env_factory.py#L90-L110)). The function uses the Red agent's configured reward map and target eligibility, with its own failure handling and episode-phase weighting; it is not an attack-success metric. See the installed runtime's [red reward function](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel/cyberwheel/reward/red_reward_functions.py#L1-L40).

Freeze the chosen native Red reward configuration before any approved run. The reward head predicts the returned Red reward; the continuation head models actual episode termination. Replace the Blue state-bit target with Red's policy-visible observation contract. Report task success independently and never expose its evaluator label to the policy.

### What can be reused

| Component | Proposal | Caveat |
|---|---|---|
| RSSM prior/posterior and latent dynamics | Reuse as the initial World Model core | Feed Red action/observation with correct temporal alignment. |
| Replay sampling and optimizer mechanics | Reuse the mechanics | Define a new Red transition schema; current arrays/action vocabulary are Blue-specific. |
| Vector encoder | Candidate first representation | Adapt to Red padding/unknown semantics; use only Red-visible features. |
| Graph encoder | Defer pending a Red-visible graph contract | Existing `edges.json` is derived from the full network. Do not supply it to Red unless that topology is legitimately observable. |
| State/reward/continuation heads | Retain head pattern, redefine targets | Current targets and rewards are defender-specific. |
| Actor-Critic and imagination | Reuse as candidate training mechanics after interface/fidelity checks | Use Red mask/reward; imagined return is not evidence of in-simulator performance. |
| Action vocabulary and collection bridge | Replace/adapt | Current action and collector interfaces are Blue-oriented. |

Because the Blue script is held fixed across RQ1/RQ2, its effects are part of the task dynamics. Do not condition Red on the actual Blue action from evaluator logs unless that action is present in Red's allowed observation.

## 5. Scripted Blue defender design

### Requirements

- Non-learning, reproducible, resettable per episode, and versioned/configured.
- Uses only Blue's observation, its prior visible observations, and the Blue legal mask—not Red's internal history, the full network, evaluator `info`, or a hidden action log.
- Active and responsive: a predeclared rule maps visible evidence to legal defensive responses, with a bounded response budget and legal fallback.
- The same controller/configuration is used for all attacker comparisons and both RQ experiments unless defender variation is an explicit experimental factor.
- Log policy version, configuration, seed, chosen action, and legality outcome outside the learner input path.

### Candidate primary script (requires approval)

Reuse the existing `BluePolicy`/`RLBlueAgent` action-execution path, adding a sanitized observation call to a new scripted policy. Use `DeployThenStop` only as an active control/wiring reference; it does not respond to observed attacker behavior.

Candidate response rule: keep state of which Blue-visible alerts have already triggered a response; when a new visible alert appears, choose a legal defensive deception response if the fixed budget permits, otherwise use the configured legal fallback. Use deterministic tie-breaking and no environment access. Freeze the response budget/rule across attacker methods, seeds, and representations. Its exact parameters should be approved before implementation; this document contains no policy code.

## 6. RQ1, RQ2, and baseline controls

### RQ1 — scales

Use the existing 15/25/50/100 physical-host CyberWheel configurations, but rebuild Red-side observation/action metadata per size. The original decoy caps and episode recipes were designed around defender learning and should not be assumed appropriate without review. Keep Blue's behavior fixed with one documented, size-normalized configuration; do not tune it separately for a preferred Red method.

Compare World Model Red with a model-free Red baseline under the same observations, masks, native Red reward, scripted Blue controller, seeds, interaction budget, and held-out evaluation conditions. The paper's defender reward-crossing measure is not an attacker measure. Report task success rate, Red reward, sample efficiency, stability, runtime, and resource use separately.

### RQ2 — representations

Compare vector and graph inputs on the same network/scenario, with the same Red-observable fields, Blue script, seeds, and training budget. Do not supply the graph arm with hidden full-network adjacency. If a valid causal Red-visible edge representation cannot be defined, record that limitation rather than confounding graph representation with privileged information.

Keep network-size generalization separate from the vector-vs-graph comparison. A 15-host vector/graph comparison and a 100-host evaluation are distinct factors unless a factorial design is specified.

### Model-free baseline

The baseline must be a **Red** policy, not the original Blue PPO/GNN-PPO. Reuse a CyberWheel PPO implementation only if it can consume the same Red observation/mask/reward interface. Otherwise, a separate model-free Red adapter is required and its differences must be documented. Do not claim parity until both methods have matching environment, Blue script, data visibility, action legality, budgets, seeds, and evaluation.

## 7. Phase 5 validation gate — not run

After approval, the bounded joint-role smoke should verify:

1. Both role-specific observations exist after reset and remain separated.
2. Blue selects a legal action from Blue-only observation/mask and has no learner/optimizer.
3. Red receives only Red observation/mask and emits an action accepted by the live simulator mask.
4. A single `step()` executes both roles in Blue-then-Red order and returns separate rewards and next observations.
5. Red transitions preserve action/observation alignment and terminal/truncation distinctions.
6. Replay, RSSM loss, Red-observation prediction, imagined rollout, Actor-Critic update, checkpoint save/load all pass bounded checks.
7. Leakage tests reject simulator internals and evaluator-only metadata from both policies.
8. The Blue script remains unchanged during smoke; successful execution is not interpreted as evidence of learning.

No setup, simulation, training, or source-code change was performed for this design. No previous results/checkpoints were written.

## 8. Open decisions before implementation

1. Approve a specific active scripted Blue rule, its response budget, and the control policy.
2. Resolve how Red's observation/action candidates synchronize after Blue modifies the network without leaking unknown state.
3. Freeze the native Red reward map and simulator-defined held-out success metric.
4. Decide what, if any, graph edges are legitimately visible to Red.
5. Select a stable, mask-correct Red policy interface across network sizes.
6. Confirm approved per-size HPC budgets/resources before any expensive experiment.

## Conclusion and approval boundary

The source supports the required roles in principle: an RL-capable Red-side interface and scripted Blue policy helpers exist in the installed CyberWheel runtime. The CyberWorld wrapper in this checkout still implements Blue-learning/Red-scripted, so its environment bridge, observation/action/reward contract, and replay need role-specific changes before the required setup exists. The key risks are mask/observation synchronization, evaluation-info leakage, one-turn Blue response timing, and no validated Red-visible graph schema.

**This is Phase 4 design only. It does not implement a policy, modify code, run CyberWheel, or train either agent. Wait for approval before Phase 5.**

## References

- [Phase 3 audit](03_scalability_representation_audit.md)
- [CyberWorld model](../src/models/worldmodel.py)
- [CyberWorld driver](../src/online/driver.py)
- [CyberWorld scripted Blue helpers](../src/sim/blue_policies.py)
- [Installed CyberWheel runtime checkout](../../../CyberWorld/CyberWorld-768Dnotzip/cyberwheel)
- [CyberWorld paper](https://arxiv.org/abs/2609.31893)
