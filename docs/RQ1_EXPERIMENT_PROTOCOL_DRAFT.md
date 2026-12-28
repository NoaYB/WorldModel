# RQ1 experiment protocol draft

## Research question

In the 15-host CyberWheel scenario with the fixed scripted Blue decoy defender, how do a Red world-model policy and Red GNN-PPO compare in observed privilege escalation rate and training interaction efficiency?

## Shared environment contract

- Network config is `15-host-network.yaml`. Red targets are configured as `servers`.
- Blue uses `new-alert-decoy-v1`, with at most three deployment selections per episode.
- Both Red arms receive only the native Red observation and current legal-action mask. The simulator has 100 observation host slots and 1,200 action IDs in the current configuration.
- The primary episode outcome is the first observed `escalated` flag in the active `RLARTAgent.observation.obs` state. The tracker records the first step and host names. Server impact remains a separate historical proxy.
- The evaluation bridge returns outcome metrics only after an episode ends. Outcome metadata does not enter replay or action selection.

## Training reward candidate

`first_escalation` yields 1 on the first step of an episode where any host becomes escalated, and 0 on all other steps. This is implemented as an optional bridge reward mode. The native `reward_decoy_hits` remains available for historical runs. The candidate reward is sparse and may require substantially longer exploration or another justified training design. It is not a claim of learned performance.

## Current verification

- A fixed-seed 50-step simulator integration test observed escalation first at step 38. In `first_escalation` mode, reward was exactly 1 at step 38 and 0 elsewhere.
- A one-episode, four-step Red GNN-PPO pilot completed using `first_escalation`. It had no escalation event and thus no positive reward.

## Decisions before confirmatory runs

Set the episode horizon, eligible hosts, training interaction budgets, independent training seeds, evaluation seeds, practical effect margin, and compute budget. Review the current GNN ring over observation slots, which is an architectural prior and does not encode the simulator's hidden topology. Complete and validate Red world-model actor training before using it as a comparison arm.
