# `seq_len` — what it is, what it is not, and what it costs

Two numbers get confused constantly. They are unrelated.

```
                        PREDICTION HORIZON = 1   (always, in training)
                        ─────────────────────────────────────────────
                        at every step the model predicts THAT step's
                        observation.  never 16 steps ahead.

                        seq_len = BPTT WINDOW
                        ─────────────────────────────────────────────
                        how many consecutive steps ONE training
                        example spans, so the recurrence has
                        something to accumulate.
```

## One training example, `seq_len = 4`

```
   t=0            t=1            t=2            t=3
    │              │              │              │
  obs₀           obs₁           obs₂           obs₃          <- encoder runs
    │              │              │              │              ONCE PER STEP
    ▼              ▼              ▼              ▼              (4 VLM calls)
 ┌──────┐      ┌──────┐       ┌──────┐       ┌──────┐
 │ enc  │      │ enc  │       │ enc  │       │ enc  │
 └──┬───┘      └──┬───┘       └──┬───┘       └──┬───┘
    │             │              │              │
    ▼    a₀       ▼    a₁        ▼    a₂        ▼
   h₀ ────────▶  h₁ ────────▶   h₂ ────────▶   h₃            <- recurrence
    │             │              │              │               carries state
    ▼             ▼              ▼              ▼
   ô₀            ô₁             ô₂             ô₃            <- each predicts
                                                                ONE step ahead

 └──────────────── one Dataset item ────────────────┘
```

`seq_len = 1` collapses this to a single column: `h₀` is always the initial zero
state, so `h_t = f(h_{t-1}, z_{t-1}, a_{t-1})` never sees a non-trivial
`h_{t-1}`. The RSSM becomes feedforward — a **Markov world model**. That is still
*rollable* (predict → feed back → predict), but it cannot represent anything
absent from `o_t`: dwell time, killchain stage, how long red has occupied a host.

## Why it dominates cost with a large encoder

```
   one batch  =  batch_size  ×  seq_len   encoder calls
                     32      ×    16      =  512 sequences
```

```
   batch_size 32  ┌────┬────┬────┬────┬────┬────┬────┬────┐
                  │ w1 │ w2 │ w3 │ .. │ .. │ .. │ .. │w32 │   32 windows
                  └────┴────┴────┴────┴────┴────┴────┴────┘
                    ↓
   each window   ┌──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┐
   seq_len 16    │t0│t1│t2│t3│t4│t5│t6│t7│t8│t9│..│..│..│..│..│15│
                 └──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┘
                    ↓
   32 × 16 = 512 sequences × ~300 tokens = 153,600 tokens PER BATCH
```

**This multiplier is free with a small encoder and brutal with a large one.**
The vector arm runs the identical 512 sequences through a 200k-param MLP and
does not notice. The VLM arm runs them through 4B params and takes 8 s/batch.

## Measured cost, Qwen3-VL-4B, one A100

`~300 tokens/step, 6282 train windows, 2N FLOPs/token, ~150 TFLOPS realised`

```
 seq_len   seq/batch    tok/epoch    min/epoch
 ───────   ─────────    ─────────    ─────────
    1          32          1.9 M        1.7      Markov: no recurrence
    2          64          3.8 M        3.3      minimum for recurrence
    4         128          7.5 M        6.7
    8         256         15.1 M       13.4
   16         512         30.1 M       26.8      current
   64        2048        120 M        107        DreamerV3's batch_length
```

Cost is **linear in `seq_len`**. Batch size does *not* appear: every window is
encoded once per epoch regardless of how they are grouped, so `batch_size` moves
peak memory and nothing else.

## The levers that actually change tokens/epoch

```
  reduce seq_len              linear        16 -> 4  = 4x
  smaller encoder (2B vs 4B)  linear                 = 2x
  shorter rendered text       linear in tokens
  more GPUs (data parallel)   linear in devices
  encode once, not per epoch  20x           <- the frozen VLM recomputes an
                                               identical answer every epoch;
                                               only caching removes this
  ─────────────────────────────────────────────────────────────────
  smaller batch_size          NO EFFECT     <- moves memory, not work
```

## What is not yet known

Whether `seq_len 16` is *needed*. The evidence originally cited for long windows
(`P(impacted | k consecutive alerts)` jumping at k=3; AUC 0.707 → 0.864 over
W=1→32) was measured on the **hidden** channel — Phase 0's target — not on the
observation this model predicts. Three of the four predicted bits look close to
one-step determined:

```
  history         monotone ratchet:  next = current OR activity
  present         driven by blue's own action (an input)
  is_decoy        driven by blue's own action (an input)
  activity        THE ALERT BATON -- the only genuinely uncertain bit
```

So the open question is narrow: does predicting the baton's next hop need
history, or do *current position + visited set + topology* suffice?

**This is cheap to settle on the vector arm, where the encoder is free.** Run
`seq_len` 1 / 4 / 16 and compare on G3 (10-step imagined rollout, not one-step
accuracy). The Markov arm is the control that says whether recurrence earns its
cost. If it matches, the VLM arm gets 16x cheaper for nothing.
