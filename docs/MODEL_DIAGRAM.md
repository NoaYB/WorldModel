# The Phase-1 world model, as built

Dimensions are the current `src/configs/worldmodel.yaml` defaults.
Everything below lives in `src/models/`.

```
                        ONE TIMESTEP t   (of a seq_len window)
 ===========================================================================

  OBSERVATION (defender-visible only -- obs/ir.py::Observation)
  +---------------------------------------------------------------------+
  |  values [N=30, F=5]   present . is_decoy . isolated .                |
  |                       alert_now(ACTIVITY) . alert_ever(HISTORY)      |
  |  event  (kind, src, detected)      <- NO dst, NO technique  (L1/L2)  |
  |  action (defender only)            <- NO red action         (L7)     |
  +---------------------------------------------------------------------+
        |                        |                         |
        | vector                 | vlm                     | frame_conv
        v                        v                         v
 +--------------+      +------------------+      +------------------+
 | NodeTokenEnc |      |   VLMEncoder     |      | ConvPatchEncoder |
 | MLP(5->256)  |      | +--------------+ |      |  4x stride-2     |
 |  + node_id   |      | | Qwen3-VL 4B  | |      |  conv -> patches |
 |   embedding  |      | |   FROZEN     | |      |  + pos embed     |
 |              |      | |   no_grad    | |      |                  |
 |              |      | +------+-------+ |      |                  |
 |              |      | hidden_states[-1]|      |                  |
 |              |      |  ALL tokens kept |      |                  |
 |              |      |        v         |      |                  |
 |              |      |   mlp3x_silu     |      |                  |
 |              |      |  adapter 2560→256|      |                  |
 +------+-------+      +--------+---------+      +--------+---------+
        |                       |                         |
   [B, 30, 256]           [B, L~300, 256]            [B, 192, 256]
   one token per node     one token per text         one token per
                          token                      image patch
        +-----------------------+-------------------------+
                                v
                 +------------------------------+
                 |      CrossModalFusion        |
                 |  1. self-attn per stream     |  Block x fusion_depth
                 |  2. cross-attn: each stream  |  CrossBlock
                 |     queries the others       |  (only if >1 modality)
                 |  3. AttentionPool: a LEARNED |  never mean/max --
                 |     query selects            |  mean pooling destroys
                 +--------------+---------------+  the one-hot pointer
                                v
                          embed [B, 256]
 ===========================================================================
                          RSSM   (models/rssm.py)

    a_{t-1} [B, A=3] --+
                       |
   z_{t-1} [B,32,32] --+--> Linear+LN+SiLU --> +---------+
                                               | GRUCell |--> h_t [B, 512]
                      h_{t-1} [B,512] -------->+---------+       (deter)
                                                                    |
                           +----------------------------------------+
                           v                                        v
                  +-----------------+                  +--------------------+
                  | PRIOR  p(z^|h)  |                  | POSTERIOR q(z|h,x) |
                  | h -> logits     |                  | [h, embed]->logits |
                  | NO OBSERVATION  |                  | uses the encoder   |
                  +--------+--------+                  +---------+----------+
                           |       unimix 1%, straight-through   |
                           v                                     v
                      z^_t [32,32]                           z_t [32,32]
                           |                                     |
                           +-------- KL (free bits 1 nat) -------+
                                beta_dyn 0.5 . beta_rep 0.1

                    feat = [h || z.flatten()]  ->  [B, 1536]
 ===========================================================================
                   HEADS   (models/heads.py) -- all read feat only

   feat --+--> StateHead      + node_id(64) per node --> [B, 30, 4] logits
          |      availability . defender_asset . activity . history
          |      (the same 4 bits render/graph.decode returns) <- SCORED HERE
          |
          +--> FrameHead      4x ConvTranspose       --> [B, 3, 192, 256]
          |      optional; the image premise + video-model transfer path
          |
          +--> RewardHead     symlog two-hot, 255 bins--> [B]
          |
          +--> ContinueHead   sigmoid                --> [B]   (ends rollouts)

 ===========================================================================
              IMAGINATION   (prior only -- NO observations)

   h_t,z_t --> img_step --> img_step --> ... --> img_step      horizon H
                  |            |                    |
                  v            v                    v
                heads        heads                heads
                  |            |                    |
                  +-- G3: does accuracy survive 10 steps? --+
                           ^ THE GATE FOR EVERYTHING BELOW

 ===========================================================================
       ACTOR-CRITIC   (models/actorcritic.py) -- depends on latent_dim ALONE

   feat --> Actor  --> Categorical over defender actions
   feat --> Critic --> symlog two-hot value  (+ EMA target)
                  lambda-returns lam=0.95 gamma=0.997, entropy 3e-4
   trained ONLY on imagined rollouts; refuses to run unless G3 passed
```

## What makes it a world model and Phase 0 not

```
  PHASE 0        observed --> [model] --> true       different variables:
                                                     the output can never
                                                     become the next input.
                                                     Not rollable, even in
                                                     principle.

  PHASE 1        observed --> [model] --> observed   CLOSED. plus a PRIOR
                     ^                        |      that advances state
                     +------------------------+      with no observation.
```

## Leak posture, structurally

```
  Encoder.forward(obs)      one argument -- reward and red's action have
                            nowhere to enter                        (L6/L7)
  ir.Event                  no dst, no technique field              (L1/L2)
  ir.Observation            no field can hold ground truth          (L5)
  render/graph.render()     takes no text argument at all           (L4)
  hidden state              lives on Annotations, off Episode --
                            a renderer cannot reach it
```

## Sizes

```
  vector arm    ~10.0 M params   all trainable
  VLM arm       ~10.6 M params   trainable  +  4 B FROZEN
                                 (held outside the module tree, so it cannot
                                  enter the optimizer or a checkpoint)
```

See `src/BPTT_AND_COST.md` for why `seq_len` -- not batch size -- is what makes
the VLM arm expensive.
