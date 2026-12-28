"""Typed configuration. ONE source of truth.

Before this, `dim`/`depth`/`max_len` existed in THREE places -- argparse defaults,
src/configs/model.yaml, and shell `${VAR:-default}` -- and the YAML copies were
inert, because they were never added to load_config.py's ENV_MAP. So editing
model.yaml changed nothing and the argparse default silently won. Typed
dataclasses loaded from YAML fix that: the YAML is authoritative, the CLI
overrides it, and nothing else carries defaults.

Resolution order, lowest to highest:
    dataclass field default  <  src/configs/*.yaml  <  environment  <  CLI flag

Imported by entrypoints only. stdlib + PyYAML, no torch, so it stays usable from
either venv.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO / "src" / "configs"


# --------------------------------------------------------------------------- #
@dataclass
class PathsConfig:
    data_dir: str = "data"
    ckpt_dir: str = "checkpoints"
    hf_home: str = "~/.cache/huggingface"
    results_dir: str = "results"
    # WHICH text rendering to train on, under {data_dir}/phase1/. A NAME, not a
    # path, so it is never resolved against REPO below. The brief (grouped) and
    # full renderings coexist and are keyed identically to arrays.npz, so
    # swapping them is a config change and never a re-render.
    texts: str = "texts.jsonl"

    def resolve(self) -> "PathsConfig":
        r = dataclasses.replace(self)
        for f in ("data_dir", "ckpt_dir", "hf_home", "results_dir"):
            v = Path(getattr(r, f)).expanduser()
            setattr(r, f, str(v if v.is_absolute() else REPO / v))
        return r


@dataclass
class ComputeConfig:
    gpus: str = "0"
    seed: int = 1337
    device: Optional[str] = None         # None -> cuda if available
    amp: bool = True                     # bf16 autocast on cuda
    num_workers: int = 4
    pin_memory: bool = True
    alloc_conf: str = "expandable_segments:True"
    # Consumed by scripts/env_setup_*.sh, not by training. Modelled here anyway
    # so the YAML has exactly one schema and no key is silently ignored.
    cyberwheel_python: str = "3.10"
    modeling_python: str = "3.12"
    torch_index: str = "cu126"


@dataclass
class RolloutConfig:
    sweep: str = "src/configs/runs/phase0.yaml"


@dataclass
class RenderConfig:
    frames: str = "capped"               # all | capped | none
    max_frames: int = 60


@dataclass
class ChannelsConfig:
    """The observability contract -- see ARCHITECTURE.md 7.

    `input` is what BLUE MAY SEE; `target` is what the model must predict. They
    are separate because Cyberwheel is a POMDP from blue's side: putting "true"
    into `input` hands the model the hidden state and turns the gate into a much
    easier problem (that is the ORACLE diagnostic, not the gate).
    """
    input: list[str] = field(default_factory=lambda: ["observed", "structural"])
    target: list[str] = field(default_factory=lambda: ["true"])

    @property
    def is_oracle(self) -> bool:
        return "true" in self.input


@dataclass
class ModelConfig:
    arch: str = "text"                   # text | numeric | vlm
    dim: int = 256
    depth: int = 4                       # encoder blocks
    decoder_depth: int = 4               # state-decoder blocks
    readout_depth: int = 2               # parallel-head arm only
    n_head: int = 8
    n_kv_head: int = 2                   # GQA; must divide n_head
    max_len: int = 512                   # text tokens
    field_mode: str = "joint"            # parallel-head arm only: shared | joint
    vocab_size: int = 4000               # tokenizer cap
    dropout: float = 0.0

    def validate(self) -> None:
        if self.dim % self.n_head:
            raise ValueError(f"dim {self.dim} not divisible by n_head {self.n_head}")
        if (self.dim // self.n_head) % 2:
            raise ValueError("head_dim must be even (RoPE)")
        if self.n_head % self.n_kv_head:
            raise ValueError(f"n_head {self.n_head} not divisible by "
                             f"n_kv_head {self.n_kv_head}")
        if self.field_mode not in ("shared", "joint"):
            raise ValueError(f"field_mode must be shared|joint, got {self.field_mode}")


@dataclass
class TrainConfig:
    epochs: int = 20
    # Cap on optimizer steps. THE FAIR COMPARISON UNIT: the decoder sees 5,795
    # per-transition examples while the legacy arm sees 190,885 per-host ones, so
    # at equal EPOCHS the decoder gets ~5.7x fewer gradient steps. Set max_steps
    # to train both families to the same number of updates. 0 = use epochs.
    max_steps: int = 0
    batch_size: int = 32                 # per-TRANSITION now, not per-host
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_frac: float = 0.05            # fraction of total steps
    grad_clip: float = 1.0
    # Upweights cells whose target differs from the current value. Only ~1.2% of
    # cells change, so unweighted CE collapses to "predict persist" -- which
    # scores exactly 0% on the gate metric. Train-time only; eval is unweighted.
    # NOTE: never swept. It directly trades changed vs unchanged accuracy.
    change_weight: float = 5.0
    # Model selection is on VALIDATION CHANGED-FIELD ACCURACY, not loss. In the
    # Phase-0 run the lowest-loss epoch scored 7.6 points WORSE on the gate
    # metric than the selected one -- loss is dominated by the 98.8% of cells
    # that never change.
    select_metric: str = "changed_field_accuracy"
    early_stop_patience: int = 0         # 0 = train all epochs, keep best
    scheduled_sampling: float = 0.0      # P(feed own prediction) during training


@dataclass
class VLMConfig:
    model: str = "Qwen/Qwen3-VL-4B-Instruct"
    batch_size: int = 8
    # Rendered telemetry is ~300 tokens (median 212 words). 2048 was inherited
    # from Phase 0 and costs quadratic attention on padding; dynamic trimming in
    # VLMEncoder makes this a ceiling rather than a cost, but keep it honest.
    max_len: int = 512
    modality: str = "text"               # text | image | both
    dtype: str = "bfloat16"
    # "auto" shards the frozen VLM across visible GPUs (accelerate). Weight
    # memory stops being the constraint; activation memory still is -- that is
    # what `chunk` handles.
    device_map: str = ""                 # "" = single device, "auto" = shard
    # Sequences pushed through the VLM at once. A [B, T] window is B*T
    # sequences (batch_size 32 x seq_len 16 = 512), so this bounds VLM activation
    # memory INDEPENDENTLY of batch_size.
    #
    # MEASURED: at 32 this serialises 16 forwards per batch while using only
    # 27.7 of 80 GB -- the GPU sits at 100% util doing small, launch-bound work.
    # The original OOM was 512 sequences at max_len 2048 BEFORE dynamic trimming;
    # with trimming to ~300 tokens far larger chunks fit. Raise until memory,
    # not launch overhead, is the constraint.
    chunk: int = 64


@dataclass
class DataConfig:
    sweep: str = "src/configs/runs/phase0.yaml"
    # list, not tuple: OmegaConf structured configs have no tuple type.
    split_fracs: list[float] = field(default_factory=lambda: [0.7, 0.15, 0.15])
    # Episode-level, never step-level: consecutive states are near-duplicates, so
    # a step-level split would leak most of the answer across the boundary.
    #
    # episode | run | family. `family` is the one that holds an ATTACKER out --
    # `run` is a RANDOM run split and puts every strategy on both sides.
    split_by: str = "episode"
    include_static_targets: bool = False

    # --- the zero-shot sweep (split_by=family only) ------------------------ #
    # Which attacker families are held out, which are trained on, and how many
    # episodes the training set gets. Empty heldout + null train_families
    # reproduces the original BFS-only G4 exactly.
    #
    # Family names are Cyberwheel red strategies read from each run's own
    # run_config.json (data.sequences.load_families): ServerDowntime, DFSImpact,
    # BFSServerDowntime, BFSExfiltration, Exfiltration, BruteForce, Inactive.
    heldout_families: list[str] = field(default_factory=list)
    train_families: Optional[list[str]] = None
    # Total train+val episodes, split evenly across train_families. THE control
    # that separates diversity from data volume -- without it, four families is
    # simply more data than one and a rising curve proves nothing.
    train_episode_budget: Optional[int] = None
    # Runs dropped entirely. The 25-host arm belongs here for any run that will
    # be evaluated with `wm.sh g5`: its node count differs and policy_eval
    # refuses the vocab->action mapping across networks.
    exclude_runs: list[str] = field(default_factory=list)

    def validate(self) -> None:
        if self.split_by not in ("episode", "run", "family"):
            raise ValueError(
                f"data.split_by must be episode|run|family, got {self.split_by!r}")
        both = set(self.heldout_families) & set(self.train_families or [])
        if both:
            raise ValueError(
                f"data.train_families and data.heldout_families overlap on "
                f"{sorted(both)} -- an attacker cannot be both trained on and "
                f"held out")
        if self.split_by != "family" and (self.heldout_families
                                          or self.train_families
                                          or self.train_episode_budget):
            raise ValueError(
                "data.heldout_families / train_families / train_episode_budget "
                f"only apply to split_by=family, but split_by={self.split_by!r}")
        if self.train_episode_budget is not None and self.train_families:
            per = self.train_episode_budget // len(self.train_families)
            if per < 2:
                raise ValueError(
                    f"train_episode_budget {self.train_episode_budget} over "
                    f"{len(self.train_families)} families is {per} episodes each")


@dataclass
class WorldModelConfig:
    """Phase-1 world model. Mirrors `models.worldmodel.WorldModelConfig` as FLAT
    scalars, because this module must stay torch-free (it is imported from the
    cyberwheel venv too). `models/build.py` is the only place that translates.
    """
    modalities: list[str] = field(default_factory=lambda: ["vector"])
    dim: int = 256                  # token width
    fusion_depth: int = 2
    n_head: int = 8
    # --- RSSM ---
    deter_dim: int = 512
    n_groups: int = 32              # categorical latent: groups x classes
    n_classes: int = 32
    rssm_hidden: int = 512
    unimix: float = 0.01            # guards against a collapsed posterior
    free_nats: float = 1.0          # KL free bits
    beta_dyn: float = 0.5           # DreamerV3 paper value (plan wrote 1.0)
    beta_rep: float = 0.1
    # --- dynamics core (EMERALD arm, models/tssm.py) ---
    # gru: one GRUCell (DreamerV3, default, every earlier run). tssm: causal
    # temporal transformer over (z_{t-1}, a_{t-1}) tokens, posterior from the
    # observation alone. tssm_context is the token window the state carries;
    # seq_len must not exceed it.
    dynamics: str = "gru"
    tssm_layers: int = 4
    tssm_context: int = 64
    # --- K-token latent (EMERALD part 2) ---
    # The fusion pool emits this many learned query tokens instead of one
    # vector; each token gets its own n_groups categoricals from a shared
    # posterior. stoch_dim = latent_tokens * n_groups * n_classes. 1 = today.
    latent_tokens: int = 1
    # --- heads ---
    n_fields: int = 5               # observable fields per node
    # --- graph arm ---
    gnn_layers: int = 2
    gnn_heads: int = 4
    gnn_conv: str = "gat"           # gat | sage
    n_bits: int = 4                 # predicted bits per node
    cached_dim: int = 384           # MiniLM / DINOv2 width
    frame_h: int = 192
    frame_w: int = 256
    # Head decoder width. The naive Linear makes FrameHead 38.2M params against a
    # 10.0M whole model; 128 gives 3.79M. See models/heads.FrameHead.
    frame_bottleneck: int = 0
    # Reconstruction channels: name -> loss weight. 0 disables the head. This
    # replaces the predict_* booleans, which are kept below as deprecated aliases
    # so every existing resolved_config.yaml still loads.
    recon: dict = field(default_factory=lambda: {
        "state": 1.0, "reward": 1.0, "cont": 1.0, "text": 0.0, "frame": 0.0})
    # TextHead: soft-prompt width, truncation, and how many timesteps per window
    # are scored. text_samples is the cost knob -- see models/heads.TextHead.
    text_prefix: int = 8
    text_max_len: int = 256
    text_samples: int = 0
    text_chunk: int = 16
    text_bottleneck: int = 0
    # Recompute SLM activations in backward instead of storing them. Off = OOM.
    text_grad_checkpoint: bool = True
    # DEPRECATED tri-state: None = unset (use `recon`), False = force that
    # channel off. Defaulting these to real booleans made a defaulted `false`
    # silently override an explicit recon weight -- the flag has to be
    # distinguishable from "not specified".
    predict_frame: bool | None = None
    predict_reward: bool | None = None
    predict_continue: bool | None = None
    change_weight: float = 5.0
    # --- reward events (OSC reward-head arms; see models/worldmodel) ---
    # recon["events"] > 0 builds the EventHead. Weights are the simulator's own
    # reward magnitudes in data/sequences.EVENT_NAMES order.
    event_weights: dict = field(default_factory=lambda: {"touch": 100.0, "cap": -5000.0})
    reward_balance: bool = False
    reward_residual: bool = False
    # --- sequences ---
    # BPTT window: how many consecutive steps one training example spans. NOT
    # the prediction horizon -- that is always 1 step ahead.
    #
    # Cost scales linearly with this, and it is the dominant cost of any arm with
    # a large encoder: a batch is batch_size * seq_len sequences, so 32 x 16 = 512
    # VLM forwards per step. With a small encoder it is free.
    #
    # 2 is the minimum for the recurrence to exist at all (h_{t-1} must be
    # non-trivial at least once). 1 makes the RSSM feedforward -- legitimate as a
    # MARKOV world model, which is still rollable, but it cannot represent
    # anything absent from the instantaneous observation (dwell time, killchain
    # stage). DreamerV3 uses 64.
    seq_len: int = 16

    def validate(self) -> None:
        if self.dim % self.n_head:
            raise ValueError(f"dim {self.dim} not divisible by n_head {self.n_head}")
        if self.seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {self.seq_len}")
        if self.dynamics not in ("gru", "tssm"):
            raise ValueError(f"worldmodel.dynamics must be gru|tssm, got {self.dynamics!r}")
        if self.dynamics == "tssm" and self.seq_len > self.tssm_context:
            raise ValueError(f"seq_len {self.seq_len} > tssm_context {self.tssm_context}")
        if self.latent_tokens < 1:
            raise ValueError(f"latent_tokens must be >= 1, got {self.latent_tokens}")
        if self.seq_len == 1 and self.modalities:
            # Allowed, but say so: with seq_len 1 there is no recurrence to train.
            print("  [config] seq_len=1 -> MARKOV world model (no recurrence). "
                  "Still rollable, but it cannot use anything outside o_t.")


@dataclass
class ActorCriticConfig:
    """Behaviour learning. Runs only after gate G3."""
    hidden: int = 512
    depth: int = 2
    horizon: int = 15               # imagination length
    gamma: float = 0.997
    lam: float = 0.95
    entropy: float = 3e-4
    critic_ema: float = 0.98
    # 0 = discover from the data. Blue's action space is built from config at
    # runtime, so its size is not readable from source and must be logged.
    n_actions: int = 0
    epochs: int = 0                 # 0 = do not run behaviour learning
    # How the advantage is scaled. "batch_std" is the historical path and the
    # default, so every existing run reproduces byte-for-byte.
    # "percentile_ema" is DreamerV3's retnorm -- a persistent 5th/95th
    # percentile range with a floor of 1.0, which does not collapse when an
    # imagined batch happens to sit in one reward regime.
    return_norm: str = "batch_std"
    retnorm_rate: float = 0.01
    retnorm_limit: float = 1.0
    # Previously hardcoded in ac_trainer.py and behaviour_step.py; train.lr and
    # train.grad_clip configure the WORLD MODEL only and never reached these.
    lr: float = 3e-5
    grad_clip: float = 100.0
    # The remaining DreamerV3 actor-critic mechanisms, default OFF so every
    # existing run reproduces. See models/actorcritic.ActorCriticConfig.
    #   traj_weight  cumprod(gamma * cont) weight on actor and critic loss
    #   slowreg      critic regularised toward its slow copy (DreamerV3: 1.0)
    #   slow_target  bootstrap from the slow critic (historical) or the online
    #                one (DreamerV3 `slowtar: False`)
    traj_weight: bool = False
    slowreg: float = 0.0
    slow_target: bool = True
    # Actor/critic lr schedule (online loop only). Historical: const, no warmup.
    lr_warmup: int = 0
    lr_schedule: str = "const"
    lr_anneal: int = 0
    # Which reward the actor optimises in imagination: scalar (RewardHead,
    # historical) | events (sum_e w_e P(e)) | hybrid (events + residual head).
    imagined_reward: str = "scalar"


@dataclass
class PPOConfig:
    """GNN-PPO baseline (`online/ppo_driver.py`): standard clipped-surrogate PPO on
    the SAME graph observation and encoder as the `graph` world-model arm, with no
    RSSM, replay or imagination. Values copied from Cyberwheel's own PPO config
    (`cyberwheel/.../environment/g5_parity.yaml`), not tuned. Ignored by every
    other stage, so adding this section changes nothing for existing runs."""
    rollout_episodes: int = 4       # episodes per PPO update (rollout length in episodes)
    epochs: int = 4                 # update_epochs
    minibatches: int = 4            # num_minibatches
    lr: float = 2.5e-4              # learning_rate
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip: float = 0.3               # clip_coef
    ent_coef: float = 0.02
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    norm_adv: bool = True
    clip_vloss: bool = True
    hidden: int = 512               # actor / value MLP width (== actorcritic.hidden)
    depth: int = 2                  # actor / value MLP depth (== actorcritic.depth)
    ckpt_every: int = 100           # iterations between checkpoints (0 = never)
    micro_steps: int = 0            # max env steps per forward in the update (0 = whole
                                    # minibatch); gradient accumulation, loss unchanged


@dataclass
class RunConfig_:
    """Identity of one experiment. `name` comes from `-c <name>` and keys every
    output path, so two experiments cannot overwrite each other and a results
    directory says what produced it. This replaces the hand-rolled `--tag`."""
    name: str = "base"
    notes: str = ""


@dataclass
class Config:
    run: RunConfig_ = field(default_factory=RunConfig_)
    paths: PathsConfig = field(default_factory=PathsConfig)
    compute: ComputeConfig = field(default_factory=ComputeConfig)
    channels: ChannelsConfig = field(default_factory=ChannelsConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    vlm: VLMConfig = field(default_factory=VLMConfig)
    data: DataConfig = field(default_factory=DataConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    worldmodel: WorldModelConfig = field(default_factory=WorldModelConfig)
    actorcritic: ActorCriticConfig = field(default_factory=ActorCriticConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)

    def validate(self) -> "Config":
        self.model.validate()
        self.worldmodel.validate()
        self.data.validate()
        return self

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load(name: str = "base", overrides: list[str] | None = None,
         config_dir: Path | None = None) -> Config:
    """Compose one experiment config.

    The dataclasses above ARE the schema: OmegaConf merges the YAML against
    `OmegaConf.structured(Config)`, so an unknown key or a wrong type RAISES.
    The previous loader printed a warning and continued, which is exactly how
    `dim` stayed inert for the whole of Phase 0.

    Uses Hydra's Compose API rather than the `@hydra.main` decorator on purpose:
    the decorator changes the working directory, creates `outputs/` trees and
    takes over logging, all of which would fight the tee logging and the
    stage/venv dispatch in scripts/run.sh.

    `name` is an experiment under `src/configs/experiment/`, or "base".
    """
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    d = Path(config_dir or CONFIG_DIR).resolve()
    cfg_name = name if name in ("base",) or "/" in name else f"experiment/{name}"

    with initialize_config_dir(config_dir=str(d), version_base=None):
        file_conf = compose(config_name=cfg_name, overrides=list(overrides or []))

    merged = OmegaConf.merge(OmegaConf.structured(Config), file_conf)
    cfg: Config = OmegaConf.to_object(merged)
    if cfg.run.name in ("", "base") and name not in ("base",):
        cfg.run.name = Path(name).name          # -c p1_vlm4b -> run.name
    cfg.paths = cfg.paths.resolve()
    cfg = cfg.validate()
    # `paths.hf_home` was recorded in every resolved_config.yaml but never
    # EXPORTED, so which HF cache a run used depended on the invoking shell --
    # invisible in the config and impossible to reproduce from it. setdefault, so
    # an explicit environment override still wins.
    os.environ.setdefault("HF_HOME", cfg.paths.hf_home)
    return cfg


def add_cli(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """`-c/--config NAME` selects the experiment; everything else is a Hydra
    override in `key=value` form, e.g. `train.epochs=5 worldmodel.seq_len=4`.

    The old `--section.field` flags are gone: 83 auto-generated argparse flags
    duplicated the schema, and Hydra's dotted overrides do the same job against
    the same type checking.
    """
    parser.add_argument("-c", "--config", default="base",
                        help="experiment name under src/configs/experiment/")
    parser.add_argument("overrides", nargs="*", default=[],
                        help="Hydra overrides, e.g. train.epochs=5")
    return parser


def from_cli(args: argparse.Namespace) -> Config:
    """Build a Config from parsed args, honouring env vars in between.

    Precedence, lowest to highest:
        dataclass default < base.yaml < experiment yaml < env < key=value
    """
    over = list(getattr(args, "overrides", []) or [])

    # Environment sits below the CLI -- keeps `SEED=7 bash scripts/...` working.
    env_map = {
        "SEED": "compute.seed",
        "DEVICE": "compute.device",
        "EPOCHS": "train.epochs",
        "BATCH_SIZE": "train.batch_size",
        "LR": "train.lr",
        "CHANGE_WEIGHT": "train.change_weight",
        "DATA_DIR": "paths.data_dir",
        "CKPT_DIR": "paths.ckpt_dir",
        "RESULTS_DIR": "paths.results_dir",
        "VLM_MODEL": "vlm.model",
    }
    explicit = {o.split("=", 1)[0] for o in over}
    for env, key in env_map.items():
        if os.environ.get(env) and key not in explicit:
            over.append(f"{key}={os.environ[env]}")

    return load(getattr(args, "config", "base"), over)
