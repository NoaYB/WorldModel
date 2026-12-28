"""Build a steppable CyberwheelRL. RUNS ONLY IN .venvs/cyberwheel.

We construct the env ourselves rather than going through cyberwheel's runners
(rl_trainer / rl_evaluator / baseline_runner) because all three are wrong for us:
  * BaselineRunner uses the non-gym `Cyberwheel` base class, whose reset() is
    broken for red agents (see _fix_inactive_red_reset below).
  * RLEvaluator's CSV drops everything we need, never invokes the visualizer,
    and derives its output path in a way that breaks on multi-network configs
    (rl_evaluator.py:113-118).
  * Both allocate a torch PPO policy we do not want.

What the runners DO do that we must replicate is the args-assembly sequence:
network -> service_mapping -> agent_config -> CyberwheelRL. That is this file.

Required args, established by reading every `self.args.X` access in the env and
agents: host_config, num_steps, service_mapping, network_size_compatibility,
agent_config, max_decoys, valid_targets, detector_config, blue_reward_function,
red_reward_function, deterministic (+ seed only when deterministic is True).
"""

from __future__ import annotations

import tempfile
import types
from dataclasses import dataclass, field, asdict
from importlib.resources import files
from types import SimpleNamespace

import yaml

# --------------------------------------------------------------------------- #
# IMPORT ORDER IS LOAD-BEARING. Do not reorder the cyberwheel imports below.
#
# Stock Cyberwheel has a latent circular import:
#     cyberwheel.network.host        (host.py:15)
#       -> cyberwheel.utils                  (package __init__)
#       -> cyberwheel.utils.get_service_map  (utils/__init__.py:3)
#       -> cyberwheel.red_actions.actions    (get_service_map.py:3)
#       -> cyberwheel.red_actions.red_base   (red_base.py:7)
#       -> from cyberwheel.network.host import Host   <-- host.py is only at :15,
#                                                         so `Host` is undefined
# => ImportError: cannot import name 'Host' from partially initialized module.
#
# Entering through `cyberwheel.utils` FIRST breaks the cycle: host.py:15 then
# resolves `cyberwheel.utils.host_types` as a leaf submodule (it imports only
# `enum`), so host.py runs to completion and red_base gets a fully defined Host.
#
# Upstream never trips on this because its entry points (runners/) happen to
# import utils before network. Importing cyberwheel_envs directly, as we do,
# takes the other branch. This is ordering, not a patch -- cyberwheel/ is
# untouched.
import cyberwheel.utils  # noqa: F401  <-- MUST be the first cyberwheel import

from cyberwheel.cyberwheel_envs import CyberwheelRL
from cyberwheel.network.network_base import Network
from cyberwheel.utils import get_service_map

# Verified present in cyberwheel/red_agents/strategies/__init__.py
RED_STRATEGIES = (
    "ServerDowntime", "BFSServerDowntime", "DFSImpact",
    "Exfiltration", "BFSExfiltration", "BruteForce",
)

# cyberwheel/data/configs/detector/ holds TWO different kinds of YAML, and they
# are NOT interchangeable -- this bites immediately if you assume otherwise:
#
#   HANDLER DAGs      have `adjacency_list` + `init_info`, and are what
#                     args.detector_config must name (rl_blue_agent.py:54 ->
#                     DetectorHandler -> handler.py:27 reads adjacency_list).
#
#   PROBABILITY TABLES are flat {MITRE technique: p} maps consumed by a
#                     ProbabilityDetector NODE inside a DAG, via that node's
#                     `config:` key. Passing one as detector_config raises
#                     KeyError: 'adjacency_list'.
#
# No stock DAG wires up a ProbabilityDetector, so noisy detection -- the whole
# point of the detector diversity axis -- is unreachable from stock configs. We
# synthesize a one-node DAG for it at runtime (see _probability_handler).
HANDLER_CONFIGS = (
    "perfect_detector.yaml", "decoy_detector.yaml",
    "multilayered_perfect.yaml", "example_detector_handler.yaml",
)
PROBABILITY_TABLES = (
    "nids.yaml", "hids.yaml", "nids_100_percent.yaml", "hids_100_percent.yaml",
)
DETECTOR_CONFIGS = HANDLER_CONFIGS + PROBABILITY_TABLES


@dataclass
class RunConfig:
    """Everything that defines one rollout run. Serialized verbatim to
    data/trajectories/{run_id}/run_config.json."""
    run_id: str
    seed: int = 1337

    # --- environment ---
    network_config: str = "15-host-network.yaml"
    host_config: str = "host_defs_services.yaml"
    num_steps: int = 50
    num_episodes: int = 20
    network_size_compatibility: str = "small"
    max_decoys: int = 5
    valid_targets: str = "servers"
    detector_config: str = "perfect_detector.yaml"
    blue_reward_function: str = "reward_red_delay"
    red_reward_function: str = "reward_decoy_hits"

    # --- agents ---
    red_agent_class: str = "ARTAgent"        # or "InactiveRedAgent"
    red_agent_yaml: str = "art_agent.yaml"   # supplies actions/strategy/entry/leader
    red_strategy: str = "ServerDowntime"
    red_entry_host: str = "random"           # "random" | an exact host name
    red_leader: str = "random_server"        # random|random_user|random_server|host name
    blue_policy: str = "random_legal"        # see sim/blue_policies.py

    # deterministic=True makes RLBlueAgent inject args.seed into every blue
    # action's kwargs and increment it (rl_blue_agent.py:171-173). We leave it
    # False and seed globally through env.reset(seed=...) instead, which is the
    # env's own supported path (cyberwheel_rl.py:154-155) and does not risk
    # passing an unexpected 'seed' kwarg into actions that don't accept one.
    deterministic: bool = False

    # --- what gets predicted (ARCHITECTURE.md 7) ---
    target_channels: tuple[str, ...] = ("true",)
    include_red_action_in_input: bool = False   # the oracle diagnostic

    # --- metadata, not simulation behaviour -------------------------------
    # Groups runs by the SHAPE of red's traversal so the cross-strategy split
    # (Phase-1 gate G4) is declarative rather than a hard-coded list of run ids:
    # train on "dfs", hold out "bfs". Same goals, same topology, same detectors
    # -- only the traversal order differs, which is what isolates whether a model
    # learned topology-conditioned movement or memorised one attacker's habits.
    # Serialized into run_config.json; the sim never reads it.
    strategy_family: str = "other"              # dfs | bfs | other

    # --- SCALE: task scaling with host count ---
    # `slots_per_zone` is the adapter's reserved decoy slots per subnet. None
    # means "as many as max_decoys" -- the only value that can never drop a
    # deployed decoy from the observation. At max_decoys=5 that equals the old
    # DEFAULT_SLOTS_PER_ZONE, so every existing run encodes exactly as before.
    slots_per_zone: int | None = None
    # `deploy_then_stop`'s k: decoys the control lays down before doing nothing.
    # 3 at max_decoys=5 (blue_policies.py:148); larger networks scale it with
    # the budget so the control fills the same share of the cap at every N.
    control_k: int = 3

    def adapter_slots(self) -> int:
        return self.max_decoys if self.slots_per_zone is None else int(self.slots_per_zone)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["target_channels"] = list(self.target_channels)
        return d


def _load_agent_config(agent_type: str, yaml_name: str) -> dict:
    """Replicates rl_trainer.py:219-230. The dict key literally becomes the
    config subdirectory: 'red' -> cyberwheel.data.configs.red_agent."""
    p = files(f"cyberwheel.data.configs.{agent_type}_agent").joinpath(yaml_name)
    with open(p, "r") as f:
        return yaml.safe_load(f)


def _detector_path(name: str):
    return files("cyberwheel.data.configs.detector").joinpath(name)


def _is_handler_config(path) -> bool:
    """True if this YAML is a DetectorHandler DAG rather than a probability table."""
    # path.open() rather than open(path): importlib.resources returns a
    # Traversable, which is a real PosixPath for an editable install but is not
    # guaranteed to be os.PathLike in general.
    with path.open("r") as f:
        doc = yaml.safe_load(f) or {}
    return isinstance(doc, dict) and "adjacency_list" in doc


def _probability_handler(table_path):
    """Build a DetectorHandler wrapping a ProbabilityDetector over `table_path`.

    Synthesizes the DAG that stock Cyberwheel never ships:

        start -> d1(ProbabilityDetector, config=<table>) -> end

    Both DetectorHandler.__init__ (handler.py:24) and
    ProbabilityDetector.__init__ (probability_detector.py:10) pass their config
    straight to open(), so absolute paths are fine and nothing under
    cyberwheel/ has to be written to.
    """
    from cyberwheel.detectors.handler import DetectorHandler

    doc = {
        "adjacency_list": [["start", "d1"], ["d1", "end"]],
        "init_info": {
            "d1": {
                "module": "probability_detector",
                "class": "ProbabilityDetector",
                "config": str(table_path),
            }
        },
    }
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False,
                                      prefix="cw_detector_")
    yaml.safe_dump(doc, tmp)
    tmp.close()
    return DetectorHandler(tmp.name)


def _fix_inactive_red_reset(agent) -> None:
    """Work around a stock Cyberwheel bug, without touching cyberwheel/.

    InactiveRedAgent.reset(self) takes NO arguments (inactive_red_agent.py:31-32)
    and calls super().reset() with none -- but ARTAgent.reset requires
    (network, service_mapping), and CyberwheelRL.reset calls
    red_agent.reset(network, mapping) (cyberwheel_rl.py:161). So an inactive red
    agent raises TypeError on the FIRST reset, in both directions.

    CLAUDE.md asks for the inactive agent as a diversity/control arm, so we
    rebind a correct reset onto the instance. This is our code patching a live
    object; the cyberwheel checkout stays pristine.
    """
    from cyberwheel.red_agents import ARTAgent

    def reset(self, network=None, service_mapping=None):
        return ARTAgent.reset(self, network, service_mapping)

    agent.reset = types.MethodType(reset, agent)


def build_env(cfg: RunConfig, *, paired_roles: bool = False,
              evaluation: bool = True):
    """Return (env, network). The env is reset-ready but NOT yet reset.

    ``paired_roles`` is the isolated Phase 5 bridge: it enables CyberWheel's
    native RL Red observation/action-space alongside RL-enabled Blue. It does
    not add a Red policy or change the default Blue-learning/Red-scripted path.
    ``evaluation=False`` keeps simulator-internal objects out of ``info``.
    """
    if cfg.red_strategy not in RED_STRATEGIES:
        raise ValueError(
            f"unknown red strategy {cfg.red_strategy!r}; valid: {RED_STRATEGIES}")

    # 0. classify the detector config BEFORE construction --------------------
    # A probability table cannot be handed to DetectorHandler; we let the env
    # build with a valid stock DAG and swap in the real detector afterwards.
    det_path = _detector_path(cfg.detector_config)
    try:
        det_is_handler = _is_handler_config(det_path)
    except FileNotFoundError:
        raise ValueError(
            f"detector config {cfg.detector_config!r} not found. "
            f"Handler DAGs: {HANDLER_CONFIGS}. "
            f"Probability tables: {PROBABILITY_TABLES}.")

    # 1. network (the slow step) --------------------------------------------
    net_path = files("cyberwheel.data.configs.network").joinpath(cfg.network_config)
    network = Network.create_network_from_yaml(net_path)

    # 2. args ----------------------------------------------------------------
    args = SimpleNamespace(
        host_config=cfg.host_config,
        num_steps=cfg.num_steps,
        network_size_compatibility=cfg.network_size_compatibility,
        max_decoys=cfg.max_decoys,
        valid_targets=cfg.valid_targets,
        # If the requested detector is a probability table, construct with a
        # valid stock DAG and replace the detector below.
        detector_config=(cfg.detector_config if det_is_handler
                         else "perfect_detector.yaml"),
        blue_reward_function=cfg.blue_reward_function,
        red_reward_function=cfg.red_reward_function,
        deterministic=cfg.deterministic,
        seed=cfg.seed,
        # network_config is unused by the env itself (cyberwheel.py:20-22 is
        # commented out) but we keep it for provenance.
        network_config=cfg.network_config,
    )

    # 3. service_mapping, keyed by network NAME (rl_trainer.py:215) ----------
    args.service_mapping = {network.name: get_service_map(network)}

    # 4. agent_config (rl_trainer.py:219-230) --------------------------------
    args.agent_config = {
        "blue": _load_agent_config("blue", "rl_blue_agent.yaml"),
        "red": _load_agent_config(
            "red", "rl_red_agent.yaml" if paired_roles else cfg.red_agent_yaml),
    }

    # Blue MUST be rl:true -- that is the only switch that builds the observation
    # and action-space machinery (cyberwheel_rl.py:68,71,77,111,165,184). We
    # still choose actions ourselves with a scripted policy; nothing else in the
    # env depends on this flag (the runners that would care are unused here).
    args.agent_config["blue"]["rl"] = True
    args.agent_config["blue"]["class"] = "RLBlueAgent"

    if paired_roles:
        # Use the simulator's own RLARTAgent contract and bounded Red mask.
        # Its candidates are derived from Red's tracked observation/action-space
        # state; never call handle_network_change(), which reads the full Network.
        args.agent_config["red"]["rl"] = True
        args.agent_config["red"]["class"] = "RLARTAgent"
        args.agent_config["red"]["entry_host"] = cfg.red_entry_host
        args.agent_config["red"]["leader"] = cfg.red_leader
    else:
        # Preserve the original scripted-Red configuration unchanged by default.
        args.agent_config["red"]["rl"] = False
        args.agent_config["red"]["class"] = cfg.red_agent_class
        args.agent_config["red"]["strategy"] = cfg.red_strategy
        args.agent_config["red"]["entry_host"] = cfg.red_entry_host
        args.agent_config["red"]["leader"] = cfg.red_leader

    # 5. env -----------------------------------------------------------------
    # Paired-policy callers should use evaluation=False: evaluation info contains
    # simulator objects/history and must never cross the policy boundary. With a
    # single configured network, evaluation=False still resets the same network.
    env = CyberwheelRL(args, network=network, evaluation=evaluation,
                       networks={network.name: network})

    if type(env.red_agent).__name__ == "InactiveRedAgent":
        _fix_inactive_red_reset(env.red_agent)

    # Swap in the probabilistic detector now that the agent exists. The blue
    # agent reaches its detector only through observation.detector
    # (rl_blue_agent.py:168, 197), so replacing it here is sufficient and total.
    if not det_is_handler:
        env.blue_agent.observation.detector = _probability_handler(det_path)

    return env, network


def env_summary(env, network) -> dict:
    """Facts worth recording once per run (and asserting in the smoke test)."""
    return {
        "network_name": network.name,
        "n_hosts": len(network.hosts),
        "n_subnets": len(network.subnets),
        "subnets": sorted(network.subnets.keys()),
        "blue_obs_size": int(env.blue_agent.observation.max_size),
        "blue_action_space_n": int(env.action_space["blue"].n),
        "blue_legal_actions": int(env.blue_action_space_size),
        "red_agent_class": type(env.red_agent).__name__,
        "red_strategy": type(env.red_agent).__name__ if not hasattr(
            env.red_agent, "strategy") else env.red_agent.strategy.__name__,
        "max_steps": int(env.max_steps),
    }
