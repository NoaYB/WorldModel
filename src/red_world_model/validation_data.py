"""Bounded, split-first Red data collection for the 15-host Vector pilot.

Collection is simulator-local. The random legal Red policy is used only to
populate prediction-validation data; evaluator-only success and Blue traces are
written to a separate summary and never enter RedReplay.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid

import numpy as np

from red_world_model.client import SimulatorClient, ROOT
from red_world_model.data import RedReplay


@dataclass(frozen=True)
class ValidationPlan:
    base_seed: int = 20261119
    max_steps: int = 50
    train_episodes: int = 20
    validation_episodes: int = 5
    test_episodes: int = 5

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError("max_steps must be positive")
        if min(self.train_episodes, self.validation_episodes,
               self.test_episodes) < 1:
            raise ValueError("every split must contain at least one episode")

    @property
    def total_episodes(self) -> int:
        return self.train_episodes + self.validation_episodes + self.test_episodes

    def split_seeds(self) -> dict[str, list[int]]:
        """Create deterministic, disjoint episode-seed sets for the three splits."""
        seeds = np.arange(self.base_seed, self.base_seed + self.total_episodes,
                          dtype=np.int64)
        rng = np.random.default_rng(self.base_seed ^ 0x5EED5EED)
        seeds = rng.permutation(seeds).tolist()
        a = self.train_episodes
        b = a + self.validation_episodes
        return {
            "train": [int(s) for s in seeds[:a]],
            "validation": [int(s) for s in seeds[a:b]],
            "test": [int(s) for s in seeds[b:]],
        }


def random_legal_policy(rng: np.random.Generator):
    """Return a policy that samples only from the current Red legal-action mask."""
    def choose(frame) -> int:
        legal = np.flatnonzero(frame.legal)
        if legal.size == 0:
            raise RuntimeError("Red observation has no legal actions")
        return int(rng.choice(legal))
    return choose


def _write_json_new(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def collect_validation_data(
    output_root: Path | None = None,
    *,
    plan: ValidationPlan = ValidationPlan(),
    client_factory=SimulatorClient,
) -> tuple[Path, dict]:
    """Collect a reproducible 15-host Vector dataset without training a policy."""
    if output_root is None:
        output_root = ROOT / "outputs" / "red_world_model" / "validation"
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = output_root / f"red-vector15-validation-{uuid.uuid4().hex[:12]}"
    run_dir.mkdir(exist_ok=False)

    split_seeds = plan.split_seeds()
    plan_doc = {
        "status": "FROZEN_PLAN",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "network": "15-host-network.yaml",
        "representation": "vector",
        "max_steps_per_episode": plan.max_steps,
        "policy": "uniform_random_over_current_legal_red_actions",
        "policy_purpose": "world_model_prediction_data_only_not_policy_evaluation",
        "native_red_reward": "reward_decoy_hits",
        "valid_targets": "servers",
        "task_success": "successful_impact_on_real_non_decoy_server",
        "blue_policy": "new-alert-decoy-v1",
        "blue_response_budget": 3,
        "imagination_horizon": 1,
        "split_seeds": split_seeds,
    }
    _write_json_new(run_dir / "plan.json", plan_doc)

    replays = {name: RedReplay(capacity=count)
               for name, count in (("train", plan.train_episodes),
                                   ("validation", plan.validation_episodes),
                                   ("test", plan.test_episodes))}
    episode_records: list[dict] = []

    with client_factory(steps=plan.max_steps) as client:
        for split, seeds in split_seeds.items():
            for episode_index, seed in enumerate(seeds):
                rng = np.random.default_rng(seed ^ 0xA0761D6478BD642F)
                transitions = client.collect(random_legal_policy(rng), seed=seed)
                replays[split].add(transitions)
                evaluator = client.request("metrics")
                legal_count = sum(bool(t.before.legal[t.action]) for t in transitions)
                episode_records.append({
                    "split": split,
                    "episode_index": episode_index,
                    "seed": seed,
                    "steps": len(transitions),
                    "return": float(sum(t.reward for t in transitions)),
                    "legal_action_rate": legal_count / len(transitions),
                    "task_success": bool(evaluator["task_success"]),
                    "blue_responses": int(evaluator["blue_responses"]),
                    "blue_actions": list(evaluator["blue_actions"]),
                    "terminated": bool(transitions[-1].terminated),
                    "truncated": bool(transitions[-1].truncated),
                })

    for split, replay in replays.items():
        replay.save(run_dir / f"{split}.npz")

    total_steps = sum(row["steps"] for row in episode_records)
    if len(episode_records) != plan.total_episodes:
        raise AssertionError("collected episode count differs from the frozen plan")
    if any(row["steps"] > plan.max_steps for row in episode_records):
        raise AssertionError("an episode exceeded its configured step limit")
    summary = {
        "status": "COLLECTED",
        "scope": "prediction_data_collection_only_no_optimizer_updates",
        "episodes": len(episode_records),
        "environment_steps": total_steps,
        "max_steps_per_episode": plan.max_steps,
        "split_episode_counts": {name: len(replay.episodes)
                                  for name, replay in replays.items()},
        "split_seeds": split_seeds,
        "task_success_count_by_split": {
            name: sum(row["task_success"] for row in episode_records
                      if row["split"] == name)
            for name in replays
        },
        "prediction_metrics": "NOT_COMPUTED_REQUIRES_TRAINED_WORLD_MODEL",
        "actor_critic_updates": 0,
        "episode_records": episode_records,
    }
    _write_json_new(run_dir / "collection_summary.json", summary)
    return run_dir, summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--base-seed", type=int, default=20261119)
    parser.add_argument("--max-steps", type=int, default=50)
    args = parser.parse_args()
    plan = ValidationPlan(base_seed=args.base_seed, max_steps=args.max_steps)
    run_dir, summary = collect_validation_data(args.output_root, plan=plan)
    print(json.dumps({"run_dir": str(run_dir), "status": summary["status"],
                      "episodes": summary["episodes"],
                      "environment_steps": summary["environment_steps"],
                      "prediction_metrics": summary["prediction_metrics"]},
                     sort_keys=True))


if __name__ == "__main__":
    main()