"""Audit saved Red observation/action alignment without loading a model."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from evaluation_methodology.scenario_outcomes import evaluate_episode, historical_episode

HOST_FIELDS = ("type", "sweeped", "scanned", "discovered", "on_host", "escalated", "impacted")


def audit_episode(episode, observation_dim, action_dim):
    """Check an unpadded episode as written by RedReplay.save."""
    values = episode["values"]
    rows = len(values)
    fields = {
        "values": ((rows, observation_dim), np.float32),
        "known": ((rows, observation_dim), np.bool_),
        "mask": ((rows, action_dim), np.bool_),
        "action": ((rows, action_dim), np.float32),
        "reward": ((rows,), np.float32),
        "reward_valid": ((rows,), np.bool_),
        "terminated": ((rows,), np.bool_),
        "truncated": ((rows,), np.bool_),
        "valid": ((rows,), np.bool_),
    }
    for name, (shape, dtype) in fields.items():
        array = episode[name]
        if array.shape != shape or array.dtype != dtype:
            raise ValueError(f"invalid replay shape or dtype for {name}")
    if rows < 2 or not episode["valid"].all():
        raise ValueError("expected a reset row and unpadded transition rows")
    if not np.isfinite(values).all() or not np.isfinite(episode["reward"]).all():
        raise ValueError("non-finite observation or reward")
    known = episode["known"]
    if np.any(values[~known] != 0):
        raise ValueError("unknown observation values must use zero fill")
    action = episode["action"]
    if action[0].any() or episode["reward_valid"][0] or episode["reward"][0] != 0:
        raise ValueError("invalid reset action or reward")
    if not episode["reward_valid"][1:].all():
        raise ValueError("missing successor reward")
    ended = episode["terminated"] | episode["truncated"]
    if ended[:-1].any():
        raise ValueError("transition crosses an episode boundary")
    if not np.isin(action[1:], (0, 1)).all() or not (action[1:].sum(axis=1) == 1).all():
        raise ValueError("successor actions must be one-hot")
    indices = action[1:].argmax(axis=1)
    if not episode["mask"][np.arange(rows - 1), indices].all():
        raise ValueError("successor action is illegal under its source mask")
    return rows - 1


def audit_collection(directory, split, *, observation_dim=701, action_dim=1200):
    if split not in ("train", "validation"):
        raise ValueError("only saved train and validation partitions are supported")
    if observation_dim <= 1 or (observation_dim - 1) % len(HOST_FIELDS):
        raise ValueError("expected host observation slots followed by the quadrant")
    directory = Path(directory)
    summary = json.loads((directory / "collection_summary.json").read_text())
    records = sorted((row for row in summary["episode_records"] if row["split"] == split),
                     key=lambda row: row["episode_index"])
    seeds = set()
    steps = 0
    outcomes = {}
    first_escalation_steps = []
    with np.load(directory / f"{split}.npz", allow_pickle=False) as archive:
        if int(archive["count"]) != len(records):
            raise ValueError("collection summary and archive counts differ")
        for i, record in enumerate(records):
            if record["episode_index"] != i or record["seed"] in seeds:
                raise ValueError("inconsistent episode index or duplicate seed within partition")
            seeds.add(record["seed"])
            prefix = f"{i}__"
            episode = {key.removeprefix(prefix): archive[key] for key in archive.files
                       if key.startswith(prefix)}
            count = audit_episode(episode, observation_dim, action_dim)
            if count != record["steps"]:
                raise ValueError("collection summary and replay step counts differ")
            steps += count
            escalation = slice(HOST_FIELDS.index("escalated"), -1, len(HOST_FIELDS))
            first = np.flatnonzero(((episode["values"][1:, escalation] == 1)
                                    & episode["known"][1:, escalation]).any(axis=1)) + 1
            first_escalation_steps.append(int(first[0]) if first.size else None)
            impact = slice(HOST_FIELDS.index("impacted"), -1, len(HOST_FIELDS))
            known_impact = episode["known"][:, impact]
            slot_impact = (
                bool(((episode["values"][:, impact] == 1) & known_impact).any())
                if known_impact.any() else None
            )
            evidence = historical_episode(record, observed_slot_impact=slot_impact)
            for scenario, metrics in evaluate_episode(evidence).items():
                for metric, status in metrics.items():
                    outcomes.setdefault(scenario, {}).setdefault(metric, Counter())[status] += 1
    observed_steps = [step for step in first_escalation_steps if step is not None]
    return {"collection": directory.name, "split": split, "episode_records": len(records),
            "transitions": steps, "seeds": sorted(seeds), "outcome_counts": outcomes,
            "observed_escalation": {
                "successful_episodes": len(observed_steps),
                "success_rate": len(observed_steps) / len(records) if records else None,
                "median_steps_among_successes": float(np.median(observed_steps)) if observed_steps else None,
                "first_observed_step_by_episode_index": first_escalation_steps,
            }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection", type=Path)
    parser.add_argument("split", choices=("train", "validation"))
    args = parser.parse_args()
    print(json.dumps(audit_collection(args.collection, args.split), indent=2))


if __name__ == "__main__":
    main()
