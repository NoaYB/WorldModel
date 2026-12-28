"""Compare independently supplied, completed 15-host RQ1 episode summaries."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from statistics import mean, median

ARMS = ("world_model", "gnn_ppo")
REQUIRED_PROTOCOL = (
    "evaluation_manifest", "environment_revision", "network_digest",
    "defender_config_digest", "endpoint_definition", "information_contract",
    "reward_contract", "budget_definition", "comparison_design",
)


def read_json(path):
    raw = Path(path).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def unique_ids(values, label):
    if (not isinstance(values, list) or not values
            or any(not isinstance(value, str) or not value.strip() for value in values)
            or len(set(values)) != len(values)):
        raise ValueError(f"{label} must be a nonempty list of unique string IDs")
    return values


def positive_integer(value, label):
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def index_arm(artifact, arm, protocol, pairs, scenarios):
    if artifact["arm"] != arm or artifact["protocol"] != protocol:
        raise ValueError(f"{arm} arm label or protocol does not match")
    if not isinstance(artifact["representation"], str) or not artifact["representation"].strip():
        raise ValueError(f"{arm} requires a representation identifier")
    runs = {}
    for run in artifact["runs"]:
        pair_id = run["pair_id"]
        if pair_id not in pairs or pair_id in runs:
            raise ValueError(f"{arm} has an unexpected or duplicate pair ID: {pair_id}")
        if run["training_steps"] != protocol["training_steps"]:
            raise ValueError(f"{arm}/{pair_id} has a mismatched training budget")
        for field in ("run_id", "code_revision", "config_digest", "checkpoint_digest"):
            if not isinstance(run[field], str) or not run[field].strip():
                raise ValueError(f"{arm}/{pair_id} is missing {field}")
        if type(run["training_seed"]) is not int:
            raise ValueError(f"{arm}/{pair_id} requires an integer training seed")
        for field in ("wall_seconds", "peak_memory_bytes"):
            value = run.get(field)
            if value is not None and (
                type(value) not in (int, float) or not math.isfinite(value) or value < 0
            ):
                raise ValueError(f"{arm}/{pair_id} has invalid {field}")
        episodes = {}
        for row in run["episodes"]:
            scenario = row["scenario_id"]
            if scenario not in scenarios or scenario in episodes:
                raise ValueError(f"{arm}/{pair_id} has unexpected or duplicate scenario {scenario}")
            steps = positive_integer(row["observed_steps"], "observed_steps")
            event = row["first_escalation_step"]
            complete = row["window_complete"]
            if steps > protocol["horizon"] or type(complete) is not bool:
                raise ValueError(f"{arm}/{pair_id}/{scenario} has an invalid window")
            if event is not None and (type(event) is not int or not 1 <= event <= steps):
                raise ValueError(f"{arm}/{pair_id}/{scenario} has an invalid event step")
            episodes[scenario] = row
        if episodes.keys() != set(scenarios):
            raise ValueError(f"{arm}/{pair_id} is missing planned scenarios")
        runs[pair_id] = (run, episodes)
    if runs.keys() != set(pairs):
        raise ValueError(f"{arm} is missing planned run pairs")
    for key in ("run_id", "training_seed"):
        if len({run[key] for run, _ in runs.values()}) != len(pairs):
            raise ValueError(f"{arm} repeats {key} across independent pairs")
    return runs


def summarize(rows):
    events = sorted(row["first_escalation_step"] for row in rows
                    if row["first_escalation_step"] is not None)
    known_no_event = sum(row["window_complete"] and row["first_escalation_step"] is None
                         for row in rows)
    count = len(rows)
    unknown = count - len(events) - known_no_event
    return {
        "episodes": count, "escalated": len(events), "no_escalation": known_no_event,
        "unknown": unknown,
        "escalation_rate": len(events) / count if not unknown else None,
        "failure_rate": known_no_event / count if not unknown else None,
        "escalation_rate_bounds": [len(events) / count, (len(events) + unknown) / count],
        "conditional_median_first_step": median(events) if events else None,
    }


def paired_interval(differences, draws, seed):
    rng = random.Random(seed)
    estimates = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(draws))
    return [estimates[math.floor((draws - 1) * .025)],
            estimates[math.ceil((draws - 1) * .975)]]


def compare(study, world_model, gnn_ppo):
    protocol = study["protocol"]
    if (study["schema_version"] != 1 or protocol["network_hosts"] != 15
            or protocol["learner_role"] != "red"):
        raise ValueError("schema v1 requires Red evaluation in a 15-host network")
    for key in REQUIRED_PROTOCOL:
        if not isinstance(protocol[key], str) or not protocol[key].strip():
            raise ValueError(f"protocol requires {key}")
    if protocol["comparison_design"] not in ("system_level", "representation_controlled"):
        raise ValueError("invalid comparison_design")
    if study["evidence_kind"] not in ("synthetic", "experimental"):
        raise ValueError("invalid evidence_kind")
    if any(artifact["evidence_kind"] != study["evidence_kind"]
           for artifact in (world_model, gnn_ppo)):
        raise ValueError("evidence_kind does not match across inputs")
    if (protocol["comparison_design"] == "representation_controlled"
            and world_model["representation"] != gnn_ppo["representation"]):
        raise ValueError("representation-controlled comparison requires matching representations")
    positive_integer(protocol["horizon"], "horizon")
    positive_integer(protocol["training_steps"], "training_steps")
    pairs = unique_ids(study["pair_ids"], "pair_ids")
    scenarios = unique_ids(study["scenario_ids"], "scenario_ids")
    min_pairs = positive_integer(study["minimum_pairs_for_interval"], "minimum_pairs_for_interval")
    draws = positive_integer(study["bootstrap_draws"], "bootstrap_draws")
    margin = study["practical_margin"]
    seed = study["bootstrap_seed"]
    if min_pairs < 2 or draws < 1000 or type(seed) is not int:
        raise ValueError("require at least two run pairs, 1000 draws, and an integer seed")
    if type(margin) not in (int, float) or not 0 <= margin < 1:
        raise ValueError("practical_margin must be in [0, 1)")

    indexed = {
        arm: index_arm(artifact, arm, protocol, pairs, scenarios)
        for arm, artifact in zip(ARMS, (world_model, gnn_ppo))
    }
    summaries = {}
    for arm, runs in indexed.items():
        summaries[arm] = summarize([row for _, episodes in runs.values() for row in episodes.values()])
    paired_results = []
    for pair in pairs:
        result = {"pair_id": pair}
        for arm in ARMS:
            run, episodes = indexed[arm][pair]
            result[arm] = {
                **summarize(list(episodes.values())),
                "provenance": {key: value for key, value in run.items() if key != "episodes"},
            }
        paired_results.append(result)

    wm, ppo = (summaries[arm] for arm in ARMS)
    wm_low, wm_high = wm["escalation_rate_bounds"]
    ppo_low, ppo_high = ppo["escalation_rate_bounds"]
    interval = None
    point = None
    if wm["unknown"] or ppo["unknown"]:
        finding = "inconclusive_incomplete_outcomes"
    else:
        differences = [pair["world_model"]["escalation_rate"] - pair["gnn_ppo"]["escalation_rate"]
                       for pair in paired_results]
        point = mean(differences)
        if len(pairs) < min_pairs:
            finding = "inconclusive_insufficient_run_pairs"
        elif len(set(differences)) == 1:
            finding = "inconclusive_degenerate_bootstrap"
        else:
            interval = paired_interval(differences, draws, seed)
            low, high = interval
            if low > margin:
                finding = "favors_world_model"
            elif high < -margin:
                finding = "favors_gnn_ppo"
            elif low > -margin and high < margin:
                finding = "within_practical_margin"
            else:
                finding = "inconclusive_interval"

    return {
        "report_schema_version": 1, "study": study, "arms": summaries,
        "run_pairs": paired_results,
        "representations": {arm: artifact["representation"]
                            for arm, artifact in zip(ARMS, (world_model, gnn_ppo))},
        "world_model_minus_gnn_ppo": {
            "point_estimate": point, "missing_outcome_bounds": [wm_low - ppo_high, wm_high - ppo_low],
            "paired_run_bootstrap_95_interval": interval, "finding": finding,
            "inference_scope": "independent matched run pairs, conditional on the fixed scenario panel",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("world_model", type=Path)
    parser.add_argument("gnn_ppo", type=Path)
    args = parser.parse_args()
    try:
        inputs = {key: read_json(path) for key, path in vars(args).items()}
        report = compare(*(inputs[key][0] for key in ("study", *ARMS)))
        report["input_sha256"] = {key: result[1] for key, result in inputs.items()}
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"Invalid input: {error}\n")


if __name__ == "__main__":
    main()
