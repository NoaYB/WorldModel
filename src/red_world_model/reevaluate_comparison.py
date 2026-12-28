"""Read-only corrected offline re-evaluation of existing comparison checkpoints.

Reads ONLY train.npz, validation.npz, existing checkpoints, and (optionally)
the historical comparison report for side-by-side comparison. Never opens
test.npz, never steps an optimizer, never interacts with the simulator, and
never modifies or overwrites historical artifacts.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import uuid

import torch

from red_world_model.data import RedReplay
from red_world_model.diagnostics import diagnose_model, file_hash, load_checkpoint
from attackers.world_model.model import RedModelConfig, RedWorldModel


def _aggregate_group(field_diagnostics: dict, group: str, key: str) -> tuple[float | None, int]:
    rows = [field[group] for field in field_diagnostics.values()]
    total = sum(row["count"] for row in rows if row.get(key) is not None)
    if not total:
        return None, 0
    mean = sum(row["count"] * row[key] for row in rows if row.get(key) is not None) / total
    return float(mean), int(total)


def _summarize_model_split(analysis: dict) -> dict:
    metrics = analysis["metrics"]
    prior = metrics["prior_one_step_observation_prediction"]
    post = metrics["posterior_observation_reconstruction_diagnostic"]
    hist_post = metrics["historical_posterior_all_valid_rows_diagnostic"]
    reward = metrics["prior_one_step_reward_prediction"]
    cont = metrics["prior_continuation_prediction"]
    prior_fields = analysis["field_diagnostics"]
    post_fields = analysis["posterior_field_diagnostics"]

    prior_changed_mae, changed_count = _aggregate_group(prior_fields, "changed", "model_raw_mae")
    prior_unchanged_mae, unchanged_count = _aggregate_group(prior_fields, "unchanged", "model_raw_mae")
    prior_newly_known_mae, newly_known_count = _aggregate_group(prior_fields, "newly_known", "model_raw_mae")
    post_changed_mae, _ = _aggregate_group(post_fields, "changed", "model_raw_mae")
    post_unchanged_mae, _ = _aggregate_group(post_fields, "unchanged", "model_raw_mae")
    post_newly_known_mae, _ = _aggregate_group(post_fields, "newly_known", "model_raw_mae")

    prior_sens = prior["known_mask"]["sensitivity_excluding_never_present_host_slots"]
    post_sens = post["known_mask"]["sensitivity_excluding_never_present_host_slots"]

    prior_bin = prior["values"]["semantic_summaries"]["binary_fields"]
    post_bin = post["values"]["semantic_summaries"]["binary_fields"]
    prior_cat = prior["values"]["semantic_summaries"]["categorical_fields"]
    post_cat = post["values"]["semantic_summaries"]["categorical_fields"]

    return {
        "eligible_row_count": prior["eligible_row_count"],
        "known_value_count": prior["values"]["observed_value_count"],
        "prior_overall_mae_mixed_semantics": prior["values"]["overall_mae_on_known_values"],
        "posterior_matched_overall_mae_mixed_semantics": post["values"]["overall_mae_on_known_values"],
        "historical_posterior_all_valid_row_count": hist_post["eligible_row_count"],
        "historical_posterior_all_valid_known_value_count": hist_post["values"]["observed_value_count"],
        "historical_posterior_all_valid_overall_mae": hist_post["values"]["overall_mae_on_known_values"],
        "binary_known_count": prior_bin["binary_classification"]["count"],
        "prior_binary_raw_mae": prior_bin["raw_scalar_mae"],
        "posterior_matched_binary_raw_mae": post_bin["raw_scalar_mae"],
        "prior_binary_accuracy": prior_bin["binary_classification"]["accuracy"],
        "posterior_matched_binary_accuracy": post_bin["binary_classification"]["accuracy"],
        "prior_binary_f1": prior_bin["binary_classification"]["f1"],
        "posterior_matched_binary_f1": post_bin["binary_classification"]["f1"],
        "prior_binary_balanced_accuracy": prior_bin["binary_classification"]["balanced_accuracy"],
        "posterior_matched_binary_balanced_accuracy": post_bin["binary_classification"]["balanced_accuracy"],
        "categorical_known_count": prior_cat["count"],
        "prior_categorical_raw_mae": prior_cat["raw_scalar_mae"],
        "posterior_matched_categorical_raw_mae": post_cat["raw_scalar_mae"],
        "prior_categorical_accuracy": prior_cat["categorical_accuracy"],
        "posterior_matched_categorical_accuracy": post_cat["categorical_accuracy"],
        "quadrant_count": prior["values"]["quadrant"]["count"],
        "prior_quadrant_raw_mae": prior["values"]["quadrant"]["raw_mae"],
        "prior_quadrant_rounded_mae": prior["values"]["quadrant"]["rounded_mae"],
        "prior_quadrant_categorical_accuracy": prior["values"]["quadrant"]["categorical_accuracy"],
        "posterior_matched_quadrant_raw_mae": post["values"]["quadrant"]["raw_mae"],
        "posterior_matched_quadrant_rounded_mae": post["values"]["quadrant"]["rounded_mae"],
        "posterior_matched_quadrant_categorical_accuracy": post["values"]["quadrant"]["categorical_accuracy"],
        "knownness_full_count": prior["known_mask"]["count"],
        "prior_knownness_full_brier": prior["known_mask"]["brier"],
        "posterior_matched_knownness_full_brier": post["known_mask"]["brier"],
        "historical_posterior_all_valid_knownness_count": hist_post["known_mask"]["count"],
        "historical_posterior_all_valid_knownness_brier": hist_post["known_mask"]["brier"],
        "knownness_present_slots_count": prior_sens["count"],
        "knownness_present_host_slot_count": prior_sens["present_host_slot_count"],
        "knownness_never_present_host_slot_count": prior_sens["never_present_host_slot_count"],
        "knownness_excluded_never_present_entries": prior_sens["excluded_never_present_entries"],
        "knownness_excluded_never_present_fraction": prior_sens["excluded_never_present_fraction"],
        "prior_knownness_present_slots_brier_sensitivity": prior_sens["brier"],
        "posterior_matched_knownness_present_slots_brier_sensitivity": post_sens["brier"],
        "changed_count": changed_count,
        "prior_changed_raw_mae": prior_changed_mae,
        "posterior_matched_changed_raw_mae": post_changed_mae,
        "unchanged_count": unchanged_count,
        "prior_unchanged_raw_mae": prior_unchanged_mae,
        "posterior_matched_unchanged_raw_mae": post_unchanged_mae,
        "newly_known_count": newly_known_count,
        "prior_newly_known_raw_mae": prior_newly_known_mae,
        "posterior_matched_newly_known_raw_mae": post_newly_known_mae,
        "reward_count": reward["count"],
        "prior_reward_mae": reward["mae_native_reward"],
        "continuation_count": cont["count"],
        "continuation_terminated_count": cont["terminated"],
        "continuation_brier": cont["brier"],
        "full_split_prior_forecast_loss": analysis["full_split_prior_loss"]["prior_forecast_loss"],
    }


def _summarize_persistence_split(analysis: dict) -> dict:
    metrics = analysis["metrics"]
    pers = metrics["persistence_observation_baseline"]
    reward = metrics["prior_one_step_reward_prediction"]
    fields = analysis["field_diagnostics"]

    changed_mae, changed_count = _aggregate_group(fields, "changed", "persistence_raw_mae")
    unchanged_mae, unchanged_count = _aggregate_group(fields, "unchanged", "persistence_raw_mae")
    newly_known_mae, newly_known_count = _aggregate_group(fields, "newly_known", "persistence_raw_mae")
    sens = pers["known_mask"]["sensitivity_excluding_never_present_host_slots"]
    bin_sum = pers["values"]["semantic_summaries"]["binary_fields"]
    cat_sum = pers["values"]["semantic_summaries"]["categorical_fields"]

    return {
        "eligible_row_count": pers["eligible_row_count"],
        "known_value_count": pers["values"]["observed_value_count"],
        "prior_overall_mae_mixed_semantics": pers["values"]["overall_mae_on_known_values"],
        "posterior_matched_overall_mae_mixed_semantics": None,
        "historical_posterior_all_valid_row_count": None,
        "historical_posterior_all_valid_known_value_count": None,
        "historical_posterior_all_valid_overall_mae": None,
        "binary_known_count": bin_sum["binary_classification"]["count"],
        "prior_binary_raw_mae": bin_sum["raw_scalar_mae"],
        "posterior_matched_binary_raw_mae": None,
        "prior_binary_accuracy": bin_sum["binary_classification"]["accuracy"],
        "posterior_matched_binary_accuracy": None,
        "prior_binary_f1": bin_sum["binary_classification"]["f1"],
        "posterior_matched_binary_f1": None,
        "prior_binary_balanced_accuracy": bin_sum["binary_classification"]["balanced_accuracy"],
        "posterior_matched_binary_balanced_accuracy": None,
        "categorical_known_count": cat_sum["count"],
        "prior_categorical_raw_mae": cat_sum["raw_scalar_mae"],
        "posterior_matched_categorical_raw_mae": None,
        "prior_categorical_accuracy": cat_sum["categorical_accuracy"],
        "posterior_matched_categorical_accuracy": None,
        "quadrant_count": pers["values"]["quadrant"]["count"],
        "prior_quadrant_raw_mae": pers["values"]["quadrant"]["raw_mae"],
        "prior_quadrant_rounded_mae": pers["values"]["quadrant"]["rounded_mae"],
        "prior_quadrant_categorical_accuracy": pers["values"]["quadrant"]["categorical_accuracy"],
        "posterior_matched_quadrant_raw_mae": None,
        "posterior_matched_quadrant_rounded_mae": None,
        "posterior_matched_quadrant_categorical_accuracy": None,
        "knownness_full_count": pers["known_mask"]["count"],
        "prior_knownness_full_brier": pers["known_mask"]["brier"],
        "posterior_matched_knownness_full_brier": None,
        "historical_posterior_all_valid_knownness_count": None,
        "historical_posterior_all_valid_knownness_brier": None,
        "knownness_present_slots_count": sens["count"],
        "knownness_present_host_slot_count": sens["present_host_slot_count"],
        "knownness_never_present_host_slot_count": sens["never_present_host_slot_count"],
        "knownness_excluded_never_present_entries": sens["excluded_never_present_entries"],
        "knownness_excluded_never_present_fraction": sens["excluded_never_present_fraction"],
        "prior_knownness_present_slots_brier_sensitivity": sens["brier"],
        "posterior_matched_knownness_present_slots_brier_sensitivity": None,
        "changed_count": changed_count,
        "prior_changed_raw_mae": changed_mae,
        "posterior_matched_changed_raw_mae": None,
        "unchanged_count": unchanged_count,
        "prior_unchanged_raw_mae": unchanged_mae,
        "posterior_matched_unchanged_raw_mae": None,
        "newly_known_count": newly_known_count,
        "prior_newly_known_raw_mae": newly_known_mae,
        "posterior_matched_newly_known_raw_mae": None,
        "reward_count": reward["count"],
        "prior_reward_mae": reward["zero_prediction_baseline_mae"],
        "continuation_count": None,
        "continuation_terminated_count": None,
        "continuation_brier": None,
        "full_split_prior_forecast_loss": None,
    }


def _extract_historical_comparison(historical_report: dict, corrected_splits: dict) -> dict:
    """Compare historical report numbers against corrected definitions."""
    mapping = {
        "shared_start": lambda rep, s: rep["reference"][s]["metrics"],
        "arm_a_final": lambda rep, s: rep["arms"]["baseline"]["final"][s]["metrics"],
        "arm_b_final": lambda rep, s: rep["arms"]["prior_loss"]["final"][s]["metrics"],
    }
    comparison = {}
    for split in ("train", "validation"):
        split_comp = {}
        for name, getter in mapping.items():
            hist = getter(historical_report, split)
            corr = corrected_splits[split][name]["metrics"]
            hist_prior = hist["prior_one_step_observation_prediction"]
            hist_post = hist["posterior_observation_reconstruction_diagnostic"]
            corr_prior = corr["prior_one_step_observation_prediction"]
            corr_post = corr["posterior_observation_reconstruction_diagnostic"]
            corr_hist_post = corr["historical_posterior_all_valid_rows_diagnostic"]
            split_comp[name] = {
                "prior_overall_mae": {
                    "historical": hist_prior["values"]["overall_mae_on_known_values"],
                    "corrected": corr_prior["values"]["overall_mae_on_known_values"],
                    "delta": corr_prior["values"]["overall_mae_on_known_values"] - hist_prior["values"]["overall_mae_on_known_values"],
                    "denominator": corr_prior["values"]["observed_value_count"],
                    "reason": "Identical eligible forecast rows and raw MAE definition.",
                },
                "posterior_overall_mae": {
                    "historical_all_valid_rows": hist_post["values"]["overall_mae_on_known_values"],
                    "historical_known_count": hist_post["values"]["observed_value_count"],
                    "corrected_matched_rows": corr_post["values"]["overall_mae_on_known_values"],
                    "corrected_known_count": corr_post["values"]["observed_value_count"],
                    "preserved_historical_check": corr_hist_post["values"]["overall_mae_on_known_values"],
                    "delta_matched_minus_historical": corr_post["values"]["overall_mae_on_known_values"] - hist_post["values"]["overall_mae_on_known_values"],
                    "reason": (
                        "Historical posterior uses all valid rows. Matched posterior "
                        "uses the same eligible transition rows as the prior."
                    ),
                },
                "prior_quadrant_mae": {
                    "historical_rounded_mae": hist_prior["values"]["quadrant"]["mae"],
                    "corrected_raw_mae": corr_prior["values"]["quadrant"]["raw_mae"],
                    "corrected_rounded_mae": corr_prior["values"]["quadrant"]["rounded_mae"],
                    "count": corr_prior["values"]["quadrant"]["count"],
                    "reason": (
                        "Historical quadrant['mae'] rounded predictions before computing MAE; "
                        "corrected report separates raw_mae (consistent with pooled MAE) "
                        "from rounded_mae (matching historical quadrant['mae'])."
                    ),
                },
                "posterior_quadrant_mae": {
                    "historical_rounded_mae": hist_post["values"]["quadrant"]["mae"],
                    "historical_count": hist_post["values"]["quadrant"]["count"],
                    "corrected_raw_mae": corr_post["values"]["quadrant"]["raw_mae"],
                    "corrected_rounded_mae": corr_post["values"]["quadrant"]["rounded_mae"],
                    "count": corr_post["values"]["quadrant"]["count"],
                    "reason": (
                        "Matched posterior uses eligible transition rows. Rounded MAE "
                        "applies historical rounding on those rows; raw MAE uses scalars directly."
                    ),
                },
                "prior_knownness_brier": {
                    "historical_full_vector": hist_prior["known_mask"]["brier"],
                    "corrected_full_vector": corr_prior["known_mask"]["brier"],
                    "full_vector_count": corr_prior["known_mask"]["count"],
                    "sensitivity_present_slots": corr_prior["known_mask"]["sensitivity_excluding_never_present_host_slots"]["brier"],
                    "present_slots_count": corr_prior["known_mask"]["sensitivity_excluding_never_present_host_slots"]["count"],
                    "reason": (
                        "Primary full-vector Brier is unchanged; sensitivity Brier excludes "
                        "never-present host slots in the evaluated split."
                    ),
                },
                "posterior_knownness_brier": {
                    "historical_all_valid_full_vector": hist_post["known_mask"]["brier"],
                    "historical_all_valid_count": hist_post["known_mask"]["count"],
                    "corrected_matched_full_vector": corr_post["known_mask"]["brier"],
                    "corrected_matched_count": corr_post["known_mask"]["count"],
                    "sensitivity_present_slots": corr_post["known_mask"]["sensitivity_excluding_never_present_host_slots"]["brier"],
                    "present_slots_count": corr_post["known_mask"]["sensitivity_excluding_never_present_host_slots"]["count"],
                    "reason": (
                        "Matched posterior excludes reset frames from knownness denominator; "
                        "sensitivity Brier additionally excludes never-present host slots."
                    ),
                },
            }
        comparison[split] = split_comp
    return comparison


def reevaluate_checkpoints(
    *,
    shared_start_checkpoint: Path,
    arm_a_checkpoint: Path,
    arm_b_checkpoint: Path,
    dataset_dir: Path,
    output_root: Path,
    historical_report_path: Path | None = None,
    seed: int = 20311119,
    secondary_seed: int | None = 20261119,
) -> tuple[Path, dict]:
    """Run read-only corrected offline evaluation on train/validation splits only."""
    torch.set_num_threads(1)
    dataset_dir = Path(dataset_dir)
    checkpoints = {
        "shared_start": Path(shared_start_checkpoint),
        "arm_a_final": Path(arm_a_checkpoint),
        "arm_b_final": Path(arm_b_checkpoint),
    }
    input_paths = {
        **{name: path for name, path in checkpoints.items()},
        "train": dataset_dir / "train.npz",
        "validation": dataset_dir / "validation.npz",
    }
    if historical_report_path is not None:
        input_paths["historical_report"] = Path(historical_report_path)

    hashes_before = {name: file_hash(path) for name, path in input_paths.items()}
    replays = {
        split: RedReplay.load(input_paths[split])
        for split in ("train", "validation")
    }

    models = {}
    checkpoint_meta = {}
    for name, path in checkpoints.items():
        saved = load_checkpoint(path)
        with torch.random.fork_rng(devices=[]):
            model = RedWorldModel(RedModelConfig(**saved["model_config"]))
        model.load_state_dict(saved["model"], strict=True)
        model.eval()
        models[name] = model
        checkpoint_meta[name] = {
            "path": str(path),
            "update": saved.get("update"),
            "model_config": model.config_dict(),
            "saved_config_keys": sorted(saved["model_config"].keys()),
        }

    def evaluate_all_at_seed(eval_seed: int) -> tuple[dict, dict]:
        detailed = {}
        summary = {}
        for split, replay in replays.items():
            detailed[split] = {}
            summary[split] = {}
            for name, model in models.items():
                analysis = diagnose_model(model, replay, seed=eval_seed)
                detailed[split][name] = analysis
                summary[split][name] = _summarize_model_split(analysis)
            summary[split]["persistence_and_zero_reward"] = _summarize_persistence_split(
                detailed[split]["shared_start"]
            )
        return detailed, summary

    primary_detailed, primary_summary = evaluate_all_at_seed(seed)
    secondary_summary = None
    if secondary_seed is not None and secondary_seed != seed:
        _, secondary_summary = evaluate_all_at_seed(secondary_seed)

    historical_comparison = None
    if historical_report_path is not None:
        hist_report = json.loads(Path(historical_report_path).read_text())
        historical_comparison = _extract_historical_comparison(hist_report, primary_detailed)

    hashes_after = {name: file_hash(path) for name, path in input_paths.items()}
    if hashes_before != hashes_after:
        raise AssertionError("existing evaluation inputs were modified during read-only evaluation")

    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        git_commit = None

    output_dir = Path(output_root) / f"corrected-evaluation-{uuid.uuid4().hex[:12]}"
    output_dir.mkdir(parents=True, exist_ok=False)

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "scope": "read-only offline corrected evaluation; train/validation only; no training, no simulator, no test",
        "primary_inference_seed": seed,
        "secondary_inference_seed": secondary_seed,
        "checkpoints": checkpoint_meta,
        "dataset_dir": str(dataset_dir),
        "input_sha256": hashes_before,
        "inputs_unchanged": True,
        "test_opened": False,
        "optimizer_updates": 0,
        "actor_critic_updates": 0,
        "simulator_steps": 0,
        "summary_tables": primary_summary,
        "secondary_seed_summary_tables": secondary_summary,
        "historical_vs_corrected": historical_comparison,
        "detailed_splits": primary_detailed,
    }

    with (output_dir / "corrected_evaluation_report.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    if historical_comparison is not None:
        with (output_dir / "historical_vs_corrected_comparison.json").open("x") as stream:
            json.dump(historical_comparison, stream, indent=2, allow_nan=False)

    for split, rows in primary_summary.items():
        fieldnames = ["model"] + list(next(iter(rows.values())).keys())
        with (output_dir / f"{split}_corrected_summary.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            for model_name, values in rows.items():
                writer.writerow({"model": model_name, **values})

    return output_dir, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-start", required=True, type=Path)
    parser.add_argument("--arm-a", required=True, type=Path)
    parser.add_argument("--arm-b", required=True, type=Path)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--historical-report", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20311119)
    parser.add_argument("--secondary-seed", type=int, default=20261119)
    args = parser.parse_args()
    output_dir, report = reevaluate_checkpoints(
        shared_start_checkpoint=args.shared_start,
        arm_a_checkpoint=args.arm_a,
        arm_b_checkpoint=args.arm_b,
        dataset_dir=args.dataset_dir,
        output_root=args.output_root,
        historical_report_path=args.historical_report,
        seed=args.seed,
        secondary_seed=args.secondary_seed,
    )
    print(json.dumps({
        "output_dir": str(output_dir),
        "primary_inference_seed": report["primary_inference_seed"],
        "secondary_inference_seed": report["secondary_inference_seed"],
        "inputs_unchanged": report["inputs_unchanged"],
        "test_opened": report["test_opened"],
        "optimizer_updates": report["optimizer_updates"],
        "simulator_steps": report["simulator_steps"],
    }, indent=2))


if __name__ == "__main__":
    main()
