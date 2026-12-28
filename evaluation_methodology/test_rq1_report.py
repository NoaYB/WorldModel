import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from evaluation_methodology.rq1_report import REQUIRED_PROTOCOL, compare


def records(wm_counts, ppo_counts, *, margin=.05):
    protocol = {field: f"synthetic-{field}" for field in REQUIRED_PROTOCOL}
    protocol.update(network_hosts=15, learner_role="red", horizon=12, training_steps=100,
                    comparison_design="system_level")
    pairs = [f"pair-{i}" for i in range(len(wm_counts))]
    scenarios = [f"scenario-{i}" for i in range(4)]
    study = dict(schema_version=1, evidence_kind="synthetic", protocol=protocol, pair_ids=pairs,
                 scenario_ids=scenarios, bootstrap_seed=172, bootstrap_draws=1000,
                 minimum_pairs_for_interval=8, practical_margin=margin)
    artifacts = []
    for arm, counts, representation in (
        ("world_model", wm_counts, "synthetic-vector"), ("gnn_ppo", ppo_counts, "synthetic-graph")
    ):
        runs = []
        for seed, (pair, count) in enumerate(zip(pairs, counts)):
            rows = [dict(scenario_id=scenario, observed_steps=12, window_complete=True,
                         first_escalation_step=j + 1 if j < count else None)
                    for j, scenario in enumerate(scenarios)]
            runs.append(dict(pair_id=pair, run_id=f"{arm}-{pair}", training_seed=seed,
                             training_steps=100, code_revision="synthetic-rev",
                             config_digest="synthetic-config", checkpoint_digest="synthetic-checkpoint",
                             episodes=rows))
        artifacts.append(dict(arm=arm, evidence_kind="synthetic", protocol=protocol.copy(),
                              representation=representation, runs=runs))
    return study, *artifacts


class RQ1ReportTests(unittest.TestCase):
    def test_negative_finding_and_deterministic_interval(self):
        inputs = records([0, 1] * 4, [4] * 8)
        report = compare(*inputs)
        self.assertEqual(report, compare(*inputs))
        effect = report["world_model_minus_gnn_ppo"]
        self.assertEqual(effect["finding"], "favors_gnn_ppo")
        self.assertEqual(effect["point_estimate"], -.875)
        self.assertEqual(report["arms"]["world_model"]["conditional_median_first_step"], 1)

    def test_interval_crosses_margin(self):
        result = compare(*records([0, 4] * 4, [2] * 8))
        self.assertEqual(result["world_model_minus_gnn_ppo"]["finding"], "inconclusive_interval")

    def test_detects_practical_similarity_and_world_model_advantage(self):
        for counts, control, margin, expected in (
            ([1, 3] * 4, [2] * 8, .3, "within_practical_margin"),
            ([3, 4] * 4, [0] * 8, .05, "favors_world_model"),
        ):
            result = compare(*records(counts, control, margin=margin))
            self.assertEqual(result["world_model_minus_gnn_ppo"]["finding"], expected)

    def test_small_and_degenerate_samples(self):
        for size, expected in ((2, "insufficient_run_pairs"), (8, "degenerate_bootstrap")):
            result = compare(*records([0] * size, [0] * size))
            effect = result["world_model_minus_gnn_ppo"]
            self.assertEqual(effect["finding"], f"inconclusive_{expected}")
            self.assertIsNone(effect["paired_run_bootstrap_95_interval"])
            self.assertIsNone(result["arms"]["world_model"]["conditional_median_first_step"])

    def test_unknown_trace_produces_bounds(self):
        study, wm, ppo = records([0], [0])
        wm["runs"][0]["episodes"][0].update(window_complete=False, observed_steps=5)
        result = compare(study, wm, ppo)
        self.assertEqual(result["arms"]["world_model"]["unknown"], 1)
        effect = result["world_model_minus_gnn_ppo"]
        self.assertEqual(effect["missing_outcome_bounds"], [0, .25])
        self.assertEqual(effect["finding"], "inconclusive_incomplete_outcomes")

    def test_rejects_mismatches_and_invalid_rows(self):
        for change, message in (
            (lambda wm: wm["protocol"].update(horizon=11), "protocol"),
            (lambda wm: wm["runs"][0].update(training_steps=99), "budget"),
            (lambda wm: wm["runs"][0]["episodes"].pop(), "missing planned scenarios"),
            (lambda wm: wm["runs"][0]["episodes"].append(wm["runs"][0]["episodes"][0]), "duplicate"),
            (lambda wm: wm["runs"][0]["episodes"][0].update(first_escalation_step=13), "event step"),
        ):
            with self.subTest(message=message):
                study, wm, ppo = records([0], [0])
                change(wm)
                with self.assertRaisesRegex(ValueError, message):
                    compare(study, wm, ppo)

    def test_controlled_comparison_requires_matching_representation(self):
        study, wm, ppo = records([1], [0])
        for source in (study, wm, ppo):
            source["protocol"]["comparison_design"] = "representation_controlled"
        with self.assertRaisesRegex(ValueError, "matching representations"):
            compare(study, wm, ppo)

    def test_cli_records_input_digests(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for name, payload in zip(("study", "wm", "ppo"), records([1], [0])):
                path = Path(directory) / f"{name}.json"
                path.write_text(json.dumps(payload), encoding="utf-8")
                paths.append(str(path))
            command = [sys.executable, "-B", "-m", "evaluation_methodology.rq1_report", *paths]
            output = subprocess.check_output(command, text=True)
        self.assertEqual(len(json.loads(output)["input_sha256"]), 3)


if __name__ == "__main__":
    unittest.main()
