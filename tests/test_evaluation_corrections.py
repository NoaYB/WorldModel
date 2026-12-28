"""Regression tests for corrected offline Red World Model evaluation metrics.

Pure synthetic fixtures plus read-only checks on historical checkpoint formats.
No simulator interactions, no model training, no optimizer steps, and no
test-archive access.
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

from models.rssm import State, _stack
from red_world_model.comparison_report import comparison_tables
from red_world_model.data import RedReplay
from red_world_model.diagnostics import compare_fields, diagnose_model, load_checkpoint
from red_world_model.model import RedModelConfig, RedWorldModel
from red_world_model.reevaluate_comparison import reevaluate_checkpoints
from red_world_model.validation_metrics import (
    batch_all_episodes,
    eligible_forecast_steps,
    score_model,
)


def make_episode(length: int, host_slots: int = 4, *, action_dim: int = 3) -> dict:
    dim = host_slots * 7 + 1
    values = np.zeros((length, dim), dtype=np.float32)
    known = np.zeros((length, dim), dtype=np.bool_)
    # By default make host slot 0 and quadrant known on all steps.
    known[:, :7] = True
    known[:, -1] = True
    values[:, 0] = 1.0  # type
    values[:, -1] = 2.0  # quadrant
    valid = np.ones(length, dtype=np.bool_)
    reward_valid = np.ones(length, dtype=np.bool_)
    reward_valid[0] = False
    return {
        "values": values,
        "known": known,
        "valid": valid,
        "reward_valid": reward_valid,
        "reward": np.zeros(length, dtype=np.float32),
        "cont": np.ones(length, dtype=np.float32),
        "terminated": np.zeros(length, dtype=np.bool_),
        "truncated": np.zeros(length, dtype=np.bool_),
        "mask": np.ones((length, action_dim), dtype=np.bool_),
        "action": np.zeros((length, action_dim), dtype=np.float32),
    }


class FixedPredictionModel(nn.Module):
    """Deterministic test double returning distinct prior and posterior outputs."""

    def __init__(self, prior_obs: torch.Tensor, post_obs: torch.Tensor,
                 prior_known_logits: torch.Tensor | None = None,
                 post_known_logits: torch.Tensor | None = None):
        super().__init__()
        self._prior_obs = prior_obs.float()
        self._post_obs = post_obs.float()
        self._prior_known = (
            torch.zeros_like(prior_obs) if prior_known_logits is None
            else prior_known_logits.float()
        )
        self._post_known = (
            torch.zeros_like(post_obs) if post_known_logits is None
            else post_known_logits.float()
        )
        self.rssm = SimpleNamespace(
            cfg=SimpleNamespace(free_nats=1.0),
            kl_stats=lambda post, prior, valid=None: {
                "kl_raw": 0.5,
                "kl_below_free": 1.0,
                "post_entropy": 1.2,
                "prior_entropy": 1.3,
            },
        )

    def observe(self, batch):
        b, t, dim = batch["values"].shape
        prior_feat = torch.cat([
            self._prior_obs.reshape(b * t, dim),
            self._prior_known.reshape(b * t, dim),
        ], dim=-1)
        post_feat = torch.cat([
            self._post_obs.reshape(b * t, dim),
            self._post_known.reshape(b * t, dim),
        ], dim=-1)
        return SimpleNamespace(feat=post_feat), SimpleNamespace(feat=prior_feat)

    def observation_head(self, feat):
        dim = feat.shape[-1] // 2
        return feat[:, :dim]

    def known_head(self, feat):
        dim = feat.shape[-1] // 2
        return feat[:, dim:]

    def reward_head(self, feat):
        return torch.zeros(feat.shape[0])

    def cont_head(self, feat):
        return torch.ones(feat.shape[0])


class EvaluationCorrectionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_matched_prior_posterior_eligibility_and_preserved_historical_metric(self):
        ep = make_episode(length=4, host_slots=2)
        # Poison reset frame (t=0) values so historical posterior differs sharply
        # from matched posterior, while matched prior/posterior stay identical.
        ep["values"][0, :7] = 100.0
        ep["values"][0, -1] = 100.0
        ep["known"][0, 7:14] = True  # host slot 1 known ONLY at reset!
        replay = RedReplay()
        replay.episodes = [ep]
        batch = batch_all_episodes(replay)

        prior_pred = batch["values"].clone()
        prior_pred[:, 1:] += 0.2
        post_pred = batch["values"].clone()
        post_pred[:, 1:] += 0.1
        post_pred[:, 0] = 0.0  # huge error ONLY on reset frame

        model = FixedPredictionModel(prior_pred, post_pred)
        res = score_model(model, replay, seed=11)

        prior = res["prior_one_step_observation_prediction"]
        post_matched = res["posterior_observation_reconstruction_diagnostic"]
        post_hist = res["historical_posterior_all_valid_rows_diagnostic"]
        pers = res["persistence_observation_baseline"]
        summary = res["matched_prior_vs_posterior_summary"]

        # Exact same eligible rows and denominators across prior, matched posterior, persistence.
        self.assertEqual(prior["eligible_row_count"], 3)
        self.assertEqual(post_matched["eligible_row_count"], 3)
        self.assertEqual(pers["eligible_row_count"], 3)
        self.assertTrue(prior["matched_to_prior_rows"])
        self.assertTrue(post_matched["matched_to_prior_rows"])
        self.assertFalse(post_hist["matched_to_prior_rows"])
        self.assertTrue(post_hist["includes_reset_frames"])
        self.assertEqual(post_hist["reset_frame_count"], 1)

        # Known values denominator: 3 steps * (7 host-0 fields + 1 quadrant) = 24.
        self.assertEqual(prior["values"]["observed_value_count"], 24)
        self.assertEqual(post_matched["values"]["observed_value_count"], 24)
        self.assertEqual(pers["values"]["observed_value_count"], 24)
        # Historical posterior adds reset frame's 15 known targets (slots 0 & 1 + quadrant).
        self.assertEqual(post_hist["values"]["observed_value_count"], 39)
        self.assertEqual(post_hist["extra_known_targets_vs_matched"], 15)

        self.assertAlmostEqual(prior["values"]["overall_mae_on_known_values"], 0.2, places=6)
        self.assertAlmostEqual(post_matched["values"]["overall_mae_on_known_values"], 0.1, places=6)
        self.assertGreater(post_hist["values"]["overall_mae_on_known_values"], 10.0)
        self.assertAlmostEqual(summary["prior_minus_posterior_overall_mae"], 0.1, places=6)

        # Reset-only slot 1 must NOT contaminate matched knownness sensitivity slots!
        self.assertEqual(
            prior["known_mask"]["sensitivity_excluding_never_present_host_slots"]["present_host_slot_indices"],
            [0],
        )
        self.assertEqual(
            post_matched["known_mask"]["sensitivity_excluding_never_present_host_slots"]["present_host_slot_indices"],
            [0],
        )
        self.assertEqual(
            pers["known_mask"]["sensitivity_excluding_never_present_host_slots"]["present_host_slot_indices"],
            [0],
        )
        self.assertEqual(
            post_hist["known_mask"]["sensitivity_excluding_never_present_host_slots"]["present_host_slot_indices"],
            [0, 1],
        )

    def test_episode_boundaries_and_invalid_rows_excluded(self):
        # Episode 0: terminated at t=2, with stale valid=True rows at t=3,4.
        ep0 = make_episode(length=5, host_slots=1)
        ep0["terminated"][2] = True
        ep0["values"][3:, :] = 9999.0
        ep0["reward"][3:] = 9999.0
        ep0["reward_valid"][3:] = True

        # Episode 1: invalid hole at t=2 -> t=2 AND t=3 (invalid predecessor) excluded,
        # while t=1 and t=4 (valid with valid predecessor t=3) remain eligible.
        ep1 = make_episode(length=5, host_slots=1)
        ep1["valid"][2] = False
        ep1["values"][2:4, :] = 8888.0
        ep1["reward"][2:4] = 8888.0

        # Episode 2: truncated at t=1, stale rows at t=2..4.
        ep2 = make_episode(length=5, host_slots=1)
        ep2["truncated"][1] = True
        ep2["values"][2:, :] = 7777.0

        replay = RedReplay()
        replay.episodes = [ep0, ep1, ep2]
        batch = batch_all_episodes(replay)
        eligible = eligible_forecast_steps(batch)
        expected = torch.tensor([
            [False, True, True, False, False],  # terminal step t=2 kept; t=3,4 dropped
            [False, True, False, False, True],  # invalid t=2 and successor t=3 dropped
            [False, True, False, False, False], # truncated step t=1 kept; t=2..4 dropped
        ])
        self.assertTrue(torch.equal(eligible, expected))

        # Perfect predictions on eligible rows, zeros elsewhere -> MAE must be exactly 0.
        pred = torch.zeros_like(batch["values"])
        pred[eligible] = batch["values"][eligible]
        model = FixedPredictionModel(pred, pred)
        res = score_model(model, replay, seed=5)
        self.assertEqual(res["one_step_forecast_observations"], 5)
        self.assertEqual(res["prior_one_step_observation_prediction"]["values"]["overall_mae_on_known_values"], 0.0)
        self.assertEqual(res["posterior_observation_reconstruction_diagnostic"]["values"]["overall_mae_on_known_values"], 0.0)
        self.assertEqual(res["prior_one_step_reward_prediction"]["count"], 5)
        self.assertEqual(res["prior_one_step_reward_prediction"]["mae_native_reward"], 0.0)

        # compare_fields must obey the exact same boundary and invalid-row mask.
        fields = compare_fields(pred, batch)
        self.assertEqual(fields["quadrant"]["all_known"]["count"], 5)
        self.assertEqual(fields["quadrant"]["all_known"]["model_raw_mae"], 0.0)

    def test_unknown_value_masking_excludes_values_but_keeps_knownness(self):
        ep = make_episode(length=3, host_slots=2)
        # Host slot 1 is unknown on all frames, poisoned with extreme values.
        ep["known"][:, 7:14] = False
        ep["values"][:, 7:14] = 1e6
        # Also mark one field of slot 0 unknown at t=2 and poison it.
        ep["known"][2, 2] = False  # scanned
        ep["values"][2, 2] = -1e6

        replay = RedReplay()
        replay.episodes = [ep]
        batch = batch_all_episodes(replay)
        pred = torch.zeros_like(batch["values"])
        pred[:, :, 0] = 1.0  # type
        pred[:, :, -1] = 2.0  # quadrant
        # Knownness logits: high positive where known, high negative where unknown.
        known_logits = torch.where(batch["known"], torch.tensor(10.0), torch.tensor(-10.0))
        model = FixedPredictionModel(pred, pred, known_logits, known_logits)
        res = score_model(model, replay, seed=1)

        obs = res["prior_one_step_observation_prediction"]["values"]
        known = res["prior_one_step_observation_prediction"]["known_mask"]
        # Eligible rows: t=1,2 (2 rows). Known values: t=1 has 8, t=2 has 7 -> 15 total.
        self.assertEqual(obs["observed_value_count"], 15)
        self.assertAlmostEqual(obs["overall_mae_on_known_values"], 0.0, places=6)
        self.assertEqual(obs["fields"]["scanned"]["count"], 1)  # only t=1 known

        # Knownness includes all 2 * 15 = 30 entries in full vector.
        self.assertEqual(known["count"], 30)
        self.assertEqual(known["known_positive"], 15)
        self.assertEqual(known["unknown_or_padding"], 15)
        self.assertLess(known["brier"], 1e-6)

    def test_raw_vs_rounded_quadrant_mae_and_categorical_separation(self):
        ep = make_episode(length=5, host_slots=1)
        ep["values"][1:, -1] = [1.0, 2.0, 3.0, 4.0]
        ep["values"][1:, 0] = [1.0, 1.0, 2.0, 2.0]
        replay = RedReplay()
        replay.episodes = [ep]
        batch = batch_all_episodes(replay)

        pred = batch["values"].clone()
        # Predict [1.4, 2.4, 2.6, 3.6] -> all round to exact truth [1, 2, 3, 4],
        # so raw_mae = 0.4, rounded_mae = 0.0, categorical_accuracy = 1.0!
        pred[0, 1:, -1] = torch.tensor([1.4, 2.4, 2.6, 3.6])
        # For type: predict [1.4, 1.6, 2.0, 1.4] -> rounds to [1, 2, 2, 1]: 2/4 exact,
        # raw errors = [0.4, 0.6, 0.0, 0.6] -> raw_mae = 0.4;
        # rounded errors = [0, 1, 0, 1] -> rounded_mae = 0.5.
        pred[0, 1:, 0] = torch.tensor([1.4, 1.6, 2.0, 1.4])

        model = FixedPredictionModel(pred, pred)
        res = score_model(model, replay, seed=2)
        quad = res["prior_one_step_observation_prediction"]["values"]["quadrant"]
        typ = res["prior_one_step_observation_prediction"]["values"]["fields"]["type"]
        cat_sum = res["prior_one_step_observation_prediction"]["values"]["semantic_summaries"]["categorical_fields"]

        self.assertNotIn("mae", quad)  # no ambiguous quadrant['mae']
        self.assertEqual(quad["count"], 4)
        self.assertAlmostEqual(quad["raw_mae"], 0.4, places=6)
        self.assertAlmostEqual(quad["rounded_mae"], 0.0, places=6)
        self.assertAlmostEqual(quad["categorical_accuracy"], 1.0, places=6)
        self.assertEqual(quad["exact_match_count"], 4)
        self.assertEqual(quad["class_counts"], {"1": 1, "2": 1, "3": 1, "4": 1})
        self.assertEqual(quad["observed_class_count"], 4)

        self.assertEqual(typ["count"], 4)
        self.assertAlmostEqual(typ["raw_mae"], 0.4, places=6)
        self.assertAlmostEqual(typ["rounded_mae"], 0.5, places=6)
        self.assertAlmostEqual(typ["categorical_accuracy"], 0.5, places=6)
        self.assertEqual(typ["class_counts"], {"1": 2, "2": 2})

        self.assertEqual(cat_sum["count"], 8)
        self.assertAlmostEqual(cat_sum["raw_scalar_mae"], 0.4, places=6)
        self.assertAlmostEqual(cat_sum["rounded_scalar_mae"], 0.25, places=6)
        self.assertAlmostEqual(cat_sum["categorical_accuracy"], 0.75, places=6)

        # Diagnostics compare_fields must also separate raw vs rounded quadrant MAE.
        diag = compare_fields(pred, batch)
        self.assertAlmostEqual(diag["quadrant"]["all_known"]["model_raw_mae"], 0.4, places=6)
        self.assertAlmostEqual(diag["quadrant"]["all_known"]["model_rounded_mae"], 0.0, places=6)
        self.assertAlmostEqual(diag["quadrant"]["all_known"]["model_categorical_accuracy"], 1.0, places=6)

    def test_knownness_denominators_full_vs_present_slot_sensitivity(self):
        # 10 host slots (71 features), only slots 0 and 2 ever known (2 present, 8 never-present).
        ep = make_episode(length=3, host_slots=10)
        ep["known"][:, 14:21] = True  # host slot 2 also known
        replay = RedReplay()
        replay.episodes = [ep]
        batch = batch_all_episodes(replay)

        # Constant p=0.5 everywhere on present slots, p=0.0 on never-present slots.
        # Full vector: 2 eligible rows * 71 = 142 entries.
        # Present slots + quadrant: 2 * (2*7 + 1) = 30 entries.
        # Excluded never-present entries: 2 * (8*7) = 112 entries (112/142).
        logits = torch.full_like(batch["values"], -20.0)
        logits[:, :, :7] = 0.0      # p=0.5 on slot 0 -> squared error 0.25
        logits[:, :, 14:21] = 0.0   # p=0.5 on slot 2 -> squared error 0.25
        logits[:, :, -1] = 0.0      # p=0.5 on quadrant -> squared error 0.25

        model = FixedPredictionModel(batch["values"], batch["values"], logits, logits)
        res = score_model(model, replay, seed=0)
        km = res["prior_one_step_observation_prediction"]["known_mask"]
        sens = km["sensitivity_excluding_never_present_host_slots"]

        self.assertEqual(km["scope"], "full_observation_vector")
        self.assertEqual(km["count"], 142)
        self.assertAlmostEqual(km["brier"], 30 * 0.25 / 142, places=6)

        self.assertTrue(sens["is_sensitivity_analysis"])
        self.assertEqual(sens["total_host_slots"], 10)
        self.assertEqual(sens["present_host_slot_count"], 2)
        self.assertEqual(sens["never_present_host_slot_count"], 8)
        self.assertEqual(sens["present_host_slot_indices"], [0, 2])
        self.assertEqual(sens["excluded_never_present_entries"], 112)
        self.assertAlmostEqual(sens["excluded_never_present_fraction"], 112 / 142, places=6)
        self.assertEqual(sens["count"], 30)
        self.assertAlmostEqual(sens["brier"], 0.25, places=6)

    def test_binary_metrics_and_empty_or_single_class_handling(self):
        # Episode 1: single-class negative field (impacted=0), single-class positive (sweeped=1),
        # mixed class (scanned=[1, 0, 1, 0]).
        ep = make_episode(length=5, host_slots=1)
        ep["values"][1:, 1] = [1, 1, 1, 1]  # sweeped: all positive
        ep["values"][1:, 2] = [1, 0, 1, 0]  # scanned: 2 pos, 2 neg
        ep["values"][1:, 6] = [0, 0, 0, 0]  # impacted: all negative
        ep["known"][1:, 5] = False          # escalated: empty (0 known)
        replay = RedReplay()
        replay.episodes = [ep]
        batch = batch_all_episodes(replay)

        pred = torch.zeros_like(batch["values"])
        pred[0, 1:, 1] = torch.tensor([0.9, 0.8, 0.2, 0.7])  # sweeped: 3 TP, 1 FN
        pred[0, 1:, 2] = torch.tensor([0.8, 0.9, 0.2, 0.1])  # scanned: 1 TP, 1 FP, 1 FN, 1 TN
        pred[0, 1:, 6] = torch.tensor([0.1, 0.2, 0.1, 0.3])  # impacted: 0 TP, 0 FP, 4 TN, 0 FN

        model = FixedPredictionModel(pred, pred)
        res = score_model(model, replay, seed=0)
        fields = res["prior_one_step_observation_prediction"]["values"]["fields"]

        # Mixed class: scanned -> TP=1, FP=1, TN=1, FN=1 -> acc=0.5, prec=0.5, rec=0.5, f1=0.5, bal_acc=0.5
        sc = fields["scanned"]["binary_classification"]
        self.assertTrue(sc["both_classes_present"])
        self.assertEqual((sc["true_positive"], sc["false_positive"], sc["true_negative"], sc["false_negative"]),
                         (1, 1, 1, 1))
        self.assertAlmostEqual(sc["precision"], 0.5, places=6)
        self.assertAlmostEqual(sc["recall"], 0.5, places=6)
        self.assertAlmostEqual(sc["f1"], 0.5, places=6)
        self.assertAlmostEqual(sc["balanced_accuracy"], 0.5, places=6)

        # Single-class all-negative: impacted -> recall/f1/balanced_accuracy must be None!
        imp = fields["impacted"]["binary_classification"]
        self.assertFalse(imp["both_classes_present"])
        self.assertEqual(imp["positive_count"], 0)
        self.assertEqual(imp["negative_count"], 4)
        self.assertEqual(imp["accuracy"], 1.0)
        self.assertEqual(imp["specificity"], 1.0)
        self.assertIsNone(imp["recall"])
        self.assertIsNone(imp["precision"])
        self.assertIsNone(imp["f1"])
        self.assertIsNone(imp["balanced_accuracy"])

        # Single-class all-positive: sweeped -> specificity/balanced_accuracy must be None!
        sw = fields["sweeped"]["binary_classification"]
        self.assertFalse(sw["both_classes_present"])
        self.assertEqual(sw["positive_count"], 4)
        self.assertEqual(sw["negative_count"], 0)
        self.assertAlmostEqual(sw["recall"], 0.75, places=6)
        self.assertIsNone(sw["specificity"])
        self.assertIsNone(sw["balanced_accuracy"])

        # Empty field: escalated -> count=0 and all rates None.
        esc = fields["escalated"]
        self.assertEqual(esc["count"], 0)
        self.assertIsNone(esc["raw_mae"])
        self.assertIsNone(esc["binary_classification"]["accuracy"])

        # Reset-only episode (length=1): zero eligible forecast rows, no division by zero.
        reset_only = RedReplay()
        reset_only.episodes = [make_episode(length=1, host_slots=1)]
        ro_batch = batch_all_episodes(reset_only)
        ro_model = FixedPredictionModel(ro_batch["values"], ro_batch["values"])
        ro_res = score_model(ro_model, reset_only, seed=0)
        self.assertEqual(ro_res["one_step_forecast_observations"], 0)
        self.assertIsNone(ro_res["prior_one_step_observation_prediction"]["values"]["overall_mae_on_known_values"])
        self.assertIsNone(ro_res["prior_one_step_observation_prediction"]["known_mask"]["brier"])
        self.assertIsNone(ro_res["prior_one_step_observation_prediction"]["known_mask"]["sensitivity_excluding_never_present_host_slots"]["brier"])
        self.assertIsNone(ro_res["rssm_prior_posterior_dynamics"]["matched_forecast_rows"]["kl_raw"])

    def test_deterministic_evaluation_and_no_state_mutation(self):
        cfg = RedModelConfig(observation_dim=15, action_dim=3, embed_dim=8,
                             deter_dim=8, groups=2, classes=3, hidden=12)
        torch.manual_seed(99)
        model = RedWorldModel(cfg)
        model.train(True)
        before = {k: v.detach().clone() for k, v in model.state_dict().items()}

        replay = RedReplay()
        replay.episodes = [make_episode(length=4, host_slots=2), make_episode(length=3, host_slots=2)]

        torch.manual_seed(1)
        first = diagnose_model(model, replay, seed=20311119)
        torch.manual_seed(999999)
        second = diagnose_model(model, replay, seed=20311119)

        self.assertEqual(first, second)
        self.assertTrue(model.training)
        for key, value in before.items():
            torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)

    def test_historical_checkpoint_formats_and_readonly_reevaluation(self):
        cfg = RedModelConfig(observation_dim=15, action_dim=3, embed_dim=8,
                             deter_dim=8, groups=2, classes=3, hidden=12)
        torch.manual_seed(7)
        model = RedWorldModel(cfg)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # 1) Historical format-1 best_model.pt WITHOUT prior_prediction_weight
            legacy_cfg = model.config_dict()
            legacy_cfg.pop("prior_prediction_weight")
            legacy_path = root / "legacy_best_model.pt"
            torch.save({"format": 1, "model_config": legacy_cfg,
                        "model": model.state_dict(), "update": 200}, legacy_path)

            # 2) Full final_checkpoint.pt WITH numpy_rng and python_rng
            arm_a_path = root / "arm_a_final.pt"
            arm_b_path = root / "arm_b_final.pt"
            rng_payload = {
                "model_config": model.config_dict(),
                "model": model.state_dict(),
                "update": 200,
                "torch_rng": torch.get_rng_state(),
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
            }
            torch.save(rng_payload, arm_a_path)
            arm_b_cfg = {**model.config_dict(), "prior_prediction_weight": 1.0}
            torch.save({**rng_payload, "model_config": arm_b_cfg}, arm_b_path)

            # Verify load_checkpoint handles both formats cleanly.
            loaded_legacy = load_checkpoint(legacy_path)
            loaded_final = load_checkpoint(arm_a_path)
            self.assertNotIn("prior_prediction_weight", loaded_legacy["model_config"])
            self.assertEqual(loaded_final["update"], 200)

            # Save train/validation archives ONLY (no test.npz present!).
            for split in ("train", "validation"):
                r = RedReplay()
                r.episodes = [make_episode(length=4, host_slots=2) for _ in range(2)]
                r.save(root / f"{split}.npz")

            out_dir, report = reevaluate_checkpoints(
                shared_start_checkpoint=legacy_path,
                arm_a_checkpoint=arm_a_path,
                arm_b_checkpoint=arm_b_path,
                dataset_dir=root,
                output_root=root / "outputs",
                seed=20311119,
                secondary_seed=20261119,
            )
            self.assertFalse(report["test_opened"])
            self.assertTrue(report["inputs_unchanged"])
            self.assertEqual(report["optimizer_updates"], 0)
            self.assertEqual(report["simulator_steps"], 0)
            self.assertTrue((out_dir / "corrected_evaluation_report.json").is_file())
            self.assertTrue((out_dir / "train_corrected_summary.csv").is_file())
            self.assertTrue((out_dir / "validation_corrected_summary.csv").is_file())

    def test_comparison_report_backward_compatible_with_historical_quadrant_schema(self):
        # Simulate a historical report.json whose quadrant dict only had 'mae' and no sensitivity key.
        hist_analysis = {
            "metrics": {
                "prior_one_step_observation_prediction": {
                    "values": {
                        "overall_mae_on_known_values": 0.16,
                        "observed_value_count": 100,
                        "quadrant": {"count": 10, "mae": 0.70, "rounded_accuracy": 0.4},
                    },
                    "known_mask": {"count": 700, "brier": 0.02},
                },
                "posterior_observation_reconstruction_diagnostic": {
                    "values": {"overall_mae_on_known_values": 0.15},
                },
                "persistence_observation_baseline": {
                    "values": {
                        "overall_mae_on_known_values": 0.01,
                        "observed_value_count": 100,
                        "quadrant": {"count": 10, "mae": 0.08, "rounded_accuracy": 0.9},
                    },
                    "known_mask": {"count": 700, "brier": 0.002},
                },
                "prior_one_step_reward_prediction": {
                    "mae_native_reward": 2.2,
                    "zero_prediction_baseline_mae": 2.4,
                },
            },
            "field_diagnostics": {
                "type": {"all_known": {"count": 10, "model_mae": 0.1, "persistence_mae": 0.0},
                         "changed": {"count": 0, "model_mae": None, "persistence_mae": None},
                         "unchanged": {"count": 10, "model_mae": 0.1, "persistence_mae": 0.0},
                         "newly_known": {"count": 2, "model_mae": 0.1, "persistence_mae": 1.0,
                                         "model_accuracy": 1.0, "persistence_accuracy": 0.0}},
                "scanned": {"all_known": {"count": 10, "model_mae": 0.2, "persistence_mae": 0.0,
                                          "positive_count": 2, "true_positive": 1, "false_positive": 0},
                            "changed": {"count": 1, "model_mae": 0.5, "persistence_mae": 1.0, "model_accuracy": 1.0},
                            "unchanged": {"count": 9, "model_mae": 0.1, "persistence_mae": 0.0},
                            "newly_known": {"count": 0, "model_mae": None, "persistence_mae": None}},
                "discovered": {"all_known": {"count": 10, "model_mae": 0.2, "persistence_mae": 0.0,
                                             "positive_count": 1, "true_positive": 0, "false_positive": 0},
                               "changed": {"count": 1, "model_mae": 0.8, "persistence_mae": 1.0, "model_accuracy": 0.0},
                               "unchanged": {"count": 9, "model_mae": 0.1, "persistence_mae": 0.0},
                               "newly_known": {"count": 0, "model_mae": None, "persistence_mae": None}},
            },
        }
        report = {
            "status": "COMPLETED",
            "reference": {"train": hist_analysis, "validation": hist_analysis},
            "arms": {
                arm: {
                    kind: {"train": hist_analysis, "validation": hist_analysis}
                    for kind in ("selected", "final")
                }
                for arm in ("baseline", "prior_loss")
            },
        }
        tables = comparison_tables(report)
        row = tables["validation"]["prior_loss_selected"]
        self.assertEqual(row["quadrant_rounded_mae"], 0.70)
        self.assertIsNone(row["quadrant_raw_mae"])
        self.assertIsNone(row["posterior_matched_observation_mae"])

    def test_rssm_stack_docstring_and_batch_major_flattening(self):
        self.assertIn("batch-major", (_stack.__doc__ or "").lower())
        self.assertNotIn("time-major flattened", (_stack.__doc__ or "").lower())
        # Verify [T=3] of [B=2, 1] flattens batch-major: [b0_t0, b0_t1, b0_t2, b1_t0, b1_t1, b1_t2]
        states = [
            State(
                deter=torch.tensor([[10.0 + t], [20.0 + t]]),
                stoch=torch.zeros(2, 1, 2),
                logits=torch.zeros(2, 1, 2),
            )
            for t in range(3)
        ]
        stacked = _stack(states)
        self.assertEqual(stacked.deter.squeeze(-1).tolist(), [10.0, 11.0, 12.0, 20.0, 21.0, 22.0])


if __name__ == "__main__":
    unittest.main()
