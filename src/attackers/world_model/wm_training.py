"""Approved CPU-only Red World Model fitting pilot; no policy updates."""
from __future__ import annotations

from datetime import datetime, timezone
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import uuid

import numpy as np
import torch
from torch.nn import functional as F

from online.wm_step import WorldModelStepper
from red_world_model.data import RedReplay
from attackers.world_model.model import RedModelConfig, RedWorldModel, tensor_batch
from red_world_model.validation_metrics import batch_all_episodes, score_model


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prior_forecast_loss(model: RedWorldModel, replay: RedReplay, *, seed: int) -> dict:
    """One-step prior forecast loss; posterior reconstruction is not selection data.

    Predeclared score: known-value SmoothL1 + known-mask BCE + native-reward
    two-hot CE. Continuation BCE is added only when both continuation classes
    occur; this 50-step pilot has truncations but no true terminations, so the
    continuation head cannot be fairly ranked and is excluded from selection.
    """
    if not replay.episodes:
        raise ValueError("empty replay cannot be used for validation")
    batch = batch_all_episodes(replay)
    batch = {key: value.to("cpu") for key, value in batch.items()}
    model.eval()
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(seed)
        post, prior = model.observe(batch)
        b, t, fields = batch["values"].shape
        valid = batch["valid"].bool().reshape(-1)
        forecast_valid = batch["valid"].bool().clone()
        forecast_valid[:, 0] = False  # reset frame has no preceding transition
        forecast_valid = forecast_valid.reshape(-1)
        known = batch["known"].bool().reshape(-1, fields)
        target = batch["values"].float().reshape(-1, fields)
        pred = model.observation_head(prior.feat)
        known_logits = model.known_head(prior.feat)
        obs_mask = known & forecast_valid[:, None]
        observation = ((F.smooth_l1_loss(pred, target, reduction="none")
                        * obs_mask.float()).sum() / obs_mask.sum().clamp_min(1))
        known_mask = forecast_valid[:, None].expand_as(known)
        known_loss = ((F.binary_cross_entropy_with_logits(
            known_logits, known.float(), reduction="none") * known_mask.float()).sum()
            / known_mask.sum().clamp_min(1))

        reward_valid = forecast_valid & batch["reward_valid"].bool().reshape(-1)
        reward_target = batch["reward"].float().reshape(-1)
        reward = model.reward_head.loss(prior.feat, reward_target, valid=reward_valid)
        cont_target = batch["cont"].float().reshape(-1)
        cont_labels = cont_target[reward_valid]
        cont_informative = bool(cont_labels.numel() and
                                (cont_labels == 0).any() and (cont_labels == 1).any())
        if cont_informative:
            continuation = model.cont_head.loss(
                prior.feat, cont_target, valid=reward_valid)
        else:
            continuation = torch.zeros((), dtype=pred.dtype)
        terms = {"observation_smooth_l1": float(observation),
                 "known_mask_bce": float(known_loss),
                 "native_reward_two_hot_ce": float(reward),
                 "continuation_bce": float(continuation) if cont_informative else None}
        score = float(observation + known_loss + reward + continuation)
        if not np.isfinite(score) or not all(
                np.isfinite(value) for value in terms.values() if value is not None):
            raise FloatingPointError("non-finite prior forecast validation loss")
    return {"prior_forecast_loss": score, "terms": terms,
            "episodes": len(replay.episodes),
            "forecast_transitions": int(forecast_valid.sum()),
            "true_termination_examples": int((cont_labels == 0).sum()) if cont_labels.numel() else 0,
            "time_limit_or_continuation_examples": int((cont_labels == 1).sum()) if cont_labels.numel() else 0,
            "continuation_in_checkpoint_selection": cont_informative}


@dataclass(frozen=True)
class SelectedCheckpoint:
    path: Path
    update: int
    validation_loss: float


class ValidationCheckpointSelector:
    """Selection owns validation only; seal the decision before test is opened."""

    def __init__(self, model, validation: RedReplay, path: Path, *, seed: int,
                 input_hashes: dict):
        self.model, self.validation, self.path = model, validation, Path(path)
        if self.path.exists():
            raise FileExistsError(self.path)
        if set(input_hashes) != {"train", "validation"}:
            raise ValueError("checkpoint selection accepts train/validation hashes only")
        self.seed, self.input_hashes = seed, dict(input_hashes)
        self.history = []
        self.best_loss = float("inf")
        self.best_update = None
        self._sealed = False

    def consider(self, update: int):
        if self._sealed:
            raise RuntimeError("checkpoint selection already sealed")
        result = prior_forecast_loss(self.model, self.validation,
                                     seed=self.seed + 50_000)
        self.history.append({"update": update, **result})
        if result["prior_forecast_loss"] < self.best_loss:
            self.best_loss = result["prior_forecast_loss"]
            self.best_update = update
            # May replace only this selector's own newly created checkpoint.
            mode = "xb" if len(self.history) == 1 else "wb"
            with self.path.open(mode) as stream:
                torch.save({"format": 1, "model_config": self.model.config_dict(),
                            "model": self.model.state_dict(), "update": update,
                            "validation_prior_forecast_loss": self.best_loss,
                            "seed": self.seed, "input_sha256": self.input_hashes}, stream)

    def seal(self) -> SelectedCheckpoint:
        if self.best_update is None or not self.path.is_file():
            raise RuntimeError("no validation checkpoint was selected")
        self._sealed = True
        return SelectedCheckpoint(self.path, self.best_update, self.best_loss)


def fit_world_model(
    dataset_dir: Path,
    output_root: Path,
    *,
    updates: int = 200,
    validation_interval: int = 20,
    batch_size: int = 4,
    seed: int = 20261119,
    warmup_steps: int = 20,
) -> tuple[Path, dict]:
    """Fit on train.npz, choose using validation.npz, then test once.

    The test archive is intentionally not opened until a selected checkpoint
    has been saved. Actor-Critic/Red policy updates are never invoked.
    """
    if updates != 200 or validation_interval != 20 or batch_size != 4 or warmup_steps != 20:
        raise ValueError("this approved pilot is fixed at 200 updates, every-20 validation, batch 4, warmup 20")
    dataset_dir, output_root = Path(dataset_dir), Path(output_root)
    train_path, validation_path, test_path = (
        dataset_dir / "train.npz", dataset_dir / "validation.npz",
        dataset_dir / "test.npz")
    for path in (train_path, validation_path, test_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    # Freeze only train/validation inputs before fitting. Test bytes are not
    # opened at all until the checkpoint-selection gate is closed.
    input_hashes = {"train": sha256(train_path),
                    "validation": sha256(validation_path)}
    train = RedReplay.load(train_path)
    validation = RedReplay.load(validation_path)
    if len(train.episodes) != 20 or len(validation.episodes) != 5:
        raise ValueError("approved pilot requires exactly 20 train and 5 validation episodes")
    train_seeds = set(json.loads((dataset_dir / "plan.json").read_text())
                      ["split_seeds"]["train"])
    val_seeds = set(json.loads((dataset_dir / "plan.json").read_text())
                    ["split_seeds"]["validation"])
    test_seeds = set(json.loads((dataset_dir / "plan.json").read_text())
                     ["split_seeds"]["test"])
    if train_seeds & val_seeds or train_seeds & test_seeds or val_seeds & test_seeds:
        raise ValueError("episode seeds overlap across train/validation/test")
    if len(test_seeds) != 5 or len(train_seeds) != 20 or len(val_seeds) != 5:
        raise ValueError("frozen pilot plan has unexpected split seed counts")

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    first = train.episodes[0]
    config = RedModelConfig(observation_dim=first["values"].shape[-1],
                            action_dim=first["mask"].shape[-1])
    model = RedWorldModel(config)
    stepper = WorldModelStepper(model, lr=3e-4, weight_decay=1e-4,
                                grad_clip=1.0, device="cpu",
                                warmup_steps=warmup_steps)

    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = output_root / f"red-vector15-wm-fit-{uuid.uuid4().hex[:12]}"
    run_dir.mkdir(exist_ok=False)
    configuration = {
        "status": "RUNNING",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "network": "15-host-network.yaml",
        "representation": "vector",
        "training_policy_data_source": "fixed_legal_random_collection_for_dynamics_learning_only",
        "train_episodes": 20,
        "validation_episodes": 5,
        "test_episodes": 5,
        "seed": seed,
        "updates": updates,
        "validation_interval": validation_interval,
        "batch_size_episodes": batch_size,
        "learning_rate": 3e-4,
        "weight_decay": 1e-4,
        "warmup_steps": warmup_steps,
        "grad_clip": 1.0,
        "checkpoint_selection": "minimum deterministic validation prior_forecast_loss",
        "selection_loss": "one_step_prior known-value SmoothL1 + known-mask BCE + native reward two-hot CE; continuation included only with both labels",
        "native_red_reward": "reward_decoy_hits",
        "valid_targets": "servers",
        "task_success": "successful_impact_on_real_non_decoy_server",
        "blue_policy": "new-alert-decoy-v1",
        "blue_response_budget": 3,
        "actor_critic_updates": 0,
        "imagination_horizon": 1,
        "input_sha256": input_hashes,
        "model_config": config.__dict__,
    }
    with (run_dir / "configuration.json").open("x") as stream:
        json.dump(configuration, stream, indent=2, sort_keys=True)
        stream.write("\n")

    training_history = []
    best_path = run_dir / "best_model.pt"
    selector = ValidationCheckpointSelector(model, validation, best_path,
                                            seed=seed, input_hashes=input_hashes)

    # Treat random initialization as update 0; a training run must be allowed
    # to retain it if none of the fitted checkpoints improves the declared score.
    selector.consider(0)
    for update in range(1, updates + 1):
        batch = tensor_batch(train.sample(rng, batch_size))
        logs = stepper.step(batch)
        if not all(np.isfinite(value) for value in logs.values()):
            raise FloatingPointError(f"non-finite training log at update {update}")
        training_history.append({"update": update, **logs})
        if update % validation_interval == 0:
            selector.consider(update)

    selected_checkpoint = selector.seal()
    best_update = selected_checkpoint.update
    best_loss = selected_checkpoint.validation_loss

    # Only now hash and deserialize the held-out test split, once, after model
    # and checkpoint selection are fully complete.
    test_hash_before = sha256(test_path)
    test = RedReplay.load(test_path)
    if len(test.episodes) != 5:
        raise ValueError("approved pilot requires exactly 5 held-out test episodes")
    saved = torch.load(selected_checkpoint.path, map_location="cpu", weights_only=False)
    selected = RedWorldModel(RedModelConfig(**saved["model_config"]))
    selected.load_state_dict(saved["model"])
    selected.eval()
    test_loss = prior_forecast_loss(selected, test, seed=seed + 100_000)
    test_metrics = score_model(selected, test, seed=seed + 100_001)
    test_hash_after = sha256(test_path)
    if test_hash_after != test_hash_before:
        raise AssertionError("held-out test archive changed during training")
    input_hashes["test"] = test_hash_before

    report = {
        "status": "COMPLETED_WM_ONLY_PILOT",
        "scope": "15-host Vector world-model fitting; not Red policy training",
        "selected_update": best_update,
        "selected_validation_prior_forecast_loss": best_loss,
        "validation_history": selector.history,
        "final_train_update_loss": training_history[-1]["loss"],
        "best_checkpoint_training_loss": (None if best_update == 0 else
                           training_history[best_update - 1]["loss"]),
        "training_history": training_history,
        "test_prior_forecast_loss_once_after_selection": test_loss,
        "test_prediction_metrics_once_after_selection": test_metrics,
        "actor_critic_updates": 0,
        "red_policy_effectiveness": "NOT_EVALUATED",
        "multi_step_imagination": "NOT_RUN_FUTURE_LEGAL_MASKS_UNAVAILABLE",
        "test_archive_sha256_before_after_equal": test_hash_before == test_hash_after,
        "test_opened_after_checkpoint_selection": True,
        "input_sha256": input_hashes,
    }
    with (run_dir / "report.json").open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    configuration["status"] = "COMPLETED"
    with (run_dir / "configuration_final.json").open("x") as stream:
        json.dump(configuration, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return run_dir, report


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20261119)
    args = parser.parse_args()
    if args.output_root is None:
        args.output_root = Path(__file__).resolve().parents[2] / "outputs" / "red_world_model" / "training"
    run_dir, report = fit_world_model(args.dataset_dir, args.output_root,
                                      seed=args.seed)
    print(json.dumps({"run_dir": str(run_dir), "status": report["status"],
                      "selected_update": report["selected_update"],
                      "validation_loss": report["selected_validation_prior_forecast_loss"],
                      "test_loss": report["test_prior_forecast_loss_once_after_selection"],
                      "actor_critic_updates": report["actor_critic_updates"]},
                     sort_keys=True))


if __name__ == "__main__":
    main()
