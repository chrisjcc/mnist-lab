#!/usr/bin/env python3
"""Execute a single hyperparameter sweep trial driven by Weights & Biases."""

from __future__ import annotations

import argparse
import datetime
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import wandb

from mnist_pipeline.config import PipelineConfig, load_hydra_config
from mnist_pipeline.reporting import generate_sweep_report
from mnist_pipeline.train import TrainingSummary, train_model
from mnist_pipeline.utils import load_json, save_json, setup_logging

logger = logging.getLogger("run_sweep_trial")

PARAM_MAPPING: dict[str, str] = {
    "learning_rate": "train.lr",
    "lr": "train.lr",
    "train.lr": "train.lr",
    "weight_decay": "train.weight_decay",
    "train.weight_decay": "train.weight_decay",
    "optimizer": "train.optimizer",
    "train.optimizer": "train.optimizer",
    "epochs": "train.epochs",
    "train.epochs": "train.epochs",
    "batch_size": "data.batch_size",
    "data.batch_size": "data.batch_size",
    "dropout": "model.dropout",
    "model.dropout": "model.dropout",
    "hidden_dim": "model.hidden_dim",
    "model.hidden_dim": "model.hidden_dim",
    "model": "model",
    "patch_size": "model.patch_size",
    "model.patch_size": "model.patch_size",
    "embed_dim": "model.embed_dim",
    "model.embed_dim": "model.embed_dim",
    "depth": "model.depth",
    "model.depth": "model.depth",
    "num_heads": "model.num_heads",
    "model.num_heads": "model.num_heads",
    "mlp_ratio": "model.mlp_ratio",
    "model.mlp_ratio": "model.mlp_ratio",
    "attention_dropout": "model.attention_dropout",
    "model.attention_dropout": "model.attention_dropout",
}


def build_hydra_overrides(
    sweep_params: dict[str, Any],
    smoke: bool = False,
    extra_overrides: list[str] | None = None,
) -> list[str]:
    """Translate flat or aliased sweep parameter keys into Hydra dotlist overrides.

    Args:
        sweep_params: Dictionary of hyperparameters from W&B config or CLI.
        smoke: Whether to constrain trial to a fast 1-epoch smoke check.
        extra_overrides: Optional list of additional Hydra overrides.

    Returns:
        List of formatted Hydra CLI override strings (e.g. ['train.lr=0.001']).
    """
    overrides: list[str] = []
    for raw_key, value in sweep_params.items():
        if value is None:
            continue
        cleaned_key = raw_key.lstrip("-")
        target_key = PARAM_MAPPING.get(cleaned_key, cleaned_key)
        # Only process recognized configuration namespaces
        if target_key == "model" or target_key.startswith(
            ("train.", "model.", "data.", "evaluate.", "wandb.", "paths.")
        ):
            overrides.append(f"{target_key}={value}")

    if smoke:
        overrides.append("train.epochs=1")
        overrides.append("train.max_train_batches=2")
        overrides.append("train.max_val_batches=2")
        overrides.append("data.allow_synthetic_fallback=true")

    if extra_overrides:
        overrides.extend(extra_overrides)

    return overrides


def _resolve_wandb_run_mode(run: Any) -> str | None:
    """Resolve the active W&B run mode across wandb SDK versions.

    Args:
        run: Active W&B run object (or None).

    Returns:
        Normalized mode string ('online', 'offline', 'disabled') or None.
    """
    if run is None:
        return None
    settings = getattr(run, "settings", None)
    mode = getattr(settings, "mode", None) or getattr(run, "mode", None)
    if isinstance(mode, str) and mode.lower() in ("online", "offline", "disabled"):
        return mode.lower()
    if getattr(run, "disabled", False):
        return "disabled"
    return "online"


def run_trial(
    cli_args: dict[str, Any] | None = None,
    smoke: bool = False,
    extra_overrides: list[str] | None = None,
) -> TrainingSummary:
    """Execute a single sweep trial and report metrics to Weights & Biases.

    Args:
        cli_args: Optional dictionary of parsed command-line arguments.
        smoke: Whether to run as a fast smoke check.
        extra_overrides: Optional list of raw Hydra overrides.

    Returns:
        TrainingSummary dataclass summarizing trial performance.
    """
    # 1. Initialize or attach to W&B run (smoke trials always stay local/disabled)
    run = None
    owns_run = False
    if not smoke:
        if wandb.run is not None:
            run = wandb.run
        else:
            mode = os.environ.get("WANDB_MODE", "online").lower()
            if mode != "disabled":
                try:
                    run = wandb.init(mode=mode, reinit="return_previous")  # type: ignore[arg-type]
                    owns_run = run is not None
                except Exception as exc:
                    logger.warning(
                        "Could not initialize W&B (%s); continuing in disabled mode.", exc
                    )
                    run = None

    try:
        wandb_config: dict[str, Any] = (
            dict(wandb.config) if (run is not None and wandb.config is not None) else {}
        )

        # Merge CLI arguments (CLI takes precedence if explicitly passed)
        merged_params: dict[str, Any] = {**wandb_config, **(cli_args or {})}

        # 2. Build Hydra overrides
        overrides = build_hydra_overrides(
            merged_params, smoke=smoke, extra_overrides=extra_overrides
        )

        # If W&B run is active, ensure pipeline config reflects active tracking
        run_mode = _resolve_wandb_run_mode(run)
        if run is not None and run_mode in ("online", "offline"):
            overrides.append(f"wandb.mode={run_mode}")

        logger.info("Composing PipelineConfig with sweep overrides: %s", overrides)
        pipeline_cfg: PipelineConfig = load_hydra_config(overrides=overrides)

        # 3. Execute training
        summary: TrainingSummary = train_model(pipeline_cfg)

        # 4. Log summary metrics to W&B
        if run is not None:
            run.summary["best_val_accuracy"] = summary.best_val_accuracy
            run.summary["best_val_loss"] = summary.best_val_loss
            run.summary["best_epoch"] = summary.best_epoch

        logger.info(
            "Trial completed: best_val_acc=%.4f (epoch %d), best_val_loss=%.4f",
            summary.best_val_accuracy,
            summary.best_epoch,
            summary.best_val_loss,
        )

        # 5. Isolate trial artifacts & maintain local sweep ledger
        sweep_id = (
            (cli_args or {}).get("sweep_id")
            or (getattr(run, "sweep_id", None) if run is not None else None)
            or os.environ.get("WANDB_SWEEP_ID")
            or ("smoke_sweep" if smoke else "standalone_sweep")
        )
        run_id = (
            (cli_args or {}).get("run_id")
            or (getattr(run, "id", None) if run is not None else None)
            or os.environ.get("WANDB_RUN_ID")
            or f"trial_{int(time.time() * 1000) % 1000000}"
        )
        run_name = (getattr(run, "name", None) if run is not None else None) or str(run_id)
        sweep_url = getattr(run, "sweep_url", None) if run is not None else None

        trial_dir = Path("artifacts") / "sweeps" / str(sweep_id) / str(run_id)
        trial_dir.mkdir(parents=True, exist_ok=True)

        # Copy trial checkpoint & train history to isolated folder
        ckpt_src = pipeline_cfg.paths.checkpoints_path / "checkpoint_best.pt"
        trial_ckpt = trial_dir / "checkpoint_best.pt"
        if ckpt_src.exists():
            shutil.copy2(ckpt_src, trial_ckpt)

        hist_src = pipeline_cfg.paths.reports_path / "train_history.csv"
        trial_hist = trial_dir / "train_history.csv"
        if hist_src.exists():
            shutil.copy2(hist_src, trial_hist)

        # Record trial entry
        trial_entry: dict[str, Any] = {
            "run_id": str(run_id),
            "run_name": str(run_name),
            "sweep_id": str(sweep_id),
            "params": merged_params,
            "best_val_accuracy": float(summary.best_val_accuracy),
            "best_val_loss": float(summary.best_val_loss),
            "best_epoch": int(summary.best_epoch),
            "total_epochs": len(summary.history),
            "duration_seconds": float(summary.total_training_time_sec),
            "checkpoint_path": str(trial_ckpt),
            "history_path": str(trial_hist) if trial_hist.exists() else None,
            "wandb_url": getattr(run, "url", None) if run is not None else None,
            "wandb_sweep_url": sweep_url,
            "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
        }

        # Update ledger
        ledger_file = Path("artifacts") / "sweeps" / str(sweep_id) / "trials.json"
        existing_trials: list[dict[str, Any]] = []
        existing_sweep_url: str | None = None
        if ledger_file.exists():
            try:
                loaded = load_json(ledger_file)
                if isinstance(loaded, dict):
                    existing_sweep_url = loaded.get("sweep_url")
                    raw_list = loaded.get("trials", [])
                else:
                    raw_list = loaded
                if isinstance(raw_list, list):
                    existing_trials = [t for t in raw_list if t.get("run_id") != run_id]
            except Exception:
                existing_trials = []

        existing_trials.append(trial_entry)
        ledger_payload: dict[str, Any] = {
            "sweep_id": str(sweep_id),
            "sweep_url": sweep_url or existing_sweep_url,
            "updated_at": datetime.datetime.now(datetime.UTC).isoformat(),
            "trials": existing_trials,
        }
        save_json(ledger_payload, ledger_file)
        logger.info("Recorded trial in sweep ledger: %s", ledger_file)

        # Auto-generate / update local sweep report
        try:
            report_path = generate_sweep_report(sweep_id=str(sweep_id))
            logger.info("Updated sweep report at %s", report_path)
        except Exception as exc:
            logger.warning("Could not auto-generate sweep report: %s", exc)

        return summary
    finally:
        if owns_run and run is not None:
            try:
                run.finish()
            except Exception as exc:
                logger.warning("Error while finishing W&B sweep run: %s", exc)


def parse_args(argv: list[str]) -> tuple[dict[str, Any], bool, list[str]]:
    """Parse dynamic command-line arguments passed by wandb agent or user.

    Args:
        argv: Command line arguments list (excluding script name).

    Returns:
        Tuple of (known_param_dict, is_smoke, remaining_overrides).
    """
    parser = argparse.ArgumentParser(description="Execute a single W&B sweep trial.")
    parser.add_argument("--smoke", action="store_true", help="Run fast 1-epoch smoke trial.")
    parser.add_argument("--stage", type=str, default=None, help="Stage name identifier.")
    parser.add_argument("--sweep-id", type=str, default=None, help="Sweep ID identifier.")
    parser.add_argument("--run-id", type=str, default=None, help="Trial run ID identifier.")

    # Known sweep hyperparameter flags
    for key in PARAM_MAPPING:
        flag = f"--{key.lstrip('-')}"
        parser.add_argument(flag, type=str, default=None)

    known, unknown = parser.parse_known_args(argv)
    cli_dict: dict[str, Any] = {}
    for k, v in vars(known).items():
        if v is not None and k not in ("smoke", "stage"):
            # Attempt numeric conversion
            try:
                cli_dict[k] = float(v) if "." in v or "e" in v.lower() else int(v)
            except ValueError:
                cli_dict[k] = v

    extra_overrides: list[str] = [arg for arg in unknown if "=" in arg]
    return cli_dict, known.smoke, extra_overrides


def main() -> None:
    """CLI entrypoint for running a sweep trial."""
    setup_logging(log_file=Path("logs") / "sweep_trial.log")
    cli_dict, smoke, extra_overrides = parse_args(sys.argv[1:])
    run_trial(cli_args=cli_dict, smoke=smoke, extra_overrides=extra_overrides)


if __name__ == "__main__":
    main()
