"""Unit tests for W&B hyperparameter sweep trial runner and translation utilities."""

from __future__ import annotations

from typing import Any

import pytest
from scripts.run_sweep_trial import build_hydra_overrides, parse_args, run_trial

from mnist_pipeline.config import load_hydra_config


def test_build_hydra_overrides_alias_translation() -> None:
    sweep_params: dict[str, Any] = {
        "learning_rate": 0.0005,
        "dropout": 0.35,
        "batch_size": 64,
        "optimizer": "adamw",
        "weight_decay": 1e-4,
        "epochs": 3,
        "unknown_flag": "ignored",
    }
    overrides = build_hydra_overrides(sweep_params)

    assert "train.lr=0.0005" in overrides
    assert "model.dropout=0.35" in overrides
    assert "data.batch_size=64" in overrides
    assert "train.optimizer=adamw" in overrides
    assert "train.weight_decay=0.0001" in overrides
    assert "train.epochs=3" in overrides
    assert not any("unknown_flag" in o for o in overrides)


def test_build_hydra_overrides_smoke_mode() -> None:
    overrides = build_hydra_overrides({"learning_rate": 0.001}, smoke=True)
    assert "train.lr=0.001" in overrides
    assert "train.epochs=1" in overrides
    assert "train.max_train_batches=2" in overrides
    assert "train.max_val_batches=2" in overrides
    assert "data.allow_synthetic_fallback=true" in overrides


def test_parse_args_converts_numeric_and_extracts_smoke() -> None:
    cli_dict, smoke, extras = parse_args(
        [
            "--learning_rate",
            "0.002",
            "--dropout",
            "0.25",
            "--batch_size",
            "128",
            "--smoke",
            "train.seed=99",
        ]
    )
    assert smoke is True
    assert cli_dict["learning_rate"] == pytest.approx(0.002)
    assert cli_dict["dropout"] == pytest.approx(0.25)
    assert cli_dict["batch_size"] == 128
    assert extras == ["train.seed=99"]


def test_run_trial_smoke_execution_and_ssot_preservation() -> None:
    summary = run_trial(
        cli_args={"learning_rate": 0.003, "dropout": 0.3},
        smoke=True,
    )
    assert summary.best_epoch == 1
    assert 0.0 <= summary.best_val_accuracy <= 1.0

    # Verify that non-swept parameters respected params.yaml defaults
    from mnist_pipeline.config import load_params_dict

    params = load_params_dict()
    cfg = load_hydra_config(overrides=["train.lr=0.003"])
    assert cfg.train.lr == pytest.approx(0.003)
    assert cfg.train.optimizer == params["train"]["optimizer"]
    assert cfg.model.in_channels == 1
    assert cfg.data.val_fraction == pytest.approx(params["data"]["val_fraction"])


def test_build_hydra_overrides_transformer_parameters() -> None:
    """Verify build_hydra_overrides translates ViT architecture hyperparameters."""
    sweep_params: dict[str, Any] = {
        "model": "transformer",
        "depth": 3,
        "num_heads": 4,
        "embed_dim": 128,
        "mlp_ratio": 2.0,
        "attention_dropout": 0.05,
        "patch_size": 4,
        "dropout": 0.1,
    }
    overrides = build_hydra_overrides(sweep_params)

    assert "model=transformer" in overrides
    assert "model.depth=3" in overrides
    assert "model.num_heads=4" in overrides
    assert "model.embed_dim=128" in overrides
    assert "model.mlp_ratio=2.0" in overrides
    assert "model.attention_dropout=0.05" in overrides
    assert "model.patch_size=4" in overrides
    assert "model.dropout=0.1" in overrides

    # Verify Hydra loads cleanly with these translated overrides
    cfg = load_hydra_config(overrides=overrides)
    assert cfg.model.architecture == "transformer"
    assert cfg.model.depth == 3
    assert cfg.model.num_heads == 4
    assert cfg.model.embed_dim == 128
    assert cfg.model.mlp_ratio == 2.0
    assert cfg.model.attention_dropout == 0.05


def test_transformer_sweep_yaml_validity() -> None:
    """Verify sweeps/transformer_bayes.yaml parses as valid W&B sweep configuration."""
    from pathlib import Path

    import yaml

    sweep_file = Path("sweeps") / "transformer_bayes.yaml"
    assert sweep_file.exists()

    with sweep_file.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    assert data["name"] == "mnist-vit-bayes-sweep"
    assert data["method"] == "bayes"
    assert data["program"] == "scripts/run_sweep_trial.py"
    assert data["metric"]["name"] == "val/accuracy"
    assert data["metric"]["goal"] == "maximize"

    params = data["parameters"]
    assert params["model"]["value"] == "transformer"
    assert "depth" in params
    assert "num_heads" in params
    assert "embed_dim" in params
    assert "learning_rate" in params
    assert "optimizer" in params


def test_resolve_wandb_run_mode_supports_wandb_settings() -> None:
    """Verify _resolve_wandb_run_mode reads run.settings.mode when run.mode is absent."""
    from types import SimpleNamespace

    from scripts.run_sweep_trial import _resolve_wandb_run_mode

    assert _resolve_wandb_run_mode(None) is None
    assert (
        _resolve_wandb_run_mode(SimpleNamespace(settings=SimpleNamespace(mode="online")))
        == "online"
    )
    assert (
        _resolve_wandb_run_mode(SimpleNamespace(settings=SimpleNamespace(mode="offline")))
        == "offline"
    )
    assert _resolve_wandb_run_mode(SimpleNamespace(mode="online")) == "online"
    assert _resolve_wandb_run_mode(SimpleNamespace(disabled=True)) == "disabled"


def test_smoke_trial_does_not_init_wandb_when_env_online(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify --smoke trials stay local/disabled even if WANDB_MODE=online is exported."""
    import wandb

    monkeypatch.setenv("WANDB_MODE", "online")
    monkeypatch.setattr(wandb, "run", None)

    def _fail_init(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("wandb.init should not be called during smoke trials")

    monkeypatch.setattr(wandb, "init", _fail_init)

    summary = run_trial(cli_args={"learning_rate": 0.002, "dropout": 0.3}, smoke=True)
    assert summary.best_epoch == 1


def test_experiment_tracker_attaches_to_existing_active_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ExperimentTracker attaches to an active sweep run and does not close it on finish."""
    from types import SimpleNamespace

    import wandb

    from mnist_pipeline.config import WandbConfig
    from mnist_pipeline.tracker import ExperimentTracker

    logged: list[tuple[dict[str, Any], int | None]] = []
    finished = False
    fake_run = SimpleNamespace(id="sweep_run_123", summary={})

    monkeypatch.setattr(wandb, "run", fake_run)
    monkeypatch.setattr(
        wandb,
        "init",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not re-init active run")),
    )
    monkeypatch.setattr(wandb, "log", lambda metrics, step=None: logged.append((metrics, step)))

    def _mark_finished() -> None:
        nonlocal finished
        finished = True

    monkeypatch.setattr(wandb, "finish", _mark_finished)

    tracker = ExperimentTracker(WandbConfig(enabled=True, mode="online"))
    tracker.start()
    assert tracker.active is True
    tracker.log_metrics({"val/accuracy": 0.99}, step=1)
    tracker.finish()

    assert logged == [({"val/accuracy": 0.99}, 1)]
    assert finished is False
