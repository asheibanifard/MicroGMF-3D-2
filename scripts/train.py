"""
Step 4 — Model Training (PyTorch Lightning + MLflow)

Reads preprocessed splits, trains the Classifier LightningModule, and saves
the best checkpoint to experiments/models/.

Every run is logged to MLflow:
  - parameters  (all entries from params.yaml)
  - metrics     (train/loss, val/loss, val/acc per epoch; test metrics at end)
  - artifacts   (best checkpoint, preprocessor.pkl)

Run directly:
    python scripts/train.py

Or via DVC pipeline:
    dvc repro train
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import mlflow
import yaml
import lightning as L
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import CSVLogger, MLFlowLogger

from src.datamodule import MLOpsDataModule
from src.model import Classifier

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

PARAMS_FILE = Path("params.yaml")
CKPT_DIR    = Path("experiments/models")
METRICS_DIR = Path("experiments/metrics")
LOG_DIR     = Path("experiments/logs")
MLFLOW_DIR  = Path("experiments/mlflow")


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

def load_params() -> tuple[dict, dict]:
    """Returns (flat_params for runtime, raw_params for MLflow logging)."""
    raw = yaml.safe_load(PARAMS_FILE.read_text())
    flat = {**raw.get("train", {}), **raw.get("model", {}), **raw.get("data", {})}
    return flat, raw


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def infer_input_dim(processed_dir: Path) -> int:
    import pandas as pd
    df = pd.read_parquet(processed_dir / "train.parquet").head(1)
    return len([c for c in df.columns if c not in ("label", "split")])


# ─────────────────────────────────────────────────────────────────────────────
# Callbacks
# ─────────────────────────────────────────────────────────────────────────────

def build_callbacks(ckpt_dir: Path, patience: int) -> list:
    return [
        ModelCheckpoint(
            dirpath=ckpt_dir,
            filename="best-{epoch:02d}-{val_loss:.4f}",
            monitor="val/loss",
            mode="min",
            save_top_k=1,
            save_last=True,
        ),
        EarlyStopping(
            monitor="val/loss",
            patience=patience,
            mode="min",
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train(params: dict, raw_params: dict) -> None:
    L.seed_everything(params.get("random_seed", 42), workers=True)

    processed_dir = Path("dataset/processed")
    input_dim     = infer_input_dim(processed_dir)
    num_classes   = params.get("num_classes", 10)

    # ── MLflow setup ──────────────────────────────────────────────────────────
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", f"file://{MLFLOW_DIR.resolve()}")
    mlflow.set_tracking_uri(tracking_uri)
    experiment_name = os.environ.get("MLFLOW_EXPERIMENT_NAME", "mlops-pipeline")
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run() as run:
        run_id = run.info.run_id
        log.info("MLflow run_id: %s  experiment: %s", run_id, experiment_name)

        # Log all params from params.yaml as a flat dict
        mlflow.log_params(_flatten(raw_params))
        mlflow.log_param("input_dim", input_dim)

        # ── DataModule ────────────────────────────────────────────────────────
        dm = MLOpsDataModule(
            processed_dir=str(processed_dir),
            batch_size=params.get("batch_size", 32),
            num_workers=params.get("num_workers", 0),
        )

        # ── Model ─────────────────────────────────────────────────────────────
        model = Classifier(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dims=params.get("hidden_dims", [256, 128, 64]),
            dropout=params.get("dropout", 0.3),
            learning_rate=params.get("learning_rate", 1e-3),
            weight_decay=params.get("weight_decay", 1e-4),
            scheduler_patience=params.get("scheduler_patience", 3),
        )

        # ── Loggers ───────────────────────────────────────────────────────────
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        csv_logger = CSVLogger(save_dir=str(LOG_DIR), name="train")
        mlflow_logger = MLFlowLogger(
            experiment_name=experiment_name,
            tracking_uri=tracking_uri,
            run_id=run_id,
            log_model=True,          # uploads best checkpoint as an MLflow artifact
        )

        # ── Callbacks ─────────────────────────────────────────────────────────
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        callbacks = build_callbacks(
            ckpt_dir=CKPT_DIR,
            patience=params.get("early_stopping_patience", 5),
        )

        # ── Trainer ───────────────────────────────────────────────────────────
        trainer = L.Trainer(
            max_epochs=params.get("epochs", 20),
            accelerator="auto",
            devices="auto",
            precision=params.get("precision", "32-true"),
            logger=[csv_logger, mlflow_logger],   # dual logging
            callbacks=callbacks,
            log_every_n_steps=10,
            deterministic=True,
            enable_progress_bar=True,
        )

        # ── Fit ───────────────────────────────────────────────────────────────
        log.info("Starting training  (input_dim=%d, num_classes=%d)...", input_dim, num_classes)
        trainer.fit(model, datamodule=dm)

        # ── Test with best checkpoint ─────────────────────────────────────────
        trainer.test(model, datamodule=dm, ckpt_path="best")

        # ── Log artifacts to MLflow ───────────────────────────────────────────
        best_ckpt = trainer.checkpoint_callback.best_model_path
        if best_ckpt:
            mlflow.log_artifact(best_ckpt, artifact_path="checkpoints")

        preprocessor = CKPT_DIR / "preprocessor.pkl"
        if preprocessor.exists():
            mlflow.log_artifact(str(preprocessor), artifact_path="checkpoints")

        metrics_file = METRICS_DIR / "train_metrics.json"
        if metrics_file.exists():
            mlflow.log_artifact(str(metrics_file), artifact_path="metrics")
            import json
            test_metrics = json.loads(metrics_file.read_text())
            mlflow.log_metrics({k.replace("/", "."): v for k, v in test_metrics.items()})

        log.info("MLflow run complete. View UI: mlflow ui --backend-store-uri %s", tracking_uri)
        log.info("Best checkpoint: %s", best_ckpt)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _flatten(d: dict, parent: str = "") -> dict:
    """Flatten nested dict to dot-separated keys for MLflow param logging."""
    out = {}
    for k, v in d.items():
        key = f"{parent}.{k}" if parent else k
        if isinstance(v, dict):
            out.update(_flatten(v, key))
        else:
            out[key] = v
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    params, raw_params = load_params()
    log.info("Loaded params from %s", PARAMS_FILE)
    train(params, raw_params)


if __name__ == "__main__":
    main()
