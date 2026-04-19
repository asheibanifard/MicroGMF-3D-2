"""
Step 4 — Model Training (PyTorch Lightning)

Reads preprocessed splits, trains the Classifier LightningModule, and saves
the best checkpoint to experiments/models/.

Experiment metrics are logged via the CSVLogger (always) and optionally via
MLflowLogger — MLflow integration is added in the next pipeline step.

Run directly:
    python scripts/train.py

Or via DVC pipeline:
    dvc repro train
"""

from __future__ import annotations

import logging
from pathlib import Path

import yaml
import lightning as L
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import CSVLogger

from src.datamodule import MLOpsDataModule
from src.model import Classifier

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

PARAMS_FILE  = Path("params.yaml")
CKPT_DIR     = Path("experiments/models")
METRICS_DIR  = Path("experiments/metrics")
LOG_DIR      = Path("experiments/logs")


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

def load_params() -> dict:
    raw = yaml.safe_load(PARAMS_FILE.read_text())
    return {**raw.get("train", {}), **raw.get("model", {}), **raw.get("data", {})}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def infer_input_dim(processed_dir: Path) -> int:
    """Read one row of the training split to infer the feature dimension."""
    import pandas as pd
    train_path = processed_dir / "train.parquet"
    df = pd.read_parquet(train_path, columns=None).head(1)
    return len([c for c in df.columns if c not in ("label", "split")])


# ─────────────────────────────────────────────────────────────────────────────
# Callbacks
# ─────────────────────────────────────────────────────────────────────────────

def build_callbacks(ckpt_dir: Path, patience: int) -> list:
    return [
        # Save the best checkpoint (lowest val/loss); also keep the last epoch
        ModelCheckpoint(
            dirpath=ckpt_dir,
            filename="best-{epoch:02d}-{val/loss:.4f}",
            monitor="val/loss",
            mode="min",
            save_top_k=1,
            save_last=True,
            verbose=True,
        ),
        # Stop training if val/loss has not improved for `patience` epochs
        EarlyStopping(
            monitor="val/loss",
            patience=patience,
            mode="min",
            verbose=True,
        ),
        # Log the learning rate at every epoch so we can see scheduler effects
        LearningRateMonitor(logging_interval="epoch"),
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train(params: dict) -> None:
    L.seed_everything(params.get("random_seed", 42), workers=True)

    processed_dir = Path("dataset/processed")
    input_dim     = infer_input_dim(processed_dir)
    num_classes   = params.get("num_classes", 10)
    log.info("input_dim=%d  num_classes=%d", input_dim, num_classes)

    # ── DataModule ────────────────────────────────────────────────────────────
    dm = MLOpsDataModule(
        processed_dir=str(processed_dir),
        batch_size=params.get("batch_size", 32),
        num_workers=params.get("num_workers", 0),
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = Classifier(
        input_dim=input_dim,
        num_classes=num_classes,
        hidden_dims=params.get("hidden_dims", [256, 128, 64]),
        dropout=params.get("dropout", 0.3),
        learning_rate=params.get("learning_rate", 1e-3),
        weight_decay=params.get("weight_decay", 1e-4),
        scheduler_patience=params.get("scheduler_patience", 3),
    )

    # ── Loggers ───────────────────────────────────────────────────────────────
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    csv_logger = CSVLogger(save_dir=str(LOG_DIR), name="train")
    # MLflow logger is added in the next step (MLflow integration)

    # ── Callbacks ─────────────────────────────────────────────────────────────
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    callbacks = build_callbacks(
        ckpt_dir=CKPT_DIR,
        patience=params.get("early_stopping_patience", 5),
    )

    # ── Trainer ───────────────────────────────────────────────────────────────
    trainer = L.Trainer(
        max_epochs=params.get("epochs", 20),
        accelerator="auto",          # uses GPU if available, else CPU
        devices="auto",
        precision=params.get("precision", "32-true"),
        logger=csv_logger,
        callbacks=callbacks,
        log_every_n_steps=10,
        deterministic=True,          # reproducible runs
        enable_progress_bar=True,
    )

    # ── Fit ───────────────────────────────────────────────────────────────────
    log.info("Starting training...")
    trainer.fit(model, datamodule=dm)

    # ── Test with best checkpoint ─────────────────────────────────────────────
    log.info("Running test set evaluation with best checkpoint...")
    trainer.test(model, datamodule=dm, ckpt_path="best")

    best_ckpt = trainer.checkpoint_callback.best_model_path
    log.info("Best checkpoint: %s", best_ckpt)
    log.info("Training complete. Metrics written to %s", METRICS_DIR)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    params = load_params()
    log.info("Training params: %s", params)
    train(params)


if __name__ == "__main__":
    main()
