"""
Step 5 — Model Evaluation (MLflow)

Loads the best checkpoint produced by train.py, evaluates on the test split,
logs all metrics and plots to MLflow, and writes DVC-tracked metric files.

Run directly:
    python scripts/eval.py

Or via DVC pipeline:
    dvc repro evaluate
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import mlflow
import pandas as pd
import torch
import yaml
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

from src.datamodule import MLOpsDataModule
from src.model import Classifier

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

PARAMS_FILE   = Path("params.yaml")
CKPT_DIR      = Path("experiments/models")
METRICS_DIR   = Path("experiments/metrics")
REPORTS_DIR   = Path("experiments/reports")
MLFLOW_DIR    = Path("experiments/mlflow")


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

def load_params() -> dict:
    raw = yaml.safe_load(PARAMS_FILE.read_text())
    return {**raw.get("train", {}), **raw.get("model", {}), **raw.get("data", {})}


# ─────────────────────────────────────────────────────────────────────────────
# Load model
# ─────────────────────────────────────────────────────────────────────────────

def load_best_checkpoint(ckpt_dir: Path) -> Path:
    ckpts = sorted(ckpt_dir.glob("best-*.ckpt"))
    if not ckpts:
        raise FileNotFoundError(
            f"No best-*.ckpt found in {ckpt_dir}. Run  dvc repro train  first."
        )
    return ckpts[-1]


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(params: dict) -> dict:
    processed_dir = Path("dataset/processed")
    dm = MLOpsDataModule(
        processed_dir=str(processed_dir),
        batch_size=params.get("batch_size", 32),
        num_workers=params.get("num_workers", 0),
    )
    dm.setup(stage="test")

    ckpt_path = load_best_checkpoint(CKPT_DIR)
    log.info("Loading checkpoint: %s", ckpt_path)
    model = Classifier.load_from_checkpoint(str(ckpt_path))
    model.eval()

    # ── Collect predictions ───────────────────────────────────────────────────
    all_preds, all_probs, all_labels = [], [], []
    with torch.no_grad():
        for x, y in dm.test_dataloader():
            logits = model(x)
            probs  = logits.softmax(dim=-1)
            preds  = logits.argmax(dim=-1)
            all_preds.append(preds)
            all_probs.append(probs)
            all_labels.append(y)

    preds  = torch.cat(all_preds).numpy()
    probs  = torch.cat(all_probs).numpy()
    labels = torch.cat(all_labels).numpy()
    num_classes = probs.shape[1]

    # ── Metrics ───────────────────────────────────────────────────────────────
    report = classification_report(labels, preds, output_dict=True, zero_division=0)
    accuracy = report["accuracy"]
    macro_f1 = report["macro avg"]["f1-score"]

    try:
        auc = roc_auc_score(labels, probs, multi_class="ovr", average="macro")
    except ValueError:
        auc = float("nan")

    metrics = {
        "test/acc":       round(accuracy, 4),
        "test/f1_macro":  round(macro_f1, 4),
        "test/auroc":     round(auc, 4),
    }
    log.info("Evaluation metrics: %s", metrics)

    # ── Confusion matrix (CSV for DVC plots) ──────────────────────────────────
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(labels, preds)
    cm_rows = [
        {"actual": int(i), "predicted": int(j), "count": int(cm[i, j])}
        for i in range(len(cm))
        for j in range(len(cm[i]))
    ]
    cm_path = REPORTS_DIR / "confusion_matrix.csv"
    pd.DataFrame(cm_rows).to_csv(cm_path, index=False)
    log.info("Confusion matrix → %s", cm_path)

    # ── ROC curve (CSV for DVC plots) — binary or macro OvR ──────────────────
    roc_rows = []
    for cls in range(num_classes):
        binary_labels = (labels == cls).astype(int)
        fpr, tpr, _ = roc_curve(binary_labels, probs[:, cls])
        for fp, tp in zip(fpr, tpr):
            roc_rows.append({"class": cls, "fpr": round(float(fp), 4), "tpr": round(float(tp), 4)})
    roc_path = REPORTS_DIR / "roc_curve.csv"
    pd.DataFrame(roc_rows).to_csv(roc_path, index=False)
    log.info("ROC curve → %s", roc_path)

    # ── Write DVC metric file ─────────────────────────────────────────────────
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    eval_metrics_path = METRICS_DIR / "eval_metrics.json"
    eval_metrics_path.write_text(json.dumps(metrics, indent=2))
    log.info("DVC metrics → %s", eval_metrics_path)

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# MLflow logging
# ─────────────────────────────────────────────────────────────────────────────

def log_to_mlflow(metrics: dict, params: dict) -> None:
    tracking_uri    = os.environ.get("MLFLOW_TRACKING_URI", f"file://{MLFLOW_DIR.resolve()}")
    experiment_name = os.environ.get("MLFLOW_EXPERIMENT_NAME", "mlops-pipeline")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name="evaluation"):
        mlflow.log_metrics({k.replace("/", "."): v for k, v in metrics.items()})
        mlflow.log_artifact(str(METRICS_DIR / "eval_metrics.json"), artifact_path="metrics")
        mlflow.log_artifact(str(REPORTS_DIR / "confusion_matrix.csv"), artifact_path="plots")
        mlflow.log_artifact(str(REPORTS_DIR / "roc_curve.csv"), artifact_path="plots")

        ckpt_path = load_best_checkpoint(CKPT_DIR)
        mlflow.log_artifact(str(ckpt_path), artifact_path="checkpoints")

        log.info("Evaluation run logged to MLflow  (%s)", tracking_uri)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    params = load_params()
    metrics = evaluate(params)
    log_to_mlflow(metrics, params)
    print("\nFinal evaluation metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()
