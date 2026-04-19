"""
Step 8 — Production Monitoring (Evidently AI)

Compares a reference dataset (training split) against a current dataset
(new production batch) and produces:
  - Data drift report   — which features have shifted and by how much
  - Data quality report — missing values, near-constant columns, row count
  - Classification report — accuracy / F1 drift (when labels are available)
  - JSON summary         — machine-readable metrics for MLflow + alerting
  - HTML report          — human-readable dashboard

Exit codes:
    0  no critical drift detected
    1  drift or quality threshold breached (triggers retraining alert)

Usage:
    # Drift check only (no labels required)
    python scripts/monitor.py --current dataset/production/batch_001.parquet

    # Full performance check (labels available in current file)
    python scripts/monitor.py \\
        --current dataset/production/batch_001.parquet \\
        --has-labels

    # Override reference dataset (default: dataset/processed/train.parquet)
    python scripts/monitor.py \\
        --reference dataset/processed/train.parquet \\
        --current   dataset/production/batch_001.parquet
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import pandas as pd
import yaml

from evidently.core.datasets import Dataset
from evidently.core.report import Report
from evidently.metrics import DriftedColumnsCount, DatasetMissingValueCount
from evidently.presets import (
    ClassificationPreset,
    DataDriftPreset,
    DataSummaryPreset,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

PARAMS_FILE   = Path("params.yaml")
MONITOR_CFG   = Path("configs/monitoring.yaml")
REFERENCE_DEFAULT = Path("dataset/processed/train.parquet")
MLFLOW_DIR    = Path("experiments/mlflow")


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

def load_config() -> dict:
    return yaml.safe_load(MONITOR_CFG.read_text())


# ─────────────────────────────────────────────────────────────────────────────
# Data helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_dataframe(path: Path) -> pd.DataFrame:
    if path.suffix == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ("label", "split", "prediction")]


# ─────────────────────────────────────────────────────────────────────────────
# Reports
# ─────────────────────────────────────────────────────────────────────────────

def run_drift_report(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    cfg: dict,
    reports_dir: Path,
    timestamp: str,
) -> dict:
    """Data drift + data quality — no labels needed."""
    feat_cols = feature_columns(ref_df)

    ref_ds = Dataset.from_pandas(ref_df[feat_cols])
    cur_ds = Dataset.from_pandas(cur_df[feat_cols])

    report = Report([
        DataDriftPreset(),
        DataSummaryPreset(),
    ])
    snapshot = report.run(reference_data=ref_ds, current_data=cur_ds)

    # ── Save HTML ─────────────────────────────────────────────────────────────
    html_path = reports_dir / f"drift_report_{timestamp}.html"
    snapshot.save_html(str(html_path))
    log.info("Drift report (HTML) → %s", html_path)

    # ── Extract scalar metrics from snapshot ──────────────────────────────────
    snap_dict  = snapshot.dict()
    raw_metrics = snap_dict.get("metrics", {})

    # DriftedColumnsCount result
    drifted_count  = _extract_metric(raw_metrics, "DriftedColumnsCount", "count", default=0)
    total_features = len(feat_cols)
    drift_share    = drifted_count / total_features if total_features else 0.0

    # Missing value count (current)
    missing_count = _extract_metric(raw_metrics, "DatasetMissingValueCount", "count", default=0)
    missing_share = missing_count / max(len(cur_df) * total_features, 1)

    summary = {
        "drifted_features":          int(drifted_count),
        "total_features":            total_features,
        "drift_share":               round(drift_share, 4),
        "missing_value_share":       round(missing_share, 4),
        "current_row_count":         len(cur_df),
        "reference_row_count":       len(ref_df),
    }
    log.info("Drift summary: %s", summary)
    return summary


def run_classification_report(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    reports_dir: Path,
    timestamp: str,
) -> dict:
    """Performance monitoring — requires 'label' and 'prediction' columns."""
    for col in ("label", "prediction"):
        if col not in cur_df.columns:
            raise ValueError(
                f"Column '{col}' missing from current dataset. "
                "Add model predictions as a 'prediction' column before running "
                "performance monitoring."
            )

    ref_ds = Dataset.from_pandas(
        ref_df, data_definition={"target": "label"}
    )
    cur_ds = Dataset.from_pandas(
        cur_df, data_definition={"target": "label", "prediction": "prediction"}
    )

    report = Report([ClassificationPreset()])
    snapshot = report.run(reference_data=ref_ds, current_data=cur_ds)

    html_path = reports_dir / f"classification_report_{timestamp}.html"
    snapshot.save_html(str(html_path))
    log.info("Classification report (HTML) → %s", html_path)

    snap_dict   = snapshot.dict()
    raw_metrics = snap_dict.get("metrics", {})
    accuracy    = _extract_metric(raw_metrics, "Accuracy",  "value", default=None)
    f1          = _extract_metric(raw_metrics, "F1Score",   "value", default=None)

    summary = {
        "current_accuracy": round(accuracy, 4) if accuracy is not None else None,
        "current_f1_macro": round(f1, 4)       if f1 is not None else None,
    }
    log.info("Performance summary: %s", summary)
    return summary


def _extract_metric(metrics: dict, metric_name: str, key: str, default):
    """Pull a scalar value from the Evidently snapshot metrics dict."""
    for name, payload in metrics.items():
        if metric_name.lower() in name.lower():
            if isinstance(payload, dict):
                return payload.get(key, default)
            return default
    return default


# ─────────────────────────────────────────────────────────────────────────────
# Alerting
# ─────────────────────────────────────────────────────────────────────────────

def check_thresholds(summary: dict, cfg: dict) -> list[str]:
    """Return a list of alert messages; empty list means all clear."""
    alerts = []
    drift_cfg   = cfg.get("drift", {})
    quality_cfg = cfg.get("quality", {})
    perf_cfg    = cfg.get("performance", {})

    drift_share = summary.get("drift_share", 0.0)
    if drift_share > drift_cfg.get("feature_drift_share_threshold", 0.3):
        alerts.append(
            f"DATA DRIFT: {drift_share:.1%} of features drifted "
            f"(threshold: {drift_cfg['feature_drift_share_threshold']:.1%})"
        )

    missing_share = summary.get("missing_value_share", 0.0)
    if missing_share > quality_cfg.get("missing_value_threshold", 0.05):
        alerts.append(
            f"MISSING VALUES: {missing_share:.1%} of values are null "
            f"(threshold: {quality_cfg['missing_value_threshold']:.1%})"
        )

    row_count = summary.get("current_row_count", 9999)
    if row_count < quality_cfg.get("min_row_count", 50):
        alerts.append(
            f"LOW ROW COUNT: {row_count} rows "
            f"(minimum: {quality_cfg['min_row_count']})"
        )

    acc = summary.get("current_accuracy")
    if acc is not None and acc < perf_cfg.get("min_accuracy", 0.70):
        alerts.append(
            f"ACCURACY DROP: {acc:.4f} "
            f"(minimum: {perf_cfg['min_accuracy']:.4f})"
        )

    f1 = summary.get("current_f1_macro")
    if f1 is not None and f1 < perf_cfg.get("min_f1_macro", 0.65):
        alerts.append(
            f"F1 DROP: {f1:.4f} "
            f"(minimum: {perf_cfg['min_f1_macro']:.4f})"
        )

    return alerts


# ─────────────────────────────────────────────────────────────────────────────
# MLflow logging
# ─────────────────────────────────────────────────────────────────────────────

def log_to_mlflow(summary: dict, alerts: list[str], reports_dir: Path) -> None:
    tracking_uri    = os.environ.get("MLFLOW_TRACKING_URI", f"file://{MLFLOW_DIR.resolve()}")
    experiment_name = os.environ.get("MLFLOW_EXPERIMENT_NAME", "mlops-pipeline")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name="monitoring"):
        # Log scalar metrics
        numeric = {k: v for k, v in summary.items() if isinstance(v, (int, float)) and v is not None}
        if numeric:
            mlflow.log_metrics(numeric)

        mlflow.log_param("alert_count", len(alerts))
        mlflow.log_param("alerts",      " | ".join(alerts) if alerts else "none")

        # Upload HTML reports as artifacts
        for html in reports_dir.glob("*.html"):
            mlflow.log_artifact(str(html), artifact_path="monitoring_reports")

        # Upload JSON summary
        json_path = reports_dir / "summary.json"
        if json_path.exists():
            mlflow.log_artifact(str(json_path), artifact_path="monitoring_reports")

    log.info("Monitoring run logged to MLflow (%s)", tracking_uri)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Evidently AI monitoring checks")
    p.add_argument("--current",   required=True,
                   help="Path to current production batch (CSV or Parquet)")
    p.add_argument("--reference", default=str(REFERENCE_DEFAULT),
                   help=f"Path to reference dataset (default: {REFERENCE_DEFAULT})")
    p.add_argument("--has-labels", action="store_true",
                   help="Current dataset contains 'label' and 'prediction' columns — run performance report")
    p.add_argument("--no-mlflow", action="store_true",
                   help="Skip MLflow logging")
    return p.parse_args()


def main() -> None:
    args      = parse_args()
    cfg       = load_config()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")

    reports_dir = Path(cfg["output"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    ref_path = Path(args.reference)
    cur_path = Path(args.current)

    if not ref_path.exists():
        log.error("Reference file not found: %s", ref_path)
        sys.exit(2)
    if not cur_path.exists():
        log.error("Current file not found: %s", cur_path)
        sys.exit(2)

    log.info("Reference : %s  (%s)", ref_path, ref_path.stat().st_size)
    log.info("Current   : %s  (%s)", cur_path, cur_path.stat().st_size)

    ref_df = load_dataframe(ref_path)
    cur_df = load_dataframe(cur_path)

    # ── Run reports ───────────────────────────────────────────────────────────
    summary = run_drift_report(ref_df, cur_df, cfg, reports_dir, timestamp)

    if args.has_labels:
        perf_summary = run_classification_report(ref_df, cur_df, reports_dir, timestamp)
        summary.update(perf_summary)

    summary["timestamp"] = timestamp
    summary["reference"]  = str(ref_path)
    summary["current"]    = str(cur_path)

    # ── Write JSON summary ────────────────────────────────────────────────────
    json_path = reports_dir / "summary.json"
    json_path.write_text(json.dumps(summary, indent=2, default=str))
    log.info("Summary → %s", json_path)

    # ── Check thresholds ──────────────────────────────────────────────────────
    alerts = check_thresholds(summary, cfg)

    if alerts:
        log.warning("─" * 60)
        log.warning("MONITORING ALERTS (%d):", len(alerts))
        for alert in alerts:
            log.warning("  ⚠  %s", alert)
        log.warning("─" * 60)
        log.warning("Action: review the HTML report and consider triggering retraining.")
    else:
        log.info("All monitoring checks passed — no drift or quality issues detected.")

    # ── Log to MLflow ─────────────────────────────────────────────────────────
    if not args.no_mlflow:
        try:
            log_to_mlflow(summary, alerts, reports_dir)
        except Exception as exc:
            log.warning("MLflow logging failed (non-fatal): %s", exc)

    # Exit 1 if any threshold was breached so CI / Airflow can react
    sys.exit(1 if alerts else 0)


if __name__ == "__main__":
    main()
