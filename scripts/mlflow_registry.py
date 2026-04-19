"""
Step 6 — Model Registration & Versioning (MLflow Model Registry)

Finds the best run in an MLflow experiment (by a chosen metric), registers the
model checkpoint in the MLflow Model Registry, and transitions it to the
requested stage (Staging or Production).

Usage:
    # Register best run as Staging (default)
    python scripts/mlflow_registry.py

    # Promote to Production
    python scripts/mlflow_registry.py --stage Production

    # Compare two specific runs before promoting
    python scripts/mlflow_registry.py --run-id <run_id> --stage Production

Environment variables:
    MLFLOW_TRACKING_URI      — defaults to file://experiments/mlflow
    MLFLOW_EXPERIMENT_NAME   — defaults to mlops-pipeline
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

MLFLOW_DIR       = Path("experiments/mlflow")
MODEL_NAME       = os.environ.get("MLFLOW_MODEL_NAME", "mlops-classifier")
METRIC_KEY       = "test.acc"          # metric used to pick the best run
METRIC_HIGHER_IS_BETTER = True


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_client() -> MlflowClient:
    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI", f"file://{MLFLOW_DIR.resolve()}"
    )
    mlflow.set_tracking_uri(tracking_uri)
    return MlflowClient(tracking_uri=tracking_uri)


def get_best_run(client: MlflowClient, experiment_name: str) -> mlflow.entities.Run:
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(
            f"Experiment '{experiment_name}' not found. "
            "Run  python scripts/train.py  first."
        )

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="status = 'FINISHED'",
        order_by=[
            f"metrics.{METRIC_KEY} {'DESC' if METRIC_HIGHER_IS_BETTER else 'ASC'}"
        ],
        max_results=1,
    )

    if not runs:
        raise ValueError("No finished runs found. Train the model first.")

    best = runs[0]
    log.info(
        "Best run: %s  %s=%.4f",
        best.info.run_id,
        METRIC_KEY,
        best.data.metrics.get(METRIC_KEY, float("nan")),
    )
    return best


def list_runs(client: MlflowClient, experiment_name: str, n: int = 10) -> None:
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        log.warning("Experiment '%s' not found.", experiment_name)
        return

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="status = 'FINISHED'",
        order_by=[f"metrics.{METRIC_KEY} DESC"],
        max_results=n,
    )

    print(f"\n{'Run ID':<32}  {'test.acc':>8}  {'test.f1':>8}  {'val.loss':>9}  Tags")
    print("─" * 80)
    for r in runs:
        m = r.data.metrics
        print(
            f"{r.info.run_id:<32}  "
            f"{m.get('test.acc', 0):>8.4f}  "
            f"{m.get('test.f1', 0):>8.4f}  "
            f"{m.get('val/loss', 0):>9.4f}  "
            f"{r.data.tags.get('mlflow.runName', '')}"
        )
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Registration
# ─────────────────────────────────────────────────────────────────────────────

def register(
    client: MlflowClient,
    run: mlflow.entities.Run,
    model_name: str,
    stage: str,
) -> None:
    run_id = run.info.run_id

    # Find the checkpoint artifact logged during training
    artifacts = [a.path for a in client.list_artifacts(run_id, path="checkpoints")]
    ckpt_artifacts = [a for a in artifacts if a.endswith(".ckpt")]

    if not ckpt_artifacts:
        raise FileNotFoundError(
            f"No .ckpt artifact found in run {run_id}. "
            "Ensure train.py logs the checkpoint via mlflow.log_artifact()."
        )

    artifact_uri = f"runs:/{run_id}/{ckpt_artifacts[0]}"
    log.info("Registering artifact: %s", artifact_uri)

    result = mlflow.register_model(model_uri=artifact_uri, name=model_name)
    version = result.version
    log.info("Registered '%s' version %s", model_name, version)

    # Add metadata tags to the registered version
    client.set_model_version_tag(model_name, version, "run_id",    run_id)
    client.set_model_version_tag(model_name, version, "test_acc",  str(run.data.metrics.get(METRIC_KEY, "")))
    client.set_model_version_tag(model_name, version, "test_f1",   str(run.data.metrics.get("test.f1", "")))

    # Transition to requested stage
    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage=stage,
        archive_existing_versions=(stage == "Production"),  # archive old Production on promote
    )
    log.info("Model '%s' v%s transitioned to '%s'", model_name, version, stage)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Register the best MLflow run in the Model Registry")
    p.add_argument("--stage",      default="Staging", choices=["Staging", "Production"],
                   help="Registry stage to transition to (default: Staging)")
    p.add_argument("--run-id",     default=None,
                   help="Specific MLflow run ID to register (default: best run by metric)")
    p.add_argument("--model-name", default=MODEL_NAME,
                   help=f"Model name in the registry (default: {MODEL_NAME})")
    p.add_argument("--list",       action="store_true",
                   help="List recent finished runs and exit")
    p.add_argument("--experiment", default=None,
                   help="MLflow experiment name (default: MLFLOW_EXPERIMENT_NAME env var or 'mlops-pipeline')")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    experiment_name = args.experiment or os.environ.get("MLFLOW_EXPERIMENT_NAME", "mlops-pipeline")
    client = get_client()

    if args.list:
        list_runs(client, experiment_name)
        return

    if args.run_id:
        run = client.get_run(args.run_id)
        log.info("Using specified run: %s", args.run_id)
    else:
        run = get_best_run(client, experiment_name)

    register(client, run, args.model_name, args.stage)


if __name__ == "__main__":
    main()
