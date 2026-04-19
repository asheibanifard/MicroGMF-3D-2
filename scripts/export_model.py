"""
Step 7 — Model Export to BentoML Store

Loads the best Lightning checkpoint and preprocessor produced by train.py,
wraps them together as a single BentoML model, and saves them to the local
BentoML model store so the inference service can load them by tag.

Run after training:
    python scripts/export_model.py

Or via DVC:
    dvc repro export
"""

from __future__ import annotations

import logging
import os
import pickle
from pathlib import Path

import bentoml
import torch
import yaml

from src.model import Classifier

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

CKPT_DIR    = Path("experiments/models")
PARAMS_FILE = Path("params.yaml")
MODEL_NAME  = os.environ.get("BENTOML_MODEL_NAME", "mlops_classifier")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def find_best_checkpoint(ckpt_dir: Path) -> Path:
    ckpts = sorted(ckpt_dir.glob("best-*.ckpt"))
    if not ckpts:
        raise FileNotFoundError(
            f"No best-*.ckpt found in {ckpt_dir}.\n"
            "Run  dvc repro train  first."
        )
    return ckpts[-1]


def load_preprocessor(ckpt_dir: Path) -> dict:
    path = ckpt_dir / "preprocessor.pkl"
    if not path.exists():
        raise FileNotFoundError(
            f"preprocessor.pkl not found at {path}.\n"
            "Run  dvc repro preprocess  first."
        )
    with open(path, "rb") as f:
        return pickle.load(f)


def load_params() -> dict:
    raw = yaml.safe_load(PARAMS_FILE.read_text())
    return {**raw.get("train", {}), **raw.get("model", {}), **raw.get("data", {})}


# ─────────────────────────────────────────────────────────────────────────────
# Export
# ─────────────────────────────────────────────────────────────────────────────

def export() -> bentoml.Model:
    params      = load_params()
    ckpt_path   = find_best_checkpoint(CKPT_DIR)
    preprocessor = load_preprocessor(CKPT_DIR)

    log.info("Loading checkpoint: %s", ckpt_path)
    lightning_model = Classifier.load_from_checkpoint(str(ckpt_path))
    lightning_model.eval()

    # Extract the bare nn.Module so BentoML serialises it as a standard
    # PyTorch model (no Lightning dependency at serve time).
    torch_model = lightning_model.model

    log.info("Saving model to BentoML store as '%s'...", MODEL_NAME)
    bento_model = bentoml.pytorch.save_model(
        MODEL_NAME,
        torch_model,
        signatures={
            "forward": {"batchable": True, "batch_dim": 0},
        },
        custom_objects={
            # Bundle the preprocessor so the service has everything it needs
            "preprocessor": preprocessor,
        },
        metadata={
            "checkpoint":   str(ckpt_path.name),
            "num_classes":  params.get("num_classes", 10),
            "input_dim":    lightning_model.hparams.get("input_dim", "unknown"),
            "hidden_dims":  str(params.get("hidden_dims", [])),
            "framework":    "pytorch-lightning",
        },
        labels={
            "stage":       "staging",
            "task":        "classification",
        },
    )

    log.info("Saved: %s", bento_model.tag)
    log.info("  path: %s", bento_model.path)
    return bento_model


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    bento_model = export()
    print(f"\nModel saved to BentoML store:")
    print(f"  tag  : {bento_model.tag}")
    print(f"  path : {bento_model.path}")
    print(f"\nNext steps:")
    print(f"  Serve locally  : bentoml serve src/service.py --reload")
    print(f"  Build container: bentoml build && bentoml containerize {bento_model.tag.name}:latest")


if __name__ == "__main__":
    main()
