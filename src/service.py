"""
BentoML Inference Service  (BentoML >= 1.2 new-style API)

Exposes three HTTP endpoints:
  POST /predict        — batch inference, returns class labels + probabilities
  POST /predict_proba  — raw probability matrix only
  POST /health         — model metadata, used for canary smoke tests

The preprocessor (scaler + label encoder) is bundled with the PyTorch weights
in the BentoML model store so training/serving skew is impossible.

Serve locally:
    bentoml serve src/service.py:MLOpsService --reload

Build a Docker image:
    bentoml build
    bentoml containerize mlops-classifier:latest
"""

from __future__ import annotations

import os
import pickle
from typing import Any

import bentoml
import numpy as np
import torch
from pydantic import BaseModel, Field

MODEL_NAME = os.environ.get("BENTOML_MODEL_NAME", "mlops_classifier")


# ─────────────────────────────────────────────────────────────────────────────
# I/O schemas
# ─────────────────────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    features: list[list[float]] = Field(
        ...,
        description="2-D array: [[f0, f1, ...], ...]  one row per sample",
        examples=[[[0.1, -0.3, 1.2, 0.0]]],
    )


class PredictResponse(BaseModel):
    predictions:   list[int]
    probabilities: list[list[float]]
    labels:        list[str]


# ─────────────────────────────────────────────────────────────────────────────
# Service
# ─────────────────────────────────────────────────────────────────────────────

@bentoml.service(
    name=MODEL_NAME,
    resources={"cpu": "2"},
    traffic={"timeout": 30},
)
class MLOpsService:
    """Stateless inference service — model is loaded once at startup."""

    def __init__(self) -> None:
        ref             = bentoml.pytorch.get(f"{MODEL_NAME}:latest")
        self.model      = ref.load_model()
        self.model.eval()
        preprocessor    = ref.custom_objects.get("preprocessor", {})
        self.pipeline       = preprocessor.get("pipeline")
        self.label_encoder  = preprocessor.get("label_encoder")
        self.metadata       = ref.info.metadata

    # ── Internal helper ───────────────────────────────────────────────────────

    def _preprocess(self, features: list[list[float]]) -> torch.Tensor:
        X = np.array(features, dtype=np.float32)
        if self.pipeline is not None:
            X = self.pipeline.transform(X).astype(np.float32)
        return torch.tensor(X)

    # ── Endpoints ─────────────────────────────────────────────────────────────

    @bentoml.api
    def predict(self, request: PredictRequest) -> PredictResponse:
        """Return predicted class index, probabilities, and decoded label."""
        X = self._preprocess(request.features)
        with torch.no_grad():
            probs = self.model(X).softmax(dim=-1).numpy()
        preds = probs.argmax(axis=-1).tolist()

        if self.label_encoder is not None:
            labels = [str(l) for l in self.label_encoder.inverse_transform(preds)]
        else:
            labels = [str(p) for p in preds]

        return PredictResponse(
            predictions=preds,
            probabilities=probs.tolist(),
            labels=labels,
        )

    @bentoml.api
    def predict_proba(self, request: PredictRequest) -> np.ndarray:
        """Return raw softmax probability matrix (n_samples × n_classes)."""
        X = self._preprocess(request.features)
        with torch.no_grad():
            return self.model(X).softmax(dim=-1).numpy()

    @bentoml.api
    def health(self) -> dict[str, Any]:
        """Return model tag and metadata — used for canary smoke tests."""
        return {"status": "ok", "metadata": self.metadata}
