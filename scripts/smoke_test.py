"""
Deployment smoke test — sends a synthetic batch to the running BentoML
service and asserts the response shape is correct.

Usage:
    # Against local dev server
    python scripts/smoke_test.py

    # Against a deployed endpoint
    python scripts/smoke_test.py --url http://your-endpoint:3000

Exit codes:
    0  smoke test passed
    1  smoke test failed (bad status code or unexpected response shape)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import urllib.request
from pathlib import Path

import numpy as np
import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

PARAMS_FILE = Path("params.yaml")


def load_input_dim() -> int:
    raw = yaml.safe_load(PARAMS_FILE.read_text())
    # Try to infer from processed data; fall back to a sensible default
    try:
        import pandas as pd
        df = pd.read_parquet("dataset/processed/test.parquet").head(1)
        return len([c for c in df.columns if c not in ("label", "split")])
    except Exception:
        return raw.get("model", {}).get("input_dim", 10)


def run_smoke_test(base_url: str) -> bool:
    input_dim  = load_input_dim()
    num_classes = yaml.safe_load(PARAMS_FILE.read_text()).get("model", {}).get("num_classes", 10)

    # Build a random batch of 4 samples
    batch = np.random.randn(4, input_dim).tolist()
    payload = json.dumps({"features": batch}).encode()

    passed = True

    for endpoint in ("/predict", "/predict_proba"):
        url = base_url.rstrip("/") + endpoint
        log.info("POST %s  (batch_size=4, input_dim=%d)", url, input_dim)

        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                status = resp.status
                body   = json.loads(resp.read().decode())
        except Exception as exc:
            log.error("Request failed: %s", exc)
            passed = False
            continue

        if status != 200:
            log.error("  status=%d (expected 200)", status)
            passed = False
            continue

        # Validate /predict response shape
        if endpoint == "/predict":
            assert "predictions"   in body, "missing 'predictions'"
            assert "probabilities" in body, "missing 'probabilities'"
            assert "labels"        in body, "missing 'labels'"
            assert len(body["predictions"])   == 4, f"expected 4 predictions, got {len(body['predictions'])}"
            assert len(body["probabilities"]) == 4, f"expected 4 proba rows"
            assert len(body["probabilities"][0]) == num_classes, \
                f"expected {num_classes} classes, got {len(body['probabilities'][0])}"
            log.info("  /predict OK — predictions: %s", body["predictions"])

        # Validate /predict_proba response shape
        if endpoint == "/predict_proba":
            arr = np.array(body)
            assert arr.shape == (4, num_classes), \
                f"expected shape (4, {num_classes}), got {arr.shape}"
            log.info("  /predict_proba OK — shape: %s", arr.shape)

    # Health check
    health_url = base_url.rstrip("/") + "/health"
    req = urllib.request.Request(
        health_url,
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            health = json.loads(resp.read().decode())
            assert health.get("status") == "ok", f"unexpected health: {health}"
            log.info("  /health OK — model tag: %s", health.get("model"))
    except Exception as exc:
        log.warning("  /health check failed: %s (non-fatal)", exc)

    return passed


def main() -> None:
    p = argparse.ArgumentParser(description="Smoke test for the BentoML inference service")
    p.add_argument("--url", default="http://localhost:3000", help="Base URL of the service")
    args = p.parse_args()

    log.info("Running smoke test against %s", args.url)
    passed = run_smoke_test(args.url)

    if passed:
        log.info("Smoke test PASSED.")
        sys.exit(0)
    else:
        log.error("Smoke test FAILED.")
        sys.exit(1)


if __name__ == "__main__":
    main()
