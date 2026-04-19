"""
Drift Simulator — generates a synthetic production batch to test the
monitoring pipeline without needing real production traffic.

Three drift modes:
  none    — batch drawn from the same distribution as training data
  gradual — mean shift applied progressively across features
  sudden  — large mean shift on a random subset of features

Usage:
    python scripts/simulate_drift.py --mode none    --output dataset/production/batch_clean.parquet
    python scripts/simulate_drift.py --mode gradual --output dataset/production/batch_gradual.parquet
    python scripts/simulate_drift.py --mode sudden  --output dataset/production/batch_sudden.parquet

Then run monitoring:
    python scripts/monitor.py --current dataset/production/batch_sudden.parquet
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

TRAIN_FILE = Path("dataset/processed/train.parquet")


def load_reference() -> pd.DataFrame:
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Training split not found at {TRAIN_FILE}.\n"
            "Run  dvc repro preprocess  first."
        )
    return pd.read_parquet(TRAIN_FILE)


def simulate(mode: str, n_rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ref = load_reference()
    feat_cols = [c for c in ref.columns if c not in ("label", "split")]

    ref_values = ref[feat_cols].values
    ref_mean   = ref_values.mean(axis=0)
    ref_std    = ref_values.std(axis=0)

    if mode == "none":
        # Same distribution — no drift
        X = rng.normal(loc=ref_mean, scale=ref_std, size=(n_rows, len(feat_cols)))
        log.info("Generated clean batch  (no drift)  — %d rows", n_rows)

    elif mode == "gradual":
        # Mean shift of 0.5σ on all features — subtle drift
        shift = 0.5 * ref_std
        X = rng.normal(loc=ref_mean + shift, scale=ref_std, size=(n_rows, len(feat_cols)))
        log.info("Generated gradual-drift batch (+0.5σ shift) — %d rows", n_rows)

    elif mode == "sudden":
        # Large shift (2σ) on 50% of features — obvious drift
        n_drifted = max(1, len(feat_cols) // 2)
        drifted_idx = rng.choice(len(feat_cols), size=n_drifted, replace=False)
        shift = np.zeros(len(feat_cols))
        shift[drifted_idx] = 2.0 * ref_std[drifted_idx]
        X = rng.normal(loc=ref_mean + shift, scale=ref_std, size=(n_rows, len(feat_cols)))
        log.info(
            "Generated sudden-drift batch (+2σ on %d/%d features) — %d rows",
            n_drifted, len(feat_cols), n_rows,
        )

    else:
        raise ValueError(f"Unknown mode '{mode}'. Choose: none | gradual | sudden")

    df = pd.DataFrame(X, columns=feat_cols)
    # Sample labels from the reference distribution
    df["label"] = rng.choice(ref["label"].values, size=n_rows, replace=True)
    return df


def main() -> None:
    p = argparse.ArgumentParser(description="Generate a synthetic production batch for drift testing")
    p.add_argument("--mode",   default="sudden",   choices=["none", "gradual", "sudden"])
    p.add_argument("--rows",   default=300,         type=int, help="Number of rows to generate")
    p.add_argument("--seed",   default=99,          type=int)
    p.add_argument("--output", default="dataset/production/batch.parquet",
                   help="Output path for the simulated batch")
    args = p.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    df = simulate(args.mode, args.rows, args.seed)
    df.to_parquet(out, index=False)
    log.info("Saved → %s  (%d rows, %d cols)", out, *df.shape)

    print(f"\nNext: run monitoring against this batch:")
    print(f"  python scripts/monitor.py --current {out}")


if __name__ == "__main__":
    main()
