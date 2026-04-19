"""
Step 3 — Data Preprocessing

Reads raw data from dataset/raw/, applies cleaning + normalisation + encoding,
and writes train / val / test Parquet splits to dataset/processed/.

Fitted transformers are saved to experiments/models/preprocessor.pkl so the
exact same transformations can be applied at inference time (no training/serving
skew).

Run directly:
    python scripts/preprocess.py

Or via DVC pipeline:
    dvc repro preprocess
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

RAW_DIR       = Path("dataset/raw")
PROCESSED_DIR = Path("dataset/processed")
ARTIFACT_DIR  = Path("experiments/models")
PARAMS_FILE   = Path("params.yaml")


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

def load_params() -> dict:
    return yaml.safe_load(PARAMS_FILE.read_text())["data"]


# ─────────────────────────────────────────────────────────────────────────────
# Load raw data
# ─────────────────────────────────────────────────────────────────────────────

def load_raw(raw_dir: Path) -> pd.DataFrame:
    """
    Discovers and concatenates all CSV / Parquet files in raw_dir.
    Adjust this function if your raw data has a specific layout.
    """
    csv_files     = list(raw_dir.glob("**/*.csv"))
    parquet_files = list(raw_dir.glob("**/*.parquet"))
    all_files     = csv_files + parquet_files

    if not all_files:
        raise FileNotFoundError(
            f"No CSV or Parquet files found in {raw_dir}.\n"
            "Run  python scripts/data_ingestion.py  first."
        )

    frames = []
    for f in all_files:
        df = pd.read_csv(f) if f.suffix == ".csv" else pd.read_parquet(f)
        log.info("Loaded %s  (%d rows, %d cols)", f.name, *df.shape)
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    log.info("Combined dataset: %d rows, %d cols", *combined.shape)
    return combined


# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing pipeline
# ─────────────────────────────────────────────────────────────────────────────

def build_feature_pipeline() -> Pipeline:
    """
    Impute → scale numeric features.
    Extend this pipeline with ColumnTransformer for mixed types.
    """
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])


def preprocess(df: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Returns (train_df, val_df, test_df) with a 'split' and 'label' column.
    All feature columns are floats scaled to zero mean / unit variance.
    """
    if "label" not in df.columns:
        raise ValueError(
            "'label' column not found. Rename your target column to 'label' "
            "or update this script."
        )

    # ── Encode labels ─────────────────────────────────────────────────────────
    le = LabelEncoder()
    df["label"] = le.fit_transform(df["label"])
    log.info("Classes: %s", list(le.classes_))

    # ── Split features / target ───────────────────────────────────────────────
    feature_cols = [c for c in df.columns if c != "label"]
    X = df[feature_cols].select_dtypes(include=[np.number])
    y = df["label"]
    log.info("Feature columns (%d): %s", len(X.columns), list(X.columns))

    # ── Train / val / test split ──────────────────────────────────────────────
    test_size = params["test_size"]
    val_size  = params["val_size"]
    seed      = params["random_seed"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    # val_size is relative to the remaining training data
    val_frac = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=val_frac, random_state=seed, stratify=y_train
    )
    log.info("Split sizes — train: %d  val: %d  test: %d", len(y_train), len(y_val), len(y_test))

    # ── Fit preprocessing pipeline on train only ──────────────────────────────
    pipe = build_feature_pipeline()
    X_train_t = pipe.fit_transform(X_train)
    X_val_t   = pipe.transform(X_val)
    X_test_t  = pipe.transform(X_test)

    # ── Persist fitted pipeline ───────────────────────────────────────────────
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    preprocessor_path = ARTIFACT_DIR / "preprocessor.pkl"
    with open(preprocessor_path, "wb") as f:
        pickle.dump({"pipeline": pipe, "label_encoder": le, "feature_cols": list(X.columns)}, f)
    log.info("Preprocessor saved → %s", preprocessor_path)

    # ── Build output DataFrames ───────────────────────────────────────────────
    def make_df(X_arr: np.ndarray, y_arr: pd.Series, split: str) -> pd.DataFrame:
        out = pd.DataFrame(X_arr, columns=[f"feature_{i}" for i in range(X_arr.shape[1])])
        out["label"] = y_arr.values
        out["split"] = split
        return out

    return (
        make_df(X_train_t, y_train, "train"),
        make_df(X_val_t,   y_val,   "val"),
        make_df(X_test_t,  y_test,  "test"),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    params = load_params()
    log.info("Params: %s", params)

    df = load_raw(RAW_DIR)
    train_df, val_df, test_df = preprocess(df, params)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for split_df, name in [(train_df, "train"), (val_df, "val"), (test_df, "test")]:
        out = PROCESSED_DIR / f"{name}.parquet"
        split_df.to_parquet(out, index=False)
        log.info("Wrote %s  (%d rows)", out, len(split_df))

    log.info("Preprocessing complete.")


if __name__ == "__main__":
    main()
