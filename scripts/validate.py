"""
Step 2 — Data Validation (Great Expectations)

Validates a CSV or Parquet file against a named Expectation Suite and exits
with code 1 if any expectation fails — so the DVC pipeline stops immediately
rather than training on bad data.

Usage:
    python scripts/validate.py --file dataset/raw/data.csv --suite raw_data_suite
    python scripts/validate.py --file dataset/processed/data.parquet --suite processed_data_suite

Exit codes:
    0  all expectations passed
    1  one or more expectations failed (pipeline blocked)
    2  bad arguments or file not found
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import great_expectations as gx
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

REPORTS_DIR = Path("experiments/reports/gx")


# ─────────────────────────────────────────────────────────────────────────────
# Load data
# ─────────────────────────────────────────────────────────────────────────────

def load_dataframe(file_path: Path) -> pd.DataFrame:
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(file_path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(file_path)
    if suffix == ".json":
        return pd.read_json(file_path)
    raise ValueError(f"Unsupported file format: {suffix}. Use CSV, Parquet, or JSON.")


# ─────────────────────────────────────────────────────────────────────────────
# Validation
# ─────────────────────────────────────────────────────────────────────────────

def validate(file_path: Path, suite_name: str) -> bool:
    """
    Run the named Expectation Suite against file_path.
    Returns True if all expectations pass, False otherwise.
    """
    log.info("Loading data: %s", file_path)
    df = load_dataframe(file_path)
    log.info("Rows: %d  Columns: %d", *df.shape)

    log.info("Connecting to GX context...")
    context = gx.get_context(mode="file", project_root_dir=".")

    # Ensure the suite exists — if not, auto-register it from configs/expectations.py
    suite_names = [s.name for s in context.suites.all()]
    if suite_name not in suite_names:
        log.info("Suite '%s' not found — registering from configs/expectations.py...", suite_name)
        from configs.expectations import build_raw_suite, build_processed_suite  # noqa: PLC0415
        if suite_name == "raw_data_suite":
            build_raw_suite(context)
        elif suite_name == "processed_data_suite":
            build_processed_suite(context)
        else:
            log.error("Unknown suite '%s'. Add it to configs/expectations.py.", suite_name)
            sys.exit(2)

    # Build an in-memory data source for this run
    data_source = context.data_sources.add_pandas(name="runtime_source")
    data_asset  = data_source.add_dataframe_asset(name="runtime_asset")
    batch_def   = data_asset.add_batch_definition_whole_dataframe("runtime_batch")

    suite       = context.suites.get(suite_name)
    vd          = context.validation_definitions.add(
        gx.ValidationDefinition(
            name=f"validate_{suite_name}",
            data=batch_def,
            suite=suite,
        )
    )

    log.info("Running suite: %s", suite_name)
    result = vd.run(batch_parameters={"dataframe": df})

    # ── Write JSON report ─────────────────────────────────────────────────────
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / f"{suite_name}_report.json"
    report = {
        "suite":    suite_name,
        "file":     str(file_path),
        "success":  result["success"],
        "statistics": result.get("statistics", {}),
        "results": [
            {
                "expectation": r["expectation_config"]["type"],
                "success":     r["success"],
                "result":      r.get("result", {}),
            }
            for r in result["results"]
        ],
    }
    report_path.write_text(json.dumps(report, indent=2, default=str))
    log.info("Report written → %s", report_path)

    # ── Print summary ─────────────────────────────────────────────────────────
    stats = result.get("statistics", {})
    total    = stats.get("evaluated_expectations", "?")
    success  = stats.get("successful_expectations", "?")
    failed   = stats.get("unsuccessful_expectations", 0)

    log.info("Results: %s/%s expectations passed.", success, total)

    if failed:
        log.error("VALIDATION FAILED — %d expectation(s) did not pass:", failed)
        for r in result["results"]:
            if not r["success"]:
                log.error("  ✗ %s | result: %s", r["expectation_config"]["type"], r.get("result", {}))
    else:
        log.info("VALIDATION PASSED — all expectations met.")

    # Clean up runtime objects so re-runs don't accumulate
    context.validation_definitions.delete(f"validate_{suite_name}")

    return bool(result["success"])


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate a dataset with Great Expectations")
    p.add_argument("--file",  required=True, help="Path to CSV or Parquet file to validate")
    p.add_argument(
        "--suite",
        default="raw_data_suite",
        choices=["raw_data_suite", "processed_data_suite"],
        help="Expectation suite to run (default: raw_data_suite)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    file_path = Path(args.file)

    if not file_path.exists():
        log.error("File not found: %s", file_path)
        sys.exit(2)

    passed = validate(file_path, args.suite)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
