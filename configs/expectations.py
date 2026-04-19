"""
Expectation Suite definitions for Great Expectations.

Each function builds and saves one suite to the GX context.
Add or tighten expectations here as you learn more about your data.

Suites:
  - raw_data_suite      : structural checks on freshly ingested data
  - processed_data_suite: statistical checks after preprocessing
"""

from __future__ import annotations

import great_expectations as gx
from great_expectations.core.expectation_suite import ExpectationSuite


# ─────────────────────────────────────────────────────────────────────────────
# Raw data suite
# Checks that the ingested CSV/Parquet file has the right shape and no
# obvious corruption before any expensive preprocessing begins.
# ─────────────────────────────────────────────────────────────────────────────

def build_raw_suite(context: gx.DataContext) -> ExpectationSuite:
    suite_name = "raw_data_suite"

    suite = context.suites.add(ExpectationSuite(name=suite_name))

    # ── Schema ───────────────────────────────────────────────────────────────

    # Dataset must not be empty
    suite.add_expectation(gx.expectations.ExpectTableRowCountToBeGreaterThan(value=0))

    # Column count sanity check — update min/max to match your schema
    suite.add_expectation(
        gx.expectations.ExpectTableColumnCountToBeBetween(min_value=2, max_value=500)
    )

    # Required columns must exist — update this list for your dataset
    suite.add_expectation(
        gx.expectations.ExpectTableColumnsToMatchSet(
            column_set=["label"],          # add your actual column names here
            exact_match=False,             # allows extra columns
        )
    )

    # ── Completeness ─────────────────────────────────────────────────────────

    # Label column must have no nulls
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToNotBeNull(column="label")
    )

    # ── Value validity ────────────────────────────────────────────────────────

    # Labels must be a known set of values — update to your class names
    suite.add_expectation(
        gx.expectations.ExpectColumnDistinctValuesToBeInSet(
            column="label",
            value_set=None,                # set to e.g. [0, 1, 2] to enforce classes
        )
    )

    context.suites.update(suite)
    return suite


# ─────────────────────────────────────────────────────────────────────────────
# Processed data suite
# Checks statistical properties AFTER preprocessing.  These expectations
# are tighter because the data should now be clean and normalised.
# ─────────────────────────────────────────────────────────────────────────────

def build_processed_suite(context: gx.DataContext) -> ExpectationSuite:
    suite_name = "processed_data_suite"

    suite = context.suites.add(ExpectationSuite(name=suite_name))

    # ── Row counts ────────────────────────────────────────────────────────────

    suite.add_expectation(gx.expectations.ExpectTableRowCountToBeGreaterThan(value=0))

    # ── Splits must all be present ────────────────────────────────────────────

    suite.add_expectation(
        gx.expectations.ExpectTableColumnsToMatchSet(
            column_set=["split"],
            exact_match=False,
        )
    )
    suite.add_expectation(
        gx.expectations.ExpectColumnDistinctValuesToBeInSet(
            column="split",
            value_set=["train", "val", "test"],
        )
    )

    # ── Normalisation check ───────────────────────────────────────────────────
    # Numeric features should be roughly zero-centred after StandardScaler.
    # Adjust column names and tolerances to match your features.

    suite.add_expectation(
        gx.expectations.ExpectColumnMeanToBeBetween(
            column="feature_0",            # replace with a real numeric column
            min_value=-0.5,
            max_value=0.5,
        )
    )

    # ── No nulls after preprocessing ─────────────────────────────────────────

    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToNotBeNull(column="label")
    )

    context.suites.update(suite)
    return suite


# ─────────────────────────────────────────────────────────────────────────────
# Entry point — run directly to register both suites
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ctx = gx.get_context(mode="file", project_root_dir=".")
    raw   = build_raw_suite(ctx)
    proc  = build_processed_suite(ctx)
    print(f"Registered suites: {raw.name}, {proc.name}")
