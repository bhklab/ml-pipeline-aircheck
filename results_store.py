"""The two results tables for a run folder.

    cv_results.csv     one row per variant                     (training / CV)
    test_results.csv   one row per variant per test file       (evaluation)

Keeping them separate is what stops the row multiplication of the old single
results.csv: the test step appended to the same table it read from, so every
pass multiplied the rows by the number of test files. Here each table is
upserted on its own key, so re-running a step refreshes rows instead of
duplicating them, and the test step never rewrites training rows.

Rows carry identity + outcome only. The config that produced a variant lives in
its own folder (Models/<combo>/<variant>/config.yaml) and a snapshot of each
invocation goes to Configs/ -- so the tables stay narrow and comparable even
when runs use very different settings.
"""

import os
from datetime import datetime

import pandas as pd


CV_RESULTS_FILENAME = "cv_results.csv"
TEST_RESULTS_FILENAME = "test_results.csv"
VARIANTS_FILENAME = "variants.csv"

# Identity of a trained model.
CV_KEY = ["TrainFileName", "ModelType", "ColumnName", "Variant"]
# Identity of one evaluation of a trained model.
TEST_KEY = CV_KEY + ["TestFile"]

# Leading, human-ordered columns; metrics follow, then anything else.
CV_LEAD = CV_KEY + [
    "VariantTag", "HPOMode", "TrainNegRatio", "UsedHyperParameters", "ModelPath",
    "TrainPath", "RunId", "Date", "Time",
]
TEST_LEAD = TEST_KEY + [
    "VariantTag", "TrainNegRatio", "UsedHyperParameters", "ModelPath", "TestPath",
    "RunId", "Date", "Time",
]


def cv_results_path(run_folder):
    return os.path.join(run_folder, CV_RESULTS_FILENAME)


def test_results_path(run_folder):
    return os.path.join(run_folder, TEST_RESULTS_FILENAME)


def read_cv_results(run_folder):
    return _read_table(cv_results_path(run_folder), CV_KEY)


def read_test_results(run_folder):
    return _read_table(test_results_path(run_folder), TEST_KEY)


def _read_table(path, key_columns):
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    # Key columns are compared as text so a CSV round-trip can't turn a key
    # into a float and stop two runs from matching.
    for col in key_columns:
        if col in df.columns:
            df[col] = df[col].astype(str)
    return df


def upsert_cv_row(run_folder, row):
    """Insert or replace the cv_results row for this variant."""
    return _upsert(cv_results_path(run_folder), CV_KEY, CV_LEAD, row)


def upsert_test_row(run_folder, row):
    """Insert or replace the test_results row for this (variant, test file)."""
    return _upsert(test_results_path(run_folder), TEST_KEY, TEST_LEAD, row)


def _upsert(path, key_columns, lead_columns, row):
    row = dict(row)
    now = datetime.now()
    row.setdefault("Date", now.date().isoformat())
    row.setdefault("Time", now.strftime("%H:%M:%S"))
    row = {k: _flatten(v) for k, v in row.items()}

    missing = [k for k in key_columns if not row.get(k)]
    if missing:
        raise ValueError(f"Cannot write results row without key column(s): {missing}")

    existing = _read_table(path, key_columns)
    if not existing.empty:
        mask = pd.Series(True, index=existing.index)
        for col in key_columns:
            if col not in existing.columns:
                mask = pd.Series(False, index=existing.index)
                break
            mask &= existing[col].astype(str) == str(row[col])
        existing = existing[~mask]

    combined = pd.concat([existing, pd.DataFrame([row])], ignore_index=True, sort=False)
    combined = combined[_order_columns(combined.columns, lead_columns)]
    combined.to_csv(path, index=False)
    return combined


def _order_columns(columns, lead_columns):
    columns = list(columns)
    lead = [c for c in lead_columns if c in columns]
    rest = [c for c in columns if c not in lead]
    metrics = sorted(c for c in rest if c.startswith(("CV_", "Test_")))
    other = [c for c in rest if c not in metrics]
    return lead + other + metrics


def _flatten(value):
    """CSV-safe scalar. Lists become comma-joined, dicts keep their repr."""
    if isinstance(value, (list, tuple)):
        return ','.join(map(str, value))
    return value


def tested_pairs(run_folder):
    """Set of (TrainFileName, ModelType, ColumnName, Variant, TestFile) already done."""
    df = read_test_results(run_folder)
    if df.empty or any(col not in df.columns for col in TEST_KEY):
        return set()
    return {
        tuple(str(v) for v in record)
        for record in df[TEST_KEY].itertuples(index=False, name=None)
    }


def write_variants_index(run_folder):
    """Rebuild variants.csv: every variant with its recipe and headline metrics.

    A convenience view, so the whole experiment can be read as one table
    without opening variant folders. Derived -- safe to delete at any time.
    """
    import json
    from variant_utils import RECIPE_FILENAME, models_root

    root = models_root(run_folder)
    rows = []
    if os.path.isdir(root):
        for combo in sorted(os.listdir(root)):
            combo_dir = os.path.join(root, combo)
            if not os.path.isdir(combo_dir):
                continue
            for variant_id in sorted(os.listdir(combo_dir)):
                variant_dir = os.path.join(combo_dir, variant_id)
                if not os.path.isdir(variant_dir):
                    continue
                recipe = None
                recipe_path = os.path.join(variant_dir, RECIPE_FILENAME)
                if os.path.exists(recipe_path):
                    try:
                        with open(recipe_path, 'r') as f:
                            recipe = json.load(f)
                    except (OSError, ValueError):
                        recipe = None
                rows.append({
                    "Combo": combo,
                    "Variant": variant_id,
                    "ModelPath": variant_dir,
                    "Recipe": json.dumps(recipe, sort_keys=True) if recipe else "",
                })

    if not rows:
        return pd.DataFrame()

    index = pd.DataFrame(rows)
    cv = read_cv_results(run_folder)
    if not cv.empty and "ModelPath" in cv.columns:
        metric_cols = [c for c in cv.columns if c.startswith("CV_")]
        keep = ["ModelPath", "UsedHyperParameters"] + metric_cols
        keep = [c for c in keep if c in cv.columns]
        index = index.merge(cv[keep], on="ModelPath", how="left")

    index.to_csv(os.path.join(run_folder, VARIANTS_FILENAME), index=False)
    return index
