"""Best-model curves and model fusion, both on test data.

Three steps, matching 5.5, 6 and 6.5 of the original pipeline:

    plot-best     overlay the selected models' hit curves, per test file
    fusion        combine the selected models' test predictions
    plot-fusion   hit curves for the fusion outputs

All three need test predictions, so each stops with a warning rather than an
error when `test_data` is empty, the test step has not run, or nothing has been
selected yet.

Fusion combines the prediction parquets written by the test step instead of
re-running the models. The old pipeline reloaded the whole test file and
re-predicted once per model, which was slow and could drift from the metrics
already reported for those same models. Reading the saved predictions is fast
and is guaranteed to agree with test_results.csv.
"""

import os

import numpy as np
import pandas as pd

from steps_select import SELECTED_CSV, SELECTED_TEST_DIRNAME
from variant_utils import artifact_prefix


FUSION_DIRNAME = "Fusion"
FUSION_RESULTS_CSV = "fusion_results.csv"


# ------------------------------------------------------------ shared ----

def _selection_dirs(run_folder):
    """(test_file_stem, selection_dir) for every test file that has a selection."""
    base = os.path.join(run_folder, SELECTED_TEST_DIRNAME)
    if not os.path.isdir(base):
        return []
    found = []
    for name in sorted(os.listdir(base)):
        path = os.path.join(base, name)
        if os.path.isdir(path) and os.path.exists(os.path.join(path, SELECTED_CSV)):
            found.append((name, path))
    return found


def _require_selection(run_folder, config, step_name):
    """Selections to work on, or [] with an explanation of what is missing."""
    if not (config.get('test_data') or []):
        print(f"{step_name}: test_data is empty — these steps work on test "
              f"predictions, so there is nothing to do.")
        return []

    from results_store import read_test_results
    if read_test_results(run_folder).empty:
        print(f"{step_name}: no test_results.csv — run the 'test' step first.")
        return []

    selections = _selection_dirs(run_folder)
    if not selections:
        print(f"{step_name}: no {SELECTED_TEST_DIRNAME}/<test file>/{SELECTED_CSV} "
              f"— run 'select-test' first.")
    return selections


def _prediction_path(run_folder, test_stem, row, sorted_=False):
    prefix = artifact_prefix(
        str(row['TrainFileName']), str(row['ModelType']),
        str(row['ColumnName']), str(row['Variant']),
    )
    suffix = "_predictions_sorted.parquet" if sorted_ else "_predictions.parquet"
    return os.path.join(run_folder, "Predictions", f"{test_stem}_{prefix}{suffix}")


def _model_label(row):
    tag = str(row.get('VariantTag') or '').strip()
    variant = str(row['Variant'])
    name = f"{row['ModelType']}/{row['ColumnName']}"
    suffix = tag or variant
    return f"{name} [{suffix}]" if suffix and suffix != 'v1' else name


def _plot_hit_curves(curves, out_png, title, x_max=1000, y_max=None):
    """Overlay cumulative-hits curves plus the random-expectation baseline.

    `curves` is a list of (label, y_prob-sorted LABEL array).
    """
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    if not curves:
        return False

    plt.figure(figsize=(9, 6))
    n_total = max(len(labels) for _, labels in curves)
    cap = int(min(x_max, n_total))
    ranks = np.arange(1, cap + 1)

    plotted_max = 0
    for label, labels_sorted in curves:
        cumulative = np.cumsum(labels_sorted[:cap])
        plotted_max = max(plotted_max, int(cumulative[-1]) if len(cumulative) else 0)
        plt.plot(ranks[:len(cumulative)], cumulative, linewidth=1.6, label=label)

    # Random expectation: hit rate of the whole set, scaled by rank.
    _, first_labels = curves[0]
    hit_rate = float(np.mean(first_labels)) if len(first_labels) else 0.0
    plt.plot(ranks, hit_rate * ranks, '--', color='grey', linewidth=1.2,
             label='Random expected')

    plt.xlabel("Top-N ranked molecules")
    plt.ylabel("Cumulative hits")
    plt.title(title)
    if y_max:
        plt.ylim(0, y_max)
    else:
        plt.ylim(0, max(plotted_max * 1.1, 1))
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    return True


# ------------------------------------------------- 5.5 plot-best ----

def run_plot_best(config, run_folder):
    """Overlay the selected models' hit curves, one figure per test file."""
    selections = _require_selection(run_folder, config, "plot-best")
    written = 0

    for test_stem, selection_dir in selections:
        selected = pd.read_csv(os.path.join(selection_dir, SELECTED_CSV))
        curves = []
        for _, row in selected.iterrows():
            path = _prediction_path(run_folder, test_stem, row, sorted_=True)
            if not os.path.exists(path):
                print(f"  missing predictions, skipped: {os.path.basename(path)}")
                continue
            df = pd.read_parquet(path)
            label_col = _label_column(df)
            if label_col is None:
                continue
            curves.append((_model_label(row), df[label_col].astype(int).values))

        if not curves:
            print(f"  {test_stem}: no usable predictions; no plot written.")
            continue

        out_png = os.path.join(selection_dir, f"{test_stem}_best_models_hit_curve.png")
        if _plot_hit_curves(curves, out_png,
                            f"Selected models — {test_stem}"):
            print(f"Saved: {out_png}")
            written += 1

    return written


def _label_column(df):
    for candidate in ("LABEL", "label"):
        if candidate in df.columns:
            return candidate
    found = [c for c in df.columns if c.lower() == 'label']
    if found:
        return found[0]
    print(f"  no LABEL column in predictions ({list(df.columns)}); skipped.")
    return None


# ----------------------------------------------------- 6 fusion ----

def run_fusion(config, run_folder, run_id):
    """Combine the selected models' test predictions, per test file."""
    from eval_utils import calculate_metrics

    selections = _require_selection(run_folder, config, "fusion")
    if not selections:
        return pd.DataFrame()

    methods = config.get('fusion_method', ['mean', 'max'])
    if isinstance(methods, str):
        methods = [methods]
    methods = [m.strip().lower() for m in methods if m] or ['mean', 'max']

    try:
        binary_threshold = float(config.get('binary_threshold', 0.5))
    except (TypeError, ValueError):
        binary_threshold = 0.5

    fusion_root = os.path.join(run_folder, FUSION_DIRNAME)
    os.makedirs(fusion_root, exist_ok=True)
    results = []

    for test_stem, selection_dir in selections:
        selected = pd.read_csv(os.path.join(selection_dir, SELECTED_CSV))
        print(f"\n--- fusing {len(selected)} selected model(s) for {test_stem}")

        stacked = _stack_predictions(run_folder, test_stem, selected)
        if stacked is None:
            continue
        probs, preds, meta_df, used_rows = stacked
        if probs.shape[0] < 2:
            print(f"  only {probs.shape[0]} model(s) available; fusion needs at "
                  f"least 2. Skipped.")
            continue

        out_dir = os.path.join(fusion_root, test_stem)
        os.makedirs(out_dir, exist_ok=True)
        y_true = meta_df['LABEL'].astype(int).values
        row = {'TestFile': f"{test_stem}", 'RunId': run_id,
               'NModels': int(probs.shape[0]),
               'Models': ";".join(_model_label(r) for _, r in used_rows.iterrows())}

        if 'mean' in methods:
            y_prob = probs.mean(axis=0)
            y_pred = preds.mean(axis=0).round().astype(int)
            row.update(_score_and_write(
                'mean', y_prob, y_pred, y_true, meta_df, out_dir, test_stem,
                calculate_metrics, config))

        if 'max' in methods:
            y_prob = probs.max(axis=0)
            y_pred = (y_prob > binary_threshold).astype(int)
            row.update(_score_and_write(
                'max', y_prob, y_pred, y_true, meta_df, out_dir, test_stem,
                calculate_metrics, config))

        if 'weighted' in methods:
            weights = _train_weighted_meta(config, run_folder, used_rows, out_dir)
            if weights is None:
                print("  weighted fusion skipped (see the message above).")
            else:
                meta, order = weights
                y_prob = meta.predict_proba(probs[order].T)[:, 1]
                y_pred = (y_prob > binary_threshold).astype(int)
                row.update(_score_and_write(
                    'weighted', y_prob, y_pred, y_true, meta_df, out_dir,
                    test_stem, calculate_metrics, config))

        results.append(row)

    if not results:
        return pd.DataFrame()

    frame = pd.DataFrame(results)
    frame.to_csv(os.path.join(fusion_root, FUSION_RESULTS_CSV), index=False)
    print(f"\nSaved {os.path.join(fusion_root, FUSION_RESULTS_CSV)}")
    return frame


def _stack_predictions(run_folder, test_stem, selected):
    """(probs, preds, meta, rows) from the unsorted prediction parquets.

    The unsorted files keep the test file's row order, so every model's column
    lines up row for row. SMILES are compared across models to be sure of that
    rather than assuming it.
    """
    probs, preds, keep_rows = [], [], []
    reference = None

    for _, row in selected.iterrows():
        path = _prediction_path(run_folder, test_stem, row, sorted_=False)
        if not os.path.exists(path):
            print(f"  missing predictions, skipped: {os.path.basename(path)}")
            continue
        df = pd.read_parquet(path)
        label_col = _label_column(df)
        if label_col is None:
            continue

        smiles_col = 'SMILES' if 'SMILES' in df.columns else df.columns[0]
        if reference is None:
            reference = df[[smiles_col, label_col]].reset_index(drop=True)
            reference.columns = ['SMILES', 'LABEL']
        elif len(df) != len(reference) or not (
                df[smiles_col].reset_index(drop=True) == reference['SMILES']).all():
            print(f"  {_model_label(row)}: predictions do not line up with the "
                  f"other models (different rows or order); skipped.")
            continue

        probs.append(df['y_prob'].values.astype(float))
        preds.append(df['y_pred'].values.astype(int))
        keep_rows.append(row)

    if not probs:
        print(f"  {test_stem}: no usable predictions; nothing to fuse.")
        return None

    return (np.vstack(probs), np.vstack(preds), reference,
            pd.DataFrame(keep_rows).reset_index(drop=True))


def _score_and_write(method, y_prob, y_pred, y_true, meta_df, out_dir, test_stem,
                     calculate_metrics, config):
    """Metrics for one fusion method, plus its prediction parquets."""
    # calculate_metrics ignores its first argument (the clustering metric that
    # used it is disabled), so the predictions alone are enough here.
    metrics = calculate_metrics(
        None, y_true, y_pred, y_prob,
        area_hits_K=int(config.get('area_hits_K', 500)),
    )

    out = meta_df.copy()
    out['y_pred'] = y_pred
    out['y_prob'] = y_prob
    out.to_parquet(os.path.join(out_dir, f"fusion_{method}_{test_stem}.parquet"),
                   index=False)
    out.sort_values('y_prob', ascending=False).to_parquet(
        os.path.join(out_dir, f"fusion_{method}_sorted_{test_stem}.parquet"),
        index=False)

    print(f"  {method}: Hits@50 = {metrics.get('HitsAt50')}, "
          f"Hits@200 = {metrics.get('HitsAt200')}")
    return {f"{method}_{k}": v for k, v in metrics.items()}


def _train_weighted_meta(config, run_folder, used_rows, out_dir):
    """Logistic-regression fusion weights, fitted on one CV fold.

    Picks the fold where the selected models do best on average (mean Hit@200),
    joins their per-fold CV predictions on SMILES, and fits a logistic
    regression. Returns (fitted model, row order) or None.
    """
    from sklearn.linear_model import LogisticRegression

    cv_dir = os.path.join(run_folder, "CVResults")
    if not os.path.isdir(cv_dir):
        print("  no CVResults folder; weighted fusion needs CV predictions.")
        return None

    # cv fold indices are only consistent within one train file.
    train_counts = used_rows['TrainFileName'].value_counts()
    dominant = train_counts.idxmax()
    if len(train_counts) > 1:
        print(f"  selected models span several train files "
              f"{list(train_counts.index)}; weighted fusion uses only "
              f"'{dominant}'.")
    rows = used_rows[used_rows['TrainFileName'] == dominant]
    if len(rows) < 2:
        print("  fewer than 2 models share a train file; weighted fusion skipped.")
        return None

    def fold_path(row, fold_n):
        prefix = artifact_prefix(str(row['TrainFileName']), str(row['ModelType']),
                                 str(row['ColumnName']), str(row['Variant']))
        return os.path.join(cv_dir, f"{prefix}_fold{fold_n}_predictions.parquet")

    # Which folds exist for every selected model?
    fold_numbers = []
    fold_n = 1
    while True:
        paths = [fold_path(row, fold_n) for _, row in rows.iterrows()]
        if not all(os.path.exists(p) for p in paths):
            break
        fold_numbers.append(fold_n)
        fold_n += 1
    if not fold_numbers:
        print("  no CV fold shared by all selected models; weighted fusion skipped.")
        return None

    best_fold, best_score = None, -np.inf
    for n in fold_numbers:
        scores = []
        for _, row in rows.iterrows():
            df = pd.read_parquet(fold_path(row, n))
            label_col = _label_column(df)
            if label_col is None:
                continue
            top = df.sort_values('y_prob', ascending=False).head(200)
            scores.append(int(top[label_col].sum()))
        if scores and float(np.mean(scores)) > best_score:
            best_fold, best_score = n, float(np.mean(scores))

    if best_fold is None:
        print("  could not score any CV fold; weighted fusion skipped.")
        return None

    merged, order = None, []
    for position, (_, row) in enumerate(rows.iterrows()):
        df = pd.read_parquet(fold_path(row, best_fold))
        label_col = _label_column(df)
        column_id = f"m{position}"
        piece = df[['SMILES', label_col, 'y_prob']].rename(
            columns={'y_prob': column_id, label_col: 'LABEL'})
        merged = piece if merged is None else merged.merge(
            piece.drop(columns=['LABEL']), on='SMILES', how='inner')
        order.append(used_rows.index[used_rows['ModelPath'] == row['ModelPath']][0])

    model_cols = [f"m{i}" for i in range(len(rows))]
    if merged is None or merged.empty or len(merged) < 10:
        print("  too few shared CV rows; weighted fusion skipped.")
        return None

    X_meta = merged[model_cols].values.astype(float)
    y_meta = merged['LABEL'].astype(int).values
    if len(np.unique(y_meta)) < 2:
        print("  the chosen CV fold has one class only; weighted fusion skipped.")
        return None

    meta = LogisticRegression(
        class_weight='balanced',
        C=float(config.get('fusion_weighted_C', 1.0)),
        max_iter=500,
    )
    meta.fit(X_meta, y_meta)

    pd.DataFrame({
        'model': [_model_label(r) for _, r in rows.iterrows()] + ['__intercept__'],
        'coefficient': list(meta.coef_[0]) + [float(meta.intercept_[0])],
    }).to_csv(os.path.join(out_dir, "fusion_weights.csv"), index=False)
    print(f"  weighted: fold {best_fold} chosen (mean Hit@200 = {best_score:.1f}), "
          f"fitted on {len(merged)} rows ({int(y_meta.sum())} positives)")

    return meta, np.array(order)


# ----------------------------------------------- 6.5 plot-fusion ----

def run_plot_fusion(config, run_folder):
    """Hit curves for the fusion outputs, one figure per test file."""
    fusion_root = os.path.join(run_folder, FUSION_DIRNAME)
    if not os.path.isdir(fusion_root):
        print(f"plot-fusion: no {FUSION_DIRNAME} folder — run the 'fusion' step first.")
        return 0

    import glob
    written = 0
    for test_stem in sorted(os.listdir(fusion_root)):
        out_dir = os.path.join(fusion_root, test_stem)
        if not os.path.isdir(out_dir):
            continue

        curves = []
        for path in sorted(glob.glob(os.path.join(out_dir, "fusion_*_sorted_*.parquet"))):
            method = os.path.basename(path).split('_')[1]
            df = pd.read_parquet(path)
            label_col = _label_column(df)
            if label_col is not None:
                curves.append((f"fusion {method}", df[label_col].astype(int).values))

        if not curves:
            print(f"  {test_stem}: no fusion predictions found.")
            continue

        out_png = os.path.join(out_dir, f"{test_stem}_fusion_hit_curve.png")
        if _plot_hit_curves(curves, out_png, f"Fusion — {test_stem}"):
            print(f"Saved: {out_png}")
            written += 1

    return written
