"""Model selection, once on CV and once on test.

Two separate steps because the two questions are separate: CV ranking works
with no test file at all, which is the common case early on, while test ranking
needs one. Each copies its winners into its own folder so later stages (fusion,
screening) read a stable, explicit set of models rather than re-deriving the
ranking from whatever the results table happens to hold.

Selection never changes the results tables. Re-running it just rewrites the
selection folder from the current rankings.
"""

import os
import shutil

import pandas as pd

from results_store import read_cv_results, read_test_results


SELECTED_CV_DIRNAME = "SelectedModels_CV"
SELECTED_TEST_DIRNAME = "SelectedModels_Test"
SELECTED_CSV = "SelectedModels.csv"
SELECTED_TXT = "SelectedModels.txt"
RANKED_CSV = "RankedModels.csv"

COMBO_KEY = ["TrainFileName", "ModelType", "ColumnName"]


def run_select_cv(config, run_folder):
    """Rank every trained variant on its CV metrics and copy the winners."""
    df = read_cv_results(run_folder)
    if df.empty:
        print("No cv_results.csv yet — run the 'train' step first.")
        return pd.DataFrame()

    out_dir = os.path.join(run_folder, SELECTED_CV_DIRNAME)
    return _select(
        df=df,
        config=config,
        out_dir=out_dir,
        rank_columns=config.get('crossvalidation_column') or [],
        basis_label="cross validation",
    )


def run_select_test(config, run_folder):
    """Rank on test metrics, once per test file, and copy the winners."""
    df = read_test_results(run_folder)
    if df.empty:
        print("No test_results.csv yet — run the 'test' step first.")
        return pd.DataFrame()

    wanted = config.get('evaluationfile_for_modelselection') or []
    if wanted:
        wanted = [wanted] if isinstance(wanted, str) else list(wanted)
        df = df[df['TestFile'].isin(wanted)]
        if df.empty:
            print(f"No test results for {wanted}; nothing to select.")
            return pd.DataFrame()

    base_dir = os.path.join(run_folder, SELECTED_TEST_DIRNAME)
    selected = []
    for test_file, group in df.groupby('TestFile', sort=False):
        safe_name = os.path.splitext(str(test_file))[0]
        out_dir = os.path.join(base_dir, safe_name)
        print(f"\n--- selecting on {test_file}")
        picked = _select(
            df=group,
            config=config,
            out_dir=out_dir,
            rank_columns=config.get('evaluation_column') or [],
            basis_label=f"test evaluation ({test_file})",
        )
        if not picked.empty:
            selected.append(picked)

    return pd.concat(selected, ignore_index=True) if selected else pd.DataFrame()


def _select(df, config, out_dir, rank_columns, basis_label):
    num_top_models = int(config.get('num_top_models', 5))
    max_per_combo = config.get('max_variants_per_combo', 1)
    if isinstance(max_per_combo, str) and max_per_combo.lower() in ('none', 'all'):
        max_per_combo = None
    elif max_per_combo is not None:
        max_per_combo = int(max_per_combo)

    train_filter = config.get('trainfile_for_modelselection') or []
    if train_filter:
        train_filter = ([train_filter] if isinstance(train_filter, str)
                        else list(train_filter))
        df = df[df['TrainFileName'].isin(
            [os.path.splitext(str(t))[0] for t in train_filter]
        )]
        if df.empty:
            print(f"No results left after filtering to train file(s) {train_filter}.")
            return pd.DataFrame()

    present = [c for c in rank_columns if c in df.columns]
    missing = [c for c in rank_columns if c not in df.columns]
    if present:
        print(f"Ranking on {basis_label}: {present}")
        if missing:
            print(f"  (ignored, not in the results table: {missing})")
        ranked = df.sort_values(by=present, ascending=[False] * len(present),
                                na_position='last')
    else:
        print(f"WARNING: none of the {basis_label} columns {rank_columns} are in "
              f"the results table; keeping the table's own order.")
        ranked = df

    # Cap variants per combo so a top-5 cannot fill up with near-identical
    # parameter settings of one model. The ranking itself keeps every row.
    if max_per_combo is not None and all(c in ranked.columns for c in COMBO_KEY):
        capped = ranked.groupby(COMBO_KEY, sort=False).head(max_per_combo)
    else:
        capped = ranked

    available = len(capped)
    if available < num_top_models:
        print(f"Only {available} model(s) available after capping; selecting all.")
        num_top_models = available
    best = capped.head(num_top_models)

    os.makedirs(out_dir, exist_ok=True)
    # Clear model copies left by an earlier selection, so the folder always shows
    # exactly the current winners. Later stages read this folder as the set of
    # chosen models, and a stale file would quietly rejoin the shortlist.
    _clear_previous_copies(out_dir)
    ranked.to_csv(os.path.join(out_dir, RANKED_CSV), index=False)
    best.to_csv(os.path.join(out_dir, SELECTED_CSV), index=False)

    tf_models = config.get('tf_models', []) or []
    copied = []
    with open(os.path.join(out_dir, SELECTED_TXT), 'w') as handle:
        for _, row in best.iterrows():
            model_dir = str(row.get('ModelPath', ''))
            handle.write(f"{model_dir}\n")
            name = _copy_model_file(row, model_dir, out_dir, tf_models)
            if name:
                copied.append(name)

    print(f"Selected {len(best)} model(s) into {out_dir} "
          f"({len(copied)} model file(s) copied).")
    return best


def _clear_previous_copies(out_dir):
    """Delete only the model files a previous selection copied here.

    Scoped to the '*_model.pkl' / '*_model.h5' names this step writes, directly
    in this folder -- never the CSVs, never anything in a subfolder, and never
    the trained models themselves (those live under Models/ and are only
    copied from).
    """
    removed = 0
    for name in os.listdir(out_dir):
        if not (name.endswith("_model.pkl") or name.endswith("_model.h5")):
            continue
        path = os.path.join(out_dir, name)
        if os.path.isfile(path):
            os.remove(path)
            removed += 1
    if removed:
        print(f"  cleared {removed} model copy/copies from the previous selection")


def _copy_model_file(row, model_dir, out_dir, tf_models):
    """Copy a variant's final model next to the selection CSV."""
    if not model_dir or not os.path.isdir(model_dir):
        print(f"  model folder missing, not copied: {model_dir}")
        return None

    is_tf = str(row.get('ModelType', '')) in tf_models
    extension = ".h5" if is_tf else ".pkl"
    source = os.path.join(model_dir, f"model{extension}")
    if not os.path.exists(source):
        print(f"  no model{extension} in {model_dir}; not copied")
        return None

    combo = os.path.basename(os.path.dirname(model_dir))
    variant = os.path.basename(model_dir)
    target_name = f"{combo}_{variant}_model{extension}"
    shutil.copy(source, os.path.join(out_dir, target_name))
    return target_name
