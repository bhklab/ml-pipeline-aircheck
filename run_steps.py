"""Step runner for the AIRCHECK ML pipeline.

Each step is invoked on its own, so a large experiment can be built up over
several runs instead of one long pass:

    python run_steps.py folds         --config config.yaml
    python run_steps.py cluster-folds --config config.yaml   # cluster_metrics: 'Y' only
    python run_steps.py train         --config config_rf_all_fingerprints.yaml
    python run_steps.py train         --config config_many_models_ecfp4.yaml
    python run_steps.py select-cv     --config config.yaml
    python run_steps.py cluster-test  --config config.yaml   # cluster_metrics: 'Y' only
    python run_steps.py test          --config config.yaml
    python run_steps.py select-test   --config config.yaml
    python run_steps.py fusion        --config config.yaml
    python run_steps.py screen-fingerprint --config config.yaml  # if needed
    python run_steps.py screen        --config config.yaml
    python run_steps.py screen-select --config config.yaml
    python run_steps.py screen-cluster --config config.yaml

The two cluster-* steps build the cluster JSONs the ClustersAt{K} /
ClusterFracAt{K} columns are read from. They are separate steps because the
clustering depends only on the molecules, not on the model: done once here, it
is reused by every model trained or tested on the same split. Skip them and
those columns come out nan with a message naming the step to run.

`run_name` identifies the EXPERIMENT, not a single run. Every step above writes
into that one run folder, folds are built once and reused by every later train
run, and results accumulate. Run folders live under `Runs/`, which .gitignore
excludes as a whole, so output never needs a gitignore line of its own:

    Runs/{run_name}/
        CVFolds/            fold indices + folds_meta.json (built once)
                            fold_N_clusters.json  (cluster-folds step)
        TestClusters/       per-test-file cluster labels (cluster-test step)
        Configs/            a snapshot of the config for every invocation
        Models/<combo>/<variant>/   model.pkl, recipe.json, config.yaml
        CVResults/          per-fold prediction parquets and CV plots
        Predictions/        test prediction parquets and plots
        cv_results.csv      one row per variant
        test_results.csv    one row per variant per test file
        variants.csv        every variant with its recipe (derived)
        SelectedModels_CV/      top models ranked on CV
        SelectedModels_Test/    top models ranked on test, per test file
        Fusion/             fused test predictions, per test file
        Screen/<library>/   screening output: per-model scores, the per-model
                            top-N, the agreement report, and the pooled
                            nominations that clustering then reduces
        runs.csv            which invocation did what, and when

Fingerprinted screening libraries are the one output written OUTSIDE the run
folder: `<library>_withfp.parquet` is saved next to the source library, because
it is reusable across experiments and can be far larger than a run folder should
hold.
"""

import argparse
import os
import sys
from datetime import datetime

import pandas as pd
import yaml

from config_utils import run_folder_path, validate_config


RUNS_LOG = "runs.csv"
CONFIGS_DIRNAME = "Configs"


def load_run(config_name, step):
    """Validate the config, prepare the run folder, snapshot the config.

    Returns (config, run_folder, run_id). The snapshot is what makes a step
    reproducible after the fact: the config you ran is stored under Configs/
    even if you edit config.yaml five minutes later.
    """
    config = validate_config(config_name)
    run_folder = run_folder_path(config)
    os.makedirs(run_folder, exist_ok=True)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    configs_dir = os.path.join(run_folder, CONFIGS_DIRNAME)
    os.makedirs(configs_dir, exist_ok=True)
    snapshot_name = f"{run_id}_{step}.yaml"
    with open(os.path.join(configs_dir, snapshot_name), 'w') as handle:
        yaml.safe_dump(config, handle, default_flow_style=False, sort_keys=True)

    _append_run_log(run_folder, {
        'RunId': run_id,
        'Step': step,
        'ConfigFile': config_name,
        'ConfigSnapshot': os.path.join(CONFIGS_DIRNAME, snapshot_name),
        'Date': datetime.now().date().isoformat(),
        'Time': datetime.now().strftime("%H:%M:%S"),
    })

    print(f"Run folder: {run_folder}   step: {step}   run id: {run_id}")
    return config, run_folder, run_id


def _append_run_log(run_folder, row):
    path = os.path.join(run_folder, RUNS_LOG)
    frame = pd.DataFrame([row])
    if os.path.exists(path):
        frame.to_csv(path, mode='a', header=False, index=False)
    else:
        frame.to_csv(path, index=False)


# ---------------------------------------------------------------- steps ----

def step_folds(args):
    """Build the CV folds for this dataset, once, plus the per-fold UMAP plots."""
    from folds_utils import build_folds, read_folds_meta

    config, run_folder, _ = load_run(args.config, 'folds')
    meta = build_folds(config, run_folder, force=args.force)

    if args.no_plots:
        return
    if meta is None:
        meta = read_folds_meta(run_folder)
    if meta and meta.get('has_kept_index'):
        # The UMAP helper indexes the raw training file, so it would mis-map
        # folds that were built after dropping rows. Better no plot than a
        # misleading one.
        print("Skipping fold UMAP plots: these folds were built after dropping "
              "rows with a missing fingerprint or label, and the UMAP helper "
              "indexes the unfiltered file.")
        return

    from model_utils import plot_cv_folds_umap
    try:
        # The helper gates itself on Train == 'Y'; asking for this step is the
        # intent, so make the gate pass.
        plot_cv_folds_umap({**config, 'Train': 'Y'}, run_folder)
    except Exception as exc:
        print(f"Fold UMAP plots skipped ({type(exc).__name__}: {exc})")


def step_cluster_folds(args):
    """Cluster each CV fold's actives once, for the cluster metrics."""
    from steps_cluster import run_cluster_folds
    config, run_folder, _ = load_run(args.config, 'cluster-folds')
    run_cluster_folds(config, run_folder, force=args.force)


def step_cluster_test(args):
    """Cluster each test file's actives once, for the cluster metrics."""
    from steps_cluster import run_cluster_test
    config, run_folder, _ = load_run(args.config, 'cluster-test')
    run_cluster_test(config, run_folder, force=args.force)


def step_train(args):
    """Train every (model, column, variant) the config asks for."""
    from steps_train import run_train

    config, run_folder, run_id = load_run(args.config, 'train')
    run_train(config, run_folder, run_id, force=args.force,
              fresh_hpo=args.fresh_hpo,
              allow_fold_mismatch=args.allow_fold_mismatch)


def step_test(args):
    """Evaluate trained variants that have not been scored on the test data yet."""
    from steps_test import run_test

    config, run_folder, run_id = load_run(args.config, 'test')
    run_test(config, run_folder, run_id, retest=args.retest)


def step_select_cv(args):
    from steps_select import run_select_cv

    config, run_folder, _ = load_run(args.config, 'select-cv')
    run_select_cv(config, run_folder)


def step_select_test(args):
    from steps_select import run_select_test

    config, run_folder, _ = load_run(args.config, 'select-test')
    run_select_test(config, run_folder)


def step_plot_best(args):
    """Overlay the selected models' hit curves, per test file."""
    from steps_fusion import run_plot_best

    config, run_folder, _ = load_run(args.config, 'plot-best')
    run_plot_best(config, run_folder)


def step_fusion(args):
    """Combine the selected models' test predictions."""
    from steps_fusion import run_fusion

    config, run_folder, run_id = load_run(args.config, 'fusion')
    run_fusion(config, run_folder, run_id)


def step_plot_fusion(args):
    """Hit curves for the fusion outputs."""
    from steps_fusion import run_plot_fusion

    config, run_folder, _ = load_run(args.config, 'plot-fusion')
    run_plot_fusion(config, run_folder)


def step_screen_fingerprint(args):
    """Add the fingerprint columns the screening libraries are missing."""
    from steps_screen import run_screen_fingerprint

    config, run_folder, _ = load_run(args.config, 'screen-fingerprint')
    run_screen_fingerprint(config, run_folder, force=args.force)


def step_screen(args):
    """Score the screening libraries with the selected models."""
    from steps_screen import run_screen

    config, run_folder, run_id = load_run(args.config, 'screen')
    run_screen(config, run_folder, run_id)


def step_screen_select(args):
    """Top-N per model, the agreement report, and the pooled nominations."""
    from steps_screen import run_screen_select

    config, run_folder, _ = load_run(args.config, 'screen-select')
    run_screen_select(config, run_folder)


def step_screen_cluster(args):
    """Cluster the nominations and keep one representative per cluster."""
    from steps_screen import run_screen_cluster

    config, run_folder, _ = load_run(args.config, 'screen-cluster')
    run_screen_cluster(config, run_folder)


def step_screen_filter(args):
    """Chemistry filters over the screening output."""
    from steps_screen import run_screen_filter

    config, run_folder, _ = load_run(args.config, 'screen-filter')
    run_screen_filter(config, run_folder)


def step_plot_cv(args):
    from eval_utils import plot_cv_hit_curves

    config, run_folder, _ = load_run(args.config, 'plot-cv')
    plot_cv_hit_curves(config, run_folder)


def step_plot_test(args):
    from eval_utils import plot_hit_curves, plot_test_pvalue_enrichment_curves

    config, run_folder, _ = load_run(args.config, 'plot-test')
    plot_hit_curves(config, run_folder)
    plot_test_pvalue_enrichment_curves(config, run_folder)


def step_status(args):
    """What this run folder currently holds."""
    from folds_utils import read_folds_meta
    from results_store import read_cv_results, read_test_results

    config = validate_config(args.config)
    run_folder = run_folder_path(config)
    if not os.path.isdir(run_folder):
        print(f"No run folder at {run_folder} yet.")
        return

    print(f"\nRun folder: {run_folder}")

    meta = read_folds_meta(run_folder)
    if meta:
        print(f"  folds        : {meta.get('n_folds_built')} x "
              f"{meta.get('cv_method')} from {meta.get('source_train_file')} "
              f"({meta.get('n_rows_used')} rows)")
    else:
        print("  folds        : none — run the 'folds' step")

    if str(config.get('cluster_metrics', 'N')).lower() == 'y':
        from steps_cluster import TEST_CLUSTERS_DIRNAME, fold_clusters_path
        n_folds = (meta or {}).get('n_folds_built') or 0
        have = sum(os.path.exists(fold_clusters_path(run_folder, i))
                   for i in range(1, n_folds + 1))
        print(f"  fold clusters: {have}/{n_folds}"
              + ("" if n_folds and have == n_folds else " — run the 'cluster-folds' step"))
        want = [os.path.splitext(os.path.basename(p))[0] for p in config.get('test_data') or []]
        tdir = os.path.join(run_folder, TEST_CLUSTERS_DIRNAME)
        have_t = sum(os.path.exists(os.path.join(tdir, f"{stem}_clusters.json")) for stem in want)
        print(f"  test clusters: {have_t}/{len(want)}"
              + ("" if want and have_t == len(want) else " — run the 'cluster-test' step"))

    cv = read_cv_results(run_folder)
    print(f"  trained      : {len(cv)} variant(s)")
    if not cv.empty:
        for combo, group in cv.groupby(
                ['TrainFileName', 'ModelType', 'ColumnName'], sort=True):
            print(f"      {'_'.join(combo)}: "
                  f"{', '.join(sorted(group['Variant'].astype(str)))}")

    test = read_test_results(run_folder)
    print(f"  evaluated    : {len(test)} (variant, test file) pair(s)")
    if not test.empty:
        for test_file, group in test.groupby('TestFile', sort=True):
            print(f"      {test_file}: {len(group)} variant(s)")

    if not cv.empty:
        untested = len(cv) * max(len(config.get('test_data') or []), 0) - len(test)
        if untested > 0:
            print(f"  pending test : {untested} pair(s) — run the 'test' step")


STEPS = {
    'folds': step_folds,
    'cluster-folds': step_cluster_folds,
    'train': step_train,
    'cluster-test': step_cluster_test,
    'test': step_test,
    'select-cv': step_select_cv,
    'select-test': step_select_test,
    'plot-best': step_plot_best,
    'fusion': step_fusion,
    'plot-fusion': step_plot_fusion,
    'screen-fingerprint': step_screen_fingerprint,
    'screen': step_screen,
    'screen-select': step_screen_select,
    'screen-cluster': step_screen_cluster,
    'screen-filter': step_screen_filter,
    'plot-cv': step_plot_cv,
    'plot-test': step_plot_test,
    'status': step_status,
}


def build_parser():
    parser = argparse.ArgumentParser(
        prog="run_steps.py",
        description="Run one step of the AIRCHECK ML pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "steps:\n"
            "  folds        build CV folds once for this dataset (+ UMAP plots)\n"
            "  cluster-folds  cluster each fold's actives once (cluster metrics)\n"
            "  train        train every model/column/variant in the config\n"
            "  select-cv    rank trained variants on CV, copy the winners\n"
            "  cluster-test   cluster each test file's actives once (cluster metrics)\n"
            "  test         score variants not yet evaluated on the test data\n"
            "  select-test  rank on test metrics, copy the winners\n"
            "  plot-best    overlay the selected models' hit curves (test)\n"
            "  fusion       combine the selected models' test predictions\n"
            "  plot-fusion  hit curves for the fusion outputs\n"
            "  screen-fingerprint  add missing fingerprint columns to the library\n"
            "  screen       score the screening library with the selected models\n"
            "  screen-select  top-N per model, agreement report, pooled nominations\n"
            "  screen-cluster  cluster the nominations, keep one per cluster\n"
            "  screen-filter  chemistry filters over the screening output\n"
            "  plot-cv      CV hit curves\n"
            "  plot-test    test hit curves, p-value and enrichment curves\n"
            "  status       what this run folder currently holds\n"
        ),
    )
    parser.add_argument('step', choices=sorted(STEPS), help="the step to run")
    parser.add_argument('--config', default='config.yaml',
                        help="config file (default: config.yaml)")
    parser.add_argument('--force', action='store_true',
                        help="folds: rebuild them. train: retrain variants whose "
                             "recipe is already trained. cluster-folds/cluster-test: "
                             "re-cluster splits already clustered. "
                             "screen-fingerprint: rebuild the fingerprinted library.")
    parser.add_argument('--retest', action='store_true',
                        help="test: re-evaluate pairs already in test_results.csv")
    parser.add_argument('--fresh-hpo', action='store_true', dest='fresh_hpo',
                        help="train: start Optuna studies from scratch instead of "
                             "resuming the saved one")
    parser.add_argument('--allow-fold-mismatch', action='store_true',
                        dest='allow_fold_mismatch',
                        help="train: warn instead of failing when the train file "
                             "does not match the molecules the folds were built "
                             "from (unsafe; fold indices are positional)")
    parser.add_argument('--no-plots', action='store_true', dest='no_plots',
                        help="folds: skip the UMAP plots")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not os.path.exists(args.config):
        print(f"Config file not found: {args.config}")
        return 2
    STEPS[args.step](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
