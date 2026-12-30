"""The `cluster-folds` and `cluster-test` steps: cluster each split's actives once.

The cluster metrics need the actives of a split grouped into chemotypes. That grouping depends
only on the molecules, not on the model, so it is done here, once per split, and the training and
test steps read the result. Done inline instead it would be repeated for every model, column and
variant scored on the same split.

These are separate steps rather than part of `folds` on purpose: re-running `folds` rebuilds the
splits, which every already-trained model is tied to, so clustering must be re-runnable without
that risk.

    python run_steps.py cluster-folds --config config.yaml
    python run_steps.py cluster-test  --config config.yaml

Both skip a split whose JSON already matches its molecules and settings; --force redoes it.
"""

import os
import pickle

import numpy as np
import pandas as pd

from Clustering.cluster_cache import build_clusters, is_current
from Clustering.clustering_refined import DEFAULT_SERIES_SCORE_TH
from folds_utils import KEPT_INDEX_FILENAME, SPLITS_FILENAME, folds_dir, read_folds_meta

TEST_CLUSTERS_DIRNAME = "TestClusters"


def fold_clusters_path(run_folder, fold_idx):
    """fold_idx is 1-based, matching fold_summary.csv and the fold_N_*_idx.csv files."""
    return os.path.join(folds_dir(run_folder), f"fold_{fold_idx}_clusters.json")


def test_clusters_path(run_folder, test_path):
    stem = os.path.splitext(os.path.basename(test_path))[0]
    return os.path.join(run_folder, TEST_CLUSTERS_DIRNAME, f"{stem}_clusters.json")


def _cluster_settings(config, which):
    """The clustering options, read the same way the metric side reads them."""
    algo_key = 'cluster_algorithm_cv' if which == 'cv' else 'cluster_algorithm_test'
    default = 'agglomerative'
    return dict(
        algorithm=str(config.get(algo_key, default)),
        fingerprint=str(config.get('cluster_fingerprint', 'ECFP4')),
        distance_threshold=float(config.get('cluster_distance_threshold', 0.68)),
        linkage=str(config.get('cluster_linkage', 'average')),
        min_series_size=int(config.get('seriesfinder_min_series_size', 3)),
        score_th=float(config.get('seriesfinder_score_th', DEFAULT_SERIES_SCORE_TH)),
    )


def _build_kwargs(config, settings, out_path):
    # The prepared background library is cached to disk and reused whenever the file exists, so a
    # single shared path would hand test file A's library to test file B. Each split therefore
    # gets its own, beside its cluster JSON -- unless seriesfinder_library_file names one, which
    # means the user prepared a background library deliberately and wants it used everywhere.
    library_file = config.get('seriesfinder_library_file')
    if not library_file:
        library_file = os.path.splitext(out_path)[0] + "_library.pkl"
    return dict(
        settings,
        reference_library=config.get('seriesfinder_reference_library'),
        library_file=library_file,
        max_actives=int(config.get('cluster_max_actives', 5000)),
    )


def _train_meta_frame(config):
    """SMILES + label for the training file, indexed exactly as the fold indices are.

    Reproduces what cross_validate_and_save_models loads: the same head(nrows_train) view and the
    same kept_index filter, so fold test_idx selects the same rows here as it does there.
    """
    train_paths = config.get('train_data') or []
    if not train_paths:
        raise ValueError("train_data is empty; nothing to cluster.")
    train_path = train_paths[0]
    smiles_col = config.get('smiles_column', 'SMILES')
    label_col = config['label_column_train'][0]

    nrows_train = config.get('nrows_train')
    if not (isinstance(nrows_train, int) and nrows_train > 0):
        nrows_train = None

    df = pd.read_parquet(train_path, columns=[smiles_col, label_col])
    if nrows_train is not None:
        df = df.head(nrows_train)
    return df, train_path, smiles_col, label_col


def run_cluster_folds(config, run_folder, force=False):
    """Write CVFolds/fold_{i}_clusters.json for every fold. Returns the paths written."""
    if str(config.get('cluster_metrics', 'N')).lower() != 'y':
        print("cluster_metrics is not 'Y' in the config; nothing to do.")
        return []

    out_dir = folds_dir(run_folder)
    splits_path = os.path.join(out_dir, SPLITS_FILENAME)
    if not os.path.exists(splits_path):
        raise FileNotFoundError(
            f"No CV folds at {splits_path}. Run `python run_steps.py folds` first.")
    with open(splits_path, 'rb') as fh:
        cv_splits = pickle.load(fh)

    df, train_path, smiles_col, label_col = _train_meta_frame(config)

    kept_path = os.path.join(out_dir, KEPT_INDEX_FILENAME)
    if os.path.exists(kept_path):
        df = df.iloc[np.load(kept_path)]
    df = df.reset_index(drop=True)

    meta = read_folds_meta(run_folder) or {}
    if meta.get('n_rows_used') not in (None, len(df)):
        raise ValueError(
            f"The folds were built from {meta['n_rows_used']} rows but {os.path.basename(train_path)} "
            f"gives {len(df)} here. The fold indices are positional, so clustering now would label "
            f"the wrong molecules. Check nrows_train and train_data, or rebuild the folds.")

    settings = _cluster_settings(config, 'cv')
    smiles_all = df[smiles_col].astype(str).to_numpy(dtype=object)
    y_all = df[label_col].fillna(0).astype(int).to_numpy()

    print(f"Clustering the actives of {len(cv_splits)} CV fold(s) "
          f"({settings['algorithm']}, {settings['fingerprint']})")
    written = []
    for fold_idx, (_, test_idx) in enumerate(cv_splits, start=1):
        path = fold_clusters_path(run_folder, fold_idx)
        smiles_fold = smiles_all[test_idx]
        if not force and is_current(path, smiles_fold, **settings):
            print(f"  [fold {fold_idx}] already clustered; keeping it (--force to redo)")
            written.append(path)
            continue
        build_clusters(smiles_fold, y_all[test_idx], path, label=f"fold {fold_idx}",
                       **_build_kwargs(config, settings, path))
        written.append(path)
    print(f"Fold clusters in {out_dir}")
    return written


def run_cluster_test(config, run_folder, force=False):
    """Write TestClusters/{stem}_clusters.json for every test file. Returns the paths written."""
    if str(config.get('cluster_metrics', 'N')).lower() != 'y':
        print("cluster_metrics is not 'Y' in the config; nothing to do.")
        return []

    test_paths = config.get('test_data') or []
    if not test_paths:
        print("test_data is empty; nothing to cluster.")
        return []

    smiles_col = config.get('smiles_column', 'SMILES')
    label_col = config['label_column_test']
    if isinstance(label_col, (list, tuple)):
        label_col = label_col[0]
    nrows_test = config.get('nrows_test')
    if not (isinstance(nrows_test, int) and nrows_test > 0):
        nrows_test = None

    settings = _cluster_settings(config, 'test')

    print(f"Clustering the actives of {len(test_paths)} test file(s) "
          f"({settings['algorithm']}, {settings['fingerprint']})")
    written = []
    for test_path in test_paths:
        path = test_clusters_path(run_folder, test_path)
        name = os.path.basename(test_path)
        df = pd.read_parquet(test_path, columns=[smiles_col, label_col])
        if nrows_test is not None:
            df = df.head(nrows_test)
        smiles = df[smiles_col].astype(str).to_numpy(dtype=object)
        if not force and is_current(path, smiles, **settings):
            print(f"  [{name}] already clustered; keeping it (--force to redo)")
            written.append(path)
            continue
        build_clusters(smiles, df[label_col].fillna(0).astype(int).to_numpy(), path,
                       label=name, **_build_kwargs(config, settings, path))
        written.append(path)
    print(f"Test clusters in {os.path.join(run_folder, TEST_CLUSTERS_DIRNAME)}")
    return written
