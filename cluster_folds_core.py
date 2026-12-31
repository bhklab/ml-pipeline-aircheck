"""Cluster-held-out CV folds, built by aircheck-benchmark-core.

The fold-building maths lives in `aircheck_benchmark_core.folds` so that this pipeline and the
model benchmark build folds from one implementation instead of two that have to be kept in step.
This module is the adapter: it reads the cluster_* settings out of the config, calls core, and
returns what folds_utils needs -- (train_idx, test_idx) pairs plus the per-positive cluster labels
the diagnostics and the UMAP plot are written from.

Installed with, from this folder:

    pip install -e ../aircheck-benchmark-core

WHY THE SWAP. Core's cluster_positives_folds is a deliberate reimplementation of what used to be
model_utils._build_cluster_folds -- same algorithm, same seed semantics -- and run with
cluster_n_folds: 10 and cluster_fold_max_active_share: 1.0 it reproduces the old folds EXACTLY,
verified by index comparison. The defaults here are core's, so those two keys are now what you set
to stay comparable with folds built before this change (see DEFAULTS, below). What core adds:

  * butina and bitbirch clustering as well as agglomerative
  * test_pos_pick='maxmin', which spreads a fold's test actives across its cluster instead of
    letting a random draw bunch them together
  * max_active_share, which stops one huge cluster from being held out and leaving that fold with
    almost no actives to train on
  * a correct distance matrix. The old code accumulated the shared-bit count in uint8, which wraps
    above 255. Harmless for ECFP4 (~50 on-bits), but on dense fingerprints 4.8% of pairs were
    measured wrong (335 bits recorded as 79), distances off by up to 0.377 on a 0..1 scale, and
    the clustering collapsed into one blob instead of recovering the real families.

DEFAULTS ARE CORE'S. Every setting here defaults to the value in cluster_positives_folds, so a run
with no cluster_fold_* keys in the config gets exactly what core would give on its own. Two of them
used to default to the old in-house values instead -- n_folds 10 (core 5) and max_active_share 1.0
(core 0.5, i.e. the guard switched off) -- so folds built before this change will not match folds
built after it. Set cluster_n_folds: 10 and cluster_fold_max_active_share: 1.0 in the config to get
the old behaviour back. Fold indices are the contract every trained model is scored against, so
re-run the folds step (and retrain) rather than mixing old folds with new ones.
"""

import numpy as np
import pandas as pd


def _settings(config):
    """The cluster-fold settings, each defaulting to core's own default for that argument."""
    return dict(
        n_folds=int(config.get('cluster_n_folds', 5)),
        algorithm=str(config.get('cluster_fold_algorithm', 'agglomerative')),
        n_clusters=int(config.get('cluster_fold_n_clusters', 20)),
        linkage=str(config.get('cluster_fold_linkage', 'average')),
        test_pos_per_fold=int(config.get('cluster_fold_test_pos_per_fold', 100)),
        test_neg_fraction=float(config.get('cluster_fold_test_neg_fraction', 0.25)),
        max_active_share=float(config.get('cluster_fold_max_active_share', 0.5)),
        test_pos_pick=str(config.get('cluster_fold_test_pos_pick', 'random')),
        seed=int(config.get('cluster_fold_seed', 42)),
    )


def core_version():
    """Which build of the fold code produced these folds, for folds_meta.json."""
    try:
        import aircheck_benchmark_core as core
    except ImportError:
        return None
    return getattr(core, "__version__", "unknown")


def _import_core():
    try:
        from aircheck_benchmark_core.folds import cluster_labels, cluster_positives_folds
    except ImportError as exc:
        raise ImportError(
            "cv_method: 'cluster' needs aircheck-benchmark-core, which builds the folds. "
            "Install it from this folder with:\n"
            "    pip install -e ../aircheck-benchmark-core\n"
            f"(import failed with: {exc})"
        ) from exc
    return cluster_positives_folds, cluster_labels


def build_cluster_folds(X_features, y, out_dir, config):
    """Cluster-held-out folds for one training table.

    X_features holds one row per molecule and y the 0/1 labels, both in the table's own row order,
    so the returned indices are positions in that table. Returns (cv_splits, info).
    """
    cluster_positives_folds, cluster_labels = _import_core()
    settings = _settings(config)
    pos_idx = np.flatnonzero(np.asarray(y).astype(int) == 1)
    if len(pos_idx) == 0:
        raise ValueError("The training table has no positives; cluster folds need them.")

    print(f"Cluster CV: {len(pos_idx):,} positives, {settings['algorithm']} into "
          f"{settings['n_clusters']} clusters, {settings['test_pos_per_fold']} test positives per "
          f"fold (aircheck-benchmark-core {core_version()})")

    X_pos = np.asarray(X_features)[pos_idx]
    folds, info = cluster_positives_folds(y, X_pos, **settings)

    # Core clusters internally but only reports how many clusters it found, so the per-positive
    # labels the diagnostics need are recovered here. cluster_labels is the same pure function core
    # calls with the same arguments, so the labels match the ones the folds were built from; when a
    # future core returns them itself, that is preferred and nothing is recomputed.
    assigned = info.get("cluster_labels")
    if assigned is None:
        assigned = cluster_labels(
            X_pos, settings['algorithm'], n_clusters=settings['n_clusters'],
            linkage=settings['linkage'])
    assigned = np.asarray(assigned)

    _write_diagnostics(out_dir, pos_idx, assigned, folds)
    cv_splits = [(np.asarray(f.train), np.asarray(f.test)) for f in folds]
    excluded = info.get("excluded_clusters") or []
    if excluded:
        print(f"Cluster CV: {len(excluded)} cluster(s) hold over "
              f"{settings['max_active_share']:.0%} of the actives and were kept for training only "
              f"({info.get('excluded_actives')} actives).")
    print(f"Cluster CV: built {len(cv_splits)} fold(s) from {info.get('clusters')} cluster(s).")
    return cv_splits, {**info, **settings, "core_version": core_version()}


def _write_diagnostics(out_dir, pos_idx, assigned, folds):
    """The three CSVs the old implementation wrote; positive_cluster_labels.csv feeds the UMAP plot."""
    import os

    sizes = pd.Series(assigned).value_counts().rename_axis("cluster_id").reset_index(name="size")
    sizes.to_csv(os.path.join(out_dir, "positive_cluster_sizes.csv"), index=False)

    pd.DataFrame({"orig_idx": pos_idx, "cluster_id": assigned}).to_csv(
        os.path.join(out_dir, "positive_cluster_labels.csv"), index=False)

    pd.DataFrame([
        {"group": i,
         "clusters": " ".join(str(c) for c in f.info.get("clusters", [])),
         "n_clusters": len(f.info.get("clusters", [])),
         "test_pos": int((np.isin(f.test, pos_idx)).sum()),
         "held_out_pos": f.info.get("held_out_pos"),
         "train_size": len(f.train),
         "test_size": len(f.test)}
        for i, f in enumerate(folds, start=1)
    ]).to_csv(os.path.join(out_dir, "positive_test_group_summary.csv"), index=False)
