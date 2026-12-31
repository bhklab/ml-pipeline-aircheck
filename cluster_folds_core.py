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

THREE METHODS, chosen with cv_method. They differ in what gets clustered and in where the fold
count comes from:

  * 'cluster' (cluster_positives_folds) clusters the ACTIVES only. Each fold's test actives are
    whole clusters; its test inactives are a random cluster_fold_test_neg_fraction of all the
    inactives, drawn fresh per fold, so they can repeat across folds. You ask for cluster_n_folds
    and get at most that many.
  * 'cluster_all' (cluster_all_folds) clusters EVERY molecule, then merges clusters until each
    holds cluster_fold_test_pos_per_fold actives and cluster_fold_neg_multiple times as many
    inactives. Every surviving cluster becomes one fold, tested on all of its own inactives, so the
    fold count comes from the chemistry and not from a setting, and folds differ in test size.
  * 'cluster_all_auto' (cluster_all_auto_folds) is 'cluster_all' with those two floors chosen for
    you: it walks cluster_fold_ladder from the most demanding rung down and takes the first that
    yields cluster_fold_min_folds folds. BEWARE its fallback: if no rung gets there it returns
    plain STRATIFIED folds, holding out no chemistry at all, and the run still succeeds. That is
    recorded as fold_fallback in folds_meta.json and printed loudly; set cluster_fold_fallback:
    null to make it raise instead.
"""

import numpy as np
import pandas as pd


# cv_method values this module builds, and the core function each one calls.
METHODS = {
    'cluster': 'cluster_positives_folds',
    'cluster_all': 'cluster_all_folds',
    'cluster_all_auto': 'cluster_all_auto_folds',
}


def _algorithm_label(settings):
    """How the clustering is described in the log: only agglomerative is told how many to make."""
    algorithm = settings['algorithm']
    if algorithm == 'agglomerative':
        return f"agglomerative into {settings['n_clusters']} clusters"
    if algorithm == 'butina':
        return f"butina at cutoff {settings['cutoff']} (it finds its own cluster count)"
    return (f"bitbirch at similarity {settings['bitbirch_threshold']} "
            f"(it finds its own cluster count)")


def _algorithm_settings(config):
    """The clustering knobs, shared by all three methods.

    Every algorithm takes all of them and ignores the ones it has no use for, which is how core's
    cluster_labels is written, so they are passed through together rather than per algorithm.
    """
    return dict(
        algorithm=str(config.get('cluster_fold_algorithm', 'agglomerative')),
        n_clusters=int(config.get('cluster_fold_n_clusters', 20)),
        linkage=str(config.get('cluster_fold_linkage', 'average')),
        cutoff=float(config.get('cluster_fold_cutoff', 0.35)),
        bitbirch_threshold=float(config.get('cluster_fold_bitbirch_threshold', 0.65)),
        bitbirch_branching_factor=int(config.get('cluster_fold_bitbirch_branching_factor', 50)),
        bitbirch_merge=str(config.get('cluster_fold_bitbirch_merge', 'diameter')),
    )


def _settings(config):
    """The cluster_positives settings, each defaulting to core's own default for that argument."""
    return dict(
        **_algorithm_settings(config),
        n_folds=int(config.get('cluster_n_folds', 5)),
        test_pos_per_fold=int(config.get('cluster_fold_test_pos_per_fold', 100)),
        test_neg_fraction=float(config.get('cluster_fold_test_neg_fraction', 0.25)),
        max_active_share=float(config.get('cluster_fold_max_active_share', 0.5)),
        test_pos_pick=str(config.get('cluster_fold_test_pos_pick', 'random')),
        seed=int(config.get('cluster_fold_seed', 42)),
    )


def _cluster_all_settings(config):
    """The cluster_all settings: you set both floors, and they fix how many folds can exist."""
    return dict(
        **_algorithm_settings(config),
        test_pos_per_fold=int(config.get('cluster_fold_test_pos_per_fold', 100)),
        neg_multiple=float(config.get('cluster_fold_neg_multiple', 10)),
        max_active_share=float(config.get('cluster_fold_max_active_share', 0.5)),
        seed=int(config.get('cluster_fold_seed', 42)),
    )


def _cluster_all_auto_settings(config):
    """The cluster_all_auto settings: the ladder of floors to try, and what to do if none fits."""
    settings = dict(
        **_algorithm_settings(config),
        min_folds=int(config.get('cluster_fold_min_folds', 3)),
        max_active_share=float(config.get('cluster_fold_max_active_share', 0.5)),
        fallback=config.get('cluster_fold_fallback', 'stratified'),
        seed=int(config.get('cluster_fold_seed', 42)),
    )
    # YAML gives a list of [actives, inactives-per-active] pairs; core wants tuples. Left out, core's
    # own ladder applies, so the key is only passed on when the config sets it.
    ladder = config.get('cluster_fold_ladder')
    if ladder:
        settings['ladder'] = tuple((int(a), float(b)) for a, b in ladder)
    if settings['fallback'] not in (None, 'stratified'):
        raise ValueError(
            f"cluster_fold_fallback must be 'stratified' or null, got {settings['fallback']!r}.")
    return settings


def core_version():
    """Which build of the fold code produced these folds, for folds_meta.json."""
    try:
        import aircheck_benchmark_core as core
    except ImportError:
        return None
    return getattr(core, "__version__", "unknown")


def _core_folds():
    """core's folds module, with the install hint this pipeline needs if it is missing."""
    try:
        from aircheck_benchmark_core import folds as core_folds
    except ImportError as exc:
        raise ImportError(
            f"cv_method: {sorted(METHODS)} need aircheck-benchmark-core, which builds the folds. "
            "Install it from this folder with:\n"
            "    pip install -e ../aircheck-benchmark-core\n"
            f"(import failed with: {exc})"
        ) from exc
    return core_folds


def build_cluster_folds(X_features, y, out_dir, config):
    """Cluster-held-out folds for one training table.

    X_features holds one row per molecule and y the 0/1 labels, both in the table's own row order,
    so the returned indices are positions in that table. Returns (cv_splits, info).
    """
    core_folds = _core_folds()
    settings = _settings(config)
    pos_idx = np.flatnonzero(np.asarray(y).astype(int) == 1)
    if len(pos_idx) == 0:
        raise ValueError("The training table has no positives; cluster folds need them.")

    print(f"Cluster CV: {len(pos_idx):,} positives, {_algorithm_label(settings)}, "
          f"{settings['test_pos_per_fold']} test positives per fold "
          f"(aircheck-benchmark-core {core_version()})")

    X_pos = np.asarray(X_features)[pos_idx]
    folds, info = core_folds.cluster_positives_folds(y, X_pos, **settings)

    # Core clusters internally but only reports how many clusters it found, so the per-positive
    # labels the diagnostics need are recovered here. cluster_labels is the same pure function core
    # calls with the same arguments, so the labels match the ones the folds were built from; when a
    # future core returns them itself, that is preferred and nothing is recomputed.
    assigned = info.get("cluster_labels")
    if assigned is None:
        algo = _algorithm_settings(config)
        assigned = core_folds.cluster_labels(X_pos, **algo)
    assigned = np.asarray(assigned)

    _write_diagnostics(out_dir, pos_idx, assigned, folds)
    import os
    stale = _path(out_dir, "all_cluster_sizes.csv")  # only cluster_all writes this one
    if os.path.exists(stale):
        os.remove(stale)
    cv_splits = [(np.asarray(f.train), np.asarray(f.test)) for f in folds]
    excluded = info.get("excluded_clusters") or []
    if excluded:
        print(f"Cluster CV: {len(excluded)} cluster(s) hold over "
              f"{settings['max_active_share']:.0%} of the actives and were kept for training only "
              f"({info.get('excluded_actives')} actives).")
    print(f"Cluster CV: built {len(cv_splits)} fold(s) from {info.get('clusters')} cluster(s).")
    return cv_splits, {**info, **settings, "core_version": core_version()}


def build_cluster_all_folds(X_features, y, out_dir, config, auto=False):
    """Folds from clustering EVERY molecule, not just the actives.

    X_features holds one row per molecule and y the 0/1 labels, both in the table's own row order,
    so the returned indices are positions in that table. With auto=True the two floors come from
    the ladder instead of the config. Returns (cv_splits, info).
    """
    core_folds = _core_folds()
    X = np.asarray(X_features)
    y = np.asarray(y).astype(int)
    if int(y.sum()) == 0:
        raise ValueError("The training table has no positives; cluster folds need them.")
    algo = _algorithm_settings(config)

    if auto:
        settings = _cluster_all_auto_settings(config)
        print(f"Cluster CV (cluster_all_auto): {len(y):,} molecules ({int(y.sum()):,} actives), "
              f"{_algorithm_label(settings)}, walking the ladder for at least {settings['min_folds']} folds "
              f"(aircheck-benchmark-core {core_version()})")
        folds, info = core_folds.cluster_all_auto_folds(y, X, **settings)
    else:
        settings = _cluster_all_settings(config)
        print(f"Cluster CV (cluster_all): {len(y):,} molecules ({int(y.sum()):,} actives), "
              f"{_algorithm_label(settings)}, floors {settings['test_pos_per_fold']} actives and "
              f"{settings['neg_multiple']}x that in inactives per fold "
              f"(aircheck-benchmark-core {core_version()})")
        folds, info = core_folds.cluster_all_folds(y, X, **settings)

    # The fallback is the one case where a 'cluster_*' method holds out no chemistry at all, so it
    # is shouted about here as well as recorded in folds_meta.json -- a quiet fallback would make a
    # run silently non-comparable with every other cluster run.
    fell_back = info.get("fallback") is not None
    if fell_back:
        print("=" * 79)
        print("WARNING: no rung of the ladder gave enough cluster-held-out folds, so these are "
              "STRATIFIED folds.")
        print("No chemistry is held out, so their scores DO NOT compare with cluster folds. "
              "Lower cluster_fold_min_folds, extend cluster_fold_ladder, or set "
              "cluster_fold_fallback: null to make this an error.")
        print("=" * 79)

    pos_idx = np.flatnonzero(y == 1)
    if fell_back:
        # Stratified folds are not built from clusters, so there are no cluster diagnostics to write
        # and no stale ones should be left behind from an earlier build in this folder.
        _clear_diagnostics(out_dir)
    else:
        assigned = info.get("cluster_labels")
        if assigned is None:
            # Core clusters internally and reports only the counts, so the per-molecule labels the
            # diagnostics need are recovered with the same pure function it called. This repeats the
            # clustering: the cost of the diagnostics, and it is why bitbirch is worth setting on a
            # file big enough for the pairwise algorithms to struggle.
            assigned = core_folds.cluster_labels(X, **algo)
        assigned = np.asarray(assigned)
        _write_diagnostics(out_dir, pos_idx, assigned[pos_idx], folds)
        pd.Series(assigned).value_counts().rename_axis("cluster_id").reset_index(
            name="size").to_csv(_path(out_dir, "all_cluster_sizes.csv"), index=False)

    cv_splits = [(np.asarray(f.train), np.asarray(f.test)) for f in folds]
    training_only = info.get("training_only_clusters") or []
    if training_only:
        print(f"Cluster CV: {len(training_only)} initial cluster(s) hold over "
              f"{settings['max_active_share']:.0%} of the actives and were kept for training only "
              f"({info.get('training_only_actives')} actives).")
    print(f"Cluster CV: built {len(cv_splits)} fold(s) from "
          f"{info.get('secondary_clusters', info.get('initial_clusters'))} cluster(s).")
    settings.pop('ladder', None)  # a tuple of tuples; info['attempts'] already records what was tried
    if 'fallback' in settings:
        # Renamed before the merge: core reports the OUTCOME under 'fallback' (None unless it
        # actually fell back), and the config's setting of the same name would overwrite it, making
        # folds_meta.json claim a fallback on every auto run that worked.
        settings['fallback_setting'] = settings.pop('fallback')
    return cv_splits, {**info, **settings, "core_version": core_version()}


def _path(out_dir, name):
    import os
    return os.path.join(out_dir, name)


DIAGNOSTIC_FILES = ("positive_cluster_sizes.csv", "positive_cluster_labels.csv",
                    "positive_test_group_summary.csv", "all_cluster_sizes.csv")


def _clear_diagnostics(out_dir):
    """Remove cluster diagnostics, so a rebuild that has none cannot leave the last build's behind."""
    import os
    for name in DIAGNOSTIC_FILES:
        path = _path(out_dir, name)
        if os.path.exists(path):
            os.remove(path)


def _write_diagnostics(out_dir, pos_idx, assigned, folds):
    """The three CSVs the old implementation wrote; positive_cluster_labels.csv feeds the UMAP plot.

    `assigned` is one cluster id per positive, lined up with pos_idx. For cluster_all that is the
    positives' slice of the all-molecule clustering, which is what makes the UMAP plot of the
    positives readable for every method.
    """
    sizes = pd.Series(assigned).value_counts().rename_axis("cluster_id").reset_index(name="size")
    sizes.to_csv(_path(out_dir, "positive_cluster_sizes.csv"), index=False)

    pd.DataFrame({"orig_idx": pos_idx, "cluster_id": assigned}).to_csv(
        _path(out_dir, "positive_cluster_labels.csv"), index=False)

    rows = []
    for i, fold in enumerate(folds, start=1):
        info = getattr(fold, "info", None) or {}
        clusters = info.get("clusters", [])
        row = {"group": i,
               "clusters": " ".join(str(c) for c in clusters),
               "n_clusters": len(clusters),
               "test_pos": int((np.isin(fold.test, pos_idx)).sum())}
        # Whichever of the two the method records: cluster_positives counts the actives it held out
        # of training, cluster_all the ones in the cluster it did not have room to test on.
        if "held_out_pos" in info:
            row["held_out_pos"] = info["held_out_pos"]
        if "unused_pos" in info:
            row["unused_pos"] = info["unused_pos"]
        row["train_size"] = len(fold.train)
        row["test_size"] = len(fold.test)
        rows.append(row)
    pd.DataFrame(rows).to_csv(_path(out_dir, "positive_test_group_summary.csv"), index=False)
