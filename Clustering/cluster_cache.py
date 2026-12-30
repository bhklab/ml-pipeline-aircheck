"""Build and read the cluster-label JSON files the cluster metrics are computed from.

Clustering is done ONCE per split and cached, because the alternative is doing it inside the CV
loop: cross_validate_and_save_models runs per (train file, model, column), so 20 models x 5
columns x 10 folds would cluster the same fold positives 1,000 times instead of 10.

    CVFolds/fold_{i}_clusters.json          built by the 'cluster-folds' step
    TestClusters/{stem}_clusters.json       built by the 'cluster-test' step

Only molecules with label 1 are clustered -- inactives have no chemotype -- so each file holds a
few thousand entries, not the whole split.

JSON layout:

    {"algorithm": "agglomerative", "distance_threshold": 0.68, "fingerprint": "ECFP4",
     "linkage": "average", "min_series_size": 3,
     "n_rows": 123456, "n_actives": 842, "n_clusters": 37,
     "source": "<sha1 of the SMILES column>:<row count>",
     "clusters": {"42": {"c": 0, "s": "c1ccc(-c2ccccc2)cc1"}, ...}}

Keyed by ROW INDEX into the split, because the SMILES in a file need not be RDKit-canonical and a
round-trip can produce a string that no longer matches, silently missing the lookup. The SMILES is
stored beside each index so a stale file is detected instead: `load_clusters` checks `source`
against the file it is used with and spot-checks the stored SMILES, and refuses on a mismatch
rather than returning labels for the wrong molecules.
"""

import hashlib
import json
import os

import numpy as np

from .clustering_refined import (DEFAULT_DISTANCE_THRESHOLD, DEFAULT_LINKAGE,
                                 DEFAULT_SERIES_SCORE_TH, HIT_KS, cluster_agglomerative,
                                 cluster_metrics, cluster_seriesfinder, compute_fingerprints,
                                 empty_cluster_metrics)

# How many stored SMILES to re-check against the split before trusting a cached file. The source
# hash already covers the whole column; this catches an index/SMILES pairing that was written
# against a different row order.
SPOT_CHECK = 25


def smiles_hash(smiles):
    """Hash of a SMILES sequence in order, as folds_utils.molecule_hash formats it.

    Same format so the two kinds of cached artifact are checked the same way.
    """
    digest = hashlib.sha1()
    values = [str(s) for s in smiles]
    for value in values:
        digest.update(value.encode("utf-8"))
        digest.update(b"\x00")
    return f"{digest.hexdigest()}:{len(values)}"


def _settings(algorithm, fingerprint, distance_threshold, linkage, min_series_size, score_th):
    """The settings a cached file is keyed on: change any of them and it is rebuilt."""
    return {"algorithm": algorithm, "fingerprint": fingerprint,
            "distance_threshold": float(distance_threshold), "linkage": linkage,
            "min_series_size": int(min_series_size), "score_th": float(score_th)}


def build_clusters(smiles, y_true, out_path, algorithm="agglomerative", fingerprint="ECFP4",
                   distance_threshold=DEFAULT_DISTANCE_THRESHOLD, linkage=DEFAULT_LINKAGE,
                   min_series_size=3, score_th=DEFAULT_SERIES_SCORE_TH,
                   reference_library=None, library_file=None, max_actives=None, label=""):
    """Cluster a split's actives and write the JSON. Returns the written dict.

    Raises on failure: this runs in an explicit step the user asked for, so a problem should be
    visible immediately rather than surfacing as nan columns during training.
    """
    smiles = np.asarray(smiles, dtype=object)
    y_true = np.asarray(y_true).astype(int)
    if len(smiles) != len(y_true):
        raise ValueError(f"{len(smiles)} SMILES but {len(y_true)} labels")

    # Made before clustering, not just before the write: the seriesfinder path caches its prepared
    # background library beside this file.
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    active_idx = np.flatnonzero(y_true == 1)
    if max_actives is not None and len(active_idx) > max_actives:
        raise ValueError(
            f"{len(active_idx):,} actives exceeds cluster_max_actives={max_actives:,}; the "
            f"pairwise distance matrix would need ~{len(active_idx) ** 2 * 4 / 1e9:.1f} GB. "
            f"Raise cluster_max_actives or use a method that needs no distance matrix.")

    clusters = {}
    if len(active_idx) == 0:
        print(f"  [{label or out_path}] no actives; writing an empty cluster file")
    elif algorithm == "agglomerative":
        X = compute_fingerprints(smiles[active_idx], fingerprint)
        labels = cluster_agglomerative(X, distance_threshold, linkage)
        for pos, lab in zip(active_idx, labels):
            clusters[str(int(pos))] = {"c": int(lab), "s": str(smiles[pos])}
    elif algorithm == "seriesfinder":
        # The background the MCS specificity score is measured against is the split's INACTIVES:
        # the question the score asks is how rare a scaffold is in the collection that was
        # screened, and the actives have to be left out of it. A series' MCS matches its own
        # members, so including them puts a floor of (series size + 1) / (library size + 2) under
        # the score -- with 8-member series in a 1,272-molecule library that floor is 0.0071, well
        # above the 2e-3 threshold, and not one series is ever called. Measured, not assumed:
        # excluding the actives from the same data found 2 series, including them found 0.
        # The actives alone are far too few to be their own background either; see
        # min_background_size.
        background = None if reference_library else list(smiles[y_true != 1])
        mapping = cluster_seriesfinder(
            list(smiles[active_idx]), ids=list(int(i) for i in active_idx),
            reference_library=reference_library, library_file=library_file,
            background=background,
            fingerprints=(fingerprint,), min_series_size=min_series_size, score_th=score_th)
        for pos in active_idx:
            series = mapping.get(str(int(pos)), [f"Unique_missing_{int(pos)}"])
            clusters[str(int(pos))] = {"c": list(series), "s": str(smiles[pos])}
    else:
        raise ValueError(f"algorithm must be 'agglomerative' or 'seriesfinder', got {algorithm!r}")

    distinct = ({v["c"] for v in clusters.values()} if algorithm == "agglomerative"
                else {s for v in clusters.values() for s in v["c"]})
    payload = {
        **_settings(algorithm, fingerprint, distance_threshold, linkage, min_series_size,
                    score_th),
        "n_rows": int(len(smiles)),
        "n_actives": int(len(active_idx)),
        "n_clusters": len(distinct),
        "source": smiles_hash(smiles),
        "clusters": clusters,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(payload, fh)
    print(f"  [{label or os.path.basename(out_path)}] {len(active_idx):,} actives "
          f"-> {len(distinct)} clusters ({algorithm})")
    return payload


def is_current(out_path, smiles, algorithm="agglomerative", fingerprint="ECFP4",
               distance_threshold=DEFAULT_DISTANCE_THRESHOLD, linkage=DEFAULT_LINKAGE,
               min_series_size=3, score_th=DEFAULT_SERIES_SCORE_TH):
    """True when `out_path` was built from these molecules with these settings."""
    if not os.path.exists(out_path):
        return False
    try:
        with open(out_path) as fh:
            payload = json.load(fh)
    except (OSError, ValueError):
        return False
    want = _settings(algorithm, fingerprint, distance_threshold, linkage, min_series_size,
                     score_th)
    if any(payload.get(k) != v for k, v in want.items()):
        return False
    return payload.get("source") == smiles_hash(smiles)


def load_clusters(path, smiles, y_true, label=""):
    """Read a cluster JSON and return per-row labels for the whole split, or None.

    Returns a list as long as the split: the cluster label at each active row and a placeholder
    elsewhere, matching what cluster_metrics expects. Returns None (with a printed reason) when the
    file is missing, unreadable, or was built from different molecules -- never labels that might
    belong to other rows.
    """
    tag = f" {label}" if label else ""
    if not os.path.exists(path):
        print(f"  [cluster metrics{tag}] no cluster file at {path}; "
              f"run the cluster-folds / cluster-test step")
        return None
    try:
        with open(path) as fh:
            payload = json.load(fh)
    except (OSError, ValueError) as exc:
        print(f"  [cluster metrics{tag}] {path} could not be read ({exc})")
        return None

    smiles = np.asarray(smiles, dtype=object)
    n = len(smiles)
    if payload.get("n_rows") != n:
        print(f"  [cluster metrics{tag}] {os.path.basename(path)} covers "
              f"{payload.get('n_rows')} rows but this split has {n}; re-run the cluster step")
        return None
    if payload.get("source") != smiles_hash(smiles):
        print(f"  [cluster metrics{tag}] {os.path.basename(path)} was built from different "
              f"molecules (same row count, different SMILES); re-run the cluster step")
        return None

    entries = payload.get("clusters", {})
    overlapping = payload.get("algorithm") == "seriesfinder"

    # Spot-check the index -> SMILES pairing. The source hash already covers the column, so a
    # failure here means the file's indices were written against a different row order.
    for key in list(entries)[:SPOT_CHECK]:
        idx = int(key)
        if idx >= n or str(smiles[idx]) != entries[key]["s"]:
            print(f"  [cluster metrics{tag}] {os.path.basename(path)} has row {idx} as "
                  f"{entries[key]['s']!r} but the split has {str(smiles[idx])!r}; "
                  f"re-run the cluster step")
            return None

    clusters = [["__inactive__"] for _ in range(n)] if overlapping else [-1] * n
    for key, value in entries.items():
        idx = int(key)
        if idx < n:
            clusters[idx] = list(value["c"]) if overlapping else value["c"]

    # A row active here but absent from the file (the file was built from a different label
    # column, say) gets its own label rather than sharing the inactive placeholder, which would
    # otherwise collapse all of them into one apparent cluster.
    y_true = np.asarray(y_true).astype(int)
    missing = [i for i in np.flatnonzero(y_true == 1) if str(int(i)) not in entries]
    for i in missing:
        clusters[i] = [f"Unique_missing_{int(i)}"] if overlapping else f"missing_{int(i)}"
    if missing:
        print(f"  [cluster metrics{tag}] {len(missing)} active row(s) are not in "
              f"{os.path.basename(path)}; each counted as its own cluster")
    return clusters


def cluster_metrics_from_cache(path, smiles, y_true, y_score, hit_ks=HIT_KS, label=""):
    """ClustersAt{k} / ClusterFracAt{k} from a cached cluster file. NEVER raises.

    All-nan columns when the file is missing or stale, so a training run is never stopped by a
    cluster-metric problem; the printed reason says which step to run.
    """
    try:
        clusters = load_clusters(path, smiles, y_true, label=label)
        if clusters is None:
            return empty_cluster_metrics(hit_ks)
        return cluster_metrics(y_true, y_score, clusters, hit_ks=hit_ks, algorithm=None)
    except Exception as exc:
        print(f"  [cluster metrics{' ' + label if label else ''}] failed "
              f"({type(exc).__name__}: {exc}); columns left as nan")
        return empty_cluster_metrics(hit_ks)
