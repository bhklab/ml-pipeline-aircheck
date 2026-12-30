"""Cluster-diversity ranking metrics: how many distinct chemotypes a model's top K holds.

Ten hits from ten scaffolds are worth far more than fifty from one. HitsAt{k} cannot tell them
apart. This clusters a split's actives and counts how many of those clusters appear among the hits
in the top k.

    ClustersAt{k}      distinct clusters among the hits in the top k
    ClusterFracAt{k}   ClustersAt{k} / clusters the split's actives form

Two clustering modes:

    agglomerative   Distance threshold on Tanimoto/Jaccard distance, so the cluster count comes
                    from the data. One cluster per molecule; ClustersAt{k} is a distinct count.
    seriesfinder    MCS-based series search. A molecule can belong to several series, so
                    ClustersAt{k} is the minimum set cover: the fewest series accounting for
                    every hit, a lower bound on the chemotypes found.

Driven from the SMILES/label/score the pipeline already has, because seriesfinder needs SMILES and
calculate_metrics never sees them.
"""

import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

# Mirrors eval_utils.HIT_KS; duplicated because eval_utils imports TensorFlow at module level and
# this must not depend on it. Keep the two in step.
HIT_KS = (50, 100, 200, 500)

# A Jaccard/Tanimoto DISTANCE, not a similarity: lower = tighter = more clusters.
DEFAULT_DISTANCE_THRESHOLD = 0.68
DEFAULT_LINKAGE = "average"

# Agglomerative needs an actives x actives distance matrix, so memory grows with the square of the
# active count: 5,000 actives is ~100 MB, 50,000 would be ~10 GB.
MAX_ACTIVES_PAIRWISE = 5000


# --------------------------------------------------------------------------- #
# Ranking
# --------------------------------------------------------------------------- #
def _rank_order(y_true, y_score):
    """Best-score-first order, ties broken pessimistically (actives last within a tie group).

    Mirrors eval_utils._rank_order so "the top k" is the same set of molecules here as for
    HitsAt{k}; otherwise the two could disagree whenever scores tie.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    return np.lexsort((y_true, -y_score))


# --------------------------------------------------------------------------- #
# Counting
# --------------------------------------------------------------------------- #
def find_min_cover(cluster_sets):
    """Fewest clusters needed to account for every hit, when a hit can belong to several.

    `cluster_sets` is one entry per hit, each the collection of series that hit belongs to.
    Rows of the constraint matrix are hits, columns candidate clusters: every hit must be covered
    by at least one chosen cluster. A hit in exactly one series forces that series, so those are
    taken first and the integer program runs only on what is left.
    """
    cluster_sets = [frozenset(c) for c in cluster_sets]
    if not cluster_sets:
        return 0

    forced = {next(iter(c)) for c in cluster_sets if len(c) == 1}
    left = [c for c in cluster_sets if not (c & forced)]
    if len(left) <= 1:
        return len(forced) + len(left)

    colors = sorted(set().union(*left))
    index = {c: i for i, c in enumerate(colors)}
    A = np.zeros((len(left), len(colors)), dtype=float)
    for i, ball in enumerate(left):
        for c in ball:
            A[i, index[c]] = 1.0

    try:
        from scipy.optimize import Bounds, LinearConstraint, milp

        res = milp(c=np.ones(len(colors)),
                   constraints=LinearConstraint(A, lb=1),
                   integrality=np.ones(len(colors)),
                   bounds=Bounds(0, 1))
        if res.success:
            return len(forced) + int(round(res.fun))
    except Exception:
        pass

    # Greedy fallback if the solver is unavailable or fails: never below the true minimum, so the
    # metric degrades rather than crashing.
    uncovered = set(range(len(left)))
    chosen = 0
    while uncovered:
        best, best_cover = None, set()
        for c in colors:
            cover = {i for i in uncovered if c in left[i]}
            if len(cover) > len(best_cover):
                best, best_cover = c, cover
        if best is None:
            break
        uncovered -= best_cover
        chosen += 1
    return len(forced) + chosen


def _count_clusters(hit_clusters, overlapping):
    """Clusters represented by a set of hits: distinct count, or minimum cover if overlapping."""
    if not hit_clusters:
        return 0
    if overlapping:
        return find_min_cover(hit_clusters)
    return len(set(hit_clusters))


def cluster_metrics(y_true, y_score, molecule_clusters, hit_ks=HIT_KS, algorithm=None):
    """ClustersAt{k} and ClusterFracAt{k} for one split.

    molecule_clusters is in the same order as y_true: one hashable label per molecule
    (non-overlapping) or a collection of labels each (seriesfinder). Only read where the label
    is 1, so the inactives can hold anything.

    ClustersAt{k} is nan when the split holds fewer than k molecules, matching
    hits_and_precision_at_k: the top k of fewer than k rows is every row, so the number would
    describe the split rather than the ranking.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    n = len(y_true)
    if len(molecule_clusters) != n:
        raise ValueError(f"molecule_clusters has {len(molecule_clusters)} entries for {n} molecules")

    overlapping = isinstance(molecule_clusters[0], (list, tuple, set, frozenset)) if n else False

    # Denominator counted with the same rule as the numerator, or the fraction could exceed 1.
    active_clusters = [molecule_clusters[i] for i in range(n) if y_true[i] == 1]
    total = _count_clusters(active_clusters, overlapping)

    order = _rank_order(y_true, y_score)
    out = {}
    for k in hit_ks:
        k = int(k)
        if k <= 0 or n < k:
            out[f"ClustersAt{k}"] = float("nan")
            out[f"ClusterFracAt{k}"] = float("nan")
            continue
        hit_clusters = [molecule_clusters[i] for i in order[:k] if y_true[i] == 1]
        found = _count_clusters(hit_clusters, overlapping)
        out[f"ClustersAt{k}"] = found
        out[f"ClusterFracAt{k}"] = (found / total) if total else float("nan")
    if algorithm is not None:
        out["ClusterAlgorithm"] = algorithm
    return out


# --------------------------------------------------------------------------- #
# Fingerprints
# --------------------------------------------------------------------------- #
_FP_SPEC = {
    "ECFP4":    ("GetMorganGenerator", dict(radius=2, fpSize=2048)),
    "ECFP6":    ("GetMorganGenerator", dict(radius=3, fpSize=2048)),
    "rdkit":    ("GetRDKitFPGenerator", dict(fpSize=2048)),
    "ATOMPAIR": ("GetAtomPairGenerator", dict(fpSize=2048)),
    "TOPTOR":   ("GetTopologicalTorsionGenerator", dict(fpSize=2048)),
}


def compute_fingerprints(smiles, fingerprint="ECFP4", n_bits=2048):
    """Binary fingerprints for a list of SMILES. Unparseable SMILES give an all-zero row."""
    if fingerprint not in _FP_SPEC:
        raise ValueError(f"Fingerprint {fingerprint!r} is not available; "
                         f"choose from {', '.join(sorted(_FP_SPEC))}")
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    factory_name, kwargs = _FP_SPEC[fingerprint]
    if "fpSize" in kwargs:
        kwargs = dict(kwargs, fpSize=n_bits)
    fpgen = getattr(rdFingerprintGenerator, factory_name)(**kwargs)

    fps, failed = [], 0
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is None:
            fps.append(np.zeros(n_bits, dtype=bool))
            failed += 1
        else:
            fps.append(fpgen.GetFingerprintAsNumPy(mol).astype(bool))
    if failed:
        print(f"  [clustering] {failed} of {len(smiles)} SMILES could not be parsed; "
              f"they get all-zero fingerprints and cluster together")
    return np.asarray(fps, dtype=bool)


def tanimoto_distance(X):
    """Pairwise Tanimoto distance between binary fingerprints.

    Equals Jaccard distance on binary input, so this matches sklearn's metric='jaccard'.
    """
    X = (np.asarray(X) > 0).astype(np.int32)  # int32 so wide fingerprints cannot overflow
    intersection = X @ X.T
    bits = X.sum(axis=1, keepdims=True)
    union = bits + bits.T - intersection
    sim = np.divide(intersection, union, out=np.zeros(intersection.shape, dtype=np.float32),
                    where=union != 0).astype(np.float32)
    dist = 1.0 - sim
    np.fill_diagonal(dist, 0.0)
    return dist


# --------------------------------------------------------------------------- #
# Clustering
# --------------------------------------------------------------------------- #
def cluster_agglomerative(X, distance_threshold=DEFAULT_DISTANCE_THRESHOLD,
                          linkage=DEFAULT_LINKAGE):
    """Agglomerative clustering with a distance threshold: the cluster count comes from the data.

    One label per molecule, non-overlapping.
    """
    from sklearn.cluster import AgglomerativeClustering

    X = np.asarray(X)
    if len(X) == 0:
        return np.array([], dtype=int)
    if len(X) == 1:
        return np.zeros(1, dtype=int)
    if linkage == "ward":
        raise ValueError("linkage='ward' needs Euclidean distance; use complete, average or single")
    model = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage=linkage,
                                    distance_threshold=distance_threshold)
    return model.fit_predict(tanimoto_distance(X))


# The series search's own default: a substructure counts as a series only if it is rarer than this
# in the reference library. The comparison is `if score >= score_th: continue`, so it must be a
# number -- passing None raises a TypeError.
DEFAULT_SERIES_SCORE_TH = 2e-3

# Directory searched for an unreleased copy of the seriesfinder package when it is not installed:
# the repository root, i.e. the folder holding seriesfinder/. That copy is git-ignored, so it never
# enters this repository's history.
VENDOR_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _import_seriesfinder():
    """Return (FindSeries, prepare_library, load_library), from wherever seriesfinder lives.

    Tries the installed package first, so `pip install seriesfinder` takes precedence and nothing
    here needs changing once the package is published -- the local copy can then just be deleted.
    Falls back to the git-ignored copy in VENDOR_DIR. Raises a clear ImportError naming both
    options if neither is available.
    """
    try:
        from seriesfinder.find_series import FindSeries
        from seriesfinder.utils import load_library, prepare_library
        return FindSeries, prepare_library, load_library
    except ImportError:
        pass

    if os.path.isdir(os.path.join(VENDOR_DIR, "seriesfinder")):
        import sys
        if VENDOR_DIR not in sys.path:
            sys.path.insert(0, VENDOR_DIR)
        try:
            from seriesfinder.find_series import FindSeries
            from seriesfinder.utils import load_library, prepare_library
            return FindSeries, prepare_library, load_library
        except ImportError as exc:
            raise ImportError(
                f"A seriesfinder copy exists at {VENDOR_DIR} but could not be imported: {exc}"
            ) from exc

    raise ImportError(
        "seriesfinder is not available. Either install the package, or place its `seriesfinder` "
        f"package directory in {VENDOR_DIR} (git-ignored). Until then set cluster_algorithm_test "
        "to 'agglomerative', which needs no extra package."
    )


def _write_smi(smiles, ids, path):
    """Write a headerless "SMILES name" file, the format the series search reads.

    SPACE-separated, not tab: RDKit's SmilesMolSupplier splits on a space here, and a tab leaves
    the name glued to the SMILES so every molecule fails to parse.

    The name is the caller's id and comes back as the molecule's _Name, so results map to the
    original rows even though molecules RDKit cannot parse are dropped on read. SMILES containing
    whitespace are skipped, since they would shift the name column.
    """
    with open(path, "w") as fh:
        for smi, mid in zip(smiles, ids):
            if isinstance(smi, str) and smi.strip() and not any(c.isspace() for c in smi.strip()):
                fh.write(f"{smi.strip()} {mid}\n")
    return path


def min_background_size(score_th=DEFAULT_SERIES_SCORE_TH):
    """Smallest background library in which `score_th` is reachable at all.

    A candidate series scores (library matches + 1) / (library size + 2), so even an MCS that
    matches nothing cannot score below 1 / (size + 2). Below this size every cluster scores above
    the threshold, no series is ever called, and every molecule comes back as its own chemotype.
    """
    return int(np.ceil(1.0 / float(score_th))) - 1


def cluster_seriesfinder(smiles, ids=None, reference_library=None, library_file="library.pkl",
                         fingerprints=("ECFP4",), min_series_size=3,
                         score_th=DEFAULT_SERIES_SCORE_TH, series_file=None, work_dir=None,
                         background=None):
    """MCS-based series search; a molecule may belong to several series.

    Returns {id: [series, ...]}. Molecules matching no series get their own label each, so an
    unmatched hit counts as its own chemotype rather than being dropped.

    The background set the MCS specificity score is measured against comes from `background` (a
    SMILES sequence, normally the whole split rather than just its actives) or from
    `reference_library` (a .smi/.sdf/.csv/.tsv/.parquet file). It must be large: see
    min_background_size. Clustering the actives against themselves is accepted only because it is
    occasionally useful for debugging -- it finds no series at all.
    """
    FindSeries, prepare_library, load_library = _import_seriesfinder()

    import tempfile

    ids = list(range(len(smiles))) if ids is None else list(ids)
    work_dir = work_dir or tempfile.mkdtemp(prefix="seriesfinder_")
    os.makedirs(work_dir, exist_ok=True)
    smi_path = _write_smi(smiles, ids, os.path.join(work_dir, "molecules.smi"))

    # An EMPTY library is the one failure mode RDKit turns into a crash rather than an error:
    # SubstructLibrary.CountMatches asserts startIdx < mols.size(), which fails at size 0 with
    # "Pre-condition Violation / startIdx out of bounds". A background file whose molecules all
    # failed to parse produces exactly that, and because a prepared library is cached to disk and
    # reused whenever the file exists, one empty library keeps crashing every later run. So the
    # size is checked both after building and after loading, and an empty cached file is rebuilt.
    library = None
    if library_file and os.path.isfile(library_file):
        library = load_library(library_file)
        if len(library) == 0:
            print(f"  [seriesfinder] cached library {library_file} is empty; rebuilding it")
            library = None

    if library is None:
        if background is not None:
            src = _write_smi(background, range(len(background)),
                             os.path.join(work_dir, "background.smi"))
        else:
            src = reference_library or smi_path
        library = prepare_library(src, library_file or os.path.join(work_dir, "library.pkl"))
        if len(library) == 0:
            raise ValueError(
                f"The background library built from {src} holds no molecules: every entry failed "
                f"to parse. Passing it to RDKit would abort with 'startIdx out of bounds'. Check "
                f"that the file is readable and that its SMILES are valid.")

    needed = min_background_size(score_th)
    if len(library) < needed:
        print(f"  [seriesfinder] the background library has {len(library)} molecules, but a score "
              f"threshold of {score_th:g} is unreachable below {needed}: the best possible score "
              f"is 1/(size+2) = {1.0 / (len(library) + 2):.4g}. No series will be found and every "
              f"molecule will count as its own chemotype. Give a larger background "
              f"(seriesfinder_reference_library), or raise seriesfinder_score_th.")

    finder = FindSeries(smi_path, fp_types=list(fingerprints))
    for fp in fingerprints:
        finder.search_mcs(library, min_size=min_series_size, score_th=score_th, fp_type=fp)
    series, _ = finder.extract_series(remove_subseries=True, score_th=score_th,
                                      remove_duplicates=True)
    if series_file:
        finder.save_results(series_file)

    mol_clusters = defaultdict(list)
    for key, mols in series.items():
        for i, mol in enumerate(mols):
            name = mol.GetProp("_Name") if mol.HasProp("_Name") else str(i)
            # Every label must be the same type for the counting code, hence str(key); and each
            # unmatched molecule is its own chemotype rather than one shared "Unique" cluster.
            mol_clusters[name].append(f"Unique_{name}" if key == "Unique" else str(key))

    out = dict(mol_clusters)
    for mid in ids:  # molecules the search dropped or never returned still need an entry
        out.setdefault(str(mid), [f"Unique_missing_{mid}"])
    return out


# --------------------------------------------------------------------------- #
# Entry point used by the pipeline
# --------------------------------------------------------------------------- #
def empty_cluster_metrics(hit_ks=HIT_KS):
    """The cluster columns, all nan.

    Returned rather than omitted so results.csv keeps a stable column set: a missing column and one
    that could not be computed read very differently.
    """
    out = {}
    for k in hit_ks:
        out[f"ClustersAt{int(k)}"] = float("nan")
        out[f"ClusterFracAt{int(k)}"] = float("nan")
    return out


def cluster_metrics_for_split(smiles, y_true, y_score, algorithm="agglomerative", hit_ks=HIT_KS,
                              fingerprint="ECFP4",
                              distance_threshold=DEFAULT_DISTANCE_THRESHOLD,
                              linkage=DEFAULT_LINKAGE, max_actives=MAX_ACTIVES_PAIRWISE,
                              label="", **series_kwargs):
    """ClustersAt{k} / ClusterFracAt{k} from in-memory arrays. NEVER raises.

    Returns numeric columns only; the caller records ClusterAlgorithm itself, because a string
    column cannot be averaged across CV folds. Any failure is reported once and returns all-nan
    columns, so a cluster-metric problem cannot take down a training run. `label` names the split
    in those messages.
    """
    blank = empty_cluster_metrics(hit_ks)
    tag = f" {label}" if label else ""
    try:
        y_true = np.asarray(y_true).astype(int)
        y_score = np.asarray(y_score, dtype=float)
        smiles = np.asarray(smiles, dtype=object)
        n = len(y_true)
        if n == 0 or len(smiles) != n or len(y_score) != n:
            print(f"  [cluster metrics{tag}] skipped: {n} labels, {len(smiles)} SMILES, "
                  f"{len(y_score)} scores do not line up")
            return blank

        active_idx = np.flatnonzero(y_true == 1)
        if len(active_idx) == 0:
            print(f"  [cluster metrics{tag}] skipped: no actives")
            return blank

        if algorithm == "agglomerative":
            if len(active_idx) > max_actives:
                print(f"  [cluster metrics{tag}] skipped: {len(active_idx):,} actives exceeds "
                      f"max_actives={max_actives:,}; the distance matrix would need "
                      f"~{len(active_idx) ** 2 * 4 / 1e9:.1f} GB")
                return blank
            X = compute_fingerprints(smiles[active_idx], fingerprint)
            labels = cluster_agglomerative(X, distance_threshold, linkage)
            clusters = [-1] * n
            for pos, lab in zip(active_idx, labels):
                clusters[pos] = int(lab)
        elif algorithm == "seriesfinder":
            # Keyed by row position, not by SMILES: duplicate SMILES would collide, and the
            # search drops molecules RDKit cannot parse.
            mapping = cluster_seriesfinder(list(smiles[active_idx]), ids=list(active_idx),
                                           **series_kwargs)
            clusters = [["__inactive__"] for _ in range(n)]
            for pos in active_idx:
                clusters[pos] = list(mapping.get(str(pos), [f"Unique_missing_{pos}"]))
        else:
            print(f"  [cluster metrics{tag}] skipped: unknown algorithm {algorithm!r}")
            return blank

        return cluster_metrics(y_true, y_score, clusters, hit_ks=hit_ks, algorithm=None)
    except Exception as exc:
        print(f"  [cluster metrics{tag}] failed ({type(exc).__name__}: {exc}); "
              f"columns left as nan")
        return blank


def cluster_metrics_from_predictions(predictions_path, algorithm="agglomerative",
                                     label_col="LABEL", score_col="y_prob", smiles_col="SMILES",
                                     hit_ks=HIT_KS, fingerprint="ECFP4",
                                     distance_threshold=DEFAULT_DISTANCE_THRESHOLD,
                                     linkage=DEFAULT_LINKAGE, cluster_json=None, **series_kwargs):
    """The same metrics for a predictions parquet already on disk.

    Only the actives are clustered, so this is cheap. Pass `cluster_json` to write the
    molecule -> cluster map out.
    """
    df = pd.read_parquet(predictions_path)
    for col in (label_col, score_col, smiles_col):
        if col not in df.columns:
            raise ValueError(f"{predictions_path} has no column {col!r}; has {list(df.columns)}")

    out = cluster_metrics_for_split(
        df[smiles_col].to_numpy(), df[label_col].to_numpy(), df[score_col].to_numpy(),
        algorithm=algorithm, hit_ks=hit_ks, fingerprint=fingerprint,
        distance_threshold=distance_threshold, linkage=linkage,
        label=os.path.basename(str(predictions_path)), **series_kwargs)
    out["ClusterAlgorithm"] = algorithm

    if cluster_json:
        y_true = df[label_col].to_numpy().astype(int)
        active_idx = np.flatnonzero(y_true == 1)
        if algorithm == "agglomerative" and len(active_idx):
            X = compute_fingerprints(df[smiles_col].to_numpy()[active_idx], fingerprint)
            labels = cluster_agglomerative(X, distance_threshold, linkage)
            mapping = {str(df[smiles_col].to_numpy()[i]): int(lab)
                       for i, lab in zip(active_idx, labels)}
            with open(cluster_json, "w") as fh:
                json.dump(mapping, fh)
    return out
