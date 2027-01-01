"""Virtual screening: score a library, nominate per model, cluster, filter.

Five steps, run in this order:

    screen-fingerprint   add missing fingerprint columns to the library
    screen               score the library with each selected model
    screen-select        top-N per model -> agreement report -> deduped union
    screen-cluster       cluster the nominations, pick representatives
    screen-filter        chemistry filters (optional)

They are separate steps because the expensive parts (fingerprints, prediction)
depend only on the library and the models, while the cheap parts (how many to
nominate, how tightly to cluster) are the ones you re-tune. Changing
`screen_top_n_per_model` or the clustering threshold costs seconds, not a
re-scoring of the whole library.

HOW NOMINATION WORKS, and why it is not an average
--------------------------------------------------
The old pipeline averaged every best model's probability into one
`average_yprob` column and ranked on that. This does not: each selected model
nominates its OWN top-N, and the nominations are then pooled and deduplicated.
Averaging lets one confident model be diluted by several unsure ones, and it
throws away the disagreement between models -- which is itself worth reading,
so `agreement.csv` reports it instead.

With 5 models and N=1000 the pooled set is between 1000 (total agreement) and
5000 (no overlap) molecules; a few thousand is typical.

No labels are expected anywhere in here. A screening library has none, so no
metrics are computed -- only scores, ranks and the molecules chosen.
"""

import os

import numpy as np
import pandas as pd

from steps_select import SELECTED_CSV, SELECTED_CV_DIRNAME, SELECTED_TEST_DIRNAME
from variant_utils import artifact_prefix


SCREEN_DIRNAME = "Screen"
PREDICTIONS_DIRNAME = "predictions"
TOP_DIRNAME = "top"
NOMINATIONS_CSV = "nominations.csv"
CLUSTERED_CSV = "nominations_clustered.csv"
FILTERED_CSV = "nominations_filtered.csv"
FILTER_DETAIL_CSV = "chemistry_filter_results.csv"
AGREEMENT_CSV = "agreement.csv"
AGREEMENT_JACCARD_CSV = "agreement_jaccard.csv"
MODELS_CSV = "models.csv"
SUMMARY_CSV = "screen_summary.csv"

FP_SUFFIX = "_withfp.parquet"


# ------------------------------------------------------------- shared ----

def _libraries(config):
    """The screening libraries, or [] with an explanation."""
    paths = config.get('screen_data') or []
    if not paths:
        print("screen_data is empty -- nothing to screen.")
    return paths


def _library_stem(screen_path):
    return os.path.splitext(os.path.basename(screen_path))[0]


def _screen_dir(run_folder, screen_path, create=False):
    path = os.path.join(run_folder, SCREEN_DIRNAME, _library_stem(screen_path))
    if create:
        os.makedirs(path, exist_ok=True)
    return path


def _fp_library_path(screen_path):
    """Where the fingerprinted copy lives: next to the source library.

    Deliberately NOT inside the run folder. A fingerprinted library is reusable
    across experiments and can be tens of gigabytes; run folders should not
    carry a copy of one each.
    """
    return os.path.splitext(screen_path)[0] + FP_SUFFIX


def _parquet_columns(path):
    """Column names of a parquet file, read from its metadata only."""
    import pyarrow.parquet as pq
    return list(pq.ParquetFile(path).schema_arrow.names)


def _requested_fingerprints(config):
    fps = config.get('screen_fingerprints') or ['ECFP4']
    if isinstance(fps, str):
        fps = [fps]
    return [str(f).strip() for f in fps if str(f).strip()]


def _resolve_library(config, screen_path, needed):
    """Which file to read features from: the source, or the fingerprinted copy.

    Returns (path, columns) or (None, None) with a message naming the step to run.
    """
    if not os.path.exists(screen_path):
        print(f"  library not found: {screen_path}")
        return None, None

    columns = _parquet_columns(screen_path)
    if all(c in columns for c in needed):
        return screen_path, columns

    fp_path = _fp_library_path(screen_path)
    if os.path.exists(fp_path):
        fp_columns = _parquet_columns(fp_path)
        if all(c in fp_columns for c in needed):
            return fp_path, fp_columns
        missing = [c for c in needed if c not in fp_columns]
        print(f"  {os.path.basename(fp_path)} is missing {missing} -- add them to "
              f"screen_fingerprints and re-run the 'screen-fingerprint' step.")
        return None, None

    missing = [c for c in needed if c not in columns]
    print(f"  {os.path.basename(screen_path)} is missing {missing} -- run the "
          f"'screen-fingerprint' step first.")
    return None, None


def _selected_models(config, run_folder):
    """The models to screen with, and a label saying where they came from.

    `screen_selection_basis: cv`   -> SelectedModels_CV/
    `screen_selection_basis: test` -> SelectedModels_Test/<test file>/, where the
    test file is `screen_selection_test_file` if set, otherwise the FIRST entry
    of test_data -- so this works without the user knowing the folder layout.
    """
    basis = str(config.get('screen_selection_basis', 'test')).strip().lower()

    if basis == 'cv':
        path = os.path.join(run_folder, SELECTED_CV_DIRNAME, SELECTED_CSV)
        if not os.path.exists(path):
            print(f"No {SELECTED_CV_DIRNAME}/{SELECTED_CSV} -- run 'select-cv' first.")
            return None, None
        print(f"Models: cross-validation selection ({SELECTED_CV_DIRNAME})")
        return pd.read_csv(path), 'cv'

    if basis != 'test':
        print(f"screen_selection_basis must be 'cv' or 'test', got '{basis}'.")
        return None, None

    base = os.path.join(run_folder, SELECTED_TEST_DIRNAME)
    if not os.path.isdir(base):
        print(f"No {SELECTED_TEST_DIRNAME}/ -- run 'select-test' first.")
        return None, None

    wanted = str(config.get('screen_selection_test_file') or '').strip()
    if wanted:
        stem = os.path.splitext(os.path.basename(wanted))[0]
    else:
        test_data = config.get('test_data') or []
        if not test_data:
            print("screen_selection_basis is 'test' but test_data is empty and "
                  "screen_selection_test_file is not set.")
            return None, None
        stem = os.path.splitext(os.path.basename(test_data[0]))[0]

    path = os.path.join(base, stem, SELECTED_CSV)
    if not os.path.exists(path):
        available = sorted(d for d in os.listdir(base)
                           if os.path.isdir(os.path.join(base, d)))
        print(f"No selection for test file '{stem}'. Available: {available or 'none'}. "
              f"Set screen_selection_test_file, or run 'select-test'.")
        return None, None

    if not wanted:
        print(f"Models: test selection for '{stem}' (first entry of test_data; "
              f"set screen_selection_test_file to choose another)")
    else:
        print(f"Models: test selection for '{stem}'")
    return pd.read_csv(path), f"test:{stem}"


def _base_columns_needed(selected):
    """The stored columns the selected models need.

    A fused column ("ECFP4-FCFP4") is never stored in the file -- it is rebuilt
    from its parts -- so what the library has to carry is the PARTS. Expanding
    them here keeps the "missing columns, run screen-fingerprint" message
    truthful instead of naming a column that is never stored anywhere.
    """
    needed = set()
    for column in selected['ColumnName']:
        column = str(column)
        if '-' in column:
            needed.update(part for part in column.split('-') if part)
        else:
            needed.add(column)
    return sorted(needed)


def _row_prefix(row):
    return artifact_prefix(str(row['TrainFileName']), str(row['ModelType']),
                           str(row['ColumnName']), str(row['Variant']))


def _nrows(config):
    value = config.get('nrows_screen')
    return value if isinstance(value, int) and value > 0 else None


# ------------------------------------------- 1 screen-fingerprint ----

def run_screen_fingerprint(config, run_folder, force=False):
    """Add the requested fingerprint columns to each library, if missing.

    Streams the library in batches, so a 500k-row file does not have to fit in
    memory. Skips entirely when the columns are already there: no multi-gigabyte
    copy is made for nothing.
    """
    libraries = _libraries(config)
    if not libraries:
        return 0

    from FingerPrintExtraction.ExtractingFingerprints_efficient_fixed import (
        add_fingerprints_streaming,
    )

    wanted = _requested_fingerprints(config)
    smiles_column = config.get('smiles_column', 'SMILES')
    batch_size = int(config.get('screen_fingerprint_batch_size', 10000))
    built = 0

    for screen_path in libraries:
        print(f"\n=== {os.path.basename(screen_path)}")
        if not os.path.exists(screen_path):
            print(f"  not found: {screen_path}")
            continue

        source_columns = _parquet_columns(screen_path)
        missing = [c for c in wanted if c not in source_columns]
        if not missing:
            print(f"  already has {wanted}; nothing to extract.")
            continue

        out_path = _fp_library_path(screen_path)
        if os.path.exists(out_path) and not force:
            have = _parquet_columns(out_path)
            still_missing = [c for c in wanted if c not in have]
            if not still_missing:
                print(f"  reusing {os.path.basename(out_path)} (use --force to rebuild).")
                continue
            print(f"  {os.path.basename(out_path)} exists but lacks {still_missing}; "
                  f"rebuilding.")

        print(f"  extracting {missing} -> {out_path}")
        add_fingerprints_streaming(
            input_file=screen_path,
            output_file=out_path,
            fingerprints=missing,
            smiles_column=smiles_column,
            batch_size=batch_size,
        )
        built += 1

    return built


# ------------------------------------------------------- 2 screen ----

def run_screen(config, run_folder, run_id):
    """Score each library with every selected model, one parquet per model."""
    from eval_utils import predict_saved_model

    libraries = _libraries(config)
    if not libraries:
        return pd.DataFrame()

    selected, basis_label = _selected_models(config, run_folder)
    if selected is None or selected.empty:
        if selected is not None:
            print("The selection is empty -- nothing to screen with.")
        return pd.DataFrame()

    smiles_column = config.get('smiles_column', 'SMILES')
    tf_models = config.get('tf_models', []) or []
    nrows = _nrows(config)
    summary = []

    for screen_path in libraries:
        stem = _library_stem(screen_path)
        print(f"\n=== library: {os.path.basename(screen_path)}")

        library_path, available = _resolve_library(
            config, screen_path, _base_columns_needed(selected))
        if library_path is None:
            continue

        out_dir = os.path.join(_screen_dir(run_folder, screen_path, create=True),
                               PREDICTIONS_DIRNAME)
        os.makedirs(out_dir, exist_ok=True)

        meta = _read_smiles(library_path, smiles_column, nrows)
        print(f"  {len(meta)} molecules, {len(selected)} model(s)")

        scored = 0
        for column_name, group in selected.groupby('ColumnName', sort=False):
            X = _load_screen_column(config, library_path, available,
                                    str(column_name), nrows)
            if X is None:
                continue
            if X.shape[0] != len(meta):
                print(f"  {column_name}: {X.shape[0]} feature rows vs {len(meta)} "
                      f"SMILES; skipped.")
                del X
                continue

            for _, row in group.iterrows():
                prefix = _row_prefix(row)
                is_tf = str(row['ModelType']) in tf_models
                model_path = os.path.join(str(row['ModelPath']),
                                          "model.h5" if is_tf else "model.pkl")
                if not os.path.exists(model_path):
                    print(f"  [FAIL] {prefix}: no saved model at {model_path}")
                    continue

                try:
                    y_pred, y_prob = predict_saved_model(
                        model_path, X,
                        binary_threshold=config.get('binary_threshold', 0.5),
                        regression_threshold=config.get('regression_threshold',
                                                        'median'),
                    )
                except Exception as exc:
                    print(f"  [FAIL] {prefix}: {type(exc).__name__}: {exc}")
                    continue

                out = meta.copy()
                out['y_pred'] = y_pred
                out['y_prob'] = y_prob
                out.to_parquet(os.path.join(out_dir, f"{prefix}_screen.parquet"),
                               index=False)
                print(f"  scored {prefix}")
                scored += 1

            del X

        if scored:
            _write_models_csv(run_folder, screen_path, selected)
        summary.append({
            'Library': os.path.basename(screen_path),
            'LibraryRead': os.path.basename(library_path),
            'Molecules': len(meta),
            'ModelsScored': scored,
            'SelectionBasis': basis_label,
            'RunId': run_id,
        })

    if not summary:
        return pd.DataFrame()

    frame = pd.DataFrame(summary)
    path = os.path.join(run_folder, SCREEN_DIRNAME, SUMMARY_CSV)
    frame.to_csv(path, mode='a' if os.path.exists(path) else 'w',
                 header=not os.path.exists(path), index=False)
    print(f"\nSaved {path}")
    return frame


def _read_smiles(library_path, smiles_column, nrows):
    from data_utils import read_parquet_file
    meta = read_parquet_file(library_path, columns=[smiles_column], nrows=nrows)
    meta = meta.rename(columns={smiles_column: 'SMILES'}).reset_index(drop=True)
    return meta


def _load_screen_column(config, library_path, available, column_name, nrows):
    """Feature matrix for one model column, with no labels involved.

    Mirrors steps_test._load_test_column: a stored column is read directly, and
    a fused column ("ECFP4-FCFP4") is rebuilt from its parts because it is never
    stored in the file.
    """
    from data_utils import (convert_columns_to_array, fuse_columns,
                            read_parquet_file, stack_features)

    if column_name in available:
        df = read_parquet_file(library_path, columns=[column_name], nrows=nrows)
        df = convert_columns_to_array(df, [column_name])
    else:
        desired = [str(c) for c in (config.get('desired_columns') or [])]
        fusion = str(config.get('feature_fusion_method', 'None'))
        if fusion == 'None' or not desired or not all(c in available for c in desired):
            print(f"  {column_name}: not in {os.path.basename(library_path)} and "
                  f"cannot be rebuilt (feature_fusion_method='{fusion}'); skipped.")
            return None
        df = read_parquet_file(library_path, columns=desired, nrows=nrows)
        df = convert_columns_to_array(df, desired)
        df, _ = fuse_columns(df, desired, fusion)
        if column_name not in df.columns:
            print(f"  {column_name}: fusing {desired} did not produce it; skipped.")
            return None

    X = stack_features(df[column_name], column_name)
    del df
    return X


def _write_models_csv(run_folder, screen_path, selected):
    out = selected.copy()
    out.insert(0, 'Prefix', [_row_prefix(r) for _, r in selected.iterrows()])
    out.to_csv(os.path.join(_screen_dir(run_folder, screen_path), MODELS_CSV),
               index=False)


# ------------------------------------------------ 3 screen-select ----

def run_screen_select(config, run_folder):
    """Top-N per model, the agreement report, and the deduplicated union."""
    libraries = _libraries(config)
    if not libraries:
        return 0

    top_n = int(config.get('screen_top_n_per_model', 1000))
    written = 0

    for screen_path in libraries:
        screen_dir = _screen_dir(run_folder, screen_path)
        pred_dir = os.path.join(screen_dir, PREDICTIONS_DIRNAME)
        if not os.path.isdir(pred_dir):
            print(f"{os.path.basename(screen_path)}: no predictions -- run the "
                  f"'screen' step first.")
            continue

        files = sorted(f for f in os.listdir(pred_dir) if f.endswith("_screen.parquet"))
        if not files:
            print(f"{os.path.basename(screen_path)}: no prediction parquets.")
            continue

        print(f"\n=== {os.path.basename(screen_path)}: {len(files)} model(s), "
              f"top {top_n} each")

        top_dir = os.path.join(screen_dir, TOP_DIRNAME)
        os.makedirs(top_dir, exist_ok=True)

        tops = {}
        for name in files:
            prefix = name[:-len("_screen.parquet")]
            df = pd.read_parquet(os.path.join(pred_dir, name))
            # mergesort is stable, so ties keep library order and runs repeat.
            ranked = df.sort_values('y_prob', ascending=False,
                                    kind='mergesort').head(top_n).copy()
            ranked.insert(0, 'rank', np.arange(1, len(ranked) + 1))
            ranked.to_csv(os.path.join(top_dir, f"{prefix}_top{top_n}.csv"),
                          index=False)
            tops[prefix] = ranked[['SMILES', 'rank', 'y_prob']]
            print(f"  {prefix}: {len(ranked)} nominated")

        _write_agreement(tops, screen_dir)
        nominations = _pool_nominations(tops)
        nominations.to_csv(os.path.join(screen_dir, NOMINATIONS_CSV), index=False)

        pooled = len(nominations)
        print(f"  pooled: {pooled} unique molecules "
              f"({pooled / max(top_n, 1):.2f}x one model's {top_n}); "
              f"{int((nominations['n_models'] > 1).sum())} nominated by more than one")
        print(f"  Saved {os.path.join(screen_dir, NOMINATIONS_CSV)}")
        written += 1

    return written


def _pool_nominations(tops):
    """Union the per-model top-N sets, one row per unique molecule.

    Keeps every model's probability and rank, so who nominated what stays
    visible and the agreement report is derivable from this one table.
    """
    pooled = None
    for prefix, frame in tops.items():
        # A library can hold the same SMILES on more than one row, and then one
        # model's top-N contains it twice. That is ONE nomination, not two: keep
        # the first (the top-N is already sorted, so that is the better rank).
        # Left in, the outer merge below would also multiply the duplicate out
        # across models.
        deduped = frame.drop_duplicates(subset='SMILES', keep='first')
        if len(deduped) < len(frame):
            print(f"  {prefix}: {len(frame) - len(deduped)} duplicate SMILES in "
                  f"its top-N collapsed to one nomination each")
        piece = deduped.rename(columns={'rank': f"{prefix}_rank",
                                        'y_prob': f"{prefix}_prob"})
        pooled = piece if pooled is None else pooled.merge(piece, on='SMILES',
                                                           how='outer')

    if pooled is None:
        return pd.DataFrame(columns=['SMILES', 'n_models', 'best_rank', 'best_prob'])

    rank_cols = [c for c in pooled.columns if c.endswith('_rank')]
    prob_cols = [c for c in pooled.columns if c.endswith('_prob')]
    pooled['n_models'] = pooled[rank_cols].notna().sum(axis=1).astype(int)
    pooled['best_rank'] = pooled[rank_cols].min(axis=1)
    pooled['best_prob'] = pooled[prob_cols].max(axis=1)

    # Most-agreed first, then best rank: the order a chemist would read it in.
    pooled = pooled.sort_values(['n_models', 'best_rank'],
                                ascending=[False, True], kind='mergesort')
    lead = ['SMILES', 'n_models', 'best_rank', 'best_prob']
    return pooled[lead + [c for c in pooled.columns if c not in lead]].reset_index(
        drop=True)


def _write_agreement(tops, screen_dir):
    """Square matrices of how much the models' top-N sets overlap.

    agreement.csv          how many molecules each pair has in common
    agreement_jaccard.csv  the same as a fraction (intersection / union)
    """
    names = list(tops)
    sets = {name: set(frame['SMILES']) for name, frame in tops.items()}

    counts = pd.DataFrame(index=names, columns=names, dtype=int)
    jaccard = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            overlap = len(sets[a] & sets[b])
            union = len(sets[a] | sets[b])
            counts.loc[a, b] = overlap
            jaccard.loc[a, b] = round(overlap / union, 4) if union else 0.0

    counts.to_csv(os.path.join(screen_dir, AGREEMENT_CSV))
    jaccard.to_csv(os.path.join(screen_dir, AGREEMENT_JACCARD_CSV))

    if len(names) > 1:
        pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
        best = max(pairs, key=lambda p: jaccard.loc[p[0], p[1]])
        worst = min(pairs, key=lambda p: jaccard.loc[p[0], p[1]])
        print(f"  agreement: most alike {best[0]} / {best[1]} "
              f"(Jaccard {jaccard.loc[best[0], best[1]]:.3f}); "
              f"least alike {worst[0]} / {worst[1]} "
              f"(Jaccard {jaccard.loc[worst[0], worst[1]]:.3f})")


# ----------------------------------------------- 4 screen-cluster ----

def run_screen_cluster(config, run_folder):
    """Cluster the nominations and keep one representative per cluster."""
    libraries = _libraries(config)
    if not libraries:
        return 0

    algorithm = str(config.get('screen_cluster_algorithm', 'leader')).strip().lower()
    fp_name = str(config.get('screen_cluster_fingerprint', 'ECFP4')).strip()
    # Jaccard DISTANCE, not similarity: 0.65 distance == 0.35 Tanimoto similarity.
    # Matches the convention in code-clustering-Luca (--distance-threshold 0.68).
    threshold = float(config.get('screen_cluster_distance_threshold', 0.65))
    cap = int(config.get('screen_max_representatives', 0) or 0)
    smiles_column = config.get('smiles_column', 'SMILES')
    written = 0

    if algorithm not in ('leader', 'butina', 'agglomerative'):
        print(f"screen_cluster_algorithm must be leader, butina or agglomerative; "
              f"got '{algorithm}'.")
        return 0

    for screen_path in libraries:
        screen_dir = _screen_dir(run_folder, screen_path)
        nominations_path = os.path.join(screen_dir, NOMINATIONS_CSV)
        if not os.path.exists(nominations_path):
            print(f"{os.path.basename(screen_path)}: no {NOMINATIONS_CSV} -- run "
                  f"'screen-select' first.")
            continue

        nominations = pd.read_csv(nominations_path)
        if nominations.empty:
            print(f"{os.path.basename(screen_path)}: no nominations to cluster.")
            continue

        print(f"\n=== {os.path.basename(screen_path)}: clustering "
              f"{len(nominations)} nominations with {algorithm} "
              f"at Jaccard distance {threshold} on {fp_name}")

        library_path, available = _resolve_library(config, screen_path, [fp_name])
        if library_path is None:
            continue

        fps, found = _fingerprints_for(library_path, smiles_column, fp_name,
                                       list(nominations['SMILES']))
        if not fps:
            print("  no fingerprints found for the nominated molecules; skipped.")
            continue

        # Build the frame FROM the fingerprint order, so it is 1:1 with `fps` by
        # construction. Selecting out of `nominations` instead would silently
        # desynchronise whenever the two differ in length -- a duplicated SMILES
        # is enough -- and the positional indexing below would then be wrong.
        unique = nominations.drop_duplicates(subset='SMILES', keep='first')
        if len(unique) < len(nominations):
            print(f"  {len(nominations) - len(unique)} duplicate SMILES row(s) in "
                  f"{NOMINATIONS_CSV} collapsed to one each")
        missing = len(unique) - len(found)
        if missing > 0:
            print(f"  {missing} nomination(s) had no fingerprint in the library "
                  f"and are left out.")

        frame = pd.DataFrame({'SMILES': found}).merge(unique, on='SMILES', how='left')
        if len(frame) != len(fps):
            print(f"  cannot align {len(frame)} nominations to {len(fps)} "
                  f"fingerprints; skipped.")
            continue
        scores = frame['best_prob'].astype(float).values

        if algorithm == 'leader':
            labels, picks = _cluster_leader(fps, scores, threshold)
        elif algorithm == 'butina':
            labels, picks = _cluster_butina(fps, scores, threshold)
        else:
            labels, picks = _cluster_agglomerative(
                fps, scores, threshold,
                str(config.get('screen_cluster_linkage', 'average')))

        frame['cluster_id'] = labels
        sizes = frame['cluster_id'].value_counts()
        frame['cluster_size'] = frame['cluster_id'].map(sizes).astype(int)
        frame['is_representative'] = False
        frame.loc[frame.index[picks], 'is_representative'] = True

        representatives = frame[frame['is_representative']].copy()
        representatives = representatives.sort_values(
            ['n_models', 'best_prob'], ascending=[False, False], kind='mergesort')
        if cap and len(representatives) > cap:
            print(f"  {len(representatives)} clusters; capped to the top {cap}")
            representatives = representatives.head(cap)

        representatives.reset_index(drop=True).to_csv(
            os.path.join(screen_dir, CLUSTERED_CSV), index=False)
        frame.to_csv(os.path.join(screen_dir, "nominations_with_clusters.csv"),
                     index=False)

        print(f"  {int(frame['cluster_id'].nunique())} clusters, "
              f"{len(representatives)} representatives kept")
        print(f"  Saved {os.path.join(screen_dir, CLUSTERED_CSV)}")
        written += 1

    return written


def _fingerprints_for(library_path, smiles_column, fp_name, smiles_wanted):
    """RDKit bit vectors for the wanted SMILES, read in streaming batches.

    Streams rather than loading the library's whole fingerprint column: the
    nominations are a few thousand molecules out of a library that may be
    hundreds of millions.
    """
    import pyarrow.parquet as pq
    from rdkit import DataStructs

    wanted = set(smiles_wanted)
    fps, found = [], []
    reader = pq.ParquetFile(library_path)

    for batch in reader.iter_batches(batch_size=50000,
                                     columns=[smiles_column, fp_name]):
        smiles_list = batch.column(smiles_column).to_pylist()
        fp_list = batch.column(fp_name).to_pylist()
        for smi, raw in zip(smiles_list, fp_list):
            if smi not in wanted:
                continue
            bits = _to_bitstring(raw)
            if bits is None:
                continue
            fps.append(DataStructs.CreateFromBitString(bits))
            found.append(smi)
            wanted.discard(smi)
        if not wanted:
            break

    return fps, found


def _to_bitstring(raw):
    """A stored fingerprint -> a '0101...' string, whatever form it is stored in."""
    if raw is None:
        return None
    if isinstance(raw, str):
        values = raw.split(',')
    else:
        values = list(raw)
    try:
        return "".join('1' if float(v) > 0 else '0' for v in values)
    except (TypeError, ValueError):
        return None


def _cluster_leader(fps, scores, threshold):
    """Sphere exclusion on score-sorted input. Returns (labels, pick positions).

    Because the molecules are fed in descending score order, LeaderPicker's
    leaders ARE the representatives: each pick is the highest-scoring molecule
    not already within `threshold` of something picked. That is exactly the set
    you would order, and it needs no second "best member per cluster" pass --
    which is what lets this skip the big picks x molecules similarity matrix the
    old implementation built.
    """
    from rdkit import DataStructs
    from rdkit.SimDivFilters import rdSimDivPickers

    if len(scores) != len(fps):
        raise ValueError(
            f"{len(scores)} scores for {len(fps)} fingerprints: the caller must "
            f"pass them aligned one-to-one (a duplicated SMILES is the usual cause)."
        )

    order = np.argsort(-scores, kind='mergesort')
    ordered = [fps[i] for i in order]

    picker = rdSimDivPickers.LeaderPicker()
    picked = list(picker.LazyBitVectorPick(ordered, len(ordered), threshold))
    pick_positions = [int(order[p]) for p in picked]

    # Cluster membership, for reporting only: nearest leader by Tanimoto.
    leader_fps = [fps[p] for p in pick_positions]
    labels = np.empty(len(fps), dtype=int)
    for i, fp in enumerate(fps):
        sims = DataStructs.BulkTanimotoSimilarity(fp, leader_fps)
        labels[i] = int(np.argmax(sims))
    for cluster, position in enumerate(pick_positions):
        labels[position] = cluster

    return labels, pick_positions


def _cluster_butina(fps, scores, threshold):
    """Taylor-Butina clustering, then the best-scoring member of each cluster."""
    from rdkit import DataStructs
    from rdkit.ML.Cluster import Butina

    n = len(fps)
    distances = []
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        distances.extend(1.0 - s for s in sims)

    clusters = Butina.ClusterData(distances, n, threshold, isDistData=True)
    return _labels_and_best(clusters, scores, n)


def _cluster_agglomerative(fps, scores, threshold, linkage):
    """Agglomerative clustering on Jaccard distance, cut at `threshold`.

    Same configuration as code-clustering-Luca: metric='jaccard', a distance
    threshold rather than a cluster count. Needs an N^2 distance matrix, which
    is fine for a few thousand nominations and is why this is not the default.
    """
    from sklearn.cluster import AgglomerativeClustering

    X = np.array([[int(b) for b in fp.ToBitString()] for fp in fps], dtype=bool)
    kwargs = dict(n_clusters=None, linkage=linkage, distance_threshold=threshold)
    try:
        model = AgglomerativeClustering(metric='jaccard', **kwargs)
        labels = model.fit_predict(X)
    except TypeError:
        # scikit-learn < 1.2 spells it 'affinity'.
        model = AgglomerativeClustering(affinity='jaccard', **kwargs)
        labels = model.fit_predict(X)

    groups = {}
    for position, label in enumerate(labels):
        groups.setdefault(int(label), []).append(position)
    return _labels_and_best(list(groups.values()), scores, len(fps))


def _labels_and_best(clusters, scores, n):
    """(labels, representative positions) from an iterable of member-index groups.

    The representative is the highest-scoring member, since butina and
    agglomerative build clusters without regard to score.
    """
    labels = np.zeros(n, dtype=int)
    picks = []
    for cluster_id, members in enumerate(clusters):
        members = list(members)
        for position in members:
            labels[position] = cluster_id
        picks.append(int(max(members, key=lambda p: scores[p])))
    return labels, picks


# ------------------------------------------------ 5 screen-filter ----

def run_screen_filter(config, run_folder):
    """Lipinski / Ghose / Veber filters over the chosen molecules.

    Off by default (`chemistry_filters: 'N'`): the libraries this pipeline
    screens are usually filtered before they arrive. Runs on the clustered
    representatives when they exist, otherwise on the raw nominations.
    """
    libraries = _libraries(config)
    if not libraries:
        return 0

    if str(config.get('chemistry_filters', 'N')).strip().lower() != 'y':
        print("chemistry_filters is not 'Y' -- skipping. Set it to 'Y' to apply "
              "Lipinski/Ghose/Veber to the screening output.")
        return 0

    written = 0
    for screen_path in libraries:
        screen_dir = _screen_dir(run_folder, screen_path)
        source = os.path.join(screen_dir, CLUSTERED_CSV)
        if not os.path.exists(source):
            source = os.path.join(screen_dir, NOMINATIONS_CSV)
        if not os.path.exists(source):
            print(f"{os.path.basename(screen_path)}: nothing to filter -- run "
                  f"'screen-select' first.")
            continue

        frame = pd.read_csv(source)
        if frame.empty:
            print(f"{os.path.basename(screen_path)}: {os.path.basename(source)} is empty.")
            continue

        print(f"\n=== {os.path.basename(screen_path)}: filtering {len(frame)} "
              f"molecule(s) from {os.path.basename(source)}")

        flags = drug_filter_flags(frame['SMILES'].tolist())
        detailed = pd.concat([frame.reset_index(drop=True), flags], axis=1)
        detailed.to_csv(os.path.join(screen_dir, FILTER_DETAIL_CSV), index=False)

        kept = detailed[detailed['pass_all_filters']].reset_index(drop=True)
        kept.to_csv(os.path.join(screen_dir, FILTERED_CSV), index=False)

        for name in ('lipinski', 'ghose', 'veber'):
            print(f"  {name}: {int(detailed[name].sum())}/{len(detailed)} pass")
        print(f"  all three: {len(kept)}/{len(detailed)}")
        print(f"  Saved {os.path.join(screen_dir, FILTERED_CSV)}")
        written += 1

    return written


def drug_filter_flags(smiles_list):
    """Lipinski, Ghose and Veber flags for each SMILES, as a DataFrame.

    One row per input molecule, in input order. A SMILES RDKit cannot parse gets
    False everywhere rather than raising, so one bad structure cannot lose the
    whole screen.
    """
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, QED

    rows = []
    unparsed = 0
    for smiles in smiles_list:
        molecule = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if molecule is None:
            unparsed += 1
            rows.append({'lipinski': False, 'ghose': False, 'veber': False,
                         'pass_all_filters': False, 'parsed': False})
            continue

        weight = Descriptors.ExactMolWt(molecule)
        logp = Descriptors.MolLogP(molecule)
        donors = Descriptors.NumHDonors(molecule)
        acceptors = Descriptors.NumHAcceptors(molecule)
        rotatable = Descriptors.NumRotatableBonds(molecule)
        # HEAVY atoms, matching the old screening_utils implementation. Note the
        # published Ghose filter counts TOTAL atoms including hydrogens, so this
        # is stricter than Ghose intends: aspirin scores 13 here and fails the
        # 20-70 window, where its total count of 21 would pass. Left as the old
        # code had it; switch to Chem.AddHs(molecule).GetNumAtoms() to apply
        # Ghose as published.
        atoms = molecule.GetNumAtoms()
        refractivity = Crippen.MolMR(molecule)
        psa = QED.properties(molecule).PSA

        lipinski = (weight <= 500 and logp <= 5 and donors <= 5
                    and acceptors <= 10 and rotatable <= 5)
        ghose = (160 <= weight <= 480 and -0.4 <= logp <= 5.6
                 and 20 <= atoms <= 70 and 40 <= refractivity <= 130)
        veber = rotatable <= 10 and psa <= 140

        rows.append({
            'lipinski': lipinski, 'ghose': ghose, 'veber': veber,
            'pass_all_filters': bool(lipinski and ghose and veber),
            'parsed': True,
            'molecular_weight': weight, 'logp': logp,
            'h_bond_donor': donors, 'h_bond_acceptors': acceptors,
            'rotatable_bonds': rotatable, 'num_atoms': atoms,
            'molar_refractivity': refractivity, 'topo_surface_area': psa,
        })

    if unparsed:
        print(f"  {unparsed} SMILES could not be parsed; marked as failing.")
    return pd.DataFrame(rows)
