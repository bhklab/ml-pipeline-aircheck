"""CV folds as a contract for the whole run.

Folds are built once per run folder and reused by every later training run, so
models trained on different fingerprints -- or with different algorithms, on
different days -- are scored on exactly the same splits and can be compared.

That only holds if the fold indices still point at the same molecules. The
indices are positional, so this module records what they were built from
(row count and a hash of the SMILES column) in CVFolds/folds_meta.json and
verifies every later train file against it. A mismatch is an error, not a
silent re-indexing.

It also fixes an alignment bug in the original create_cv_folds: cluster mode
builds folds on a dropna().reset_index() view of the table, while training
loads rows with no dropna. If any row had a missing fingerprint or label,
every fold index was shifted and CV silently trained and scored on the wrong
molecules. Here the surviving positions are saved as kept_index.npy and the
train step applies them to its feature matrix, so both sides use one indexing.
"""

import hashlib
import json
import os
import pickle

import numpy as np
import pandas as pd

# The cv_method values whose folds come from aircheck-benchmark-core, mapped to the core function
# each one calls. Kept there so the adapter and this dispatcher cannot disagree about the names.
from cluster_folds_core import METHODS as CLUSTER_METHODS
from data_utils import stack_features


FOLDS_DIRNAME = "CVFolds"
SPLITS_FILENAME = "cv_splits.pkl"
META_FILENAME = "folds_meta.json"
KEPT_INDEX_FILENAME = "kept_index.npy"


# Fingerprint/descriptor columns cluster folds can be grouped on, in the order the auto-pick
# prefers them after ECFP4.
VALID_DESCRIPTORS = ["ECFP4", "ECFP6", "FCFP4", "FCFP6", "TOPTOR", "MACCS", "RDK", "AVALON",
                     "ATOMPAIR"]


def _pick_cluster_feature(train_path):
    """Prefer ECFP4 if present in the parquet; otherwise fall back to any known descriptor."""
    import pyarrow.parquet as pq
    schema_names = pq.ParquetFile(train_path).schema_arrow.names
    if "ECFP4" in schema_names:
        return "ECFP4"
    for c in VALID_DESCRIPTORS:
        if c in schema_names:
            return c
    raise ValueError(
        f"None of the known descriptor columns {VALID_DESCRIPTORS} found in {train_path}; "
        "cannot perform cluster-based fold creation."
    )


def folds_dir(run_folder):
    return os.path.join(run_folder, FOLDS_DIRNAME)


def folds_exist(run_folder):
    return os.path.exists(os.path.join(folds_dir(run_folder), SPLITS_FILENAME))


def build_folds(config, run_folder, force=False):
    """Build and persist CV folds. Returns the metadata dict.

    Skips when folds already exist unless force=True, because reuse across runs
    is the point -- rebuilding would invalidate every model already trained
    under this run folder.
    """
    out_dir = folds_dir(run_folder)
    os.makedirs(out_dir, exist_ok=True)

    if folds_exist(run_folder) and not force:
        meta = read_folds_meta(run_folder)
        print(f"CV folds already exist in {out_dir}; keeping them "
              f"(pass --force to rebuild).")
        return meta

    train_paths = config.get('train_data') or []
    if not train_paths:
        raise ValueError("train_data is empty; nothing to build folds from.")
    train_path = train_paths[0]

    cv_method = str(config.get('cv_method', 'stratified')).lower()
    label_col = config['label_column_train'][0]
    smiles_col = config.get('smiles_column', 'SMILES')
    nrows = config.get('nrows_train')
    if not (isinstance(nrows, int) and nrows > 0):
        nrows = None

    if cv_method == 'stratified':
        df_label = pd.read_parquet(train_path, columns=[label_col])
        if nrows is not None:
            df_label = df_label.head(nrows)
        n_rows_source = len(df_label)
        y = df_label[label_col].astype(int).values
        kept_index = None
        cluster_info = None
        cluster_feature = None  # stratified folds use the label only
        # Imported here rather than at the top: model_utils pulls in TensorFlow and the gradient
        # boosters, which cluster CV has no use for now that its folds come from core.
        from model_utils import _build_stratified_folds
        cv_splits = _build_stratified_folds(y, n_splits=config['Nfold'])

    elif cv_method in CLUSTER_METHODS:
        cluster_feature = resolve_cluster_column(config, train_path)
        print(f"Cluster CV: using '{cluster_feature}' as the clustering feature.")
        df = pd.read_parquet(train_path, columns=[cluster_feature, label_col])
        if nrows is not None:
            df = df.head(nrows)
        n_rows_source = len(df)
        # Keep the surviving POSITIONS, not just the shortened frame, so the
        # train step can line its feature matrix up with these fold indices.
        keep_mask = df[[cluster_feature, label_col]].notna().all(axis=1).values
        kept_index = np.flatnonzero(keep_mask)
        df = df.loc[keep_mask].reset_index(drop=True)
        if len(df) < n_rows_source:
            print(f"Cluster CV: dropped {n_rows_source - len(df)} row(s) with a "
                  f"missing '{cluster_feature}' or '{label_col}'; the surviving "
                  f"positions are saved to {KEPT_INDEX_FILENAME}.")

        # Decoded per row at float32 because the extractor stores a failed fingerprint as 'nan',
        # which no integer dtype can hold, then stacked down to uint8 -- a quarter the memory for
        # counts that never pass 255. Core binarizes and upcasts to int32 in tanimoto_distance and
        # maxmin_pick before any arithmetic, so the narrow dtype cannot overflow there.
        first_val = df[cluster_feature].iloc[0]
        if isinstance(first_val, str):
            rows = df[cluster_feature].apply(
                lambda x: np.fromstring(x, sep=',', dtype=np.float32))
        else:
            rows = df[cluster_feature].apply(lambda x: np.asarray(x, dtype=np.float32))
        X_features = stack_features(rows, cluster_feature)
        y = df[label_col].astype(int).values
        # Built by aircheck-benchmark-core; see cluster_folds_core for why, for the settings, and
        # for how the three cluster methods differ.
        if cv_method == 'cluster':
            from cluster_folds_core import build_cluster_folds
            cv_splits, cluster_info = build_cluster_folds(X_features, y, out_dir, config)
        else:
            from cluster_folds_core import build_cluster_all_folds
            cv_splits, cluster_info = build_cluster_all_folds(
                X_features, y, out_dir, config, auto=(cv_method == 'cluster_all_auto'))

    else:
        raise ValueError(
            f"cv_method must be 'stratified' or one of {sorted(CLUSTER_METHODS)}, got: {cv_method}")

    with open(os.path.join(out_dir, SPLITS_FILENAME), 'wb') as f:
        pickle.dump(cv_splits, f)

    if kept_index is None:
        kept_path = os.path.join(out_dir, KEPT_INDEX_FILENAME)
        if os.path.exists(kept_path):
            os.remove(kept_path)
    else:
        np.save(os.path.join(out_dir, KEPT_INDEX_FILENAME), kept_index)

    _write_fold_summary(out_dir, cv_splits, y)

    meta = {
        'cv_method': cv_method,
        'Nfold': int(config['Nfold']) if cv_method == 'stratified' else len(cv_splits),
        'n_folds_built': len(cv_splits),
        'label_column': label_col,
        'smiles_column': smiles_col,
        # What cluster folds were grouped on; null for stratified folds. Recorded
        # because the folds are reused by every later run, which cannot re-derive
        # this from a config that may since have changed.
        'cluster_column': cluster_feature,
        'nrows_train': nrows,
        'source_train_file': os.path.basename(train_path),
        'source_train_path': train_path,
        'n_rows_source': int(n_rows_source),
        'n_rows_used': int(len(y)),
        'has_kept_index': kept_index is not None,
        'molecule_hash': molecule_hash(train_path, smiles_col, nrows),
        'built_at': pd.Timestamp.now().isoformat(timespec='seconds'),
        # Which implementation and settings produced these indices. Fold indices are the contract
        # every trained model is scored against, so a run folder has to say what built them.
        'fold_builder': (f"aircheck_benchmark_core.folds.{CLUSTER_METHODS[cv_method]}"
                         if cv_method in CLUSTER_METHODS else 'sklearn.StratifiedKFold'),
        # Non-null only when cluster_all_auto found no workable rung and returned stratified folds
        # instead: those hold out no chemistry, so their scores do not compare with cluster folds.
        # Recorded at the top level because a later run reads this file, not the build's console.
        'fold_fallback': (cluster_info or {}).get('fallback'),
        'fold_settings': cluster_info,
    }
    with open(os.path.join(out_dir, META_FILENAME), 'w') as f:
        json.dump(meta, f, indent=2, sort_keys=True)

    print(f"Saved {len(cv_splits)} {cv_method} CV fold(s) to {out_dir}")
    return meta


def resolve_cluster_column(config, train_path):
    """Which fingerprint column cluster folds are built from.

    `cv_cluster_column` in the config wins. Without it the historical auto-pick
    applies: ECFP4 if the file has it, else the first known descriptor present
    -- which means the choice depends on which file is listed first in
    train_data, so setting it explicitly is worth doing when fingerprints live
    in separate files.
    """
    import pyarrow.parquet as pq

    requested = config.get('cv_cluster_column')
    if not requested:
        return _pick_cluster_feature(train_path)

    requested = str(requested)
    available = pq.ParquetFile(train_path).schema_arrow.names
    if requested not in available:
        known = [c for c in VALID_DESCRIPTORS if c in available]
        raise ValueError(
            f"cv_cluster_column is '{requested}' but {os.path.basename(train_path)} "
            f"has no such column. Descriptor columns in that file: "
            f"{known or 'none of the known descriptors'}."
        )
    return requested


def _write_fold_summary(out_dir, cv_splits, y):
    summary_rows = []
    for fold_idx, (train_idx, test_idx) in enumerate(cv_splits, start=1):
        pd.DataFrame({'train_idx': train_idx}).to_csv(
            os.path.join(out_dir, f'fold_{fold_idx}_train_idx.csv'), index=False
        )
        pd.DataFrame({'test_idx': test_idx}).to_csv(
            os.path.join(out_dir, f'fold_{fold_idx}_test_idx.csv'), index=False
        )
        y_train, y_test = y[train_idx], y[test_idx]
        summary_rows.append({
            'fold': fold_idx,
            'train_size': len(train_idx),
            'test_size': len(test_idx),
            'train_pos': int((y_train == 1).sum()),
            'train_neg': int((y_train == 0).sum()),
            'test_pos': int((y_test == 1).sum()),
            'test_neg': int((y_test == 0).sum()),
        })
    pd.DataFrame(summary_rows).to_csv(
        os.path.join(out_dir, 'fold_summary.csv'), index=False
    )


def molecule_hash(path, smiles_column, nrows=None):
    """Hash of the SMILES column, in file order.

    Two fingerprint files built from one dataset -- train_ECFP4.parquet and
    train_FCFP4.parquet -- hash the same, which is what makes sharing fold
    indices between them safe. A file whose rows were filtered or reordered
    hashes differently and is rejected.
    """
    try:
        series = pd.read_parquet(path, columns=[smiles_column])[smiles_column]
    except (KeyError, ValueError) as exc:
        raise ValueError(
            f"Cannot hash molecules in {path}: no '{smiles_column}' column "
            f"({exc}). Set smiles_column in the config to the right name."
        ) from exc
    if nrows is not None:
        series = series.head(nrows)
    digest = hashlib.sha1()
    for value in series.astype(str).values:
        digest.update(value.encode('utf-8'))
        digest.update(b'\x00')
    return f"{digest.hexdigest()}:{len(series)}"


def read_folds_meta(run_folder):
    path = os.path.join(folds_dir(run_folder), META_FILENAME)
    if not os.path.exists(path):
        return None
    with open(path, 'r') as f:
        return json.load(f)


def load_folds(run_folder):
    """Return (cv_splits, kept_index or None). Raises if folds are missing."""
    out_dir = folds_dir(run_folder)
    splits_path = os.path.join(out_dir, SPLITS_FILENAME)
    if not os.path.exists(splits_path):
        raise FileNotFoundError(
            f"No CV folds at {splits_path}. Run the 'folds' step first."
        )
    with open(splits_path, 'rb') as f:
        cv_splits = pickle.load(f)

    kept_path = os.path.join(out_dir, KEPT_INDEX_FILENAME)
    kept_index = np.load(kept_path) if os.path.exists(kept_path) else None
    return cv_splits, kept_index


def check_folds_apply(run_folder, train_path, config, strict=True):
    """Verify the saved folds still describe the molecules in `train_path`.

    Returns the metadata dict. With strict=True a mismatch raises; otherwise it
    warns and lets the caller proceed.
    """
    meta = read_folds_meta(run_folder)
    if meta is None:
        if strict:
            raise FileNotFoundError(
                f"No {META_FILENAME} in {folds_dir(run_folder)}. Rebuild the folds "
                f"with the 'folds' step so later runs can be checked against them."
            )
        return None

    problems = []

    nrows = config.get('nrows_train')
    if not (isinstance(nrows, int) and nrows > 0):
        nrows = None
    if nrows != meta.get('nrows_train'):
        problems.append(
            f"nrows_train is {nrows} but the folds were built with "
            f"{meta.get('nrows_train')}"
        )

    label_col = config['label_column_train'][0]
    if label_col != meta.get('label_column'):
        problems.append(
            f"label_column_train is '{label_col}' but the folds were built on "
            f"'{meta.get('label_column')}'"
        )

    smiles_col = meta.get('smiles_column', config.get('smiles_column', 'SMILES'))
    if os.path.basename(train_path) != meta.get('source_train_file'):
        actual = molecule_hash(train_path, smiles_col, nrows)
        if actual != meta.get('molecule_hash'):
            problems.append(
                f"{os.path.basename(train_path)} does not contain the same "
                f"molecules, in the same order, as "
                f"{meta.get('source_train_file')} (the file the folds were "
                f"built from)"
            )

    if problems:
        message = (
            "The saved CV folds do not apply to this training run:\n  - "
            + "\n  - ".join(problems)
            + "\nFold indices are positional, so using them anyway would train "
              "and score on the wrong rows. Either point at a matching file, or "
              "start a new run_name and build folds for this dataset."
        )
        if strict:
            raise ValueError(message)
        print("WARNING: " + message)

    return meta


def align_to_folds(array_like, kept_index):
    """Apply the folds' surviving-row positions to a feature/label array."""
    if kept_index is None:
        return array_like
    return array_like[kept_index]
