"""The test step: score trained variants on the test data.

Reads cv_results.csv for the universe of trained models and test_results.csv for
what has already been scored, then evaluates only the difference. Training rows
are never rewritten, so adding a model later costs one evaluation rather than a
full re-test of everything -- and the row count can no longer multiply by the
number of test files on each pass.

Test data is loaded once per fingerprint column and reused across every variant
that was trained on it, instead of being re-read for every row.
"""

import ast
import os

import numpy as np
import pandas as pd

from data_utils import fuse_columns, load_data, stack_features
from results_store import read_cv_results, tested_pairs, upsert_test_row
from variant_utils import artifact_prefix


def run_test(config, run_folder, run_id, retest=False):
    from eval_utils import evaluate_model

    cv = read_cv_results(run_folder)
    if cv.empty:
        print("No cv_results.csv yet — run the 'train' step first.")
        return {'evaluated': 0, 'skipped': 0, 'failed': 0}

    test_paths = config.get('test_data') or []
    if not test_paths:
        print("test_data is empty — nothing to evaluate.")
        return {'evaluated': 0, 'skipped': 0, 'failed': 0}

    predictions_dir = os.path.join(run_folder, "Predictions")
    os.makedirs(predictions_dir, exist_ok=True)

    already_done = set() if retest else tested_pairs(run_folder)
    summary = {'evaluated': 0, 'skipped': 0, 'failed': 0}

    tf_models = config.get('tf_models', []) or []
    regressor_models = config.get('regressor_models', []) or []
    nrows_test = config['nrows_test']
    label_column_test = config['label_column_test']

    for test_path in test_paths:
        test_base = os.path.splitext(os.path.basename(test_path))[0]
        test_file = os.path.basename(test_path)
        print(f"\n=== test file: {test_file}")

        for column_name, group in cv.groupby('ColumnName', sort=False):
            pending = []
            for _, row in group.iterrows():
                key = (
                    str(row['TrainFileName']), str(row['ModelType']),
                    str(row['ColumnName']), str(row['Variant']), test_file,
                )
                if key in already_done:
                    summary['skipped'] += 1
                else:
                    pending.append(row)

            if not pending:
                print(f"  [skip] {column_name}: all {len(group)} variant(s) "
                      f"already evaluated on {test_file}")
                continue

            try:
                X_test_array, Y_test_array, df_meta, Y_regression = _load_test_column(
                    config, test_path, column_name, label_column_test,
                    nrows_test, regressor_models, pending,
                )
            except Exception as exc:
                print(f"  [FAIL] could not load column {column_name} from "
                      f"{test_file}: {type(exc).__name__}: {exc}")
                summary['failed'] += len(pending)
                continue

            for row in pending:
                ok = _evaluate_one(
                    config=config, run_folder=run_folder, run_id=run_id,
                    row=row, test_path=test_path, test_file=test_file,
                    test_base=test_base, predictions_dir=predictions_dir,
                    X_test_array=X_test_array, Y_test_array=Y_test_array,
                    df_meta=df_meta, Y_regression=Y_regression,
                    tf_models=tf_models, regressor_models=regressor_models,
                    evaluate_model=evaluate_model,
                )
                if ok:
                    summary['evaluated'] += 1
                else:
                    summary['failed'] += 1

            del X_test_array, Y_test_array, df_meta

    print(f"\nTest step done — evaluated {summary['evaluated']}, "
          f"skipped {summary['skipped']}, failed {summary['failed']}.")
    return summary


def _load_test_column(config, test_path, column_name, label_column_test,
                      nrows_test, regressor_models, pending):
    """Test features, labels and SMILES metadata for one column."""
    feature_fusion_method = config.get('feature_fusion_method', 'None')

    try:
        X_df, Y_df = load_data(test_path, [column_name], label_column_test,
                               nrows_test)
    except (KeyError, ValueError):
        # Fused columns ("ECFP4-FCFP4") are not in the parquet; rebuild them.
        if str(feature_fusion_method) == "None":
            raise
        X_df, Y_df = load_data(test_path, config['desired_columns'],
                               label_column_test, nrows_test)
        X_df, _ = fuse_columns(X_df, config['desired_columns'],
                               feature_fusion_method)

    Y_test_array = np.stack(Y_df.iloc[:, 0])
    # uint8 stacking keeps a big fingerprint matrix near 1 GiB instead of 3.5.
    X_test_array = stack_features(X_df[column_name], column_name)
    del X_df

    smiles_column = config.get('smiles_column', 'SMILES')
    label_column = label_column_test[0]
    df_meta = pd.read_parquet(test_path, columns=[smiles_column, label_column])
    if isinstance(nrows_test, int) and nrows_test > 0:
        df_meta = df_meta.head(nrows_test)
    df_meta = df_meta.reset_index(drop=True)

    Y_regression = None
    needs_regression = any(
        str(row['ModelType']) in regressor_models for row in pending
    )
    regression_column_test = config.get('regression_column_test', []) or []
    if needs_regression and regression_column_test:
        _, Y_cont = load_data(test_path, [column_name], regression_column_test,
                              nrows_test)
        Y_regression = np.nan_to_num(
            np.stack(Y_cont.iloc[:, 0]).astype(float), nan=0.0
        )

    return X_test_array, Y_test_array, df_meta, Y_regression


def _evaluate_one(config, run_folder, run_id, row, test_path, test_file,
                  test_base, predictions_dir, X_test_array, Y_test_array,
                  df_meta, Y_regression, tf_models, regressor_models,
                  evaluate_model):
    train_filename = str(row['TrainFileName'])
    model_name = str(row['ModelType'])
    column_name = str(row['ColumnName'])
    variant_id = str(row['Variant'])
    model_dir = str(row['ModelPath'])
    label = f"{train_filename}_{model_name}_{column_name}/{variant_id}"

    is_tf = model_name in tf_models
    is_regressor = model_name in regressor_models
    model_path = os.path.join(model_dir, "model.h5" if is_tf else "model.pkl")

    if not os.path.exists(model_path):
        print(f"  [FAIL] {label}: no saved model at {model_path}")
        return False

    try:
        metrics, y_pred, y_prob = evaluate_model(
            model_path, X_test_array, Y_test_array,
            area_hits_K=int(config.get('area_hits_K', 500)),
            regression_threshold=config.get('regression_threshold', 'median'),
            regression_target=Y_regression if is_regressor else None,
            binary_threshold=config.get('binary_threshold', 0.5),
        )

        prefix = artifact_prefix(train_filename, model_name, column_name,
                                 variant_id)
        out_df = df_meta.copy()
        out_df["y_pred"] = y_pred
        out_df["y_prob"] = y_prob
        out_path = os.path.join(predictions_dir,
                                f"{test_base}_{prefix}_predictions.parquet")
        sorted_path = os.path.join(predictions_dir,
                                   f"{test_base}_{prefix}_predictions_sorted.parquet")
        out_df.to_parquet(out_path, index=False)
        out_df.sort_values("y_prob", ascending=False).to_parquet(sorted_path,
                                                                 index=False)

        result = {
            'TrainFileName': train_filename,
            'ModelType': model_name,
            'ColumnName': column_name,
            'Variant': variant_id,
            'VariantTag': row.get('VariantTag', ''),
            'TrainNegRatio': row.get('TrainNegRatio', ''),
            'UsedHyperParameters': row.get('UsedHyperParameters', ''),
            'TestFile': test_file,
            'TestPath': test_path,
            'ModelPath': model_dir,
            'RunId': run_id,
        }
        # Cluster-diversity metrics: how many distinct chemotypes the top hits span, read from
        # TestClusters/{stem}_clusters.json, which the cluster-test step wrote once for this file.
        # Clustering here instead would repeat it for every variant scored against the same test
        # set. A missing or stale file gives nan columns and a message naming the step to run.
        if str(config.get('cluster_metrics', 'N')).lower() == 'y':
            from Clustering.cluster_cache import cluster_metrics_from_cache
            from steps_cluster import test_clusters_path
            smiles_column = config.get('smiles_column', 'SMILES')
            if smiles_column in df_meta.columns:
                metrics.update(cluster_metrics_from_cache(
                    test_clusters_path(run_folder, test_path),
                    df_meta[smiles_column].to_numpy(),
                    Y_test_array, y_prob, label=f"test {test_file}"))
                metrics["ClusterAlgorithm"] = config.get('cluster_algorithm_test',
                                                        'agglomerative')
            else:
                print(f"  [cluster metrics test {test_file}] skipped: no "
                      f"{smiles_column!r} column available")

        for key, value in metrics.items():
            result[f"Test_{key}"] = value

        if str(config.get('conformal_prediction', 'N')).lower() == 'y' and not is_tf:
            coverage, confidence = _conformal_scores(
                config, row, X_test_array, Y_test_array,
            )
            result['Test_conformal_coverage'] = coverage
            result['Test_conformal_confidence'] = confidence

        upsert_test_row(run_folder, result)
        print(f"  [ok] {label}")
        return True

    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as exc:
        print(f"  [FAIL] {label}: {type(exc).__name__}: {exc}")
        return False


def _conformal_scores(config, row, X_test_array, Y_test_array):
    """Conformal coverage/confidence, or (None, None) if it cannot be computed."""
    from eval_utils import compute_conformal_prediction
    from model_utils import get_model, train_model

    params = row.get('UsedHyperParameters', '{}')
    if isinstance(params, dict):
        params = repr(params)
    try:
        ast.literal_eval(str(params))
    except (ValueError, SyntaxError):
        params = '{}'

    # compute_conformal_prediction reads its inputs off a results row, so give
    # it the field names it expects rather than changing it.
    compat_row = {
        'ModelType': str(row['ModelType']),
        'ColumnName': str(row['ColumnName']),
        'label_column_train': config['label_column_train'][0],
        'confromal_test_size': config['confromal_test_size'],
        'confromal_confidence_level': config['confromal_confidence_level'],
        'train_path': str(row['TrainPath']) if row.get('TrainPath') else None,
        'UsedHyperParameters': str(params),
    }
    if not compat_row['train_path'] or not os.path.exists(compat_row['train_path']):
        print("    conformal: skipped (training file not available)")
        return None, None

    try:
        coverage, confidence, _ = compute_conformal_prediction(
            get_model, train_model, load_data, fuse_columns, compat_row,
            config['nrows_train'], config.get('feature_fusion_method', 'None'),
            X_test_array, Y_test_array,
        )
        return coverage, confidence
    except Exception as exc:
        print(f"    conformal: skipped ({type(exc).__name__}: {exc})")
        return None, None
