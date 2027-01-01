"""The train step: fit every (train file, model, column, variant) in the config.

Runs as many times as you like against one run folder. Each invocation adds to
cv_results.csv and to Models/ rather than replacing them, so an experiment can
be built up piece by piece -- random forest across all fingerprints today, five
algorithms on one fingerprint tomorrow -- and still be ranked as a whole.

A variant whose recipe is already trained is skipped, not repeated, so an
accidental re-run costs nothing and cannot put two copies of one model into the
selection. Pass force=True to retrain it in place.
"""

import os

import numpy as np

from data_utils import load_data, fuse_columns, stack_features
from folds_utils import check_folds_apply, load_folds
from model_utils import (
    get_model,
    train_model,
    cross_validate_and_save_models,
    train_and_save_final_model,
    bayesian_hyperparameter_search,
    _log_training_failure,
)
from results_store import upsert_cv_row, write_variants_index
from variant_utils import (
    artifact_prefix,
    build_recipe,
    combo_name,
    expand_model_variants,
    find_variant,
    resolve_variant_dir,
)


def run_train(config, run_folder, run_id, force=False, fresh_hpo=False,
              allow_fold_mismatch=False):
    """Train everything the config asks for. Returns a summary dict."""
    cv_splits, kept_index = load_folds(run_folder)
    print(f"Using {len(cv_splits)} saved CV fold(s) from {run_folder}/CVFolds")

    train_paths = config.get('train_data') or []
    if not train_paths:
        raise ValueError("train_data is empty; nothing to train.")

    model_names = config['desired_models']
    column_names = config['desired_columns']
    label_column_train = config['label_column_train']
    nrows_train = config['nrows_train']
    Nfold = config['Nfold']
    feature_fusion_method = config.get('feature_fusion_method', 'None')
    regressor_models = config.get('regressor_models', []) or []
    regression_column_train = config.get('regression_column_train', []) or []

    summary = {'trained': 0, 'skipped': 0, 'failed': 0, 'variants': []}

    for train_path in train_paths:
        check_folds_apply(run_folder, train_path, config,
                          strict=not allow_fold_mismatch)
        train_filename = os.path.basename(train_path).split('.')[0]
        print(f"\n=== train file: {train_filename}")

        # Feature fusion loads every requested column at once and replaces them
        # with the fused column(s); without it each column is loaded on its own
        # so a big dataset is never held in memory more than one fingerprint
        # at a time.
        fused_X = None
        fused_Y = None
        if str(feature_fusion_method) != "None":
            fused_X, fused_Y = load_data(
                train_path, column_names, label_column_train, nrows_train
            )
            fused_X, columns_to_train = fuse_columns(
                fused_X, column_names, feature_fusion_method
            )
        else:
            columns_to_train = column_names

        for column_name in columns_to_train:
            plan = _plan_column(config, run_folder, train_filename, column_name,
                                model_names, force)
            todo = [item for item in plan if item['status'] != 'existing']

            for item in plan:
                if item['status'] == 'existing':
                    print(f"  [skip] {item['combo']}/{item['variant_id']} — "
                          f"identical recipe already trained "
                          f"(use --force to retrain)")
                    summary['skipped'] += 1

            if not todo:
                continue

            try:
                X_array, Y_binary, Y_regression = _load_column(
                    config, train_path, column_name, label_column_train,
                    nrows_train, regression_column_train, regressor_models,
                    model_names, kept_index, fused_X, fused_Y,
                )
            except Exception as exc:
                for item in todo:
                    _log_training_failure(
                        run_folder, train_filename, item['model_name'],
                        column_name, stage='load_column', exc=exc,
                    )
                    summary['failed'] += 1
                print(f"  [FAIL] could not load column {column_name}: "
                      f"{type(exc).__name__}: {exc}")
                continue

            for item in todo:
                ok = _train_one_variant(
                    config=config,
                    run_folder=run_folder,
                    run_id=run_id,
                    train_path=train_path,
                    train_filename=train_filename,
                    column_name=column_name,
                    item=item,
                    X_array=X_array,
                    Y_binary=Y_binary,
                    Y_regression=Y_regression,
                    Nfold=Nfold,
                    kept_index=kept_index,
                    fresh_hpo=fresh_hpo,
                    regressor_models=regressor_models,
                )
                if ok:
                    summary['trained'] += 1
                    summary['variants'].append(
                        f"{item['combo']}/{item['variant_id']}")
                else:
                    summary['failed'] += 1

            del X_array, Y_binary, Y_regression

    write_variants_index(run_folder)
    print(f"\nTrain step done — trained {summary['trained']}, "
          f"skipped {summary['skipped']}, failed {summary['failed']}.")
    return summary


def _plan_column(config, run_folder, train_filename, column_name, model_names,
                 force):
    """Work out every variant wanted for this column, without creating folders.

    Resolution is deferred so that a column whose variants are all trained
    already never triggers a fingerprint load.
    """
    plan = []
    for model_name in model_names:
        for variant in expand_model_variants(config, model_name):
            recipe = build_recipe(config, model_name, variant['params'],
                                  train_neg_ratio=variant['train_neg_ratio'])
            matched = find_variant(run_folder, train_filename, model_name,
                                   column_name, recipe)
            plan.append({
                'model_name': model_name,
                'combo': combo_name(train_filename, model_name, column_name),
                'tag': variant['tag'],
                'params': variant['params'],
                'train_neg_ratio': variant['train_neg_ratio'],
                'recipe': recipe,
                'variant_id': matched,
                'status': 'existing' if (matched and not force) else (
                    'retrain' if matched else 'new'),
            })
    return plan


def _load_column(config, train_path, column_name, label_column_train,
                 nrows_train, regression_column_train, regressor_models,
                 model_names, kept_index, fused_X, fused_Y):
    """Feature matrix and label vectors for one column, aligned to the folds."""
    if fused_X is not None:
        X_df, Y_df = fused_X, fused_Y
    else:
        X_df, Y_df = load_data(train_path, [column_name], label_column_train,
                               nrows_train)

    # Drop the rows the folds excluded BEFORE stacking. Cluster folds are built
    # after dropping rows with a missing fingerprint or label, and np.stack on a
    # column that still holds those nulls raises "all input arrays must have the
    # same shape" -- so the filter has to come first, not after.
    if kept_index is not None:
        X_df = X_df.iloc[kept_index]
        Y_df = Y_df.iloc[kept_index]

    X_array = stack_features(X_df[column_name], column_name)
    Y_binary = np.stack(Y_df.iloc[:, 0])

    Y_regression = None
    if any(m in regressor_models for m in model_names) and regression_column_train:
        _, Y_cont = load_data(train_path, [column_name], regression_column_train,
                              nrows_train)
        if kept_index is not None:
            Y_cont = Y_cont.iloc[kept_index]
        Y_regression = np.stack(Y_cont.iloc[:, 0]).astype(float)
        # LABEL=0 rows often have no assay-derived score; 0 is the agreed
        # meaning of "no signal" and keeps .fit() from crashing on NaN.
        Y_regression = np.nan_to_num(Y_regression, nan=0.0)

    return X_array, Y_binary, Y_regression


def _train_one_variant(config, run_folder, run_id, train_path, train_filename,
                       column_name, item, X_array, Y_binary, Y_regression,
                       Nfold, kept_index, fresh_hpo, regressor_models):
    model_name = item['model_name']
    is_regressor = model_name in regressor_models

    variant_dir, variant_id, status = resolve_variant_dir(
        run_folder, train_filename, model_name, column_name,
        recipe=item['recipe'], tag=item['tag'], config=config,
        force=(item['status'] == 'retrain'),
    )
    label = f"{item['combo']}/{variant_id}"
    print(f"  [{status}] {label}")

    try:
        if is_regressor:
            if Y_regression is None:
                raise ValueError(
                    f"{model_name} is a regressor but regression_column_train "
                    f"is empty or missing from the training file."
                )
            Y_fit = Y_regression
        else:
            Y_fit = Y_binary
            unique_labels = np.unique(Y_fit)
            if len(unique_labels) < 2:
                raise ValueError(
                    f"Only one class present in y_train ({unique_labels.tolist()})."
                )

        best_params, hpo_mode = _resolve_hyperparameters(
            config, model_name, item, X_array, Y_fit, Y_binary,
            run_folder, variant_dir, variant_id, fresh_hpo,
        )

        prefix = artifact_prefix(train_filename, model_name, column_name,
                                 variant_id)

        avg_metrics = cross_validate_and_save_models(
            config,
            X_train_array=X_array,
            Y_train_array=Y_fit,
            model_name=model_name,
            model_subfolder=variant_dir,
            Nfold=Nfold,
            get_model=get_model,
            train_model=train_model,
            evaluate_model=_evaluate_model,
            best_params=best_params,
            train_path=train_path,
            train_filename=train_filename,
            column_name=column_name,
            Y_eval_array=Y_binary,
            run_folder=run_folder,
            name_prefix=prefix,
            row_filter=kept_index,
            train_neg_ratio=item['train_neg_ratio'],
        )

        train_and_save_final_model(
            config, X_array, Y_fit, model_name, variant_dir,
            get_model, train_model, best_params,
            train_neg_ratio=item['train_neg_ratio'],
            Y_eval_array=Y_binary,
        )

        row = {
            'TrainFileName': train_filename,
            'ModelType': model_name,
            'ColumnName': column_name,
            'Variant': variant_id,
            'VariantTag': item['tag'] or '',
            'HPOMode': hpo_mode,
            'TrainNegRatio': ('full' if item['train_neg_ratio'] is None
                              else item['train_neg_ratio']),
            'UsedHyperParameters': best_params,
            'ModelPath': variant_dir,
            'TrainPath': train_path,
            'RunId': run_id,
        }
        for key, value in avg_metrics.items():
            row[f"CV_{key}"] = value
        upsert_cv_row(run_folder, row)
        return True

    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as exc:
        _log_training_failure(run_folder, train_filename, model_name,
                              column_name, stage=f'train:{variant_id}', exc=exc)
        print(f"  [FAIL] {label}: {type(exc).__name__}: {exc}")
        return False


def _evaluate_model(*args, **kwargs):
    # Imported lazily: eval_utils pulls in plotting and chemistry dependencies
    # that a pure training run does not need at import time.
    from eval_utils import evaluate_model
    return evaluate_model(*args, **kwargs)


def _resolve_hyperparameters(config, model_name, item, X_array, Y_fit, Y_binary,
                             run_folder, variant_dir, variant_id, fresh_hpo):
    """Return (best_params, hpo_mode) for this variant."""
    mode = str(config.get('hyperparameters_tuning', 'N')).lower()

    if mode in ('y', 'bayesian'):
        return bayesian_hyperparameter_search(model_name, X_array, Y_fit), 'bayesian'

    if mode == 'optuna':
        from hpo_utils import optuna_hyperparameter_search
        cv_splits, _ = load_folds(run_folder)
        # One study per variant, so two variants of a combo never share trials.
        storage_path = os.path.join(
            run_folder, 'HPO', f"{os.path.basename(os.path.dirname(variant_dir))}"
                               f"_{variant_id}.db"
        )
        if fresh_hpo and os.path.exists(storage_path):
            os.remove(storage_path)
            print(f"    fresh-hpo: removed {storage_path}")
        best_params, _ = optuna_hyperparameter_search(
            model_name=model_name,
            X=X_array,
            y=Y_fit,
            cv_splits=cv_splits,
            get_model=get_model,
            train_model=train_model,
            n_trials=int(config.get('optuna_n_trials', 30)),
            metric=str(config.get('optuna_metric', 'area_hits_at_k')),
            k=int(config.get('optuna_K', 100)),
            n_jobs=int(config.get('optuna_n_jobs', 1) or 1),
            storage_path=storage_path,
            study_name=f"hpo_{model_name}_{variant_id}",
            y_eval=Y_binary,
        )
        return best_params, 'optuna'

    if mode in ('n', 'none', 'no'):
        return dict(item['params']), 'none'

    raise ValueError(
        f"hyperparameters_tuning must be 'none', 'bayesian', or 'optuna'; "
        f"got {config.get('hyperparameters_tuning')!r}"
    )
