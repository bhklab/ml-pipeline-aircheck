# AIRCHECK ML Pipeline

## Overview

The AIRCHECK ML Pipeline is a modular machine learning pipeline for model training, evaluation, screening, model selection, and model fusion on imbalanced fingerprint datasets. This version adds cluster-held-out cross-validation, per-fold + mean CV prediction artifacts, p-value/enrichment curves, weighted fusion, regression-model support, optional Optuna HPO, optional process-level parallelism, and a resilience layer that records per-combo / per-fold failures without taking down the run.

## Two ways to run

**`run_steps.py` (recommended)** runs one step at a time against a shared run
folder, so a large experiment can be built up over several passes instead of one
long run. See [Step-by-step runs](#step-by-step-runs-run_stepspy).

**`aircheck_pipeline.py`** runs every step in one pass from a single config. It
is the original entry point and is kept for existing workflows.

## Project Structure (code)

```
aircheck_ml_pipeline/
├── run_steps.py                          # Step runner — folds / train / test / select, one step per invocation
├── aircheck_pipeline.py                  # Original all-in-one entry point
├── config.yaml                           # All pipeline settings
│
├── steps_train.py                        # Train step: variant planning, skip-if-trained, CV + final fit
├── steps_test.py                         # Test step: evaluates only variants not yet scored
├── steps_select.py                       # Model selection on CV and on test
├── variant_utils.py                      # Variant expansion, recipe identity, Models/ layout
├── results_store.py                      # cv_results.csv / test_results.csv (upsert by key)
├── folds_utils.py                        # Fold building + the folds_meta.json reuse contract
├── cluster_folds_core.py                 # Cluster-held-out folds, built by aircheck-benchmark-core
├── steps_cluster.py                      # cluster-folds / cluster-test steps: cluster each split's actives once
├── Clustering/                           # Cluster-diversity metrics (ClustersAt{K} / ClusterFracAt{K})
│   ├── clustering_refined.py             #   agglomerative + MCS-series clustering and the metrics
│   └── cluster_cache.py                  #   writes and validates the per-split cluster JSONs
│
├── data_utils.py                         # Data loading, fingerprint parsing, balanced-set creation, feature fusion
├── model_utils.py                        # get_model / train_model, CV folds, CV training, final fit, parallel dispatcher
├── eval_utils.py                         # evaluate_model, calculate_metrics (incl. AreaHitsAtK, NDCG, whole-ranking BEDROC,
│                                         #   EnrichmentAt*, HitsAt{K}_CI_low/high, RMSE/MAE/R2),
│                                         #   test pipeline, hit-curve / p-value / enrichment / CV-curve plots
├── fusion_utils.py                       # select_best_models, weighted-fusion meta-learner, mean/max/weighted fusion,
│                                         #   radar plots (standard + Precision@K), fusion hit curves
├── hpo_utils.py                          # Optuna TPE search using the saved CV folds
├── nn_models.py                          # TensorFlow/Keras model constructors (tf_ff, tf_cnn1D)
├── config_utils.py                       # Read/validate/write config; results.csv writer
├── screening_utils.py                    # Virtual screening: fingerprinting, drug-likeness filters, clustering
├── log_results.py                        # MLflow logging
└── plot_results.py                       # Optional auxiliary plots
```

## Run-folder Structure (`{RunFolderName}/`)

`{RunFolderName}` defaults to the value of `run_name` in `config.yaml` (e.g. `ProteinX/`). Every artifact below is produced automatically; sub-folders that depend on optional features are noted.

```
{RunFolderName}/
├── config.yaml                                              # Snapshot of the config used for this run
├── results.csv                                              # One row per (train, model, column) — CV_* and Test_* metrics,
│                                                            #   each CV_* metric also as CV_*_std (fold-to-fold spread)
├── results_selectedcolumns.csv                              # Compact summary: TrainFileName, TestFile, ColumnName,
│                                                            #   ModelType, Test_HitsAt50/100/200/500
├── training_failures.csv                                    # Per-failure log (created only if any combo or fold failed):
│                                                            #   ModelType, ColumnName, Stage, ErrorType, ErrorMessage, TracebackTail
├── BestModels.txt                                           # Plain list of selected best-model paths
├── SortedUniqueResults.csv                                  # Full results sorted by the selection criterion
│
├── CVFolds/                                                 # CV split definition + UMAP visual checks
│   ├── cv_splits.pkl                                        # List of (train_idx, test_idx) tuples
│   ├── fold_summary.csv                                     # Per-fold #train/#test/#pos/#neg
│   ├── fold_{N}_train_idx.csv                               # Train indices for fold N
│   ├── fold_{N}_test_idx.csv                                # Test indices for fold N
│   ├── fold_{N}_clusters.json                               # (cluster_metrics='Y') Chemotype per active in fold N
│   ├── positive_cluster_sizes.csv                           # (cv_method='cluster') Sizes of agglomerative clusters
│   ├── positive_cluster_labels.csv                          # (cv_method='cluster') Cluster id per positive
│   ├── positive_test_group_summary.csv                      # (cv_method='cluster') Per-fold cluster description
│   ├── umap_fold_{N}.png                                    # UMAP (Jaccard) of train pos vs test pos for fold N
│   └── umap_positive_clusters.png                           # (cv_method='cluster') UMAP coloured by cluster id
│
├── HPO/                                                     # (hyperparameters_tuning='optuna' only)
│   └── {model}_{column}.db                                  # SQLite Optuna study per (model, column)
│
├── {train_filename}_{model}_{column}/                       # Per-combo artifacts (one folder per row of results.csv)
│   ├── model.pkl or model.h5                                # Final model trained on the full training set
│   └── model_fold{N}.pkl or .h5                             # Per-fold CV model
│
├── CVResults/                                               # CV-time predictions + plots (matches Test naming)
│   ├── {train}_{model}_{col}_fold{N}_predictions.parquet
│   ├── {train}_{model}_{col}_fold{N}_predictions_sorted.parquet      # Sorted by y_prob desc
│   ├── {train}_{model}_{col}_mean_predictions.parquet                # Mean y_prob across folds (per sample)
│   ├── {train}_{model}_{col}_mean_predictions_sorted.parquet
│   └── {train}_{model}_{col}_cv_hit_curve.png                        # Overlay: each fold + mean curve, capped at top-500
│
├── Predictions/                                             # Test-time predictions + per-model plots
│   ├── {test}_{train}_{model}_{col}_predictions.parquet
│   ├── {test}_{train}_{model}_{col}_predictions_sorted.parquet
│   ├── {test}_{train}_{model}_{col}_predictions_sorted_hit_curve.png        # Cumulative hits vs random baseline
│   ├── {test}_{train}_{model}_{col}_predictions_sorted_pvalue_curve.png     # Hypergeometric -log10(p) vs top-n
│   ├── {test}_{train}_{model}_{col}_predictions_sorted_enrichment_curve.png # (k/n)/(K/N) vs top-n
│   └── {test}_best_models_hit_curve.png                                     # Overlay of selected best models on this test file
│
├── BestModels/                                              # Selected top models (post model-selection)
│   ├── BestModelsResults.csv                                # Subset of results.csv for the chosen models
│   ├── {train}_{model}_{col}_model.pkl or .h5               # Copies of selected best models
│   ├── fusion_weights.pkl                                   # (fusion_method includes 'weighted') Logistic-regression meta-learner
│   ├── fusion_weights.csv                                   # model_col → coefficient (+ intercept)
│   ├── fusion_weights_summary.csv                           # Chosen CV fold, train rows/positives, per-fold scores, regularization
│   └── {test}_best_models_hit_curve.png                     # (also written under Predictions/, see above)
│
├── RadarPlots/                                              # Radar charts comparing the top models
│   ├── RadarChart_TopModels_CV.png                          # F1, Precision, Recall, Accuracy, PlatePPV, balanced_accuracy (CV)
│   ├── RadarChart_TopModels_Test.png                        # Same metrics on the test set
│   ├── RadarChart_TopModels_CV_PrecisionAtK.png             # Precision@10/50/100/200/500 (CV)
│   └── RadarChart_TopModels_Test_PrecisionAtK.png           # Precision@10/50/100/200/500 (test)
│
└── Fusion/                                                  # (Fusion='Y') Fusion outputs — one set per fusion method × test file
    ├── fusion.csv                                           # Metrics for every method (mean_*, max_*, weighted_*)
    ├── fusion_mean_{test}.parquet
    ├── fusion_mean_sorted_{test}.parquet
    ├── fusion_max_{test}.parquet
    ├── fusion_max_sorted_{test}.parquet
    ├── fusion_weighted_{test}.parquet                       # Only when 'weighted' is in fusion_method
    ├── fusion_weighted_sorted_{test}.parquet
    └── {test}_fusion_hit_curve.png                          # Overlay of all enabled fusion curves vs random baseline
```

## Step-by-step runs (`run_steps.py`)

`run_name` identifies an **experiment**, not a single run. Every step writes into
that one run folder, so training can be split across several invocations with
different configs and still be ranked as a whole.

```bash
python run_steps.py folds         --config config.yaml   # once per dataset
python run_steps.py cluster-folds --config config.yaml   # only with cluster_metrics: 'Y'
python run_steps.py train       --config config_rf_all_fingerprints.yaml
python run_steps.py train       --config config_many_models_ecfp4.yaml
python run_steps.py select-cv   --config config.yaml   # works with no test file
python run_steps.py cluster-test --config config.yaml   # only with cluster_metrics: 'Y'
python run_steps.py test        --config config.yaml
python run_steps.py select-test --config config.yaml
python run_steps.py status      --config config.yaml   # what the folder holds
```

| Step | Does | Writes |
| --- | --- | --- |
| `folds` | fold indices + UMAP plots, built once | `CVFolds/` |
| `cluster-folds` | clusters each fold's actives once, for the CV cluster metrics | `CVFolds/fold_N_clusters.json` |
| `train` | every (model, column, variant) in the config | `cv_results.csv`, `Models/`, `CVResults/` |
| `plot-cv` | CV hit curves | `CVResults/*.png` |
| `select-cv` | ranks on CV, copies the winners | `SelectedModels_CV/` |
| `cluster-test` | clusters each test file's actives once, for the test cluster metrics | `TestClusters/` |
| `test` | only (variant, test file) pairs not yet scored | `test_results.csv`, `Predictions/` |
| `plot-test` | hit, p-value and enrichment curves | `Predictions/*.png` |
| `select-test` | ranks on test metrics, per test file | `SelectedModels_Test/<test file>/` |
| `plot-best` | overlays the selected models' hit curves | `SelectedModels_Test/<test file>/*.png` |
| `fusion` | combines the selected models' test predictions | `Fusion/<test file>/` |
| `plot-fusion` | hit curves for the fusion outputs | `Fusion/<test file>/*.png` |

### Fusion (test data only)

`plot-best`, `fusion` and `plot-fusion` all work from test predictions, so each
stops with a message instead of an error when `test_data` is empty, the `test`
step has not run, or nothing has been selected yet:

```
fusion: no test_results.csv — run the 'test' step first.
```

Fusion combines the prediction parquets the `test` step already wrote rather
than reloading the test file and re-predicting once per model, so it is fast and
always agrees with `test_results.csv`. `fusion_method` accepts any of `mean`,
`max` and `weighted`; weighted fits a logistic regression on the CV fold where
the selected models do best on average, and writes its coefficients to
`fusion_weights.csv` beside the outputs.

Because CV fold indices are only consistent within one train file, weighted
fusion uses the train file most of the selected models share, and says so when
they span several.

### Folds are built once and reused

Models trained on different fingerprints, with different algorithms, on
different days are all scored on the same splits, so their CV numbers are
comparable. `folds` therefore refuses to rebuild over existing folds unless you
pass `--force` — rebuilding would invalidate every model already trained in that
folder.

With `cv_method: 'cluster'`, set `cv_cluster_column` to the fingerprint the
folds are grouped on. Left unset, the code takes `ECFP4` if the file has it and
otherwise the first known descriptor — which means the choice depends on which
file you listed first in `train_data`. The column used is recorded in
`folds_meta.json`, and the UMAP plots embed in that same space. Stratified folds
ignore it; they are built from the label alone.

### Cluster-held-out folds come from aircheck-benchmark-core

Three `cv_method` values build their folds with `aircheck_benchmark_core.folds`, so this pipeline and
the model benchmark share one implementation instead of two kept in step by hand. Install it from a
local clone:

```bash
pip install -e ../aircheck-benchmark-core
```

| `cv_method` | What is clustered | Where the fold count comes from |
|---|---|---|
| `cluster` | the actives only | you, via `cluster_n_folds` (an upper bound) |
| `cluster_all` | every molecule | the chemistry: one fold per cluster that clears both floors |
| `cluster_all_auto` | every molecule | the chemistry, with the floors picked off a ladder |

`cluster` draws each fold's test inactives as a random `cluster_fold_test_neg_fraction` of all
inactives, fresh per fold, so they can repeat across folds. The `cluster_all` pair instead merges
clusters until each holds `cluster_fold_test_pos_per_fold` actives and `cluster_fold_neg_multiple`
times that many inactives, then makes every survivor a fold tested on **all** of its own inactives --
so test sets differ in size between folds, and per-fold numbers are less directly comparable with
each other than `cluster`'s are.

`cluster_all_auto` walks `cluster_fold_ladder` from the most demanding rung down and takes the first
that yields `cluster_fold_min_folds` folds. **If no rung gets there it returns plain stratified
folds** -- no chemistry held out, scores not comparable with cluster folds -- and the run still
succeeds. That is printed as a warning and recorded as `fold_fallback` in `folds_meta.json`; set
`cluster_fold_fallback: null` to make it an error instead, which is the safer setting unattended.

Only `bitbirch` scales past roughly 23k molecules: agglomerative and butina need the full n x n
distance matrix, which core refuses above an 8 GB guard. The ceiling applies to however many rows are
being clustered, so `cluster` (actives only) reaches it far later than the `cluster_all` pair (every
molecule). All three are reachable only through the folds step; the legacy in-pipeline builder in
`model_utils.create_cv_folds` still knows `stratified` and `cluster` alone.

The defaults in `cluster_folds_core.py` are core's own. To reproduce the folds the old in-house code
produced -- verified by exact index comparison -- set `cluster_n_folds: 10` and
`cluster_fold_max_active_share: 1.0`, which is what those two defaulted to before; the other settings
are unchanged. Folds built with core's defaults are **not** comparable with runs made before that
change, so re-run the folds step and retrain rather than mixing the two. What the settings in
`config_sample.yaml` now open up: butina and bitbirch clustering, `maxmin` test-positive picking, the
`cluster_all` methods above, and `cluster_fold_max_active_share`, which stops one dominant cluster
from being held out and leaving that fold with almost no actives to train on. Whatever was used is
recorded in `folds_meta.json` under `fold_settings`, with the core version.

It also fixes a real defect. The old distance matrix accumulated shared-bit counts in `uint8`, which
wraps above 255. ECFP4 (~50 on-bits) never reaches it, but on dense fingerprints 4.8% of pairs were
measured wrong -- 335 shared bits recorded as 79 -- distances were off by up to 0.377 on a 0-1 scale,
and the clustering collapsed into one large blob instead of recovering the real families.

Fold indices are **positional**, so `CVFolds/folds_meta.json` records the row
count and a hash of the SMILES column, and `train` checks every train file
against it. `train_ECFP4.parquet` and `train_FCFP4.parquet` hash the same and
share folds; a file whose rows were filtered or reordered is refused rather than
silently re-indexed.

### Results tables

Two tables, each upserted on its own key, so a step refreshes rows instead of
appending duplicates:

- `cv_results.csv` — one row per variant, keyed on
  `(TrainFileName, ModelType, ColumnName, Variant)`.
- `test_results.csv` — one row per variant per test file, keyed on the same plus
  `TestFile`.

The test step no longer reads and rewrites the training table, so running it
twice cannot multiply the rows. It evaluates only pairs missing from
`test_results.csv`; pass `--retest` to redo them.

Rows carry identity, hyperparameters and metrics. The full config lives in
`Models/<combo>/<variant>/config.yaml` and in a per-invocation snapshot under
`Configs/`, which keeps the tables narrow enough to compare across runs.

### Variants

Several parameter settings for one model become separate variants — separate
folders, separate rows, ranked against each other:

```yaml
hyperparameters:
  rf:
    - tag: shallow
      params: {n_estimators: 500, max_depth: 20}
    - tag: deep
      params: {n_estimators: 2000, max_depth: 50}
```

```
Models/train_ECFP4_rf_ECFP4/
    shallow/   recipe.json  config.yaml  model.pkl  model_fold1.pkl ...
    deep/      ...
    v1/        an untagged setting, numbered in the order it was run
```

A variant is identified by its *recipe*: HPO mode, the explicit parameters, the
Optuna settings, fold downsampling and the regression target — everything that
determines the fitted model. `train` compares the current recipe against the
`recipe.json` files already present and **skips** a match, so an accidental
re-run costs nothing and cannot put two copies of one model into the selection.
Pass `--force` to retrain in place. Anything unreadable or different counts as
new, so a model is never overwritten unexpectedly.

`max_variants_per_combo` (default 1) caps how many variants of one combo reach
the selection folder, so a top-5 is five different models rather than five
tunings of one. The ranked CSV beside it always lists every variant.

### Class balance (`train_neg_ratio`)

Negative downsampling happens inside each fold, on the **training half only**:

```yaml
train_neg_ratio: [none, 1, 2]
```

That trains three variants — `negfull`, `neg1`, `neg2` — all scored on identical
held-out molecules, so the difference between them is attributable to the ratio.
The same ratio is applied to the final full-data fit, with the sampled rows
recorded in `final_fit_rows.npy`, so the model you screen with matches the CV
numbers reported beside it.

The ratio crosses with the hyperparameter variants: two parameter sets × three
ratios = six variants per model and column.

This replaces `balance_flag` / `balance_ratios`, which wrote separate balanced
files and compared models across *different* evaluation sets. See
[fixes.md](fixes.md) for why those results were not comparable. The old keys
still work in `aircheck_pipeline.py` and are ignored by `run_steps.py`.

## Key Features

- **Multiple ML models** — classifiers (`rf`, `lr`, `sgd`, `svc`, `nb`, `dt`, `knn`, `gb`, `ada`, `bag`, `mlp`, `lgbm`, `catboost`, `tf_ff`, `tf_cnn1D`) and regressors (`lgbmregressor`, `rfregressor`, `xgbregressor`, `catboostregressor`, `ridge`).
- **Cross-validation** — `stratified` (StratifiedKFold) or `cluster` (Tanimoto + Agglomerative cluster-held-out folds, ~100 positives + sampled negatives per fold, up to 10 folds with UMAP visual checks).
- **Hyperparameter tuning** — `'none'` (use config-default values), `'bayesian'` (scikit-optimize), or `'optuna'` (Optuna TPE on the saved CV folds, with persistent SQLite studies under `HPO/`).
- **Resilience** — per-(model, column) and per-fold `try/except`; failures are written to `training_failures.csv` instead of taking down the run. A single-class pre-flight check skips degenerate train sets cleanly. Metrics that are `None` for a given fold (e.g. `RMSE` on a classifier, `AUC-ROC` on a single-class fold) are filtered when averaging across folds.
- **CV prediction artifacts** — per-fold and mean-across-folds parquets in `CVResults/`, plus a CV hit-curve plot (per-fold + mean overlay, capped at top-500).
- **Test prediction artifacts** — per-test-file predictions in `Predictions/`, plus three plots per file:
  - `*_hit_curve.png` — model curve vs theoretical random baseline + simulated random fan.
  - `*_pvalue_curve.png` — hypergeometric `-log10(p)` vs top-n, with a `p=0.05` reference line.
  - `*_enrichment_curve.png` — `(k/n) / (K/N)` vs top-n, with a `=1` reference line.

  **How those two are computed** (let `N` = total molecules in the test set, `K` = total positives in the test set, `n` = top-n cutoff being plotted on the x-axis, `k` = positives observed within the top n):
  - **Enrichment(n) = (k/n) / (K/N)** — fold improvement over random ranking; `=1` is no enrichment.
  - **p-value(n) = `hypergeom.sf(k - 1, N, K, n)`** — probability of seeing `k` or more hits in the top `n` by chance, plotted as `-log10(p)` so larger = more significant.
- **Model selection** — top-K by either CV (`modelselection_basis: 'cv'`) or test (`'test'`) ranking columns; selected models copied into `BestModels/` and overlaid on a per-test-file plot.
- **Radar plots** — separate CV and Test radar plots for both standard metrics and Precision@K (10, 50, 100, 200, 500), saved into `RadarPlots/`.
- **Model fusion** — any subset of `['mean', 'max', 'weighted']`. Weighted fusion trains a logistic-regression meta-learner on the single CV fold with the highest mean Hit@200 across the best models (joining per-model fold predictions on `SMILES`); weights persist to `BestModels/fusion_weights.{pkl,csv,_summary.csv}`.
- **Regression models** — drop-in alongside classifiers. Regressors are trained on `regression_column_train`, ranked against `label_column_train` (the binary LABEL) for ranking metrics, and binarized via `regression_threshold` (`'median'` or a float) for threshold-based metrics. RMSE / MAE / R² are added on top.
- **Optional process-level parallelism** — `parallel_train: 'Y'` dispatches `(model, column)` combos to a `ProcessPoolExecutor`. Auto-budgeting (`parallel_workers: 'auto'` and `optuna_n_jobs: 'auto'`) splits cores 50% pool / 25% Optuna / 25% reserved, never oversubscribing. TF models always run serially (single-GPU contention). `parallel_train: 'N'` (default) keeps the original serial behavior.
- **MLflow logging** — optional, controlled inside `aircheck_pipeline.run_pipeline`.

## How to Use

### 1. Configure your settings

Edit `config.yaml`. Key blocks: data paths, `desired_columns`, `desired_models`, `cv_method`, `Nfold`, `hyperparameters_tuning`, `Fusion` / `fusion_method`, and (if running on a multi-core machine) the parallel block.

### 2. Run the pipeline

```bash
python aircheck_pipeline.py
```

### 3. Inspect the results

Outputs are written under `{run_name}/`. The files most users open first:

- `results.csv` and `results_selectedcolumns.csv` — overall metrics.
- `Predictions/*_hit_curve.png`, `*_pvalue_curve.png`, `*_enrichment_curve.png` — test-set behaviour per model.
- `CVResults/*_cv_hit_curve.png` — CV behaviour per model.
- `RadarPlots/*.png` — top-model comparisons.
- `Fusion/fusion.csv` and `Fusion/*_hit_curve.png` — fusion behaviour.
- `training_failures.csv` — only present when something failed; check it before debugging anything else.

<p align="center">
<img src="RadarChart_TopModels.png" alt="Model Metrics" width="600"/>
</p>

### 4. View MLflow logs (optional)

```bash
mlflow ui
```

Then open `http://localhost:5000`.

## Configuration Options

The pipeline behaviour is controlled by `config.yaml`. Selected blocks:

### General

- `run_name` — folder name where all run artifacts go.
- `Train` / `Test` / `Screen` / `Fusion` — `'Y'` / `'N'` flags for each phase.

### Data

- `train_data`, `test_data` — list of parquet paths.
- `desired_columns` — list of fingerprint columns (e.g. `[ECFP4, FCFP4]`).
- `label_column_train`, `label_column_test` — binary LABEL columns.
- `regression_column_train`, `regression_column_test` — continuous targets for regressor models (required if `desired_models` contains a regressor; ignored otherwise).
- `regression_threshold` — `'median'` or a float; used to binarize regressor scores for threshold-based metrics.
- `nrows_train`, `nrows_test` — `'None'` or an integer cap.
- `feature_fusion_method` — `'None'`, `'All'`, `'Pairwise'`, or any combined list.

### Balanced datasets

- `balance_flag`, `balance_ratios`.

### Models

- `desired_models` — list of model codes (see the comment block in `config.yaml` for the full list).
- `hyperparameters_tuning` — `'none'`, `'bayesian'`, or `'optuna'`.
- `hyperparameters` — dict of per-model defaults used when tuning is `'none'`.
- `optuna_n_trials`, `optuna_metric`, `optuna_K`, `optuna_n_jobs` — Optuna knobs (`optuna_n_jobs` accepts `'auto'`).

### Cross-validation

- `cv_method` — `'stratified'` or `'cluster'`.
- `Nfold` — number of folds (stratified mode only).
- `cluster_fold_train_neg_ratio` — `'None'` or an integer (per-fold negative downsampling for cluster mode).

### Conformal prediction

- `conformal_prediction`, `confromal_test_size`, `confromal_confidence_level`.

### Model selection

- `trainfile_for_modelselection`, `evaluationfile_for_modelselection` — optional filters.
- `modelselection_basis` — `'cv'` or `'test'`.
- `evaluation_column`, `crossvalidation_column` — sort priority.
- `cv_radar_threshold`, `test_radar_threshold` — probability cutoffs used to recompute radar metrics.

### Model fusion

- `Fusion` — `'Y'` / `'N'`.
- `num_top_models` — number of top models to fuse.
- `fusion_method` — any subset of `['mean', 'max', 'weighted']`.
- `fusion_weighted_C` — L2 strength of the weighted-fusion meta-learner.

### Parallel training

- `parallel_train` — `'N'` (default) or `'Y'`.
- `parallel_workers` — int or `'auto'` (`auto = max(1, cpu_count // 2)`).
- `parallel_skip_tf` — keep TF models serial regardless of pool state.
- `parallel_pin_threads` — force `OMP/MKL/OPENBLAS = 1` inside each worker to avoid thread oversubscription.

When `parallel_train: 'Y'`, `parallel_workers` and `optuna_n_jobs` together respect the budget formula:

```
budget = cpu_count - max(2, cpu_count // 8)     # ~12.5 % reserved for OS / I/O
parallel_workers (auto) = max(1, cpu_count // 2)
optuna_n_jobs    (auto) = max(1, budget // parallel_workers)
```

## Virtual Screening

When `Screen: 'Y'` is set, the pipeline:

1. Computes fingerprints for `screen_data`.
2. Applies drug-likeness filters (Lipinski / Ghose / Veber).
3. Predicts probabilities using the top models.
4. Optionally runs conformal prediction.
5. Clusters molecules by RDKit fingerprint similarity.
6. Outputs the top candidate per cluster.

Final clustered screening results are saved with the `_Clustered.csv` suffix.

---

For step-level documentation, see the docstrings inside each module (`model_utils.py`, `eval_utils.py`, `fusion_utils.py`, `hpo_utils.py`).
