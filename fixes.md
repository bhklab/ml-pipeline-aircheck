# Fixes: class balancing and negative-ratio comparison

Why the balanced-dataset approach in `aircheck_pipeline.py` was replaced with
per-fold negative downsampling in `run_steps.py`, and what that changes for
anyone reading older results.

---

## The old approach

`create_balanced_datasets` in [data_utils.py](data_utils.py) ran as step 2 of
`aircheck_pipeline.py`. For every ratio in `balance_ratios` it wrote a new
parquet holding all (or a capped number of) positives plus a random sample of
negatives, then **appended those files to `train_data`**. Training then looped
over the original file *and* every balanced file.

So `balance_ratios: [1, 2]` meant three training sets per fingerprint: the full
file, a 1x file and a 2x file, each producing its own models and its own rows in
`results.csv`.

## What was wrong with it

### 1. The comparison it invited was not a fair one

This is the important one; the rest are mechanical.

Each balanced file is a different set of molecules, so each got its own
cross-validation folds over its own rows. A model trained on the 1x file was
evaluated on **held-out molecules drawn from the 1x file** — a test set that is
roughly half positives. The full-file model was evaluated on a test set with the
real hit rate, often under 1% positives.

Ranking metrics are extremely sensitive to that difference. Hits@50 on a
50%-positive test set is near-meaningless next to Hits@50 on a 1%-positive one;
the first number will look far better whatever the model does. Yet both landed
in one `results.csv`, were sorted together, and the top-5 was taken off that
sort. Models trained on the most aggressively balanced file tended to win model
selection on the strength of their easier test set alone.

In short: the old setup compared *datasets*, not models, while presenting the
result as a model ranking.

### 2. No random seed

Both samples were taken with a bare `.sample(...)`, with no `random_state`:

```python
balanced_neg = negative_samples.sample(max_neg_count, replace=False)
balanced_df  = pd.concat([balanced_pos, balanced_neg]).sample(frac=1).reset_index(drop=True)
```

Every run produced a different balanced file. A run could not be reproduced, and
two runs of the "same" configuration were not the same experiment. Any
difference you saw between them could have come from the sampling alone.

### 3. The folder was deleted on every run

```python
if os.path.exists(balanced_dir):
    shutil.rmtree(balanced_dir)
```

Combined with the missing seed, this meant that re-running the pipeline silently
replaced every balanced file with different content, while models trained on the
previous contents were still on disk, still listed in `results.csv`, and still
pointing at those paths. The recorded `train_path` of an older model no longer
described the data it was trained on, and nothing warned you.

### 4. Files were written next to the source data

`main_dir = os.path.dirname(train_paths[0])` put `BalancedTrain/` beside the
training data rather than inside the run folder. Two experiments using the same
dataset wrote to the same place and overwrote each other, and the balanced files
were not part of the run they belonged to.

### 5. The saved model did not match what CV measured

Separately from the file-level work, `cluster_fold_train_neg_ratio` subsampled
negatives inside each CV fold but was **not** applied to the final full-data fit
in `train_and_save_final_model`, and was skipped entirely for regressors. The
model saved as `model.pkl` — the one used for screening — was trained on all
negatives even when every CV number reported beside it came from a downsampled
training set.

---

## What replaces it

Negative downsampling now happens **inside each fold**, on the training half
only. All molecules stay in the run folder, every variant uses the same saved
folds, and each fold's held-out half is untouched.

```yaml
train_neg_ratio: [none, 1, 2]
```

That expands to three variants for each model and column:

```
Models/train_ECFP4_rf_ECFP4/
    negfull/    all negatives
    neg1/       1 negative per positive in each fold's training half
    neg2/       2 negatives per positive
```

Each gets its own row in `cv_results.csv`, its own test row, and its own final
model.

### Why this is comparable

All three are scored on **identical held-out molecules** with the real hit rate.
The only thing that differs is what the model saw while fitting, which is the
thing being compared. A difference in Hits@50 between `neg1` and `negfull` is now
attributable to the ratio, because nothing else moved.

### What else it fixes

- **Reproducible.** Fold downsampling is seeded per fold (`42 + fold_index`), and
  the final fit uses `train_neg_seed` (default 42). The same config produces the
  same models.
- **Nothing is overwritten.** Variants are separate folders, and a variant whose
  recipe is already trained is skipped rather than silently rebuilt. No step
  deletes a dataset.
- **The ratio is part of the variant's identity.** It is recorded in
  `recipe.json`, so two ratios can never collapse into one folder, and the ratio
  that produced a row is visible in the results table.
- **The saved model matches the CV numbers.** The same ratio is applied to the
  final full-data fit, over the union of the folds, and the sampled row positions
  are written to `final_fit_rows.npy` in the variant folder so you can see
  exactly which molecules trained the model you screen with. Regressors are no
  longer skipped.

### What you give up

File-level balanced datasets are no longer produced, so there is no smaller
parquet to hand to another tool or to load quickly for an ad-hoc experiment. If
that is needed, write it once as a deliberate dataset-preparation step, point
`train_data` at it **and change `run_name`** — a balanced file holds different
molecules, so the folds saved for the full dataset cannot index it. The fold
guard in [folds_utils.py](folds_utils.py) refuses that mismatch rather than
re-indexing silently.

---

## Reading older results

Results produced by `aircheck_pipeline.py` with `balance_flag: true` mix models
trained and evaluated on different molecule sets in one table. Rows from
balanced files are not comparable with rows from the full file, and the ranking
across them is not meaningful. Re-run those comparisons with `train_neg_ratio`
under a single run folder before drawing conclusions from them.

`balance_flag` / `balance_ratios` still work in `aircheck_pipeline.py`, unchanged.
They are not read by `run_steps.py`.

One change does reach `aircheck_pipeline.py`, because the fix lives in the shared
`cross_validate_and_save_models`: a configured `cluster_fold_train_neg_ratio` is
now honoured for regressors instead of being silently ignored. If you re-run an
old regressor configuration that set a ratio, its CV folds will now actually be
downsampled, and the numbers will differ from the earlier run. That earlier run
was not doing what its config said.
