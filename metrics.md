# Metrics

Every metric the pipeline writes to `cv_results.csv` and `test_results.csv`. The same metrics are
computed on both sides and differ only in prefix: `CV_` for the cross-validation folds, `Test_` for
a test file. CV columns also carry a `_std` twin (the spread across folds), not listed here.

`K` in a column name is a literal number, resolved from `area_hits_K` in the config: with
`area_hits_K: 500` the column is `AreaHitsAt500`. Write `AreaHitsAtK` in `evaluation_column` or
`crossvalidation_column` and `validate_config` substitutes it, so changing `area_hits_K` does not
mean editing those lists. The `@k` ladder (50, 100, 200, 500) is fixed in `HIT_KS` in
`eval_utils.py`.

**Which of these decide model selection:** only the ones listed in `evaluation_column` /
`crossvalidation_column`. `steps_select` sorts **lexicographically** by that list -- the first
column decides, the second breaks ties, and so on. That matters because the `@k` hit counts are
integers and tie readily, while the area and curve metrics are continuous and effectively never do.
Lead with an integer metric and the later entries do real work; lead with a continuous one and they
are almost never consulted.

---

## At a glance

| Group | Metrics |
|---|---|
| **Hits@K** | HitsAt50, HitsAt100, HitsAt200, HitsAt500, HitsAt500_CI_low, HitsAt500_CI_high, TiedAt500 |
| **Chemotype diversity** | ClustersAt{50,100,200,500}, ClusterFracAt{50,100,200,500}, ClusterAlgorithm |
| **Precision@K** | PrecisionAt{50,100,200,500}, norm_prec_{50,100,200,500} |
| **Enrichment@K** | EnrichmentAt{50,100,200,500} |
| **Ranking curve** | AreaHitsAtK, AreaHitsAtK_norm, LogWeightedHitsAtK, NDCG_at_K, BEDROC_alpha20, AUC-ROC, AUC-PR |
| **Plate / volume** | PlatePPV, DivPlatePPV, ActiveRate, TotalHits |
| **Threshold** | Precision, Recall, F1Score, Accuracy, balanced_accuracy, MCC, Cohen Kappa |
| **Regression** (nan for classifiers) | MAE, RMSE, R2, n_folds |

---

## Hits in the top K

| Column | What it is |
|---|---|
| `HitsAt50` `HitsAt100` `HitsAt200` `HitsAt500` | Actives among the k highest-scored molecules. Purely a ranking metric: it reads the scores, never the 0.5 threshold. `nan` if the split holds fewer than k rows. |
| `HitsAt500_CI_low` `HitsAt500_CI_high` | Confidence interval around `HitsAt500`. |
| `TiedAt500` | How many molecules share the score sitting exactly on the top-500 boundary. 1 means a clean break. A large value means `HitsAt500` is mostly tie-breaking policy rather than model signal -- read the whole-ranking metrics instead. |

## Chemotype diversity

How many distinct chemical families the top hits span, rather than how many hits there are. Written
only when `cluster_metrics: 'Y'`, and read from the JSONs the `cluster-folds` / `cluster-test` steps
build. A missing or stale file leaves these `nan` and never fails a run.

| Column | What it is |
|---|---|
| `ClustersAt50` `ClustersAt100` `ClustersAt200` `ClustersAt500` | Number of distinct active clusters represented in the top k. With seriesfinder a molecule can belong to several series, so this becomes the minimum set cover: the fewest series accounting for every hit. |
| `ClusterFracAt50` `ClusterFracAt100` `ClusterFracAt200` `ClusterFracAt500` | `ClustersAt{k}` divided by the number of clusters the split's actives form. **Prefer this to the raw count for ranking**: splits differ in how many families are available to find, so the count is not comparable between folds or test files. |
| `ClusterAlgorithm` | Which clustering produced the labels (a label, not a score). |

## Precision in the top K

| Column | What it is |
|---|---|
| `PrecisionAt50` `PrecisionAt100` `PrecisionAt200` `PrecisionAt500` | `hits@k / k`. Same information as `HitsAt{k}` at a fixed k, on a 0-1 scale. |
| `norm_prec_50` `norm_prec_100` `norm_prec_200` `norm_prec_500` | Precision@k averaged over groups of k actives against all inactives, so the value does not depend on how many actives the split happens to hold. |

## Enrichment

| Column | What it is |
|---|---|
| `EnrichmentAt50` `EnrichmentAt100` `EnrichmentAt200` `EnrichmentAt500` | `(hits@k / k) / (actives / rows)` -- how many times richer in actives the top k is than the split overall. 1.0 is random. **The metric to compare ACROSS splits**: cluster-held-out folds routinely differ two- or threefold in active rate, so the same `HitsAt500` means different things on different folds; enrichment divides that rate out. |

## Whole-ranking and area metrics

| Column | What it is |
|---|---|
| `AreaHitsAtK` | `Σ hits@k for k = 1..K`. Earlier hits count at every rank from theirs to K, so finding actives early is rewarded, and total volume still matters. Raw count. |
| `AreaHitsAtK_norm` | The same divided by a perfect ranker's value, in 0-1. The ideal uses **all** actives in the split, not only those inside the top K, so a model that finds few actives cannot normalise its way to 1.0. |
| `LogWeightedHitsAtK` | `Σ hits@k / log2(k+1)` -- like the area but with early ranks discounted more steeply. Raw value. |
| `NDCG_at_K` | Normalised discounted cumulative gain over the top K. |
| `BEDROC_alpha20` | How far forward the actives sit across the **whole** ranking, in 0-1, with `alpha=20` putting roughly 80% of the weight on the first 5%. Note random is **not** 0.5 -- its expected value falls with the active rate (about 0.06 at 1% actives) -- so compare models on one split, never the number against a half. |
| `AUC-ROC` `AUC-PR` | Standard areas under the ROC and precision-recall curves. On a screen with a very low active rate, AUC-PR is the more informative of the two. |

## Plate and volume

| Column | What it is |
|---|---|
| `PlatePPV` `DivPlatePPV` | Plate-level positive predictive value, and its diversity-aware form. |
| `TotalHits` | Actives among the molecules predicted positive at the 0.5 **threshold** -- not a ranking metric. |
| `ActiveRate` | Share of actives in the split. Context for every metric above, not a score. |

## Threshold classification

All of these apply the 0.5 probability cut, so they describe a decision rather than a ranking.

| Column | What it is |
|---|---|
| `Precision` `Recall` `F1Score` | The usual trio at the 0.5 cut. |
| `Accuracy` `balanced_accuracy` | Fraction correct, raw and class-balanced. |
| `MCC` `Cohen Kappa` | Correlation-style agreement measures. |

**A warning worth reading before ranking on any of these.** A model whose probabilities never cross
0.5 -- normal for a calibrated model on a screen with a fraction of a percent actives -- scores
exactly 0.0 on `Precision`, `Recall`, `F1Score` and `TotalHits` while still ranking actives well. An
observed example: a random forest on this data returned `Test_HitsAt500 = 17` with
`Test_Precision = 0.0` and `Test_Accuracy = 0.9966`, the accuracy being nothing but the inactive base
rate. Put one of these first in a selection list and a model that predicts nothing ranks level with
one that works. Keep them for reporting; keep them out of the ranking.

## Regression

`nan` for classifiers. Populated only when a regression column is configured.

| Column | What it is |
|---|---|
| `MAE` `RMSE` `R2` | Mean absolute error, root mean squared error, coefficient of determination. |
| `n_folds` `MAE_n_folds` `RMSE_n_folds` `R2_n_folds` | How many folds contributed (CV only). |

---

## Choosing a selection list

For a DEL screen the question is usually "how many different series does the top of the list cover",
which argues for pairing each hit count with its diversity twin and leaving the threshold metrics
out:

```yaml
crossvalidation_column: [
  CV_HitsAt100, CV_ClusterFracAt100,
  CV_HitsAt50,  CV_ClusterFracAt50,
  CV_HitsAt200, CV_ClusterFracAt200,
  CV_HitsAt500, CV_ClusterFracAt500,
  CV_BEDROC_alpha20, CV_NDCG_at_K, CV_LogWeightedHitsAtK,
  CV_AreaHitsAtK_norm, CV_AreaHitsAtK,
  CV_EnrichmentAt100, CV_norm_prec_100,
]
```

Comparing results across different splits or test files is the one case to lead with
`EnrichmentAt{k}` instead, since hit counts are not comparable when the active rate differs.
