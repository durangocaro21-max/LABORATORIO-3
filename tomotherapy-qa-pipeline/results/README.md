# results/

Output of `python -m src.main`. All the results come from **synthetic data** (fixed seed) and validate the method; they are not the performance of the real ArcCHECK system.

## `tables/`

| File | Description and significance |
|---|---|
| `cleaning_log.csv`, `abs_diff_by_class_and_region.csv` | Problems found and corrected in the raw data; mean absolute difference to the plan by class and dose region (noise: uniform; output error: grows with the dose; shift: largest in the steep-gradient region) |
| `feature_means_by_class.csv` | Mean of every feature by class |
| `hypothesis_tests.csv`, `pairwise_tests.csv` | Test used (selected with Shapiro-Wilk), statistic and p-value of every feature; pairwise comparisons with Bonferroni correction |
| `fdr_per_feature.csv`, `fdr_by_feature_set.csv` | Fisher Discriminant Ratio of every feature and of the spatial, frequency and complete feature sets (the value of a set is averaged over its dimensions) |
| `auc_one_vs_rest.csv`, `redundant_feature_pairs.csv`, `feature_ranking.csv` | AUC of every feature and class (0.5 = no separation); pairs of features with \|r\| ≥ 0.95; ranks of the features according to each measure (ReliefF and mRMR columns appear if the optional libraries are installed) |
| `silhouette_by_set.csv`, `holdout_metrics.csv`, `cv_comparison.csv` | Separability and performance of the classifiers by feature set |
| `confusion_matrix.csv`, `per_class_metrics.csv`, `overall_metrics.csv` | Out-of-fold evaluation with all the features and logistic regression |
| `gamma_pass_rate_by_image.csv`, `gamma_pass_rate_by_class.csv` | Gamma index 3 %/3 mm of every image and its summary by class |
| `gantry_summary.csv` | Mean speed, total rotation and samples out of tolerance of the gantry signal |
| `complexity_timings.csv`, `complexity_orders.csv` | Computing times and empirical order of growth of the algorithms (the times depend on the computer) |

## `figures/`

`cleaning_check.png`, `class_examples.png`, `radial_spectrum.png`, `feature_kde.png`, `feature_box.png`, `feature_violin.png`, `pairplot.png`, `correlation.png`, `auc_heatmap.png`, `separability.png`, `cv_comparison.png`, `confusion_roc.png`, `gamma_example.png`, `gamma_by_class.png`, `gantry.png` and `complexity.png`.

## Main findings

* No single feature separates the four classes; complementary features do (`s_gain_dev` for the output error, spectral and edge features to distinguish noise from shift).
* Cross-validated macro F1: spatial features 0.85, frequency features 0.63 (logistic regression), all the features 0.85; out-of-fold accuracy 0.85 and macro ROC-AUC 0.97.
* The gamma pass rate separates `normal` (99.9 %) from the errors (94-97 %) but does not identify the cause.
* The explanation of every figure and table is in `notebooks/reporting/02_results_report.ipynb`.
