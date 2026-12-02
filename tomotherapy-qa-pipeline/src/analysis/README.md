# src/analysis/

Feature extraction, statistics, feature selection, classification and the numerical algorithms.

| File | Main content |
|---|---|
| `features.py` | Object-oriented feature extraction: base class `ImageFeatures`, children `SpatialFeatures` and `FrequencyFeatures`, and `FeatureTable` (builds the DataFrame) |
| `statistics.py` | `normality_based_tests` (Shapiro-Wilk → ANOVA or Kruskal-Wallis), `pairwise_tests` (Bonferroni), `scatter_matrices`, `fdr_value`, `fdr_per_feature`, `fdr_by_feature_set`, `auc_one_vs_rest`, `redundant_pairs` |
| `feature_selection.py` | `relieff_ranking` and `mrmr_selection` (optional libraries) and `build_ranking_table` |
| `classification.py` | Models (logistic regression, k-NN), `holdout_evaluation`, `cross_validation_comparison`, `out_of_fold_evaluation`, `silhouette_by_set`, `pca_projection` |
| `dose_comparison.py` | `DoseMapAnalyzer`: difference, gradient and **gamma index**, each with loops and vectorized |
| `gantry.py` | `GantrySignalAnalyzer`: numerical **derivative** (angular velocity) and **integral** (total rotation) with loops and vectorized |
| `complexity.py` | `time_function` (`timeit`), `profile_function` (`cProfile`), `empirical_order`, `dft_loops` vs `dft_fft`, `run_default_benchmarks` |

The loop and vectorized versions of the same algorithm give identical results (checked in `tests/test_analysis.py`); their computing times and orders of growth are compared in `complexity.py`. The time and space complexity of every algorithm is analysed in `docs/index.md`.
