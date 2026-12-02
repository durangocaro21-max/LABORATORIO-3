# Documentation of the TomoTherapy QA pipeline

This document explains how the project is organized, how the data flow through the modules, the design decisions, and the computational complexity of the implemented algorithms. The usage instructions are in the `README.md` of the root folder, and every function has its own docstring.

## 1. Purpose

Detect and characterize three dosimetric error mechanisms (increased noise, positioning shift and output error) from dose images of helical TomoTherapy QA. The project uses **synthetic data** because the real ArcCHECK measurements of the thesis are not available yet.

## 2. Data flow

```
 generate                preprocess                         analyze
 ---------               ----------                         -------
 synthetic_data.py  -->  cleaning.py (Pandas)  -->  features.py  -->  statistics.py
 (data/raw/*.csv)        (data/processed/*)         (13 features)     feature_selection.py
                                                                      classification.py
 gantry signal      -->  signal_preparation.py  -->  gantry.py        dose_comparison.py
                                                                      complexity.py
                                                          |
                                                          v
                                          results/tables/*.csv   results/figures/*.png
                                                          |
                                                          v
                                       notebooks/reporting/02_results_report.ipynb
```

`src/main.py` runs the stages in this order; each stage can also be run alone (`--stage generate | preprocess | analyze`).

## 3. Modules

### 3.1 `src/preprocessing`

| Function / class | Purpose |
|---|---|
| `synthetic_data.save_raw_dataset` | Generate and save the raw CSV files (images, metadata, reference and gantry signal) |
| `cleaning.run_cleaning_pipeline` | Complete cleaning: duplicates → scale → labels → long format → impossible values → hot pixels → interpolation → merge → ROI → difference variables → 3D array |
| `cleaning.flag_hot_pixels` | Rolling median (5 pixels) per image row; threshold larger than the noise so the noise is preserved |
| `signal_preparation.unwrap_angle` | Remove the 360 → 0 jumps of the gantry angle |

### 3.2 `src/analysis`

| Function / class | Purpose |
|---|---|
| `features.SpatialFeatures`, `features.FrequencyFeatures` | 8 spatial and 5 frequency features of the difference image (inherit from `ImageFeatures`) |
| `features.FeatureTable` | Applies the extractors to all the images |
| `statistics.normality_based_tests` | Shapiro-Wilk per class → ANOVA (all normal) or Kruskal-Wallis |
| `statistics.fdr_value` | Fisher Discriminant Ratio `Tr(W⁻¹B) / Tr(W⁻¹W)` (pseudo-inverse) |
| `statistics.auc_one_vs_rest` | AUC of every feature and class, `max(AUC, 1 − AUC)` |
| `feature_selection.relieff_ranking`, `mrmr_selection` | ReliefF and mRMR (optional libraries) |
| `classification.cross_validation_comparison` | Repeated stratified 5-fold cross-validation of the models and feature sets |
| `dose_comparison.DoseMapAnalyzer` | Difference, gradient and gamma index (loops and vectorized) |
| `gantry.GantrySignalAnalyzer` | Angular velocity (derivative) and total rotation (integral), loops and vectorized |
| `complexity.run_default_benchmarks` | Timings and empirical order of growth of the algorithms |

### 3.3 `src/visualization`

`plots.py`: one function per figure; they return the figure and optionally save it in `results/figures/`.

## 4. Design decisions

* **Structure.** The suggested template was followed. Additions: `src/config.py` (constants in one place instead of "magic numbers"), `src/main.py` (one entry point for the whole pipeline), `examples/` (the example code requested in the assignment) and, inside `analysis/`, the files `dose_comparison.py`, `gantry.py` and `complexity.py`, which contain the numerical algorithms of Lab 1 and the complexity tools of the course.
* **Pure functions in the cleaning.** Every step receives a table and returns a new one, so it can be tested and explained alone.
* **Noise is not an outlier.** The hot-pixel threshold (0.25) is much larger than the noise of the images; otherwise the `noise_error` class would be erased by the cleaning.
* **Pseudo-inverse in the Fisher ratio.** Several features are almost perfectly correlated, so the within-class matrix is nearly singular and `numpy.linalg.pinv` is used instead of the ordinary inverse.
* **Two implementations of the numerical algorithms.** The loop version is easy to read and to check; the vectorized one is fast. Both are tested to give identical results.
* **Optional libraries.** `skrebate` and `mrmr-selection` are imported inside the functions; if they are missing the pipeline continues without them.
* **Reproducibility.** Fixed seed (`config.RANDOM_SEED = 21`) and relative paths (`pathlib`), so the same results are obtained on any computer.
* **Notebooks only explain.** The code lives in `src/`; the notebooks read the results and interpret them.

## 5. Computational complexity

Notation: `n` = number of images, `P` = pixels per image, `N` = total number of pixels (`n·P`), `F` = number of features, `K` = number of classes, `w` = half size of the gamma search window.

| Algorithm | Time | Space | Comment |
|---|---|---|---|
| Duplicates, scale, labels, wide → long | `O(N)` | `O(N)` | The long table has one row per pixel |
| Hot-pixel detection (rolling median, window 5) | `O(N)` | `O(N)` | The window is a constant |
| Linear interpolation of missing pixels | `O(N)` | `O(N)` | `groupby` + `transform` |
| Features of one image | `O(P log P)` | `O(P)` | The 2D FFT dominates; the spatial features are `O(P)` |
| `FeatureTable.build` | `O(n · P log P)` | `O(n · F)` | One loop over the images |
| Shapiro-Wilk + Kruskal-Wallis / ANOVA | `O(F · n log n)` | `O(n)` | Per feature |
| Scatter matrices and FDR | `O(n·F² + F³)` | `O(F²)` | The `F³` term is the (pseudo-)inverse |
| AUC one-vs-rest | `O(F · K · n log n)` | `O(n)` | Sorting of the scores |
| ReliefF | `O(n² · F)` | `O(n · F)` | Nearest neighbours of every image |
| mRMR | `O(k · F · n)` | `O(F²)` | `k` selected features, relevance and redundancy |
| k-NN prediction | `O(n_train · F)` per image | `O(n_train · F)` | Distance to all the training images |
| Logistic regression (training) | `O(iterations · n · F)` | `O(F)` | Iterative optimizer |
| Cross-validation | `repeats × folds ×` cost of the model | | 5 folds × 10 repetitions |
| Gamma index with loops | `O(P · w²)` | `O(P)` | Three nested levels of loops (rows, columns and window) |
| Gamma index vectorized | `O(P · w²)` | `O(P)` | Same number of operations, but executed by NumPy; only the `(2w+1)²` offsets are looped in Python |
| Gradient (loops / vectorized) | `O(P)` | `O(P)` | |
| Gantry angle: unwrapping, derivative, integral | `O(n_samples)` | `O(n_samples)` | Central differences and trapezoidal rule |
| DFT with nested loops | `O(N²)` | `O(N)` | Conventional formula |
| FFT (divide and conquer) | `O(N log N)` | `O(N)` | Used in the spectral features |

### Empirical check

`complexity.run_default_benchmarks` measures the computing time for several input sizes and estimates the order of growth `k` of `time ≈ size^k` from the slope of the log-log plot (`complexity.empirical_order`). With the default sizes it gives approximately:

| Algorithm | Implementation | Estimated order |
|---|---|---|
| DFT | nested loops | about 2 (theory: 2) |
| DFT | FFT | about 0.3-0.4 (theory: slightly above 1; see the comment below) |
| Gamma index (image side) | loops | about 2 (the number of pixels grows with the square of the side, so it is linear in pixels) |
| Gamma index (image side) | vectorized | about 0.6 |
| Gantry derivative + integral | loops | about 1 (theory: 1) |
| Gantry derivative + integral | vectorized | about 1 |

How to read these values:

* The times depend on the computer; the order of growth and the ratio between implementations are what matters.
* For the FFT and the vectorized gamma index the sizes used are small, and the fixed overhead of the function call dominates, so the slope is lower than the theoretical one. Larger sizes would approach the theoretical order.
* In the gantry analysis the angle unwrapping is a Python loop shared by both versions, so the vectorized version has the same order as the loop version (it is only faster by a constant factor).
* In the demonstration (`examples/algorithms_demo.ipynb`) the vectorized gamma index is about 50 times faster than the loops for the 52 × 52 images, and the FFT is several orders of magnitude faster than the DFT with loops for 512 samples.

## 6. Tests

`tests/test_analysis.py` (23 tests): see `tests/README.md`. Run them with `python -m pytest tests`.

## 7. Limitations and next steps

* The data are synthetic and the errors were designed by me; the real performance of ArcCHECK can only be known with real measurements.
* The feature list is a first proposal; other descriptors (for example wavelet-based) could be evaluated with the advisor.
* The tolerance levels for each error type have to be defined with the real data and the institutional protocol.
