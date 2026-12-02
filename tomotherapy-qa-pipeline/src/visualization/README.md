# src/visualization/

`plots.py` contains all the plotting functions of the project. Every function receives the data to plot, returns the Matplotlib figure and, if the argument `save_path` is given, saves it as a PNG.

| Function | Figure |
|---|---|
| `plot_cleaning_check` | corrected pixels of one image and its cleaned version |
| `plot_class_examples` | planned, measured and difference image of each class |
| `plot_radial_spectrum` | radial power spectrum of the difference image by class |
| `plot_feature_distributions` | density, box or violin plots of several features |
| `plot_pairplot`, `plot_correlation`, `plot_auc_heatmap` | relations between features and AUC of each feature and class |
| `plot_separability` | PCA and scatter plot of two complementary features |
| `plot_cv_comparison`, `plot_confusion_roc` | cross-validated F1, confusion matrix and ROC curves |
| `plot_gamma_map`, `plot_gamma_by_class` | gamma index of one image and gamma pass rate by class |
| `plot_gantry` | raw angle, angular velocity (derivative) and unwrapped angle |
| `plot_complexity` | computing time vs input size of the algorithms |

The plotting functions do not calculate anything: the numbers are calculated in `src/analysis/`.
