"""Command-line entry point of the pipeline.

Usage (from the root folder of the project)::

    python -m src.main                      # all the stages
    python -m src.main --stage generate     # only create the synthetic raw data
    python -m src.main --stage preprocess   # raw data -> data/processed
    python -m src.main --stage analyze      # features, statistics, classification, figures
    python -m src.main --skip-benchmarks    # skip the computing-time benchmarks (faster)

Stages: ``generate`` (synthetic raw data), ``preprocess`` (cleaning), ``analyze`` (analysis and
visualization, it needs the processed data) and ``all`` (the three stages in order).
"""
import argparse
import warnings

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")   # figures are saved to files, no window is opened

from src import config
from src.analysis import classification as clf
from src.analysis import complexity, feature_selection, statistics
from src.analysis.dose_comparison import DoseMapAnalyzer
from src.analysis.features import FeatureTable, split_feature_columns
from src.analysis.gantry import GantrySignalAnalyzer
from src.preprocessing import cleaning, synthetic_data
from src.preprocessing.signal_preparation import load_gantry_signal
from src.visualization import plots

from sklearn.preprocessing import StandardScaler


def run_generate(regenerate=False):
    """Create the synthetic raw data if it does not exist (or if ``regenerate`` is True).

    Parameters
    ----------
    regenerate : bool
        Overwrite the existing raw files.

    Returns
    -------
    None
    """
    needed = [config.DATA_RAW / f for f in (config.RAW_IMAGES_FILE, config.RAW_METADATA_FILE,
                                            config.RAW_REFERENCE_FILE, config.RAW_GANTRY_FILE)]
    if regenerate or not all(p.exists() for p in needed):
        paths = synthetic_data.save_raw_dataset()
        print("Raw data written:", ", ".join(p.name for p in paths.values()))
    else:
        print("Raw data already exists (use --regenerate to create it again).")


def run_preprocessing():
    """Clean the raw images and save the result in ``data/processed``.

    Returns
    -------
    src.preprocessing.cleaning.CleanedData
        Cleaned images, reference, labels and log.
    """
    cleaned = cleaning.run_cleaning_pipeline()
    cleaning.save_cleaned_data(cleaned)
    config.RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    cleaned.region_table.to_csv(config.RESULTS_TABLES / "abs_diff_by_class_and_region.csv")
    flat_log = pd.json_normalize(cleaned.log, sep="_").T.rename(columns={0: "value"})
    flat_log.to_csv(config.RESULTS_TABLES / "cleaning_log.csv")
    print("Cleaning log:", cleaned.log)
    return cleaned


def load_processed():
    """Load the cleaned data saved by :func:`run_preprocessing`.

    Returns
    -------
    src.preprocessing.cleaning.CleanedData
        Cleaned data (``region_table`` and ``log`` are read from the results tables if they exist).
    """
    images = np.load(config.DATA_PROCESSED / config.PROCESSED_IMAGES_FILE)
    reference = np.load(config.DATA_PROCESSED / "reference_roi.npy")
    labels = pd.read_csv(config.DATA_PROCESSED / config.PROCESSED_LABELS_FILE, index_col=0)["label"]
    region_path = config.RESULTS_TABLES / "abs_diff_by_class_and_region.csv"
    region_table = pd.read_csv(region_path, index_col=0) if region_path.exists() else pd.DataFrame()
    return cleaning.CleanedData(images, reference, labels, region_table, {}, {})


def _save(table, name):
    """Save a table in ``results/tables`` and return it.

    Parameters
    ----------
    table : pandas.DataFrame or pandas.Series
        Table to save.
    name : str
        File name.

    Returns
    -------
    pandas.DataFrame or pandas.Series
        The same table.
    """
    config.RESULTS_TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.RESULTS_TABLES / name)
    return table


def run_analysis(cleaned, skip_benchmarks=False):
    """Run the feature extraction, statistics, feature selection, classification and algorithms.

    Parameters
    ----------
    cleaned : src.preprocessing.cleaning.CleanedData
        Cleaned images, reference and labels.
    skip_benchmarks : bool
        Do not run the computing-time benchmarks.

    Returns
    -------
    dict
        All the intermediate results (used by :func:`run_visualization`).
    """
    classes = config.CLASSES
    res = {"classes": classes}

    # ---- features ----
    features = FeatureTable(cleaned.images, cleaned.reference, cleaned.labels).build()
    feature_cols, spatial_cols, frequency_cols = split_feature_columns(features)
    feature_sets = {"spatial": spatial_cols, "frequency": frequency_cols, "all": feature_cols}
    features.to_csv(config.DATA_PROCESSED / config.PROCESSED_FEATURES_FILE)
    _save(features.groupby("label")[feature_cols].mean().T.round(5), "feature_means_by_class.csv")
    res.update(features=features, feature_cols=feature_cols, feature_sets=feature_sets)

    # ---- statistics ----
    res["test_table"] = _save(statistics.normality_based_tests(features, feature_cols, classes), "hypothesis_tests.csv")
    pair_cols = ["s_gain_dev", "s_rms", "s_edge_corr", "f_high"]
    res["pairwise"] = _save(statistics.pairwise_tests(features, pair_cols, classes), "pairwise_tests.csv")
    res["fdr_single"] = _save(statistics.fdr_per_feature(features, feature_cols).rename("FDR"), "fdr_per_feature.csv")
    res["fdr_sets"] = _save(statistics.fdr_by_feature_set(features, feature_sets, StandardScaler()).rename("FDR"), "fdr_by_feature_set.csv")
    res["auc_table"] = _save(statistics.auc_one_vs_rest(features, feature_cols, classes), "auc_one_vs_rest.csv")
    res["redundant"] = _save(statistics.redundant_pairs(features, feature_cols), "redundant_feature_pairs.csv")

    # ---- feature selection (optional libraries) ----
    res["relief_order"] = feature_selection.relieff_ranking(features, feature_cols, classes)
    res["mrmr_selected"] = feature_selection.mrmr_selection(features, feature_cols, classes)
    res["ranking"] = _save(feature_selection.build_ranking_table(
        res["test_table"], res["fdr_single"], res["auc_table"], res["relief_order"], res["mrmr_selected"]),
        "feature_ranking.csv")

    # ---- separability and classification ----
    models = clf.get_models()
    res["silhouette"] = _save(clf.silhouette_by_set(features, feature_sets).rename("silhouette"), "silhouette_by_set.csv")
    res["projection"], res["explained"] = clf.pca_projection(features, feature_cols)
    res["holdout"] = _save(clf.holdout_evaluation(features, feature_cols, models), "holdout_metrics.csv")
    res["cv_table"] = _save(clf.cross_validation_comparison(features, feature_sets, models), "cv_comparison.csv")
    evaluation = clf.out_of_fold_evaluation(features, feature_cols, classes)
    res["evaluation"] = evaluation
    _save(evaluation["confusion"], "confusion_matrix.csv")
    _save(evaluation["per_class"], "per_class_metrics.csv")
    _save(pd.Series({"accuracy": evaluation["accuracy"], "macro_roc_auc": evaluation["macro_auc"]}, name="value"),
          "overall_metrics.csv")

    # ---- Lab 1 algorithms: gamma index of every image and gantry kinematics ----
    pixel_mm = 2 * config.FOV_CM * 10 / config.IMAGE_SIZE
    gamma_rows = []
    for rec_id, img, label in zip(cleaned.labels.index, cleaned.images, cleaned.labels.values):
        _, pass_rate = DoseMapAnalyzer(cleaned.reference, img, pixel_mm=pixel_mm).gamma_index_vectorized()
        gamma_rows.append({"record_id": rec_id, "label": label, "gamma_pass_rate": pass_rate})
    gamma_table = pd.DataFrame(gamma_rows)
    res["gamma_table"] = _save(gamma_table, "gamma_pass_rate_by_image.csv")
    _save(gamma_table.groupby("label")["gamma_pass_rate"].agg(["mean", "std", "min"]).round(2).loc[classes],
          "gamma_pass_rate_by_class.csv")
    example = DoseMapAnalyzer(cleaned.reference, cleaned.images[np.where(cleaned.labels.values == "shift_error")[0][0]],
                              pixel_mm=pixel_mm, label="shift_error")
    res["gamma_example"] = (example,) + example.gamma_index_vectorized()

    signal = load_gantry_signal()
    gantry = GantrySignalAnalyzer(signal["time_s"], signal["gantry_angle_deg"], nominal_speed=12.0)
    res["gantry"] = gantry
    _save(pd.Series(gantry.summary(expected_rotation=3 * 360), name="value"), "gantry_summary.csv")

    # ---- complexity ----
    if not skip_benchmarks:
        timings, orders = complexity.run_default_benchmarks()
        res["timings"] = _save(timings, "complexity_timings.csv")
        res["orders"] = _save(orders, "complexity_orders.csv")
    return res


def run_visualization(cleaned, res, example=None):
    """Create and save all the figures in ``results/figures``.

    Parameters
    ----------
    cleaned : src.preprocessing.cleaning.CleanedData
        Cleaned images, reference and labels.
    res : dict
        Output of :func:`run_analysis`.
    example : dict, optional
        Corrected-pixel example (only available right after the preprocessing stage).

    Returns
    -------
    None
    """
    out = config.RESULTS_FIGURES
    out.mkdir(parents=True, exist_ok=True)
    classes, features = res["classes"], res["features"]
    show_cols = ["s_gain_dev", "s_rms", "s_edge", "s_edge_corr", "f_high", "f_entropy"]

    if example:
        plots.plot_cleaning_check(example, out / "cleaning_check.png")
    plots.plot_class_examples(cleaned.images, cleaned.reference, cleaned.labels, classes, out / "class_examples.png")
    plots.plot_radial_spectrum(cleaned.images, cleaned.reference, cleaned.labels, classes, out / "radial_spectrum.png")
    for kind in ("kde", "box", "violin"):
        plots.plot_feature_distributions(features, show_cols, classes, kind, out / f"feature_{kind}.png")
    plots.plot_pairplot(features, ["s_gain_dev", "s_rms", "s_edge_corr", "f_high"], classes, out / "pairplot.png")
    plots.plot_correlation(features, res["feature_cols"], out / "correlation.png")
    plots.plot_auc_heatmap(res["auc_table"], out / "auc_heatmap.png")
    plots.plot_separability(res["projection"], features, "s_gain_dev", "f_high", classes, out / "separability.png")
    plots.plot_cv_comparison(res["cv_table"], out / "cv_comparison.png")
    plots.plot_confusion_roc(res["evaluation"], classes, out / "confusion_roc.png")
    analyzer, gamma, pass_rate = res["gamma_example"]
    plots.plot_gamma_map(analyzer, gamma, pass_rate, out / "gamma_example.png")
    plots.plot_gamma_by_class(res["gamma_table"], out / "gamma_by_class.png")
    plots.plot_gantry(res["gantry"], out / "gantry.png")
    if "timings" in res:
        plots.plot_complexity(res["timings"], out / "complexity.png")
    import matplotlib.pyplot as plt
    plt.close("all")
    print("Figures saved in", out)


def print_summary(res):
    """Print the main results of the analysis.

    Parameters
    ----------
    res : dict
        Output of :func:`run_analysis`.

    Returns
    -------
    None
    """
    ev = res["evaluation"]
    print("\n=== Summary ===")
    print("Best features by FDR:", ", ".join(res["fdr_single"].index[:3]))
    print("Cross-validated macro F1 (best):\n", res["cv_table"].sort_values("F1_macro_mean", ascending=False).head(3).round(3).to_string(index=False))
    print(f"Out-of-fold accuracy = {ev['accuracy']:.3f}, macro ROC-AUC = {ev['macro_auc']:.3f}")


def main(argv=None):
    """Parse the command line and run the selected stages.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments (default: ``sys.argv``).

    Returns
    -------
    None
    """
    parser = argparse.ArgumentParser(description="TomoTherapy dose-image QA pipeline")
    parser.add_argument("--stage", choices=["generate", "preprocess", "analyze", "all"], default="all")
    parser.add_argument("--regenerate", action="store_true", help="create the raw data again")
    parser.add_argument("--skip-benchmarks", action="store_true", help="skip the computing-time benchmarks")
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore", category=UserWarning)

    example = None
    if args.stage in ("generate", "all"):
        run_generate(args.regenerate)
    cleaned = None
    if args.stage in ("preprocess", "all"):
        cleaned = run_preprocessing()
        example = cleaned.example
    if args.stage in ("analyze", "all"):
        cleaned = cleaned or load_processed()
        res = run_analysis(cleaned, args.skip_benchmarks)
        run_visualization(cleaned, res, example)
        print_summary(res)


if __name__ == "__main__":
    main()
