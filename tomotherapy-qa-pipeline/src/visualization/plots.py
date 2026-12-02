"""Plots of the project. Every function returns the figure and, if ``save_path`` is given, saves it as a PNG."""
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def _finish(fig, save_path):
    """Apply a tight layout and save the figure if a path is given.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to finish.
    save_path : pathlib.Path or str or None
        Destination file (``None`` = do not save).

    Returns
    -------
    matplotlib.figure.Figure
        The same figure.
    """
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
    return fig


def plot_cleaning_check(example, save_path=None):
    """Show where the corrected pixels of one image were and its cleaned version.

    Parameters
    ----------
    example : dict
        ``record_id``, ``bad_map`` and ``clean_map`` (see :class:`src.preprocessing.cleaning.CleanedData`).
    save_path : pathlib.Path or str, optional
        Destination file.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with two panels.
    """
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    ax[0].imshow(example["bad_map"], cmap="gray_r")
    ax[0].set_title(f"Record {example['record_id']}: corrected pixels ({example['bad_map'].sum()})")
    im = ax[1].imshow(example["clean_map"], cmap="jet", vmin=0, vmax=1)
    ax[1].set_title("Cleaned image")
    fig.colorbar(im, ax=ax[1], fraction=0.046)
    return _finish(fig, save_path)


def plot_class_examples(images, reference, labels, classes, save_path=None):
    """Plot one example of each class: planned image, measured image and difference.

    Parameters
    ----------
    images : numpy.ndarray
        Array of shape ``(n_images, rows, cols)``.
    reference : numpy.ndarray
        Planned reference image.
    labels : pandas.Series
        Class of each image.
    classes : list of str
        Classes to show (one row each).
    save_path : pathlib.Path or str, optional
        Destination file.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with ``len(classes)`` rows and three columns.
    """
    fig, axes = plt.subplots(len(classes), 3, figsize=(9, 2.9 * len(classes)))
    for i, c in enumerate(classes):
        k = np.where(labels.values == c)[0][0]
        axes[i, 0].imshow(reference, cmap="jet", vmin=0, vmax=1)
        axes[i, 0].set_ylabel(c)
        axes[i, 1].imshow(images[k], cmap="jet", vmin=0, vmax=1)
        im = axes[i, 2].imshow(images[k] - reference, cmap="bwr", vmin=-0.08, vmax=0.08)
        if i == 0:
            axes[i, 0].set_title("Planned")
            axes[i, 1].set_title("Measured")
            axes[i, 2].set_title("Measured - planned")
        for a in axes[i]:
            a.set_xticks([])
            a.set_yticks([])
    fig.colorbar(im, ax=axes[:, 2], fraction=0.03)
    if save_path is not None:
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
    return fig


def plot_radial_spectrum(images, reference, labels, classes, save_path=None):
    """Plot the radial profile of the power spectrum of the difference image (mean of each class).

    Parameters
    ----------
    images : numpy.ndarray
        Array of shape ``(n_images, n, n)``.
    reference : numpy.ndarray
        Planned reference image.
    labels : pandas.Series
        Class of each image.
    classes : list of str
        Classes to plot.
    save_path : pathlib.Path or str, optional
        Destination file.

    Returns
    -------
    matplotlib.figure.Figure
        Semi-logarithmic plot of power vs radial frequency.
    """
    n = reference.shape[0]
    f = np.fft.fftshift(np.fft.fftfreq(n))
    radius = np.sqrt(f[None, :] ** 2 + f[:, None] ** 2)
    bins = np.linspace(0, 0.5, 26)
    which_bin = np.digitize(radius.ravel(), bins)
    window = np.outer(np.hanning(n), np.hanning(n))

    fig, ax = plt.subplots(figsize=(8, 4))
    for c in classes:
        profiles = []
        for img in images[labels.values == c]:
            d = img - reference
            power = np.abs(np.fft.fftshift(np.fft.fft2((d - d.mean()) * window))) ** 2
            profiles.append([power.ravel()[which_bin == b].mean() for b in range(1, len(bins))])
        ax.semilogy(bins[1:], np.mean(profiles, axis=0), label=c)
    ax.set_xlabel("Radial spatial frequency (cycles/pixel)")
    ax.set_ylabel("Mean power")
    ax.set_title("Power spectrum of the difference image")
    ax.legend()
    return _finish(fig, save_path)


def plot_feature_distributions(features, cols, classes, kind="kde", save_path=None):
    """Plot the distribution of several features by class.

    Parameters
    ----------
    features : pandas.DataFrame
        Feature table with the column ``label``.
    cols : list of str
        Features to plot (up to six, in a 2 x 3 grid).
    classes : list of str
        Order of the classes.
    kind : {"kde", "box", "violin"}
        Type of plot.
    save_path : pathlib.Path or str, optional
        Destination file.

    Returns
    -------
    matplotlib.figure.Figure
        Grid of plots.
    """
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for i, (ax, feature) in enumerate(zip(axes.ravel(), cols)):
        if kind == "kde":
            sns.kdeplot(data=features, x=feature, hue="label", fill=True, alpha=0.4, linewidth=0.5,
                        hue_order=classes, common_norm=False, legend=(i == 2), ax=ax)
        elif kind == "box":
            sns.boxplot(x="label", y=feature, data=features, order=classes, ax=ax)
            ax.tick_params(axis="x", rotation=20)
        else:
            sns.violinplot(x="label", y=feature, data=features, order=classes, hue="label",
                           palette="Set2", legend=False, ax=ax)
            ax.tick_params(axis="x", rotation=20)
        ax.set_title(f"{kind} plot of {feature}")
    return _finish(fig, save_path)


def plot_pairplot(features, cols, classes, save_path=None):
    """Pairplot of some features colored by class.

    Parameters
    ----------
    features : pandas.DataFrame
        Feature table with the column ``label``.
    cols : list of str
        Features to include.
    classes : list of str
        Order of the classes.
    save_path : pathlib.Path or str, optional
        Destination file.

    Returns
    -------
    seaborn.axisgrid.PairGrid
        The pair grid.
    """
    grid = sns.pairplot(features[cols + ["label"]], hue="label", hue_order=classes,
                        palette="Set2", diag_kind="kde")
    if save_path is not None:
        grid.savefig(save_path, dpi=110)
    return grid


def plot_correlation(features, feature_cols, save_path=None):
    """Heatmap of the correlation between features.

    Parameters
    ----------
    features : pandas.DataFrame
        Feature table.
    feature_cols : list of str
        Features to include.
    save_path : pathlib.Path or str, optional
        Destination file.

    Returns
    -------
    matplotlib.figure.Figure
        Heatmap.
    """
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(features[feature_cols].corr(), cmap="coolwarm", vmin=-1, vmax=1, annot=True,
                fmt=".1f", annot_kws={"size": 7}, ax=ax)
    ax.set_title("Correlation between features")
    return _finish(fig, save_path)


def plot_auc_heatmap(auc_table, save_path=None):
    """Heatmap of the one-vs-rest AUC of every feature and class.

    Parameters
    ----------
    auc_table : pandas.DataFrame
        Output of :func:`src.analysis.statistics.auc_one_vs_rest`.
    save_path : pathlib.Path or str, optional
        Destination file.

    Returns
    -------
    matplotlib.figure.Figure
        Heatmap.
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(auc_table, annot=True, fmt=".2f", cmap="viridis", vmin=0.5, vmax=1, ax=ax)
    ax.set_title("One-vs-rest AUC of each feature (0.5 = no separation)")
    return _finish(fig, save_path)


def plot_separability(projection, features, x, y, classes, save_path=None):
    """PCA scatter plot next to a scatter plot of two selected features.

    Parameters
    ----------
    projection : pandas.DataFrame
        Output of :func:`src.analysis.classification.pca_projection`.
    features : pandas.DataFrame
        Feature table with the column ``label``.
    x, y : str
        Names of the two features of the second plot.
    classes : list of str
        Order of the classes.
    save_path : pathlib.Path or str, optional
        Destination file.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with two panels.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.scatterplot(data=projection, x="PC1", y="PC2", hue="label", hue_order=classes, palette="Set2", ax=axes[0])
    axes[0].set_title("PCA of all the features")
    sns.scatterplot(data=features, x=x, y=y, hue="label", hue_order=classes, palette="Set2", ax=axes[1])
    axes[1].set_title("Two complementary features")
    return _finish(fig, save_path)


def plot_cv_comparison(cv_table, save_path=None):
    """Bar plot of the cross-validated macro F1 by feature set and model.

    Parameters
    ----------
    cv_table : pandas.DataFrame
        Output of :func:`src.analysis.classification.cross_validation_comparison`.
    save_path : pathlib.Path or str, optional
        Destination file.

    Returns
    -------
    matplotlib.figure.Figure
        Bar plot.
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(data=cv_table, x="features", y="F1_macro_mean", hue="model", ax=ax)
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("Macro F1 (repeated CV)")
    ax.set_title("Feature domains and classifiers")
    return _finish(fig, save_path)


def plot_confusion_roc(evaluation, classes, save_path=None):
    """Confusion matrix and one-vs-rest ROC curves of the out-of-fold evaluation.

    Parameters
    ----------
    evaluation : dict
        Output of :func:`src.analysis.classification.out_of_fold_evaluation`.
    classes : list of str
        Order of the classes.
    save_path : pathlib.Path or str, optional
        Destination file.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with two panels.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(evaluation["confusion"].values, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes, ax=axes[0])
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")
    axes[0].set_title("Confusion matrix (cross-validated)")
    for c in classes:
        fpr, tpr, auc = evaluation["roc"][c]
        axes[1].plot(fpr, tpr, label=f"{c} (AUC = {auc:.2f})")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1)
    axes[1].set_xlabel("False positive rate")
    axes[1].set_ylabel("True positive rate")
    axes[1].set_title("ROC curves (one-vs-rest)")
    axes[1].legend()
    return _finish(fig, save_path)


def plot_gamma_map(analyzer, gamma, pass_rate, save_path=None):
    """Plot the dose difference and the gamma map of one image pair.

    Parameters
    ----------
    analyzer : src.analysis.dose_comparison.DoseMapAnalyzer
        Image pair.
    gamma : numpy.ndarray
        Gamma image.
    pass_rate : float
        Gamma pass rate in percent.
    save_path : pathlib.Path or str, optional
        Destination file.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with two panels.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    im0 = axes[0].imshow(analyzer.difference(), cmap="bwr", vmin=-0.08, vmax=0.08)
    axes[0].set_title(f"Dose difference ({analyzer.label})")
    fig.colorbar(im0, ax=axes[0], fraction=0.046)
    im1 = axes[1].imshow(gamma, cmap="viridis", vmin=0, vmax=2)
    axes[1].set_title(f"Gamma map (pass rate = {pass_rate:.1f}%)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)
    return _finish(fig, save_path)


def plot_gamma_by_class(gamma_table, save_path=None):
    """Box plot of the gamma pass rate of every image by class.

    Parameters
    ----------
    gamma_table : pandas.DataFrame
        Columns ``label`` and ``gamma_pass_rate``.
    save_path : pathlib.Path or str, optional
        Destination file.

    Returns
    -------
    matplotlib.figure.Figure
        Box plot.
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(data=gamma_table, x="label", y="gamma_pass_rate", hue="label", palette="Set2", ax=ax)
    ax.set_ylabel("Gamma pass rate 3%/3mm (%)")
    ax.set_title("Gamma pass rate by class")
    ax.tick_params(axis="x", rotation=15)
    return _finish(fig, save_path)


def plot_gantry(analyzer, save_path=None):
    """Plot the raw angle, the angular velocity (derivative) and the cumulative rotation.

    Parameters
    ----------
    analyzer : src.analysis.gantry.GantrySignalAnalyzer
        Gantry signal analyzer.
    save_path : pathlib.Path or str, optional
        Destination file.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with three panels.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    axes[0].plot(analyzer.t, analyzer.angle_deg, lw=0.8)
    axes[0].set(xlabel="Time (s)", ylabel="Gantry angle (deg)", title="Raw angle (wrapped)")
    axes[1].plot(analyzer.t, analyzer.angular_velocity_vectorized(), lw=0.8)
    axes[1].axhline(analyzer.nominal_speed, color="k", ls="--", lw=1, label="Nominal speed")
    axes[1].set(xlabel="Time (s)", ylabel="Angular velocity (deg/s)", title="Derivative of the angle")
    axes[1].legend()
    axes[2].plot(analyzer.t, analyzer.unwrapped_angle(), lw=0.8)
    axes[2].set(xlabel="Time (s)", ylabel="Unwrapped angle (deg)", title="Unwrapped angle")
    return _finish(fig, save_path)


def plot_complexity(timings, save_path=None):
    """Log-log plot of the computing time against the input size of every algorithm.

    Parameters
    ----------
    timings : pandas.DataFrame
        Output of :func:`src.analysis.complexity.run_default_benchmarks` (first element).
    save_path : pathlib.Path or str, optional
        Destination file.

    Returns
    -------
    matplotlib.figure.Figure
        One panel per algorithm.
    """
    algorithms = timings["algorithm"].unique()
    fig, axes = plt.subplots(1, len(algorithms), figsize=(5 * len(algorithms), 4))
    for ax, algo in zip(np.atleast_1d(axes), algorithms):
        for impl, g in timings[timings["algorithm"] == algo].groupby("implementation"):
            ax.loglog(g["size"], g["time_s"], "o-", label=impl)
        ax.set_title(algo)
        ax.set_xlabel("Input size")
        ax.set_ylabel("Time (s)")
        ax.legend()
    return _finish(fig, save_path)
