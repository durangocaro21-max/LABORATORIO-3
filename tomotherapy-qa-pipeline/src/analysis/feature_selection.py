"""Feature selection with ReliefF and mRMR, and comparison with the other measures.

``skrebate`` (ReliefF) and ``mrmr-selection`` (mRMR) are optional libraries listed in
``requirements.txt``. If they are not installed, the functions return ``None`` and show a
warning, so the rest of the pipeline still works.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def encode_labels(labels, classes):
    """Convert the class names to integer codes following the order of ``classes``.

    Parameters
    ----------
    labels : array-like
        Class name of every sample.
    classes : list of str
        Ordered class names.

    Returns
    -------
    numpy.ndarray
        Integer code (0, 1, 2, ...) of every sample.
    """
    return np.asarray(pd.Categorical(labels, categories=classes).codes)


def relieff_ranking(features, feature_cols, classes, n_neighbors=5):
    """Rank the features with ReliefF.

    ReliefF rewards the features that take similar values in the nearest neighbours of the
    same class and different values in the nearest neighbours of the other classes.

    Parameters
    ----------
    features : pandas.DataFrame
        Feature table with the column ``label``.
    feature_cols : list of str
        Features to rank.
    classes : list of str
        Ordered class names.
    n_neighbors : int
        Number of neighbours used by the algorithm.

    Returns
    -------
    list of str or None
        Features sorted from the most to the least important, or ``None`` if ``skrebate``
        is not installed.
    """
    try:
        from skrebate import ReliefF
    except ImportError:
        warnings.warn("skrebate is not installed: ReliefF ranking skipped (pip install skrebate)")
        return None
    x_std = StandardScaler().fit_transform(features[feature_cols])
    y_codes = encode_labels(features["label"], classes)
    selector = ReliefF(n_neighbors=n_neighbors, n_features_to_select=len(feature_cols))
    selector.fit(x_std, y_codes)
    return [feature_cols[i] for i in selector.top_features_]


def mrmr_selection(features, feature_cols, classes, k=6):
    """Select ``k`` features with mRMR (minimum redundancy, maximum relevance).

    Parameters
    ----------
    features : pandas.DataFrame
        Feature table with the column ``label``.
    feature_cols : list of str
        Candidate features.
    classes : list of str
        Ordered class names.
    k : int
        Number of features to select.

    Returns
    -------
    list of str or None
        Selected features in order of selection, or ``None`` if ``mrmr-selection`` is not
        installed.
    """
    try:
        from mrmr import mrmr_classif
    except ImportError:
        warnings.warn("mrmr-selection is not installed: mRMR skipped (pip install mrmr-selection)")
        return None
    x_std = pd.DataFrame(StandardScaler().fit_transform(features[feature_cols]), columns=feature_cols)
    y_codes = encode_labels(features["label"], classes)
    return list(mrmr_classif(X=x_std, y=y_codes, K=k))


def build_ranking_table(test_table, fdr_single, auc_table, relief_order=None, mrmr_selected=None):
    """Put side by side the ranks given by the different measures.

    Parameters
    ----------
    test_table : pandas.DataFrame
        Output of :func:`src.analysis.statistics.normality_based_tests`.
    fdr_single : pandas.Series
        FDR of every feature.
    auc_table : pandas.DataFrame
        Output of :func:`src.analysis.statistics.auc_one_vs_rest`.
    relief_order : list of str, optional
        Output of :func:`relieff_ranking` (``None`` if not available).
    mrmr_selected : list of str, optional
        Output of :func:`mrmr_selection` (``None`` if not available).

    Returns
    -------
    pandas.DataFrame
        One row per feature with its rank in every measure (1 = best).
    """
    ranking = pd.DataFrame(index=auc_table.index)
    ranking["test statistic"] = test_table.set_index("feature")["statistic"].rank(ascending=False)
    ranking["FDR"] = fdr_single.rank(ascending=False)
    ranking["mean AUC"] = auc_table.mean(axis=1).rank(ascending=False)
    if relief_order is not None:
        ranking["ReliefF"] = pd.Series({f: i + 1 for i, f in enumerate(relief_order)})
    if mrmr_selected is not None:
        ranking["mRMR (selected)"] = [("yes (%d)" % (mrmr_selected.index(f) + 1)) if f in mrmr_selected else "-"
                                      for f in ranking.index]
    return ranking.sort_values("FDR")
