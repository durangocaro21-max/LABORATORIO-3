"""Statistical analysis of the features: hypothesis tests, Fisher ratio, AUC and redundancy.

The functions follow the workflow of the course: normality check (Shapiro-Wilk) to choose
between ANOVA and Kruskal-Wallis, pairwise comparisons, Fisher Discriminant Ratio with the
within-class and between-class scatter matrices, and one-vs-rest AUC of every feature.
"""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import f_oneway, kruskal, mannwhitneyu, shapiro, ttest_ind
from sklearn.metrics import roc_auc_score


def normality_based_tests(features, feature_cols, classes, alpha=0.05):
    """Compare the classes for every feature, choosing the test with the Shapiro-Wilk result.

    If all the classes of a feature are normal (p > ``alpha``) a one-way ANOVA is used,
    otherwise the non-parametric Kruskal-Wallis test is used.

    Parameters
    ----------
    features : pandas.DataFrame
        Feature table with the column ``label``.
    feature_cols : list of str
        Features to analyse.
    classes : list of str
        Names of the classes.
    alpha : float
        Significance level of the normality test.

    Returns
    -------
    pandas.DataFrame
        Columns ``feature``, ``normal in all classes``, ``test``, ``statistic`` and
        ``p_value``, sorted by decreasing statistic.
    """
    rows = []
    for col in feature_cols:
        groups = [features.loc[features["label"] == c, col] for c in classes]
        all_normal = all(shapiro(g).pvalue > alpha for g in groups)
        if all_normal:
            stat, p = f_oneway(*groups)
            test_name = "ANOVA"
        else:
            stat, p = kruskal(*groups)
            test_name = "Kruskal-Wallis"
        rows.append({"feature": col, "normal in all classes": all_normal, "test": test_name,
                     "statistic": stat, "p_value": p})
    return pd.DataFrame(rows).sort_values("statistic", ascending=False).reset_index(drop=True)


def pairwise_tests(features, cols, classes, alpha=0.05):
    """Pairwise comparison of the classes with Bonferroni correction.

    A Welch t-test is used when both groups are normal and a Mann-Whitney U test otherwise.

    Parameters
    ----------
    features : pandas.DataFrame
        Feature table with the column ``label``.
    cols : list of str
        Features to compare.
    classes : list of str
        Names of the classes.
    alpha : float
        Significance level of the normality test.

    Returns
    -------
    pandas.DataFrame
        Columns ``feature``, ``pair``, ``test`` and ``p_bonferroni``.
    """
    pairs = list(combinations(classes, 2))
    rows = []
    for col in cols:
        for a, b in pairs:
            ga = features.loc[features["label"] == a, col]
            gb = features.loc[features["label"] == b, col]
            if shapiro(ga).pvalue > alpha and shapiro(gb).pvalue > alpha:
                test_name, p = "Welch t-test", ttest_ind(ga, gb, equal_var=False).pvalue
            else:
                test_name, p = "Mann-Whitney U", mannwhitneyu(ga, gb).pvalue
            rows.append({"feature": col, "pair": f"{a} vs {b}", "test": test_name,
                         "p_bonferroni": min(p * len(pairs), 1.0)})
    return pd.DataFrame(rows)


def scatter_matrices(data, y):
    """Compute the within-class (W) and between-class (B) scatter matrices.

    Parameters
    ----------
    data : pandas.DataFrame or numpy.ndarray
        Feature matrix (rows = samples, columns = features).
    y : array-like
        Class of every sample.

    Returns
    -------
    W, B : numpy.ndarray
        Within-class and between-class scatter matrices, shape ``(n_features, n_features)``.
    """
    data = pd.DataFrame(data)
    y = np.asarray(y)
    overall_mean = data.mean()
    n_features = data.shape[1]
    W = np.zeros((n_features, n_features))
    B = np.zeros((n_features, n_features))
    for c in np.unique(y):
        group = data[y == c]
        class_mean = group.mean()
        W += np.dot((group - class_mean).T, (group - class_mean))
        B += len(group) * np.outer(class_mean - overall_mean, class_mean - overall_mean)
    return W, B


def fdr_value(data, y):
    """Fisher Discriminant Ratio ``Tr(W^-1 B) / Tr(W^-1 W)``.

    The pseudo-inverse is used because several features are almost perfectly correlated, so
    W is close to singular and its ordinary inverse would be numerically unstable.

    Parameters
    ----------
    data : pandas.DataFrame or numpy.ndarray
        Feature matrix.
    y : array-like
        Class of every sample.

    Returns
    -------
    float
        FDR (higher = better separation of the classes).
    """
    W, B = scatter_matrices(data, y)
    W_inv = np.linalg.pinv(W)
    return float(np.trace(W_inv @ B) / np.trace(W_inv @ W))


def fdr_per_feature(features, feature_cols):
    """Calculate the FDR of every feature alone (1 x 1 scatter matrices).

    Parameters
    ----------
    features : pandas.DataFrame
        Feature table with the column ``label``.
    feature_cols : list of str
        Features to analyse.

    Returns
    -------
    pandas.Series
        FDR of each feature sorted from the highest to the lowest.
    """
    y = features["label"].values
    values = {col: fdr_value(features[[col]], y) for col in feature_cols}
    return pd.Series(values).sort_values(ascending=False)


def fdr_by_feature_set(features, feature_sets, scaler):
    """Calculate the FDR of several feature sets (multivariate) with standardized features.

    Parameters
    ----------
    features : pandas.DataFrame
        Feature table with the column ``label``.
    feature_sets : dict
        Name of the set -> list of feature names.
    scaler : sklearn transformer
        Transformer with ``fit_transform`` (for example ``StandardScaler()``).

    Returns
    -------
    pandas.Series
        FDR of every set. The value is an average over the dimensions (it is divided by the
        number of features), so sets with redundant or weak features obtain lower values.
    """
    all_cols = sorted({c for cols in feature_sets.values() for c in cols})
    z = pd.DataFrame(scaler.fit_transform(features[all_cols]), columns=all_cols, index=features.index)
    y = features["label"].values
    return pd.Series({name: fdr_value(z[cols], y) for name, cols in feature_sets.items()})


def auc_one_vs_rest(features, feature_cols, classes):
    """AUC of every feature for every class in a one-vs-rest scheme.

    The value returned is ``max(AUC, 1 - AUC)``, because only the degree of separation matters
    and not its direction.

    Parameters
    ----------
    features : pandas.DataFrame
        Feature table with the column ``label``.
    feature_cols : list of str
        Features to analyse.
    classes : list of str
        Names of the classes.

    Returns
    -------
    pandas.DataFrame
        Rows = features, columns = classes, values between 0.5 (no separation) and 1.
    """
    y = features["label"].values
    table = pd.DataFrame(index=feature_cols, columns=classes, dtype=float)
    for feat in feature_cols:
        for c in classes:
            auc = roc_auc_score(np.where(y == c, 1, 0), features[feat])
            table.loc[feat, c] = max(auc, 1 - auc)
    return table


def redundant_pairs(features, feature_cols, threshold=0.95):
    """List the pairs of features with an absolute correlation above ``threshold``.

    Parameters
    ----------
    features : pandas.DataFrame
        Feature table.
    feature_cols : list of str
        Features to analyse.
    threshold : float
        Minimum absolute Pearson correlation to be considered redundant.

    Returns
    -------
    pandas.DataFrame
        Columns ``feature_a``, ``feature_b`` and ``correlation``, sorted by correlation.
    """
    corr = features[feature_cols].corr()
    rows = [{"feature_a": a, "feature_b": b, "correlation": corr.loc[a, b]}
            for a, b in combinations(feature_cols, 2) if abs(corr.loc[a, b]) >= threshold]
    out = pd.DataFrame(rows, columns=["feature_a", "feature_b", "correlation"])
    return out.reindex(out["correlation"].abs().sort_values(ascending=False).index).reset_index(drop=True)
