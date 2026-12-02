"""Separability of the classes and classification with logistic regression and k-NN."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score, roc_curve, silhouette_score)
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict,
                                     cross_val_score, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def get_models():
    """Return the classifiers used in the project (with standardized features).

    Returns
    -------
    dict
        Name -> scikit-learn pipeline (logistic regression and k-NN with k = 5).
    """
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    }


def silhouette_by_set(features, feature_sets):
    """Silhouette score of every feature set (higher = better separated groups).

    Parameters
    ----------
    features : pandas.DataFrame
        Feature table with the column ``label``.
    feature_sets : dict
        Name of the set -> list of feature names.

    Returns
    -------
    pandas.Series
        Silhouette score of every set.
    """
    y = features["label"].values
    return pd.Series({name: silhouette_score(StandardScaler().fit_transform(features[cols]), y)
                      for name, cols in feature_sets.items()})


def pca_projection(features, feature_cols, n_components=2):
    """Project the standardized features on the first principal components.

    Parameters
    ----------
    features : pandas.DataFrame
        Feature table.
    feature_cols : list of str
        Features used in the projection.
    n_components : int
        Number of components.

    Returns
    -------
    projection : pandas.DataFrame
        Columns ``PC1``, ``PC2``, ... and ``label``.
    explained : numpy.ndarray
        Explained variance ratio of every component.
    """
    x_std = StandardScaler().fit_transform(features[feature_cols])
    pca = PCA(n_components=n_components)
    proj = pca.fit_transform(x_std)
    out = pd.DataFrame(proj, columns=[f"PC{i + 1}" for i in range(n_components)], index=features.index)
    out["label"] = features["label"].values
    return out, pca.explained_variance_ratio_


def holdout_evaluation(features, feature_cols, models, test_size=0.3, seed=0):
    """Evaluate the models with a stratified hold-out split.

    Parameters
    ----------
    features : pandas.DataFrame
        Feature table with the column ``label``.
    feature_cols : list of str
        Features used by the models.
    models : dict
        Name -> scikit-learn pipeline (see :func:`get_models`).
    test_size : float
        Fraction of the images used for testing.
    seed : int
        Seed of the split.

    Returns
    -------
    pandas.DataFrame
        Accuracy, macro precision, macro recall, macro F1 and ROC-AUC of every model.
    """
    y = features["label"].values
    x_train, x_test, y_train, y_test = train_test_split(features[feature_cols], y, test_size=test_size,
                                                        stratify=y, random_state=seed)
    rows = []
    for name, model in models.items():
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, pred, average="macro", zero_division=0)
        auc = roc_auc_score(y_test, model.predict_proba(x_test), multi_class="ovr", labels=model.classes_)
        rows.append({"model": name, "accuracy": accuracy_score(y_test, pred), "precision": prec,
                     "recall": rec, "F1": f1, "ROC-AUC": auc, "n_test": len(y_test)})
    return pd.DataFrame(rows).set_index("model")


def cross_validation_comparison(features, feature_sets, models, n_splits=5, n_repeats=10, seed=0):
    """Compare feature sets and models with repeated stratified k-fold cross-validation.

    Parameters
    ----------
    features : pandas.DataFrame
        Feature table with the column ``label``.
    feature_sets : dict
        Name of the set -> list of feature names.
    models : dict
        Name -> scikit-learn pipeline.
    n_splits : int
        Number of folds.
    n_repeats : int
        Number of repetitions of the cross-validation.
    seed : int
        Random seed.

    Returns
    -------
    pandas.DataFrame
        Mean and standard deviation of the macro F1 for every feature set and model.
    """
    y = features["label"].values
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    rows = []
    for set_name, cols in feature_sets.items():
        for model_name, model in models.items():
            scores = cross_val_score(model, features[cols], y, cv=cv, scoring="f1_macro")
            rows.append({"features": set_name, "model": model_name,
                         "F1_macro_mean": scores.mean(), "F1_macro_std": scores.std()})
    return pd.DataFrame(rows)


def out_of_fold_evaluation(features, feature_cols, classes, model=None, n_splits=5, seed=0):
    """Detailed evaluation with out-of-fold predictions (each image is predicted by a model that did not see it).

    Parameters
    ----------
    features : pandas.DataFrame
        Feature table with the column ``label``.
    feature_cols : list of str
        Features used by the model.
    classes : list of str
        Ordered class names.
    model : sklearn estimator, optional
        Model to evaluate (default: logistic regression with standardized features).
    n_splits : int
        Number of folds.
    seed : int
        Random seed.

    Returns
    -------
    dict
        ``confusion`` (DataFrame), ``per_class`` (precision/recall/F1), ``accuracy``,
        ``macro_auc``, ``roc`` (class -> (fpr, tpr, auc)) and the predictions ``pred``.
    """
    if model is None:
        model = get_models()["Logistic regression"]
    y = features["label"].values
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pred = cross_val_predict(model, features[feature_cols], y, cv=skf)
    proba = cross_val_predict(model, features[feature_cols], y, cv=skf, method="predict_proba")
    proba_classes = sorted(classes)          # predict_proba columns follow the alphabetical order

    cm = confusion_matrix(y, pred, labels=classes)
    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, labels=classes, zero_division=0)
    roc = {}
    for c in classes:
        target = (y == c).astype(int)
        fpr, tpr, _ = roc_curve(target, proba[:, proba_classes.index(c)])
        roc[c] = (fpr, tpr, roc_auc_score(target, proba[:, proba_classes.index(c)]))
    return {
        "confusion": pd.DataFrame(cm, index=[f"true {c}" for c in classes],
                                  columns=[f"pred {c}" for c in classes]),
        "per_class": pd.DataFrame({"precision": prec, "recall": rec, "F1": f1}, index=classes),
        "accuracy": accuracy_score(y, pred),
        "macro_auc": roc_auc_score(y, proba, multi_class="ovr", labels=proba_classes),
        "roc": roc,
        "pred": pred,
    }
