"""Fixed tabular baselines with training-fold preprocessing."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .features import feature_columns


def signed_log(values):
    return np.sign(values) * np.log1p(np.abs(values))


def transform_groups(columns):
    """Preprocessing route per feature: one-hot category, unscaled log-risk, or signed log1p."""
    categorical = [c for c in columns if c == "latest__c_object_type"]
    numeric = [c for c in columns if c not in categorical]
    plain = [c for c in numeric if "__risk" in c]
    logged = [c for c in numeric if c not in plain]
    return {"categorical": categorical, "plain": plain, "logged": logged}


def make_model(family, information, balanced=False, columns=None, params=None):
    """Build a fold-fitted pipeline.

    balanced: reweight classes inversely to training-fold frequency (weighted loss / impurity).
    columns: explicit feature allowlist overriding the information set (used for ablations).
    params: estimator hyperparameters overriding the fixed defaults (used for nested selection).
    """
    groups = transform_groups(list(columns) if columns is not None else feature_columns(information))
    categorical, plain, logged = groups["categorical"], groups["plain"], groups["logged"]
    blocks = []
    for name, fields, transform in [("plain", plain, False), ("logged", logged, True)]:
        if not fields:
            continue
        steps = []
        if transform:
            steps.append(("log", FunctionTransformer(signed_log, feature_names_out="one-to-one")))
        steps.append(("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)))
        if family == "logistic":
            steps.append(("scale", StandardScaler()))
        blocks.append((name, Pipeline(steps), fields))
    if categorical:
        blocks.append(("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical))
    weight = "balanced" if balanced else None
    params = dict(params or {})
    if family == "logistic":
        settings = {"C": 1, "max_iter": 3000, "random_state": 42, **params}
        estimator = LogisticRegression(class_weight=weight, **settings)
    elif family == "random_forest":
        settings = {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 10, "n_jobs": 2, "random_state": 42, **params}
        estimator = RandomForestClassifier(class_weight=weight, **settings)
    elif family == "hgb":
        settings = {"max_iter": 150, "learning_rate": .05, "max_leaf_nodes": 15, "l2_regularization": 1,
                    "early_stopping": False, "random_state": 42, **params}
        estimator = HistGradientBoostingClassifier(class_weight=weight, **settings)
    else:
        raise ValueError(f"Unknown model family: {family}")
    return Pipeline([("features", ColumnTransformer(blocks, remainder="drop")), ("estimator", estimator)])
