"""
The fitted part of preprocessing: imputation, outlier treatment, encoding and scaling.

Everything here is placed inside the model's sklearn Pipeline, so it is fitted on the
training part of each fold only (no leakage). Options are chosen in config.yaml
(`preprocessing`) and compared in notebooks/02 (section 5).
"""
import numpy as np
from category_encoders import CountEncoder
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (makes IterativeImputer importable)
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler, TargetEncoder,
)

_SCALERS = {"none": "passthrough", "standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}

_ENCODERS = {
    "onehot": lambda seed: OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": lambda seed: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    "count": lambda seed: CountEncoder(handle_unknown=0, handle_missing=0),
    # cross-fitted inside fit_transform (5 folds), so a training row's code never uses its own label
    "target": lambda seed: TargetEncoder(target_type="binary", cv=5, shuffle=True, random_state=seed),
}


class QuantileClipper(BaseEstimator, TransformerMixin):
    """
    Outlier treatment by capping (winsorising): each column is clipped to its `lower` and
    `upper` quantiles, learned on the training rows. Extreme amounts stay large, but a few
    very big customers can no longer dominate scale-sensitive models.
    """

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_ = np.nanquantile(X, self.lower, axis=0)
        self.high_ = np.nanquantile(X, self.upper, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None
                          else [f"x{i}" for i in range(self.n_features_in_)], dtype=object)


class AnomalyScore(BaseEstimator, TransformerMixin):
    """
    Outlier treatment by flagging: an Isolation Forest is fitted on the training rows'
    preprocessed features, and its anomaly score (higher = more unusual purchase) is added
    as one extra column. Rows are never removed, because every test purchase needs a prediction.
    """

    def __init__(self, n_estimators: int = 200, random_state: int = 42):
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit(self, X, y=None):
        self.forest_ = IsolationForest(n_estimators=self.n_estimators, random_state=self.random_state).fit(X)
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        return np.column_stack([X, -self.forest_.score_samples(X)])

    def get_feature_names_out(self, input_features=None):
        names = list(input_features) if input_features is not None else [f"x{i}" for i in range(self.n_features_in_)]
        return np.asarray(names + ["anomaly_score"], dtype=object)


def _numeric_imputer(strategy: str, seed: int):
    if strategy == "knn":
        return KNNImputer(n_neighbors=10, keep_empty_features=True)
    if strategy == "iterative":   # MICE-style: each column regressed on the others, in rounds
        return IterativeImputer(max_iter=10, random_state=seed, keep_empty_features=True)
    return SimpleImputer(strategy=strategy, keep_empty_features=True)


def build_preprocessor(preprocessing_config: dict, task: str = "classification",
                       seed: int = 42) -> ColumnTransformer:
    """
    Numeric columns: impute, then scale. Categorical columns: impute, then encode (every
    encoder tolerates categories unseen during fitting). Missing-value indicators pass through.
    """
    imputation = preprocessing_config.get("imputation", {})

    scaler_factory = _SCALERS[preprocessing_config["scaler"]]
    scaler = scaler_factory() if callable(scaler_factory) else scaler_factory

    encoder_name = preprocessing_config["encoder"]
    if encoder_name == "target" and task == "regression":
        encoder = TargetEncoder(target_type="continuous", cv=5, random_state=seed)
    else:
        encoder = _ENCODERS[encoder_name](seed)

    # keep_empty_features: a column that is entirely missing in one training fold is kept
    # (filled), so the number of output columns never changes between folds.
    # Distance/model-based imputers (knn, iterative) need comparable scales, so for them the
    # numeric columns are scaled first (scalers ignore missing values when fitting).
    strategy = imputation.get("numeric_strategy", "median")
    imputer = _numeric_imputer(strategy, seed)
    outliers = preprocessing_config.get("outliers", {}) or {}
    steps = [("impute", imputer), ("scale", scaler)] if strategy not in ("knn", "iterative") \
        else [("scale", scaler), ("impute", imputer)]
    if outliers.get("method") == "clip":
        q = outliers.get("clip_quantiles", [0.01, 0.99])
        steps.insert(1 if strategy not in ("knn", "iterative") else 2, ("clip", QuantileClipper(q[0], q[1])))
    numeric_pipeline = Pipeline(steps)
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy=imputation.get("categorical_strategy", "most_frequent"),
                                 keep_empty_features=True)),
        ("encode", encoder),
    ])
    indicator_cols = [f"{c}_was_missing" for c in preprocessing_config.get("missing_indicator_sources", [])]

    return ColumnTransformer([
        ("numeric", numeric_pipeline, preprocessing_config["numeric_features"]),
        ("categorical", categorical_pipeline, preprocessing_config["categorical_features"]),
        ("indicators", "passthrough", indicator_cols),
    ])
