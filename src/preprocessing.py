"""
The fitted part of preprocessing: imputation, encoding and scaling.

`build_preprocessor` only builds the ColumnTransformer. It is placed inside the model's
sklearn Pipeline, so it is fitted on the training part of each fold only (no leakage).
"""
from category_encoders import CountEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler, TargetEncoder,
)

_SCALERS = {"none": "passthrough", "standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}

_ENCODERS = {
    "onehot": lambda seed: OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": lambda seed: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    "count": lambda seed: CountEncoder(handle_unknown=0, handle_missing=0),
    "target": lambda seed: TargetEncoder(target_type="binary",
                                         cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)),
}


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
    numeric_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy=imputation.get("numeric_strategy", "median"),
                                 keep_empty_features=True)),
        ("scale", scaler),
    ])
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
