"""Building the model's feature matrix from a cleaned purchase table."""
import pandas as pd

# Never allowed as model inputs: identifiers and both targets.
FORBIDDEN = {"ID", "customer_id", "purchase_date", "repeat_purchase_90d", "spend_next_90d"}


def add_missingness_indicators(df: pd.DataFrame, sources: list) -> pd.DataFrame:
    """Add a `<col>_was_missing` flag per source column, before imputation hides the pattern."""
    out = df.copy()
    for col in sources:
        if col in out.columns:
            out[f"{col}_was_missing"] = out[col].isna().astype(int)
    return out


def feature_columns(preprocessing_config: dict) -> list:
    """Names of the columns that go into the preprocessing step, in order."""
    indicators = [f"{c}_was_missing" for c in preprocessing_config.get("missing_indicator_sources", [])]
    return (preprocessing_config["numeric_features"]
            + preprocessing_config["categorical_features"]
            + indicators)


def split_features_target(df: pd.DataFrame, data_config: dict, preprocessing_config: dict):
    """
    Return (X, y, extras):
    - X: only the configured numeric, categorical and missing-indicator columns;
    - y: the task's target, or None when the column is absent (data to predict);
    - extras: ID, customer_id and purchase_date, used for splitting and output files.
    """
    out = add_missingness_indicators(df, preprocessing_config.get("missing_indicator_sources", []))
    cols = feature_columns(preprocessing_config)

    if FORBIDDEN.intersection(cols):
        raise ValueError("Identifiers or targets cannot be model features.")
    if len(cols) != len(set(cols)):
        raise ValueError("Duplicate feature in preprocessing configuration.")
    missing = [c for c in cols if c not in out.columns]
    if missing:
        raise ValueError(f"Missing modelling columns: {missing}")

    X = out[cols].copy()
    target = data_config["target"]
    y = out[target].copy() if target in out.columns else None
    extras = out[[c for c in ["ID", "customer_id", "purchase_date"] if c in out.columns]].copy()
    return X, y, extras
