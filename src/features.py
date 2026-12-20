"""
Building the model's feature matrix from a cleaned purchase table.

Every feature here is computable at the moment of the purchase: it uses the purchase row
itself, the labelled training history (only outcomes already fully observed, i.e. purchases
at least 90 days older) and clientes.csv. No other test row is ever used.
"""
from datetime import timedelta

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Never allowed as model inputs: identifiers and both targets.
FORBIDDEN = {"ID", "customer_id", "purchase_date", "repeat_purchase_90d", "spend_next_90d"}

HORIZON_DAYS = 90


def _ratio(num, den):
    """num / den, missing where den is 0 or missing."""
    den = den.where(den != 0)
    return (num / den).replace([np.inf, -np.inf], np.nan)


# Name -> formula on one cleaned purchase table. Groups are switched on in config.yaml.
ENGINEERED = {
    # rhythm: is the customer late compared with their usual gap between purchases?
    "recency_ratio": lambda d: _ratio(d["days_since_previous_purchase"], d["prior_mean_gap_days"]),
    "purchase_rate_per_year": lambda d: _ratio(d["prior_purchase_count"] * 365, d["customer_tenure_days"]),
    "is_first_purchase": lambda d: d["prior_purchase_count"].eq(0).astype(float).where(d["prior_purchase_count"].notna()),
    # trend: last 90 days compared with the 90 days before them
    "spend_trend_90d": lambda d: d["spend_90d"] - (d["spend_180d"] - d["spend_90d"]),
    "count_trend_90d": lambda d: d["purchase_count_90d"] - (d["purchase_count_180d"] - d["purchase_count_90d"]),
    # current basket
    "discount_share": lambda d: _ratio(d["Total Desc_ Global"] + d["Total Desc_ Linha"], d["Total Bruto"]),
    "margin_share": lambda d: _ratio(d["Total Liquido"] - d["Custo"], d["Total Liquido"]),
    "current_vs_mean_value": lambda d: _ratio(d["Total a Pagar"], d["prior_mean_purchase_value"]),
    # calendar
    "month": lambda d: d["purchase_date"].dt.month.astype(float),
    "weekday": lambda d: d["purchase_date"].dt.dayofweek.astype(float),
    "days_to_month_end": lambda d: (d["purchase_date"].dt.days_in_month - d["purchase_date"].dt.day).astype(float),
}

GROUPS = {
    "rhythm": ["recency_ratio", "purchase_rate_per_year", "is_first_purchase"],
    "trend": ["spend_trend_90d", "count_trend_90d"],
    "basket": ["discount_share", "margin_share", "current_vs_mean_value"],
    "calendar": ["month", "weekday", "days_to_month_end"],
}

HISTORY_FEATURES = {
    "classification": ["hist_known_outcomes", "hist_return_rate"],
    "regression": ["hist_known_spends", "hist_mean_spend_next"],
}
HISTORY_KEYS = ["customer_id", "purchase_date"]
CLIENTES_NUMERIC = ["customer_since_year"]
CLIENTES_CATEGORICAL = ["commercial_region"]


def add_engineered_features(df: pd.DataFrame, groups: list) -> pd.DataFrame:
    """Add the fixed-formula features of the chosen groups (nothing is learned)."""
    out = df.copy()
    for group in groups:
        for name in GROUPS[group]:
            out[name] = ENGINEERED[name](out)
    return out


class CustomerHistory(TransformerMixin, BaseEstimator):
    """Learn a lookup from this fold's X and y only, including in inner Optuna splits.

    A classifier sees only repeat labels. A regressor is fitted on returners with
    observed spend, so its counts refer only to those purchases. The lookup never
    changes during prediction. Training rows also obey the 90-day maturity rule.
    """
    def __init__(self, task, horizon_days=HORIZON_DAYS):
        self.task = task
        self.horizon_days = horizon_days

    @staticmethod
    def _keys(X):
        return pd.DataFrame({
            "customer": pd.to_numeric(X["customer_id"], errors="coerce").astype("Int64"),
            "date": pd.to_datetime(X["purchase_date"]).astype("datetime64[ns]"),
        }).reset_index(drop=True)

    def fit(self, X, y):
        rows = self._keys(X).assign(outcome=np.asarray(y, dtype=float)).dropna()
        rows["customer"] = rows["customer"].astype("int64")
        rows = rows.sort_values("date", kind="stable")
        groups = rows.groupby("customer")["outcome"]
        rows["count"] = groups.cumcount() + 1
        rows["average"] = groups.cumsum() / rows["count"]
        self.history_ = rows[["customer", "date", "count", "average"]].reset_index(drop=True)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        query = self._keys(X)
        query["date"] -= timedelta(days=self.horizon_days)
        valid = query.dropna().reset_index().sort_values("date")
        valid["customer"] = valid["customer"].astype("int64")
        past = pd.merge_asof(valid, self.history_, by="customer", on="date",
                             direction="backward").set_index("index").reindex(query.index)
        out = X.drop(columns=HISTORY_KEYS)
        count, average = HISTORY_FEATURES[self.task]
        out[count] = past["count"].fillna(0).to_numpy(dtype=float)
        out[average] = past["average"].to_numpy()
        return out

    def get_feature_names_out(self, input_features=None):
        names = [c for c in self.feature_names_in_ if c not in HISTORY_KEYS]
        return np.asarray(names + HISTORY_FEATURES[self.task], dtype=object)


def add_clientes_features(df: pd.DataFrame, clientes: pd.DataFrame) -> pd.DataFrame:
    """Join the useful customer attributes (see notebooks/01_eda_cleaning.ipynb)."""
    cols = ["customer_id"] + CLIENTES_NUMERIC + CLIENTES_CATEGORICAL
    return df.merge(clientes[cols].drop_duplicates("customer_id"), on="customer_id", how="left")


def build_features(df: pd.DataFrame, features_config: dict,
                   clientes: pd.DataFrame = None) -> pd.DataFrame:
    """All feature engineering switched on in config.yaml's `features` section."""
    features_config = features_config or {}
    out = add_engineered_features(df, features_config.get("engineered", []))
    if features_config.get("clientes", False):
        out = add_clientes_features(out, clientes)
    return out


def extend_preprocessing_config(preprocessing_config: dict, features_config: dict, task: str) -> dict:
    """The preprocessing config with the engineered columns added to the feature lists."""
    features_config = features_config or {}
    prep = dict(preprocessing_config)
    numeric = list(prep["numeric_features"])
    categorical = list(prep["categorical_features"])
    for group in features_config.get("engineered", []):
        numeric += GROUPS[group]
    prep["history_columns"] = HISTORY_FEATURES[task] if features_config.get("customer_history") else []
    numeric += prep["history_columns"]
    if features_config.get("clientes", False):
        numeric += CLIENTES_NUMERIC
        categorical += CLIENTES_CATEGORICAL
    prep["numeric_features"] = numeric
    prep["categorical_features"] = categorical
    return prep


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
    # Keys reach only CustomerHistory, which strips them before preprocessing.
    history = preprocessing_config.get("history_columns", [])
    if history:
        cols = [c for c in cols if c not in history] + HISTORY_KEYS
    missing = [c for c in cols if c not in out.columns]
    if missing:
        raise ValueError(f"Missing modelling columns: {missing}")

    X = out[cols].copy()
    target = data_config["target"]
    y = out[target].copy() if target in out.columns else None
    extras = out[[c for c in ["ID", "customer_id", "purchase_date"] if c in out.columns]].copy()
    return X, y, extras
