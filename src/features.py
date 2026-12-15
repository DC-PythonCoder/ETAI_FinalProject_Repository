"""
Building the model's feature matrix from a cleaned purchase table.

Every feature here is computable at the moment of the purchase: it uses the purchase row
itself, the labelled training history (only outcomes already fully observed, i.e. purchases
at least 90 days older) and clientes.csv. No other test row is ever used.
"""
import numpy as np
import pandas as pd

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

HISTORY_FEATURES = ["hist_known_outcomes", "hist_return_rate", "hist_mean_spend_next"]
CLIENTES_NUMERIC = ["customer_since_year"]
CLIENTES_CATEGORICAL = ["commercial_region"]


def add_engineered_features(df: pd.DataFrame, groups: list) -> pd.DataFrame:
    """Add the fixed-formula features of the chosen groups (nothing is learned)."""
    out = df.copy()
    for group in groups:
        for name in GROUPS[group]:
            out[name] = ENGINEERED[name](out)
    return out


def add_history_features(df: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """
    Customer's own track record, from labelled purchases whose 90-day outcome was already
    known at the time of the current purchase (history date <= current date - 90 days):
    - hist_known_outcomes: how many such purchases;
    - hist_return_rate:    share of them followed by a repeat purchase;
    - hist_mean_spend_next: mean 90-day spend after them, when the customer returned.
    `history` is the cleaned labelled training data; for a training row this never includes
    the row itself or anything after it.
    """
    h = history[["customer_id", "purchase_date", "repeat_purchase_90d", "spend_next_90d"]].dropna(
        subset=["customer_id", "purchase_date", "repeat_purchase_90d"]).sort_values("purchase_date", kind="stable")
    spend_known = h["spend_next_90d"].notna() & h["repeat_purchase_90d"].eq(1)
    h = h.assign(
        _n=1.0,
        _ret=h["repeat_purchase_90d"].astype(float),
        _spend=h["spend_next_90d"].where(spend_known, 0.0),
        _nspend=spend_known.astype(float),
    )
    cum = h.groupby("customer_id")[["_n", "_ret", "_spend", "_nspend"]].cumsum()
    cum[["customer_id", "_key"]] = h[["customer_id", "purchase_date"]].to_numpy()
    cum["_key"] = pd.to_datetime(cum["_key"])
    cum["customer_id"] = cum["customer_id"].astype("int64")
    cum = cum.sort_values("_key", kind="stable")

    out = df.copy()
    customer = pd.to_numeric(out.get("customer_id", pd.Series(np.nan, index=out.index)), errors="coerce")
    query = pd.DataFrame({"_row": np.arange(len(out)),
                          "customer_id": customer.fillna(-1).astype("int64").to_numpy(),
                          "_key": (out["purchase_date"] - pd.Timedelta(days=HORIZON_DAYS)).to_numpy()})
    valid = query["_key"].notna()
    matched = pd.merge_asof(query[valid].sort_values("_key"), cum, on="_key", by="customer_id",
                            direction="backward", allow_exact_matches=True).set_index("_row")

    n = pd.Series(0.0, index=query["_row"])
    n.loc[matched.index] = matched["_n"].fillna(0.0)
    ret = pd.Series(np.nan, index=query["_row"])
    ret.loc[matched.index] = matched["_ret"]
    spend = pd.Series(np.nan, index=query["_row"])
    spend.loc[matched.index] = _ratio(matched["_spend"], matched["_nspend"])

    out["hist_known_outcomes"] = n.to_numpy()
    out["hist_return_rate"] = _ratio(ret, n.where(n > 0)).to_numpy()
    out["hist_mean_spend_next"] = spend.to_numpy()
    return out


def add_clientes_features(df: pd.DataFrame, clientes: pd.DataFrame) -> pd.DataFrame:
    """Join the useful customer attributes (see notebooks/01_eda_cleaning.ipynb)."""
    cols = ["customer_id"] + CLIENTES_NUMERIC + CLIENTES_CATEGORICAL
    return df.merge(clientes[cols].drop_duplicates("customer_id"), on="customer_id", how="left")


def build_features(df: pd.DataFrame, features_config: dict, history: pd.DataFrame = None,
                   clientes: pd.DataFrame = None) -> pd.DataFrame:
    """All feature engineering switched on in config.yaml's `features` section."""
    features_config = features_config or {}
    out = add_engineered_features(df, features_config.get("engineered", []))
    if features_config.get("customer_history", False):
        out = add_history_features(out, history)
    if features_config.get("clientes", False):
        out = add_clientes_features(out, clientes)
    return out


def extend_preprocessing_config(preprocessing_config: dict, features_config: dict) -> dict:
    """The preprocessing config with the engineered columns added to the feature lists."""
    features_config = features_config or {}
    prep = dict(preprocessing_config)
    numeric = list(prep["numeric_features"])
    categorical = list(prep["categorical_features"])
    for group in features_config.get("engineered", []):
        numeric += GROUPS[group]
    if features_config.get("customer_history", False):
        numeric += HISTORY_FEATURES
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
    missing = [c for c in cols if c not in out.columns]
    if missing:
        raise ValueError(f"Missing modelling columns: {missing}")

    X = out[cols].copy()
    target = data_config["target"]
    y = out[target].copy() if target in out.columns else None
    extras = out[[c for c in ["ID", "customer_id", "purchase_date"] if c in out.columns]].copy()
    return X, y, extras
