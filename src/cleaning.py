"""
Deterministic data cleaning (decisions documented in notebooks/01_eda_cleaning.ipynb).

Nothing here is learned from the data, so `clean_dataset` is safe to run on the whole
training set and on new purchases. Row-removing steps are for training data only.
"""
import numpy as np
import pandas as pd


def flag_invalid_values(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """
    Apply {column: {"min": ..., "max": ...}} domain rules (either bound optional) and set
    violations to NaN **in place**. A negative elapsed time, for example, is impossible
    but would not be caught by `.isna()`.

    Returns a small report with the number of violations per column.
    """
    report_rows = []
    for column, bounds in rules.items():
        if column not in df.columns:
            continue
        numeric = pd.to_numeric(df[column], errors="coerce")
        lower_ok = numeric >= bounds["min"] if "min" in bounds else pd.Series(True, index=numeric.index)
        upper_ok = numeric <= bounds["max"] if "max" in bounds else pd.Series(True, index=numeric.index)
        violations = numeric.notna() & ~(lower_ok & upper_ok)
        report_rows.append({"column": column, "rule": bounds, "violations": int(violations.sum())})
        df.loc[violations, column] = np.nan
    return pd.DataFrame(report_rows)


def clean_dataset(df: pd.DataFrame, diagnostics_config: dict) -> pd.DataFrame:
    """
    Row-preserving cleaning:
    1. Parse purchase dates.
    2. Turn categorical placeholders and blanks into missing values.
    3. Turn values that break the validity rules (e.g. negative gaps) into missing values.
    4. Turn sentinel values (1,000,000,000) into missing values.
    5. Rebuild a missing prior_mean_purchase_value from prior_total_spend / prior_purchase_count.
    """
    out = df.copy()

    if "purchase_date" in out.columns:
        out["purchase_date"] = pd.to_datetime(out["purchase_date"], errors="coerce")

    tokens = {str(v).strip().lower() for v in diagnostics_config.get("placeholder_tokens", [])}
    for col in diagnostics_config.get("categorical_features", []):
        if col not in out.columns:
            continue
        values = out[col].astype("string").str.strip()
        values = values.mask(values.str.lower().isin(tokens) | values.eq(""))
        out[col] = values.astype(object).where(values.notna(), np.nan)

    flag_invalid_values(out, diagnostics_config.get("validity_rules", {}))

    sentinels = diagnostics_config.get("sentinel_values", [])
    for col in diagnostics_config.get("sentinel_columns", []):
        if col in out.columns:
            out[col] = out[col].mask(out[col].isin(sentinels))

    if diagnostics_config.get("repair_prior_mean", False) and {
        "prior_purchase_count", "prior_total_spend", "prior_mean_purchase_value"
    }.issubset(out.columns):
        count = out["prior_purchase_count"]
        total = out["prior_total_spend"]
        valid = count.gt(0) & total.ge(0)
        calculated = (total / count.where(valid)).where(valid)
        out["prior_mean_purchase_value"] = out["prior_mean_purchase_value"].fillna(calculated)

    if diagnostics_config.get("reconcile_history", False):
        reconcile_history(out)
    return out


def reconcile_history(df: pd.DataFrame) -> None:
    """Repair only within a purchase. Leave ambiguous values for the fold's imputer."""
    required = ("prior_purchase_count", "prior_total_spend")
    if not set(required).issubset(df):
        return
    n, total = (df[c] for c in required)
    valid = n.gt(0) & total.ge(0)
    mean = total.div(n.where(valid))
    if "prior_mean_purchase_value" in df:
        recorded = df["prior_mean_purchase_value"]
        inconsistent = recorded.sub(mean).abs().gt(0.010001)
        df["prior_mean_purchase_value"] = recorded.mask(inconsistent, mean)
    if "prior_max_purchase_value" in df:
        maximum = df["prior_max_purchase_value"]
        invalid = valid & (maximum.gt(total + .01) | maximum.lt(mean - .01))
        df["prior_max_purchase_value"] = maximum.mask(invalid).mask(n.eq(1) & valid, total)

    # The n-1 previous gaps sum to tenure minus the most recent gap.
    if {"customer_tenure_days", "prior_mean_gap_days", "days_since_previous_purchase"} <= set(df):
        tenure = df["customer_tenure_days"]
        gap = df["prior_mean_gap_days"]
        recency = df["days_since_previous_purchase"]
        inferred = (tenure - gap * (n - 1)).where(n.gt(1)).where(n.ne(1), tenure)
        recency = recency.fillna(inferred.where(inferred.ge(1)).round())
        df["days_since_previous_purchase"] = recency
        inferred_gap = (tenure - recency).div((n - 1).where(n.gt(1)))
        df["prior_mean_gap_days"] = gap.fillna(inferred_gap.where(inferred_gap.ge(1)))

    if {"spend_365d", "spend_180d", "purchase_count_365d", "purchase_count_180d"} <= set(df):
        spend, lower = df["spend_365d"], df["spend_180d"]
        count = df["purchase_count_365d"]
        spend = spend.mask(spend.gt(total + .01) | spend.lt(lower - .01))
        spend = spend.mask(count.eq(df["purchase_count_180d"]) & lower.notna(), lower)
        df["spend_365d"] = spend.mask(count.eq(n) & total.ge(0), total)


def drop_invalid_training_rows(df: pd.DataFrame, diagnostics_config: dict) -> pd.DataFrame:
    """TRAINING DATA ONLY. Remove purchases missing essential information (the 65 empty rows)."""
    return df.dropna(subset=diagnostics_config["training_required"]).copy()


def drop_duplicate_rows(df: pd.DataFrame, id_column: str = None) -> pd.DataFrame:
    """
    TRAINING DATA ONLY. Drop purchases that are identical in every column except the row
    identifier (every row has its own ID, so comparing with it would never find a duplicate),
    then any repeated identifier. Never call this on data to predict: every row needs a prediction.
    """
    compare = [c for c in df.columns if c != id_column]
    out = df.drop_duplicates(subset=compare, keep="first")
    if id_column and id_column in out.columns:
        out = out.drop_duplicates(subset=id_column, keep="first")
    return out
