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

    return out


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
