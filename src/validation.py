"""
Time-aware data splits.

Both targets look 90 days into the future, so a training purchase made less than 90 days
before the validation period has a label that already depends on validation-period
purchases. Every split below therefore keeps a calendar-day gap between the two parts.
"""
from datetime import timedelta

import numpy as np
import pandas as pd
from sklearn.model_selection import BaseCrossValidator, StratifiedKFold, TimeSeriesSplit


class ChronologicalSplit(BaseCrossValidator):
    """
    Forward-chaining CV (sklearn's TimeSeriesSplit on date-sorted rows) that drops the
    training rows dated less than `gap_days` before the first validation date.

    The earliest block of rows is only ever used for training, so it gets no out-of-fold
    prediction. Dates are looked up by the index of X, so the splitter also works on the
    subsets of X used inside nested CV.
    """

    def __init__(self, dates, n_splits=5, gap_days=90):
        self.dates = pd.to_datetime(dates)
        self.n_splits = n_splits
        self.gap_days = gap_days

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y=None, groups=None):
        dates = self.dates.loc[X.index]
        if dates.isna().any() or not dates.is_monotonic_increasing:
            raise ValueError("Chronological CV requires valid, sorted dates.")

        for train_idx, val_idx in TimeSeriesSplit(n_splits=self.n_splits).split(X):
            cutoff = dates.iloc[val_idx].min() - timedelta(days=self.gap_days)
            train_idx = train_idx[np.asarray(dates.iloc[train_idx] < cutoff)]
            if len(train_idx) == 0:
                raise ValueError(f"No training rows left after the {self.gap_days}-day gap; "
                                 "use fewer splits.")
            yield train_idx, val_idx


def build_cv(cv_config: dict, dates: pd.Series, n_splits: int = None, seed: int = 42):
    """
    The splitter named by `cv_config["scheme"]`:
    - "chronological": ChronologicalSplit with `cv_config["gap_days"]` (the default);
    - "stratified": shuffled StratifiedKFold, kept only to show how optimistic it is.
    """
    n_splits = n_splits or cv_config["n_splits"]
    scheme = cv_config.get("scheme", "chronological")
    if scheme == "chronological":
        return ChronologicalSplit(dates, n_splits=n_splits, gap_days=cv_config.get("gap_days", 90))
    if scheme == "stratified":
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    raise ValueError(f"Unknown cv.scheme: {scheme}")


def cv_label(cv_config: dict) -> str:
    """Short description used in reports and in the scoreboard."""
    scheme = cv_config.get("scheme", "chronological")
    if scheme == "chronological":
        return f"fold_history_gap{cv_config.get('gap_days', 90)}"
    return scheme


def chronological_holdout(df: pd.DataFrame, size: float, gap_days: int, date_column: str = "purchase_date"):
    """
    Split date-sorted purchases into an earlier development part and the latest `size`
    share (the internal holdout), dropping development rows within `gap_days` of the holdout.
    """
    ordered = df.sort_values(date_column, kind="stable")
    cutoff = ordered.iloc[int(len(ordered) * (1 - size))][date_column]

    dev = ordered.loc[ordered[date_column] < cutoff - timedelta(days=gap_days)].copy()
    holdout = ordered.loc[ordered[date_column] >= cutoff].copy()
    if dev.empty or holdout.empty:
        raise ValueError("Empty development or holdout set.")
    return dev, holdout, cutoff
