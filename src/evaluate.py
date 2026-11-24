"""Evaluation -- single train/test split, no cross-validation (yet)."""
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, fbeta_score, get_scorer, make_scorer
from sklearn.model_selection import cross_validate
from scipy import stats
import numpy as np
from sklearn.model_selection import (
    BaseCrossValidator,
    TimeSeriesSplit,
)
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

def build_scorers(metrics: list) -> dict:
    """
    {name: scorer} for scikit-learn metric names (`accuracy`, `roc_auc`, ...), plus `fbeta_<beta>`
    (e.g. `fbeta_2`: recall weighted twice as much as precision).
    """
    scorers = {}
    for name in metrics:
        if name.startswith("fbeta_"):
            scorers[name] = make_scorer(fbeta_score, beta=float(name.split("_", 1)[1]), zero_division=0)
        else:
            scorers[name] = get_scorer(name)
    return scorers



class ChronologicalSplit(BaseCrossValidator):
    """Forward-chaining CV with an optional calendar-day gap.
    This ensures the splitter continues to work when Optuna tunes on a subset of the development observations inside nested cross-validation.
    The gap is measured in calendar days, not in rows. Do not need to change the classification CV, which will continue using StratifiedKFold."""

    def __init__(self, dates, n_splits=5, gap_days=90):
        self.dates = pd.to_datetime(dates)
        self.n_splits = n_splits
        self.gap_days = gap_days

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y=None, groups=None):

        # Align dates by the original DataFrame indices.
        # This also supports nested CV on subsets of X.
        dates = self.dates.loc[X.index]

        if dates.isna().any() or not dates.is_monotonic_increasing:
            raise ValueError(
                "Chronological CV requires valid, sorted dates."
            )

        base_cv = TimeSeriesSplit(n_splits=self.n_splits)

        for train_idx, val_idx in base_cv.split(X):

            first_val_date = dates.iloc[val_idx].min()

            cutoff = first_val_date - pd.Timedelta(
                days=self.gap_days
            )

            eligible = dates.iloc[train_idx] < cutoff

            train_idx = train_idx[np.asarray(eligible)]

            if len(train_idx) == 0:
                raise ValueError(
                    "No training rows left after the 90-day gap."
                )

            yield train_idx, val_idx


def evaluate(y_train, y_train_pred, y_test, y_pred) -> str:
    """
    Prints -- and returns as text, so it can also be saved to disk -- train accuracy and test accuracy side by side, plus the usual classification report on the test set.
    """
    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_pred)
    gap = train_accuracy - test_accuracy

    lines = [
        f"Train accuracy: {train_accuracy:.3f}",
        f"Test accuracy:  {test_accuracy:.3f}",
        f"Gap (train - test): {gap:+.3f}",
    ]
    lines.append("")
    lines.append("Classification report (test set):")
    lines.append(classification_report(y_test, y_pred))

    text = "\n".join(lines)
    print(text)
    return text


def fairness_report(y_true, oof_proba, extras: pd.DataFrame, sensitive_attr: str = "race",
                    threshold: float = 0.5) -> str:
    """
    False positive rate (share of people who did not reoffend but were predicted to) per
    group of `sensitive_attr`, for the model's out-of-fold predictions and for COMPAS's own
    score (`score_text` other than "Low" counts as predicted to reoffend), on the same rows.
    Rows with an unknown group are reported as "unknown". A simple check, not a full audit.
    """
    df = extras.copy()
    df[sensitive_attr] = df[sensitive_attr].astype(object).fillna("unknown")
    df["y_true"] = pd.Series(y_true).values
    df["y_pred_model"] = (oof_proba >= threshold).astype(int)
    df["y_pred_compas"] = (df["score_text"] != "Low").astype(int)

    lines = [
        f"False positive rate by {sensitive_attr} (development set, out-of-fold)",
        "(share of people who did NOT reoffend, but were predicted to)",
        "",
    ]
    for label, col in [("Our model", "y_pred_model"), ("COMPAS's own score", "y_pred_compas")]:
        lines.append(f"  {label}:")
        for group, g in df.groupby(sensitive_attr):
            negatives = g[g["y_true"] == 0]
            if len(negatives) == 0:
                continue
            fpr = (negatives[col] == 1).mean()
            lines.append(f"    {group:<20s} FPR = {fpr:.2f}  (n={len(negatives)})")
        lines.append("")
    return "\n".join(lines)


def corrected_paired_test(scores_a, scores_b, test_train_ratio: float) -> dict:
    """
    Corrected paired t-test (Nadeau & Bengio, 2003) for two models scored on the same CV folds.
    Folds share most of their training rows, so their scores are correlated and the plain
    t-test is overconfident; the variance of the differences is inflated by `test_train_ratio`
    (validation rows / training rows per fold: 1 / (k - 1) for k-fold).

    Returns the mean difference (a - b), the folds where a scores higher, t and the two-sided
    p-value.
    """
    diff = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    k = len(diff)
    se = np.sqrt((1 / k + test_train_ratio) * diff.var(ddof=1))
    t = float(diff.mean() / se) if se > 0 else 0.0
    p_value = float(2 * stats.t.sf(abs(t), df=k - 1))
    return {"mean_diff": float(diff.mean()), "wins": f"{int((diff > 0).sum())}/{k}", "t": t, "p_value": p_value}


def oof_classification_report(y_true, oof_proba, threshold: float = 0.5) -> str:
    """Confusion matrix and classification report of the out-of-fold predictions, as text."""
    y_pred = (oof_proba >= threshold).astype(int)
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred), index=["true 0", "true 1"],
                      columns=["predicted 0", "predicted 1"])
    return (f"Classification evaluation (threshold {threshold}):\n\n"
            f"{cm.to_string()}\n\n{classification_report(y_true, y_pred, zero_division=0)}")


def cv_report(
    fold_scores, metrics, selection_metric, title,
    fold_type="stratified"
):
    """Per-fold table and the mean and std of every metric, as text."""
    lines = [
        f"{title} ({len(fold_scores)} {fold_type} folds, selectionmetric: {selection_metric})",
        "",
        fold_scores.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        fold_scores[metrics].agg(["mean", "std"]).T.to_string(float_format=lambda v: f"{v:.3f}"),
        f"\n{selection_metric}: train-validation gap mean = {fold_scores['gap'].mean():+.3f}",
    ]
    return "\n".join(lines)


def cross_validate_pipeline(pipeline, X, y, cv, scorers: dict, selection_metric: str, n_jobs: int = 1, task: str = "classification"):
    """
    scores it on that fold's validation part, on every metric in `scorers`.

    Returns (fold_scores, oof_proba):
      - fold_scores: one row per fold with the validation score of every metric, plus the
        train score and train-validation gap of `selection_metric`;
      - oof_proba: out-of-fold probability of the positive class for every row, from the
        fold model that did not train on it. `cv` must be a partition (each row validated
        exactly once).
    """
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=scorers, return_train_score=True,
                            return_estimator=True, return_indices=True, n_jobs=n_jobs)
    fold_scores = pd.DataFrame({"fold": range(1, cv.get_n_splits() + 1)})
    fold_scores["train"] = scores[f"train_{selection_metric}"]
    fold_scores["validation"] = scores[f"test_{selection_metric}"]

    fold_scores["gap"] = fold_scores["train"] - fold_scores["validation"]

    for name in scorers:
        fold_scores[name] = scores[f"test_{name}"]

    # Adapted for regression, np.nan because with chronological CV, the earliest observations are used for initial training and never validated. 
    # They therefore have no out-of-fold predictions. For classification, this change is harmless because StratifiedKFold validates every observation exactly once.
    oof_predictions = np.full(len(X), np.nan)

    for model, val_idx in zip(
        scores["estimator"], scores["indices"]["test"]
    ):
        if task == "classification":
            oof_predictions[val_idx] = (
                model.predict_proba(X.iloc[val_idx])[:, 1]
            )
        else:
            oof_predictions[val_idx] = (
                model.predict(X.iloc[val_idx])
            )

    return fold_scores, oof_predictions



def regression_report(y_true, y_pred) -> str:
    """RMSE, MAE and R² for observations with predictions. 
    This is the regression equivalent of your oof_classification_report().
    It excludes the unvalidated initial period and clips any negative predicted amounts to zero."""

    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)

    valid = np.isfinite(actual) & np.isfinite(predicted)

    actual = actual[valid]
    predicted = np.maximum(predicted[valid], 0)

    if len(actual) == 0:
        return "No valid regression predictions."

    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)
    r2 = r2_score(actual, predicted)

    return (
        f"Regression evaluation ({len(actual)} observations)\n"
        f"RMSE: {rmse:.2f} EUR\n"
        f"MAE:  {mae:.2f} EUR\n"
        f"R²:   {r2:.4f}\n"
    )
