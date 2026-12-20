"""Metrics, cross-validation and text reports for both tasks."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score, fbeta_score, get_scorer, make_scorer,
    mean_absolute_error, mean_squared_error, r2_score,
)
from sklearn.model_selection import cross_validate


def build_scorers(metrics: list) -> dict:
    """
    {name: scorer} for scikit-learn metric names (`accuracy`, `roc_auc`, ...), plus
    `fbeta_<beta>` (e.g. `fbeta_2`: recall weighted twice as much as precision).
    """
    scorers = {}
    for name in metrics:
        if name.startswith("fbeta_"):
            scorers[name] = make_scorer(fbeta_score, beta=float(name.split("_", 1)[1]), zero_division=0)
        else:
            scorers[name] = get_scorer(name)
    return scorers


def cross_validate_pipeline(pipeline, X, y, cv, scorers: dict, selection_metric: str,
                            n_jobs: int = 1, task: str = "classification"):
    """
    Fit `pipeline` on each training fold and score it on the matching validation fold.

    Returns (fold_scores, oof):
    - fold_scores: one row per fold with every metric, plus train score and train-validation
      gap of `selection_metric`;
    - oof: out-of-fold prediction for every row (probability of class 1, or the amount),
      NaN for rows never validated (the first block in chronological CV).
    """
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=scorers, return_train_score=True,
                            return_estimator=True, return_indices=True, n_jobs=n_jobs, error_score="raise")
    fold_scores = pd.DataFrame({"fold": range(1, cv.get_n_splits() + 1)})
    fold_scores["train"] = scores[f"train_{selection_metric}"]
    fold_scores["validation"] = scores[f"test_{selection_metric}"]
    fold_scores["gap"] = fold_scores["train"] - fold_scores["validation"]
    for name in scorers:
        fold_scores[name] = scores[f"test_{name}"]

    oof = np.full(len(X), np.nan)
    for model, val_idx in zip(scores["estimator"], scores["indices"]["test"]):
        X_val = X.iloc[val_idx]
        oof[val_idx] = model.predict_proba(X_val)[:, 1] if task == "classification" else model.predict(X_val)
    return fold_scores, oof


def best_threshold(y_true, oof_proba, grid=(0.10, 0.90, 0.01)):
    """
    The threshold with the highest F1 on the out-of-fold probabilities. Rows without an
    out-of-fold prediction are ignored. Returns (threshold, f1).
    """
    y_true, proba = _validated(y_true, oof_proba)
    start, stop, step = grid
    thresholds = np.arange(start, stop + step / 2, step)
    scores = [f1_score(y_true, proba >= t, zero_division=0) for t in thresholds]
    i = int(np.argmax(scores))
    return float(round(thresholds[i], 4)), float(scores[i])


def _validated(y_true, predictions):
    """Keep only the rows that have a prediction."""
    y_true = np.asarray(y_true, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    keep = np.isfinite(predictions) & np.isfinite(y_true)
    return y_true[keep], predictions[keep]


def oof_classification_report(y_true, proba, threshold: float = 0.5) -> str:
    """Confusion matrix and classification report at `threshold`, as text."""
    y_true, proba = _validated(y_true, proba)
    y_pred = (proba >= threshold).astype(int)
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred), index=["true 0", "true 1"],
                      columns=["predicted 0", "predicted 1"])
    return (f"Classification evaluation ({len(y_true)} rows, threshold {threshold}):\n\n"
            f"{cm.to_string()}\n\n{classification_report(y_true, y_pred, zero_division=0)}")


def regression_report(y_true, y_pred) -> str:
    """RMSE, MAE and R² on the rows with a prediction; negative amounts are clipped to 0."""
    actual, predicted = _validated(y_true, y_pred)
    if len(actual) == 0:
        return "No valid regression predictions."
    predicted = np.maximum(predicted, 0)
    return (f"Regression evaluation ({len(actual)} observations)\n"
            f"RMSE: {np.sqrt(mean_squared_error(actual, predicted)):.2f} EUR\n"
            f"MAE:  {mean_absolute_error(actual, predicted):.2f} EUR\n"
            f"R²:   {r2_score(actual, predicted):.4f}\n")


def cv_report(fold_scores, metrics, selection_metric, title, fold_type="chronological") -> str:
    """Per-fold table and the mean and std of every metric, as text."""
    return "\n".join([
        f"{title} ({len(fold_scores)} {fold_type} folds, selection metric: {selection_metric})",
        "",
        fold_scores.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        fold_scores[metrics].agg(["mean", "std"]).T.to_string(float_format=lambda v: f"{v:.3f}"),
        f"\n{selection_metric}: train-validation gap mean = {fold_scores['gap'].mean():+.3f}",
    ])


def corrected_paired_test(scores_a, scores_b, test_train_ratio: float) -> dict:
    """
    Corrected paired t-test (Nadeau & Bengio, 2003) for two models scored on the same CV
    folds. Fold scores are correlated (shared training rows), so the variance of the
    differences is inflated by `test_train_ratio` (validation rows / training rows per fold).

    Returns the mean difference (a - b), folds won by a, t and the two-sided p-value.
    """
    diff = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    k = len(diff)
    se = np.sqrt((1 / k + test_train_ratio) * diff.var(ddof=1))
    t = float(diff.mean() / se) if se > 0 else 0.0
    p_value = float(2 * stats.t.sf(abs(t), df=k - 1))
    return {"mean_diff": float(diff.mean()), "wins": f"{int((diff > 0).sum())}/{k}", "t": t, "p_value": p_value}
