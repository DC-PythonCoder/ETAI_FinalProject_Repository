"""
Explanations of a fitted pipeline (prep -> select -> model), for both tasks.

- SHAP: contributions of the model's inputs (after encoding and feature selection) to one
  prediction; base value + contributions = the prediction (probability or EUR).
- LIME: a small local linear model in the ORIGINAL columns, fitted on perturbed copies of
  one purchase scored by the whole pipeline.
"""
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from src.features import feature_columns


def _clean_name(name: str) -> str:
    """'numeric__spend_90d' -> 'spend_90d', 'categorical__payment_type_X' -> 'payment_type=X'."""
    for prefix in ("numeric__", "indicators__"):
        if name.startswith(prefix):
            return name[len(prefix):]
    if name.startswith("categorical__"):
        return name[len("categorical__"):]
    return name


def model_inputs(pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """What the final estimator sees: X preprocessed and reduced to the selected features."""
    head = pipeline[:-1]                       # every step except the estimator
    Z = head.transform(X)
    names = head.get_feature_names_out()
    return pd.DataFrame(Z, columns=[_clean_name(n) for n in names], index=X.index)


def _final_estimator(pipeline):
    model = pipeline.named_steps["model"]
    return getattr(model, "regressor_", model)        # unwrap a log-target regressor


def shap_values(pipeline, X: pd.DataFrame, X_background: pd.DataFrame, task: str,
                n_background: int = 100, seed: int = 42) -> shap.Explanation:
    """
    SHAP explanation of the rows of X. Classification explains P(return); regression explains
    the predicted spend in EUR. Classification trees use an interventional
    background and the spend forest uses training path frequencies. The fallback is permutation SHAP.

    For a soft-voting ensemble (mean of the members' probabilities) the SHAP values are the
    mean of the members' SHAP values, input by input (an input a member does not use counts
    as 0 for it). Because SHAP values add up to each member's prediction, these averaged
    values add up to the ensemble's prediction.
    """
    if hasattr(pipeline, "named_estimators_"):
        parts = [shap_values(m, X, X_background, task, n_background, seed) for m in pipeline.named_estimators_.values()]
        names = list(dict.fromkeys(n for p in parts for n in p.feature_names))
        values = np.zeros((len(X), len(names)))
        data = pd.DataFrame(index=range(len(X)), columns=names, dtype=float)
        for p in parts:
            cols = [names.index(n) for n in p.feature_names]
            values[:, cols] += p.values / len(parts)
            data[p.feature_names] = np.asarray(p.data, dtype=float)
        base = np.mean([np.asarray(p.base_values, dtype=float) for p in parts], axis=0)
        return shap.Explanation(values=values, base_values=base, data=data.to_numpy(), feature_names=names)

    Z = model_inputs(pipeline, X)
    background = model_inputs(pipeline, X_background.sample(min(n_background, len(X_background)), random_state=seed))
    model = _final_estimator(pipeline)
    try:
        if task == "classification":
            explainer = shap.TreeExplainer(model, data=background, model_output="probability")
        else:
            # For the fitted forest, use the tree paths' training frequencies.
            # Interventional tree SHAP had small but measurable EUR residuals.
            explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
        explanation = explainer(Z, check_additivity=(task == "regression"))
    except Exception:
        predict = (lambda z: model.predict_proba(z)[:, 1]) if task == "classification" else model.predict
        explanation = shap.PermutationExplainer(predict, background.to_numpy(), feature_names=list(Z.columns),
                                                seed=seed)(Z.to_numpy())
    if explanation.values.ndim == 3:                  # one set per class: keep "returns"
        explanation = explanation[:, :, 1]
    explanation.feature_names = list(Z.columns)
    return explanation


def shap_importance(explanation: shap.Explanation, top: int = 15) -> pd.Series:
    """Global importance: mean |SHAP value| per model input, largest first."""
    values = pd.Series(np.abs(explanation.values).mean(axis=0), index=explanation.feature_names)
    return values.sort_values(ascending=False).head(top)


def lime_explanations(pipeline, X_background: pd.DataFrame, X_rows: pd.DataFrame, preprocessing_config: dict,
                      task: str, num_features: int = 6, seed: int = 42) -> list:
    """
    One LIME explanation per row of X_rows, in the original columns. Categories are passed to
    LIME as integer codes and decoded before calling the pipeline. LIME cannot sample missing
    values, so they are filled (median / most frequent); the `_was_missing` flags keep the
    information that a value was missing.
    """
    # LIME perturbs the engineered values. Freeze the same training-only lookup
    # as prediction, then score through preprocessing, selection and the model.
    if preprocessing_config.get("history_columns"):
        from copy import copy
        ensemble = hasattr(pipeline, "estimators_")
        first = pipeline.estimators_[0] if ensemble else pipeline
        lookup = first.named_steps["history"]
        X_background, X_rows = lookup.transform(X_background), lookup.transform(X_rows)
        if ensemble:
            pipeline = copy(pipeline)
            pipeline.estimators_ = [member[1:] for member in pipeline.estimators_]
        else:
            pipeline = pipeline[1:]
    columns = feature_columns(preprocessing_config)
    categorical = preprocessing_config["categorical_features"]
    categories = {c: sorted(X_background[c].dropna().astype(str).unique()) for c in categorical}
    medians = X_background[columns].median(numeric_only=True)

    def encode(X):
        out = X[columns].copy()
        for c in categorical:
            codes = {v: i for i, v in enumerate(categories[c])}
            out[c] = out[c].fillna(X_background[c].mode()[0]).astype(str).map(codes).fillna(0)
        return out.fillna(medians).to_numpy(dtype=float)

    def decode(rows):
        X = pd.DataFrame(rows, columns=columns)
        for c in categorical:
            X[c] = [categories[c][min(max(int(round(v)), 0), len(categories[c]) - 1)] for v in X[c]]
        return X

    if task == "classification":
        predict, mode, class_names = (lambda rows: pipeline.predict_proba(decode(rows))), "classification", ["no", "returns"]
    else:
        predict, mode, class_names = (lambda rows: pipeline.predict(decode(rows))), "regression", None

    explainer = LimeTabularExplainer(
        encode(X_background), feature_names=columns, class_names=class_names, mode=mode,
        categorical_features=[columns.index(c) for c in categorical],
        categorical_names={columns.index(c): categories[c] for c in categorical},
        discretize_continuous=True, random_state=seed)
    return [explainer.explain_instance(row, predict, num_features=num_features) for row in encode(X_rows)]
