"""
Helpers for the comparison notebooks: evaluate one pipeline variant with the project's
validation protocol and return a row of scores. The terminal pipeline does not use this
module; it only makes the experiments in notebooks/ short and consistent.
"""
import copy

from sklearn.base import clone
from sklearn.metrics import f1_score, roc_auc_score

import numpy as np
import pandas as pd

from src.evaluate import best_threshold, build_scorers, cross_validate_pipeline
from src.features import extend_preprocessing_config, split_features_target
from src.model import build_pipeline
from src.validation import build_cv, chronological_holdout

CLASSIFIER_DEFAULTS = {
    "logistic_regression": {"max_iter": 3000, "class_weight": "balanced"},
    "naive_bayes": {},
    "decision_tree": {"max_depth": 6, "class_weight": "balanced", "random_state": 42},
    "random_forest": {"n_estimators": 300, "min_samples_leaf": 10, "class_weight": "balanced",
                      "random_state": 42, "n_jobs": -1},
    "oblique_random_forest": {"n_estimators": 200, "n_components": 10, "random_state": 42, "n_jobs": -1},
    "adaboost": {"max_depth": 1, "n_estimators": 200, "learning_rate": 0.5, "random_state": 42},
    "gradient_boosting": {"random_state": 42},
    "hist_gradient_boosting": {"class_weight": "balanced", "random_state": 42},
    "xgboost": {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 4, "random_state": 42, "n_jobs": -1},
}

REGRESSOR_DEFAULTS = {
    "ridge": {"alpha": 10.0},
    "decision_tree": {"max_depth": 6, "min_samples_leaf": 20, "random_state": 42},
    "random_forest": {"n_estimators": 300, "min_samples_leaf": 10, "random_state": 42, "n_jobs": -1},
    "extra_trees": {"n_estimators": 300, "min_samples_leaf": 10, "random_state": 42, "n_jobs": -1},
    "gradient_boosting": {"random_state": 42},
    "hist_gradient_boosting": {"max_iter": 200, "learning_rate": 0.05, "random_state": 42},
    "xgboost": {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 3, "random_state": 42, "n_jobs": -1},
}


def development_split(df: pd.DataFrame, config: dict):
    """The same development / holdout split as the terminal pipeline."""
    return chronological_holdout(df, config["test_set"]["size"], config["test_set"]["gap_days"],
                                 config["data"]["date_column"])


def evaluate_variant(dev: pd.DataFrame, config: dict, model: str, params: dict = None,
                     features: dict = None, feature_selection: dict = None, cv_scheme: str = None,
                     log_target: bool = False, return_oof: bool = False, preprocessing: dict = None):
    """
    Cross-validate one variant on the development rows and return a dict of scores.

    `features` / `feature_selection` / `cv_scheme` / `preprocessing` override the config
    (None = as in config).
    Classification: F1 at 0.5, F1 at the F1-optimal out-of-fold threshold, ROC-AUC, average
    precision. Regression: RMSE, MAE, R² (means over folds).
    """
    task = config["task"]
    cfg = copy.deepcopy(config)
    if features is not None:
        base_prep = {**cfg["preprocessing"],
                     "numeric_features": [c for c in cfg["raw_features"] if c in config["preprocessing"]["numeric_features"]],
                     "categorical_features": [c for c in cfg["raw_features"] if c in config["preprocessing"]["categorical_features"]]}
        cfg["preprocessing"] = extend_preprocessing_config(base_prep, features)
    if cv_scheme is not None:
        cfg["cv"]["scheme"] = cv_scheme
    if preprocessing:                                   # e.g. {"encoder": "target"} or {"outliers": {...}}
        for key, value in preprocessing.items():
            if isinstance(value, dict) and isinstance(cfg["preprocessing"].get(key), dict):
                cfg["preprocessing"][key] = {**cfg["preprocessing"][key], **value}
            else:
                cfg["preprocessing"][key] = value
    fs = feature_selection if feature_selection is not None else cfg.get("feature_selection", {})
    defaults = CLASSIFIER_DEFAULTS if task == "classification" else REGRESSOR_DEFAULTS
    params = defaults.get(model, {}) if params is None else params

    X, y, extras = split_features_target(dev, cfg["data"], cfg["preprocessing"])
    cv = build_cv(cfg["cv"], extras["purchase_date"], seed=cfg.get("seed", 42))
    pipe = build_pipeline(cfg["preprocessing"], {"type": model, "params": params, "log_target": log_target},
                          fs, task=task, seed=cfg.get("seed", 42))

    if task == "classification":
        scorers = build_scorers(["f1", "roc_auc", "average_precision"])
        folds, oof = cross_validate_pipeline(pipe, X, y, cv, scorers, "f1")
        thr, f1_thr = best_threshold(y, oof)
        row = {"model": model, "n_features": X.shape[1], "f1@0.5": folds["f1"].mean(), "f1@best_thr": f1_thr,
               "best_thr": thr, "roc_auc": folds["roc_auc"].mean(), "roc_auc_std": folds["roc_auc"].std(ddof=1),
               "average_precision": folds["average_precision"].mean(),
               "train_val_gap_f1": folds["gap"].mean(), "fold_auc": folds["roc_auc"].to_numpy()}
    else:
        scorers = build_scorers(["neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"])
        folds, oof = cross_validate_pipeline(pipe, X, y, cv, scorers, "neg_root_mean_squared_error", task="regression")
        row = {"model": model, "log_target": log_target, "n_features": X.shape[1],
               "rmse": -folds["neg_root_mean_squared_error"].mean(),
               "rmse_std": folds["neg_root_mean_squared_error"].std(ddof=1),
               "mae": -folds["neg_mean_absolute_error"].mean(), "r2": folds["r2"].mean(),
               "fold_rmse": -folds["neg_root_mean_squared_error"].to_numpy()}
    return (row, oof, y) if return_oof else row


def fold_ratio(config: dict) -> float:
    """Validation/training size ratio used by the corrected paired t-test (forward chaining: ~1/(k-1))."""
    k = config["cv"]["n_splits"]
    return 1 / (k - 1)


def holdout_check(models: list, dev: pd.DataFrame, holdout: pd.DataFrame, config: dict,
                  half_life: float = None, last_years: float = None) -> dict:
    """
    Classification variant scored twice: chronological CV on the development rows (ROC-AUC,
    F1 at the F1-optimal out-of-fold threshold) and the locked holdout (ROC-AUC, F1 at that
    same development threshold). `models` are pipelines whose probabilities are averaged
    (one model = itself; several = soft-voting ensemble).
    - half_life: weight training purchases by 0.5 ** (age in years / half_life);
    - last_years: train only on the last `last_years` years before each validation block.
    """
    X, y, e = split_features_target(dev, config["data"], config["preprocessing"])
    Xh, yh, _ = split_features_target(holdout, config["data"], config["preprocessing"])
    dates = e["purchase_date"]

    def train_rows(idx):
        idx = np.asarray(idx)
        if last_years:
            d = dates.iloc[idx]
            idx = idx[(d >= d.max() - pd.Timedelta(days=round(365.25 * last_years))).to_numpy()]
        return idx

    def fit_predict(idx, X_new):
        d = dates.iloc[idx]
        w = None if half_life is None else 0.5 ** ((d.max() - d).dt.days.to_numpy() / 365.25 / half_life)
        probas = []
        for m in models:
            m = clone(m)
            m.fit(X.iloc[idx], y.iloc[idx], **({} if w is None else {"model__sample_weight": w}))
            probas.append(m.predict_proba(X_new)[:, 1])
        return np.mean(probas, axis=0)

    oof = np.full(len(X), np.nan)
    for tr, va in build_cv(config["cv"], dates).split(X):
        oof[va] = fit_predict(train_rows(tr), X.iloc[va])
    thr, f1_cv = best_threshold(y, oof)
    known = ~np.isnan(oof)
    ph = fit_predict(train_rows(np.arange(len(X))), Xh)
    return {"cv_roc_auc": roc_auc_score(y[known], oof[known]), "cv_f1@thr": f1_cv, "threshold": thr,
            "holdout_roc_auc": roc_auc_score(yh, ph), "holdout_f1@dev_thr": f1_score(yh, ph >= thr)}


# ---------------------------------------------------------------- feature selection experiments

SELECTION_METHODS = {
    "none": {"enabled": False},
    "filter · ANOVA F, k=30": {"enabled": True, "method": "kbest", "k": 30},
    "filter · ANOVA F, k=60": {"enabled": True, "method": "kbest", "k": 60},
    "filter · mutual information, k=60": {"enabled": True, "method": "kbest", "score": "mutual_info", "k": 60},
    "filter · correlation < 0.95 (label-free)": {"enabled": True, "method": "correlation", "threshold": 0.95},
    "embedded · random-forest importance > mean": {"enabled": True, "method": "from_model"},
    "embedded · L1 logistic (C=0.01)": {"enabled": True, "method": "from_model", "estimator": "l1"},
    "wrapper · RFE logistic, k=60": {"enabled": True, "method": "rfe", "k": 60},
    "combined · vote ≥ 1 of 3": {"enabled": True, "method": "vote", "min_votes": 1},
    "combined · vote ≥ 2 of 3": {"enabled": True, "method": "vote", "min_votes": 2},
}


def _selection_pipeline(preprocessing_config: dict, fs_config: dict, task: str, seed: int):
    from sklearn.pipeline import Pipeline
    from src.preprocessing import build_preprocessor
    from src.selection import build_selector
    return Pipeline([("prep", build_preprocessor(preprocessing_config, task=task, seed=seed)),
                     ("select", build_selector({**fs_config, "enabled": True}, task=task, seed=seed))])


def add_noise_columns(df: pd.DataFrame, k: int, seed: int = 0) -> pd.DataFrame:
    """k extra columns of standard-normal random numbers (no information about any target)."""
    rng = np.random.default_rng(seed)
    noise = pd.DataFrame(rng.normal(size=(len(df), k)), index=df.index, columns=[f"noise_{i:02d}" for i in range(k)])
    return pd.concat([df, noise], axis=1)


def noise_test(dev: pd.DataFrame, config: dict, methods: dict, k_noise: int = 20, seed: int = 42) -> pd.DataFrame:
    """
    Adds `k_noise` random columns plus the dataset's own `random_noise` column, fits every
    selector on the training rows of the last chronological fold, and counts how many real,
    synthetic-noise and `random_noise` inputs each one keeps.
    """
    import time
    noise_cols = [f"noise_{i:02d}" for i in range(k_noise)] + ["random_noise"]
    noisy = add_noise_columns(dev, k_noise, seed)
    cfg = copy.deepcopy(config)
    cfg["preprocessing"]["numeric_features"] = cfg["preprocessing"]["numeric_features"] + noise_cols
    X, y, e = split_features_target(noisy, cfg["data"], cfg["preprocessing"])
    train_idx, _ = list(build_cv(cfg["cv"], e["purchase_date"]).split(X))[-1]
    rows = []
    for name, fs in methods.items():
        if not fs.get("enabled", False):
            continue
        start = time.time()
        pipe = _selection_pipeline(cfg["preprocessing"], fs, config["task"], seed).fit(X.iloc[train_idx], y.iloc[train_idx])
        names = pipe["prep"].get_feature_names_out()
        kept = pipe["select"].get_support()
        is_synth = np.array([n.startswith("numeric__noise_") for n in names])
        is_rn = np.array([n == "numeric__random_noise" for n in names])
        rows.append({"method": name, "inputs kept": int(kept.sum()), "of": len(kept),
                     f"synthetic noise kept (of {k_noise})": int((kept & is_synth).sum()),
                     "random_noise kept": bool((kept & is_rn).any()),
                     "real inputs kept": int((kept & ~is_synth & ~is_rn).sum()),
                     "seconds": round(time.time() - start, 1)})
    return pd.DataFrame(rows).set_index("method")


def selection_stability(dev: pd.DataFrame, config: dict, fs_config: dict, seed: int = 42):
    """
    Fits the selector on the training rows of every chronological fold. Returns (frequency,
    jaccard): how many folds kept each input, and the mean pairwise Jaccard similarity of the
    kept sets (1 = the same inputs in every fold).
    """
    X, y, e = split_features_target(dev, config["data"], config["preprocessing"])
    sets, names = [], None
    for train_idx, _ in build_cv(config["cv"], e["purchase_date"]).split(X):
        pipe = _selection_pipeline(config["preprocessing"], fs_config, config["task"], seed)
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        fold_names = pipe["prep"].get_feature_names_out()
        names = fold_names if names is None else names
        sets.append(set(fold_names[pipe["select"].get_support()]))
    pairs = [len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1:] if a | b]
    counts = pd.Series(0, index=pd.Index(sorted(set().union(*sets))), dtype=int)
    for s in sets:
        counts[list(s)] += 1
    counts.index = [n.split("__", 1)[-1] for n in counts.index]
    return counts.sort_values(ascending=False), float(np.mean(pairs))
