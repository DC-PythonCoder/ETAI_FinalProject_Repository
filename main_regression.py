"""
Regression: how much will a returning customer spend in the 90 days after this purchase?

    python main_regression.py              train, evaluate and save the regressor
    python main_regression.py --predict    predict spend for the test purchases the classifier
                                           marked as returning (run main_classification.py
                                           --predict first; never retrains)

The regressor learns E[spend | customer returns]: it is trained only on purchases whose
customer actually returned and whose spend is known. At prediction time it is applied only
where the classifier predicts a return, so the two outputs stay coherent.
"""
import argparse
from datetime import datetime
from pathlib import Path

import joblib
import sklearn
import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone

from src.config import load_config
from src.data import load_data, load_new_data, load_training_data
from src.evaluate import build_scorers, cross_validate_pipeline, cv_report, regression_report
from src.features import split_features_target
from src.model import build_pipeline, selected_feature_names, search_space_for
from src.results import fit_diagnostics, load_artifact, save_run, save_scores, scoreboard
from src.tuning import nested_cross_validate, tune_pipeline, tuning_report
from src.validation import build_cv, chronological_holdout, cv_label


def known_returners(df: pd.DataFrame) -> pd.DataFrame:
    """
    Purchases usable for regression: the customer returned and the spend is known.
    Non-returners have no spend to learn, and a missing spend is never imputed
    (3,425 rows in the full cleaned training set).
    """
    return df.loc[df["repeat_purchase_90d"].eq(1) & df["spend_next_90d"].notna()].copy()


def predict_saved(config: dict) -> None:
    """Predict spend for the test purchases that the classifier predicted to return."""
    model = load_artifact(config)["pipeline"]
    df = load_new_data(config)
    X_new, _, _ = split_features_target(df, config["data"], config["preprocessing"])

    classification = load_data(config["data"]["classification_predictions"])
    if (not df["ID"].is_unique or not classification["ID"].is_unique
            or set(df["ID"]) != set(classification["ID"])):
        raise ValueError("Classification and test IDs do not match; "
                         "run `python main_classification.py --predict` first.")
    decisions = df["ID"].map(classification.set_index("ID")["repeat_purchase_90d"])
    if decisions.isna().any() or not decisions.isin([0, 1]).all():
        raise ValueError("Missing or invalid classification decisions.")

    returning = decisions.eq(1).to_numpy()
    spend = np.maximum(model.predict(X_new.loc[returning]), 0.0) if returning.any() else np.array([])
    predictions = pd.DataFrame({
        "ID": df.loc[returning, "ID"].to_numpy(),
        "repeat_purchase_90d": 1,
        "spend_next_90d": np.round(spend, 2),
    })

    path = Path(config["output"]["predictions"])
    path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(path, index=False)
    print(f"Saved {len(predictions)} regression predictions (predicted returners) to {path}")


def train(config: dict) -> None:
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_type = config["model"]["type"]
    seed = config.get("seed", 42)
    data_cfg, prep_cfg = config["data"], config["preprocessing"]

    df = load_training_data(config)
    print(f"Valid labelled purchases: {len(df)}")

    # The holdout is cut on all purchases (same dates as in classification), then
    # restricted to returners with known spend.
    dev_all, holdout_all, cutoff = chronological_holdout(
        df, config["test_set"]["size"], config["test_set"]["gap_days"], data_cfg["date_column"])
    X, y, _ = split_features_target(known_returners(df), data_cfg, prep_cfg)
    X_dev, y_dev, extras_dev = split_features_target(known_returners(dev_all), data_cfg, prep_cfg)
    X_hold, y_hold, _ = split_features_target(known_returners(holdout_all), data_cfg, prep_cfg)
    print(f"Returners with known spend: {len(X)} | development: {len(X_dev)} | "
          f"holdout from {cutoff.date()}: {len(X_hold)}")

    cv_cfg = config["cv"]
    cv = build_cv(cv_cfg, extras_dev["purchase_date"], seed=seed)
    metrics, selection_metric = cv_cfg["metrics"], cv_cfg["selection_metric"]
    scorers = build_scorers(metrics)
    n_jobs = cv_cfg.get("n_jobs", 1)
    print(f"Model: {model_type} | selection metric: {selection_metric} | "
          f"{cv_cfg['n_splits']} folds, {cv_label(cv_cfg)}")

    fs_cfg = config.get("feature_selection", {})
    pipeline = build_pipeline(prep_cfg, config["model"], fs_cfg, task="regression", seed=seed)

    # Baseline: predicts the training mean, on the same folds.
    floor_pipeline = build_pipeline(prep_cfg, {"type": "dummy", "params": {"strategy": "mean"}},
                                    {"enabled": False}, task="regression", seed=seed)
    floor_scores, _ = cross_validate_pipeline(floor_pipeline, X_dev, y_dev, cv,
                                              {selection_metric: scorers[selection_metric]},
                                              selection_metric, n_jobs, task="regression")
    fold_scores, oof_pred = cross_validate_pipeline(pipeline, X_dev, y_dev, cv, scorers,
                                                    selection_metric, n_jobs, task="regression")
    floor, untuned = floor_scores["validation"].mean(), fold_scores["validation"].mean()

    print("\nDefault hyperparameters (config.yaml)")
    print(f"  {selection_metric}: {untuned:.3f} ± {fold_scores['validation'].std(ddof=1):.3f}   "
          f"train-validation gap: {fold_scores['gap'].mean():+.3f}   no-model floor: {floor:.3f}")
    report = (f"Hyperparameters from config.yaml: {config['model'].get('params')}\n\n"
              + cv_report(fold_scores, metrics, selection_metric, "Cross-validation", cv_label(cv_cfg))
              + f"\n\nNo-model floor (dummy mean, same folds): {selection_metric} = {floor:.3f}")
    final_scores = fold_scores

    study = None
    tuning_cfg = config.get("tuning", {})
    tuning_enabled = tuning_cfg.get("enabled", False)
    if tuning_enabled:
        search_spaces = tuning_cfg.get("search_spaces") or {}
        if model_type not in search_spaces:
            raise ValueError(f"tuning is enabled but config.yaml has no tuning.search_spaces for "
                             f"'{model_type}'. Add one, or set tuning.enabled: false.")
        search_space = search_space_for(config["model"], search_spaces[model_type])
        if fs_cfg.get("method") == "rfe" and "select__k" in search_space:
            search_space["select__n_features_to_select"] = search_space.pop("select__k")
        if not fs_cfg.get("enabled", False) or fs_cfg.get("method", "kbest") not in ("kbest", "rfe"):
            search_space = {k: v for k, v in search_space.items() if not k.startswith("select__")}

        n_trials, tuning_seed = tuning_cfg["n_trials"], tuning_cfg["random_state"]
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        inner_cv = build_cv(cv_cfg, extras_dev["purchase_date"], n_splits=tuning_cfg["n_splits"], seed=tuning_seed)

        print(f"\nTuning ({n_trials} trials, nested CV) ... this takes a while", flush=True)
        final_scores, oof_pred = nested_cross_validate(
            pipeline, X_dev, y_dev, cv, inner_cv, scorers, selection_metric,
            search_space, n_trials, tuning_seed, n_jobs=n_jobs, task="regression")
        print(f"  {selection_metric}: {final_scores['validation'].mean():.3f} ± "
              f"{final_scores['validation'].std(ddof=1):.3f}   (honest estimate of the tuned model)")
        report += "\n\n" + cv_report(final_scores, metrics, selection_metric,
                                     "Nested cross-validation (the tuning procedure, estimated honestly)",
                                     cv_label(cv_cfg))

        pipeline, study = tune_pipeline(pipeline, X_dev, y_dev, inner_cv, scorers[selection_metric],
                                        search_space, n_trials, tuning_seed, n_jobs=n_jobs)
        print("  Chosen hyperparameters:")
        for name, value in study.best_params.items():
            shown = f"{value:.4g}" if isinstance(value, float) else value
            print(f"    {name.replace('model__', '').replace('regressor__', ''):<20s} {shown}")
        report += "\n\n" + tuning_report(study, final_scores, selection_metric)

    print(f"\nAll metrics ({'tuned model' if tuning_enabled else 'default hyperparameters'}, mean ± std)")
    for name in metrics:
        print(f"  {name:<30s} {final_scores[name].mean():.3f} ± {final_scores[name].std(ddof=1):.3f}")
    report += "\n\nOut-of-fold predictions:\n" + regression_report(y_dev, oof_pred)

    # Internal holdout: RMSE, MAE and R² on returners of the latest purchases.
    pipeline.fit(X_dev, y_dev)
    holdout_report = regression_report(y_hold, pipeline.predict(X_hold))
    print("\nInternal chronological holdout (actual returners):\n" + holdout_report)
    report += "\n\nInternal chronological holdout (actual returners):\n" + holdout_report

    selector = pipeline.named_steps["select"]
    if selector != "passthrough":
        names = pipeline[:-2].get_feature_names_out()
        kept = selected_feature_names(pipeline)
        selection_text = (f"Feature selection: {type(selector).__name__}, {len(kept)}/{len(names)} features retained\n"
                          + "\n".join(f"  - {n}" for n in kept))
        selected_k = len(kept)
    else:
        selection_text, selected_k = "Feature selection: disabled (all features retained).", "all"
    report += "\n\n" + selection_text

    row = {"run": run, "data": data_cfg["path"], "cv": cv_label(cv_cfg), "model": model_type,
           "tuned": tuning_enabled, "encoder": prep_cfg["encoder"], "scaler": prep_cfg["scaler"],
           "params": str(config["model"].get("params")),
           "tuned_params": str(study.best_params) if study is not None else "",
           "metric": selection_metric, "mean": final_scores["validation"].mean(),
           "fs_method": config.get("feature_selection", {}).get("method", "kbest") if selector != "passthrough" else "none",
           "fs_k": selected_k,
           "std": final_scores["validation"].std(ddof=1), "untuned": untuned, "floor": floor,
           "log_target": config["model"].get("log_target", False),
           **{f"fold_{i}": s for i, s in enumerate(final_scores["validation"], start=1)}}
    runs = save_scores(config["output"]["scoreboard"], row)
    board = scoreboard(runs, row)
    print(f"\nScoreboard (same data, metric and CV scheme; best first)\n{board}")
    report += f"\n\nScoreboard:\n{board}\n"

    # Final model: refitted on every returner with known spend. The 90-day gap only matters
    # for assessment; once the model is chosen, all labelled rows can be used.
    final_model = clone(pipeline).fit(X, y)
    model_path = Path(config["output"]["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"sklearn_version": sklearn.__version__, "run": run, "pipeline": final_model}, model_path)
    report += f"\nFinal regressor fitted on {len(X)} returning purchases with known spend.\n"
    print(f"Saved regressor: {model_path}")

    path = save_run(config["output"]["results_dir"], run, config, report)
    print(f"Full report: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--predict", action="store_true", help="predict test.csv with the saved models")
    args = parser.parse_args()

    config = load_config("regression", args.config)
    if args.predict:
        predict_saved(config)
    else:
        with fit_diagnostics():
            train(config)


if __name__ == "__main__":
    main()
