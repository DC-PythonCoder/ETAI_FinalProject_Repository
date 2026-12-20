"""
Classification: will the customer buy again within 90 days of this purchase?

    python main_classification.py              train, evaluate and save the classifier
    python main_classification.py --predict    predict test.csv with the saved classifier
                                               (writes the Kaggle submission; never retrains)

Training: load and clean train.csv -> lock the latest 20% as an internal holdout (90-day gap)
-> chronological CV on the development rows -> [optional: Optuna tuning, estimated with nested
CV] -> F1-optimal threshold from out-of-fold probabilities -> holdout evaluation
-> refit on all labelled rows; deployment threshold from a chronological CV over all labelled rows; save.
"""
import argparse
from datetime import datetime
from pathlib import Path

import joblib
import sklearn
import optuna
import pandas as pd
from sklearn.base import clone

from src.config import load_config
from src.data import load_data, load_new_data, load_training_data
from src.evaluate import (
    best_threshold, build_scorers, cross_validate_pipeline, cv_report, oof_classification_report,
)
from src.features import split_features_target
from src.model import build_pipeline, selected_feature_names
from src.results import fit_diagnostics, load_artifact, save_run, save_scores, scoreboard
from src.tuning import nested_cross_validate, tune_pipeline, tuning_report
from src.validation import build_cv, chronological_holdout, cv_label


def predict_saved(config: dict) -> None:
    """Predict every purchase in test.csv with the saved classifier and write two CSV files."""
    artifact = load_artifact(config)
    df = load_new_data(config)
    X_new, _, _ = split_features_target(df, config["data"], config["preprocessing"])

    probabilities = artifact["pipeline"].predict_proba(X_new)[:, 1]
    results = pd.DataFrame({
        "ID": df[config["data"]["id_column"]].to_numpy(),
        "repeat_purchase_90d": (probabilities >= artifact["threshold"]).astype(int),
        "repeat_probability": probabilities,
    })
    if results["ID"].duplicated().any():
        raise ValueError("Duplicate IDs in test.csv")

    path = Path(config["output"]["predictions"])
    path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(path, index=False)

    # Kaggle file: exactly the IDs and order of sample_submission.csv
    sample = load_data(config["data"]["sample_submission"])
    if len(sample) != len(results) or set(sample["ID"]) != set(results["ID"]):
        raise ValueError("Test IDs do not match sample_submission.csv")
    kaggle = sample[["ID"]].copy()
    kaggle["repeat_purchase_90d"] = kaggle["ID"].map(results.set_index("ID")["repeat_purchase_90d"]).astype(int)

    kaggle_path = Path(config["output"]["kaggle"])
    kaggle_path.parent.mkdir(parents=True, exist_ok=True)
    kaggle.to_csv(kaggle_path, index=False)

    print(f"Saved {len(results)} classification predictions to {path}")
    print(f"Saved Kaggle submission to {kaggle_path} "
          f"(threshold {artifact['threshold']:.2f}, {kaggle['repeat_purchase_90d'].mean():.1%} predicted to return)")


def train(config: dict) -> None:
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_type = config["model"]["type"]
    seed = config.get("seed", 42)
    data_cfg, prep_cfg = config["data"], config["preprocessing"]

    df = load_training_data(config)
    X, y, extras_all = split_features_target(df, data_cfg, prep_cfg)
    print(f"Valid labelled purchases: {len(df)}")

    dev_df, holdout_df, cutoff = chronological_holdout(
        df, config["test_set"]["size"], config["test_set"]["gap_days"], data_cfg["date_column"])
    X_dev, y_dev, extras_dev = split_features_target(dev_df, data_cfg, prep_cfg)
    X_hold, y_hold, _ = split_features_target(holdout_df, data_cfg, prep_cfg)

    cv_cfg = config["cv"]
    cv = build_cv(cv_cfg, extras_dev["purchase_date"], seed=seed)
    metrics, selection_metric = cv_cfg["metrics"], cv_cfg["selection_metric"]
    scorers = build_scorers(metrics)
    n_jobs = cv_cfg.get("n_jobs", 1)
    print(f"Model: {model_type} | selection metric: {selection_metric} | "
          f"{cv_cfg['n_splits']} folds, {cv_label(cv_cfg)}")
    print(f"Development: {len(X_dev)} rows | holdout from {cutoff.date()}: {len(X_hold)} rows (locked)")

    fs_cfg = config.get("feature_selection", {})
    pipeline = build_pipeline(prep_cfg, config["model"], fs_cfg, task="classification", seed=seed)

    # Baseline: always predicts the majority class, on the same folds.
    floor_pipeline = build_pipeline(prep_cfg, {"type": "dummy"}, seed=seed)
    floor_scores, _ = cross_validate_pipeline(floor_pipeline, X_dev, y_dev, cv,
                                              {selection_metric: scorers[selection_metric]},
                                              selection_metric, n_jobs)
    fold_scores, oof_proba = cross_validate_pipeline(pipeline, X_dev, y_dev, cv, scorers,
                                                     selection_metric, n_jobs)
    floor, untuned = floor_scores["validation"].mean(), fold_scores["validation"].mean()

    print("\nDefault hyperparameters (config.yaml)")
    print(f"  {selection_metric}: {untuned:.3f} ± {fold_scores['validation'].std(ddof=1):.3f}   "
          f"train-validation gap: {fold_scores['gap'].mean():+.3f}   no-model floor: {floor:.3f}")
    report = (f"Hyperparameters from config.yaml: {config['model'].get('params')}\n\n"
              + cv_report(fold_scores, metrics, selection_metric, "Cross-validation", cv_label(cv_cfg))
              + f"\n\nNo-model floor (dummy, same folds): {selection_metric} = {floor:.3f}")
    final_scores = fold_scores

    study = None
    tuning_cfg = config.get("tuning", {})
    tuning_enabled = tuning_cfg.get("enabled", False)
    if tuning_enabled:
        search_spaces = tuning_cfg.get("search_spaces") or {}
        if model_type not in search_spaces:
            raise ValueError(f"tuning is enabled but config.yaml has no tuning.search_spaces for "
                             f"'{model_type}'. Add one, or set tuning.enabled: false.")
        search_space = dict(search_spaces[model_type])
        if fs_cfg.get("method") == "rfe" and "select__k" in search_space:
            search_space["select__n_features_to_select"] = search_space.pop("select__k")
        if not fs_cfg.get("enabled", False) or fs_cfg.get("method", "kbest") not in ("kbest", "rfe"):
            search_space = {k: v for k, v in search_space.items() if not k.startswith("select__")}

        n_trials, tuning_seed = tuning_cfg["n_trials"], tuning_cfg["random_state"]
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        inner_cv = build_cv(cv_cfg, extras_dev["purchase_date"], n_splits=tuning_cfg["n_splits"], seed=tuning_seed)

        print(f"\nTuning ({n_trials} trials, nested CV) ... this takes a while", flush=True)
        final_scores, oof_proba = nested_cross_validate(
            pipeline, X_dev, y_dev, cv, inner_cv, scorers, selection_metric,
            search_space, n_trials, tuning_seed, task="classification", n_jobs=n_jobs)
        print(f"  {selection_metric}: {final_scores['validation'].mean():.3f} ± "
              f"{final_scores['validation'].std(ddof=1):.3f}   (honest estimate of the tuned model)")
        report += "\n\n" + cv_report(final_scores, metrics, selection_metric,
                                     "Nested cross-validation (the tuning procedure, estimated honestly)",
                                     cv_label(cv_cfg))

        # The hyperparameters that are kept: the same procedure, once, on all development rows.
        pipeline, study = tune_pipeline(pipeline, X_dev, y_dev, inner_cv, scorers[selection_metric],
                                        search_space, n_trials, tuning_seed, n_jobs=n_jobs)
        print("  Chosen hyperparameters:")
        for name, value in study.best_params.items():
            shown = f"{value:.4g}" if isinstance(value, float) else value
            print(f"    {name.replace('model__', ''):<28s} {shown}")
        report += "\n\n" + tuning_report(study, final_scores, selection_metric)

    # Decision threshold for F1 (the Kaggle metric), chosen on development out-of-fold
    # probabilities only; the holdout is not used. After tuning, the nested-CV probabilities
    # come from fold-specific hyperparameters, so the threshold is chosen on a CV of the
    # final hyperparameters instead (same folds).
    thr_cfg = config.get("threshold", {})
    if tuning_enabled:
        _, oof_proba = cross_validate_pipeline(pipeline, X_dev, y_dev, cv,
                                               {selection_metric: scorers[selection_metric]},
                                               selection_metric, n_jobs)
    if thr_cfg.get("optimize", True):
        threshold, oof_f1 = best_threshold(y_dev, oof_proba, tuple(thr_cfg.get("grid", (0.10, 0.90, 0.01))))
        print(f"\nF1-optimal threshold (out-of-fold): {threshold:.2f}  (F1 {oof_f1:.3f})")
        report += (f"\n\nThreshold optimisation on development out-of-fold probabilities:\n"
                   f"Best threshold: {threshold:.2f}\nF1 at this threshold: {oof_f1:.3f}\n")
    else:
        threshold = float(thr_cfg.get("default", 0.5))

    print(f"\nAll metrics ({'tuned model' if tuning_enabled else 'default hyperparameters'}, mean ± std)")
    for name in metrics:
        print(f"  {name:<18s} {final_scores[name].mean():.3f} ± {final_scores[name].std(ddof=1):.3f}")
    report += ("\n\nOut-of-fold predictions (final hyperparameters):\n"
               + oof_classification_report(y_dev, oof_proba, threshold))

    # Internal holdout: model fitted on the development rows, scored once on the latest purchases.
    pipeline.fit(X_dev, y_dev)
    holdout_report = oof_classification_report(y_hold, pipeline.predict_proba(X_hold)[:, 1], threshold)
    print("\nInternal chronological holdout:\n" + holdout_report)
    report += "\n\nInternal chronological holdout:\n" + holdout_report

    selector = pipeline.named_steps["select"] if hasattr(pipeline, "named_steps") else "passthrough"
    if not hasattr(pipeline, "named_steps"):
        selection_text = "Ensemble members:\n" + "\n".join(
            f"  {name}: {type(m.named_steps['model']).__name__}, "
            + (f"{type(m.named_steps['select']).__name__} keeps {len(selected_feature_names(m))} of "
               f"{len(m[:-2].get_feature_names_out())} inputs: " + ", ".join(selected_feature_names(m))
               if m.named_steps['select'] != 'passthrough' else "all inputs")
            for name, m in pipeline.named_estimators_.items())
        selected_k = "members"
    elif selector != "passthrough":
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
           "fs_method": (config.get("feature_selection", {}).get("method", "kbest") if selected_k not in ("all", "members")
                         else selected_k), "fs_k": selected_k,
           "std": final_scores["validation"].std(ddof=1), "untuned": untuned, "floor": floor,
           "threshold": threshold,
           **{f"fold_{i}": s for i, s in enumerate(final_scores["validation"], start=1)}}
    runs = save_scores(config["output"]["scoreboard"], row)
    board = scoreboard(runs, row)
    print(f"\nScoreboard (same data, metric and CV scheme; best first)\n{board}")
    report += f"\n\nScoreboard:\n{board}\n"

    # Final model for test predictions: the chosen pipeline refitted on every labelled purchase.
    # Its threshold comes from a chronological CV over ALL labelled purchases (same model,
    # same rule as above), so it also reflects the most recent period, where the return rate
    # is higher. The holdout report above keeps the development-only threshold.
    final_threshold = threshold
    if thr_cfg.get("optimize", True):
        cv_all = build_cv(cv_cfg, extras_all["purchase_date"], seed=seed)
        _, oof_all = cross_validate_pipeline(pipeline, X, y, cv_all,
                                             {selection_metric: scorers[selection_metric]}, selection_metric, n_jobs)
        final_threshold, final_f1 = best_threshold(y, oof_all, tuple(thr_cfg.get("grid", (0.10, 0.90, 0.01))))
        print(f"Deployment threshold (CV on all labelled purchases): {final_threshold:.2f}  (F1 {final_f1:.3f})")
        report += (f"\nDeployment threshold, F1-optimal on out-of-fold probabilities of a chronological CV "
                   f"over all {len(X)} labelled purchases: {final_threshold:.2f} (F1 {final_f1:.3f})\n")

    final_model = clone(pipeline).fit(X, y)
    model_path = Path(config["output"]["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"sklearn_version": sklearn.__version__, "run": run, "pipeline": final_model, "threshold": final_threshold}, model_path)
    report += f"\nFinal classifier fitted on all {len(X)} valid labelled purchases.\n"
    print(f"Saved classifier: {model_path}")

    path = save_run(config["output"]["results_dir"], run, config, report)
    print(f"Full report: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--predict", action="store_true", help="predict test.csv with the saved model")
    args = parser.parse_args()

    config = load_config("classification", args.config)
    if args.predict:
        predict_saved(config)
    else:
        with fit_diagnostics():
            train(config)


if __name__ == "__main__":
    main()
