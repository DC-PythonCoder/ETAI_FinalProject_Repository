"""
Entry point: `python main.py`.

load config -> load and clean data -> drop duplicate rows (training only) -> features/target
-> lock the test set -> cross-validate the pipeline on the development set
-> [if tuning is enabled: nested CV of the tuning procedure, then tuning on all development rows]
-> out-of-fold classification and fairness reports -> refit on all development rows -> save the report
"""
import optuna
from sklearn.pipeline import Pipeline
import yaml
from datetime import datetime
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from src.data import load_data
from src.preprocessing import clean_dataset, drop_duplicate_rows, split_features_target
from src.preprocessing import drop_invalid_training_rows, chronological_holdout

from src.model import build_pipeline
from src.evaluate import build_scorers, cross_validate_pipeline, cv_report, oof_classification_report
from src.tuning import tune_pipeline, nested_cross_validate, tuning_report
from src.results import save_run, save_scores
from sklearn.model_selection import StratifiedKFold

from sklearn.metrics import f1_score
"""
One distinction: scikit-learn's built-in f1 scorer uses a 0.5 threshold during Optuna tuning. The new threshold optimization happens afterward, 
so Optuna does not jointly optimize the threshold and hyperparameters. That is acceptable as a baseline, though joint or nested threshold tuning 
would be a more rigorous future improvement.
"""


def load_config(path='config_classification.yaml'):
    with open(path, encoding='utf-8') as handle:
        return yaml.safe_load(handle)



def predict_saved(config, input_json=None):
    """It loads the model that we previously trained, applies the normal preprocessing to 
    the 986 test purchases, predicts whether each customer will return, and saves two CSV files.
    It never calls .fit(), so there is no retraining."""

    # Load the already-trained classifier
    artifact = joblib.load(config["output"]["model_path"])

    # Load either test.csv or one individual purchase
    if input_json is not None:
        with open(input_json, encoding="utf-8") as f:
            raw = pd.DataFrame([json.load(f)])
    else:
        raw = load_data(config["data"]["new_path"])

    # Apply the same cleaning used during training
    df = clean_dataset(raw, config["diagnostics"])

    if len(df) != len(raw):
        raise ValueError("Prediction cleaning changed the row count.")

    # Ensure the required feature columns exist
    features = (
        config["preprocessing"]["numeric_features"]
        + config["preprocessing"]["categorical_features"]
    )

    for col in features:
        if col not in df.columns:
            if input_json is None:
                raise ValueError(f"Missing test feature: {col}")
            df[col] = np.nan

    X_new, _, _ = split_features_target(
        df, config["data"], config["preprocessing"]
    )

    # Predict using the saved pipeline
    probabilities = artifact["pipeline"].predict_proba(X_new)[:, 1]
    predictions = (
        probabilities >= artifact["threshold"]
    ).astype(int)

    # Individual purchase prediction
    if input_json is not None:
        print(json.dumps({
            "repeat_probability": float(probabilities[0]),
            "repeat_purchase_90d": int(predictions[0])
        }, indent=2))
        return

    # Save all classification predictions
    results = pd.DataFrame({
        "ID": df[config["data"]["id_column"]].to_numpy(),
        "repeat_purchase_90d": predictions,
        "repeat_probability": probabilities,
    })

    if results["ID"].duplicated().any():
        raise ValueError("Duplicate IDs in test.csv")

    path = Path(config["output"]["predictions"])
    path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(path, index=False)

    # Create the exact Kaggle submission
    sample = load_data(config["data"]["sample_submission"])

    if (
        len(sample) != len(results)
        or not sample["ID"].is_unique
        or set(sample["ID"]) != set(results["ID"])
    ):
        raise ValueError("Test IDs do not match sample_submission.csv")

    kaggle = sample[["ID"]].copy()
    kaggle["repeat_purchase_90d"] = (
        kaggle["ID"]
        .map(results.set_index("ID")["repeat_purchase_90d"])
        .astype(int)
    )

    kaggle_path = Path(config["output"]["kaggle"])
    kaggle_path.parent.mkdir(parents=True, exist_ok=True)
    kaggle.to_csv(kaggle_path, index=False)

    print(f"Saved {len(results)} classification predictions.")
    print(f"Saved Kaggle submission to {kaggle_path}")


def main():

    # When you run python main.py --predict, Python executes predict_saved() and then encounters 
    # return, so it never reaches the training code below.
    # Without --predict, the condition is false and your existing training pipeline runs normally.
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="config_classification.yaml"
    )
    parser.add_argument(
        "--predict",
        action="store_true"
    )
    parser.add_argument(
        "--input-json"
    )
    args = parser.parse_args()
    config = load_config(args.config)
    # If predicting, load the saved model and stop here.
    if args.predict or args.input_json:
        predict_saved(config, args.input_json)
        return
    # Otherwise, execute the normal training pipeline.
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_type = config["model"]["type"]


    # load + diagnose-and-clean (week 3): nothing here is learned from the data, so it's
    # safe to run on the whole dataset -- see src/preprocessing.py
    df_raw = load_data(config["data"]["path"])
    df_clean = clean_dataset(df_raw, config["diagnostics"])          # row-preserving: also safe for new data
    # training data only: the same person must not count twice, or sit in both dev and test
    # Remove invalid training purchases only.
    df_clean = drop_invalid_training_rows(
        df_clean, config["diagnostics"])
    df_clean = drop_duplicate_rows(df_clean, config["data"]["id_column"])
    # This ensures duplicate purchase IDs are checked correctly

    # Sort chronologically for validation.
    df_clean = df_clean.sort_values(
        "purchase_date", kind="stable")
    
    print(f"After cleaning: {df_clean.shape}")

    X, y, extras = split_features_target(
        df_clean,
        config["data"],
        config["preprocessing"],
    )

    # train/test splitting block
    dev_df, test_df, cutoff = chronological_holdout(
    df_clean,
    config["test_set"]["size"],
    config["test_set"]["gap_days"],
    )
    X_dev, y_dev, extras_dev = split_features_target(
        dev_df, config["data"], config["preprocessing"]
    )
    X_test, y_test, extras_test = split_features_target(
        test_df, config["data"], config["preprocessing"]
    )

     # a fixed random_state = the same folds on every run and for every model, so comparing
    # two models' fold scores is a like-for-like (paired) comparison
    cv_config = config["cv"]
    shuffle = cv_config.get("shuffle", True)
    cv = StratifiedKFold(n_splits=cv_config["n_splits"], shuffle=shuffle,
                         random_state=cv_config.get("random_state") if shuffle else None)
    metrics = cv_config["metrics"]
    selection_metric = cv_config["selection_metric"]
    scorers = build_scorers(metrics)
    n_jobs = cv_config.get("n_jobs", 1)
    print(f"Model: {model_type}   |   selection metric: {selection_metric}   |   "
          f"{cv_config['n_splits']}-fold CV")
    print(f"Data:  {len(X_dev)} development rows   |   {len(X_test)} test rows locked away (not used)")

    fs_config = config.get("feature_selection", {})

    pipeline = build_pipeline(
        config["preprocessing"],
        config["model"],
        fs_config
    )

    floor_pipeline = build_pipeline(config["preprocessing"], {"type": "dummy"})
    floor_scores, _ = cross_validate_pipeline(floor_pipeline, X_dev, y_dev, cv,
                                              {selection_metric: scorers[selection_metric]}, selection_metric, n_jobs)
    fold_scores, oof_proba = cross_validate_pipeline(pipeline, X_dev, y_dev, cv, scorers, selection_metric, n_jobs)
    floor, untuned = floor_scores["validation"].mean(), fold_scores["validation"].mean()

    print("\nDefault hyperparameters (config.yaml)")
    print(f"  {selection_metric}: {untuned:.3f} ± {fold_scores['validation'].std(ddof=1):.3f}   "
          f"train-validation gap: {fold_scores['gap'].mean():+.3f}   no-model floor: {floor:.3f}")
    report = (f"Hyperparameters from config.yaml: {config['model'].get('params')}\n\n"
              + cv_report(fold_scores, metrics, selection_metric, "Cross-validation")
              + f"\n\nNo-model floor (dummy, same folds): {selection_metric} = {floor:.3f}")
    final_scores = fold_scores

    study = None
    tuning_config = config.get("tuning", {})
    tuning_enabled = tuning_config.get("enabled", False)
    if tuning_enabled:
        search_spaces = tuning_config.get("search_spaces") or {}
        if model_type not in search_spaces:
            raise ValueError(f"tuning is enabled but config.yaml has no tuning.search_spaces for "
                             f"'{model_type}'. Add one, or set tuning.enabled: false.")
    
        search_space = dict(search_spaces[model_type])
        if not fs_config.get("enabled", False):
            search_space = {
                name: spec for name, spec in search_space.items()
                if not name.startswith("select__")
            }

        n_trials = tuning_config["n_trials"]
        tuning_seed = tuning_config["random_state"]
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        inner_cv = StratifiedKFold(n_splits=tuning_config["n_splits"], shuffle=True, random_state=tuning_seed)

        # Honest estimate on the same outer folds; its out-of-fold predictions feed the reports.
        print(f"\nTuning ({n_trials} trials, nested CV) ... this takes a while", flush=True)
        final_scores, oof_proba = nested_cross_validate(
            pipeline, X_dev, y_dev, cv, inner_cv, scorers, selection_metric,
            search_space, n_trials, tuning_seed, task="classification", n_jobs=n_jobs)
        
        print(f"  {selection_metric}: {final_scores['validation'].mean():.3f} ± "
              f"{final_scores['validation'].std(ddof=1):.3f}   (honest estimate of the tuned model)")
        report += "\n\n" + cv_report(final_scores, metrics, selection_metric,
                                     "Nested cross-validation (the tuning procedure, estimated honestly)")

        # The hyperparameters that are kept: the same procedure, once, on all development rows.
        pipeline, study = tune_pipeline(pipeline, X_dev, y_dev, inner_cv, scorers[selection_metric],
                                        search_space, n_trials, tuning_seed, n_jobs=n_jobs)
        print("  Chosen hyperparameters:")
        for name, value in study.best_params.items():
            print(f"    {name.replace('model__', ''):<20s} {value:.4g}" if isinstance(value, float)
                  else f"    {name.replace('model__', ''):<20s} {value}")
        report += "\n\n" + tuning_report(study, final_scores, selection_metric)

####################################################

    # The code compares thresholds from 0.10 to 0.90 and selects 
    # whichever produces the highest F1 on the development out-of-fold predictions.
    # Optimize the classification threshold for Kaggle's F1-score.
    # Uses development out-of-fold predictions, never the holdout.
    thresholds = np.arange(0.10, 0.91, 0.01)

    f1_scores = [
        f1_score(y_dev, oof_proba >= t, zero_division=0)
        for t in thresholds
    ]

    best_idx = int(np.argmax(f1_scores))
    best_threshold = float(thresholds[best_idx])
    best_f1 = float(f1_scores[best_idx])

    print(f"\nBest classification threshold: {best_threshold:.2f}")
    print(f"Development OOF F1 at this threshold: {best_f1:.3f}")

    report += (
        f"\n\nThreshold optimization (development OOF):\n"
        f"Best threshold: {best_threshold:.2f}\n"
        f"F1 at selected threshold: {best_f1:.3f}\n"
    )


####################################################

    print(f"\nAll metrics ({'tuned model' if tuning_enabled else 'default hyperparameters'}, mean ± std)")
    for name in metrics:
        print(f"  {name:<18s} {final_scores[name].mean():.3f} ± {final_scores[name].std(ddof=1):.3f}")

    #No fairness report
    report += "\n\n" + oof_classification_report(
    y_dev,
    oof_proba,
    threshold=best_threshold,
)

    pipeline.fit(X_dev, y_dev)

    # This evaluates the development-trained classifier on the latest 20% of training purchases.
    holdout_proba = pipeline.predict_proba(X_test)[:, 1]

    report += "\n\nInternal chronological holdout:\n"

    #This applies the threshold selected using the development data to the 
    # untouched chronological holdout.
    report += oof_classification_report(
        y_test,
        holdout_proba,
        threshold=best_threshold,
    )

    selector = pipeline.named_steps["select"]

    if selector != "passthrough":
        feature_names = pipeline.named_steps["prep"].get_feature_names_out()
        selected_features = feature_names[selector.get_support()].tolist()

        selection_text = (
            f"Feature selection: ANOVA F-test, "
            f"{len(selected_features)}/{len(feature_names)} features retained\n"
            + "\n".join(f"  - {name}" for name in selected_features)
        )

        selected_k = selector.k
    else:
        selection_text = "Feature selection: disabled (all features retained)."
        selected_k = "all"

    print("\n" + selection_text)
    report += "\n\n" + selection_text

    refit = (
    f"Development model: {model_type} fitted on "
    f"{len(X_dev)} development rows for holdout evaluation.")
    report += "\n" + refit + "\n"

    row = {"run": run, "data": config["data"]["path"], "model": model_type, "tuned": tuning_enabled,
           "encoder": config["preprocessing"]["encoder"], "scaler": config["preprocessing"]["scaler"],
           "params": str(config["model"].get("params")), "tuned_params": str(study.best_params) if study is not None else "",
           "metric": selection_metric, "mean": final_scores["validation"].mean(),
           "fs_method": "anova_f" if selector != "passthrough" else "none",
           "fs_k": selected_k,
           "std": final_scores["validation"].std(ddof=1), "untuned": untuned, "floor": floor,
           **{f"fold_{i}": score for i, score in enumerate(final_scores["validation"], start=1)}}
    runs = save_scores(config.get("output", {}).get("scoreboard", "results/runs.csv"), row)
    same = runs[(runs["data"] == row["data"]) & (runs["metric"] == selection_metric)]
    board = (same.sort_values("mean", ascending=False)
             [["run", "model", "tuned", "encoder", "scaler", "fs_method", "fs_k", "mean", "std", "untuned", "floor"]]
             .rename(columns={"mean": selection_metric})
             .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nScoreboard (runs on the same data and metric; best first)\n{board}")
    report += f"\nScoreboard:\n{board}\n"

    # Final model trained on all valid labelled purchases.
    # For deployment and Kaggle predictions, we want to refit the chosen model on all valid labelled 
    # training purchases after evaluating it.
    final_model = clone(pipeline)
    final_model.fit(X, y)
    model_path = Path(config["output"]["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": final_model,
            "threshold": best_threshold,
        },
        model_path,
    )
    report += (
        f"\nFinal classifier fitted on all {len(X)} "
        f"valid training purchases.\n"
    )
    print(f"Saved classifier: {model_path}")

    path = save_run(config.get("output", {}).get("results_dir", "results"), run, config, report)
    print(f"\n{refit}\nFull report (per-fold tables, tuning, confusion matrix, fairness): {path}")


if __name__ == "__main__":
    main()

# How to run:
# 1. Normal training
# Train, cross-validate, optionally tune, evaluate and save the model
# python main_classification.py --config config_classification.yaml
# This runs the full existing training procedure and creates classifier.joblib.

# 2. Prediction on test.csv
# Predict all 986 test observations using the saved model
# python main_classification.py --config config_classification.yaml --predict
# No cross-validation or training. Generates the Kaggle submission and classification predictions.