"""
Saving every training run to disk: one row in a scoreboard CSV and a full text report in
`results/<task>/run_<timestamp>.txt`, so runs can be compared after changing config.yaml.
"""
import os

import pandas as pd

from src.validation import cv_label


def save_scores(path: str, row: dict) -> pd.DataFrame:
    """Append one run to the CSV at `path` (created if needed) and return all runs."""
    runs = pd.read_csv(path, dtype={"run": str}) if os.path.exists(path) else pd.DataFrame()
    runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    runs.to_csv(path, index=False)
    return runs


def scoreboard(runs: pd.DataFrame, row: dict) -> str:
    """Runs comparable with `row` (same data, metric and CV scheme), best first, as text."""
    same = runs[(runs["data"] == row["data"]) & (runs["metric"] == row["metric"])]
    if "cv" in same.columns:
        same = same[same["cv"] == row["cv"]]
    return (same.sort_values("mean", ascending=False)
            [["run", "model", "tuned", "encoder", "scaler", "fs_method", "fs_k", "mean", "std", "untuned", "floor"]]
            .rename(columns={"mean": row["metric"]})
            .to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def save_run(results_dir: str, run: str, config: dict, report_text: str) -> str:
    """Write the run's settings and full report to `results_dir/run_<run>.txt`; return the path."""
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"run_{run}.txt")

    cv = config["cv"]
    tuning = config.get("tuning", {})
    tuning_line = (f"Optuna, {tuning['n_trials']} trials x {tuning['n_splits']} inner folds, nested CV, "
                   f"random_state={tuning['random_state']}" if tuning.get("enabled") else "off")
    header = (
        f"Run: {run}\n"
        f"Task: {config['task']}\n"
        f"Model: {config['model']['type']}  params={config['model'].get('params')}\n"
        f"Preprocessing: encoder={config['preprocessing']['encoder']}  "
        f"scaler={config['preprocessing']['scaler']}\n"
        f"CV: {cv['n_splits']} folds, {cv_label(cv)}\n"
        f"Metrics: {cv['metrics']}\n"
        f"Selection metric: {cv['selection_metric']}\n"
        f"Tuning: {tuning_line}\n"
        f"Internal holdout: latest {config['test_set']['size']:.0%} of purchases, "
        f"gap_days={config['test_set'].get('gap_days', 0)} (evaluated after model selection)\n"
        + "=" * 60 + "\n\n"
    )
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(header + report_text)
    return path
