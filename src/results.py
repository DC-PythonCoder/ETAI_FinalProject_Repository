"""
Saving every training run to disk: one row in a scoreboard CSV and a full text report in
`results/<task>/run_<timestamp>.txt`, so runs can be compared after changing config.yaml.
"""
import os
from contextlib import contextmanager
import platform
import warnings
import joblib
from sklearn.exceptions import InconsistentVersionWarning
import sklearn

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
    model = config["model"]
    selection = config.get("feature_selection")
    if model["type"] == "soft_voting":
        selection = {member["name"]: member.get("feature_selection", "all")
                     for member in model["members"]}
    header = (
        f"Run: {run}\n"
        f"Task: {config['task']}\n"
        f"Runtime: Python {platform.python_version()}, scikit-learn {sklearn.__version__}\n"
        f"History: task-specific, fitted inside each fold\n"
        f"Configured feature selection before tuning: {selection}\n"
        f"Imputation: {config['preprocessing'].get('imputation')}\n"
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


@contextmanager
def fit_diagnostics():
    """Report each recurring fold diagnostic once, keeping unexpected warnings visible."""
    families = ("Features ", "invalid value encountered in divide", "All-NaN slice encountered",
                "Found n_features_to_select=", "k=", "[IterativeImputer] Early stopping")
    counts = {}
    with warnings.catch_warnings():
        show = warnings.showwarning

        def report(message, category, filename, lineno, file=None, line=None):
            prefix = next((p for p in families if str(message).startswith(p)), None)
            if prefix:
                counts[prefix] = counts.get(prefix, 0) + 1
                if counts[prefix] > 1:
                    return
            show(message, category, filename, lineno, file, line)

        warnings.showwarning = report
        yield
    if counts:
        print("Fold diagnostics (first example shown above):")
        for key, count in counts.items():
            print(f"  {key}... {count} occurrences")


def load_artifact(config):
    """Fail before scoring if a local model was saved with an incompatible sklearn."""
    path = config["output"]["model_path"]
    task = config["task"]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            artifact = joblib.load(path)
    except (InconsistentVersionWarning, FileNotFoundError) as error:
        raise RuntimeError(
            f"Missing or incompatible model at {path}. Install requirements.txt "
            f"and run python main_{task}.py with the same configuration."
        ) from error
    if artifact.get("sklearn_version") != sklearn.__version__:
        raise RuntimeError(f"Model at {path} needs retraining with python main_{task}.py")
    return artifact
