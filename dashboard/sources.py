"""Read everything the defence dashboard shows: run reports, curated tables, notebook images."""
from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


class ReportError(ValueError):
    """A source file is missing or does not contain an expected field."""


@dataclass
class ClassificationResult:
    run: str
    f1: float
    f1_std: float
    roc_auc: float
    floor_f1: float
    deploy_threshold: float
    holdout_f1_returns: float
    holdout_confusion: tuple[int, int, int, int]  # tn, fp, fn, tp
    holdout_threshold: float = 0.5  # threshold the holdout matrix was computed at
    model: str = ""


@dataclass
class RegressionResult:
    run: str
    cv_rmse: float
    pooled_rmse: float
    floor_rmse: float
    holdout_rmse: float
    holdout_mae: float
    holdout_r2: float
    model: str = ""


def latest_report(folder: Path) -> Path:
    reports = sorted(Path(folder).glob("run_*.txt"))
    if not reports:
        raise ReportError(f"no run_*.txt report in {folder}")
    return reports[-1]


def _read(path: Path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        raise ReportError(f"{path}: cannot read report ({e})") from e


def _after(text: str, anchor: str, path: Path, field: str) -> str:
    """Text following the first line that starts with `anchor`."""
    m = re.search(rf"^{re.escape(anchor)}.*$", text, re.M)
    if not m:
        raise ReportError(f"{path}: missing '{anchor}' section (needed for {field})")
    return text[m.end():]


def _find(pattern: str, text: str, path: Path, field: str) -> re.Match:
    m = re.search(pattern, text, re.M)
    if not m:
        raise ReportError(f"{path}: missing field '{field}'")
    return m


def _run_id(text: str, path: Path) -> str:
    return _find(r"^Run:\s*(\S+)", text, path, "Run").group(1)


def _model(text: str, path: Path) -> str:
    return _find(r"^Model:\s*(\S+)", text, path, "Model").group(1)


# The screens describe these final models; a newer report from another model must not be shown under their names.
FINAL_MODELS = {"classification": "soft_voting", "regression": "random_forest"}


def check_final_models(clf: "ClassificationResult", reg: "RegressionResult") -> None:
    for task, result in (("classification", clf), ("regression", reg)):
        if result.model != FINAL_MODELS[task]:
            raise ReportError(
                f"newest {task} report (run {result.run}) is from model '{result.model}', but the dashboard "
                f"describes the final '{FINAL_MODELS[task]}' model: re-run the final configuration first"
            )


def parse_classification_report(path: Path) -> ClassificationResult:
    text = _read(path)
    run = _run_id(text, path)
    nested = _after(text, "Nested cross-validation", path, "nested CV metrics")
    f1 = _find(r"^f1\s+([\d.]+)\s+([\d.]+)", nested, path, "nested CV f1")
    auc = _find(r"^roc_auc\s+([\d.]+)\s+[\d.]+", nested, path, "nested CV roc_auc")
    floor = _find(r"^No-model floor.*?f1 = ([\d.]+)", text, path, "no-model floor f1")
    thr = _find(r"^Deployment threshold.*?:\s*([\d.]+)\s*\(F1", text, path, "deployment threshold")
    holdout = _after(text, "Internal chronological holdout", path, "holdout results")
    hthr = _find(r"^Classification evaluation .*threshold ([\d.]+)\)", holdout, path, "holdout threshold")
    t0 = _find(r"^true 0\s+(\d+)\s+(\d+)", holdout, path, "holdout confusion row 0")
    t1 = _find(r"^true 1\s+(\d+)\s+(\d+)", holdout, path, "holdout confusion row 1")
    ret = _find(r"^\s*1\.0\s+[\d.]+\s+[\d.]+\s+([\d.]+)\s+\d+", holdout, path, "holdout f1 for returns")
    return ClassificationResult(
        run=run,
        f1=float(f1.group(1)),
        f1_std=float(f1.group(2)),
        roc_auc=float(auc.group(1)),
        floor_f1=float(floor.group(1)),
        deploy_threshold=float(thr.group(1)),
        holdout_f1_returns=float(ret.group(1)),
        holdout_confusion=(int(t0.group(1)), int(t0.group(2)), int(t1.group(1)), int(t1.group(2))),
        holdout_threshold=float(hthr.group(1)),
        model=_model(text, path),
    )


def parse_regression_report(path: Path) -> RegressionResult:
    text = _read(path)
    run = _run_id(text, path)
    floor = _find(r"^No-model floor.*?= (-?[\d.]+)", text, path, "no-model floor RMSE")
    nested = _after(text, "Nested cross-validation", path, "regression nested CV")
    mean_fold = _find(r"^neg_root_mean_squared_error\s+(-?[\d.]+)\s+", nested, path, "mean fold RMSE")
    cv = _find(r"^RMSE:\s*([\d.]+)", text, path, "out-of-fold RMSE")
    holdout = _after(text, "Internal chronological holdout", path, "holdout results")
    rmse = _find(r"^RMSE:\s*([\d.]+)", holdout, path, "holdout RMSE")
    mae = _find(r"^MAE:\s*([\d.]+)", holdout, path, "holdout MAE")
    r2 = _find(r"^R(?!MSE)\S{0,3}:\s*(-?[\d.]+)", holdout, path, "holdout R2")
    return RegressionResult(
        run=run,
        cv_rmse=abs(float(mean_fold.group(1))),
        pooled_rmse=float(cv.group(1)),
        floor_rmse=abs(float(floor.group(1))),
        holdout_rmse=float(rmse.group(1)),
        holdout_mae=float(mae.group(1)),
        holdout_r2=float(r2.group(1)),
        model=_model(text, path),
    )


# --- curated tables, notebook images, dataset facts --------------------------------------

@dataclass
class DatasetFacts:
    train_rows: int
    test_rows: int
    returner_share: float


@dataclass
class DashboardData:
    facts: DatasetFacts
    clf: ClassificationResult
    reg: RegressionResult
    validation: pd.DataFrame
    classifiers: pd.DataFrame
    regressors: pd.DataFrame
    kaggle: pd.DataFrame
    segments: dict[str, int]
    purchases: pd.DataFrame
    images: dict[str, bytes]


# (notebook, cell, png index) of each image shown on the dashboard
IMAGES = {
    "shap_classifier": ("notebooks/04_explainability.ipynb", 4, 0),
    "shap_regression": ("notebooks/04_explainability.ipynb", 7, 0),
    "shap_spend_customer": ("notebooks/04_explainability.ipynb", 11, 0),
    "shap_customer": ("notebooks/04_explainability.ipynb", 10, 0),
    "calibration": ("notebooks/05_open_ended.ipynb", 3, 0),
}


def notebook_png(notebook: Path, cell: int, index: int = 0) -> bytes:
    notebook = Path(notebook)
    try:
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        outputs = cells[cell].get("outputs", [])
    except (OSError, ValueError, KeyError, IndexError) as e:
        raise ReportError(f"{notebook.name}: cannot read cell {cell} ({e})") from e
    pngs = [o["data"]["image/png"] for o in outputs if "image/png" in o.get("data", {})]
    if index >= len(pngs):
        raise ReportError(
            f"{notebook.name}: cell {cell} has no saved image #{index} "
            "(re-run the notebook and save it with outputs)"
        )
    data = pngs[index]
    return base64.b64decode("".join(data) if isinstance(data, list) else data)


def check_notebook_runs(path: Path, classification: str, regression: str) -> None:
    """Reject old plots even when both model families have the same names."""
    marker = f"Training runs {classification} / {regression}"
    cells = json.loads(_read(path))["cells"]
    for cell in cells:
        for output in cell.get("outputs", []):
            if marker in "".join(output.get("text", [])):
                return
    raise ReportError(f"Refresh {path.name} with the latest models and save its outputs.")


def load_table(name: str, data_dir: Path) -> pd.DataFrame:
    return pd.read_csv(Path(data_dir) / f"{name}.csv", comment="#")


def dataset_facts(train_csv: Path, test_csv: Path) -> DatasetFacts:
    train = pd.read_csv(train_csv, low_memory=False)
    test = pd.read_csv(test_csv, low_memory=False)
    return DatasetFacts(
        train_rows=len(train),
        test_rows=len(test),
        returner_share=float(train["repeat_purchase_90d"].dropna().mean()),
    )


def segment_counts(path: Path) -> dict[str, int]:
    return {str(k): int(v) for k, v in pd.read_csv(path)["segment"].value_counts().items()}


def load_all(repo: Path) -> DashboardData:
    repo = Path(repo)
    data_dir = repo / "dashboard" / "data"
    clf = parse_classification_report(latest_report(repo / "results" / "classification"))
    reg = parse_regression_report(latest_report(repo / "results" / "regression"))
    check_final_models(clf, reg)
    for name in {path for path, _, _ in IMAGES.values()}:
        check_notebook_runs(repo / name, clf.run, reg.run)
    purchases = pd.read_csv(repo / "results/open_ended/customer_segments.csv").set_index("ID")
    decisions = pd.read_csv(repo / "results/classification/classification_predictions.csv").set_index("ID")
    spend = pd.read_csv(repo / "results/regression/regression_predictions.csv").set_index("ID")
    expected = decisions.index[decisions.repeat_purchase_90d.eq(1)]
    if (not purchases.index.is_unique or not decisions.index.is_unique or not spend.index.is_unique
            or set(purchases.index) != set(decisions.index) or set(spend.index) != set(expected)
            or not decisions.repeat_probability.ge(clf.deploy_threshold).eq(decisions.repeat_purchase_90d).all()
            or not purchases.loc[decisions.index, "p_return"].sub(decisions.repeat_probability).abs().le(1e-8).all()
            or not purchases.loc[spend.index, "spend_if_returns"].sub(spend.spend_next_90d).abs().le(.00501).all()):
        raise ReportError("Predictions and segments disagree. Run both batch predictions and notebooks 04 and 05.")
    return DashboardData(
        facts=dataset_facts(repo / "data" / "train.csv", repo / "data" / "test.csv"),
        clf=clf,
        reg=reg,
        validation=load_table("validation_schemes", data_dir),
        classifiers=load_table("classifiers", data_dir),
        regressors=load_table("regressors", data_dir),
        kaggle=load_table("kaggle_history", data_dir),
        segments=segment_counts(repo / "results" / "open_ended" / "customer_segments.csv"),
        purchases=purchases.reset_index(),
        images={k: notebook_png(repo / nb, c, i) for k, (nb, c, i) in IMAGES.items()},
    )
