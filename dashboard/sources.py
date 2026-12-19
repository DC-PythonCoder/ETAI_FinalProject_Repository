"""Read everything the defence dashboard shows: run reports, curated tables, notebook images."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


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


@dataclass
class RegressionResult:
    run: str
    cv_rmse: float
    floor_rmse: float
    holdout_rmse: float
    holdout_mae: float
    holdout_r2: float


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


def parse_classification_report(path: Path) -> ClassificationResult:
    text = _read(path)
    run = _run_id(text, path)
    nested = _after(text, "Nested cross-validation", path, "nested CV metrics")
    f1 = _find(r"^f1\s+([\d.]+)\s+([\d.]+)", nested, path, "nested CV f1")
    auc = _find(r"^roc_auc\s+([\d.]+)\s+[\d.]+", nested, path, "nested CV roc_auc")
    floor = _find(r"^No-model floor.*?f1 = ([\d.]+)", text, path, "no-model floor f1")
    thr = _find(r"^Deployment threshold.*?:\s*([\d.]+)\s*\(F1", text, path, "deployment threshold")
    holdout = _after(text, "Internal chronological holdout", path, "holdout results")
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
    )


def parse_regression_report(path: Path) -> RegressionResult:
    text = _read(path)
    run = _run_id(text, path)
    floor = _find(r"^No-model floor.*?= (-?[\d.]+)", text, path, "no-model floor RMSE")
    cv = _find(r"^RMSE:\s*([\d.]+)", text, path, "out-of-fold RMSE")
    holdout = _after(text, "Internal chronological holdout", path, "holdout results")
    rmse = _find(r"^RMSE:\s*([\d.]+)", holdout, path, "holdout RMSE")
    mae = _find(r"^MAE:\s*([\d.]+)", holdout, path, "holdout MAE")
    r2 = _find(r"^R(?!MSE)\S{0,3}:\s*(-?[\d.]+)", holdout, path, "holdout R2")
    return RegressionResult(
        run=run,
        cv_rmse=float(cv.group(1)),
        floor_rmse=abs(float(floor.group(1))),
        holdout_rmse=float(rmse.group(1)),
        holdout_mae=float(mae.group(1)),
        holdout_r2=float(r2.group(1)),
    )
