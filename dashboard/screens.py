"""The 9 defence sections, built from DashboardData."""
from __future__ import annotations

import base64
import json
import math
from dataclasses import dataclass, field
from html import escape

from dashboard.charts import ACCENT, GREY, INK, TINT, bar_chart, confusion_matrix, paired_bar_chart, score_line_chart
from dashboard.sources import DashboardData

NAMES = {
    "random_forest": "Random forest",
    "oblique_random_forest": "Oblique random forest",
    "adaboost": "AdaBoost",
    "logistic_regression": "Logistic regression",
    "xgboost": "XGBoost",
    "hist_gradient_boosting": "Hist gradient boosting",
    "gradient_boosting": "Gradient boosting",
    "naive_bayes": "Naive Bayes",
    "decision_tree": "Decision tree",
    "extra_trees": "Extra trees",
    "ridge": "Ridge",
}


@dataclass
class BigNumber:
    value: str
    label: str


@dataclass
class Screen:
    key: str
    title: str
    headline: str
    numbers: list[BigNumber]
    visuals: list[str]
    note: str = ""


def img_tag(png: bytes, alt: str) -> str:
    data = base64.b64encode(png).decode("ascii")
    return f'<img src="data:image/png;base64,{data}" alt="{escape(alt)}">'


def _names(models) -> list[str]:
    return [NAMES.get(m, m) for m in models]


def _flow() -> str:
    boxes = [("purchase", "a new purchase"), ("P(return) ≥ threshold?", "classifier"),
             ("spend in 90 days", "regressor, only if yes")]
    parts = []
    for i, (main, sub) in enumerate(boxes):
        x = 10 + i * 265
        fill = TINT if i else "#eef0f3"
        parts.append(f'<rect x="{x}" y="40" width="230" height="110" rx="10" fill="{fill}"/>')
        parts.append(f'<text x="{x + 115}" y="92" font-size="21" font-weight="600" '
                     f'text-anchor="middle" fill="{INK}">{escape(main)}</text>')
        parts.append(f'<text x="{x + 115}" y="122" font-size="16" text-anchor="middle" '
                     f'fill="{GREY}">{escape(sub)}</text>')
        if i < 2:
            ax = x + 236
            parts.append(f'<path d="M{ax} 95 h22 m-8 -8 l8 8 l-8 8" stroke="{ACCENT}" '
                         f'stroke-width="3" fill="none"/>')
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 180" width="100%" role="img" '
            'aria-label="Two-stage prediction" style="font-family: inherit">' + "".join(parts) + "</svg>")


def _cleaning_list() -> str:
    items = [
        "Placeholder text such as “?”, “-”, “n/a” → missing",
        "Negative elapsed times and amounts → missing",
        "Missing average purchase value rebuilt using total spend ÷ count. Inconsistent means, maxima and 365-day totals checked against the same purchase.",
        "Imputation, encoding and scaling fitted inside each training fold only",
        "Test rows are never dropped: every test purchase gets a prediction",
    ]
    return '<ul class="facts">' + "".join(f"<li>{escape(i)}</li>" for i in items) + "</ul>"


EXPLORER_COLUMNS = [("ID", "Purchase"), ("customer_id", "Customer"), ("p_return", "P(return)"),
                    ("spend_if_returns", "Spend if returns (€)"), ("expected_spend", "Expected spend (€)"),
                    ("segment", "Segment")]


def _cell(v, digits=None):
    if isinstance(v, float) and math.isnan(v):
        return None
    if digits is None:
        return v if isinstance(v, str) else int(v)
    return round(float(v), digits)


def explorer_html(purchases) -> str:
    """Table skeleton + embedded rows; page.py's script fills, filters, sorts and pages it."""
    rows = [
        [_cell(r.ID), _cell(r.customer_id), _cell(r.p_return, 3), _cell(r.spend_if_returns, 0),
         _cell(r.expected_spend, 0), str(r.segment)]
        for r in purchases.itertuples(index=False)
    ]
    data = json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")
    head = "".join(f'<th data-col="{i}" tabindex="0">{escape(label)}</th>'
                   for i, (_, label) in enumerate(EXPLORER_COLUMNS))
    return (
        '<div class="explorer">'
        '<div class="ex-controls"><div class="chips" role="group" aria-label="Segment"></div>'
        '<input class="ex-search" type="search" placeholder="Search purchase or customer ID" '
        'aria-label="Search purchase or customer ID"></div>'
        f'<table class="ex-table"><thead><tr>{head}</tr></thead><tbody></tbody></table>'
        '<div class="ex-pager"><button type="button" class="ex-prev">← Previous</button>'
        '<span class="ex-info"></span><button type="button" class="ex-next">Next →</button></div>'
        f'<script type="application/json" id="purchases-data">{data}</script>'
        "</div>"
    )


def build_screens(d: DashboardData) -> list[Screen]:
    clf, reg, f = d.clf, d.reg, d.facts
    val = d.validation
    xgb = val[val.model == "xgboost"].iloc[0]
    optimism = xgb.stratified - xgb.chronological
    regs = d.regressors[d.regressors.model != "ridge"]
    ridge = d.regressors[d.regressors.model == "ridge"].iloc[0]
    segs = sorted(d.segments.items(), key=lambda kv: -kv[1])
    k = d.kaggle
    best = k.loc[k.score.idxmax()]
    baseline = k[k.label.str.contains("baseline", case=False)].iloc[0]

    return [
        Screen(
            "problem", "The problem",
            "For every purchase: will the customer buy again within 90 days, and how much will they spend?",
            [BigNumber(f"{f.train_rows:,}", "training purchases"),
             BigNumber(f"{f.test_rows:,}", "test purchases"),
             BigNumber(f"{f.returner_share:.0%}", "of labelled purchases are followed by a return")],
            [_flow()],
        ),
        Screen(
            "cleaning", "Data and cleaning", "Before modelling, the data needed fixing",
            [BigNumber("65", "empty training rows removed"),
             BigNumber("31 + 4", "placeholder amounts of 1,000,000,000 (train + test) → missing"),
             BigNumber("6,469", "purchases kept for training")],
            [_cleaning_list()],
        ),
        Screen(
            "validation", "Honest validation", "Compare validation schemes on the same features",
            [BigNumber(f"{optimism:+.3f}", "XGBoost ROC-AUC change under shuffling"),
             BigNumber("90-day", "gap between training and validation purchases")],
            [paired_bar_chart(_names(val.model), list(val.chronological), list(val.stratified),
                              a_name="time-ordered", b_name="shuffled",
                              title="ROC-AUC by validation scheme")],
            note="Both targets look 90 days ahead, so a shuffled split trains on purchases whose labels depend on the validation period.",
        ),
        Screen(
            "classifier", "Will they come back?",
            "How the ensemble compares with predicting every customer returns",
            [BigNumber(f"{clf.f1:.3f}", f"F1 (nested CV) vs {clf.floor_f1:.3f} for “everyone returns”"),
             BigNumber(f"{clf.roc_auc:.3f}", "ROC-AUC"),
             BigNumber(f"{clf.deploy_threshold:.2f}", "decision threshold")],
            [bar_chart(["Final ensemble (tuned)"] + _names(d.classifiers.model),
                       [clf.roc_auc] + list(d.classifiers.roc_auc),
                       title="ROC-AUC, time-ordered CV", highlight="Final ensemble (tuned)"),
             confusion_matrix(*clf.holdout_confusion,
                              title=f"Holdout (latest 20%), threshold {clf.holdout_threshold:.2f} · F1 for returners {clf.holdout_f1_returns:.2f}")],
            note="Single algorithms with default settings; the final model is a soft-voting ensemble of random forest, logistic regression and XGBoost.",
        ),
        Screen(
            "regression", "How much will they spend?", "Forecasting spend for returning customers",
            [BigNumber(f"{reg.cv_rmse:,.0f} €", "mean fold RMSE, nested CV"),
             BigNumber(f"{reg.floor_rmse:,.0f} €", "RMSE of predicting the mean, same folds"),
             BigNumber(f"{reg.holdout_rmse:,.0f} €", "holdout RMSE"),
             BigNumber(f"{reg.holdout_mae:,.0f} €", "holdout MAE"),
             BigNumber(f"{reg.holdout_r2:.2f}", "R² on the holdout (latest 20%)")],
            [paired_bar_chart(_names(regs.model), list(regs.rmse_raw), list(regs.rmse_log),
                              a_name="raw target", b_name="log1p target",
                              title="RMSE (EUR), time-ordered CV", fmt=",.0f")],
            note=f"Pooled out-of-fold RMSE is {reg.pooled_rmse:,.0f} €. The chart compares untuned models. "
                 f"Log-target Ridge scored {ridge.rmse_log:,.0f} €. Lower is better.",
        ),
        Screen(
            "explain", "What drives the predictions",
            "SHAP contributions to return probability and conditional spend",
            [],
            [img_tag(d.images["shap_classifier"], "SHAP summary of the classifier"),
             img_tag(d.images["shap_regression"], "SHAP summary of conditional spend"),
             img_tag(d.images["shap_customer"], "Return probability for the highest expected spend purchase"),
             img_tag(d.images["shap_spend_customer"], "Conditional spend for the same purchase")],
            note="The first two plots show global drivers. The next two explain one purchase in probability and euros.",
        ),
        Screen(
            "beyond", "Beyond the brief", "Which purchases merit a follow-up?",
            [BigNumber(f"{d.segments.get('retain', 0)}", "test purchases to retain"),
             BigNumber(f"{d.segments.get('win back', 0)}", "test purchases to win back")],
            [img_tag(d.images["calibration"], "Calibration of the predicted probabilities"),
             bar_chart([s for s, _ in segs], [n for _, n in segs], title="Test purchases by segment",
                       fmt="d")],
            note="Segments combine P(return) with a development-based spend cutoff. Repeated purchases can belong to the same customer.",
        ),
        Screen(
            "explore", "Explore the test purchases",
            "Every test purchase with its probability of returning, expected spend and suggested action",
            [BigNumber(f"{len(d.purchases):,}", "test purchases"),
             BigNumber(f"{d.purchases.customer_id.nunique():,}", "customers")],
            [explorer_html(d.purchases)],
            note="Filter by segment, search a purchase or customer ID, click a column to sort. "
                 "Expected spend = P(return) × spend if returns.",
        ),
        Screen(
            "kaggle", "Kaggle journey",
            f"From {baseline.score:.3f} (“everyone returns”) to {best.score:.3f}",
            [BigNumber(f"{best.score:.3f}", "best public F1"),
             BigNumber(f"{len(k)}", "submissions"),
             BigNumber(f"{best.score - baseline.score:+.3f}", "F1 above the constant baseline")],
            [score_line_chart(list(k.n), list(k.score), title="Public F1 per submission",
                              highlight_x=int(best.n), band=0, divider_after=9,
                              divider_label="time-ordered validation",
                              details=[f"#{r.n} · {r.date} · {r.label} · {r.score:.5f}"
                                       for r in k.itertuples(index=False)])
             + '<p class="kaggle-detail">Click a point to see that submission.</p>'],
            note="Historical submissions only. The revised pipeline has no public score yet.",
        ),
    ]
