"""
Feature selection: the step between preprocessing and the model.

Every selector is learned from the training rows of the current fold only (it is a Pipeline
step), so selection never sees validation labels. Methods (config.yaml -> feature_selection):

- kbest         filter:   each feature scored alone (ANOVA F-test or mutual information), keep the best k
- correlation   filter:   label-free; drop one feature of every pair with |correlation| > threshold
- from_model    embedded: a model ranks the features while it trains (random forest importance or
                          an L1-penalised linear model), keep those above the mean importance / non-zero
- rfe           wrapper:  recursive feature elimination with a linear model, keep k
- vote          combined: random forest, gradient boosting and an L1 model vote; keep features with
                          at least `min_votes` of the 3 votes
Compared in notebooks/02_classification_experiments.ipynb (section 6).
"""
from functools import partial

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor,
)
from sklearn.feature_selection import (
    RFE, SelectFromModel, SelectKBest, SelectorMixin, f_classif, f_regression, mutual_info_classif,
    mutual_info_regression,
)
from sklearn.linear_model import Lasso, LogisticRegression, Ridge


class CorrelationFilter(SelectorMixin, BaseEstimator):
    """
    Drops redundant features: going through the columns in order, a column is dropped when its
    absolute Pearson correlation with an already kept column exceeds `threshold`. It does not
    look at the target, so it cannot leak labels; it mainly helps linear models, whose
    coefficients become unstable when inputs repeat each other (e.g. spend over 90/180/365 days).
    """

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.abs(np.corrcoef(X, rowvar=False))
        corr = np.nan_to_num(corr, nan=0.0)        # constant columns: no correlation
        keep = np.ones(X.shape[1], dtype=bool)
        for j in range(X.shape[1]):
            if keep[j]:
                later = np.arange(j + 1, X.shape[1])
                keep[later[corr[j, later] > self.threshold]] = False
        self.support_ = keep
        return self

    def _get_support_mask(self):
        return self.support_


class VoteSelector(SelectorMixin, BaseEstimator):
    """
    Keeps the features chosen by at least `min_votes` of three models fitted on the training
    rows: a random forest and gradient boosting vote for features with above-average
    importance, an L1-penalised linear model for features it does not shrink to zero.
    Works for classification (logistic regression) and regression (Lasso).
    """

    def __init__(self, min_votes: int = 2, task: str = "classification", l1_strength: float = 0.01,
                 random_state=None):
        self.min_votes = min_votes
        self.task = task
        self.l1_strength = l1_strength
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        if self.task == "classification":
            forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=20, random_state=self.random_state, n_jobs=-1)
            booster = GradientBoostingClassifier(random_state=self.random_state)
            sparse = LogisticRegression(l1_ratio=1.0, random_state=self.random_state, C=self.l1_strength, solver="liblinear")
        else:
            forest = RandomForestRegressor(n_estimators=200, min_samples_leaf=20, random_state=self.random_state, n_jobs=-1)
            booster = GradientBoostingRegressor(random_state=self.random_state)
            sparse = Lasso(alpha=self.l1_strength * 1000, max_iter=5000)
        forest.fit(X, y)
        booster.fit(X, y)
        sparse.fit(X, y)
        coef = np.ravel(sparse.coef_)
        self.votes_ = ((forest.feature_importances_ > forest.feature_importances_.mean()).astype(int)
                       + (booster.feature_importances_ > booster.feature_importances_.mean()).astype(int)
                       + (np.abs(coef) > 1e-8).astype(int))
        self.support_ = self.votes_ >= self.min_votes
        if not self.support_.any():                 # never return an empty matrix
            self.support_[np.argmax(self.votes_ + forest.feature_importances_)] = True
        self.n_features_in_ = X.shape[1]
        return self

    def _get_support_mask(self):
        return self.support_


def build_selector(fs_config: dict, task: str = "classification", seed: int = 42):
    """The selector described by a `feature_selection` config section, or 'passthrough'."""
    fs = fs_config or {}
    if not fs.get("enabled", False) or fs.get("method", "kbest") == "none":
        return "passthrough"
    method = fs.get("method", "kbest")
    classification = task == "classification"

    if method == "kbest":
        if fs.get("score", "anova") == "mutual_info":
            score = partial(mutual_info_classif if classification else mutual_info_regression, random_state=seed)
        else:
            score = f_classif if classification else f_regression
        return SelectKBest(score, k=fs.get("k", 30))

    if method == "correlation":
        return CorrelationFilter(threshold=fs.get("threshold", 0.95))

    if method == "from_model":
        if fs.get("estimator", "random_forest") == "l1":
            est = LogisticRegression(l1_ratio=1.0, random_state=seed, C=fs.get("l1_strength", 0.01), solver="liblinear") if classification \
                else Lasso(alpha=fs.get("l1_strength", 0.01) * 1000, max_iter=5000)
            return SelectFromModel(est, threshold=1e-8)
        est = RandomForestClassifier(n_estimators=200, min_samples_leaf=20, random_state=seed, n_jobs=-1) if classification \
            else RandomForestRegressor(n_estimators=200, min_samples_leaf=20, random_state=seed, n_jobs=-1)
        return SelectFromModel(est, threshold=fs.get("threshold", "mean"))

    if method == "rfe":
        est = LogisticRegression(C=0.1, solver="liblinear", random_state=seed, max_iter=3000) if classification else Ridge(alpha=10.0)
        return RFE(est, n_features_to_select=fs.get("k", 30), step=fs.get("step", 0.1))

    if method == "vote":
        return VoteSelector(min_votes=fs.get("min_votes", 2), task=task,
                            l1_strength=fs.get("l1_strength", 0.01), random_state=seed)

    raise ValueError(f"Unknown feature_selection.method: {method}")
