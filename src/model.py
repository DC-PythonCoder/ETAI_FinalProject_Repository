"""Model construction."""
"""Model construction: the model alone (`build_model`) and preprocessing + model (`build_pipeline`)."""
import numpy as np

from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import Ridge
from sklearn.dummy import DummyRegressor
from sklearn.feature_selection import f_regression
from sklearn.compose import TransformedTargetRegressor

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    ExtraTreesRegressor,
)

from xgboost import XGBRegressor

from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.random_projection import SparseRandomProjection
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from xgboost import XGBClassifier

from src.preprocessing import build_preprocessor


#Adapted for both regression and classification tasks
def build_model(model_config: dict, task: str = "classification"):

    model_type = model_config["type"]
    params = model_config.get("params", {})

    if task == "classification":
        models = _MODELS
    elif task == "regression":
        models = _REGRESSORS
    else:
        raise ValueError(f"Unknown task: {task}")

    if model_type not in models:
        raise ValueError(f"Unknown {task} model: {model_type}")

    model = models[model_type](**params)

    # Optional log transformation of the regression target.
    if task == "regression" and model_config.get("log_target", False):
        model = TransformedTargetRegressor(
            regressor=model,
            func=np.log1p,
            inverse_func=np.expm1,
            check_inverse=False,
        )

    return model



def build_pipeline(preprocessing_config: dict, model_config: dict,
                   feature_selection_config: dict | None = None,
                   task: str = "classification") -> Pipeline:

    fs_config = feature_selection_config or {}

    selector = (
        SelectKBest(
            score_func=(
                f_classif if task == "classification"
                else f_regression
            ),
            k=fs_config.get("k", 8)
        )
        if fs_config.get("enabled", False)
        else "passthrough"
    )

    return Pipeline([
        ("prep", build_preprocessor(preprocessing_config, task=task)),
        ("select", selector),
        ("model", build_model(model_config, task=task)),
    ])

def adaboost(max_depth: int = 1, **params):
    """
    AdaBoost over decision trees of depth `max_depth` (1 = stumps); `params` go to
    AdaBoostClassifier. The trees' depth is tuned as `model__estimator__max_depth`.
    """
    return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=max_depth), **params)


def oblique_random_forest(n_estimators: int = 100, n_components: int = 10, density="auto",
                          random_state=None, n_jobs=None, **tree_params):
    """
    A forest of oblique trees: each tree is fit on a bootstrap sample, on `n_components`
    random sparse linear combinations of the features (a new set per tree), so its splits are
    hyperplanes. `tree_params` go to every tree (`max_features` defaults to "sqrt"). Tuned as
    `model__estimator__tree__<param>` and `model__estimator__project__<param>`.
    """
    tree_params.setdefault("max_features", "sqrt")
    oblique_tree = Pipeline([
        ("project", SparseRandomProjection(n_components=n_components, density=density)),
        ("tree", DecisionTreeClassifier(**tree_params)),
    ])
    return BaggingClassifier(estimator=oblique_tree, n_estimators=n_estimators,
                             random_state=random_state, n_jobs=n_jobs)

_MODELS = {
    "logistic_regression": LogisticRegression,
    "decision_tree": DecisionTreeClassifier,
    "dummy": DummyClassifier,
    # always predicts the most frequent class -- the floor every real model must beat
    # week 4: an ensemble of decision trees, each trained on a bootstrap sample of the rows with a
    # random subset of features at every split; predictions are averaged. Untuned for now.
    "random_forest": RandomForestClassifier,
    "oblique_random_forest": oblique_random_forest,
    "adaboost": adaboost,
    "gradient_boosting": GradientBoostingClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
    "naive_bayes": GaussianNB,
    "xgboost": XGBClassifier,
}

_REGRESSORS = {
    "dummy": DummyRegressor,
    "ridge": Ridge,
    "decision_tree": DecisionTreeRegressor,
    "random_forest": RandomForestRegressor,
    "gradient_boosting": GradientBoostingRegressor,
    "hist_gradient_boosting": HistGradientBoostingRegressor,
    "extra_trees": ExtraTreesRegressor,
    "xgboost": XGBRegressor,
}