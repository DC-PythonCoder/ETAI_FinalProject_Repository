"""Loading config.yaml: the `common` section merged with one task section."""
import copy

import yaml

from src.features import extend_preprocessing_config

TASKS = ("classification", "regression")


def _merge(base: dict, override: dict) -> dict:
    """Recursively merge `override` into a copy of `base` (override wins)."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(task: str, path: str = "config.yaml") -> dict:
    """Return the configuration for `task` ("classification" or "regression")."""
    if task not in TASKS:
        raise ValueError(f"Unknown task '{task}', expected one of {TASKS}")
    with open(path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    config = _merge(raw.get("common", {}), raw[task])
    config["task"] = task
    # Raw input columns (as in train/test.csv), before engineered features are appended.
    prep = config["preprocessing"]
    config["raw_features"] = prep["numeric_features"] + prep["categorical_features"]
    config["preprocessing"] = extend_preprocessing_config(prep, config.get("features"), task)
    return config
