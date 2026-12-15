"""Loading the raw CSVs and preparing them for training or prediction."""
import json

import numpy as np
import pandas as pd

from src.cleaning import clean_dataset, drop_duplicate_rows, drop_invalid_training_rows
from src.features import build_features


def load_data(path: str) -> pd.DataFrame:
    """Load a CSV file."""
    return pd.read_csv(path)


def load_labelled_history(config: dict) -> pd.DataFrame:
    """
    Cleaned labelled purchases (train.csv without the empty rows and duplicates), sorted by
    date. Used for training and as the customers' known history when predicting.
    """
    df = clean_dataset(load_data(config["data"]["path"]), config["diagnostics"])
    df = drop_invalid_training_rows(df, config["diagnostics"])
    df = drop_duplicate_rows(df, config["data"]["id_column"])
    return df.sort_values(config["data"]["date_column"], kind="stable")


def _clientes(config: dict):
    if not config.get("features", {}).get("clientes", False):
        return None
    return load_data(config["data"]["clientes_path"])


def load_training_data(config: dict) -> pd.DataFrame:
    """Labelled purchases ready for modelling, with the engineered features, sorted by date."""
    df = load_labelled_history(config)
    return build_features(df, config.get("features"), history=df, clientes=_clientes(config))


def load_new_data(config: dict, input_json: str = None) -> pd.DataFrame:
    """
    Purchases to predict: test.csv, or one purchase from a JSON file. Cleaned with the same
    rules as training, never dropping a row; history features come from train.csv only.
    In a JSON purchase, unknown fields may be left out: they become missing and the fitted
    imputers fill them.
    """
    if input_json is not None:
        with open(input_json, encoding="utf-8") as handle:
            raw = pd.DataFrame([json.load(handle)])
    else:
        raw = load_data(config["data"]["new_path"])

    df = clean_dataset(raw, config["diagnostics"])
    if len(df) != len(raw):
        raise ValueError("Prediction cleaning changed the row count.")

    for col in config["raw_features"] + ["customer_id", "purchase_date"]:
        if col not in df.columns:
            if input_json is None:
                raise ValueError(f"Missing column in {config['data']['new_path']}: {col}")
            df[col] = np.nan
    df["purchase_date"] = pd.to_datetime(df["purchase_date"], errors="coerce")

    out = build_features(df, config.get("features"), history=load_labelled_history(config),
                         clientes=_clientes(config))
    if len(out) != len(raw):
        raise ValueError("Feature building changed the row count.")
    return out
