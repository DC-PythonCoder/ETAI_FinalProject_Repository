"""Loading the raw CSVs and preparing them for training or prediction."""
import json

import numpy as np
import pandas as pd

from src.cleaning import clean_dataset, drop_duplicate_rows, drop_invalid_training_rows
from src.features import feature_columns


def load_data(path: str) -> pd.DataFrame:
    """Load a CSV file."""
    return pd.read_csv(path)


def load_training_data(config: dict) -> pd.DataFrame:
    """
    Labelled purchases ready for modelling: cleaned, without the empty rows and duplicates,
    sorted by purchase date (required by the chronological splits).
    """
    df = clean_dataset(load_data(config["data"]["path"]), config["diagnostics"])
    df = drop_invalid_training_rows(df, config["diagnostics"])
    df = drop_duplicate_rows(df, config["data"]["id_column"])
    return df.sort_values(config["data"]["date_column"], kind="stable")


def load_new_data(config: dict, input_json: str = None) -> pd.DataFrame:
    """
    Purchases to predict: test.csv, or one purchase from a JSON file. Cleaned with the same
    rules as training, never dropping a row. In a JSON purchase, unknown history fields may be
    left out; they become missing and the fitted imputers fill them.
    """
    if input_json is not None:
        with open(input_json, encoding="utf-8") as handle:
            raw = pd.DataFrame([json.load(handle)])
    else:
        raw = load_data(config["data"]["new_path"])

    df = clean_dataset(raw, config["diagnostics"])
    if len(df) != len(raw):
        raise ValueError("Prediction cleaning changed the row count.")

    sources = config["preprocessing"].get("missing_indicator_sources", [])
    needed = [c for c in feature_columns(config["preprocessing"]) if not c.endswith("_was_missing")]
    needed += [c for c in sources if c not in needed]
    for col in needed:
        if col not in df.columns:
            if input_json is None:
                raise ValueError(f"Missing column in {config['data']['new_path']}: {col}")
            df[col] = np.nan
    return df
