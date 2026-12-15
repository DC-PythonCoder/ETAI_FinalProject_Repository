"""
Client interface: predictions for one new purchase.

    python predict_client.py --input-json purchase.json

The JSON holds the fields of one purchase (as in test.csv). History fields that are unknown,
e.g. for a first-time customer, can be left out: the fitted imputers fill them.
Prints the probability of a repeat purchase within 90 days, the 0/1 decision (saved
F1-optimal threshold), the spend if the customer returns, the predicted spend (0 when the
decision is 0, so it agrees with the decision) and the probability-weighted expected spend.
Both models must be trained first (main_classification.py and main_regression.py).
"""
import argparse
import json

import joblib
import numpy as np

from src.config import load_config
from src.data import load_new_data
from src.features import split_features_target


def predict_purchase(input_json: str, config_path: str = "config.yaml") -> dict:
    clf_cfg = load_config("classification", config_path)
    reg_cfg = load_config("regression", config_path)

    classifier = joblib.load(clf_cfg["output"]["model_path"])
    regressor = joblib.load(reg_cfg["output"]["model_path"])["pipeline"]

    # Each model gets the features of its own configuration.
    X_clf, _, _ = split_features_target(load_new_data(clf_cfg, input_json), clf_cfg["data"], clf_cfg["preprocessing"])
    X_reg, _, _ = split_features_target(load_new_data(reg_cfg, input_json), reg_cfg["data"], reg_cfg["preprocessing"])

    probability = float(classifier["pipeline"].predict_proba(X_clf)[0, 1])
    returning = int(probability >= classifier["threshold"])
    spend_if_returns = float(np.maximum(regressor.predict(X_reg)[0], 0.0))

    return {
        "repeat_probability": round(probability, 4),
        "decision_threshold": classifier["threshold"],
        "repeat_purchase_90d": returning,
        "spend_if_returns_eur": round(spend_if_returns, 2),
        "predicted_spend_next_90d_eur": round(spend_if_returns, 2) if returning else 0.0,
        # probability-weighted spend, useful to rank customers by value
        "expected_spend_next_90d_eur": round(probability * spend_if_returns, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-json", required=True, help="JSON file with one purchase")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    print(json.dumps(predict_purchase(args.input_json, args.config), indent=2))


if __name__ == "__main__":
    main()
