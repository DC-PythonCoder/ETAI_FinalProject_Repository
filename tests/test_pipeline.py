"""Exercise the actual CLI functions in a temporary directory, including inference."""
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from datetime import timedelta

import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone

import main_classification as classification
import main_regression as regression
from predict_client import predict_purchase
from src.config import load_config
from src.data import load_new_data, load_training_data
from src.features import CustomerHistory, split_features_target
from src.validation import build_cv, chronological_holdout


class HistoryTests(unittest.TestCase):
    def test_exact_maturity_and_prediction_isolation(self):
        fit = pd.DataFrame({"customer_id": [7, 7, 8], "purchase_date":
                            ["2024-01-01", "2024-04-11", "2024-01-02"]}, index=[10, 4, 17])
        history = CustomerHistory("classification").fit(fit, [1, 0, 0])
        train = history.transform(fit)
        self.assertEqual(list(train.hist_known_outcomes), [0, 1, 0])
        self.assertFalse({"customer_id", "purchase_date", "hist_mean_spend_next"} & set(train))
        query = pd.DataFrame({"customer_id": [7, 7, 7, 99], "purchase_date":
                              ["2024-03-30", "2024-03-31", "2024-12-01", "2024-12-01"]})
        batch = history.transform(query)
        self.assertEqual(list(batch.hist_known_outcomes), [0, 1, 2, 0])
        self.assertAlmostEqual(batch.hist_return_rate.iloc[2], .5)
        for i in query.index:
            pd.testing.assert_frame_equal(history.transform(query.loc[[i]]), batch.loc[[i]])
        self.assertFalse(hasattr(clone(history), "history_"))

    def test_regression_uses_only_eligible_spend(self):
        raw = pd.DataFrame({"customer_id": [3, 3], "purchase_date": ["2020-01-01", "2020-07-01"]})
        x = CustomerHistory("regression").fit_transform(raw, [80., 900.])
        self.assertTrue(np.isnan(x.hist_mean_spend_next.iloc[0]))
        self.assertEqual(x.hist_mean_spend_next.iloc[1], 80.)
        self.assertNotIn("hist_return_rate", x)

    def test_nested_split_history(self):
        cfg = load_config("classification")
        df = load_training_data(cfg)
        dev, hold, _ = chronological_holdout(df, .2, 90)
        self.assertLess(dev.purchase_date.max() + timedelta(days=90), hold.purchase_date.min())
        X, y, e = split_features_target(dev, cfg["data"], cfg["preprocessing"])
        self.assertNotIn("spend_next_90d", X)
        self.assertNotIn("hist_mean_spend_next", cfg["preprocessing"]["numeric_features"])
        for tr, va in build_cv(cfg["cv"], e.purchase_date).split(X):
            lookup = CustomerHistory("classification").fit(X.iloc[tr], y.iloc[tr])
            self.assertLess(lookup.history_.date.max() + timedelta(days=90), X.iloc[va].purchase_date.min())
            self.assertEqual(len(lookup.history_), len(tr))


class DataTests(unittest.TestCase):
    def test_accounting_repair(self):
        cfg = load_config("classification")
        for frame in (load_training_data(cfg), load_new_data(cfg)):
            n = frame.prior_purchase_count
            total = frame.prior_total_spend
            self.assertFalse((frame.prior_max_purchase_value > total + .01).any())
            self.assertFalse((frame.spend_365d > total + .01).any())
            self.assertFalse((frame.spend_365d < frame.spend_180d - .01).any())
            self.assertFalse((frame.prior_mean_purchase_value - total / n.where(n.gt(0))).abs().gt(.010001).any())
        self.assertEqual(len(frame), 986)

    def test_bad_client_input(self):
        config = load_config("classification")
        with patch("builtins.open", return_value=StringIO('{"Total a Pagar":10}')):
            with self.assertRaisesRegex(ValueError, "purchase_date"):
                load_new_data(config, "missing_date.json")


class EndToEndTest(unittest.TestCase):
    def test_train_predict_and_client(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            root = Path(temp)
            settings = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
            for task in ("classification", "regression"):
                section = settings[task]
                section["model"] = {"type": "random_forest", "params": {"n_estimators": 4, "random_state": 42}}
                section["cv"]["n_splits"] = 2
                section["tuning"]["enabled"] = False
                section["feature_selection"] = {"enabled": False}
                section["preprocessing"] = {"imputation": {"numeric_strategy": "median"}}
                section["output"] = {k:str(root / v) for k,v in section["output"].items()}
            settings["regression"]["data"]["classification_predictions"] = settings["classification"]["output"]["predictions"]
            path = root / "config.yaml"
            path.write_text(yaml.safe_dump(settings), encoding="utf-8")
            clf, reg = (load_config(t, path) for t in ("classification", "regression"))
            classification.train(clf)
            regression.train(reg)
            with patch("sklearn.pipeline.Pipeline.fit", side_effect=AssertionError("unexpected refit")):
                classification.predict_saved(clf)
                regression.predict_saved(reg)
                for example in ("purchase.json", "purchase_new.json"):
                    result = predict_purchase(example, path)
                    self.assertTrue(0 <= result["repeat_probability"] <= 1)
                    self.assertGreaterEqual(result["expected_spend_next_90d_eur"], 0)
                    if not result["repeat_purchase_90d"]:
                        self.assertEqual(result["predicted_spend_next_90d_eur"], 0)
            submission = pd.read_csv(clf["output"]["kaggle"])
            sample = pd.read_csv(clf["data"]["sample_submission"])
            self.assertTrue(submission.ID.equals(sample.ID))
            self.assertEqual(list(submission), list(sample))
            amounts = pd.read_csv(reg["output"]["predictions"])
            self.assertEqual(set(amounts.ID), set(submission.ID[submission.repeat_purchase_90d.eq(1)]))
            self.assertTrue(amounts.spend_next_90d.ge(0).all())
