import dataclasses
import tempfile
import unittest
from pathlib import Path

from dashboard.sources import (
    ReportError,
    check_final_models,
    latest_report,
    parse_classification_report,
    parse_regression_report,
)

FIX = Path(__file__).parent / "fixtures"


class ClassificationReportTest(unittest.TestCase):
    def test_classification_report(self):
        r = parse_classification_report(FIX / "classification_run.txt")
        self.assertEqual(r.run, "20261218_174909")
        # nested-CV block, not the first CV block (f1 0.742)
        self.assertAlmostEqual(r.f1, 0.745)
        self.assertAlmostEqual(r.f1_std, 0.017)
        self.assertAlmostEqual(r.roc_auc, 0.792)
        self.assertAlmostEqual(r.floor_f1, 0.712)
        self.assertAlmostEqual(r.deploy_threshold, 0.45)
        self.assertAlmostEqual(r.holdout_f1_returns, 0.79)
        # holdout block, not the 4185-row out-of-fold block
        self.assertEqual(r.holdout_confusion, (294, 221, 130, 653))

    def test_model_and_holdout_threshold(self):
        r = parse_classification_report(FIX / "classification_run.txt")
        self.assertEqual(r.model, "soft_voting")
        self.assertAlmostEqual(r.holdout_threshold, 0.43)

    def test_missing_field_names_file(self):
        p = Path(tempfile.mkdtemp()) / "run_x.txt"
        p.write_text("Run: x\nTask: classification\n", encoding="utf-8")
        with self.assertRaises(ReportError) as e:
            parse_classification_report(p)
        self.assertIn("run_x.txt", str(e.exception))


class RegressionReportTest(unittest.TestCase):
    def test_regression_report(self):
        r = parse_regression_report(FIX / "regression_run.txt")
        self.assertEqual(r.run, "20261218_174909")
        self.assertAlmostEqual(r.holdout_rmse, 2489.39)
        self.assertAlmostEqual(r.holdout_mae, 1256.69)
        self.assertAlmostEqual(r.holdout_r2, 0.4187, places=4)
        self.assertAlmostEqual(r.floor_rmse, 2473.052)
        self.assertAlmostEqual(r.cv_rmse, 1989.65)
        self.assertAlmostEqual(r.pooled_rmse, 1992.48)
        self.assertEqual(r.model, "random_forest")

    def test_missing_field_names_file(self):
        p = Path(tempfile.mkdtemp()) / "run_y.txt"
        p.write_text("Run: y\nTask: regression\n", encoding="utf-8")
        with self.assertRaises(ReportError) as e:
            parse_regression_report(p)
        self.assertIn("run_y.txt", str(e.exception))


class FinalModelCheckTest(unittest.TestCase):
    def test_other_model_report_is_refused(self):
        clf = parse_classification_report(FIX / "classification_run.txt")
        reg = parse_regression_report(FIX / "regression_run.txt")
        check_final_models(clf, reg)  # the fixture runs are the final models
        with self.assertRaises(ReportError) as e:
            check_final_models(dataclasses.replace(clf, model="random_forest"), reg)
        self.assertIn("random_forest", str(e.exception))
        with self.assertRaises(ReportError):
            check_final_models(clf, dataclasses.replace(reg, model="xgboost"))


class LatestReportTest(unittest.TestCase):
    def test_latest_report(self):
        d = Path(tempfile.mkdtemp())
        for name in ["run_20261216_191422.txt", "run_20261218_174909.txt", "runs.csv"]:
            (d / name).write_text("x", encoding="utf-8")
        self.assertEqual(latest_report(d).name, "run_20261218_174909.txt")

    def test_latest_report_empty_folder(self):
        with self.assertRaises(ReportError):
            latest_report(Path(tempfile.mkdtemp()))


if __name__ == "__main__":
    unittest.main()
