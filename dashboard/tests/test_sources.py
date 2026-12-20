import unittest
from pathlib import Path

from dashboard.sources import (
    ReportError,
    check_notebook_runs,
    dataset_facts,
    latest_report,
    load_all,
    load_table,
    notebook_png,
)

FIX = Path(__file__).parent / "fixtures"
REPO = Path(__file__).resolve().parents[2]


class NotebookPngTest(unittest.TestCase):
    def test_outdated_notebook(self):
        with self.assertRaisesRegex(ReportError, "Refresh"):
            check_notebook_runs(FIX / "tiny.ipynb", "20260101", "20260102")

    def test_notebook_png(self):
        self.assertTrue(notebook_png(FIX / "tiny.ipynb", 0).startswith(b"\x89PNG"))

    def test_notebook_png_missing(self):
        with self.assertRaises(ReportError) as e:
            notebook_png(FIX / "tiny.ipynb", 1)
        self.assertIn("tiny.ipynb", str(e.exception))
        self.assertIn("cell 1", str(e.exception))


class TablesTest(unittest.TestCase):
    def test_load_table_skips_comment(self):
        t = load_table("kaggle_history", REPO / "dashboard" / "data")
        self.assertEqual(len(t), 14)
        self.assertAlmostEqual(t["score"].max(), 0.80303)

    def test_dataset_facts(self):
        f = dataset_facts(REPO / "data" / "train.csv", REPO / "data" / "test.csv")
        self.assertEqual(f.train_rows, 6534)
        self.assertEqual(f.test_rows, 986)
        self.assertTrue(0.55 < f.returner_share < 0.57, f.returner_share)


class LoadAllTest(unittest.TestCase):
    def test_load_all_real_repo(self):
        d = load_all(REPO)
        newest = latest_report(REPO / "results" / "classification").stem.removeprefix("run_")
        self.assertEqual(d.clf.run, newest)
        self.assertEqual(set(d.images), {"shap_classifier", "shap_customer", "shap_regression", "shap_spend_customer", "calibration"})
        self.assertTrue(all(v.startswith(b"\x89PNG") for v in d.images.values()))
        self.assertEqual(sum(d.segments.values()), 986)
        self.assertEqual(len(d.classifiers), 9)


if __name__ == "__main__":
    unittest.main()
