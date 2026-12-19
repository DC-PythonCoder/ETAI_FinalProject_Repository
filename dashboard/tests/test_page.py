import dataclasses
import re
import tempfile
import unittest
from pathlib import Path

from dashboard.build_dashboard import main
from dashboard.page import render_page
from dashboard.screens import build_screens
from dashboard.sources import load_all, parse_classification_report, parse_regression_report

FIX = Path(__file__).parent / "fixtures"
REPO = Path(__file__).resolve().parents[2]
KEYS = ["problem", "cleaning", "validation", "classifier", "regression", "explain", "beyond", "kaggle"]


def fixture_data():
    d = load_all(REPO)
    return dataclasses.replace(
        d,
        clf=parse_classification_report(FIX / "classification_run.txt"),
        reg=parse_regression_report(FIX / "regression_run.txt"),
    )


class PageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fixture_data()
        cls.html = render_page(build_screens(cls.data), generated_from="fixture runs")

    def test_eight_screens_in_order(self):
        self.assertEqual([s.key for s in build_screens(self.data)], KEYS)
        self.assertEqual(self.html.count('<section class="screen"'), 8)

    def test_numbers_come_from_reports(self):
        self.assertIn("0.745", self.html)
        self.assertIn("2,489", self.html)
        other = dataclasses.replace(self.data, clf=dataclasses.replace(self.data.clf, f1=0.777))
        html = render_page(build_screens(other), generated_from="x")
        self.assertIn("0.777", html)
        self.assertNotIn("0.745", html)

    def test_validation_optimism_matches_notebook(self):
        screen = build_screens(self.data)[2]
        self.assertEqual(screen.numbers[0].value, "+0.024")  # notebook 02 cell 5, not 0.793 - 0.770

    def test_offline(self):
        self.assertIsNone(re.search(r'(src|href)\s*=\s*"https?://', self.html))
        self.assertNotIn("<script src=", self.html)
        self.assertNotIn("<link", self.html)

    def test_navigation_script_present(self):
        self.assertIn("ArrowRight", self.html)
        self.assertIn("location.hash", self.html)
        self.assertIn("Math.min(8, Math.max(1, parseInt(n, 10) || 1))", self.html)


class BuildTest(unittest.TestCase):
    def test_utf8_and_symbols(self):
        out = Path(tempfile.mkdtemp()) / "index.html"
        path = main(REPO, out)
        text = path.read_bytes().decode("utf-8")
        self.assertIn('<meta charset="utf-8">', text)
        self.assertIn("€", text)
        self.assertLess(path.stat().st_size, 5_000_000)


if __name__ == "__main__":
    unittest.main()
