import dataclasses
import json
import re
import tempfile
import unittest
from pathlib import Path

from dashboard.build_dashboard import main
from dashboard.page import render_page
from dashboard.screens import build_screens, explorer_html
from dashboard.sources import load_all, parse_classification_report, parse_regression_report

FIX = Path(__file__).parent / "fixtures"
REPO = Path(__file__).resolve().parents[2]
KEYS = ["problem", "cleaning", "validation", "classifier", "regression", "explain", "beyond", "explore", "kaggle"]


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

    def test_nine_sections_in_order(self):
        self.assertEqual([s.key for s in build_screens(self.data)], KEYS)
        self.assertEqual(self.html.count('<section class="screen"'), 9)

    def test_numbers_come_from_reports(self):
        self.assertIn("<b>0.745</b>", self.html)
        self.assertIn("1,992", self.html)  # out-of-fold RMSE from the regression report
        other = dataclasses.replace(self.data, clf=dataclasses.replace(self.data.clf, f1=0.777))
        html = render_page(build_screens(other), generated_from="x")
        self.assertIn("<b>0.777</b>", html)
        self.assertNotIn("<b>0.745</b>", html)

    def test_shap_for_both_models(self):
        screen = build_screens(self.data)[5]
        self.assertEqual(len(screen.visuals), 4)
        self.assertIn("conditional spend", screen.visuals[1])
        self.assertIn("Conditional spend", screen.visuals[3])

    def test_validation_optimism_matches_notebook(self):
        screen = build_screens(self.data)[2]
        row = self.data.validation.set_index("model").loc["xgboost"]
        self.assertEqual(screen.numbers[0].value, f"{row.stratified - row.chronological:+.3f}")

    def test_segments_counted_as_purchases(self):
        beyond = build_screens(self.data)[6]
        self.assertTrue(all("purchases" in n.label for n in beyond.numbers), [n.label for n in beyond.numbers])
        self.assertFalse(any("customers" in n.label for n in beyond.numbers))

    def test_regression_rmse_compared_on_same_folds(self):
        reg = build_screens(self.data)[4]
        values = [n.value for n in reg.numbers]
        self.assertIn("1,990 €", values)      # mean fold RMSE ...
        self.assertIn("2,473 €", values)      # ... next to the floor on the same folds
        self.assertIn("2,489 €", values)  # labelled separately from CV

    def test_confusion_matrix_titled_with_its_threshold(self):
        self.assertIn("threshold 0.43", build_screens(self.data)[3].visuals[1])

    def test_cleaning_says_only_missing_values_rebuilt(self):
        self.assertIn("Missing average purchase value rebuilt", build_screens(self.data)[1].visuals[0])

    def test_offline(self):
        self.assertIsNone(re.search(r'(src|href)\s*=\s*"https?://', self.html))
        self.assertNotIn("<script src=", self.html)
        self.assertNotIn("<link", self.html)

    def test_one_page_with_section_menu(self):
        ids = re.findall(r'<section class="screen" id="([a-z]+)"', self.html)
        self.assertEqual(ids, KEYS)
        links = re.findall(r'<a class="menu-link" href="#([a-z]+)"', self.html)
        self.assertEqual(links, KEYS)
        for gone in ("ArrowRight", 'id="prev"', 'id="next"', 'class="track"'):
            self.assertNotIn(gone, self.html)

    def test_interaction_script_present(self):
        for hook in ("IntersectionObserver", "data-tip", "data-series", "data-detail",
                     "purchases-data", "No matching purchases"):
            self.assertIn(hook, self.html)

    def test_flow_diagram_has_no_native_tooltip(self):
        self.assertNotIn("<title>Two-stage prediction</title>", build_screens(self.data)[0].visuals[0])

    def test_scroll_hides_tooltip(self):
        self.assertIn('window.addEventListener("scroll", hideTip', self.html)

    def test_menu_opaque_and_single_visual_capped(self):
        self.assertIn("background: var(--bg); border-bottom", self.html)
        self.assertIn(".visuals > :only-child { max-width: 1000px; }", self.html)

    def test_svg_text_does_not_block_hover(self):
        self.assertIn("svg text { pointer-events: none; }", self.html)


class ExplorerTest(unittest.TestCase):
    @staticmethod
    def rows(html):
        m = re.search(r'<script type="application/json" id="purchases-data">(.*?)</script>', html, re.S)
        return json.loads(m.group(1))

    def test_explorer_embeds_all_test_purchases(self):
        d = load_all(REPO)
        rows = self.rows(explorer_html(d.purchases))
        self.assertEqual(len(rows), 986)
        self.assertEqual(len(rows[0]), 6)  # ID, customer, p_return, spend_if_returns, expected_spend, segment

    def test_explorer_json_cannot_close_script(self):  # Review Focus 1
        import pandas as pd
        df = pd.DataFrame([{"ID": 1, "customer_id": 2, "p_return": 0.5, "spend_if_returns": 10.0,
                            "expected_spend": 5.0, "segment": "</script><b>x"}])
        html = explorer_html(df)
        self.assertNotIn("</script><b>", html)
        self.assertEqual(self.rows(html)[0][5], "</script><b>x")

    def test_kaggle_points_have_details(self):
        kaggle = build_screens(fixture_data())[8]
        self.assertIn('data-detail="#14 · 16/12 · Ensemble + per-member selection · 0.80303"', kaggle.visuals[0])
        self.assertEqual(len(kaggle.visuals), 1)  # detail box sits under the chart, not beside it
        self.assertIn('class="kaggle-detail"', kaggle.visuals[0])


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
