import unittest
import xml.etree.ElementTree as ET

from dashboard.charts import bar_chart, confusion_matrix, paired_bar_chart, score_line_chart

KAGGLE = [0.79342, 0.78239, 0.68902, 0.755, 0.79411, 0.7826, 0.78422, 0.78604, 0.79396,
          0.76409, 0.78048, 0.79807, 0.79197, 0.80303]


class BarChartTest(unittest.TestCase):
    def test_bar_chart_contents(self):
        s = bar_chart(["a", "b<c"], [0.792, 0.712], title="T", highlight="a", reference=("floor", 0.712))
        self.assertTrue(s.startswith("<svg"))
        self.assertIn("0.792", s)
        self.assertIn("b&lt;c", s)
        self.assertIn("#2f5fd0", s)
        self.assertIn("stroke-dasharray", s)

    def test_bar_chart_int_format(self):
        s = bar_chart(["retain", "win back"], [470, 23], title="Segments", fmt="d")
        self.assertIn(">470<", s)
        self.assertIn(">23<", s)


class TooltipTest(unittest.TestCase):
    def test_bar_tips(self):
        s = bar_chart(["Random forest", "b<c"], [0.788, 0.5], title="T")
        self.assertIn('data-tip="Random forest: 0.788"', s)
        self.assertIn('data-tip="b&lt;c: 0.500"', s)

    def test_matrix_tips(self):
        s = confusion_matrix(294, 221, 130, 653, title="Holdout")
        self.assertIn('data-tip="actual returns, predicted returns: 653"', s)
        self.assertIn('data-tip="actual no return, predicted returns: 221"', s)

    def test_line_points_carry_details(self):
        s = score_line_chart([1, 2], [0.7, 0.8], title="t", highlight_x=2, band=0.02,
                             details=["#1 · XGBoost", "#2 · RF & co"])
        self.assertEqual(s.count('class="pt"'), 2)
        self.assertIn('data-detail="#2 · RF &amp; co"', s)
        self.assertIn('data-tip="#1 · XGBoost"', s)


class NoNativeTooltipTest(unittest.TestCase):
    def test_charts_use_aria_label_not_svg_title(self):
        for s in (bar_chart(["a"], [1.0], title="T & U"),
                  paired_bar_chart(["a"], [1.0], [2.0], a_name="x", b_name="y", title="T"),
                  score_line_chart([1, 2], [0.7, 0.8], title="T", highlight_x=2, band=0.02),
                  confusion_matrix(1, 2, 3, 4, title="T")):
            self.assertNotIn("<title>", s)
            self.assertIn('aria-label="T', s)

    def test_kaggle_tip_names_the_submission(self):
        s = score_line_chart([1, 2], [0.7, 0.8], title="t", highlight_x=2, band=0.02,
                             details=["#1 · XGBoost", "#2 · RF"])
        self.assertIn('data-tip="#2 · RF"', s)


class PairedBarChartTest(unittest.TestCase):
    def test_paired_bar_chart_has_both_series_and_legend(self):
        s = paired_bar_chart(["rf", "xgb", "dt"], [0.788, 0.770, 0.657], [0.786, 0.793, 0.739],
                             a_name="time-ordered", b_name="shuffled", title="AUC")
        self.assertIn("time-ordered", s)
        self.assertIn("shuffled", s)
        self.assertEqual(s.count('class="bar s-a"'), 3)
        self.assertEqual(s.count('class="bar s-b"'), 3)
        self.assertIn('class="legend" data-series="a"', s)
        self.assertIn('class="legend" data-series="b"', s)
        self.assertIn('data-tip="xgb, shuffled: 0.793"', s)


class ScoreLineChartTest(unittest.TestCase):
    def test_score_line_chart_band_and_divider(self):
        s = score_line_chart(list(range(1, 15)), KAGGLE, title="Kaggle", highlight_x=14, band=0.02,
                             divider_after=9, divider_label="time-ordered validation")
        self.assertIn("0.803", s)
        self.assertIn("time-ordered validation", s)
        self.assertEqual(s.count('class="band"'), 1)


class ScoreLineLabelTest(unittest.TestCase):
    def test_band_label_top_left_of_band(self):
        import re
        s = score_line_chart(list(range(1, 15)), KAGGLE, title="Kaggle", highlight_x=14, band=0.02,
                             divider_after=9, divider_label="time-ordered validation")
        band = re.search(r'class="band"[^>]*y="([\d.]+)"[^>]*height="([\d.]+)"', s)
        top, bottom = float(band.group(1)), float(band.group(1)) + float(band.group(2))
        m = re.search(r'<text x="([\d.]+)" y="([\d.]+)"[^>]*>±0.02 around the best', s)
        label_x, label_y = float(m.group(1)), float(m.group(2))
        divider_x = float(re.search(r'<line x1="([\d.]+)"', s).group(1))
        self.assertTrue(top < label_y <= top + 30, (top, label_y))  # top edge of the band, away from the line
        self.assertLess(label_x + 200, divider_x)  # left of the divider and its label


class ConfusionMatrixTest(unittest.TestCase):
    def test_confusion_matrix_values(self):
        s = confusion_matrix(294, 221, 130, 653, title="Holdout")
        for v in ("294", "221", "130", "653"):
            self.assertIn(f">{v}<", s)


class WellFormedTest(unittest.TestCase):
    def test_svg_is_well_formed(self):
        for s in (
            bar_chart(["a", "b&c"], [1.0, 2.0], title="t & u", reference=("r", 1.5)),
            paired_bar_chart(["a"], [1.0], [2.0], a_name="x", b_name="y", title="t"),
            score_line_chart([1, 2, 3], [0.7, 0.8, 0.75], title="t", highlight_x=2, band=0.02,
                             divider_after=1, divider_label="d"),
            confusion_matrix(1, 2, 3, 4, title="t"),
            score_line_chart([1, 2], [0.7, 0.8], title="t", highlight_x=2, band=0.02, details=["a<b", "c&d"]),
        ):
            ET.fromstring(s)


if __name__ == "__main__":
    unittest.main()
