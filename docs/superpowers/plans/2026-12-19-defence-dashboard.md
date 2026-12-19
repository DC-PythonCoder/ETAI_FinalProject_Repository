# Defence Dashboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `python dashboard/build_dashboard.py` writes one self-contained `dashboard/index.html`: 8 presentation screens with the project's real results.

**Architecture:** Small focused modules in a `dashboard` package: `sources.py` reads everything (latest run reports in `results/`, curated CSVs in `dashboard/data/`, `data/train.csv`, saved PNG outputs inside the notebooks) into one `DashboardData`; `charts.py` turns numbers into inline SVG strings; `screens.py` turns `DashboardData` into 8 `Screen`s; `page.py` wraps them in one HTML document with inline CSS and a small navigation script. Notebook images are read from the `.ipynb` files at build time (instead of the spec's committed `assets/*.png`), so they can never drift from the notebooks.

**Tech Stack:** Python 3 standard library + pandas (already in `requirements.txt`). Tests with `unittest` (stdlib; pytest is not installed and must not be added).

**Spec:** `docs/superpowers/specs/2026-12-19-defence-dashboard-design.md`

## Global Constraints

- Output is one file, `dashboard/index.html`, opened by double-click, offline: no `http://` / `https://` URLs in any `src`/`href`, no CDN, all images as base64 `data:` URIs.
- No new dependency; do not modify `requirements.txt`, `src/`, `main_*.py`, notebooks or `results/`.
- Exactly 8 screens in the spec's order; one headline, 1–3 big numbers, at most two visuals per screen.
- Light background, one accent colour `#2f5fd0`, grey `#9aa3ad` for reference/floor values, large type (headline ≥ 40px, big numbers ≥ 64px at 1920px width).
- File written as UTF-8 with `<meta charset="utf-8">` (text contains `€`, `²`, `±`, `→`).
- Navigation: Right/Left arrow and PageDown/PageUp, Previous/Next buttons, progress "N / 8" plus bar, URL hash `#N` opens screen N.
- Run all commands from the repo root with `venv/Scripts/python` (Windows) — tests: `venv/Scripts/python -m unittest discover -s dashboard/tests -t . -v`.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Work on branch `dashboard`.

## Review Focus

1. A run report missing or in an older format (e.g. pre-ensemble runs) → build stops with an error naming the file and the missing field, never shows a blank or stale number. (Task 1 test.)
2. A notebook re-saved without outputs → build stops naming the notebook and cell, instead of a broken image. (Task 2 test.)
3. Screen numbers disagreeing with the latest run (spec anti-goal) → the rendered page must contain the parsed values, not literals. (Task 4 test with fixture reports.)
4. Opening in the room with no internet → no external URL anywhere in the page. (Task 4 test.)
5. Hash `#0`, `#9`, `#abc`, or pressing Next on screen 8 → stays within 1–8. (Task 4 JS clamp + manual browser check.)

---

### Task 1: Run-report parsers

**Files:**
- Create: `dashboard/__init__.py` (empty), `dashboard/sources.py`, `dashboard/tests/__init__.py` (empty), `dashboard/tests/test_reports.py`
- Create fixtures: `dashboard/tests/fixtures/classification_run.txt` (copy of `results/classification/run_20261218_174909.txt`), `dashboard/tests/fixtures/regression_run.txt` (copy of `results/regression/run_20261218_174909.txt`)

**Interfaces:**
- Produces in `dashboard/sources.py`:
  - `class ReportError(ValueError)` — message names the file and the missing field.
  - `latest_report(folder: Path) -> Path` — the `run_*.txt` with the greatest name; `ReportError` if none.
  - `@dataclass ClassificationResult: run: str, f1: float, f1_std: float, roc_auc: float, floor_f1: float, deploy_threshold: float, holdout_f1_returns: float, holdout_confusion: tuple[int, int, int, int]` (tn, fp, fn, tp)
  - `@dataclass RegressionResult: run: str, cv_rmse: float, floor_rmse: float, holdout_rmse: float, holdout_mae: float, holdout_r2: float`
  - `parse_classification_report(path: Path) -> ClassificationResult`
  - `parse_regression_report(path: Path) -> RegressionResult`

- [ ] **Step 1: Copy the two fixture reports, write failing tests**

```python
FIX = Path(__file__).parent / "fixtures"

def test_classification_report(self):
    r = parse_classification_report(FIX / "classification_run.txt")
    self.assertEqual(r.run, "20261218_174909")
    self.assertAlmostEqual(r.f1, 0.745); self.assertAlmostEqual(r.f1_std, 0.017)  # nested-CV block, not the first CV block (0.742)
    self.assertAlmostEqual(r.roc_auc, 0.792)
    self.assertAlmostEqual(r.floor_f1, 0.712)
    self.assertAlmostEqual(r.deploy_threshold, 0.45)
    self.assertAlmostEqual(r.holdout_f1_returns, 0.79)
    self.assertEqual(r.holdout_confusion, (294, 221, 130, 653))  # holdout block, not the 4185-row OOF block

def test_regression_report(self):
    r = parse_regression_report(FIX / "regression_run.txt")
    self.assertAlmostEqual(r.holdout_rmse, 2489.39); self.assertAlmostEqual(r.holdout_mae, 1256.69)
    self.assertAlmostEqual(r.holdout_r2, 0.4187, places=4)
    self.assertAlmostEqual(r.floor_rmse, 2473.052)
    self.assertAlmostEqual(r.cv_rmse, 1992.48)  # the first "RMSE:" line, before the holdout section

def test_missing_field_names_file(self):  # Review Focus 1
    p = Path(tempfile.mkdtemp()) / "run_x.txt"; p.write_text("Run: x\nTask: classification\n", encoding="utf-8")
    with self.assertRaises(ReportError) as e: parse_classification_report(p)
    self.assertIn("run_x.txt", str(e.exception))

def test_latest_report(self):  # picks run_20261218_... over run_20261216_...; ReportError on an empty folder
```

- [ ] **Step 2: Run tests, expect ImportError/FAIL**

Run: `venv/Scripts/python -m unittest dashboard.tests.test_reports -v`

- [ ] **Step 3: Implement the parsers**

Read with `encoding="utf-8", errors="replace"` (the `R²` line may be mis-encoded; match it with `R\S*:\s*(-?[\d.]+)`). Anchor each value on the section it belongs to: nested-CV `mean std` table comes after the line starting `Nested cross-validation`; holdout values come after the line starting `Internal chronological holdout`; deployment threshold from the line starting `Deployment threshold` (`: 0.45 (F1 0.761)` → 0.45); holdout F1 for returns is the `f1-score` column of the `1.0` row after the holdout anchor; floor from `No-model floor` (`f1 = 0.712`, regression `= -2473.052` → store positive 2473.052).

- [ ] **Step 4: Run tests, expect PASS**

- [ ] **Step 5: Commit** — `git add dashboard && git commit -m "Add run-report parsers for the defence dashboard"`

---

### Task 2: Curated data, notebook images, dataset facts, `load_all`

**Files:**
- Create: `dashboard/data/validation_schemes.csv`, `dashboard/data/classifiers.csv`, `dashboard/data/regressors.csv`, `dashboard/data/kaggle_history.csv`
- Modify: `dashboard/sources.py`
- Create: `dashboard/tests/test_sources.py`, fixture `dashboard/tests/fixtures/tiny.ipynb` (one code cell with one `image/png` output of a 1×1 PNG, one cell without outputs)

**Interfaces:**
- Consumes: Task 1 parsers and `ReportError`.
- Produces in `dashboard/sources.py`:
  - `notebook_png(notebook: Path, cell: int, index: int = 0) -> bytes` — decoded PNG; `ReportError` naming notebook and cell if absent.
  - `load_table(name: str, data_dir: Path) -> pandas.DataFrame` — reads `data_dir / f"{name}.csv"`, ignoring lines starting with `#`.
  - `@dataclass DatasetFacts: train_rows: int, test_rows: int, returner_share: float` — share = mean of `repeat_purchase_90d` over rows where it is not null.
  - `dataset_facts(train_csv: Path, test_csv: Path) -> DatasetFacts`
  - `segment_counts(path: Path) -> dict[str, int]` — counts of the `segment` column.
  - `@dataclass DashboardData: facts: DatasetFacts, clf: ClassificationResult, reg: RegressionResult, validation: DataFrame, classifiers: DataFrame, regressors: DataFrame, kaggle: DataFrame, segments: dict[str, int], images: dict[str, bytes]`
  - `load_all(repo: Path) -> DashboardData`; `images` keys and sources:
    - `"shap_classifier"` ← `notebooks/04_explainability.ipynb` cell 4, png 0
    - `"shap_customer"` ← `notebooks/04_explainability.ipynb` cell 10, png 0
    - `"calibration"` ← `notebooks/05_open_ended.ipynb` cell 3, png 0

- [ ] **Step 1: Write the four CSVs** (first line a `#` comment naming the source)

`validation_schemes.csv` — `# notebook 02 cell 5, ROC-AUC, default hyperparameters` / `model,chronological,stratified`:
random_forest 0.788 0.786 · logistic_regression 0.774 0.780 · xgboost 0.770 0.793 · gradient_boosting 0.749 0.790 · decision_tree 0.657 0.739

`classifiers.csv` — `# notebook 02 cell 8, chronological CV, default hyperparameters` / `model,roc_auc,f1_best_thr`:
random_forest 0.788 0.749 · oblique_random_forest 0.785 0.749 · adaboost 0.776 0.745 · logistic_regression 0.774 0.744 · xgboost 0.770 0.744 · hist_gradient_boosting 0.767 0.739 · gradient_boosting 0.749 0.727 · naive_bayes 0.684 0.715 · decision_tree 0.657 0.690

`regressors.csv` — `# notebook 03 cell 6, chronological CV, RMSE in EUR` / `model,rmse_raw,rmse_log`:
random_forest 1938.8 2289.4 · extra_trees 1950.6 2231.2 · hist_gradient_boosting 2010.0 2253.7 · xgboost 2015.7 2297.8 · ridge 2164.2 10100.1

`kaggle_history.csv` — `# README "History of Kaggle submissions"` / `n,date,label,score,phase` (phase `shuffled_cv` for 1–9, `time_aware` for 10–14):
1 24/11 XGBoost 0.79342 · 2 09/12 Logistic regression 0.78239 · 3 09/12 Naive Bayes 0.68902 · 4 09/12 Decision tree 0.75500 · 5 09/12 Random forest 0.79411 · 6 09/12 Oblique random forest 0.78260 · 7 09/12 AdaBoost 0.78422 · 8 09/12 Hist gradient boosting 0.78604 · 9 09/12 Gradient boosting 0.79396 · 10 14/12 Everyone returns (baseline) 0.76409 · 11 14/12 RF threshold 0.47 0.78048 · 12 14/12 RF no class_weight 0.79807 · 13 14/12 Ensemble RF+LR+XGB 0.79197 · 14 16/12 Ensemble + per-member selection 0.80303

- [ ] **Step 2: Write failing tests**

```python
def test_notebook_png(self):        # returns bytes starting with b"\x89PNG" from tiny.ipynb cell 0
def test_notebook_png_missing(self): # Review Focus 2: cell 1 → ReportError whose message contains "tiny.ipynb" and "cell 1"
def test_load_table_skips_comment(self):  # load_table("kaggle_history", REPO/"dashboard/data") → 14 rows, max score 0.80303
def test_dataset_facts(self):       # on real data: train_rows 6534, test_rows 986, 0.55 < returner_share < 0.57
def test_load_all_real_repo(self):  # load_all(REPO): clf.run equals the newest run file name stem minus "run_"; 3 images; segments sum to 986
```

- [ ] **Step 3: Run, expect FAIL** — `venv/Scripts/python -m unittest dashboard.tests.test_sources -v`
- [ ] **Step 4: Implement** the functions above in `sources.py`. `load_all` uses `latest_report(repo/"results/classification")` and `latest_report(repo/"results/regression")`, `results/open_ended/customer_segments.csv`, `data/train.csv`, `data/test.csv`.
- [ ] **Step 5: Run, expect PASS** (both test modules)
- [ ] **Step 6: Commit** — `git add dashboard && git commit -m "Add curated dashboard data and loaders"`

---

### Task 3: Inline SVG charts

**Files:**
- Create: `dashboard/charts.py`, `dashboard/tests/test_charts.py`

**Interfaces:**
- Produces (every function returns an `<svg ...>` string with a `viewBox`, `width="100%"`, `role="img"` and `<title>`; text uses `font-family: inherit`; values formatted with the given `fmt` format spec; labels are HTML-escaped):
  - `bar_chart(labels: list[str], values: list[float], *, title: str, fmt: str = ".3f", highlight: str | None = None, reference: tuple[str, float] | None = None, lower_is_better: bool = False) -> str` — horizontal bars, one label per row, value at bar end; `highlight` label in accent, others in a light accent tint; `reference` drawn as a grey dashed vertical line labelled with its name and value; axis starts at a rounded value just below the minimum (not 0) so close scores stay readable.
  - `paired_bar_chart(labels: list[str], a: list[float], b: list[float], *, a_name: str, b_name: str, title: str, fmt: str = ".3f") -> str` — two bars per label (a in accent, b in grey) with a legend.
  - `score_line_chart(xs: list[int], ys: list[float], *, title: str, highlight_x: int, band: float, divider_after: int | None = None, divider_label: str = "", fmt: str = ".3f") -> str` — points joined by a line; `highlight_x` point larger with its value printed; a shaded band of ±`band` around that point's value; optional vertical divider between `divider_after` and the next x, with its label.
  - `confusion_matrix(tn: int, fp: int, fn: int, tp: int, *, title: str) -> str` — 2×2 grid, rows "actual: no return / returns", columns "predicted: no return / returns", correct cells in accent tint.

- [ ] **Step 1: Write failing tests**

```python
def test_bar_chart_contents(self):
    s = bar_chart(["a", "b<c"], [0.792, 0.712], title="T", highlight="a", reference=("floor", 0.712))
    self.assertTrue(s.startswith("<svg")); self.assertIn("0.792", s); self.assertIn("b&lt;c", s)
    self.assertIn("#2f5fd0", s); self.assertIn("stroke-dasharray", s)
def test_paired_bar_chart_has_both_series_and_legend(self):  # both a_name and b_name present, 2*len(labels) <rect class="bar">
def test_score_line_chart_band_and_divider(self):          # highlight_x=14 of ys ending 0.80303 → contains "0.803"; contains divider_label text; one band <rect class="band">
def test_confusion_matrix_values(self):                     # contains "294", "221", "130", "653"
def test_svg_is_well_formed(self):                          # xml.etree.ElementTree.fromstring parses each of the four outputs
```

- [ ] **Step 2: Run, expect FAIL** — `venv/Scripts/python -m unittest dashboard.tests.test_charts -v`
- [ ] **Step 3: Implement** with string building (`html.escape` for text); fixed internal width 800 and height scaled to row count.
- [ ] **Step 4: Run, expect PASS**
- [ ] **Step 5: Commit** — `git add dashboard && git commit -m "Add inline SVG chart helpers"`

---

### Task 4: Screens, page, build script, README

**Files:**
- Create: `dashboard/screens.py`, `dashboard/page.py`, `dashboard/build_dashboard.py`, `dashboard/tests/test_page.py`
- Create (generated, committed): `dashboard/index.html`
- Modify: `README.md` (new section "Defence dashboard" after "How to run"; add `dashboard/` to the repository-structure block)

**Interfaces:**
- Consumes: `DashboardData`/`load_all` (Task 2), chart functions (Task 3).
- Produces:
  - `screens.py`: `@dataclass BigNumber: value: str, label: str`; `@dataclass Screen: key: str, title: str, headline: str, numbers: list[BigNumber], visuals: list[str], note: str = ""` (`visuals` are SVG strings or `<img>` tags); `build_screens(d: DashboardData) -> list[Screen]`; `img_tag(png: bytes, alt: str) -> str` (base64 `data:image/png`).
  - `page.py`: `render_page(screens: list[Screen], *, generated_from: str) -> str` (full document; `generated_from` shown in small type on screen 1, e.g. "classification run 20261218_174909 · regression run 20261218_174909").
  - `build_dashboard.py`: `main(repo: Path | None = None, out: Path | None = None) -> Path`; when run as a script it inserts the repo root into `sys.path`, builds, writes UTF-8, prints the output path.

Screen content (numbers from `d`, formatted as shown; headlines may be polished but keep the claim):

| key | title | headline | big numbers | visuals |
|---|---|---|---|---|
| problem | The problem | For every purchase: will the customer buy again within 90 days, and how much will they spend? | `6,534` training purchases · `986` test purchases · `{returner_share:.0%}` return | a 3-box SVG flow: "purchase" → "P(return) ≥ threshold?" → "spend in 90 days (only if yes)" |
| cleaning | Data and cleaning | Before modelling, the data needed fixing | `65` empty rows removed · `31 + 4` placeholder amounts of 1,000,000,000 (train + test) · `6,469` purchases kept | an HTML list: placeholders → missing; negative times/amounts → missing; average purchase value rebuilt as total ÷ count (holds for 98.9% of rows); test rows never dropped |
| validation | Honest validation | Shuffled CV made boosting look better than it is | `+0.024` XGBoost ROC-AUC with shuffled CV · `90-day` gap between training and validation | `paired_bar_chart` from `validation` (a = time-ordered, b = shuffled) |
| classifier | Will they come back? | The ensemble beats "everyone returns", but modestly | `F1 {clf.f1:.3f}` vs `{clf.floor_f1:.3f}` · `ROC-AUC {clf.roc_auc:.3f}` · `threshold {clf.deploy_threshold:.2f}` | `bar_chart` of `classifiers.roc_auc` plus a first row "Final ensemble (tuned)" = `clf.roc_auc`, highlighted; `confusion_matrix(*clf.holdout_confusion)` titled "Holdout (latest 20%), F1 for returners {holdout_f1_returns:.2f}" |
| regression | How much will they spend? | Spend is skewed; a raw-target random forest wins | `{reg.holdout_rmse:,.0f} €` RMSE · `R² {reg.holdout_r2:.2f}` · `{reg.floor_rmse:,.0f} €` no-model floor (CV) | `paired_bar_chart` of `regressors` without ridge (a = raw, b = log1p), `fmt=",.0f"`; note "Ridge with a log target: RMSE 10,100 € (off the chart)" |
| explain | What drives the predictions | SHAP: which inputs push P(return) up or down | (none) | `img_tag(images["shap_classifier"])`, `img_tag(images["shap_customer"])` |
| beyond | Beyond the brief | Probabilities are usable for ranking customers | `{segments["retain"]}` customers to retain · `{segments["win back"]}` to win back | `img_tag(images["calibration"])`; `bar_chart` of `segments` counts with `fmt="d"` |
| kaggle | Kaggle journey | From 0.764 ("everyone returns") to 0.803 | `0.803` best public F1 · `14` submissions · `±0.02` leaderboard noise | `score_line_chart(n, score, highlight_x=14, band=0.02, divider_after=9, divider_label="time-ordered validation")` |

- [ ] **Step 1: Write failing tests** (build from the fixture reports by passing a `DashboardData` whose `clf`/`reg` come from Task 1 fixtures, rest from `load_all(REPO)`)

```python
def test_eight_screens_in_order(self):   # keys == ["problem","cleaning","validation","classifier","regression","explain","beyond","kaggle"]
def test_numbers_come_from_reports(self): # Review Focus 3: replace clf with dataclasses.replace(clf, f1=0.777) → page contains "0.777", not "0.745"
def test_offline(self):                  # Review Focus 4: re.search(r'(src|href)\s*=\s*"https?://', html) is None; no "<script src="
def test_utf8_and_symbols(self):         # main(out=tmp) file decodes as UTF-8 and contains "€" and '<meta charset="utf-8">'
def test_navigation_script_present(self): # html contains "ArrowRight", "location.hash", and the clamp expression from Step 3
```

- [ ] **Step 2: Run, expect FAIL** — `venv/Scripts/python -m unittest dashboard.tests.test_page -v`
- [ ] **Step 3: Implement `screens.py`, `page.py`, `build_dashboard.py`**

Page layout: each screen is a `<section class="screen" id="s{N}">`, only the current one visible, filling the window: title (small caps, grey), headline, a row of big numbers, then visuals side by side (stacked below 1000px width). Footer: Previous button, progress bar + "N / 8", Next button. Navigation script (inline, ~25 lines) — the clamp is the part tests and Review Focus 5 depend on:

```js
function go(n){ n = Math.min(8, Math.max(1, parseInt(n, 10) || 1)); /* show s{n}, update progress, history.replaceState(null, "", "#" + n) */ }
```

Keys: ArrowRight/PageDown/Space → next, ArrowLeft/PageUp → previous, Home/End → 1/8. On load and on `hashchange`: `go(location.hash.slice(1))`.

- [ ] **Step 4: Run all tests, expect PASS** — `venv/Scripts/python -m unittest discover -s dashboard/tests -t . -v`
- [ ] **Step 5: Build the real page** — `venv/Scripts/python dashboard/build_dashboard.py` → prints `dashboard\index.html`; file size under 5 MB.
- [ ] **Step 6: Browser check** — open `dashboard/index.html` (Orca browser or default browser) at 1920×1080: all 8 screens readable, charts not clipped, Next on 8 stays on 8, `#0`/`#9`/`#abc` show screens 1/8/1, numbers on screens 4 and 5 equal the latest run reports. Fix and rebuild if anything is off.
- [ ] **Step 7: README section** — "Defence dashboard": `python dashboard/build_dashboard.py` (after steps 1–4 of "How to run"; rebuild after retraining), then open `dashboard/index.html`; arrow keys to move; numbers on screens 4–5 come from the latest run reports, the others from `dashboard/data/` (copied from the notebooks).
- [ ] **Step 8: Commit** — `git add dashboard README.md && git commit -m "Add defence dashboard (8-screen static HTML)"`
