# Dashboard: one page + interactive — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Turn `dashboard/index.html` into one scrolling, interactive page (spec revision (b)).
**Architecture:** Charts emit `data-tip` attributes and series/legend hooks; `screens.py` adds an `explore` section whose table data is embedded as JSON; `page.py` renders stacked sections, a sticky menu and one inline script (tooltip, legend toggle, Kaggle detail, explorer, menu highlight).
**Tech Stack:** Python stdlib + pandas, inline vanilla JS, `unittest`.
**Spec:** `docs/superpowers/specs/2026-12-19-defence-dashboard-design.md` (revision (b))

## Global Constraints
- Offline single file, no external URLs, no new dependency, pipeline/notebooks/results untouched.
- Section order: problem, cleaning, validation, classifier, regression, explain, beyond, explore, kaggle.
- Explorer rows come only from `results/open_ended/customer_segments.csv`; embedded JSON must not be able to close the `<script>` tag (`</` escaped).
- Tests: `./venv/Scripts/python -m unittest discover -s dashboard/tests -t .`

## Review Focus
1. A customer ID / segment text containing `<`/`</script>` → page still parses (JSON `</` escaped; table cells set via textContent). (Task 2 test)
2. Search with no match → table shows "No matching purchases", pager shows 0. (browser check)
3. Hiding both series of a paired chart → chart stays, legend can bring them back. (browser check)
4. Narrow window (≤1000px) → menu wraps/scrolls horizontally, no overlap with content. (browser check)
5. Tooltip near the right/bottom edge → stays inside the window. (browser check)

### Task 1: Interactive chart hooks (`dashboard/charts.py`)
- Every bar/point/matrix cell gets `data-tip="<label>: <value>"` (escaped). Paired bars get `class="bar s-a"` / `class="bar s-b"`, legend groups `class="legend" data-series="a|b"` with `cursor:pointer`.
- `score_line_chart(..., details: list[str] | None = None)`: each point gets `class="pt" data-detail="<details[i]>"` and a tip.
- Tests (update `test_charts.py`): bar tips contain `Random forest: 0.788`-style text; paired chart has 3 `s-a` and 3 `s-b` bars and 2 legend groups; line chart points carry `data-detail`; matrix cells carry tips like `actual returns, predicted returns: 653`; existing well-formed test still passes.

### Task 2: Explorer data + section (`sources.py`, `screens.py`)
- `DashboardData.purchases: pd.DataFrame` (customer_segments.csv); `segments` stays derived from it.
- `screens.explorer_html(purchases: DataFrame) -> str`: chips container, search input, table skeleton, pager, and `<script type="application/json" id="purchases-data">` with rows `[ID, customer_id, p_return(3dp), spend_if_returns(0dp), expected_spend(0dp), segment]`, `</` → `<\/`.
- `build_screens` returns 9 screens with `explore` after `beyond`; Kaggle chart gets `details` from `kaggle_history.csv`.
- Tests: 9 keys in order; explorer JSON parses to 986 rows; a row with segment `</script><b>x` round-trips and the raw `</script><b>` is absent from the HTML.

### Task 3: One-page layout + script (`page.py`), README, rebuild
- Sections stacked (`<section id="{key}">`), sticky `<nav>` with one link per section, active link via IntersectionObserver; slide nav/progress/hash clamp removed.
- Script: tooltip div positioned near cursor and clamped to the viewport; legend click toggles `.hide-a/.hide-b` on the svg; Kaggle point click fills `.kaggle-detail`; explorer: filter chips with counts, search (ID or customer), sortable headers (toggle asc/desc, indicator), 25 rows/page, "No matching purchases".
- Tests (update `test_page.py`): 9 `<section` with ids in order, 9 nav links `href="#key"`, no `ArrowRight`/`Previous`, script contains `IntersectionObserver`, `data-tip`, `purchases-data`; offline + UTF-8 tests stay.
- README "Defence dashboard" paragraph updated (scroll/menu, hover, explorer). Rebuild `index.html`; browser check of Review Focus 2–5 and one tooltip, one legend toggle, one Kaggle click, one sort, one filter.
