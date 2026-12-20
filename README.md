# ETAI 2026/27 · Everything & Then Some

**Github link: https://github.com/DC-PythonCoder/ETAI_FinalProject_Repository**

## Introduction

Everything & Then Some is a wholesaler whose customers buy at different intervals. At each purchase, the commercial team wants to know **whether the customer will buy again within 90 days** and **how much they will spend over those 90 days**. These forecasts help prioritise retention and win-back campaigns.

Each row represents one purchase. After cleaning, 6,469 purchases train the classifier and 3,425 purchases with a return and known spend train the regressor.

The classifier averages return probabilities from random forest, logistic regression and XGBoost. A second random forest estimates spend in euros conditional on returning. Batch predictions include spend only for predicted returners.

**The pipeline is already fully pre-run and so you do not need to run it again fully unless you want to.**

## Run Pipeline

Run commands from the repository root. To view the existing dashboard, open [dashboard/index.html](dashboard/index.html) locally in a browser. It works offline.

### 1. Set up Python

Use Python 3.14 (tested on Windows with 64-bit Python 3.14.3). Create `venv` once and activate it in each new terminal.

**Windows PowerShell**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If activation is blocked, use `.\venv\Scripts\python.exe` in place of `python` below.

**Windows Git Bash**

```bash
python -m venv venv
source venv/Scripts/activate
```

**macOS**

```bash
python3.14 -m venv venv
source venv/bin/activate
```

If XGBoost cannot find `libomp.dylib`, run `brew install libomp`.

**Install dependencies on either platform**

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

### 2. Train and predict

Run these commands in order. Training includes nested cross-validation and 30 Optuna trials per search. Allow several minutes per model. The `--predict` commands load saved models without retraining.

```bash
python main_classification.py             # Train and save the classifier
python main_classification.py --predict   # Score test.csv and write the Kaggle CSV
python main_regression.py                 # Train on actual returners with known spend
python main_regression.py --predict       # Score customers flagged by the classifier
```

The classifier writes [kaggle_submissions/kaggle_submission.csv](kaggle_submissions/kaggle_submission.csv). Both prediction commands overwrite current outputs. After changing the classifier, rerun both prediction commands in order so the spend forecasts cover the same predicted returners.

For separate experiments, copy `config.yaml`, set distinct output paths and pass `--config path/to/config.yaml` to each script. Point regression at the matching classification CSV.

### 3. Test one purchase

With both models saved, run either example.

```bash
python predict_client.py --input-json purchase.json       # Existing customer
python predict_client.py --input-json purchase_new.json   # First purchase
```

For your own JSON, supply `purchase_date`, numeric `Total a Pagar` and available fields from `data/test.csv`. Include `customer_id` to link history. Set `prior_purchase_count` to 0 for a first purchase. Omit future outcomes.

The client prints the return probability, threshold, decision, spend if the customer returns, spend after applying the decision (zero for a negative decision) and probability-weighted expected spend.

### 4. Refresh the analysis and dashboard

After both prediction commands, refresh the explanations and customer segments, then rebuild the dashboard and run the tests.

```bash
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/04_explainability.ipynb
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/05_open_ended.ipynb
python dashboard/build_dashboard.py
python -m unittest discover
```

Open [dashboard/index.html](dashboard/index.html). The build checks that plots, predictions and segments match the latest runs. To reproduce the full analysis, launch `python -m notebook`, select the project environment and run notebooks **01–05 in order**, saving each with its outputs. Althought notebooks 1-3 are not necessary to be rerun to update the dashboard.

## Current Results

**20 December 2026** · Five chronological folds with a 90-day gap. The latest 20% of purchases were examined in earlier experiments, so treat that period as a retrospective check.

| Task | Nested validation, fold means | Latest period |
|---|---|---|
| [Repeat purchase · soft voting](results/classification/run_20261220_190736.txt) | F1 0.746, ROC-AUC 0.791 | F1 0.787 at threshold 0.44 |
| [Spend on actual returners · random forest](results/regression/run_20261220_192222.txt) | RMSE €1,897, MAE €1,226 | RMSE €2,512, MAE €1,257, R² 0.408 |

After refitting on all labelled purchases, the ensemble used a **0.45 deployment threshold**. It predicted a return for **717 of 986** test purchases. The regressor produced spend forecasts for those 717 purchases.

Compared with the original rerun, mean validation RMSE fell from €1,990 to €1,897 while latest-period RMSE rose from €2,489 to €2,512.

## Kaggle Submission History

Group01 selected [submission #15](kaggle_submissions/kaggle_submission.csv) for [Kaggle final scoring](https://www.kaggle.com/competitions/customer-repurchase-prediction/submissions). It scored **0.80198 public F1**.

| # | Date (2026) | Model or change | Threshold | Public F1 |
|---:|:---|:---|---:|---:|
| 1 | 24 Nov | XGBoost | — | 0.79342 |
| 2 | 9 Dec | Logistic regression | — | 0.78239 |
| 3 | 9 Dec | Naive Bayes | — | 0.68902 |
| 4 | 9 Dec | Decision tree | — | 0.75500 |
| 5 | 9 Dec | Random forest | — | 0.79411 |
| 6 | 9 Dec | Oblique random forest | — | 0.78260 |
| 7 | 9 Dec | AdaBoost | — | 0.78422 |
| 8 | 9 Dec | Histogram gradient boosting | — | 0.78604 |
| 9 | 9 Dec | Gradient boosting | — | 0.79396 |
| 10 | 14 Dec | Baseline predicting every customer returns | — | 0.76409 |
| 11 | 14 Dec | Random forest with balanced class weights | 0.47 | 0.78048 |
| 12 | 14 Dec | Random forest without class weights | 0.43 | 0.79807 |
| 13 | 14 Dec | Random forest + logistic regression + XGBoost | 0.44 | 0.79197 |
| 14 | 16 Dec | Soft voting ensemble · ANOVA for random forest, RFE for logistic regression, all features for XGBoost. With separate feature selection per model | 0.46 | **0.80303** |
| 15 | 20 Dec | Final Soft voting ensemble · ANOVA for random forest, RFE for logistic regression, all features for XGBoost. With separate feature selection per model | 0.45 | **0.80198** |

Runs 1–9 used shuffled stratified cross-validation. After the baseline in run 10, runs 11–15 used chronological validation with a 90-day gap. A dash means the threshold was unrecorded or inapplicable.

## Project Structure

<details>
<summary>File guide · expand to see all folders and files</summary>

Repeated reports and submissions are grouped by filename pattern. Each `__init__.py` marks a Python package.

```text
README.md                          Project guide and results
config.yaml                        Shared settings, models, search spaces and paths
requirements.txt                   Pinned Python dependencies
main_classification.py             Classifier training and batch prediction
main_regression.py                 Spend training and batch prediction
predict_client.py                  Single-purchase JSON interface
purchase.json                      Existing-customer example
purchase_new.json                  First-purchase example
.gitignore                         Local files excluded from Git
.gitattributes                     Source archive exclusions
projectinstructions.pdf            Assignment and marking criteria (local only)

data/
  README.md                        Data dictionary and preparation notes
  train.csv                        6,534 labelled purchase occasions
  test.csv                         986 later purchases to score
  clientes.csv                     Customer attributes joined by customer_id
  sample_submission.csv            Required Kaggle columns and ID order

src/
  __init__.py
  config.py                        Merge shared and task settings
  data.py                          Load CSVs and validate client input
  cleaning.py                      Repair invalid values and remove training duplicates
  features.py                      Build purchase features and fold-specific history
  preprocessing.py                 Impute, encode, scale and handle outliers
  selection.py                     Filter, embedded, recursive and voting selectors
  model.py                         Build estimators, pipelines and ensembles
  validation.py                    Chronological splits and 90-day gaps
  tuning.py                        Optuna search and nested validation
  evaluate.py                      Metrics, thresholds and paired comparisons
  experiments.py                   Compare models, features and selector stability
  explain.py                       SHAP and LIME explanations
  results.py                       Save reports, track scores and load models

notebooks/
  01_eda_cleaning.ipynb            Explore data and audit repairs
  02_classification_experiments.ipynb  Compare nine classifiers and ensembles
  03_regression_experiments.ipynb  Compare seven regressors and spend strategies
  04_explainability.ipynb          Explain both models globally and individually
  05_open_ended.ipynb              Calibration, stability, spend intervals and segments

results/
  classification/
    classifier.joblib              Fitted ensemble and deployment threshold
    classification_predictions.csv  Decisions and probabilities for every test ID
    runs.csv                       Classification scores and parameters
    run_*.txt                      Dated classification reports
  regression/
    regressor.joblib               Fitted spend model
    regression_predictions.csv     Spend forecasts for predicted returners
    runs.csv                       Regression scores and parameters
    run_*.txt                      Dated regression reports
  previous_protocol/
    classification.txt             Original classifier rerun
    regression.txt                 Original regressor rerun
  open_ended/customer_segments.csv Purchase-level priorities and expected spend

kaggle_submissions/
  kaggle_submission.csv            Current pipeline output
  2026-*.csv                       Archived baseline, single-model and ensemble entries

dashboard/
  __init__.py
  build_dashboard.py               Generate the offline dashboard
  sources.py                       Read reports, tables and plots, check consistency
  charts.py                        Draw interactive SVG charts
  screens.py                       Assemble the nine dashboard sections
  page.py                          Render HTML, styles and browser interactions
  index.html                       Ready-to-open dashboard
  data/
    classifiers.csv                Classifier comparisons
    regressors.csv                 Raw versus log-target comparisons
    validation_schemes.csv         Shuffled versus chronological scores
    kaggle_history.csv             Submission history and public F1
  tests/
    __init__.py
    test_charts.py                 Check chart output and tooltips
    test_page.py                   Check layout, interactions and offline build
    test_reports.py                Check report parsing and model identity
    test_sources.py                Check data and notebook inputs
    fixtures/
      classification_run.txt       Sample classifier report
      regression_run.txt           Sample regressor report
      tiny.ipynb                   Minimal notebook for image extraction tests

tests/
  __init__.py
  test_pipeline.py                 History isolation, cleaning, training and prediction

docs/superpowers/
  specs/2026-12-19-defence-dashboard-design.md  Dashboard design
  plans/2026-12-19-defence-dashboard.md         Initial build plan
  plans/2026-12-19-dashboard-one-page.md        Interactive redesign plan
```

</details>

## Pipeline Construction History

| 2026 | Milestone |
|---|---|
| 16–17 Nov | Adapted the classroom pipeline to purchase data, completed initial exploration and built the classification workflow. |
| 24–28 Nov | Added regression, batch predictions, a JSON client and setup documentation. The first XGBoost submission scored 0.79342. |
| 9–13 Dec | Compared nine classifiers, archived reports and tracked submissions. Random forest led the first round at 0.79411. |
| 14–15 Dec | Unified configuration, cleaned placeholder values and replaced shuffled validation with chronological folds. Added purchase history, customer attributes, nested tuning, preprocessing comparisons, explanations and commercial analysis. |
| 16 Dec | Compared selectors against noise and across folds. Combined an ANOVA-filtered forest, logistic regression with recursive elimination and XGBoost using all inputs. This submission scored 0.80303. |
| 19 Dec | Built the offline dashboard, then added interactive charts, submission details and a searchable purchase explorer. |
| 20 Dec | Reran the original pipeline, pinned dependencies and repaired inconsistent historical amounts and timing. Restricted history to each fold’s training rows and outcomes known at purchase time. Excluded spend outcomes from classification and separated evaluation and deployment thresholds. |
| 20 Dec | Compared forest blends and selected Ridge-based recursive elimination for spend. Refreshed all notebooks, verified SHAP values, added dashboard consistency checks and passed 51 tests. A clean Windows rerun reproduced the Kaggle and regression CSVs byte for byte. |

### Final verification · 20 December 2026

1. Trained the soft voting classifier and random forest regressor from `config.yaml`, regenerated both prediction files and performed submission #15.
2. Reran notebook 04 for SHAP and LIME explanations and notebook 05 for commercial analysis and customer segments. Rebuilt and reviewed the offline dashboard.
3. Passed the unit test suite and verified the client with both `purchase.json` (existing customer) and `purchase_new.json` (new customer).
