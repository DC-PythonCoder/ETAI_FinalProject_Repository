# ETAI 2026/27 — Everything & Then Some

For every new purchase we predict **(1) whether the customer buys again within 90 days** (classification, Kaggle metric F1) and **(2) how much they will spend in those 90 days** (regression, only for customers predicted to return).

## Repository structure

```text
config.yaml                 every setting that can change without editing code (common + classification + regression)
main_classification.py      train the classifier | --predict: test predictions + Kaggle submission
main_regression.py          train the regressor  | --predict: spend for predicted returners
predict_client.py           client interface: one purchase (JSON) -> probability, decision, expected spend
purchase.json               example purchase for the client interface
src/
  config.py                 loads config.yaml (common section merged with the task section)
  data.py                   loading train/test/one-purchase data
  cleaning.py               deterministic cleaning (placeholders, invalid values, 1e9 sentinels, duplicates)
  features.py               feature engineering (rhythm, trend, basket, calendar, customer history, clientes) + feature matrix
  preprocessing.py          fitted preprocessing: imputation (median/KNN/iterative), outlier treatment (clipping, Isolation Forest score), encoding, scaling
  validation.py             chronological holdout and forward-chaining CV with a 90-day gap
  selection.py              feature selectors: ANOVA / mutual-information filter, correlation filter, model-based (RF, L1), RFE, voting
  model.py                  model zoo and Pipeline: prep -> select -> model; soft-voting ensemble of such pipelines
  tuning.py                 Optuna tuning + nested CV
  evaluate.py               metrics, F1-optimal threshold, reports, corrected paired t-test
  results.py                run reports and scoreboards in results/
  experiments.py            helpers for the comparison notebooks (not used by the terminal pipeline)
  explain.py                SHAP and LIME helpers
notebooks/
  01_eda_cleaning.ipynb             data exploration, cleaning decisions, which clientes.csv columns are usable
  02_classification_experiments.ipynb  metric, validation scheme, 9 algorithms, feature engineering, selection, tuning, threshold
  03_regression_experiments.ipynb      target, log vs raw target, 7 algorithms, features, tuning, combining with the classifier
  04_explainability.ipynb           SHAP (global + individual) and LIME for both models
  05_open_ended.ipynb               calibration, stability over time, spend uncertainty ranges, customer action list
data/                       train.csv, test.csv, clientes.csv, sample_submission.csv (never modified)
results/                    saved models, predictions, run reports, scoreboards (runs.csv)
kaggle_submissions/         kaggle_submission.csv = latest pipeline output (the file to upload); dated copies = every file sent to Kaggle, with its public score
dashboard/                  defence dashboard: build_dashboard.py writes index.html (one interactive page); data/ = numbers copied from the notebooks
```

Notebooks only analyse and explain; all reusable logic lives in `src/`, and the final results are produced from the terminal. Run the notebooks after training (notebooks 02–05 read the saved models and scoreboards); start Jupyter from the repository root with `jupyter notebook`.

## Current results

| | Validation (chronological CV, 90-day gap) | Internal holdout (latest 20% of purchases) |
|---|---|---|
| Classification, soft-voting ensemble (random forest + logistic regression + XGBoost) | F1 0.743, ROC-AUC 0.792, average precision 0.843 ("everyone returns": F1 0.712) | F1 (returns) 0.77 with the development-only threshold 0.48; deployment threshold 0.46 |
| Regression, random forest (iterative imputation), actual returners | RMSE 1,980 EUR, MAE 1,260 EUR (mean-prediction floor: RMSE 2,473) | RMSE 2,489 EUR, MAE 1,257 EUR, R² 0.42 |

## Setup (once per computer)

Run from the repository root.

**macOS / Linux**

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process Bypass` and activate again. In Command Prompt use `venv\Scripts\activate.bat`.

## How to run

The commands are the same on macOS and Windows. Run them in this order; prediction commands load the saved models and never retrain.

```bash
python main_classification.py              # 1. train + evaluate + save results/classification/classifier.joblib
python main_classification.py --predict    # 2. kaggle_submissions/kaggle_submission.csv (986 rows: ID, repeat_purchase_90d)
python main_regression.py                  # 3. train + evaluate + save results/regression/regressor.joblib
python main_regression.py --predict        # 4. results/regression/regression_predictions.csv (ID, repeat_purchase_90d, spend_next_90d)
python predict_client.py --input-json purchase.json   # 5. one new purchase
```

Step 3 does not need the classifier (the regressor is trained on actual returners). Step 4 needs the output of step 2. Step 5 needs both saved models.

The client interface prints:

```json
{
  "repeat_probability": 0.9478,
  "decision_threshold": 0.43,
  "repeat_purchase_90d": 1,
  "spend_if_returns_eur": 2211.47,
  "predicted_spend_next_90d_eur": 2211.47,
  "expected_spend_next_90d_eur": 2095.96
}
```

`predicted_spend_next_90d_eur` is 0 when the decision is 0, so both answers agree; `expected_spend_next_90d_eur` = probability × spend if returns, useful to rank customers by value.

For a new customer, history fields that do not exist yet can be left out of the JSON; the fitted imputers fill them. Future outcomes must never be supplied.

To use another configuration file: `--config path/to/config.yaml` (all three scripts).

## Defence dashboard

A one-page, interactive presentation for the defence (problem, cleaning, validation, classifier, regressor, SHAP, open-ended extension, test-purchase explorer, Kaggle) in one offline HTML file.

**How to launch**

1. Open `dashboard/index.html` in any browser: double-click it, or from the repository root run
   ```bash
   start dashboard\index.html      # Windows
   open dashboard/index.html       # macOS
   xdg-open dashboard/index.html   # Linux
   ```
   The file is committed and self-contained, so no internet, server or Python is needed to view it.
2. Only after retraining (steps 1-4 above), rebuild it with the project venv active:
   ```bash
   python dashboard/build_dashboard.py   # rewrites dashboard/index.html
   ```

Scroll, or jump with the menu at the top; hover any bar, point or cell for its exact value; click a legend entry to hide/show a series and a Kaggle point to see that submission. The explorer lists all 986 test purchases with segment filters, search and sortable columns. Sections 4, 5, 7 and 8 read the latest run reports and results in `results/`; the experiment comparisons come from `dashboard/data/` (copied from notebooks 02 and 03) and the SHAP and calibration plots from the saved outputs of notebooks 04 and 05. Tests: `python -m unittest discover -s dashboard/tests -t .`

## Model assessment

- **Cleaning** (`src/cleaning.py`, decisions in `notebooks/01_eda_cleaning.ipynb`): 65 empty training rows removed (6,469 remain); categorical placeholders, negative elapsed times/amounts and the `1,000,000,000` sentinel (31 train / 4 test rows) become missing; a missing `prior_mean_purchase_value` is rebuilt as `prior_total_spend / prior_purchase_count`. Test rows are never dropped.
- **Time-aware validation** (`src/validation.py`): both targets look 90 days ahead, so a random split lets the model train on purchases whose labels depend on the validation period. We use the latest 20% of purchases as a locked internal holdout and forward-chaining CV on the rest, each with a **90-day gap** between training and validation rows. `cv.scheme: stratified` is kept only to show how optimistic shuffled CV is.
- **Features** (`src/features.py`, switched on in `config.yaml` → `features`): the original columns plus customer rhythm, spend trend, basket, calendar, the customer's own past outcomes (only those already known 90 days before the purchase) and two columns of `clientes.csv`. Each test row uses only itself, the training data and `clientes.csv`.
- **Classification** (notebook 02): F1 as selection metric (Kaggle metric), ROC-AUC and average precision to compare ranking, always against the "everyone returns" floor; 9 single algorithms compared, final model a soft-voting ensemble of random forest, logistic regression and XGBoost (best chronological-CV ROC-AUC); recency weighting tested and rejected; Optuna tuning of all three members with nested CV. Decision threshold: F1-optimal on out-of-fold probabilities of the final hyperparameters; for the internal holdout report it is chosen on development rows only, for the saved model on a chronological CV over all labelled rows (the return rate rises in recent years, so the latest period must count).
- **Regression** (notebook 03): trained on returners with known spend only (3,425 rows), raw target (a `log1p` target was tested and underestimates the mean); random forest chosen among 7 algorithms; RMSE, MAE and R² on actual returners; applied only to predicted returners, so both outputs are coherent.
- **Preprocessing** (notebooks 02 and 03, section 5): imputation (median / KNN / iterative MICE-style), encoding (one-hot / target / count), scaling and outlier treatment (none / clipping / Isolation Forest anomaly score) compared one at a time. Classification keeps median + one-hot + robust scaling, no outlier treatment (nothing improved the ensemble); regression uses iterative imputation (lower RMSE in 4/5 folds and on the holdout). Rows are never removed as outliers: every test purchase needs a prediction.
- **Feature selection** (notebook 02, section 6; `src/selection.py`): filter (ANOVA, mutual information, correlation), embedded (random-forest importance, L1), wrapper (RFE) and voting selectors compared with a noise test, per-member CV and fold-to-fold stability. Each ensemble member has its own selector: random forest ANOVA filter (k tuned), logistic regression RFE (k tuned), XGBoost none. Regression keeps the F-test filter (notebook 03).
- Imputation, outlier treatment, encoding, scaling and feature selection are fitted inside each training fold. Setting `tuning.enabled: true` runs Optuna, estimated honestly with nested CV.

## History of Kaggle submissions

Submissions 1–9 were chosen with the earlier shuffled stratified CV (before the 90-day gap and the sentinel cleaning). The files of the three best are in `kaggle_submissions/`.

1 - 0.79342 f1 score - 24/11 18:50h - Tuned XGBoost Classification Output with feature selection enabled - 30 k | numeric_strategy: median |categorical_strategy: most_frequent | encoder: "onehot" | scaler: "robust" | diagnostics: repair_prior_mean: true
2 - 0.78239 f1 score - 09/12 8:50h - Tuned Logistic Regression Classification Output with feature selection enabled - 30 k | numeric_strategy: median |categorical_strategy: most_frequent | encoder: "onehot" | scaler: "robust" | diagnostics: repair_prior_mean: true
3 - 0.68902 f1 score - 09/12 9:10h - Tuned Naive Bayes Classification Output with feature selection enabled - 30 k | numeric_strategy: median |categorical_strategy: most_frequent | encoder: "onehot" | scaler: "robust" | diagnostics: repair_prior_mean: true
4 - 0.75500 f1 score - 09/12 9:10h - Tuned Decision Tree Classification Output with feature selection enabled - 30 k | numeric_strategy: median |categorical_strategy: most_frequent | encoder: "onehot" | scaler: "robust" | diagnostics: repair_prior_mean: true 
5 - BEST 0.79411 f1 score - 09/12 9:40h - Tuned Random Forest Classification Output with feature selection enabled - 30 k | numeric_strategy: median |categorical_strategy: most_frequent | encoder: "onehot" | scaler: "robust" | diagnostics: repair_prior_mean: true | params {n_estimators: 200, random_state: 42, n_jobs: -1, class_weight: balanced} | search_space: random_forest:
      model__max_depth: {type: int, low: 2, high: 30}
      model__min_samples_leaf: {type: int, low: 1, high: 200, log: true}
      model__max_features: {type: categorical, choices: ["sqrt", 0.5, 1.0]}
      select__k: {type: int, low: 15, high: 80}
6 - 0.78260 f1 score - 09/12 9:50h - Tuned Oblique Random Forest Classification Output with feature selection enabled - 30 k | numeric_strategy: median |categorical_strategy: most_frequent | encoder: "onehot" | scaler: "robust" | diagnostics: repair_prior_mean: true 
7 - 0.78422 f1 score - 09/12 11:40h - Tuned adaboost Classification Output with feature selection enabled - 30 k | numeric_strategy: median |categorical_strategy: most_frequent | encoder: "onehot" | scaler: "robust" | diagnostics: repair_prior_mean: true 
8 - 0.78604 f1 score - 09/12 12:15h - Tuned hist gradient boosting Classification Output with feature selection enabled - 30 k | numeric_strategy: median |categorical_strategy: most_frequent | encoder: "onehot" | scaler: "robust" | diagnostics: repair_prior_mean: true
9 - 0.79396 f1 score - 09/12 12:30h - Tuned gradient boosting Classification Output with feature selection enabled - 30 k | numeric_strategy: median |categorical_strategy: most_frequent | encoder: "onehot" | scaler: "robust" | diagnostics: repair_prior_mean: true 

So far Tuned Random Forest (0.79411) is the best one followed closely by Gradient Boosting (0.79396) and then by XGBoost (0.79342). Now we will improve some parts of the pipeline and then check each model again afterwards.

After the cleaning, time-aware validation and feature changes (14/12):

| # | Date | File in `kaggle_submissions/` | Public F1 |
|---|---|---|---|
| 10 | 14/12 | `2026-12-14_baseline_all_ones_0.76409.csv` (everyone returns) | 0.76409 |
| 11 | 14/12 | `2026-12-14_rf_features_thr0.47_0.78048.csv` (RF, class_weight balanced, threshold from nested-CV probabilities) | 0.78048 |
| 12 | 14/12 | `2026-12-14_rf_no_classweight_thr0.43_0.79807.csv` (RF, no class_weight, deployment threshold 0.43) | **0.79807** |
| 13 | 14/12 | `2026-12-14_ensemble_rf_lr_xgb_thr0.44_0.79197.csv` (ensemble RF + LogReg + XGB, threshold 0.44) | 0.79197 |
| 14 | 16/12 | `2026-12-16_ensemble_rfe_lr_thr0.46_0.80303.csv` (ensemble, per-member feature selection: RF ANOVA, LogReg RFE; threshold 0.46) | **0.80303** (best) |

The public leaderboard uses about 30% of test.csv (~296 rows), so differences below ~0.02 are within noise. Scores of 0.95+ on the leaderboard are only reachable by using other test rows of the same customer, which the project rules forbid.
