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
  features.py               feature matrix (configured columns + missing-value indicators)
  preprocessing.py          fitted preprocessing: imputation, encoding, scaling
  validation.py             chronological holdout and forward-chaining CV with a 90-day gap
  model.py                  model zoo and Pipeline: prep -> SelectKBest -> model
  tuning.py                 Optuna tuning + nested CV
  evaluate.py               metrics, F1-optimal threshold, reports, corrected paired t-test
  results.py                run reports and scoreboards in results/
notebooks/
  01_eda_cleaning.ipynb     data exploration and the cleaning decisions used in src/cleaning.py
data/                       train.csv, test.csv, clientes.csv, sample_submission.csv (never modified)
results/                    saved models, predictions, run reports, scoreboards (runs.csv)
submissions/                files uploaded to Kaggle
```

Notebooks only analyse and explain; all reusable logic lives in `src/`, and the final results are produced from the terminal.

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
python main_classification.py --predict    # 2. results/classification/kaggle_submission.csv (986 rows: ID, repeat_purchase_90d)
python main_regression.py                  # 3. train + evaluate + save results/regression/regressor.joblib
python main_regression.py --predict        # 4. results/regression/regression_predictions.csv (ID, repeat_purchase_90d, spend_next_90d)
python predict_client.py --input-json purchase.json   # 5. one new purchase
```

Step 3 does not need the classifier (the regressor is trained on actual returners). Step 4 needs the output of step 2. Step 5 needs both saved models.

The client interface prints:

```json
{
  "repeat_probability": 0.97,
  "decision_threshold": 0.5,
  "repeat_purchase_90d": 1,
  "spend_if_returns_eur": 2019.49,
  "predicted_spend_next_90d_eur": 2019.49
}
```

For a new customer, history fields that do not exist yet can be left out of the JSON; the fitted imputers fill them. Future outcomes must never be supplied.

To use another configuration file: `--config path/to/config.yaml` (all three scripts).

## Model assessment

- **Cleaning** (`src/cleaning.py`, decisions in `notebooks/01_eda_cleaning.ipynb`): 65 empty training rows removed (6,469 remain); categorical placeholders, negative elapsed times/amounts and the `1,000,000,000` sentinel (31 train / 4 test rows) become missing; a missing `prior_mean_purchase_value` is rebuilt as `prior_total_spend / prior_purchase_count`. Test rows are never dropped.
- **Time-aware validation** (`src/validation.py`): both targets look 90 days ahead, so a random split lets the model train on purchases whose labels depend on the validation period. We use the latest 20% of purchases as a locked internal holdout and forward-chaining CV on the rest, each with a **90-day gap** between training and validation rows. `cv.scheme: stratified` is kept only to show how optimistic shuffled CV is.
- **Classification**: F1 as selection metric (Kaggle metric); ROC-AUC, precision, recall etc. also reported; decision threshold chosen to maximise F1 on development out-of-fold probabilities; always compared with a no-model floor.
- **Regression**: trained on returners with known spend only (3,425 rows), `log1p` target; RMSE, MAE and R² on actual returners; applied at prediction time only to predicted returners, so both outputs are coherent.
- Imputation, encoding, scaling and feature selection are fitted inside each training fold. Setting `tuning.enabled: true` runs Optuna, estimated honestly with nested CV.

## History of Kaggle submissions

Submissions 1–9 were chosen with the earlier shuffled stratified CV (before the 90-day gap and the sentinel cleaning). The files of the three best are in `submissions/`.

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