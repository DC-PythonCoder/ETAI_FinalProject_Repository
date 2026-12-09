# ETAI 2026/27

Predict, for each purchase, **(1) whether the customer will buy again within 90 days** and **(2) how much they will spend if they return**. The project adapts the original COMPAS/Adult benchmark structure to two separate, reusable scikit-learn pipelines.

## Project files

```text
main_classification.py       Train/evaluate the classifier; generate Kaggle predictions
config_classification.yaml   Classification settings
main_regression.py           Train/evaluate the regressor; generate spending predictions
config_regression.yaml       Regression settings
src/                         data.py, preprocessing.py, model.py, evaluate.py, tuning.py, results.py
data/                        train.csv, test.csv, clientes.csv, sample_submission.csv
ETAI_preprocessing_EDA.ipynb  Exploratory analysis and cleaning decisions
requirements.txt             Python dependencies
results/                     Saved models, reports, scoreboards, and predictions (generated)
```

**Filename note:** These commands use `main_regression.py` and `config_regression.yaml`, as in the current regression run instructions. If your local files are still called `main_adult.py` and `config_adult.yaml`, use those names instead, and ensure the main script loads the matching config.

## Setup (only once per computer)

Run from the repository root.

**Windows (PowerShell)**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process Bypass` and activate again. In **Windows Command Prompt**, activate with `venv\Scripts\activate.bat` instead.

**macOS / Linux**

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

On subsequent sessions, **only activate the existing environment**; do not recreate it or reinstall packages unless dependencies change.

## How to run (in this order)

> Training (without --predict) is needed **only if a saved model does not exist**, or if you changed its data, preprocessing, model, or hyperparameters (in this case it would be to retrain). Prediction commands (--predict) **load saved models**; they do not retrain.

**1. Classifier — train only if needed**

If `results/classification/classifier.joblib` does **not** exist (or you changed the classifier), run:

```bash
python main_classification.py
```

Otherwise **skip this step**.

**2. Classifier — generate test predictions**

If `results/classification/classification_predictions.csv` is missing, or if you retrained the classifier or changed `test.csv`, run:

```bash
python main_classification.py --predict
```

Otherwise **skip this step**. This also writes `results/classification/kaggle_submission.csv` (986 rows; `ID`, `repeat_purchase_90d`). If that Kaggle file is missing, run this command even when the other prediction file exists.

**3. Regressor — train only if needed**

If `results/regression/regressor.joblib` does **not** exist (or you changed the regressor), run:

```bash
python main_regression.py
```

Otherwise **skip this step**. Regression training uses **actual returners with known spending**, so it does not require the classifier's predictions.

**4. Regressor — generate final spending predictions**

After step 2 has produced the classification predictions, run:

```bash
python main_regression.py --predict
```

This loads the saved regressor, joins the existing classifier decisions to `test.csv` by `ID`, and writes `results/regression/regression_predictions.csv` with `ID`, `repeat_purchase_90d`, and `spend_next_90d` **only for predicted returners**. Rerun this step if either model's predictions change.

**5. Client Interface - Optional - predict one new purchase**

Once **both models are saved**, provide a JSON object containing the current purchase and available history:

```bash
python main_regression.py --input-json purchase.json
```

This prints the repeat-purchase probability, the 0/1 decision, and the predicted 90-day spend. Undefined historical fields may be missing; the fitted preprocessing pipeline handles them. Do not supply future outcomes as features.

## Model assessment and configuration

- **Classification:** Chronological 20% holdout without a 90-day gap, stratified 5-fold cross-validation, F1-score as the primary selection metric, and development out-of-fold threshold optimization. ROC-AUC, precision, recall, and other metrics are also reported.
- **Regression:** train only on observed returning customers (`repeat_purchase_90d = 1` and known `spend_next_90d`); chronological holdout and forward-chaining CV **with a 90-calendar-day gap**; evaluate RMSE, MAE, and R² on actual returners with known spending.
- Both tasks use the shared **preprocessing → optional feature selection → model** structure. Imputation, encoding, scaling, and feature selection are fitted within training folds. Regression may optionally fit on `log1p(spend_next_90d)`, the method we chose is for this to be true (can find in config_regression.yaml in model part) since we found during EDA that the features are hevaily right skewed.
- Edit the relevant YAML to change features, preprocessing, model, hyperparameters, and `tuning.enabled`. Setting `tuning.enabled: true` runs Optuna with nested CV; **retrain** after changing it and regenerate predictions.
- The competition `test.csv` is used **only for prediction**. Internal validation metrics come from labelled `train.csv`, not from the competition test file.

## Outputs

| File | Purpose |
| --- | --- |
| `results/classification/classifier.joblib` | Saved fitted classifier and threshold |
| `results/classification/classification_predictions.csv` | Classifier decisions and probabilities for every test purchase |
| `results/classification/kaggle_submission.csv` | Kaggle-ready classification submission |
| `results/regression/regressor.joblib` | Saved fitted regressor |
| `results/regression/regression_predictions.csv` | Predicted spend for classifier-predicted returners |
| `results/classification/` and `results/regression/` run reports/scoreboards | CV, tuning, selected features, and holdout results |

**Reproducibility:** `results/` is generated locally and may be ignored by Git. On a fresh clone, first install dependencies and run both training commands before either prediction command.


## History of Kaggle Submissions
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