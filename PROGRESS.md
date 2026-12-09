# ETAI 2026/27 — Progress

**Project:** Everything & Then Some  
**Updated:** 28 November 2026 · **Deadline:** 22 December 2026, 18:00

**Important** Always make sure to create a different branch and then send a pull request on github for review to see if it's working.

## Status

| Component | Status | What remains |
| --- | --- | --- |
| EDA | **Done** | Include the notebook's relevant findings and plots in the submission. |
| Data cleaning | **Implemented** | Investigate suspicious `1,000,000,000` values |
| Missing values | **Implemented** | Median/mode imputation, missingness indicators and repair of some prior means. Compare alternatives. Can be better alternatives from new chapters of ETAI theoretical classes. |
| Outliers | **Explored in EDA but Missing besides robust scaler** | Histograms/boxplots and robust scaling exist; but no actual specific outlier implementation. Again Can be better alternatives from new chapters of ETAI theoretical classes. |
| Classification | **Working** | F1-based selection, tuned threshold, 5-fold stratified CV, chronological holdout, Kaggle export using XGBoost. Compare **at least 5** algorithms. |
| Regression | **Working** | Conditional spend prediction, chronological CV/holdout with a 90-day gap, RMSE/MAE/R². Done only with XGBoost. Compare **at least 4** algorithms. |
| Feature selection | **Implemented; improve** | `SelectKBest` for both tasks; compare with no selection and assess if needs improvement for other better feature selection methods. |
| Feature engineering | **Missing** | add more time related features such as the ones below in the feature engineering part below
| Hyperparameter tuning | **Done and working** | Optuna nested CV runs for both tasks (5 inner folds for classification, 2 for regression). Consolidate and interpret tuned vs. default results. |
| Kaggle | **Submission generated** | Done with XGBoost. Correct 986-row, two-column format. README records **F1 = 0.79342** (24 Nov); improve final submission if possible. |
| Deployment and Customer Interface | **Done** | Saved models, batch prediction, and single-purchase JSON interface.|
| Explainability | **Missing** | Global and individual SHAP/LIME explanations for both models. |
| Open-ended extension | **Missing** | Choose an ablation, time-stability, uncertainty, calibration, or business-facing analysis. |
| Final delivery | **Pending** | Final comparisons, reproducibility checks, GitHub repository, code ZIP, and Kaggle submission improvement. |
| New stuff | **Can be explored** | If you have other ideas on how to improve the pipeline you can try. |

## Key implementation details

- **Data:** 6,534 raw training purchases; 65 incomplete rows removed for training → **6,469 classification rows**. Regression fits **3,425 actual returners with observed spend**. All **986 test rows** are retained for classification.
- **Features:** 28 numerical + 6 categorical predictors and 5 missingness indicators. Identifiers, targets, and `random_noise` are excluded from the current baseline. `clientes.csv` is available but not used.
- **Preprocessing:** one-hot encoding, median/mode imputation, robust scaling, and feature selection are fitted inside each CV training fold. Outlier inspection does **not** mean outlier treatment has been optimized.
- **Model selection:** both configurations currently use XGBoost. Available model implementations do not replace the required experiments comparing five classifiers and four regressors.
- **Evaluation:** classification selects using **F1**, with OOF threshold optimization; regression selects using **negative RMSE** and a **90-day temporal gap**. Competition test labels are unavailable, so its regression error cannot be measured locally.

## Next priorities

1. Compare **5+ classifiers** and **4+ regressors** using consistent validation protocols; summarize tuned and untuned results.
2. Test feature selection vs. none, also improve feature selection, alternative imputers/encoders/scalers, outlier strategies, feature engineering, and `log_target` for regression.
3. Add global and local explainability for both models; complete one useful open-ended extension.
4. Check leakage, reproducibility, and final deliverables.
5. Add Outlier treatment.

**Note:** Tuning is confirmed working; that does not yet establish that the tuned models outperform the defaults or that the full set of required model comparisons is complete.


## Feature Engineering – Time-Dependent Features

The following features were recommended by the professor to explore and potentially incorporate into the classification pipeline. Historical features must be computed per customer using only information available before the current purchase. Features should be evaluated experimentally and retained only if they improve model performance.

| Feature | Why it can help |
|---|---|
| Days since the last purchase (recency) | Often the strongest repeat-purchase signal. |
| Purchases so far and in the last 30/90/365 days (frequency) | Frequent customers tend to come back. |
| Total and average spend so far (monetary) | Engaged, high-value customers behave differently. |
| Days since the first purchase (tenure) | New customers drop out more often. |
| Average days between purchases and recency divided by that average | Indicates whether a customer is late compared with their usual purchasing rhythm. |
| Spend in the last 90 days vs. the previous 90 days (trend) | Captures growing or fading customer interest. |
| Calendar features: month, weekday, holiday season, end of month | Captures seasonality and payday effects. |
| Current purchase characteristics: number of items, discount share, payment type | Captures the characteristics of the current transaction. |
| Historical return rate | Potentially strong predictive signal, but must only use labels already known at the time of purchase. |

Recency, Frequency and Monetary value (RFM) constitute a classic framework in customer analytics.

Note: Several of these features are already provided in the dataset. The main new feature engineering opportunities are:
- Recency-to-average-gap ratio.
- Spending trend between consecutive 90-day windows.
- Calendar and seasonality features.
- Discount share.
- Historical return rate (using only fully observed 90-day outcomes to prevent data leakage).