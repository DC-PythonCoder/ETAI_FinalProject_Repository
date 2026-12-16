# ETAI 2026/27 — Progress

**Project:** Everything & Then Some  
**Updated:** 14 December 2026 · **Deadline:** 22 December 2026, 18:00

**Important** Always make sure to create a different branch and then send a pull request on github for review to see if it's working.

## Status

| Component | Status | What remains |
| --- | --- | --- |
| EDA | **Done** | Include the notebook's relevant findings and plots in the submission. |
| Data cleaning | **Done** | `1,000,000,000` sentinels now become missing (31 train / 4 test rows); duplicate check now ignores the row ID. Cleaning code in `src/cleaning.py`. |
| Missing values | **Done** | Median vs KNN vs iterative (MICE-style) compared (notebooks 02/03, section 5). Classification: median; regression: iterative. |
| Outliers | **Done** | Clipping (1–99%) and Isolation Forest anomaly score implemented and compared; neither improves the final models, so not used (`preprocessing.outliers.method: none`). |
| Classification | **Done** | Chronological CV with 90-day gap; 9 algorithms + ensembles compared (notebook 02); final model: soft-voting ensemble RF + LogReg + XGB, CV ROC-AUC 0.790. |
| Regression | **Done** | 7 algorithms compared (notebook 03); random forest, raw target; holdout RMSE 2,515 EUR, R² 0.41. |
| Feature selection | **Done** | 9 selectors (filter / embedded / wrapper / voting) compared: noise test, per-member CV, stability (notebook 02, section 6; notebook 03, section 5). Ensemble: RF ANOVA, LogReg RFE, XGB none. |
| Feature engineering | **Done** | `src/features.py`, ablation in notebooks 02 and 03. |
| Hyperparameter tuning | **Done and working** | Optuna nested CV, chronological inner folds (3 for classification, 2 for regression). Consolidate and interpret tuned vs. default results. |
| Kaggle | **In progress** | All files in `kaggle_submissions/`. Baseline (everyone returns) 0.764; new RF 0.780 (thr 0.47); RF without class_weight, thr 0.43: 0.79807; ensemble with per-member feature selection: **0.80303** (best, = pipeline output). Honest competitors are at ~0.82; 0.95+ teams use other test rows (forbidden). |
| Deployment and Customer Interface | **Done** | One `config.yaml`; `main_classification.py`, `main_regression.py`, `predict_client.py`. Tested for a known and for a brand-new customer. |
| Explainability | **Done** | Notebook 04: SHAP global + individual, LIME cross-check, both models. |
| Open-ended extension | **Done** | Notebook 05: calibration, stability over time, spend uncertainty, customer segments. |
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
## 14 Dec progress (branch `vika`)
- **Cleanup:** removed leftovers from the class pipeline (COMPAS functions, fairness report, outdated docstrings).
- **Structure:** one `config.yaml` (common + classification + regression); `src/` split into `config`, `data`, `cleaning`, `features`, `preprocessing`, `validation`, `model`, `tuning`, `evaluate`, `results`; client interface moved to `predict_client.py`; EDA notebook moved to `notebooks/01_eda_cleaning.ipynb`; Kaggle files moved to `kaggle_submissions/`; README rewritten.
- **Fixes:**
  - `1,000,000,000` sentinels are now set to missing (31 train / 4 test rows).
  - Duplicate check now ignores `ID` (no effect on results: all duplicates were among the 65 empty rows).
  - Classification CV is now chronological with a 90-day gap (was shuffled stratified). This changes the model ranking: boosting looked better than it is; RF and LogReg are now best. Config switched to `random_forest`.
  - Threshold is chosen only on rows that have an out-of-fold prediction.
- **New results:** RF tuned, CV F1 0.729 / AUC 0.769, threshold 0.39. XGB regression CV RMSE 2,298 € (floor 2,473 €), holdout R² 0.31.
- **Warning:** "predict 1 for everyone" gives F1 0.712 on our data, so the model beats it only slightly. Submitted: baseline scores 0.764 on Kaggle.
- **Stage 3 (same day):**
  - Feature engineering in `src/features.py` (rhythm, trend, basket, calendar, customer's own past outcomes, 2 columns of `clientes.csv`). Classification: RF ROC-AUC +0.006 in 5/5 folds; regression: lower RMSE for every model.
  - Regression: `log1p` target removed (it underestimated the mean: RF RMSE 2,312 → 1,961 EUR without it); model switched to random forest.
  - New notebooks: `02_classification_experiments` (9 algorithms, CV schemes, FE ablation, selection, tuning, threshold), `03_regression_experiments` (7 algorithms, log vs raw, coherence with classifier), `04_explainability` (SHAP + LIME, both models, 3 example customers), `05_open_ended` (calibration, stability over time, spend ranges, customer action list → `results/open_ended/customer_segments.csv`). `01_eda_cleaning` got a section on `clientes.csv`.
  - Results: classification CV F1 0.735 / AUC 0.785, threshold 0.47; regression holdout RMSE 2,515 EUR, R² 0.41.
  - Client interface also prints the expected spend (P × spend).
- **Next:** Kaggle check (baseline + new submission), probability calibration (optional), split notebooks between members for the defence, final reproducibility run on a clean clone, zip.
- **Threshold fix (evening):** Kaggle 0.780 vs baseline 0.764. Cause: the threshold (0.47) was chosen on nested-CV probabilities (other hyperparameters) and on old data with fewer returners. Now: `class_weight` removed (better calibrated probabilities); the saved model's threshold is chosen on a chronological CV over all labelled data → 0.43 (holdout F1 0.77 → 0.79). Kaggle: 0.79807 (`kaggle_submissions/2026-12-14_rf_no_classweight_thr0.43_0.79807.csv`).
- **Ensemble (night):** recency weighting of training purchases and training on the last 3/5 years tested: no gain (rejected). Soft-voting ensemble RF + LogReg + XGB: best CV ROC-AUC (0.790 vs 0.778 for RF), nested-CV F1 0.744, holdout F1 0.78. Now the configured model (`type: soft_voting`), tuned with nested CV; SHAP for the ensemble = mean of the members' SHAP values. Kaggle public 0.79197 (RF alone: 0.79807); the two files differ on 6% of rows, so on ~296 public rows this gap is a handful of purchases.

### 15 Dec progress (branch `vika`)
- **Kaggle:** ensemble (RF + LogReg + XGB, thr 0.44) scored 0.79197 vs 0.79807 for RF alone. The two files differ in only 57 of 986 rows (~17 in the public 30%), mostly because the ensemble predicts "returns" less often (71.6% vs 76.6%). Our own validation still favours the ensemble (CV ROC-AUC 0.790 vs 0.778, holdout F1 0.78 vs 0.77), so it stays in the pipeline. We stop tuning against the public leaderboard (~296 rows, noise ±0.02).
  - **Before the deadline:** select both as final submissions: the ensemble (= pipeline output, required) and RF 0.79807 (best public). Victoriya must join the Kaggle team ATI_Group_01.
- **Preprocessing comparison** (gap in the grading criteria, "pipeline-dependent preprocessing"):
  - New options in `src/preprocessing.py`, all fitted inside the folds and switched in `config.yaml`: KNN and iterative (MICE-style) imputation; outlier treatment by clipping (1–99%) or an Isolation Forest anomaly score. Rows are never removed (every test purchase needs a prediction).
  - Bug fixed: `encoder: target` crashed with the installed scikit-learn.
  - Classification (notebook 02, section 5): no option helps the random forest or the final ensemble; count encoding hurts the linear model (AUC 0.783 → 0.752). Kept: median, one-hot, robust, no outlier treatment.
  - Regression (notebook 03, section 5): iterative imputation lowers RMSE in 4/5 folds and on the holdout → used for regression only. Clipping helps Ridge (R² 0.15 → 0.25) but not the forest, so not used. New regression holdout: RMSE 2,489 EUR, MAE 1,257 EUR, R² 0.42 (was 2,515 / 0.41).
  - Classifier and Kaggle file unchanged (no new submission needed).
- Notebooks 02–05 rerun and conclusions updated; README updated; terminal pipeline and client interface checked end to end.
- **Next:** reproducibility check on a clean clone, merge `vika` into `main` with Diogo, split notebooks between members for the defence, zip.

### 16 Dec progress (branch `vika`)
- **Feature selection** (task from the group chat):
  - New `src/selection.py`: ANOVA / mutual-information filter (`kbest`), label-free correlation filter, model-based selection (random-forest importance or L1), RFE wrapper and the voting selector from week 8. Chosen in `config.yaml` (`feature_selection.method`), one selector per ensemble member.
  - Noise test (20 random columns + the dataset's `random_noise`): filters, L1 and RFE reject all noise; random-forest importance and the vote keep it, because impurity importance favours continuous columns over sparse one-hot ones.
  - Per-member comparison: random forest and XGBoost are best with all inputs (no selector significantly better); logistic regression is best with RFE.
  - Stability: random-forest importance is the most stable but keeps noise; ANOVA and the vote are fairly stable; mutual information and L1 are not.
  - Ensemble: RF ANOVA + LogReg RFE + XGB none is the only combination better than before on both CV (ROC-AUC 0.7894 → 0.7902) and holdout (ROC-AUC 0.811 → 0.814, F1 0.784 → 0.788). Retrained with nested CV: ROC-AUC 0.792, average precision 0.843, F1 0.743.
  - Regression: RFE had a lower CV RMSE but not on the holdout → F-test filter kept.
- Kaggle: **0.80303**, our best so far (`kaggle_submissions/2026-12-16_ensemble_rfe_lr_thr0.46_0.80303.csv`, = current pipeline output). Select it as a final submission.

