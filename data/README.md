# Data — Everything & Then Some

Each row in `train.csv` or `test.csv` represents a **purchase occasion**, not a unique customer. The project predicts repeat purchase within 90 days and, for customers who return, their subsequent 90-day spending.

## Files

| File | Size | Purpose |
| --- | --- | --- |
| `train.csv` | 6,534 rows, 40 columns | Purchases with classification and regression targets. |
| `test.csv` | 986 rows, 38 columns | Later purchases without targets; **prediction only**. |
| `clientes.csv` | 1,143 rows, 13 columns | Optional customer information, joinable via `customer_id`; unused in the current baseline. |
| `sample_submission.csv` | 986 rows, 2 columns | Required Kaggle columns and example predictions (not true labels). |

**Identifiers and targets:** `ID` identifies a purchase row; `customer_id` can repeat. `repeat_purchase_90d` is 0/1 (another purchase within 90 days). `spend_next_90d` is future spending in EUR when observed. Neither target is ever used as a model feature.

**Predictors:** Current payment amounts, discounts, costs, invoice/detail counts, categorical purchase attributes, and past-purchase recency, frequency, and spending statistics. `purchase_date` is used for temporal splits; `random_noise` is excluded from the baseline.

## Data preparation

- **65** incomplete training purchases are dropped → **6,469** classification rows; all **986** competition test rows are preserved.
- Regression trains on **3,425** actual returners with known `spend_next_90d`. Missing future spend for returners is **not** imputed as zero.
- Configured invalid negatives and categorical placeholders become missing; some historical means are reconstructed from valid past totals/counts.
- Inside each training fold, numerical missing values receive **median** imputation and categoricals **mode** imputation; five missingness indicators retain useful information. One-hot encoding handles unseen categories.
- The exact value `1,000,000,000` in `prior_mean_purchase_value` (16 train / 2 test rows) and `spend_365d` (15 train / 2 test rows) is a placeholder and becomes missing; the prior mean is then rebuilt from total / count where possible.
- EDA investigated outliers; robust scaling is used. Alternative outlier treatments are still open.

See `notebooks/01_eda_cleaning.ipynb` for detailed diagnostics. Do **not** overwrite the supplied CSV files.

## Predictions

| Generated file | Contents |
| --- | --- |
| `results/classification/kaggle_submission.csv` | **986 rows**, exactly `ID,repeat_purchase_90d`. **Upload to Kaggle.** |
| `results/classification/classification_predictions.csv` | All test IDs, binary decisions, and return probabilities. |
| `results/regression/regression_predictions.csv` | `ID,repeat_purchase_90d,spend_next_90d` for **predicted returners only**; not uploaded to Kaggle. |

After training, run `python main_classification.py --predict`, followed by `python main_regression.py --predict`. See the root `README.md` for the full execution instructions.
