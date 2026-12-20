# Purchase data

| Input | Rows | Columns | Role |
|---|---:|---:|---|
| train.csv | 6,534 | 40 | Purchase occasions with return and spending outcomes |
| test.csv | 986 | 38 | Later purchases for batch prediction |
| clientes.csv | 1,143 | 13 | Lookup of customer_since_year and commercial_region |
| sample_submission.csv | 986 | 2 | Required ID order and Kaggle schema |

Preserve these files. Each ID identifies one purchase. A customer can have many IDs.
The models exclude identifiers and random_noise. Customer ID and date are lookup keys
for the training-fold history. A classifier only sees previous mature return labels.
The regressor only sees previous mature spend for returning purchases with observed spend.

The pipeline removes 65 empty training rows. Classification uses 6,469 purchases.
Of the 3,621 actual returners, 196 have unknown spend, leaving 3,425 for regression.
All test rows remain. Notebook 01 checks arithmetic repairs and the two modelling
notebooks measure their effects. Missing values left after repair are imputed within
each training fold. Classification uses medians, regression uses iterative imputation
and categoricals use the mode. See the root README for commands and outputs.
