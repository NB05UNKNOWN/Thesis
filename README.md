# A Comparative Analysis for Predictive Analytics and Strategic Customer Segmentation in Digital Marketing

MSc project (CT7P01NI, Level 7) by Nitesh Bajracharya.

This project compares two parts of a customer-analytics workflow on e-commerce transaction data:

- **Segmentation:** K-Means vs DBSCAN on Recency, Frequency and Monetary (RFM) features.
- **Churn prediction:** XGBoost vs Random Forest, with and without SMOTE and with and without the K-Means segment as a feature.

The model predictions are then turned into business value through customer lifetime value (CLV) and an expected net benefit of a retention campaign.

## Repository structure

```
.
├── code/
│   ├── thesis.ipynb            # Main analysis notebook (run this)
│   ├── training_dataset.csv    # Training transactions, 2024-01-01 to 2025-12-31
│   ├── test_set_1.csv          # Test transactions, 2025-01-01 to 2026-12-31
│   ├── test_set_2.csv
│   ├── test_set_3.csv
│   └── outputs/                # Result tables written by the notebook
├── archive/thesis.ipynb        # Earlier version of the notebook, kept for reference
├── Proposal/                   # Project proposal (.docx and .pdf)
├── 20049104 Nitesh Bajracharya.docx   # Thesis document
└── requirements.txt
```

## Data

Each CSV file holds one row per purchased item. Every row has the invoice, product, quantity and price, the purchase date, and customer attributes: age, gender, city, province, payment method, acquisition channel and cost, discount, shipping fee, margin rate, device type and rating.

| File                   | Rows   | Customers | Period                   |
| ---------------------- | ------ | --------- | ------------------------ |
| `training_dataset.csv` | 12,000 | 800       | 2024-01-01 to 2025-12-31 |
| `test_set_1.csv`       | 3,843  | 250       | 2025-01-01 to 2026-12-31 |
| `test_set_2.csv`       | 3,773  | 250       | 2025-01-01 to 2026-12-31 |
| `test_set_3.csv`       | 3,708  | 250       | 2025-01-01 to 2026-12-31 |

## Method

1. **Time-based churn design.** Features are built only from purchases on or before a cut-off date: 30 June 2025 for training and 30 June 2026 for testing. A customer counts as churned if they make no purchase in the 180 days after the cut-off. This keeps future information out of the features.
2. **Preprocessing.** Missing numeric values are filled with KNN imputation, fitted on the training data only.
3. **Segmentation.** K-Means is run for k = 2 to 8 and the k with the best silhouette score is kept. DBSCAN is tuned over a grid of `eps` and `min_samples` values with a selection rule fixed in advance. The two methods are compared on these measures:
    - silhouette score
    - Davies-Bouldin index
    - churn separation (Cramér's V)
    - value separation (epsilon-squared)
    - smallest segment size
4. **Churn classification.** Eight configurations are compared: {Random Forest, XGBoost} × {with, without SMOTE} × {with, without cluster feature}.
    - Each configuration is a single `imblearn` pipeline tuned with 5-fold stratified `GridSearchCV` on F1. Scaling, the cluster feature and SMOTE are all re-fitted inside each fold.
    - The models are compared with paired bootstrap 95% confidence intervals and McNemar's exact test, on each test set and on the pooled test sets.
5. **Business value.**
    - CLV is estimated as `m * r / (1 + d - r)` (Gupta and Lehmann, 2003), where the retention rate `r` comes from each model's predicted churn probability.
    - The CLV estimates are checked against the margin each customer actually produced in the next period.
    - A net-benefit model charges for both error types: a wasted offer for each false positive and lost value for each false negative. It is compared with _target all_ and _target none_ baselines.
    - A sensitivity grid varies the offer cost and the save rate.

All assumptions (cut-off dates, discount rate, offer cost, save rate, bootstrap size) are set in one place, Section 0 of the notebook.

## How to run

Requires Python 3.10 or newer. The saved results were produced with Python 3.13, scikit-learn 1.6, imbalanced-learn 0.14 and XGBoost 3.4.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cd code                            # the notebook reads the CSVs from this folder
jupyter notebook thesis.ipynb
```

Then run all cells. The random seed is fixed (`RANDOM_STATE = 42`), so repeated runs give the same results.

## Outputs

The last cell writes these tables to `code/outputs/`:

| File                                             | Contents                                                                       |
| ------------------------------------------------ | ------------------------------------------------------------------------------ |
| `time_based_design.csv`                          | Cut-off date, number of customers and churn rate for each dataset              |
| `clustering_comparison.csv`                      | K-Means vs DBSCAN: internal metrics and actionability measures                 |
| `dbscan_grid.csv`                                | Every DBSCAN setting tried in the tuning grid                                  |
| `cv_results.csv`                                 | Cross-validated F1 and best hyperparameters for each configuration             |
| `test_metrics_all_configs.csv`                   | Test-set accuracy, precision, recall, F1, ROC-AUC and PR-AUC                   |
| `h1_significance_tests.csv`                      | XGBoost vs Random Forest: bootstrap confidence intervals and McNemar's test    |
| `ablation_smote.csv`, `ablation_cluster.csv`     | Effect of SMOTE and of the cluster feature                                     |
| `clv_accuracy.csv`                               | CLV error against the realised next-period margin, vs a no-model baseline      |
| `net_benefit.csv`, `net_benefit_sensitivity.csv` | Retention-campaign net benefit and its sensitivity to offer cost and save rate |
| `hypothesis_outcomes.csv`                        | Outcome of each hypothesis, with the evidence behind it                        |

## Summary of findings

From the saved outputs; see `hypothesis_outcomes.csv` and the notebook for the full evidence.

| Hypothesis                                                      | Outcome                                                                                                                                                                                               |
| --------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| XGBoost + SMOTE beats Random Forest on precision, recall and F1 | Partly supported: no difference is significant on the pooled test sets (ΔF1 = +0.001, 95% CI [−0.012, +0.015])                                                                                        |
| DBSCAN gives more meaningful, actionable segments than K-Means  | Not supported: K-Means is better on 4 of the 5 criteria                                                                                                                                               |
| Cluster labels and more precise models reduce cost / raise CLV  | Partly supported: all models beat the no-model CLV baseline and the best model beats _target all_, but net benefit is not correlated with precision and the cluster feature gives no significant gain |
