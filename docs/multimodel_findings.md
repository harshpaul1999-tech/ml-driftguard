# Multi-Model Findings

This document summarizes the champion-challenger extension for DriftGuard's customer churn pipeline.

## What was added

- Logistic Regression baseline
- Random Forest challenger
- XGBoost challenger
- Automatic champion selection using validation ROC-AUC and validation F1
- Drift-triggered retraining and promotion review
- A deployable production artifact saved as `champion_model.joblib`

## Colab run findings

These findings came from the multi-model churn run on the customer churn dataset in Colab:

- The champion model selected automatically was `xgboost`.
- The saved production artifact loaded successfully.
- Inference on a sample record worked.
- The sample record scored:
  - `Probability: 0.32459527`
  - `Prediction: 0`

## What this means

- `xgboost` outperformed Logistic Regression and Random Forest on the validation criteria used for champion selection.
- The saved artifact can be loaded back for production scoring, which confirms the model packaging path works end to end.
- The sample inference result shows the production champion can score individual customer records after promotion.

## Recommended repository command

Run the repo-native multi-model pipeline with:

```bash
python3 -m driftguard customer-churn-multimodel \
  --data-path "/Users/harshpaul/Downloads/archive/customer_churn_dataset-training-master.csv" \
  --output-dir "/Users/harshpaul/Documents/ml-driftguard/artifacts/customer_churn_multimodel"
```

The run writes:

- `champion_model.joblib`
- `reports/multimodel_leaderboard.json`
- `reports/multimodel_drift_report.json`
- `reports/multimodel_promotion_summary.json`
- `reports/multimodel_summary.json`
