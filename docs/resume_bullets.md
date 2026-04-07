# Resume Bullets

- Built an end-to-end churn prediction and monitoring system with automated drift detection and retraining; a simulated drift batch surfaced `1.4211` PSI and triggered a model promotion after retraining.
- Deployed a Dockerized FastAPI service on Render with `/predict`, `/predict/batch`, `/health`, `/monitoring`, `/alerts`, `/history`, `/registry`, and `/metrics` endpoints.
- Added MLflow and Evidently observability plus n8n webhook alerting, and verified the live service reports a populated `mlflow_run_id` with `active_alerts: 0`.
- Reached `0.9456` test ROC-AUC on the churn dataset and improved the drifted current-batch ROC-AUC from `0.9091` to `0.9147` after retraining.
- Extended the project into a champion-challenger pipeline with Logistic Regression, Random Forest, and XGBoost; the multi-model run selected `xgboost` automatically and saved a deployable production artifact for inference.
