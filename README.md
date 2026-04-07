# DriftGuard

DriftGuard is an end-to-end machine learning project that predicts churn, monitors model health after deployment, detects data drift, and retrains automatically when the production data stops looking like the training data.

## What this project actually does
- Trains a churn model on reference data.
- Saves the trained model as a reusable bundle.
- Compares new production data against the training distribution.
- Flags drift and performance decay.
- Retrains a candidate model when the rules say it should.
- Promotes the new model on the drifted batch when it meets the promotion rule.
- Archives the previous champion so rollback is possible.

## Why it is resume-worthy
- It looks like a real production ML system, not just a notebook.
- It includes the full loop: train, deploy, monitor, retrain, promote.
- It has a clear story for interviews and a strong systems angle.

## Current scaffold
- `configs/default.json` stores the initial project settings.
- `data/sample_churn_reference.csv` is the training reference set.
- `data/sample_churn_current.csv` simulates a shifted production batch.
- `driftguard/` contains the Python package for training, drift scoring, and retraining.
- `driftguard/multimodel.py` adds the champion-challenger churn pipeline with Logistic Regression, Random Forest, and XGBoost.
- `Dockerfile` and `docker-compose.yml` package the API for local deployment.
- `ROADMAP.md` lists the build order from start to finish.

## Build order
Follow `ROADMAP.md` for the initial-to-final implementation path.

## Install
This starter only needs the base scientific stack:

```bash
pip install -e .
```

To expose the API and observability stack, install the optional extras:

```bash
pip install -e ".[api,monitoring]"
```

To run the multi-model champion-challenger pipeline locally or in Colab:

```bash
pip install -e ".[modeling]"
```

If `xgboost` fails to load on macOS because `libomp.dylib` is missing, install it once with:

```bash
brew install libomp
```

If you prefer plain requirements files, `requirements.txt`, `requirements-optional-api.txt`, `requirements-optional-monitoring.txt`, and `requirements-optional-modeling.txt` are also included.

## API and monitoring
The FastAPI service serves the promoted churn model and exposes:
- `GET /` and `GET /dashboard`
- `GET /health`
- `GET /metadata`
- `GET /monitoring`
- `GET /alerts`
- `GET /history`
- `GET /registry`
- `GET /metrics`
- `POST /predict`
- `POST /predict/batch`

The pipeline also writes:
- MLflow runs under `artifacts/customer_churn/mlruns/`
- Evidently drift and classification reports under `artifacts/customer_churn/reports/evidently/`
- `alerts.json` with alert summaries and delivery status under `artifacts/customer_churn/reports/`
- A SQLite historical metrics store under `artifacts/customer_churn/history/`
- A SQLite model registry under `artifacts/customer_churn/registry/`
- An `observability_summary.json` file that the API reads back at runtime
- A lightweight HTML dashboard that summarizes model health, drift, and retraining history

## Docker and dashboard
Start the API and dashboard locally with Docker:

```bash
cd ml-driftguard
docker compose up --build
```

Then open `http://127.0.0.1:8000/dashboard` to see the HTML dashboard.

The dashboard is also available directly from the API process at `GET /dashboard`.
`GET /metrics` exposes a Prometheus-style text payload that Grafana or Prometheus can scrape.

### Alerting hooks
Alert generation is automatic during training, monitoring, and retraining runs.

By default, alerts are written locally into the observability summary and `alerts.json`.
To fan them out to external systems, configure environment variables before running the pipeline or API:

- `DRIFTGUARD_ALERT_WEBHOOK_URL` or `DRIFTGUARD_SLACK_WEBHOOK_URL` for JSON webhook delivery
- `DRIFTGUARD_ALERT_EMAIL_TO` for email recipients
- `DRIFTGUARD_ALERT_EMAIL_FROM`, `DRIFTGUARD_SMTP_HOST`, `DRIFTGUARD_SMTP_PORT`, `DRIFTGUARD_SMTP_USERNAME`, `DRIFTGUARD_SMTP_PASSWORD`, and `DRIFTGUARD_SMTP_USE_TLS` for SMTP delivery

The dashboard surfaces active alerts, delivery channels, and the latest drift/performance thresholds. Copy `.env.example` to `.env` if you want Docker Compose to pick up the alert settings locally.

### Historical store
Every observability run is appended to a SQLite history store so you can track drift and performance over time.

The latest run history is exposed at `GET /history`, and the HTML dashboard renders the recent run trend.

### Model registry
Retraining writes immutable model snapshots into a SQLite-backed registry under `artifacts/customer_churn/registry/`.

The current registry snapshot is available from `GET /registry`, and each promotion stores a manifest plus archived model bundle.

## CI/CD
A GitHub Actions workflow runs the package tests and builds the Docker image on pull requests and pushes that touch the `ml-driftguard` project.

## Next step
The churn pipeline, retraining loop, API service, observability layer, dashboard, alert hooks, historical store, registry, and Docker packaging are now wired. The best follow-up upgrades are cloud deployment polish and capturing the screenshot / demo assets for the README.

## Cloud deployment
`render.yaml` and `DEPLOYMENT.md` provide a public deployment path for Render.
The default container entrypoint uses `bootstrap-serve`, so the service can start even if the promoted model is not already present in the image.

## Resume assets
See the portfolio docs for the architecture diagram, demo checklist, and resume bullets:
- [Architecture](docs/architecture.md)
- [Multi-model findings](docs/multimodel_findings.md)
- [Resume bullets](docs/resume_bullets.md)
- [Demo checklist](docs/demo_checklist.md)

## Customer churn run
To run the project on the churn dataset you supplied:

```bash
PYTHONPATH=ml-driftguard python3 -m driftguard customer-churn \
  --data-path "/Users/harshpaul/Downloads/archive/customer_churn_dataset-training-master.csv" \
  --output-dir "ml-driftguard/artifacts/customer_churn"
```

This produces:
- cleaned data
- train / validation / test predictions
- trained model bundle
- metrics reports
- feature importance files
- simulated current batch data
- drift report and retraining recommendation
- retrain summary and promotion summary
- versioned backup of the previous champion model
- MLflow tracking artifacts
- Evidently drift and classification reports

## Multi-model customer churn run
To run the champion-challenger version with Logistic Regression, Random Forest, and XGBoost:

```bash
PYTHONPATH=ml-driftguard python3 -m driftguard customer-churn-multimodel \
  --data-path "/Users/harshpaul/Downloads/archive/customer_churn_dataset-training-master.csv" \
  --output-dir "ml-driftguard/artifacts/customer_churn_multimodel"
```

This produces:
- a leaderboard across the three model families
- a promoted production artifact saved as `champion_model.joblib`
- a drift report for the simulated current batch
- a promotion summary that records whether retraining changed the champion
- a sample prediction payload for the final champion model

The Colab run for this setup produced these findings:
- the champion model selected automatically was `xgboost`
- the saved production artifact loaded successfully
- inference on a sample record worked
- the model predicted `Probability: 0.32459527`
- the model predicted `Prediction: 0`

## Run the API
After the churn pipeline has written the promoted model, start the FastAPI service with:

```bash
PYTHONPATH=ml-driftguard python3 -m driftguard serve \
  --model-path "ml-driftguard/artifacts/customer_churn/model.pkl"
```

Open `http://127.0.0.1:8000/dashboard` for the dashboard, `http://127.0.0.1:8000/health` for service health, and `http://127.0.0.1:8000/monitoring` for the latest observability summary.
Use `http://127.0.0.1:8000/alerts` to inspect the current alert payload.

## Verified smoke tests
These are the exact responses from the live Render service and the local n8n relay after the final deploys.

```json
GET /health
{"status":"ok","model_loaded":true,"model_path":"/opt/render/project/src/artifacts/customer_churn/model.pkl","observability_summary_path":"/opt/render/project/src/artifacts/customer_churn/reports/observability_summary.json","observability_available":true,"mlflow_run_id":"ea1dcdc34da34859abea2de0f8a0cf0e","active_alerts":0,"highest_alert_severity":"info","alert_channels":[],"history_store_path":"/opt/render/project/src/artifacts/customer_churn/history/observability.sqlite","history_entries":1,"registry_store_path":null,"registry_versions":0}
```

```json
POST /predict
{"prediction":1,"probability":0.9747834715686503,"threshold":0.5}
```

```json
POST /predict/batch
{"count":2,"threshold":0.5,"predictions":[{"index":0,"prediction":1,"probability":0.9747834715686503},{"index":1,"prediction":1,"probability":0.9978428444986183}],"summary":{"mean_probability":0.9863131580336343,"max_probability":0.9978428444986183,"min_probability":0.9747834715686503,"positive_rate":1.0}}
```

```text
Local n8n webhook test
200 {"message":"Workflow was started"}
```

## Screenshots
These captures were taken from the live Render deployment after the final MLflow and alerting fixes.

![Dashboard](docs/assets/screenshots/dashboard.png)

![Health](docs/assets/screenshots/health.png)

![Monitoring](docs/assets/screenshots/monitoring.png)

![Alerts](docs/assets/screenshots/alerts.png)

![Metrics](docs/assets/screenshots/metrics.png)

## Demo Video
Walkthrough of the dashboard and monitoring flow:

- [driftguard-demo.webm](docs/assets/demo/driftguard-demo.webm)

## Resume Bullets
Ready-to-paste bullets for a resume or LinkedIn project section:

- Built an end-to-end churn prediction and monitoring system with automated drift detection and retraining; a simulated drift batch surfaced `1.4211` PSI and triggered a model promotion after retraining.
- Deployed a Dockerized FastAPI service on Render with `/predict`, `/predict/batch`, `/health`, `/monitoring`, `/alerts`, `/history`, `/registry`, and `/metrics` endpoints.
- Added MLflow and Evidently observability plus n8n webhook alerting, and verified the live service reports a populated `mlflow_run_id` with `active_alerts: 0`.
- Reached `0.9456` test ROC-AUC on the churn dataset and improved the drifted current-batch ROC-AUC from `0.9091` to `0.9147` after retraining.
- Extended the project into a champion-challenger pipeline with Logistic Regression, Random Forest, and XGBoost; the multi-model setup selected `xgboost` automatically and saved a deployable production artifact for inference.
