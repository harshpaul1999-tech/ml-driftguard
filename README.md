# DriftGuard

DriftGuard is an end-to-end machine learning project that predicts churn, monitors model health after deployment, detects data drift, and retrains automatically when the production data stops looking like the training data.

## Repo boundary
This repository is standalone and is not part of the movie performance insight generator project.
It has its own GitHub repo, deployment config, history store, registry, and CI workflow.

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

If you prefer plain requirements files, `requirements.txt`, `requirements-optional-api.txt`, and `requirements-optional-monitoring.txt` are also included.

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

If you want n8n to handle the email delivery, import [`integrations/n8n/driftguard-alert-email.json`](integrations/n8n/driftguard-alert-email.json), connect an SMTP credential in the `Send Email (SMTP)` node, publish the workflow, copy the production webhook URL, and set `DRIFTGUARD_ALERT_WEBHOOK_URL` to that URL in Render.

The step-by-step relay setup is documented in [`docs/n8n-webhook-email.md`](docs/n8n-webhook-email.md).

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

## Run the API
After the churn pipeline has written the promoted model, start the FastAPI service with:

```bash
PYTHONPATH=ml-driftguard python3 -m driftguard serve \
  --model-path "ml-driftguard/artifacts/customer_churn/model.pkl"
```

Open `http://127.0.0.1:8000/dashboard` for the dashboard, `http://127.0.0.1:8000/health` for service health, and `http://127.0.0.1:8000/monitoring` for the latest observability summary.
Use `http://127.0.0.1:8000/alerts` to inspect the current alert payload.
