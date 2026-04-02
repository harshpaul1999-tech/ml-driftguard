# DriftGuard Roadmap

## Phase 1: Foundation
- Pick the churn or retention dataset.
- Define the target column and success metrics.
- Freeze a config file for paths, thresholds, and training settings.
- Keep a small reference dataset in `data/` for repeatable experiments.

## Phase 2: Baseline Model
- Build the tabular preprocessor.
- Train a first-pass classifier.
- Evaluate the holdout split.
- Save a reproducible model bundle and metrics report.

## Phase 3: Drift Monitoring
- Compare current data to the training reference.
- Track data drift feature by feature.
- Track prediction quality on labeled production samples.
- Save a drift report for every run.

## Phase 4: Auto-Retraining
- Define when drift is high enough to retrain.
- Train a candidate model on fresh data.
- Promote the candidate only if it beats the current model.
- Roll back automatically if the new model is worse.

## Phase 5: API and Deployment
- Expose a prediction endpoint.
- Add a batch prediction endpoint.
- Add a health endpoint.
- Add a monitoring endpoint that reads the latest observability summary.
- Add a history endpoint backed by a SQLite metrics store.
- Add a registry endpoint backed by a SQLite model registry.
- Add a Prometheus-style metrics endpoint for Grafana.
- Add a Grafana-style HTML dashboard for model health, drift, and alert status.
- Containerize the service with Docker and Compose.
- Wire the API to the latest promoted model.
- Add bootstrap startup so deployments can train a fallback model if needed.

## Phase 6: CI/CD and Observability
- Add tests for preprocessing, metrics, and drift logic.
- Log training and monitoring runs to MLflow.
- Generate Evidently drift and classification reports.
- Add GitHub Actions for linting and test runs.
- Add alerts for drift and performance drops.
- Expand the dashboard with richer operational views.
- Persist historical metrics and versioned model snapshots for auditability.

## Phase 7: Resume Polish
- Add architecture diagrams.
- Add screenshots and a short demo video.
- Write strong resume bullets with metrics and outcomes.
- Document tradeoffs and next improvements.
