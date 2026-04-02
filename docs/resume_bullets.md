# Resume Bullets

- Built an end-to-end churn prediction system with automatic drift detection, retraining, and promotion control; the latest run detected `1.421` PSI drift and retrained the model before promotion.
- Deployed a FastAPI inference service with Docker, a Grafana-style dashboard, and live monitoring endpoints for health, alerts, history, registry, and Prometheus-style metrics.
- Added MLflow and Evidently observability, plus webhook and SMTP alert hooks, so model quality and drift issues can be tracked and fanned out to external ops tools.
- Hardened model versioning with a SQLite-backed registry and archived champion snapshots to support rollback and audit trails.
- Reached `0.9456` test ROC-AUC on the churn project and surfaced the model health state through a self-serve dashboard and API.
