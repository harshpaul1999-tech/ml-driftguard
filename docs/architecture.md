# DriftGuard Architecture

```mermaid
flowchart LR
  A["Customer churn data"] --> B["Training pipeline"]
  B --> C["Model bundle"]
  B --> D["Observability summary"]
  D --> E["Historical metrics store"]
  D --> F["Model registry"]
  D --> G["Alert hooks"]
  C --> H["FastAPI service"]
  H --> I["Predict / Batch predict"]
  H --> J["Health / Alerts / History / Registry / Metrics"]
  E --> K["Grafana-style dashboard"]
  F --> K["Grafana-style dashboard"]
  G --> L["Slack / Email / Webhook"]
  I --> D
```

## Flow

1. The churn dataset is cleaned and split.
2. A baseline model is trained and evaluated.
3. Production-like batches are compared with the training reference.
4. Drift and performance drops generate alerts.
5. Retraining promotes only the better candidate model.
6. The API exposes live scoring, monitoring, and Prometheus-style metrics.
7. Historical metrics and model versions are stored for audit and rollback.
