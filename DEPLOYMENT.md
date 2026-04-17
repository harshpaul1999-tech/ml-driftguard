# DriftGuard Deployment

## Render

This repository includes a `render.yaml` so you can deploy the FastAPI app on Render with one click.

Recommended flow:

1. Push the repo to GitHub.
2. Connect the repository in Render.
3. Let Render read `render.yaml`.
4. Set any alert delivery secrets in the Render dashboard:
   - `DRIFTGUARD_ALERT_WEBHOOK_URL` or `DRIFTGUARD_SLACK_WEBHOOK_URL`
   - `DRIFTGUARD_ALERT_EMAIL_TO`
   - `DRIFTGUARD_ALERT_EMAIL_FROM`
   - `DRIFTGUARD_SMTP_HOST`
   - `DRIFTGUARD_SMTP_PORT`
   - `DRIFTGUARD_SMTP_USERNAME`
   - `DRIFTGUARD_SMTP_PASSWORD`
   - `DRIFTGUARD_SMTP_USE_TLS`
5. Open `GET /health`, `GET /alerts`, and `GET /metrics` after deploy.

If you are using n8n as the email relay, put the n8n production webhook URL into `DRIFTGUARD_ALERT_WEBHOOK_URL` in Render and let n8n fan the alert JSON out to SMTP email.

The deployment uses `bootstrap-serve`, so if a promoted model is not already present in the image, DriftGuard will bootstrap a default model from `configs/default.json` and start serving it.

## Docker

For local or VM deployment:

```bash
cd ml-driftguard
docker compose up --build
```

If you want alert delivery locally, copy `.env.example` to `.env` and populate the webhook or SMTP settings.
