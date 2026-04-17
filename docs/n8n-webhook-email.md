# n8n Alert Relay

This repo already sends DriftGuard alerts as JSON webhook payloads.
Use n8n as the relay if you want those alerts delivered by email.

## Import the workflow

1. Open n8n.
2. Import [`integrations/n8n/driftguard-alert-email.json`](../integrations/n8n/driftguard-alert-email.json).
3. Open the `Send Email (SMTP)` node and connect your SMTP credential.
4. Update the sender and recipient addresses if you do not want to use the default placeholders.
5. Save and publish the workflow so n8n exposes the production webhook URL.

## Configure SMTP in n8n

Use any SMTP provider you already trust.

For Gmail SMTP, the usual values are:

- Host: `smtp.gmail.com`
- Port: `587`
- TLS: enabled
- Username: your full Gmail address
- Password: a Google App Password, not your normal password

If you prefer a different provider, use that provider's SMTP host, port, username, and password in the n8n credential.

## Point DriftGuard at n8n

Once the workflow is active, copy the production webhook URL from the `DriftGuard Webhook` node and set:

```bash
DRIFTGUARD_ALERT_WEBHOOK_URL=<your n8n webhook URL>
```

in Render for the DriftGuard service.

## How it works

- DriftGuard emits alert JSON to `DRIFTGUARD_ALERT_WEBHOOK_URL`.
- n8n receives the JSON in the webhook trigger.
- The workflow formats the alert details into a readable email.
- The `Send Email (SMTP)` node delivers the email through your SMTP provider.

