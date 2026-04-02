from __future__ import annotations

import hashlib
import json
import os
import smtplib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Mapping
from urllib.error import URLError
from urllib.parse import urlparse, urlunparse
from urllib.request import Request, urlopen


_SEVERITY_ORDER = {"info": 0, "warning": 1, "critical": 2}


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return value


def _mapping_or_empty(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _numeric_value(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        numeric = float(value)
        if numeric != numeric:
            return None
        return numeric
    return None


def _highest_severity(alerts: list["AlertEvent"]) -> str:
    highest = "info"
    for alert in alerts:
        if _SEVERITY_ORDER.get(alert.severity, 0) > _SEVERITY_ORDER.get(highest, 0):
            highest = alert.severity
    return highest


def _count_by_severity(alerts: list["AlertEvent"]) -> dict[str, int]:
    counts = {"info": 0, "warning": 0, "critical": 0}
    for alert in alerts:
        counts.setdefault(alert.severity, 0)
        counts[alert.severity] += 1
    return counts


def _count_by_category(alerts: list["AlertEvent"]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for alert in alerts:
        counts[alert.category] = counts.get(alert.category, 0) + 1
    return counts


def _redact_url(url: str) -> str:
    parsed = urlparse(url)
    if not parsed.scheme and not parsed.netloc:
        return url
    return urlunparse((parsed.scheme, parsed.netloc, parsed.path, "", "", ""))


def _build_alert_id(*parts: Any) -> str:
    payload = "|".join("" if part is None else str(part) for part in parts)
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]
    return f"alert-{digest}"


def _make_alert(
    *,
    category: str,
    severity: str,
    title: str,
    message: str,
    metric: str | None = None,
    observed_value: float | None = None,
    reference_value: float | None = None,
    threshold: float | None = None,
    stage_name: str | None = None,
    run_name: str | None = None,
    recommended_action: str | None = None,
) -> "AlertEvent":
    return AlertEvent(
        id=_build_alert_id(category, metric, observed_value, reference_value, threshold, stage_name, run_name, title),
        severity=severity,
        category=category,
        title=title,
        message=message,
        metric=metric,
        observed_value=observed_value,
        reference_value=reference_value,
        threshold=threshold,
        stage_name=stage_name,
        run_name=run_name,
        recommended_action=recommended_action,
    )


def _select_performance_pair(metrics: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], str, str] | None:
    current = _mapping_or_empty(metrics.get("current"))
    test = _mapping_or_empty(metrics.get("test"))
    validation = _mapping_or_empty(metrics.get("validation"))
    train = _mapping_or_empty(metrics.get("train"))

    if current and test:
        return current, test, "current batch", "test split"
    if test and train:
        return test, train, "test split", "train split"
    if validation and train:
        return validation, train, "validation split", "train split"
    return None


@dataclass
class AlertEvent:
    id: str
    severity: str
    category: str
    title: str
    message: str
    metric: str | None = None
    observed_value: float | None = None
    reference_value: float | None = None
    threshold: float | None = None
    stage_name: str | None = None
    run_name: str | None = None
    recommended_action: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    channels: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(asdict(self))


@dataclass
class AlertReport:
    report_path: Path | None
    alerts: list[dict[str, Any]]
    alert_summary: dict[str, Any]
    alert_delivery: dict[str, Any]
    notes: list[str]


def _dispatch_webhook(
    *,
    webhook_url: str,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    request = Request(
        webhook_url,
        data=json.dumps(_json_safe(payload), indent=2, sort_keys=True).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=5.0) as response:
        body = response.read().decode("utf-8", errors="replace")
        return {
            "enabled": True,
            "delivered": 200 <= getattr(response, "status", 200) < 300,
            "status_code": getattr(response, "status", 200),
            "target": _redact_url(webhook_url),
            "response_preview": body[:200] if body else "",
        }


def _dispatch_email(
    *,
    smtp_host: str,
    smtp_port: int,
    use_tls: bool,
    username: str | None,
    password: str | None,
    sender: str,
    recipient: str,
    subject: str,
    body: str,
) -> dict[str, Any]:
    message = EmailMessage()
    message["From"] = sender
    message["To"] = recipient
    message["Subject"] = subject
    message.set_content(body)

    with smtplib.SMTP(smtp_host, smtp_port, timeout=5.0) as client:
        if use_tls:
            client.starttls()
        if username and password:
            client.login(username, password)
        client.send_message(message)

    return {
        "enabled": True,
        "delivered": True,
        "target": recipient,
        "smtp_host": smtp_host,
        "smtp_port": smtp_port,
        "use_tls": use_tls,
    }


def build_alert_report(
    *,
    stage_name: str,
    run_name: str,
    metrics: Mapping[str, Any] | None,
    params: Mapping[str, Any] | None,
    report_dir: str | Path,
) -> AlertReport:
    resolved_report_dir = Path(report_dir).expanduser().resolve()
    resolved_report_dir.mkdir(parents=True, exist_ok=True)

    metrics_map = dict(metrics or {})
    params_map = dict(params or {})
    notes: list[str] = []

    drift_metrics = _mapping_or_empty(metrics_map.get("drift"))
    alerts: list[AlertEvent] = []

    drift_threshold = _numeric_value(params_map.get("drift_threshold")) or 0.2
    performance_drop_threshold = _numeric_value(params_map.get("performance_drop_threshold")) or 0.05

    max_psi = _numeric_value(drift_metrics.get("max_psi"))
    drifted_features = drift_metrics.get("drifted_features")
    if max_psi is not None and max_psi >= drift_threshold:
        alerts.append(
            _make_alert(
                category="drift",
                severity="critical",
                title="Data drift exceeded threshold",
                message=(
                    f"Maximum PSI reached {max_psi:.3f}, above the allowed drift threshold of "
                    f"{drift_threshold:.3f}."
                ),
                metric="max_psi",
                observed_value=max_psi,
                threshold=drift_threshold,
                stage_name=stage_name,
                run_name=run_name,
                recommended_action="Inspect the shifted features and retrain or rollback the model if needed.",
            )
        )

    if drift_metrics and drifted_features:
        alerts.append(
            _make_alert(
                category="drift",
                severity="warning",
                title="Drifted features detected",
                message=(
                    f"{len(drifted_features)} feature(s) are in the drifted bucket: "
                    f"{', '.join(str(feature) for feature in drifted_features[:5])}."
                ),
                metric="feature_drift",
                observed_value=float(len(drifted_features)),
                threshold=0.0,
                stage_name=stage_name,
                run_name=run_name,
                recommended_action="Review the top drifted features before the next promotion.",
            )
        )

    pair = _select_performance_pair(metrics_map)
    if pair is not None:
        observed_metrics, reference_metrics, observed_label, reference_label = pair
        for metric_name in ("roc_auc", "accuracy", "recall", "f1", "balanced_accuracy"):
            observed = _numeric_value(observed_metrics.get(metric_name))
            reference = _numeric_value(reference_metrics.get(metric_name))
            if observed is None or reference is None:
                continue
            if reference - observed >= performance_drop_threshold:
                alerts.append(
                    _make_alert(
                        category="performance",
                        severity="critical",
                        title=f"{metric_name.replace('_', ' ').upper()} dropped",
                        message=(
                            f"{metric_name.replace('_', ' ').upper()} fell from {reference:.3f} on "
                            f"{reference_label} to {observed:.3f} on {observed_label}, exceeding the "
                            f"allowed drop of {performance_drop_threshold:.3f}."
                        ),
                        metric=metric_name,
                        observed_value=observed,
                        reference_value=reference,
                        threshold=performance_drop_threshold,
                        stage_name=stage_name,
                        run_name=run_name,
                        recommended_action="Check for drift, inspect recent data quality, and retrain if the drop persists.",
                    )
                )

    report_path = resolved_report_dir / "alerts.json"
    alert_summary = {
        "active_alert_count": len(alerts),
        "has_active_alerts": bool(alerts),
        "highest_severity": _highest_severity(alerts) if alerts else "info",
        "severity_counts": _count_by_severity(alerts),
        "category_counts": _count_by_category(alerts),
        "drift_threshold": drift_threshold,
        "performance_drop_threshold": performance_drop_threshold,
        "feature_drift_count": len(drifted_features) if isinstance(drifted_features, list) else None,
    }

    alert_delivery: dict[str, Any] = {
        "dispatch_attempted": False,
        "channels": {},
    }

    alerts_payload = [alert.to_dict() for alert in alerts]
    payload = {
        "stage_name": stage_name,
        "run_name": run_name,
        "alert_summary": alert_summary,
        "alerts": alerts_payload,
    }

    if alerts:
        webhook_url = os.environ.get("DRIFTGUARD_ALERT_WEBHOOK_URL") or os.environ.get("DRIFTGUARD_SLACK_WEBHOOK_URL")
        if webhook_url:
            alert_delivery["dispatch_attempted"] = True
            try:
                alert_delivery["channels"]["webhook"] = _dispatch_webhook(
                    webhook_url=webhook_url,
                    payload={
                        "text": (
                            f"DriftGuard alert: {alert_summary['active_alert_count']} active alert(s) "
                            f"for {run_name} ({stage_name})."
                        ),
                        **payload,
                    },
                )
                alert_delivery["dispatch_attempted"] = True
            except (OSError, URLError, ValueError) as exc:
                alert_delivery["channels"]["webhook"] = {
                    "enabled": True,
                    "delivered": False,
                    "target": _redact_url(webhook_url),
                    "error": str(exc),
                }
                notes.append(f"Webhook alert delivery failed: {exc}")
        else:
            alert_delivery["channels"]["webhook"] = {
                "enabled": False,
                "delivered": False,
                "reason": "DRIFTGUARD_ALERT_WEBHOOK_URL not configured",
            }

        smtp_host = os.environ.get("DRIFTGUARD_SMTP_HOST")
        email_to = os.environ.get("DRIFTGUARD_ALERT_EMAIL_TO")
        email_from = os.environ.get("DRIFTGUARD_ALERT_EMAIL_FROM")
        smtp_username = os.environ.get("DRIFTGUARD_SMTP_USERNAME")
        smtp_password = os.environ.get("DRIFTGUARD_SMTP_PASSWORD")
        smtp_port = int(os.environ.get("DRIFTGUARD_SMTP_PORT", "587"))
        use_tls = os.environ.get("DRIFTGUARD_SMTP_USE_TLS", "true").lower() not in {"0", "false", "no"}

        if smtp_host and email_to:
            alert_delivery["dispatch_attempted"] = True
            sender = email_from or smtp_username or "driftguard@localhost"
            body_lines = [
                f"DriftGuard alert summary for {run_name} ({stage_name})",
                "",
                f"Active alerts: {alert_summary['active_alert_count']}",
                f"Highest severity: {alert_summary['highest_severity']}",
            ]
            for alert in alerts_payload:
                body_lines.append("")
                body_lines.append(f"- {alert['severity'].upper()} | {alert['title']}")
                body_lines.append(f"  {alert['message']}")
            try:
                alert_delivery["channels"]["email"] = _dispatch_email(
                    smtp_host=smtp_host,
                    smtp_port=smtp_port,
                    use_tls=use_tls,
                    username=smtp_username,
                    password=smtp_password,
                    sender=sender,
                    recipient=email_to,
                    subject=f"DriftGuard alert: {run_name}",
                    body="\n".join(body_lines),
                )
                alert_delivery["dispatch_attempted"] = True
            except (OSError, smtplib.SMTPException, ValueError) as exc:
                alert_delivery["channels"]["email"] = {
                    "enabled": True,
                    "delivered": False,
                    "target": email_to,
                    "error": str(exc),
                }
                notes.append(f"Email alert delivery failed: {exc}")
        else:
            alert_delivery["channels"]["email"] = {
                "enabled": False,
                "delivered": False,
                "reason": "SMTP settings or recipient not configured",
            }
    else:
        notes.append("No active alerts were generated.")
        alert_delivery["channels"]["webhook"] = {
            "enabled": False,
            "delivered": False,
            "reason": "No alerts to dispatch",
        }
        alert_delivery["channels"]["email"] = {
            "enabled": False,
            "delivered": False,
            "reason": "No alerts to dispatch",
        }

    active_channels = [
        name
        for name, payload in alert_delivery.get("channels", {}).items()
        if bool(payload.get("enabled"))
    ]
    alert_delivery["active_channels"] = active_channels
    for alert in alerts:
        alert.channels = list(active_channels)

    payload["alert_delivery"] = alert_delivery
    report_path.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True))

    return AlertReport(
        report_path=report_path,
        alerts=alerts_payload,
        alert_summary=alert_summary,
        alert_delivery=alert_delivery,
        notes=notes,
    )
