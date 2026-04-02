from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from .model import ModelBundle


def _is_mapping(value: Any) -> bool:
    return isinstance(value, Mapping)


def _mapping_or_empty(value: Any) -> dict[str, Any]:
    return dict(value) if _is_mapping(value) else {}


def _section_from(summary: Mapping[str, Any], key: str) -> dict[str, Any]:
    value = summary.get(key)
    return dict(value) if _is_mapping(value) else {}


def _first_mapping(*values: Any) -> dict[str, Any]:
    for value in values:
        if _is_mapping(value):
            return dict(value)
    return {}


def _format_number(value: Any, *, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if value != value:
            return "n/a"
        if abs(value) >= 1000:
            return f"{value:,.0f}"
        return f"{value:.{digits}f}"
    return html.escape(str(value))


def build_dashboard_context(
    *,
    bundle: ModelBundle | None,
    summary: Mapping[str, Any] | None,
    model_path: str | Path,
    summary_path: str | Path,
) -> dict[str, Any]:
    observability = dict(summary or {})
    metrics = _section_from(observability, "metrics")
    params = _section_from(observability, "params")
    alerts = observability.get("alerts", [])
    alerts = list(alerts) if isinstance(alerts, list) else []
    alert_summary = _section_from(observability, "alert_summary")
    alert_delivery = _section_from(observability, "alert_delivery")
    history = _section_from(observability, "history")
    model_registry = _section_from(observability, "model_registry")
    alert_channels = alert_delivery.get("active_channels")
    if not isinstance(alert_channels, list):
        alert_channels = list(_mapping_or_empty(alert_delivery.get("channels")).keys())
    drift_summary = _first_mapping(
        metrics.get("drift"),
        observability.get("drift_summary"),
    )

    bundle_metrics = bundle.metrics if bundle and bundle.metrics else {}
    train_metrics = _first_mapping(metrics.get("train"), bundle_metrics.get("train"), observability.get("train_metrics"))
    validation_metrics = _first_mapping(
        metrics.get("validation"),
        bundle_metrics.get("validation"),
        observability.get("validation_metrics"),
    )
    test_metrics = _first_mapping(metrics.get("test"), bundle_metrics.get("test"), observability.get("test_metrics"))
    current_metrics = _first_mapping(metrics.get("current"), observability.get("current_metrics"))

    feature_drift = drift_summary.get("feature_drift", [])
    if not isinstance(feature_drift, list):
        feature_drift = []

    artifact_paths = _mapping_or_empty(observability.get("artifact_paths"))
    alert_count = int(alert_summary.get("active_alert_count") or len(alerts))
    critical_alert_count = int(alert_summary.get("severity_counts", {}).get("critical", 0) or 0)
    warning_alert_count = int(alert_summary.get("severity_counts", {}).get("warning", 0) or 0)
    highest_alert_severity = str(alert_summary.get("highest_severity") or ("critical" if critical_alert_count else "warning" if warning_alert_count else "info"))
    drift_threshold = params.get("drift_threshold") or alert_summary.get("drift_threshold")
    performance_drop_threshold = params.get("performance_drop_threshold") or alert_summary.get("performance_drop_threshold")
    history_recent_runs = history.get("recent_runs", [])
    history_recent_runs = history_recent_runs if isinstance(history_recent_runs, list) else []
    history_trend_series = _mapping_or_empty(history.get("trend_series"))
    registry_recent_versions = model_registry.get("recent_versions", [])
    registry_recent_versions = registry_recent_versions if isinstance(registry_recent_versions, list) else []

    return {
        "summary_loaded": bool(observability),
        "model_loaded": bundle is not None,
        "model_path": str(Path(model_path).expanduser().resolve()),
        "summary_path": str(Path(summary_path).expanduser().resolve()),
        "target_column": observability.get("target_column") or (bundle.target_column if bundle else None),
        "feature_count": observability.get("feature_count") or (len(bundle.feature_columns) if bundle else None),
        "run_name": observability.get("run_name"),
        "run_id": observability.get("run_id"),
        "experiment_name": observability.get("experiment_name"),
        "mlflow_available": bool(observability.get("mlflow_available")),
        "evidently_available": bool(observability.get("evidently_available")),
        "retrain_recommended": observability.get("retrain_recommended"),
        "retrain_promoted": observability.get("retrain_promoted"),
        "retrain_reasons": list(observability.get("retrain_reasons", [])),
        "promotion_reference_source": observability.get("promotion_reference_source"),
        "promotion_archive_path": observability.get("promotion_archive_path"),
        "train_metrics": train_metrics,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "current_metrics": current_metrics,
        "drift_summary": drift_summary,
        "params": params,
        "alerts": alerts,
        "alert_summary": alert_summary,
        "alert_delivery": alert_delivery,
        "alert_channels": alert_channels,
        "alert_count": alert_count,
        "critical_alert_count": critical_alert_count,
        "warning_alert_count": warning_alert_count,
        "highest_alert_severity": highest_alert_severity,
        "drift_threshold": drift_threshold,
        "performance_drop_threshold": performance_drop_threshold,
        "history": history,
        "history_recent_runs": history_recent_runs,
        "history_trend_series": history_trend_series,
        "history_entry_count": int(history.get("entry_count") or 0),
        "history_store_path": history.get("store_path"),
        "model_registry": model_registry,
        "registry_recent_versions": registry_recent_versions,
        "registry_entry_count": int(model_registry.get("entry_count") or 0),
        "registry_store_path": model_registry.get("store_path"),
        "feature_drift": feature_drift,
        "artifact_paths": artifact_paths,
        "notes": list(observability.get("notes", [])),
    }


def _render_metric_card(label: str, value: Any, sublabel: str = "") -> str:
    value_text = _format_number(value)
    sublabel_html = f"<div class='card-subtitle'>{html.escape(sublabel)}</div>" if sublabel else ""
    return f"""
      <div class="metric-card">
        <div class="metric-label">{html.escape(label)}</div>
        <div class="metric-value">{value_text}</div>
        {sublabel_html}
      </div>
    """


def _render_badge(label: str, *, tone: str) -> str:
    return f"<span class='badge {html.escape(tone)}'>{html.escape(label)}</span>"


def _series_status(value: Any, *, metric_type: str, threshold: float | None = None) -> str:
    numeric = value if isinstance(value, (int, float)) else None
    if numeric is None:
        return "muted"
    numeric = float(numeric)
    if metric_type == "drift":
        if threshold is None:
            if numeric < 0.1:
                return "good"
            if numeric < 0.25:
                return "warn"
            return "bad"
        if numeric >= threshold:
            return "bad"
        if numeric >= threshold * 0.8:
            return "warn"
        return "good"
    if metric_type == "count":
        if numeric <= 0:
            return "good"
        if numeric <= 2:
            return "warn"
        return "bad"
    if numeric >= 0.9:
        return "good"
    if numeric >= 0.75:
        return "warn"
    return "bad"


def _render_series_panel(
    title: str,
    rows: list[tuple[str, Any]],
    *,
    metric_type: str = "score",
    threshold: float | None = None,
    caption: str = "",
) -> str:
    numeric_values = [float(value) for _, value in rows if isinstance(value, (int, float))]
    if metric_type == "score":
        scale_max = 1.0
    elif metric_type == "count":
        scale_max = max(numeric_values, default=1.0)
    else:
        scale_max = max(numeric_values + ([threshold * 1.5] if threshold else []) + [1.0], default=1.0)
    scale_max = scale_max if scale_max > 0 else 1.0

    rendered_rows = []
    for label, value in rows:
        status = _series_status(value, metric_type=metric_type, threshold=threshold)
        numeric = float(value) if isinstance(value, (int, float)) else None
        width = 0.0 if numeric is None else max(0.0, min((numeric / scale_max) * 100.0, 100.0))
        rendered_rows.append(
            f"""
            <div class="series-row">
              <div class="series-label">{html.escape(label)}</div>
              <div class="series-track">
                <span class="series-fill {html.escape(status)}" style="width: {width:.1f}%"></span>
              </div>
              <div class="series-value">{_format_number(value)}</div>
            </div>
            """
        )

    caption_html = f"<div class='series-caption'>{html.escape(caption)}</div>" if caption else ""
    return f"""
      <div class="series-panel">
        <div class="series-head">{html.escape(title)}</div>
        {caption_html}
        <div class="series-body">
          {''.join(rendered_rows)}
        </div>
      </div>
    """


def _render_alert_card(alert: Mapping[str, Any]) -> str:
    severity = str(alert.get("severity") or "info")
    metric = alert.get("metric")
    observed = alert.get("observed_value")
    reference = alert.get("reference_value")
    threshold = alert.get("threshold")
    channels = alert.get("channels", [])
    channels_text = ", ".join(html.escape(str(channel)) for channel in channels) if isinstance(channels, list) and channels else "local file"
    metric_text = f"<span class='alert-metric'>{html.escape(str(metric))}</span>" if metric else ""
    meta_bits = []
    if observed is not None:
        meta_bits.append(f"Observed {_format_number(observed)}")
    if reference is not None:
        meta_bits.append(f"Reference {_format_number(reference)}")
    if threshold is not None:
        meta_bits.append(f"Threshold {_format_number(threshold)}")
    meta_text = " · ".join(meta_bits)
    action = alert.get("recommended_action")
    action_html = f"<div class='alert-action'>{html.escape(str(action))}</div>" if action else ""
    return f"""
      <article class="alert-card {html.escape(severity)}">
        <div class="alert-card-head">
          <div>
            <div class="alert-title">{html.escape(str(alert.get("title", "Alert")))} {metric_text}</div>
            <div class="alert-message">{html.escape(str(alert.get("message", "")))}</div>
          </div>
          <span class="severity {html.escape(severity)}">{html.escape(severity)}</span>
        </div>
        <div class="alert-meta">{html.escape(meta_text) if meta_text else "No numeric details available."}</div>
        <div class="alert-footer">
          <span>Channels: {channels_text}</span>
        </div>
        {action_html}
      </article>
    """


def _render_alert_cards(alerts: list[Mapping[str, Any]]) -> str:
    if not alerts:
        return "<div class='empty-state'>No active alerts. The model is within configured thresholds.</div>"
    return "<div class='alert-stack'>" + "".join(_render_alert_card(alert) for alert in alerts) + "</div>"


def _render_delivery_status(alert_delivery: Mapping[str, Any]) -> str:
    channels = _mapping_or_empty(alert_delivery.get("channels"))
    if not channels:
        return "<div class='empty-state'>No alert delivery channels configured.</div>"

    rendered = []
    for name, payload in sorted(channels.items()):
        enabled = bool(payload.get("enabled"))
        delivered = bool(payload.get("delivered"))
        tone = "good" if delivered else "warn" if enabled else "muted"
        target = payload.get("target") or payload.get("reason") or "n/a"
        rendered.append(
            f"""
            <div class="delivery-row">
              <span class="delivery-name">{html.escape(name)}</span>
              <span class="badge {tone}">{html.escape('delivered' if delivered else 'enabled' if enabled else 'disabled')}</span>
              <code>{html.escape(str(target))}</code>
            </div>
            """
        )

    return f"""
      <div class="delivery-stack">
        {''.join(rendered)}
      </div>
    """


def _render_history_table(history_runs: list[Mapping[str, Any]]) -> str:
    if not history_runs:
        return "<div class='empty-state'>No historical runs have been recorded yet.</div>"

    rows = []
    for entry in history_runs:
        severity = str(entry.get("highest_alert_severity") or "info")
        promoted = "yes" if entry.get("retrain_promoted") else "no"
        rows.append(
            f"""
            <tr>
              <td>{html.escape(str(entry.get("created_at", "")))}</td>
              <td>{html.escape(str(entry.get("stage_name", "")))}</td>
              <td>{html.escape(str(entry.get("run_name", "")))}</td>
              <td>{_format_number(entry.get("current_accuracy"))}</td>
              <td>{_format_number(entry.get("current_roc_auc"))}</td>
              <td>{_format_number(entry.get("drift_max_psi"))}</td>
              <td>{_format_number(entry.get("active_alert_count"))}</td>
              <td><span class='severity {html.escape(severity)}'>{html.escape(severity)}</span></td>
              <td>{html.escape(promoted)}</td>
            </tr>
            """
        )

    return f"""
      <table class="data-table">
        <thead>
          <tr>
            <th>Created</th>
            <th>Stage</th>
            <th>Run</th>
            <th>Accuracy</th>
            <th>ROC-AUC</th>
            <th>Max PSI</th>
            <th>Alerts</th>
            <th>Severity</th>
            <th>Promoted</th>
          </tr>
        </thead>
        <tbody>
          {''.join(rows)}
        </tbody>
      </table>
    """


def _render_registry_table(registry_versions: list[Mapping[str, Any]]) -> str:
    if not registry_versions:
        return "<div class='empty-state'>No model versions have been recorded yet.</div>"

    rows = []
    for entry in registry_versions:
        state = str(entry.get("state") or "unknown")
        promoted = "yes" if entry.get("promoted") else "no"
        rows.append(
            f"""
            <tr>
              <td>{html.escape(str(entry.get("created_at", "")))}</td>
              <td><code>{html.escape(str(entry.get("version_id", "")))}</code></td>
              <td>{html.escape(str(entry.get("stage_name", "")))}</td>
              <td>{html.escape(state)}</td>
              <td>{html.escape(promoted)}</td>
              <td><code>{html.escape(str(entry.get("model_sha256", ""))[:12])}</code></td>
            </tr>
            """
        )

    return f"""
      <table class="data-table">
        <thead>
          <tr>
            <th>Created</th>
            <th>Version</th>
            <th>Stage</th>
            <th>State</th>
            <th>Promoted</th>
            <th>SHA256</th>
          </tr>
        </thead>
        <tbody>
          {''.join(rows)}
        </tbody>
      </table>
    """


def _render_kv_row(label: str, value: Any) -> str:
    if isinstance(value, (list, tuple, set)):
        value_text = ", ".join(html.escape(str(item)) for item in value) if value else "n/a"
    elif isinstance(value, Mapping):
        value_text = html.escape(pd.Series(dict(value)).to_json())
    else:
        value_text = html.escape(str(value)) if value is not None else "n/a"
    return f"<tr><th>{html.escape(label)}</th><td>{value_text}</td></tr>"


def _render_feature_drift_table(rows: list[Mapping[str, Any]]) -> str:
    if not rows:
        return "<div class='empty-state'>No feature drift rows available.</div>"

    ordered_rows = sorted(
        rows,
        key=lambda row: float(row.get("psi") or 0.0),
        reverse=True,
    )
    rendered_rows = []
    for row in ordered_rows:
        severity = str(row.get("severity") or "unknown")
        rendered_rows.append(
            f"""
            <tr>
              <td>{html.escape(str(row.get("feature", "")))}</td>
              <td>{html.escape(str(row.get("feature_type", "")))}</td>
              <td><span class='severity {html.escape(severity)}'>{html.escape(severity)}</span></td>
              <td>{_format_number(row.get("psi"))}</td>
              <td>{_format_number(row.get("reference_missing_rate"), digits=4)}</td>
              <td>{_format_number(row.get("current_missing_rate"), digits=4)}</td>
            </tr>
            """
        )

    return f"""
      <table class="data-table">
        <thead>
          <tr>
            <th>Feature</th>
            <th>Type</th>
            <th>Severity</th>
            <th>PSI</th>
            <th>Reference Missing</th>
            <th>Current Missing</th>
          </tr>
        </thead>
        <tbody>
          {''.join(rendered_rows)}
        </tbody>
      </table>
    """


def _render_paths(artifact_paths: Mapping[str, Any]) -> str:
    if not artifact_paths:
        return "<div class='empty-state'>No artifact paths were recorded.</div>"

    items = "".join(
        f"<li><span class='path-label'>{html.escape(str(label))}</span><code>{html.escape(str(path))}</code></li>"
        for label, path in sorted(artifact_paths.items())
    )
    return f"<ul class='path-list'>{items}</ul>"


def render_dashboard_html(context: Mapping[str, Any]) -> str:
    model_loaded = bool(context.get("model_loaded"))
    summary_loaded = bool(context.get("summary_loaded"))
    retrain_recommended = context.get("retrain_recommended")
    retrain_promoted = context.get("retrain_promoted")
    alerts = context.get("alerts")
    alerts = alerts if isinstance(alerts, list) else []
    alert_summary = _mapping_or_empty(context.get("alert_summary"))
    alert_delivery = _mapping_or_empty(context.get("alert_delivery"))
    alert_channels = _mapping_or_empty(context.get("alert_channels"))
    alert_count = int(context.get("alert_count") or alert_summary.get("active_alert_count") or len(alerts))
    critical_alert_count = int(context.get("critical_alert_count") or alert_summary.get("severity_counts", {}).get("critical", 0) or 0)
    warning_alert_count = int(context.get("warning_alert_count") or alert_summary.get("severity_counts", {}).get("warning", 0) or 0)
    highest_alert_severity = str(context.get("highest_alert_severity") or alert_summary.get("highest_severity") or ("critical" if critical_alert_count else "warning" if warning_alert_count else "info"))
    drift_summary = _mapping_or_empty(context.get("drift_summary"))
    feature_drift = context.get("feature_drift")
    feature_drift = feature_drift if isinstance(feature_drift, list) else []
    params = _mapping_or_empty(context.get("params"))
    drift_threshold = context.get("drift_threshold") or alert_summary.get("drift_threshold") or params.get("drift_threshold")
    performance_drop_threshold = context.get("performance_drop_threshold") or alert_summary.get("performance_drop_threshold") or params.get("performance_drop_threshold")

    max_psi = drift_summary.get("max_psi")
    train_metrics = _mapping_or_empty(context.get("train_metrics"))
    validation_metrics = _mapping_or_empty(context.get("validation_metrics"))
    test_metrics = _mapping_or_empty(context.get("test_metrics"))
    current_metrics = _mapping_or_empty(context.get("current_metrics"))
    stable_features = drift_summary.get("stable_features", [])
    watch_features = drift_summary.get("watch_features", [])
    drifted_features = drift_summary.get("drifted_features", [])
    stable_features = stable_features if isinstance(stable_features, list) else []
    watch_features = watch_features if isinstance(watch_features, list) else []
    drifted_features = drifted_features if isinstance(drifted_features, list) else []
    history_recent_runs = context.get("history_recent_runs")
    history_recent_runs = history_recent_runs if isinstance(history_recent_runs, list) else []
    registry_recent_versions = context.get("registry_recent_versions")
    registry_recent_versions = registry_recent_versions if isinstance(registry_recent_versions, list) else []
    history_entry_count = int(context.get("history_entry_count") or 0)
    registry_entry_count = int(context.get("registry_entry_count") or 0)
    history_store_path = context.get("history_store_path")
    registry_store_path = context.get("registry_store_path")

    hero_badges = [
        _render_badge("model loaded" if model_loaded else "model missing", tone="good" if model_loaded else "warn"),
        _render_badge("mlflow on" if context.get("mlflow_available") else "mlflow off", tone="good" if context.get("mlflow_available") else "muted"),
        _render_badge("evidently on" if context.get("evidently_available") else "evidently off", tone="good" if context.get("evidently_available") else "muted"),
        _render_badge("retrained" if retrain_promoted else "not promoted", tone="good" if retrain_promoted else "warn"),
        _render_badge(
            f"{alert_count} alert{'s' if alert_count != 1 else ''}" if alert_count else "alerts clear",
            tone="bad" if highest_alert_severity == "critical" and alert_count else "warn" if alert_count else "good",
        ),
    ]

    train_auc = train_metrics.get("roc_auc")
    validation_auc = validation_metrics.get("roc_auc")
    test_auc = test_metrics.get("roc_auc")
    current_auc = current_metrics.get("roc_auc")
    train_accuracy = train_metrics.get("accuracy")
    validation_accuracy = validation_metrics.get("accuracy")
    test_accuracy = test_metrics.get("accuracy")
    current_accuracy = current_metrics.get("accuracy")

    status_text = "Observability summary loaded" if summary_loaded else "No observability summary found yet"
    title_suffix = context.get("run_name") or "DriftGuard"

    sections = []
    sections.append(
        f"""
        <header class="hero">
          <div class="hero-copy">
            <div class="eyebrow">DriftGuard</div>
            <h1>Churn Monitoring Dashboard</h1>
            <p>{html.escape(status_text)} for <strong>{html.escape(str(title_suffix))}</strong>.</p>
            <div class="hero-badges">{''.join(hero_badges)}</div>
          </div>
          <div class="hero-panel">
            <div class="hero-panel-title">Current State</div>
            <div class="hero-panel-grid">
              {_render_metric_card("Max PSI", max_psi, f"threshold { _format_number(drift_threshold) }")}
              {_render_metric_card("Current ROC-AUC", current_auc, "simulated production")}
              {_render_metric_card("Current Accuracy", current_accuracy, "simulated production")}
              {_render_metric_card("Active Alerts", alert_count, f"{highest_alert_severity} severity")}
            </div>
          </div>
        </header>
        """
    )

    sections.append(
        f"""
        <section class="panel-grid">
          <div class="panel">
            <h2>Run Snapshot</h2>
            <table class="kv-table">
              <tbody>
                {_render_kv_row("Model path", context.get("model_path"))}
                {_render_kv_row("Summary path", context.get("summary_path"))}
                {_render_kv_row("Experiment", context.get("experiment_name"))}
                {_render_kv_row("Run id", context.get("run_id"))}
                {_render_kv_row("Target column", context.get("target_column"))}
                {_render_kv_row("Feature count", context.get("feature_count"))}
                {_render_kv_row("Promotion source", context.get("promotion_reference_source"))}
                {_render_kv_row("Alert count", alert_count)}
                {_render_kv_row("Highest alert", highest_alert_severity)}
                {_render_kv_row("Alert channels", alert_channels)}
                {_render_kv_row("Retrain recommended", retrain_recommended)}
                {_render_kv_row("Retrain promoted", retrain_promoted)}
              </tbody>
            </table>
          </div>
          <div class="panel">
            <h2>Model Quality</h2>
            <p class="panel-copy">Split-level bars give a Grafana-style read on how the model behaves across train, validation, test, and the simulated current batch.</p>
            <div class="series-grid">
              {_render_series_panel(
                "ROC-AUC",
                [
                  ("Train", train_auc),
                  ("Validation", validation_auc),
                  ("Test", test_auc),
                  ("Current", current_auc),
                ],
                metric_type="score",
                caption="Higher is better."
              )}
              {_render_series_panel(
                "Accuracy",
                [
                  ("Train", train_accuracy),
                  ("Validation", validation_accuracy),
                  ("Test", test_accuracy),
                  ("Current", current_accuracy),
                ],
                metric_type="score",
                caption="Useful for quick quality checks."
              )}
            </div>
          </div>
          <div class="panel">
            <h2>Alert Center</h2>
            <div class="summary-grid">
              {_render_metric_card("Active alerts", alert_count, "pipeline health")}
              {_render_metric_card("Critical", critical_alert_count, "severity")}
              {_render_metric_card("Warning", warning_alert_count, "severity")}
              {_render_metric_card("Highest", highest_alert_severity, "active severity")}
            </div>
            <div style="margin-top: 16px;">
              {_render_delivery_status(alert_delivery)}
            </div>
            <div style="margin-top: 16px;">
              {_render_alert_cards(alerts)}
            </div>
          </div>
        </section>
        """
    )

    latest_history_run = history_recent_runs[0] if history_recent_runs else {}
    latest_version = registry_recent_versions[0] if registry_recent_versions else {}

    sections.append(
        f"""
        <section class="panel-grid">
          <div class="panel wide">
            <h2>Historical Runs</h2>
            <div class="summary-grid">
              {_render_metric_card("Stored runs", history_entry_count, "SQLite history store")}
              {_render_metric_card("Latest accuracy", latest_history_run.get("current_accuracy"), str(latest_history_run.get("run_name") or "latest"))}
              {_render_metric_card("Latest PSI", latest_history_run.get("drift_max_psi"), "latest run")}
              {_render_metric_card("History store", history_store_path, "observability.sqlite")}
            </div>
            <p class="panel-copy">Recent observability runs are persisted so you can compare health over time and spot repeated regressions.</p>
            {_render_history_table(history_recent_runs)}
          </div>
          <div class="panel wide">
            <h2>Model Registry</h2>
            <div class="summary-grid">
              {_render_metric_card("Stored versions", registry_entry_count, "immutable snapshots")}
              {_render_metric_card("Latest version", latest_version.get("version_id"), str(latest_version.get("state") or "latest"))}
              {_render_metric_card("Promoted", latest_version.get("promoted"), "latest version")}
              {_render_metric_card("Registry store", registry_store_path, "model_registry.sqlite")}
            </div>
            <p class="panel-copy">Each promotion writes a manifest plus a model snapshot so rollback and audit trails are preserved.</p>
            {_render_registry_table(registry_recent_versions)}
          </div>
        </section>
        """
    )

    sections.append(
        f"""
        <section class="panel-grid">
          <div class="panel wide">
            <h2>Feature Drift</h2>
            <p class="panel-copy">Rows are sorted by PSI so the most shifted features appear first.</p>
            {_render_feature_drift_table(feature_drift)}
          </div>
          <div class="panel">
            <h2>Artifacts</h2>
            {_render_paths(context.get("artifact_paths", {}))}
            <h2 style="margin-top: 1.5rem;">Reasons</h2>
            <ul class="reason-list">
              {''.join(f'<li>{html.escape(str(reason))}</li>' for reason in context.get('retrain_reasons', [])) or '<li>No retraining reasons captured.</li>'}
            </ul>
            <h2 style="margin-top: 1.5rem;">Notes</h2>
            <ul class="reason-list">
              {''.join(f'<li>{html.escape(str(note))}</li>' for note in context.get('notes', [])) or '<li>No additional notes.</li>'}
            </ul>
          </div>
        </section>
        """
    )

    sections.append(
        f"""
        <section class="panel">
          <h2>Drift Summary</h2>
          <div class="summary-grid">
            {_render_metric_card("Reference rows", drift_summary.get("reference_rows"))}
            {_render_metric_card("Current rows", drift_summary.get("current_rows"))}
            {_render_metric_card("Mean PSI", drift_summary.get("mean_psi"))}
            {_render_metric_card("Drifted features", len(drift_summary.get("drifted_features", [])))}
          </div>
          <div class="series-grid" style="margin-top: 16px;">
            {_render_series_panel(
              "PSI Watch",
              [
                ("Max PSI", max_psi),
                ("Mean PSI", drift_summary.get("mean_psi")),
              ],
              metric_type="drift",
              threshold=float(drift_threshold) if isinstance(drift_threshold, (int, float)) else None,
              caption="PSI values above the threshold trigger the alert hooks."
            )}
            {_render_series_panel(
              "Feature Health",
              [
                ("Stable", len(stable_features)),
                ("Watch", len(watch_features)),
                ("Drifted", len(drifted_features)),
              ],
              metric_type="count",
              caption="Counts of drift severities across monitored features."
            )}
          </div>
        </section>
        """
    )

    css = """
      :root {
        color-scheme: dark;
        --bg: #08111f;
        --panel: rgba(10, 18, 34, 0.88);
        --panel-border: rgba(148, 163, 184, 0.16);
        --text: #e5eefc;
        --muted: #9fb1c9;
        --accent: #38bdf8;
        --accent-2: #f472b6;
        --good: #22c55e;
        --warn: #f59e0b;
        --bad: #ef4444;
      }
      * { box-sizing: border-box; }
      body {
        margin: 0;
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        color: var(--text);
        background:
          radial-gradient(circle at top left, rgba(56, 189, 248, 0.18), transparent 35%),
          radial-gradient(circle at top right, rgba(244, 114, 182, 0.16), transparent 28%),
          linear-gradient(180deg, #08111f 0%, #0b1528 55%, #070d17 100%);
        min-height: 100vh;
      }
      .page {
        max-width: 1380px;
        margin: 0 auto;
        padding: 32px 24px 56px;
      }
      .hero {
        display: grid;
        grid-template-columns: 1.2fr 1fr;
        gap: 24px;
        align-items: stretch;
        margin-bottom: 24px;
      }
      .hero-copy, .hero-panel, .panel {
        background: var(--panel);
        border: 1px solid var(--panel-border);
        border-radius: 24px;
        box-shadow: 0 24px 80px rgba(0, 0, 0, 0.24);
        backdrop-filter: blur(14px);
      }
      .hero-copy { padding: 28px; }
      .hero-panel { padding: 24px; }
      .eyebrow {
        text-transform: uppercase;
        letter-spacing: 0.28em;
        color: var(--accent);
        font-size: 0.76rem;
        margin-bottom: 12px;
      }
      h1 {
        margin: 0;
        font-size: clamp(2.4rem, 4vw, 4.4rem);
        line-height: 0.95;
      }
      .hero-copy p, .panel-copy {
        color: var(--muted);
        font-size: 1rem;
        line-height: 1.6;
        max-width: 56rem;
      }
      .hero-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        margin-top: 18px;
      }
      .badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        border-radius: 999px;
        padding: 7px 12px;
        font-size: 0.8rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
      }
      .badge.good { background: rgba(34, 197, 94, 0.14); color: #86efac; }
      .badge.warn { background: rgba(245, 158, 11, 0.14); color: #fdba74; }
      .badge.muted { background: rgba(148, 163, 184, 0.12); color: #cbd5e1; }
      .badge.bad { background: rgba(239, 68, 68, 0.16); color: #fca5a5; }
      .hero-panel-title, h2 {
        margin: 0 0 16px;
        font-size: 1rem;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: #cbd5e1;
      }
      .hero-panel-grid, .metric-stack, .summary-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
        gap: 14px;
      }
      .series-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
        gap: 14px;
        margin-top: 14px;
      }
      .metric-card {
        padding: 16px 16px 18px;
        border-radius: 18px;
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.14);
      }
      .metric-label {
        color: var(--muted);
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 10px;
      }
      .metric-value {
        font-size: 1.55rem;
        font-weight: 800;
        line-height: 1.1;
      }
      .card-subtitle {
        margin-top: 8px;
        color: var(--muted);
        font-size: 0.82rem;
      }
      .series-panel {
        border-radius: 18px;
        padding: 16px;
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.14);
      }
      .series-head {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: #cbd5e1;
        margin-bottom: 8px;
      }
      .series-caption {
        color: var(--muted);
        font-size: 0.82rem;
        margin-bottom: 12px;
        line-height: 1.5;
      }
      .series-body {
        display: grid;
        gap: 10px;
      }
      .series-row {
        display: grid;
        grid-template-columns: 88px 1fr 84px;
        gap: 10px;
        align-items: center;
      }
      .series-label {
        color: #cbd5e1;
        font-size: 0.85rem;
        font-weight: 700;
      }
      .series-track {
        position: relative;
        overflow: hidden;
        height: 12px;
        border-radius: 999px;
        background: rgba(148, 163, 184, 0.15);
      }
      .series-fill {
        position: absolute;
        inset: 0 auto 0 0;
        display: block;
        border-radius: 999px;
        min-width: 2px;
      }
      .series-fill.good {
        background: linear-gradient(90deg, rgba(34, 197, 94, 0.92), rgba(56, 189, 248, 0.92));
      }
      .series-fill.warn {
        background: linear-gradient(90deg, rgba(245, 158, 11, 0.92), rgba(251, 191, 36, 0.92));
      }
      .series-fill.bad {
        background: linear-gradient(90deg, rgba(239, 68, 68, 0.92), rgba(244, 114, 182, 0.92));
      }
      .series-fill.muted {
        background: linear-gradient(90deg, rgba(148, 163, 184, 0.92), rgba(203, 213, 225, 0.92));
      }
      .series-value {
        color: var(--text);
        font-size: 0.9rem;
        font-weight: 700;
        text-align: right;
      }
      .panel-grid {
        display: grid;
        grid-template-columns: 1.3fr 0.9fr;
        gap: 24px;
        margin-bottom: 24px;
      }
      .panel {
        padding: 22px;
      }
      .panel.wide {
        overflow: auto;
      }
      .kv-table {
        width: 100%;
        border-collapse: collapse;
      }
      .kv-table th, .kv-table td {
        text-align: left;
        vertical-align: top;
        padding: 10px 0;
        border-bottom: 1px solid rgba(148, 163, 184, 0.12);
        font-size: 0.95rem;
      }
      .kv-table th {
        width: 38%;
        color: #cbd5e1;
        font-weight: 700;
      }
      .kv-table td { color: var(--muted); }
      .data-table {
        width: 100%;
        border-collapse: collapse;
        margin-top: 10px;
        font-size: 0.92rem;
      }
      .data-table th, .data-table td {
        text-align: left;
        padding: 10px 12px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.10);
      }
      .data-table thead th {
        color: #cbd5e1;
        font-size: 0.8rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
      }
      .data-table tbody td { color: var(--muted); }
      .severity {
        display: inline-flex;
        padding: 5px 10px;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.08em;
      }
      .severity.stable { background: rgba(34, 197, 94, 0.12); color: #86efac; }
      .severity.watch { background: rgba(245, 158, 11, 0.14); color: #fdba74; }
      .severity.drifted { background: rgba(239, 68, 68, 0.16); color: #fca5a5; }
      .severity.critical { background: rgba(239, 68, 68, 0.22); color: #fecaca; }
      .alert-stack, .delivery-stack {
        display: grid;
        gap: 12px;
      }
      .alert-card {
        padding: 14px 14px 12px;
        border-radius: 18px;
        background: rgba(8, 15, 28, 0.68);
        border: 1px solid rgba(148, 163, 184, 0.14);
      }
      .alert-card.critical {
        border-color: rgba(239, 68, 68, 0.3);
        box-shadow: inset 0 0 0 1px rgba(239, 68, 68, 0.08);
      }
      .alert-card.warning {
        border-color: rgba(245, 158, 11, 0.28);
      }
      .alert-card-head {
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 12px;
      }
      .alert-title {
        display: flex;
        align-items: center;
        gap: 8px;
        font-weight: 800;
        font-size: 0.95rem;
        color: #f8fafc;
      }
      .alert-metric {
        color: var(--accent);
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
      }
      .alert-message {
        margin-top: 6px;
        color: var(--muted);
        line-height: 1.5;
        font-size: 0.9rem;
      }
      .alert-meta, .alert-footer, .alert-action {
        color: var(--muted);
        margin-top: 10px;
        font-size: 0.83rem;
        line-height: 1.5;
      }
      .alert-action {
        padding-top: 10px;
        border-top: 1px solid rgba(148, 163, 184, 0.12);
      }
      .delivery-row {
        display: grid;
        grid-template-columns: auto auto 1fr;
        gap: 12px;
        align-items: center;
        padding: 10px 12px;
        border-radius: 14px;
        background: rgba(8, 15, 28, 0.48);
        border: 1px solid rgba(148, 163, 184, 0.12);
      }
      .delivery-name {
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-size: 0.78rem;
        color: #cbd5e1;
        font-weight: 700;
      }
      .path-list, .reason-list {
        margin: 0;
        padding-left: 18px;
        color: var(--muted);
        line-height: 1.6;
      }
      .path-list li + li, .reason-list li + li { margin-top: 8px; }
      .path-label {
        display: block;
        color: #cbd5e1;
        font-weight: 700;
        margin-bottom: 3px;
      }
      code {
        display: block;
        white-space: pre-wrap;
        word-break: break-word;
        color: #bae6fd;
        background: rgba(8, 15, 28, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.14);
        padding: 8px 10px;
        border-radius: 12px;
        font-family: SFMono-Regular, ui-monospace, Menlo, Monaco, Consolas, monospace;
      }
      .empty-state {
        padding: 14px 16px;
        border-radius: 14px;
        color: var(--muted);
        background: rgba(15, 23, 42, 0.48);
        border: 1px dashed rgba(148, 163, 184, 0.2);
      }
      @media (max-width: 980px) {
        .hero, .panel-grid {
          grid-template-columns: 1fr;
        }
      }
    """

    sections_html = "\n".join(sections)

    return f"""
      <!DOCTYPE html>
      <html lang="en">
      <head>
        <meta charset="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
        <title>DriftGuard Dashboard</title>
        <style>{css}</style>
      </head>
      <body>
        <main class="page">
          {sections_html}
        </main>
      </body>
      </html>
    """
