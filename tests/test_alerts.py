from __future__ import annotations

from pathlib import Path

from driftguard.alerts import build_alert_report


def test_build_alert_report_triggers_drift_and_performance_alerts(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("DRIFTGUARD_ALERT_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("DRIFTGUARD_SLACK_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("DRIFTGUARD_ALERT_EMAIL_TO", raising=False)
    monkeypatch.delenv("DRIFTGUARD_SMTP_HOST", raising=False)
    monkeypatch.delenv("DRIFTGUARD_ALERT_EMAIL_FROM", raising=False)

    report = build_alert_report(
        stage_name="customer_churn",
        run_name="DriftGuard customer churn pipeline",
        metrics={
            "train": {"accuracy": 0.94, "roc_auc": 0.98, "recall": 0.91},
            "test": {"accuracy": 0.86, "roc_auc": 0.88, "recall": 0.80},
            "current": {"accuracy": 0.77, "roc_auc": 0.81, "recall": 0.70},
            "drift": {
                "max_psi": 0.45,
                "mean_psi": 0.21,
                "drifted_features": ["Support Calls", "Total Spend"],
            },
        },
        params={"drift_threshold": 0.2, "performance_drop_threshold": 0.05},
        report_dir=tmp_path / "reports",
    )

    assert report.report_path is not None
    assert report.report_path.exists()
    assert report.alert_summary["active_alert_count"] >= 2
    assert report.alert_summary["highest_severity"] == "critical"
    assert any(alert["category"] == "drift" for alert in report.alerts)
    assert any(alert["category"] == "performance" for alert in report.alerts)
    assert report.alert_delivery["channels"]["webhook"]["enabled"] is False
    assert report.alert_delivery["channels"]["email"]["enabled"] is False
