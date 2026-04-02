from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path

from driftguard.dashboard import build_dashboard_context, render_dashboard_html


def test_dashboard_html_includes_key_metrics_and_drift_rows(tmp_path: Path) -> None:
    bundle = SimpleNamespace(
        target_column="Churn",
        feature_columns=["Age", "Gender", "Support Calls"],
        metrics={
            "train": {"accuracy": 0.95, "roc_auc": 0.99},
            "validation": {"accuracy": 0.92, "roc_auc": 0.97},
            "test": {"accuracy": 0.91, "roc_auc": 0.96},
        },
    )
    summary = {
        "run_name": "customer-churn",
        "run_id": "run-123",
        "experiment_name": "DriftGuard::customer-churn",
        "mlflow_available": True,
        "evidently_available": True,
        "retrain_recommended": True,
        "retrain_promoted": True,
        "promotion_reference_source": "current_metrics",
        "retrain_reasons": ["Max PSI above threshold"],
        "notes": ["MLflow tracking enabled."],
        "alert_summary": {
            "active_alert_count": 2,
            "highest_severity": "critical",
            "severity_counts": {"info": 0, "warning": 1, "critical": 1},
            "category_counts": {"drift": 1, "performance": 1},
            "drift_threshold": 0.2,
            "performance_drop_threshold": 0.05,
        },
        "alert_delivery": {
            "dispatch_attempted": True,
            "channels": {
                "webhook": {"enabled": True, "delivered": True, "target": "https://hooks.example.test/driftguard"},
                "email": {"enabled": False, "delivered": False, "reason": "SMTP settings or recipient not configured"},
            },
        },
        "history": {
            "store_path": str(tmp_path / "history" / "observability.sqlite"),
            "entry_count": 2,
            "recent_runs": [
                {
                    "created_at": "2026-04-02T12:03:09+00:00",
                    "stage_name": "customer_churn",
                    "run_name": "customer-churn",
                    "current_accuracy": 0.81,
                    "current_roc_auc": 0.90,
                    "drift_max_psi": 1.41,
                    "active_alert_count": 2,
                    "highest_alert_severity": "critical",
                    "retrain_promoted": True,
                }
            ],
            "trend_series": {},
        },
        "model_registry": {
            "store_path": str(tmp_path / "registry" / "model_registry.sqlite"),
            "entry_count": 1,
            "recent_versions": [
                {
                    "version_id": "20260402T120309Z-acde1234",
                    "state": "promoted_champion",
                    "promoted": True,
                    "created_at": "2026-04-02T12:03:09+00:00",
                    "stage_name": "customer_churn",
                    "run_name": "customer-churn",
                    "model_sha256": "abcdef1234567890fedcba0987654321abcdef1234567890fedcba0987654321",
                }
            ],
        },
        "alerts": [
            {
                "id": "alert-1",
                "severity": "critical",
                "category": "drift",
                "title": "Data drift exceeded threshold",
                "message": "Maximum PSI reached 1.410.",
                "metric": "max_psi",
                "observed_value": 1.41,
                "threshold": 0.2,
                "channels": ["webhook"],
            },
            {
                "id": "alert-2",
                "severity": "warning",
                "category": "performance",
                "title": "ROC-AUC dropped",
                "message": "ROC-AUC fell from 0.970 to 0.910.",
                "metric": "roc_auc",
                "observed_value": 0.91,
                "reference_value": 0.97,
                "threshold": 0.05,
                "channels": ["webhook"],
            },
        ],
        "artifact_paths": {"model": str(tmp_path / "model.pkl")},
        "metrics": {
            "train": {"accuracy": 0.95, "roc_auc": 0.99},
            "validation": {"accuracy": 0.92, "roc_auc": 0.97},
            "test": {"accuracy": 0.91, "roc_auc": 0.96},
            "current": {"accuracy": 0.81, "roc_auc": 0.90},
            "drift": {
                "max_psi": 1.41,
                "mean_psi": 0.52,
                "reference_rows": 1200,
                "current_rows": 600,
                "drifted_features": ["Support Calls"],
                "feature_drift": [
                    {
                        "feature": "Support Calls",
                        "feature_type": "numeric",
                        "severity": "drifted",
                        "psi": 1.41,
                        "reference_missing_rate": 0.0,
                        "current_missing_rate": 0.08,
                    }
                ],
            },
        },
    }

    context = build_dashboard_context(
        bundle=bundle,
        summary=summary,
        model_path=tmp_path / "model.pkl",
        summary_path=tmp_path / "observability_summary.json",
    )
    html = render_dashboard_html(context)

    assert "DriftGuard Dashboard" in html
    assert "Churn Monitoring Dashboard" in html
    assert "Max PSI" in html
    assert "Support Calls" in html
    assert "Alert Center" in html
    assert "Active alerts" in html
    assert "PSI Watch" in html
    assert "Historical Runs" in html
    assert "Model Registry" in html
    assert "model.pkl" in html
    assert "observability_summary.json" in html
