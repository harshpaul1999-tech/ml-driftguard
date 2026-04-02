from __future__ import annotations

from pathlib import Path

import pandas as pd

from driftguard.observability import load_observability_summary, record_observability


def test_record_observability_writes_summary_without_optional_dependencies(
    tmp_path: Path,
    monkeypatch,
) -> None:
    for key in [
        "DRIFTGUARD_ALERT_WEBHOOK_URL",
        "DRIFTGUARD_SLACK_WEBHOOK_URL",
        "DRIFTGUARD_ALERT_EMAIL_TO",
        "DRIFTGUARD_ALERT_EMAIL_FROM",
        "DRIFTGUARD_SMTP_HOST",
        "DRIFTGUARD_SMTP_USERNAME",
        "DRIFTGUARD_SMTP_PASSWORD",
    ]:
        monkeypatch.delenv(key, raising=False)

    reference = pd.DataFrame(
        {
            "Age": [25, 31, 42, 36],
            "Gender": ["Female", "Male", "Female", "Male"],
            "Tenure": [2, 8, 14, 9],
            "Usage Frequency": [10, 8, 6, 7],
            "Support Calls": [1, 2, 0, 1],
            "Payment Delay": [0, 1, 0, 2],
            "Subscription Type": ["Basic", "Standard", "Premium", "Standard"],
            "Contract Length": ["Monthly", "Annual", "Quarterly", "Annual"],
            "Total Spend": [120.0, 450.0, 900.0, 650.0],
            "Last Interaction": [3, 5, 4, 6],
        }
    )
    current = reference.copy()
    current["Support Calls"] = [3, 4, 1, 2]

    reference_eval = reference.copy()
    reference_eval["Churn"] = [0, 0, 1, 1]
    reference_eval["prediction_probability"] = [0.15, 0.35, 0.72, 0.81]
    reference_eval["prediction"] = [0, 0, 1, 1]

    current_eval = current.copy()
    current_eval["Churn"] = [0, 1, 1, 1]
    current_eval["prediction_probability"] = [0.22, 0.58, 0.84, 0.91]
    current_eval["prediction"] = [0, 1, 1, 1]

    result = record_observability(
        artifact_root=tmp_path / "artifacts",
        report_dir=tmp_path / "artifacts" / "reports",
        stage_name="test_stage",
        run_name="test run",
        metrics={"train": {"accuracy": 0.95}, "test": {"accuracy": 0.88}},
        params={
            "project_name": "DriftGuard",
            "feature_count": 10,
            "drift_threshold": 0.05,
            "performance_drop_threshold": 0.05,
        },
        tags={"stage": "test"},
        artifact_paths={"model": tmp_path / "artifacts" / "model.pkl"},
        numeric_features=[
            "Age",
            "Tenure",
            "Usage Frequency",
            "Support Calls",
            "Payment Delay",
            "Total Spend",
            "Last Interaction",
        ],
        categorical_features=["Gender", "Subscription Type", "Contract Length"],
        drift_reference_frame=reference,
        drift_current_frame=current,
        classification_reference_frame=reference_eval,
        classification_current_frame=current_eval,
        classification_target_column="Churn",
        classification_prediction_column="prediction",
        classification_probability_column="prediction_probability",
        experiment_name="DriftGuard::test",
    )

    assert result.summary_path.exists()
    summary = load_observability_summary(result.summary_path)
    assert summary is not None
    assert summary["stage_name"] == "test_stage"
    assert summary["mlflow_available"] is False
    assert summary["evidently_available"] is False
    assert summary["artifact_paths"]["model"] == str((tmp_path / "artifacts" / "model.pkl").resolve())
    assert summary["alerts"]
    assert summary["alert_summary"]["active_alert_count"] >= 1
    assert summary["history_store_path"] == str((tmp_path / "artifacts" / "history" / "observability.sqlite").resolve())
    assert summary["history"]["entry_count"] >= 1
    assert summary["history"]["latest_run"]["stage_name"] == "test_stage"
