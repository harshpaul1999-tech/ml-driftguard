from __future__ import annotations

from pathlib import Path

from driftguard.history import MetricsHistoryStore, load_history_snapshot


def test_history_store_appends_and_snapshots(tmp_path: Path) -> None:
    store = MetricsHistoryStore(tmp_path / "history.sqlite")
    snapshot = store.append_observability(
        {
            "stage_name": "train",
            "run_name": "demo-run",
            "run_id": "run-123",
            "artifact_root": tmp_path / "artifacts",
            "report_dir": tmp_path / "artifacts" / "reports",
            "metrics": {
                "current": {"accuracy": 0.91, "roc_auc": 0.93, "f1": 0.89, "balanced_accuracy": 0.9},
                "drift": {"max_psi": 0.31, "mean_psi": 0.11},
            },
            "alert_summary": {"active_alert_count": 2, "highest_severity": "critical"},
            "retrain_recommended": True,
            "retrain_promoted": False,
        },
        limit=5,
    )

    assert snapshot["entry_count"] == 1
    assert snapshot["latest_run"]["stage_name"] == "train"
    assert snapshot["latest_run"]["current_accuracy"] == 0.91
    loaded = load_history_snapshot(store.path)
    assert loaded is not None
    assert loaded["recent_runs"][0]["run_name"] == "demo-run"

    latest_id = snapshot["latest_run"]["id"]
    store.update_mlflow_run_id(latest_id, "run-456")
    updated = load_history_snapshot(store.path)
    assert updated is not None
    assert updated["latest_run"]["mlflow_run_id"] == "run-456"
