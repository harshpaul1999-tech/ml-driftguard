from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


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


def _int_value(value: Any) -> int | None:
    numeric = _numeric_value(value)
    if numeric is None:
        return None
    return int(numeric)


def _metric_from_sections(metrics: Mapping[str, Any], metric_name: str, *section_names: str) -> float | None:
    for section_name in section_names:
        section = _mapping_or_empty(metrics.get(section_name))
        value = _numeric_value(section.get(metric_name))
        if value is not None:
            return value
    return None


@dataclass
class HistoryEntry:
    id: int | None
    created_at: str
    stage_name: str
    run_name: str
    mlflow_run_id: str | None
    artifact_root: str | None
    report_dir: str | None
    active_alert_count: int
    highest_alert_severity: str
    drift_max_psi: float | None
    drift_mean_psi: float | None
    current_accuracy: float | None
    current_roc_auc: float | None
    current_f1: float | None
    current_balanced_accuracy: float | None
    retrain_recommended: bool | None
    retrain_promoted: bool | None
    payload_json: str

    def to_snapshot(self) -> dict[str, Any]:
        payload = json.loads(self.payload_json) if self.payload_json else {}
        return {
            "id": self.id,
            "created_at": self.created_at,
            "stage_name": self.stage_name,
            "run_name": self.run_name,
            "mlflow_run_id": self.mlflow_run_id,
            "artifact_root": self.artifact_root,
            "report_dir": self.report_dir,
            "active_alert_count": self.active_alert_count,
            "highest_alert_severity": self.highest_alert_severity,
            "drift_max_psi": self.drift_max_psi,
            "drift_mean_psi": self.drift_mean_psi,
            "current_accuracy": self.current_accuracy,
            "current_roc_auc": self.current_roc_auc,
            "current_f1": self.current_f1,
            "current_balanced_accuracy": self.current_balanced_accuracy,
            "retrain_recommended": self.retrain_recommended,
            "retrain_promoted": self.retrain_promoted,
            "payload": payload,
        }


class MetricsHistoryStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def _ensure_schema(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS observability_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    stage_name TEXT NOT NULL,
                    run_name TEXT NOT NULL,
                    mlflow_run_id TEXT,
                    artifact_root TEXT,
                    report_dir TEXT,
                    active_alert_count INTEGER NOT NULL DEFAULT 0,
                    highest_alert_severity TEXT NOT NULL DEFAULT 'info',
                    drift_max_psi REAL,
                    drift_mean_psi REAL,
                    current_accuracy REAL,
                    current_roc_auc REAL,
                    current_f1 REAL,
                    current_balanced_accuracy REAL,
                    retrain_recommended INTEGER,
                    retrain_promoted INTEGER,
                    payload_json TEXT NOT NULL
                )
                """
            )
            connection.commit()

    def _record_from_summary(self, summary: Mapping[str, Any]) -> HistoryEntry:
        metrics = _mapping_or_empty(summary.get("metrics"))
        drift_metrics = _mapping_or_empty(metrics.get("drift")) or _mapping_or_empty(summary.get("drift_summary"))
        alert_summary = _mapping_or_empty(summary.get("alert_summary"))

        return HistoryEntry(
            id=None,
            created_at=datetime.now(timezone.utc).isoformat(),
            stage_name=str(summary.get("stage_name") or "unknown"),
            run_name=str(summary.get("run_name") or "unknown"),
            mlflow_run_id=summary.get("run_id") or summary.get("mlflow_run_id"),
            artifact_root=summary.get("artifact_root"),
            report_dir=summary.get("report_dir"),
            active_alert_count=int(alert_summary.get("active_alert_count") or len(summary.get("alerts", []))),
            highest_alert_severity=str(alert_summary.get("highest_severity") or "info"),
            drift_max_psi=_numeric_value(drift_metrics.get("max_psi")),
            drift_mean_psi=_numeric_value(drift_metrics.get("mean_psi")),
            current_accuracy=_metric_from_sections(metrics, "accuracy", "current", "test", "validation", "train"),
            current_roc_auc=_metric_from_sections(metrics, "roc_auc", "current", "test", "validation", "train"),
            current_f1=_metric_from_sections(metrics, "f1", "current", "test", "validation", "train"),
            current_balanced_accuracy=_metric_from_sections(
                metrics,
                "balanced_accuracy",
                "current",
                "test",
                "validation",
                "train",
            ),
            retrain_recommended=summary.get("retrain_recommended"),
            retrain_promoted=summary.get("retrain_promoted"),
            payload_json=json.dumps(_json_safe(summary), sort_keys=True),
        )

    def append_observability(self, summary: Mapping[str, Any], *, limit: int = 10) -> dict[str, Any]:
        entry = self._record_from_summary(summary)
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO observability_runs (
                    created_at,
                    stage_name,
                    run_name,
                    mlflow_run_id,
                    artifact_root,
                    report_dir,
                    active_alert_count,
                    highest_alert_severity,
                    drift_max_psi,
                    drift_mean_psi,
                    current_accuracy,
                    current_roc_auc,
                    current_f1,
                    current_balanced_accuracy,
                    retrain_recommended,
                    retrain_promoted,
                    payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.created_at,
                    entry.stage_name,
                    entry.run_name,
                    entry.mlflow_run_id,
                    entry.artifact_root,
                    entry.report_dir,
                    entry.active_alert_count,
                    entry.highest_alert_severity,
                    entry.drift_max_psi,
                    entry.drift_mean_psi,
                    entry.current_accuracy,
                    entry.current_roc_auc,
                    entry.current_f1,
                    entry.current_balanced_accuracy,
                    int(entry.retrain_recommended) if entry.retrain_recommended is not None else None,
                    int(entry.retrain_promoted) if entry.retrain_promoted is not None else None,
                    entry.payload_json,
                ),
            )
            entry.id = int(cursor.lastrowid)
            connection.commit()
        return self.snapshot(limit=limit)

    def update_mlflow_run_id(self, entry_id: int, mlflow_run_id: str | None) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE observability_runs
                SET mlflow_run_id = ?
                WHERE id = ?
                """,
                (mlflow_run_id, entry_id),
            )
            connection.commit()

    def list_entries(self, *, limit: int = 10) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM observability_runs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [HistoryEntry(**dict(row)).to_snapshot() for row in rows]

    def count(self) -> int:
        with self._connect() as connection:
            row = connection.execute("SELECT COUNT(*) AS count FROM observability_runs").fetchone()
        return int(row["count"] if row is not None else 0)

    def snapshot(self, *, limit: int = 10) -> dict[str, Any]:
        recent_runs = self.list_entries(limit=limit)
        chronological = list(reversed(recent_runs))
        trend_series = {
            metric: [
                {
                    "label": entry["run_name"],
                    "created_at": entry["created_at"],
                    "stage_name": entry["stage_name"],
                    "value": entry.get(metric),
                }
                for entry in chronological
                if entry.get(metric) is not None
            ]
            for metric in (
                "current_accuracy",
                "current_roc_auc",
                "current_f1",
                "current_balanced_accuracy",
                "drift_max_psi",
                "drift_mean_psi",
                "active_alert_count",
            )
        }
        return {
            "store_path": str(self.path),
            "entry_count": self.count(),
            "recent_runs": recent_runs,
            "latest_run": recent_runs[0] if recent_runs else None,
            "trend_series": trend_series,
        }


def load_history_snapshot(path: str | Path, *, limit: int = 10) -> dict[str, Any] | None:
    source = Path(path).expanduser().resolve()
    if not source.exists():
        return None
    return MetricsHistoryStore(source).snapshot(limit=limit)
