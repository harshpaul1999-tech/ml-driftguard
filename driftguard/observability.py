from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .alerts import build_alert_report
from .history import MetricsHistoryStore


@dataclass
class ObservabilityResult:
    artifact_root: Path
    report_dir: Path
    summary_path: Path
    alerts_path: Path | None
    history_store_path: Path | None
    stage_name: str
    run_name: str
    mlflow_available: bool
    evidently_available: bool
    tracking_uri: str | None
    experiment_name: str | None
    run_id: str | None
    data_drift_html_path: Path | None = None
    data_drift_json_path: Path | None = None
    classification_html_path: Path | None = None
    classification_json_path: Path | None = None
    artifact_paths: dict[str, Path] = field(default_factory=dict)
    metrics: dict[str, object] = field(default_factory=dict)
    params: dict[str, object] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)
    alerts: list[dict[str, Any]] = field(default_factory=list)
    alert_summary: dict[str, Any] = field(default_factory=dict)
    alert_delivery: dict[str, Any] = field(default_factory=dict)
    history: dict[str, Any] = field(default_factory=dict)
    model_registry: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(asdict(self))


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return value


def _flatten_metrics(metrics: Mapping[str, Any], prefix: str = "") -> dict[str, float]:
    flattened: dict[str, float] = {}
    for key, value in metrics.items():
        metric_name = f"{prefix}{key}" if not prefix else f"{prefix}.{key}"
        if isinstance(value, Mapping):
            flattened.update(_flatten_metrics(value, prefix=metric_name))
            continue
        if value is None:
            continue
        if isinstance(value, bool):
            flattened[metric_name] = float(value)
            continue
        if isinstance(value, (int, float, np.integer, np.floating)):
            numeric = float(value)
            if np.isfinite(numeric):
                flattened[metric_name] = numeric
    return flattened


def _flatten_params(params: Mapping[str, Any] | None) -> dict[str, str]:
    if not params:
        return {}
    flattened: dict[str, str] = {}
    for key, value in params.items():
        if isinstance(value, Mapping):
            flattened[key] = json.dumps(_json_safe(value), sort_keys=True)
        elif isinstance(value, (list, tuple, set)):
            flattened[key] = json.dumps(_json_safe(list(value)), sort_keys=True)
        elif isinstance(value, Path):
            flattened[key] = str(value)
        else:
            flattened[key] = str(value)
    return flattened


def _import_mlflow() -> Any | None:
    try:
        import mlflow
    except ImportError:
        return None
    return mlflow


def _import_evidently() -> dict[str, Any] | None:
    try:
        from evidently import BinaryClassification, DataDefinition, Dataset, Report
        from evidently.presets import ClassificationPreset, DataDriftPreset
    except Exception:
        return None
    return {
        "BinaryClassification": BinaryClassification,
        "DataDefinition": DataDefinition,
        "Dataset": Dataset,
        "Report": Report,
        "ClassificationPreset": ClassificationPreset,
        "DataDriftPreset": DataDriftPreset,
    }


def _build_dataset(
    frame: pd.DataFrame,
    *,
    numeric_features: list[str],
    categorical_features: list[str],
    target_column: str | None = None,
    prediction_column: str | None = None,
    prediction_probability_column: str | None = None,
) -> Any:
    evidently = _import_evidently()
    if evidently is None:
        raise RuntimeError("Evidently is not installed.")

    data_definition_kwargs: dict[str, Any] = {
        "numerical_columns": list(numeric_features),
        "categorical_columns": list(categorical_features),
    }

    if target_column is not None or prediction_column is not None or prediction_probability_column is not None:
        categorical = list(categorical_features)
        for column in (target_column, prediction_column):
            if column and column not in categorical:
                categorical.append(column)
        numerical = list(numeric_features)
        if prediction_probability_column and prediction_probability_column not in numerical:
            numerical.append(prediction_probability_column)

        data_definition_kwargs = {
            "numerical_columns": numerical,
            "categorical_columns": categorical,
            "classification": [
                evidently["BinaryClassification"](
                    target=target_column or "target",
                    prediction_labels=prediction_column,
                    prediction_probas=prediction_probability_column,
                )
            ],
        }

    data_definition = evidently["DataDefinition"](**data_definition_kwargs)
    return evidently["Dataset"].from_pandas(frame, data_definition=data_definition)


def _save_report_snapshot(report_snapshot: Any, html_path: Path, json_path: Path) -> None:
    html_path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(report_snapshot, "save_html"):
        report_snapshot.save_html(str(html_path))
    else:  # pragma: no cover - defensive fallback
        html_path.write_text("<html><body><p>Evidently HTML export unavailable.</p></body></html>")

    if hasattr(report_snapshot, "save_json"):
        report_snapshot.save_json(str(json_path))
    elif hasattr(report_snapshot, "dict"):  # pragma: no cover - defensive fallback
        json_path.write_text(json.dumps(_json_safe(report_snapshot.dict()), indent=2, sort_keys=True))
    else:  # pragma: no cover - defensive fallback
        json_path.write_text(json.dumps({}, indent=2, sort_keys=True))


def _build_drift_report(
    *,
    report_dir: Path,
    stage_name: str,
    reference_frame: pd.DataFrame,
    current_frame: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> tuple[Path | None, Path | None, list[str]]:
    notes: list[str] = []
    evidently = _import_evidently()
    if evidently is None:
        notes.append("Evidently is not installed; data drift report skipped.")
        return None, None, notes

    if reference_frame.empty or current_frame.empty:
        notes.append("Data drift report skipped because one of the input frames is empty.")
        return None, None, notes

    try:
        reference_dataset = _build_dataset(
            reference_frame,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
        )
        current_dataset = _build_dataset(
            current_frame,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
        )
        report = evidently["Report"]([evidently["DataDriftPreset"]()])
        report_snapshot = report.run(current_dataset, reference_dataset)
        output_dir = report_dir / "evidently"
        html_path = output_dir / f"{stage_name}_data_drift.html"
        json_path = output_dir / f"{stage_name}_data_drift.json"
        _save_report_snapshot(report_snapshot, html_path, json_path)
        return html_path, json_path, notes
    except Exception as exc:  # pragma: no cover - defensive fallback
        notes.append(f"Data drift report generation failed: {exc}")
        return None, None, notes


def _build_classification_report(
    *,
    report_dir: Path,
    stage_name: str,
    reference_frame: pd.DataFrame,
    current_frame: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    target_column: str,
    prediction_column: str,
    prediction_probability_column: str | None = None,
) -> tuple[Path | None, Path | None, list[str]]:
    notes: list[str] = []
    evidently = _import_evidently()
    if evidently is None:
        notes.append("Evidently is not installed; classification report skipped.")
        return None, None, notes

    required_columns = {target_column, prediction_column}
    if prediction_probability_column:
        required_columns.add(prediction_probability_column)

    if reference_frame.empty or current_frame.empty:
        notes.append("Classification report skipped because one of the input frames is empty.")
        return None, None, notes
    if not required_columns.issubset(reference_frame.columns) or not required_columns.issubset(current_frame.columns):
        notes.append("Classification report skipped because one of the required columns is missing.")
        return None, None, notes

    try:
        reference_dataset = _build_dataset(
            reference_frame,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            target_column=target_column,
            prediction_column=prediction_column,
            prediction_probability_column=prediction_probability_column,
        )
        current_dataset = _build_dataset(
            current_frame,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            target_column=target_column,
            prediction_column=prediction_column,
            prediction_probability_column=prediction_probability_column,
        )
        report = evidently["Report"]([evidently["ClassificationPreset"]()])
        report_snapshot = report.run(current_dataset, reference_dataset)
        output_dir = report_dir / "evidently"
        html_path = output_dir / f"{stage_name}_classification.html"
        json_path = output_dir / f"{stage_name}_classification.json"
        _save_report_snapshot(report_snapshot, html_path, json_path)
        return html_path, json_path, notes
    except Exception as exc:  # pragma: no cover - defensive fallback
        notes.append(f"Classification report generation failed: {exc}")
        return None, None, notes


def load_observability_summary(path: str | Path) -> dict[str, Any] | None:
    source = Path(path).expanduser().resolve()
    if not source.exists():
        return None
    return json.loads(source.read_text())


def record_observability(
    *,
    artifact_root: str | Path,
    report_dir: str | Path,
    stage_name: str,
    run_name: str,
    metrics: Mapping[str, Any] | None = None,
    params: Mapping[str, Any] | None = None,
    tags: Mapping[str, str] | None = None,
    artifact_paths: Mapping[str, str | Path | None] | None = None,
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    drift_reference_frame: pd.DataFrame | None = None,
    drift_current_frame: pd.DataFrame | None = None,
    classification_reference_frame: pd.DataFrame | None = None,
    classification_current_frame: pd.DataFrame | None = None,
    classification_target_column: str | None = None,
    classification_prediction_column: str = "prediction",
    classification_probability_column: str | None = "prediction_probability",
    experiment_name: str | None = None,
    tracking_uri: str | Path | None = None,
    history_limit: int = 10,
    model_registry: Mapping[str, Any] | None = None,
) -> ObservabilityResult:
    resolved_artifact_root = Path(artifact_root).expanduser().resolve()
    resolved_report_dir = Path(report_dir).expanduser().resolve()
    resolved_report_dir.mkdir(parents=True, exist_ok=True)

    report_notes: list[str] = []
    mlflow_available = _import_mlflow() is not None
    evidently_available = _import_evidently() is not None

    drift_html_path = drift_json_path = None
    classification_html_path = classification_json_path = None
    alert_report = build_alert_report(
        stage_name=stage_name,
        run_name=run_name,
        metrics=metrics or {},
        params=params or {},
        report_dir=resolved_report_dir,
    )
    report_notes.extend(alert_report.notes)

    if drift_reference_frame is not None and drift_current_frame is not None:
        drift_html_path, drift_json_path, drift_notes = _build_drift_report(
            report_dir=resolved_report_dir,
            stage_name=stage_name,
            reference_frame=drift_reference_frame,
            current_frame=drift_current_frame,
            numeric_features=list(numeric_features or []),
            categorical_features=list(categorical_features or []),
        )
        report_notes.extend(drift_notes)

    if (
        classification_reference_frame is not None
        and classification_current_frame is not None
        and classification_target_column is not None
    ):
        classification_html_path, classification_json_path, classification_notes = _build_classification_report(
            report_dir=resolved_report_dir,
            stage_name=stage_name,
            reference_frame=classification_reference_frame,
            current_frame=classification_current_frame,
            numeric_features=list(numeric_features or []),
            categorical_features=list(categorical_features or []),
            target_column=classification_target_column,
            prediction_column=classification_prediction_column,
            prediction_probability_column=classification_probability_column,
        )
        report_notes.extend(classification_notes)

    flattened_metrics = _flatten_metrics(metrics or {})
    flattened_params = _flatten_params(params)
    flattened_tags = {str(key): str(value) for key, value in (tags or {}).items()}
    resolved_artifact_paths = {
        str(label): Path(path).expanduser().resolve()
        for label, path in (artifact_paths or {}).items()
        if path is not None
    }
    if alert_report.report_path is not None:
        resolved_artifact_paths["alerts"] = alert_report.report_path

    history_store_path = resolved_artifact_root / "history" / "observability.sqlite"
    registry_payload = _json_safe(model_registry or {})
    registry_store_path = None
    if isinstance(registry_payload, Mapping):
        registry_store_path = registry_payload.get("store_path") or registry_payload.get("registry_store_path")
        if isinstance(registry_store_path, str):
            registry_store_path = str(Path(registry_store_path).expanduser().resolve())

    tracking_uri_value: str | None
    if tracking_uri is not None:
        tracking_uri_value = str(tracking_uri)
    else:
        tracking_uri_value = os.environ.get("MLFLOW_TRACKING_URI") or str(resolved_artifact_root / "mlruns")

    run_id: str | None = None
    summary = ObservabilityResult(
        artifact_root=resolved_artifact_root,
        report_dir=resolved_report_dir,
        summary_path=resolved_report_dir / "observability_summary.json",
        alerts_path=alert_report.report_path,
        history_store_path=history_store_path,
        stage_name=stage_name,
        run_name=run_name,
        mlflow_available=mlflow_available,
        evidently_available=evidently_available,
        tracking_uri=tracking_uri_value,
        experiment_name=experiment_name,
        run_id=run_id,
        data_drift_html_path=drift_html_path,
        data_drift_json_path=drift_json_path,
        classification_html_path=classification_html_path,
        classification_json_path=classification_json_path,
        artifact_paths=resolved_artifact_paths,
        metrics=_json_safe(metrics or {}),
        params=_json_safe(params or {}),
        tags=flattened_tags,
        alerts=alert_report.alerts,
        alert_summary=alert_report.alert_summary,
        alert_delivery=alert_report.alert_delivery,
        history={},
        model_registry=registry_payload if isinstance(registry_payload, dict) else {},
        notes=report_notes,
    )

    history_store = MetricsHistoryStore(history_store_path)
    history_snapshot = {
        "store_path": str(history_store_path),
        "entry_count": 0,
        "recent_runs": [],
        "latest_run": None,
        "trend_series": {},
    }
    try:
        history_snapshot = history_store.append_observability(summary.to_dict(), limit=history_limit)
        resolved_artifact_paths["history_store"] = history_store_path
    except Exception as exc:  # pragma: no cover - defensive fallback
        report_notes.append(f"History store update failed: {exc}")

    summary.history = history_snapshot
    if registry_store_path is not None:
        resolved_artifact_paths["model_registry"] = Path(registry_store_path)
    summary.artifact_paths = resolved_artifact_paths

    mlflow = _import_mlflow()
    if mlflow is None:
        report_notes.append("MLflow is not installed; tracking was skipped.")
    else:
        run_id: str | None = None
        try:
            from mlflow.tracking import MlflowClient

            if experiment_name is None:
                experiment_name = f"DriftGuard::{stage_name}"
            client = MlflowClient(tracking_uri=tracking_uri_value)
            experiment = client.get_experiment_by_name(experiment_name)
            if experiment is None:
                experiment_id = client.create_experiment(experiment_name)
            else:
                experiment_id = experiment.experiment_id

            run = client.create_run(
                experiment_id,
                tags={"mlflow.runName": run_name, **flattened_tags},
            )
            run_id = run.info.run_id
            summary.run_id = run_id

            mlflow_warnings: list[str] = []
            for key, value in flattened_params.items():
                try:
                    client.log_param(run_id, key, value)
                except Exception as exc:  # pragma: no cover - defensive fallback
                    mlflow_warnings.append(f"param {key}: {exc}")
            for key, value in flattened_metrics.items():
                try:
                    client.log_metric(run_id, key, value)
                except Exception as exc:  # pragma: no cover - defensive fallback
                    mlflow_warnings.append(f"metric {key}: {exc}")
            for label, path in resolved_artifact_paths.items():
                try:
                    if path.is_dir():
                        client.log_artifacts(run_id, str(path), artifact_path=label)
                    elif path.exists():
                        client.log_artifact(run_id, str(path), artifact_path=label)
                except Exception as exc:  # pragma: no cover - defensive fallback
                    mlflow_warnings.append(f"artifact {label}: {exc}")
            try:
                client.set_terminated(run_id, status="FINISHED")
            except Exception as exc:  # pragma: no cover - defensive fallback
                mlflow_warnings.append(f"termination: {exc}")
            if mlflow_warnings:
                report_notes.append(f"MLflow tracking warnings: {'; '.join(mlflow_warnings)}")
        except Exception as exc:  # pragma: no cover - defensive fallback
            if run_id is not None:
                try:
                    from mlflow.tracking import MlflowClient

                    client = MlflowClient(tracking_uri=tracking_uri_value)
                    client.set_terminated(run_id, status="FAILED")
                except Exception:
                    pass
            report_notes.append(f"MLflow tracking failed during run creation: {exc}")

    summary.run_id = run_id
    summary.experiment_name = experiment_name
    latest_run = history_snapshot.get("latest_run") if isinstance(history_snapshot, Mapping) else None
    if run_id and isinstance(latest_run, Mapping):
        latest_run_id = latest_run.get("id")
        if isinstance(latest_run_id, int):
            try:
                history_store.update_mlflow_run_id(latest_run_id, run_id)
                history_snapshot = history_store.snapshot(limit=history_limit)
            except Exception as exc:  # pragma: no cover - defensive fallback
                report_notes.append(f"History run id update failed: {exc}")
    summary.history = history_snapshot
    summary.summary_path.write_text(json.dumps(summary.to_dict(), indent=2, sort_keys=True))
    return summary
