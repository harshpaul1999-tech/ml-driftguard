from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from .config import load_config
from .dashboard import build_dashboard_context, render_dashboard_html
from .data import load_frame
from .model import ModelBundle
from .observability import load_observability_summary
from .history import load_history_snapshot
from .train import train_from_dataframe
from .versioning import load_registry_snapshot


# Fallback request schema used when no model bundle is available yet.
CHURN_API_FEATURES: list[tuple[str, str]] = [
    ("age", "Age"),
    ("gender", "Gender"),
    ("tenure", "Tenure"),
    ("usage_frequency", "Usage Frequency"),
    ("support_calls", "Support Calls"),
    ("payment_delay", "Payment Delay"),
    ("subscription_type", "Subscription Type"),
    ("contract_length", "Contract Length"),
    ("total_spend", "Total Spend"),
    ("last_interaction", "Last Interaction"),
]


def _resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def load_bundle(model_path: str | Path) -> ModelBundle | None:
    path = _resolve_path(model_path)
    if not path.exists():
        return None
    return ModelBundle.load(path)


def _payload_to_mapping(payload: Any) -> dict[str, Any]:
    if isinstance(payload, Mapping):
        return dict(payload)
    if hasattr(payload, "model_dump"):
        return dict(payload.model_dump())
    if hasattr(payload, "dict"):
        return dict(payload.dict())
    raise TypeError("Prediction payload must behave like a mapping.")


def _prediction_feature_specs(bundle: ModelBundle | None) -> list[tuple[str, type, Any]]:
    metadata = bundle.metadata if bundle is not None and isinstance(bundle.metadata, Mapping) else {}
    numeric_features = [str(name) for name in metadata.get("numeric_features") or []]
    categorical_features = [str(name) for name in metadata.get("categorical_features") or []]

    if numeric_features or categorical_features:
        specs: list[tuple[str, type, Any]] = []
        specs.extend((name, float, None) for name in numeric_features)
        specs.extend((name, str, None) for name in categorical_features)
        return specs

    fallback_specs: list[tuple[str, type, Any]] = []
    for api_name, model_name in CHURN_API_FEATURES:
        annotation: type = float if api_name not in {"gender", "subscription_type", "contract_length"} else str
        fallback_specs.append((api_name, annotation, model_name))
    return fallback_specs


def _prediction_frame_from_mapping(payload: Mapping[str, Any], feature_names: list[str]) -> pd.DataFrame:
    resolved = {}
    for feature_name in feature_names:
        if feature_name not in payload:
            raise KeyError(f"Missing required feature: {feature_name}")
        resolved[feature_name] = payload[feature_name]
    return pd.DataFrame([resolved], columns=feature_names)


def _summary_path_for_model(model_path: Path) -> Path:
    return model_path.parent / "reports" / "observability_summary.json"


def _mapping_or_empty(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _load_monitoring_summary(model_path: Path) -> dict[str, Any] | None:
    try:
        return load_observability_summary(_summary_path_for_model(model_path))
    except (OSError, ValueError):
        return None


def _load_history_summary(model_path: Path) -> dict[str, Any] | None:
    summary = _load_monitoring_summary(model_path)
    if summary:
        history = summary.get("history")
        if isinstance(history, Mapping) and history:
            return dict(history)
    try:
        return load_history_snapshot(model_path.parent / "history" / "observability.sqlite")
    except (OSError, ValueError):
        return None


def _load_registry_summary(model_path: Path) -> dict[str, Any] | None:
    summary = _load_monitoring_summary(model_path)
    if summary:
        registry = summary.get("model_registry")
        if isinstance(registry, Mapping) and registry:
            return dict(registry)
    try:
        return load_registry_snapshot(model_path.parent / "registry" / "model_registry.sqlite")
    except (OSError, ValueError):
        return None


def _severity_to_prometheus_value(severity: str | None) -> int:
    normalized = str(severity or "info").lower()
    if normalized == "critical":
        return 2
    if normalized == "warning":
        return 1
    return 0


def _build_prometheus_metrics(
    *,
    bundle: ModelBundle | None,
    summary: dict[str, Any] | None,
    history: dict[str, Any] | None,
    registry: dict[str, Any] | None,
) -> str:
    lines = [
        "# HELP driftguard_model_loaded 1 if the model bundle is available.",
        "# TYPE driftguard_model_loaded gauge",
        f"driftguard_model_loaded {1 if bundle else 0}",
    ]
    if summary:
        alert_summary = _mapping_or_empty(summary.get("alert_summary"))
        metrics_summary = _mapping_or_empty(summary.get("metrics", {}))
        drift_summary = _mapping_or_empty(metrics_summary.get("drift"))
        current_metrics = _mapping_or_empty(metrics_summary.get("current"))
        lines.extend(
            [
                "# HELP driftguard_active_alerts Active alerts in the latest observability snapshot.",
                "# TYPE driftguard_active_alerts gauge",
                f"driftguard_active_alerts {int(alert_summary.get('active_alert_count') or 0)}",
                "# HELP driftguard_alert_severity Prometheus severity encoding: 0=info, 1=warning, 2=critical.",
                "# TYPE driftguard_alert_severity gauge",
                f'driftguard_alert_severity{{severity="{str(alert_summary.get("highest_severity") or "info")}"}} {_severity_to_prometheus_value(alert_summary.get("highest_severity"))}',
            ]
        )
        for metric_name in ("max_psi", "mean_psi"):
            value = drift_summary.get(metric_name)
            if isinstance(value, (int, float)):
                lines.append(f"driftguard_drift_{metric_name} {float(value)}")
        for metric_name in ("accuracy", "roc_auc", "f1", "balanced_accuracy"):
            value = current_metrics.get(metric_name)
            if isinstance(value, (int, float)):
                lines.append(f"driftguard_current_{metric_name} {float(value)}")
        lines.append(f"driftguard_retrain_promoted {1 if summary.get('retrain_promoted') else 0}")
        lines.append(f"driftguard_retrain_recommended {1 if summary.get('retrain_recommended') else 0}")
    if history:
        lines.append("# HELP driftguard_history_entry_count Number of stored observability runs.")
        lines.append("# TYPE driftguard_history_entry_count gauge")
        lines.append(f"driftguard_history_entry_count {int(history.get('entry_count') or 0)}")
    if registry:
        lines.append("# HELP driftguard_model_version_count Number of stored model versions.")
        lines.append("# TYPE driftguard_model_version_count gauge")
        lines.append(f"driftguard_model_version_count {int(registry.get('entry_count') or 0)}")
    return "\n".join(lines) + "\n"


def _bootstrap_model(
    *,
    model_path: Path,
    bootstrap_config: str | Path,
) -> Path:
    if model_path.exists():
        return model_path
    config = load_config(bootstrap_config)
    config.model_path = str(model_path)
    data_path = config.resolve(config.data_path)
    frame = load_frame(data_path, parse_dates=[config.timestamp_column] if config.timestamp_column else None)
    train_from_dataframe(frame, config)
    if not model_path.exists():
        raise FileNotFoundError(f"Bootstrap training did not create the model bundle at {model_path}")
    return model_path


def _build_prediction_payload(
    bundle: ModelBundle,
    payload: Mapping[str, Any],
    *,
    threshold: float,
    feature_names: list[str],
) -> dict[str, Any]:
    frame = _prediction_frame_from_mapping(payload, feature_names)
    probability = float(bundle.predict_proba(frame)[0])
    prediction = int(probability >= threshold)
    return {
        "prediction": prediction,
        "probability": probability,
        "threshold": threshold,
    }


def _build_batch_predictions(
    bundle: ModelBundle,
    records: list[Mapping[str, Any]],
    *,
    threshold: float,
    feature_names: list[str],
) -> list[dict[str, Any]]:
    if not records:
        return []
    rows: list[dict[str, Any]] = []
    frames = []
    for record in records:
        frame = _prediction_frame_from_mapping(record, feature_names)
        frames.append(frame)
        rows.append(record)
    batch_frame = pd.concat(frames, ignore_index=True)
    probabilities = bundle.predict_proba(batch_frame)
    output: list[dict[str, Any]] = []
    for index, (record, probability) in enumerate(zip(rows, probabilities)):
        probability_value = float(probability)
        output.append(
            {
                "index": index,
                "prediction": int(probability_value >= threshold),
                "probability": probability_value,
            }
        )
    return output


def create_app(
    model_path: str | Path = "artifacts/customer_churn/model.pkl",
    probability_threshold: float = 0.5,
):
    try:
        from fastapi import Body, FastAPI, HTTPException
        from fastapi.responses import HTMLResponse, PlainTextResponse
        from pydantic import BaseModel, ConfigDict, Field, create_model
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "FastAPI is not installed. Install the api extra to enable the prediction service."
        ) from exc

    app = FastAPI(
        title="DriftGuard Churn API",
        version="0.2.0",
        description="FastAPI service for churn predictions, batch scoring, and model monitoring.",
    )
    bundle = load_bundle(model_path)
    resolved_model_path = _resolve_path(model_path)
    summary_path = _summary_path_for_model(resolved_model_path)
    prediction_feature_specs = _prediction_feature_specs(bundle)

    class PredictionRequestBase(BaseModel):
        model_config = ConfigDict(extra="forbid")

    prediction_fields: dict[str, tuple[type, Any]] = {}
    for feature_name, annotation, extra in prediction_feature_specs:
        if annotation is float:
            prediction_fields[feature_name] = (float, Field(..., ge=0))
        elif annotation is str:
            prediction_fields[feature_name] = (str, Field(..., min_length=1))
        else:  # pragma: no cover - defensive fallback
            prediction_fields[feature_name] = (annotation, Field(...))

    ChurnFeatures = create_model(  # type: ignore[assignment]
        "ChurnFeatures",
        __base__=PredictionRequestBase,
        **prediction_fields,
    )
    BatchPredictionRequest = create_model(  # type: ignore[assignment]
        "BatchPredictionRequest",
        __base__=PredictionRequestBase,
        records=(list[ChurnFeatures], Field(..., min_length=1)),
    )
    prediction_feature_names = list(prediction_fields.keys())

    app.state.model_bundle = bundle
    app.state.model_path = resolved_model_path
    app.state.observability_summary_path = summary_path

    def _render_dashboard() -> str:
        summary = _load_monitoring_summary(resolved_model_path)
        context = build_dashboard_context(
            bundle=bundle,
            summary=summary,
            model_path=resolved_model_path,
            summary_path=summary_path,
        )
        return render_dashboard_html(context)

    @app.get("/", include_in_schema=False, response_class=HTMLResponse)
    @app.get("/dashboard", response_class=HTMLResponse)
    def dashboard() -> HTMLResponse:
        return HTMLResponse(content=_render_dashboard())

    @app.get("/health")
    def health() -> dict[str, object]:
        summary = _load_monitoring_summary(resolved_model_path)
        alert_summary = _mapping_or_empty(summary.get("alert_summary")) if summary else {}
        alert_delivery = _mapping_or_empty(summary.get("alert_delivery")) if summary else {}
        history = _mapping_or_empty(summary.get("history")) if summary else {}
        registry = _mapping_or_empty(summary.get("model_registry")) if summary else {}
        active_channels = alert_delivery.get("active_channels") if summary else []
        if not isinstance(active_channels, list):
            active_channels = list(_mapping_or_empty(alert_delivery.get("channels")).keys()) if summary else []
        return {
            "status": "ok" if bundle else "missing_model",
            "model_loaded": bool(bundle),
            "model_path": str(resolved_model_path),
            "observability_summary_path": str(summary_path),
            "observability_available": bool(summary),
            "mlflow_run_id": summary.get("run_id") if summary else None,
            "active_alerts": alert_summary.get("active_alert_count", 0) if summary else 0,
            "highest_alert_severity": alert_summary.get("highest_severity") if summary else None,
            "alert_channels": active_channels,
            "history_store_path": history.get("store_path") if summary else None,
            "history_entries": history.get("entry_count", 0) if summary else 0,
            "registry_store_path": registry.get("store_path") if summary else None,
            "registry_versions": registry.get("entry_count", 0) if summary else 0,
        }

    @app.post("/predict")
    def predict(payload: dict[str, Any] = Body(...)) -> dict[str, object]:
        if bundle is None:
            raise HTTPException(status_code=503, detail="Model bundle is not available yet.")
        validated = ChurnFeatures.model_validate(payload)
        mapping = _payload_to_mapping(validated)
        return _build_prediction_payload(
            bundle,
            mapping,
            threshold=probability_threshold,
            feature_names=prediction_feature_names,
        )

    @app.post("/predict/batch")
    def predict_batch(payload: dict[str, Any] = Body(...)) -> dict[str, object]:
        if bundle is None:
            raise HTTPException(status_code=503, detail="Model bundle is not available yet.")
        validated = BatchPredictionRequest.model_validate(payload)
        records = [_payload_to_mapping(record) for record in validated.records]
        predictions = _build_batch_predictions(
            bundle,
            records,
            threshold=probability_threshold,
            feature_names=prediction_feature_names,
        )
        probabilities = [item["probability"] for item in predictions]
        return {
            "count": len(predictions),
            "threshold": probability_threshold,
            "predictions": predictions,
            "summary": {
                "mean_probability": float(sum(probabilities) / len(probabilities)) if probabilities else None,
                "max_probability": float(max(probabilities)) if probabilities else None,
                "min_probability": float(min(probabilities)) if probabilities else None,
                "positive_rate": float(
                    sum(item["prediction"] for item in predictions) / len(predictions)
                )
                if predictions
                else None,
            },
        }

    @app.get("/metadata")
    def metadata() -> dict[str, object]:
        summary = _load_monitoring_summary(resolved_model_path)
        alert_summary = _mapping_or_empty(summary.get("alert_summary")) if summary else {}
        alert_delivery = _mapping_or_empty(summary.get("alert_delivery")) if summary else {}
        history = _mapping_or_empty(summary.get("history")) if summary else {}
        registry = _mapping_or_empty(summary.get("model_registry")) if summary else {}
        if bundle is None:
            return {
                "loaded": False,
                "model_path": str(resolved_model_path),
                "observability_summary_path": str(summary_path),
                "observability": summary,
                "alert_summary": alert_summary,
                "alert_delivery": alert_delivery,
                "history": history,
                "model_registry": registry,
            }
        return {
            "loaded": True,
            "target_column": bundle.target_column,
            "feature_count": len(bundle.feature_columns),
            "features": bundle.feature_columns,
            "metrics": bundle.metrics,
            "metadata": bundle.metadata,
            "model_path": str(resolved_model_path),
            "observability_summary_path": str(summary_path),
            "observability": summary,
            "alert_summary": alert_summary,
            "alert_delivery": alert_delivery,
            "history": history,
            "model_registry": registry,
        }

    @app.get("/monitoring")
    def monitoring() -> dict[str, object]:
        summary = _load_monitoring_summary(resolved_model_path)
        if summary is None:
            return {
                "loaded": False,
                "observability_summary_path": str(summary_path),
            }
        return {
            "loaded": True,
            "observability_summary_path": str(summary_path),
            "observability": summary,
        }

    @app.get("/history")
    def history() -> dict[str, object]:
        summary = _load_monitoring_summary(resolved_model_path)
        history_snapshot = _mapping_or_empty(summary.get("history")) if summary else {}
        if not history_snapshot:
            loaded_history = _load_history_summary(resolved_model_path) or {}
            history_snapshot = _mapping_or_empty(loaded_history)
        if not history_snapshot:
            return {
                "loaded": False,
                "history_store_path": str(resolved_model_path.parent / "history" / "observability.sqlite"),
                "history": {},
            }
        return {
            "loaded": True,
            "history_store_path": history_snapshot.get("store_path"),
            "history": history_snapshot,
        }

    @app.get("/registry")
    def registry() -> dict[str, object]:
        summary = _load_monitoring_summary(resolved_model_path)
        registry_snapshot = _mapping_or_empty(summary.get("model_registry")) if summary else {}
        if not registry_snapshot:
            loaded_registry = _load_registry_summary(resolved_model_path) or {}
            registry_snapshot = _mapping_or_empty(loaded_registry)
        if not registry_snapshot:
            return {
                "loaded": False,
                "registry_store_path": str(resolved_model_path.parent / "registry" / "model_registry.sqlite"),
                "model_registry": {},
            }
        return {
            "loaded": True,
            "registry_store_path": registry_snapshot.get("store_path"),
            "model_registry": registry_snapshot,
        }

    @app.get("/alerts")
    def alerts() -> dict[str, object]:
        summary = _load_monitoring_summary(resolved_model_path)
        if summary is None:
            return {
                "loaded": False,
                "observability_summary_path": str(summary_path),
                "alerts": [],
                "alert_summary": {},
                "alert_delivery": {},
            }
        return {
            "loaded": True,
            "observability_summary_path": str(summary_path),
            "alerts": summary.get("alerts", []),
            "alert_summary": summary.get("alert_summary", {}),
            "alert_delivery": summary.get("alert_delivery", {}),
        }

    @app.get("/metrics")
    def metrics() -> PlainTextResponse:
        summary = _load_monitoring_summary(resolved_model_path)
        history = _mapping_or_empty(summary.get("history")) if summary else {}
        registry = _mapping_or_empty(summary.get("model_registry")) if summary else {}
        body = _build_prometheus_metrics(
            bundle=bundle,
            summary=summary,
            history=history,
            registry=registry,
        )
        return PlainTextResponse(content=body, media_type="text/plain; version=0.0.4; charset=utf-8")

    return app


def run_server(
    model_path: str | Path = "artifacts/customer_churn/model.pkl",
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    probability_threshold: float = 0.5,
) -> None:
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "Uvicorn is not installed. Install the api extra to run the prediction service."
        ) from exc

    app = create_app(model_path=model_path, probability_threshold=probability_threshold)
    uvicorn.run(app, host=host, port=port, log_level="info")


def bootstrap_serve(
    model_path: str | Path = "artifacts/customer_churn/model.pkl",
    *,
    bootstrap_config: str | Path = "configs/default.json",
    host: str = "127.0.0.1",
    port: int = 8000,
    probability_threshold: float = 0.5,
) -> None:
    resolved_model_path = _resolve_path(model_path)
    if not resolved_model_path.exists():
        _bootstrap_model(model_path=resolved_model_path, bootstrap_config=bootstrap_config)
    run_server(
        resolved_model_path,
        host=host,
        port=port,
        probability_threshold=probability_threshold,
    )
