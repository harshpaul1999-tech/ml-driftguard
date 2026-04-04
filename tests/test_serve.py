from __future__ import annotations

from pathlib import Path

import pandas as pd

from driftguard.config import DriftGuardConfig
from driftguard.serve import create_app
from driftguard.train import train_from_dataframe


def _build_temporary_model(tmp_path: Path) -> Path:
    frame = pd.DataFrame(
        [
            {
                "tenure": 3,
                "monthly_charges": 39.99,
                "total_charges": 119.97,
                "support_tickets": 0,
                "avg_session_minutes": 55,
                "contract_type": "one-year",
                "region": "north",
                "payment_method": "card",
                "internet_service": "fiber",
                "churn": 0,
            },
            {
                "tenure": 8,
                "monthly_charges": 79.99,
                "total_charges": 639.92,
                "support_tickets": 3,
                "avg_session_minutes": 24,
                "contract_type": "month-to-month",
                "region": "south",
                "payment_method": "cash",
                "internet_service": "cable",
                "churn": 1,
            },
            {
                "tenure": 18,
                "monthly_charges": 49.99,
                "total_charges": 899.82,
                "support_tickets": 1,
                "avg_session_minutes": 43,
                "contract_type": "two-year",
                "region": "east",
                "payment_method": "upi",
                "internet_service": "fiber",
                "churn": 0,
            },
            {
                "tenure": 5,
                "monthly_charges": 89.99,
                "total_charges": 449.95,
                "support_tickets": 4,
                "avg_session_minutes": 18,
                "contract_type": "month-to-month",
                "region": "west",
                "payment_method": "card",
                "internet_service": "cable",
                "churn": 1,
            },
            {
                "tenure": 24,
                "monthly_charges": 44.99,
                "total_charges": 1079.76,
                "support_tickets": 0,
                "avg_session_minutes": 50,
                "contract_type": "one-year",
                "region": "north",
                "payment_method": "upi",
                "internet_service": "fiber",
                "churn": 0,
            },
            {
                "tenure": 12,
                "monthly_charges": 74.99,
                "total_charges": 899.88,
                "support_tickets": 2,
                "avg_session_minutes": 30,
                "contract_type": "month-to-month",
                "region": "south",
                "payment_method": "cash",
                "internet_service": "fiber",
                "churn": 1,
            },
            {
                "tenure": 30,
                "monthly_charges": 52.99,
                "total_charges": 1589.7,
                "support_tickets": 1,
                "avg_session_minutes": 47,
                "contract_type": "two-year",
                "region": "east",
                "payment_method": "card",
                "internet_service": "fiber",
                "churn": 0,
            },
            {
                "tenure": 9,
                "monthly_charges": 84.99,
                "total_charges": 764.91,
                "support_tickets": 5,
                "avg_session_minutes": 20,
                "contract_type": "month-to-month",
                "region": "west",
                "payment_method": "cash",
                "internet_service": "cable",
                "churn": 1,
            },
        ]
    )
    config = DriftGuardConfig(
        base_dir=str(tmp_path),
        data_path="data/sample_churn_reference.csv",
        current_data_path="data/sample_churn_current.csv",
        target_column="churn",
        timestamp_column="",
        id_column="",
        test_size=0.25,
        random_state=42,
        learning_rate=0.08,
        epochs=120,
        l2=0.001,
        numeric_features=[
            "tenure",
            "monthly_charges",
            "total_charges",
            "support_tickets",
            "avg_session_minutes",
        ],
        categorical_features=[
            "contract_type",
            "region",
            "payment_method",
            "internet_service",
        ],
    )
    result = train_from_dataframe(frame, config, output_dir=tmp_path / "artifacts")
    return result.model_path


def test_create_app_handles_optional_fastapi_dependency() -> None:
    try:
        import fastapi  # noqa: F401
    except ImportError:
        try:
            create_app()
        except RuntimeError as exc:
            assert "FastAPI is not installed" in str(exc)
            return
        raise AssertionError("Expected create_app() to fail cleanly when FastAPI is missing.")

    app = create_app()
    routes = {route.path for route in app.routes}
    assert "/" in routes
    assert "/dashboard" in routes
    assert "/health" in routes
    assert "/predict" in routes
    assert "/predict/batch" in routes
    assert "/metadata" in routes
    assert "/monitoring" in routes
    assert "/alerts" in routes
    assert "/history" in routes
    assert "/registry" in routes
    assert "/metrics" in routes


def test_prediction_endpoints_accept_json_bodies(tmp_path: Path) -> None:
    try:
        from fastapi.testclient import TestClient
    except ImportError:
        return

    model_path = _build_temporary_model(tmp_path)
    app = create_app(model_path=model_path)
    client = TestClient(app)
    payload = {
        "tenure": 12,
        "monthly_charges": 74.99,
        "total_charges": 899.88,
        "support_tickets": 2,
        "avg_session_minutes": 30,
        "contract_type": "month-to-month",
        "region": "south",
        "payment_method": "cash",
        "internet_service": "fiber",
    }

    single_response = client.post("/predict", json=payload)
    assert single_response.status_code == 200
    assert {"prediction", "probability", "threshold"} <= set(single_response.json())

    batch_response = client.post("/predict/batch", json={"records": [payload, {**payload, "support_calls": 5}]})
    assert batch_response.status_code == 200
    body = batch_response.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2


def test_dashboard_endpoint_returns_html() -> None:
    try:
        from fastapi.testclient import TestClient
    except ImportError:
        return

    app = create_app(model_path="missing-model.pkl")
    client = TestClient(app)

    response = client.get("/dashboard")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "DriftGuard" in response.text


def test_alerts_endpoint_returns_json() -> None:
    try:
        from fastapi.testclient import TestClient
    except ImportError:
        return

    app = create_app(model_path="missing-model.pkl")
    client = TestClient(app)

    response = client.get("/alerts")
    assert response.status_code == 200
    body = response.json()
    assert body["loaded"] is False
    assert body["alerts"] == []


def test_history_registry_and_metrics_endpoints_return_payloads() -> None:
    try:
        from fastapi.testclient import TestClient
    except ImportError:
        return

    app = create_app(model_path="missing-model.pkl")
    client = TestClient(app)

    history_response = client.get("/history")
    assert history_response.status_code == 200
    history_body = history_response.json()
    assert history_body["loaded"] is False

    registry_response = client.get("/registry")
    assert registry_response.status_code == 200
    registry_body = registry_response.json()
    assert registry_body["loaded"] is False

    metrics_response = client.get("/metrics")
    assert metrics_response.status_code == 200
    assert "text/plain" in metrics_response.headers["content-type"]
    assert "driftguard_model_loaded" in metrics_response.text
