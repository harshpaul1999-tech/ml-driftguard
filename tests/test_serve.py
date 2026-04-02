from __future__ import annotations

from driftguard.serve import create_app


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


def test_prediction_endpoints_accept_json_bodies() -> None:
    try:
        from fastapi.testclient import TestClient
    except ImportError:
        return

    app = create_app()
    client = TestClient(app)
    payload = {
        "age": 34,
        "gender": "Female",
        "tenure": 12,
        "usage_frequency": 8,
        "support_calls": 2,
        "payment_delay": 1,
        "subscription_type": "Standard",
        "contract_length": "Annual",
        "total_spend": 820.5,
        "last_interaction": 4,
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
