from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from driftguard.config import DriftGuardConfig
from driftguard.model import ModelBundle
from driftguard.train import train_from_dataframe


def _build_synthetic_churn_frame(rows: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    start = datetime(2025, 1, 1)
    contract_types = np.array(["month-to-month", "one-year", "two-year"])
    regions = np.array(["north", "south", "east", "west"])
    payment_methods = np.array(["card", "cash", "upi"])
    internet_types = np.array(["fiber", "cable"])

    data = []
    for index in range(rows):
        contract = rng.choice(contract_types, p=[0.45, 0.35, 0.20])
        tenure = int(rng.integers(1, 60))
        monthly_charges = float(rng.normal(70 if contract == "month-to-month" else 52, 8))
        support_tickets = int(rng.integers(0, 7))
        session_minutes = float(rng.normal(22 if contract == "month-to-month" else 46, 7))
        contract_risk = {"month-to-month": 1.5, "one-year": 0.1, "two-year": -0.7}[contract]
        logit = (
            0.08 * (monthly_charges - 60.0)
            + 0.55 * support_tickets
            - 0.05 * tenure
            + 0.03 * (30.0 - session_minutes)
            + contract_risk
        )
        probability = 1.0 / (1.0 + np.exp(-logit))
        churn = int(probability > 0.5)
        data.append(
            {
                "customer_id": f"C{index:04d}",
                "event_date": start + timedelta(days=index),
                "tenure": tenure,
                "monthly_charges": round(monthly_charges, 2),
                "total_charges": round(max(tenure, 1) * monthly_charges, 2),
                "support_tickets": support_tickets,
                "contract_type": contract,
                "region": rng.choice(regions),
                "payment_method": rng.choice(payment_methods),
                "internet_service": rng.choice(internet_types),
                "avg_session_minutes": round(session_minutes, 2),
                "churn": churn,
            }
        )

    frame = pd.DataFrame(data)
    frame = frame.sample(frac=1.0, random_state=11).reset_index(drop=True)
    return frame


def test_training_pipeline_creates_artifacts_and_predicts(tmp_path: Path) -> None:
    frame = _build_synthetic_churn_frame()
    config = DriftGuardConfig(
        base_dir=str(tmp_path),
        data_path="data/sample_churn_reference.csv",
        current_data_path="data/sample_churn_current.csv",
        artifacts_dir="artifacts",
        reports_dir="artifacts/reports",
        model_path="artifacts/model.pkl",
        target_column="churn",
        timestamp_column="event_date",
        id_column="customer_id",
        test_size=0.25,
        random_state=42,
        learning_rate=0.08,
        epochs=1000,
        l2=0.001,
        probability_threshold=0.5,
    )

    result = train_from_dataframe(frame, config)

    assert result.model_path.exists()
    assert result.metrics_path.exists()
    assert result.predictions_path.exists()
    assert result.feature_weights_path.exists()
    assert result.observability_summary_path is not None
    assert result.observability_summary_path.exists()
    assert result.test_metrics["accuracy"] >= 0.75
    assert result.test_metrics["roc_auc"] >= 0.8

    bundle = ModelBundle.load(result.model_path)
    probabilities = bundle.predict_proba(frame.head(5))
    assert len(probabilities) == 5
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))
