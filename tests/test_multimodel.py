from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from driftguard.multimodel import SklearnChampionBundle, run_multimodel_customer_churn_pipeline


pytest.importorskip("sklearn")
pytest.importorskip("xgboost")


def _build_customer_churn_frame(rows: int = 180) -> pd.DataFrame:
    rng = np.random.default_rng(23)
    start = datetime(2025, 1, 1)
    genders = np.array(["Female", "Male"])
    subscription_types = np.array(["Basic", "Standard", "Premium"])
    contract_lengths = np.array(["Monthly", "Quarterly", "Annual"])
    records = []

    for index in range(rows):
        age = int(rng.integers(18, 75))
        tenure = int(rng.integers(1, 60))
        usage_frequency = int(rng.integers(0, 20))
        support_calls = int(rng.integers(0, 12))
        payment_delay = int(rng.integers(0, 25))
        total_spend = float(rng.integers(50, 5000))
        last_interaction = int(rng.integers(0, 31))
        gender = rng.choice(genders)
        subscription = rng.choice(subscription_types, p=[0.55, 0.30, 0.15])
        contract = rng.choice(contract_lengths, p=[0.60, 0.25, 0.15])
        risk = (
            0.05 * (usage_frequency - 8)
            + 0.18 * support_calls
            + 0.10 * payment_delay
            - 0.06 * tenure
            + (0.6 if contract == "Monthly" else -0.4 if contract == "Annual" else 0.0)
            + (0.3 if subscription == "Basic" else -0.2 if subscription == "Premium" else 0.0)
        )
        churn_probability = 1.0 / (1.0 + np.exp(-risk))
        churn = int(churn_probability > 0.5)
        records.append(
            {
                "CustomerID": f"C{index:05d}",
                "Age": age,
                "Gender": gender,
                "Tenure": tenure,
                "Usage Frequency": usage_frequency,
                "Support Calls": support_calls,
                "Payment Delay": payment_delay,
                "Subscription Type": subscription,
                "Contract Length": contract,
                "Total Spend": total_spend,
                "Last Interaction": last_interaction,
                "Churn": churn,
                "Signup Date": start + timedelta(days=index),
            }
        )

    frame = pd.DataFrame(records)
    frame = frame.sample(frac=1.0, random_state=101).reset_index(drop=True)
    frame.loc[0, "Churn"] = np.nan
    return frame


def test_run_multimodel_customer_churn_pipeline_writes_outputs(tmp_path: Path) -> None:
    frame = _build_customer_churn_frame(rows=180)
    source_path = tmp_path / "customer_churn.csv"
    frame.to_csv(source_path, index=False)

    result = run_multimodel_customer_churn_pipeline(
        source_path,
        tmp_path / "artifacts",
        random_state=5,
        val_size=0.2,
        test_size=0.2,
        performance_drop_threshold=0.2,
    )

    assert result.champion_bundle_path.exists()
    assert result.leaderboard_path.exists()
    assert result.drift_report_path.exists()
    assert result.promotion_summary_path.exists()
    assert result.summary_path.exists()
    assert result.champion_model_name in {"logistic_regression", "random_forest", "xgboost"}
    assert result.baseline_champion_name in {"logistic_regression", "random_forest", "xgboost"}
    assert "probability" in result.sample_prediction

    bundle = SklearnChampionBundle.load(result.champion_bundle_path)
    sample = pd.DataFrame([result.sample_prediction["input"]])
    probability = float(bundle.predict_proba(sample)[0])
    assert 0.0 <= probability <= 1.0
