from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from driftguard.churn import (
    CUSTOMER_CHURN_CATEGORICAL_FEATURES,
    CUSTOMER_CHURN_ID_COLUMN,
    CUSTOMER_CHURN_NUMERIC_FEATURES,
    CUSTOMER_CHURN_TARGET_COLUMN,
    prepare_customer_churn_frame,
    run_customer_churn_pipeline,
    simulate_current_batch,
    split_train_val_test,
)


def _build_customer_churn_frame(rows: int = 180) -> pd.DataFrame:
    rng = np.random.default_rng(13)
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
                CUSTOMER_CHURN_ID_COLUMN: f"C{index:05d}",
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
                CUSTOMER_CHURN_TARGET_COLUMN: churn,
                "Signup Date": start + timedelta(days=index),
            }
        )

    frame = pd.DataFrame(records)
    frame = frame.sample(frac=1.0, random_state=99).reset_index(drop=True)
    frame.loc[0, CUSTOMER_CHURN_TARGET_COLUMN] = np.nan
    return frame


def test_prepare_customer_churn_frame_removes_identifier_and_missing_values() -> None:
    frame = _build_customer_churn_frame(rows=40)
    prepared = prepare_customer_churn_frame(frame)
    assert CUSTOMER_CHURN_ID_COLUMN not in prepared.columns
    assert prepared[CUSTOMER_CHURN_TARGET_COLUMN].isin([0, 1]).all()
    assert not prepared.isna().any().any()
    assert list(CUSTOMER_CHURN_NUMERIC_FEATURES)
    assert list(CUSTOMER_CHURN_CATEGORICAL_FEATURES)


def test_split_train_val_test_keeps_class_balance() -> None:
    frame = prepare_customer_churn_frame(_build_customer_churn_frame(rows=180))
    train_df, val_df, test_df = split_train_val_test(frame, val_size=0.2, test_size=0.2, random_state=7)
    assert len(train_df) > 0 and len(val_df) > 0 and len(test_df) > 0
    assert set(train_df[CUSTOMER_CHURN_TARGET_COLUMN].unique()) <= {0, 1}
    assert set(val_df[CUSTOMER_CHURN_TARGET_COLUMN].unique()) <= {0, 1}
    assert set(test_df[CUSTOMER_CHURN_TARGET_COLUMN].unique()) <= {0, 1}


def test_simulate_current_batch_shifts_distribution() -> None:
    frame = prepare_customer_churn_frame(_build_customer_churn_frame(rows=80))
    current = simulate_current_batch(frame, random_state=11, drift_strength=0.5)
    assert len(current) == len(frame)
    assert current["Support Calls"].mean() > frame["Support Calls"].mean()
    assert current["Usage Frequency"].mean() <= frame["Usage Frequency"].mean() + 1
    assert set(current["Contract Length"].unique()) <= {"Monthly", "Quarterly", "Annual"}


def test_run_customer_churn_pipeline_writes_outputs(tmp_path: Path) -> None:
    frame = _build_customer_churn_frame(rows=180)
    source_path = tmp_path / "customer_churn.csv"
    frame.to_csv(source_path, index=False)

    result = run_customer_churn_pipeline(
        source_path,
        tmp_path / "artifacts",
        random_state=5,
        val_size=0.2,
        test_size=0.2,
    )

    assert result.model_path.exists()
    assert result.metrics_path.exists()
    assert result.feature_importance_path.exists()
    assert result.grouped_feature_importance_path.exists()
    assert result.current_batch_path.exists()
    assert result.drift_report_path.exists()
    assert result.observability_summary_path is not None
    assert result.observability_summary_path.exists()
    assert result.retrain_recommended in {True, False}
    assert result.promotion_summary_path.exists()
    assert result.champion_metrics is not None


def test_run_customer_churn_pipeline_promotes_retrained_model(tmp_path: Path) -> None:
    frame = _build_customer_churn_frame(rows=240)
    source_path = tmp_path / "customer_churn.csv"
    frame.to_csv(source_path, index=False)

    result = run_customer_churn_pipeline(
        source_path,
        tmp_path / "artifacts_promoted",
        random_state=11,
        val_size=0.2,
        test_size=0.2,
        performance_drop_threshold=0.2,
    )

    assert result.retrain_promoted is True
    assert result.retrain_summary_path is not None and result.retrain_summary_path.exists()
    assert result.promoted_model_path is not None and result.promoted_model_path.exists()
    assert result.promotion_archive_path is not None and result.promotion_archive_path.exists()
    assert result.candidate_model_path is not None and result.candidate_model_path.exists()
    assert result.promotion_reference_source in {"current_metrics", "baseline_metrics"}
    assert result.promotion_summary_path.exists()
    assert result.observability_summary_path is not None
    assert result.observability_summary_path.exists()
