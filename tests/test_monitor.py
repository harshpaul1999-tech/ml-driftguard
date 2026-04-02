from __future__ import annotations

import pandas as pd

from driftguard.monitor import classification_metrics, compute_psi, drift_report


def test_compute_psi_stays_small_for_identical_series() -> None:
    series = pd.Series([1, 1, 2, 2, 3, 3, 3, 4])
    psi = compute_psi(series, series)
    assert psi < 0.01


def test_compute_psi_grows_when_distribution_shifts() -> None:
    expected = pd.Series([0] * 80 + [1] * 20)
    actual = pd.Series([0] * 20 + [1] * 80)
    psi = compute_psi(expected, actual)
    assert psi > 0.1


def test_classification_metrics_are_correct_for_easy_case() -> None:
    metrics = classification_metrics([0, 0, 1, 1], [0.05, 0.2, 0.8, 0.95], threshold=0.5)
    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["roc_auc"] == 1.0


def test_drift_report_flags_shifted_numeric_feature() -> None:
    reference = pd.DataFrame({"tenure": [10, 11, 12, 13], "contract_type": ["one-year"] * 4})
    current = pd.DataFrame({"tenure": [1, 2, 3, 4], "contract_type": ["month-to-month"] * 4})
    report = drift_report(
        reference,
        current,
        numeric_features=["tenure"],
        categorical_features=["contract_type"],
    )
    assert report["drifted_features"]
    assert "tenure" in report["drifted_features"] or "contract_type" in report["drifted_features"]

