from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def _safe_proportions(counts: pd.Series, categories: list[object], epsilon: float = 1e-6) -> pd.Series:
    proportions = counts.reindex(categories, fill_value=0.0).astype(float).clip(lower=epsilon)
    total = float(proportions.sum())
    if total <= 0:
        return proportions
    return proportions / total


def _psi_from_proportions(expected: pd.Series, actual: pd.Series) -> float:
    return float(((actual - expected) * np.log(actual / expected)).sum())


def _categorical_psi(expected: pd.Series, actual: pd.Series) -> float:
    categories = sorted(set(expected.astype(str)) | set(actual.astype(str)))
    if not categories:
        return 0.0
    expected_rates = expected.astype(str).value_counts(normalize=True)
    actual_rates = actual.astype(str).value_counts(normalize=True)
    expected_p = _safe_proportions(expected_rates, categories)
    actual_p = _safe_proportions(actual_rates, categories)
    return _psi_from_proportions(expected_p, actual_p)


def _numeric_psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    expected = pd.to_numeric(expected, errors="coerce").dropna()
    actual = pd.to_numeric(actual, errors="coerce").dropna()
    if expected.empty or actual.empty:
        return float("nan")
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(expected.quantile(quantiles).to_numpy())
    if len(edges) < 3:
        return _categorical_psi(expected, actual)
    edges = edges.astype(float)
    edges[0] = -np.inf
    edges[-1] = np.inf
    expected_bins = pd.cut(expected, bins=edges, include_lowest=True, duplicates="drop")
    actual_bins = pd.cut(actual, bins=edges, include_lowest=True, duplicates="drop")
    categories = list(expected_bins.cat.categories)
    expected_rates = expected_bins.value_counts(normalize=True, sort=False)
    actual_rates = actual_bins.value_counts(normalize=True, sort=False)
    expected_p = _safe_proportions(expected_rates, categories)
    actual_p = _safe_proportions(actual_rates, categories)
    return _psi_from_proportions(expected_p, actual_p)


def compute_psi(expected: pd.Series | Iterable[object], actual: pd.Series | Iterable[object], bins: int = 10) -> float:
    expected_series = pd.Series(expected).dropna()
    actual_series = pd.Series(actual).dropna()
    if expected_series.empty or actual_series.empty:
        return float("nan")
    if pd.api.types.is_numeric_dtype(expected_series) and expected_series.nunique() > bins:
        return _numeric_psi(expected_series, actual_series, bins=bins)
    return _categorical_psi(expected_series, actual_series)


def _drift_level(psi_value: float) -> str:
    if np.isnan(psi_value):
        return "unknown"
    if psi_value < 0.1:
        return "stable"
    if psi_value < 0.25:
        return "watch"
    return "drifted"


def drift_report(
    reference_frame: pd.DataFrame,
    current_frame: pd.DataFrame,
    *,
    numeric_features: Iterable[str],
    categorical_features: Iterable[str],
) -> dict[str, object]:
    feature_rows: list[dict[str, object]] = []
    features = [(feature, "numeric") for feature in numeric_features] + [
        (feature, "categorical") for feature in categorical_features
    ]

    for feature, feature_type in features:
        if feature not in reference_frame.columns or feature not in current_frame.columns:
            psi_value = float("nan")
            ref_missing = float("nan")
            cur_missing = float("nan")
        else:
            psi_value = compute_psi(reference_frame[feature], current_frame[feature])
            ref_missing = float(reference_frame[feature].isna().mean())
            cur_missing = float(current_frame[feature].isna().mean())
        feature_rows.append(
            {
                "feature": feature,
                "feature_type": feature_type,
                "psi": None if np.isnan(psi_value) else float(psi_value),
                "severity": _drift_level(psi_value),
                "reference_missing_rate": ref_missing,
                "current_missing_rate": cur_missing,
                "missing_rate_delta": None
                if np.isnan(ref_missing) or np.isnan(cur_missing)
                else float(cur_missing - ref_missing),
            }
        )

    psi_values = [row["psi"] for row in feature_rows if isinstance(row["psi"], (int, float))]
    numeric_psi_values = [float(value) for value in psi_values if value is not None and not np.isnan(float(value))]
    max_psi = max(numeric_psi_values) if numeric_psi_values else float("nan")
    mean_psi = float(np.mean(numeric_psi_values)) if numeric_psi_values else float("nan")
    drifted_features = [row["feature"] for row in feature_rows if row["severity"] == "drifted"]
    watch_features = [row["feature"] for row in feature_rows if row["severity"] == "watch"]

    return {
        "reference_rows": int(len(reference_frame)),
        "current_rows": int(len(current_frame)),
        "feature_drift": feature_rows,
        "max_psi": None if np.isnan(max_psi) else float(max_psi),
        "mean_psi": None if np.isnan(mean_psi) else float(mean_psi),
        "drifted_features": drifted_features,
        "watch_features": watch_features,
        "stable_features": [row["feature"] for row in feature_rows if row["severity"] == "stable"],
    }


def confusion_counts(y_true: Iterable[int], y_prob: Iterable[float], threshold: float = 0.5) -> dict[str, int]:
    truth = np.asarray(list(y_true), dtype=int).reshape(-1)
    probabilities = np.asarray(list(y_prob), dtype=float).reshape(-1)
    predictions = (probabilities >= threshold).astype(int)
    tp = int(np.sum((truth == 1) & (predictions == 1)))
    tn = int(np.sum((truth == 0) & (predictions == 0)))
    fp = int(np.sum((truth == 0) & (predictions == 1)))
    fn = int(np.sum((truth == 1) & (predictions == 0)))
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def _roc_auc_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    labels = np.asarray(y_true, dtype=int).reshape(-1)
    scores = np.asarray(y_prob, dtype=float).reshape(-1)
    positives = labels == 1
    negatives = labels == 0
    n_pos = int(positives.sum())
    n_neg = int(negatives.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    sum_ranks_pos = float(ranks[positives].sum())
    return float((sum_ranks_pos - (n_pos * (n_pos + 1)) / 2.0) / (n_pos * n_neg))


def classification_metrics(
    y_true: Iterable[int],
    y_prob: Iterable[float],
    *,
    threshold: float = 0.5,
) -> dict[str, float]:
    labels = np.asarray(list(y_true), dtype=int).reshape(-1)
    probabilities = np.asarray(list(y_prob), dtype=float).reshape(-1)
    predictions = (probabilities >= threshold).astype(int)
    counts = confusion_counts(labels, probabilities, threshold=threshold)

    tp = counts["tp"]
    tn = counts["tn"]
    fp = counts["fp"]
    fn = counts["fn"]
    total = max(int(labels.size), 1)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    accuracy = (tp + tn) / total
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    balanced_accuracy = (recall + specificity) / 2.0
    clipped = np.clip(probabilities, 1e-9, 1.0 - 1e-9)
    log_loss = float(
        -np.mean(labels * np.log(clipped) + (1 - labels) * np.log(1.0 - clipped))
    )
    roc_auc = _roc_auc_score(labels, probabilities)

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "balanced_accuracy": float(balanced_accuracy),
        "log_loss": float(log_loss),
        "roc_auc": None if np.isnan(roc_auc) else float(roc_auc),
        "support": int(total),
        "predicted_positive_rate": float(predictions.mean()) if total else 0.0,
        "actual_positive_rate": float(labels.mean()) if total else 0.0,
        **counts,
    }


def should_retrain(
    drift_summary: dict[str, object],
    *,
    drift_threshold: float,
    current_metrics: dict[str, float] | None = None,
    baseline_metrics: dict[str, float] | None = None,
    performance_drop_threshold: float = 0.05,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    max_psi = drift_summary.get("max_psi")
    if isinstance(max_psi, (int, float)) and not np.isnan(float(max_psi)) and float(max_psi) >= drift_threshold:
        reasons.append(f"max PSI {float(max_psi):.3f} >= threshold {drift_threshold:.3f}")

    if current_metrics and baseline_metrics:
        current_auc = current_metrics.get("roc_auc")
        baseline_auc = baseline_metrics.get("roc_auc")
        if (
            isinstance(current_auc, (int, float))
            and isinstance(baseline_auc, (int, float))
            and current_auc is not None
            and baseline_auc is not None
            and current_auc < baseline_auc - performance_drop_threshold
        ):
            reasons.append(
                f"ROC-AUC dropped from {float(baseline_auc):.3f} to {float(current_auc):.3f}"
            )

    return bool(reasons), reasons
