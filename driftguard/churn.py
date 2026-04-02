from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DriftGuardConfig
from .data import coerce_binary_target, load_frame, split_frame
from .model import LogisticRegressionGD, ModelBundle, TabularPreprocessor
from .observability import record_observability
from .monitor import classification_metrics, drift_report, should_retrain
from .retrain import retrain_if_needed


CUSTOMER_CHURN_ID_COLUMN = "CustomerID"
CUSTOMER_CHURN_TARGET_COLUMN = "Churn"
CUSTOMER_CHURN_NUMERIC_FEATURES = [
    "Age",
    "Tenure",
    "Usage Frequency",
    "Support Calls",
    "Payment Delay",
    "Total Spend",
    "Last Interaction",
]
CUSTOMER_CHURN_CATEGORICAL_FEATURES = [
    "Gender",
    "Subscription Type",
    "Contract Length",
]


@dataclass
class CustomerChurnRunResult:
    output_dir: Path
    cleaned_data_path: Path
    train_predictions_path: Path
    val_predictions_path: Path
    test_predictions_path: Path
    current_batch_path: Path
    model_path: Path
    metrics_path: Path
    feature_importance_path: Path
    grouped_feature_importance_path: Path
    drift_report_path: Path
    retrain_summary_path: Path | None
    promotion_summary_path: Path
    candidate_model_path: Path | None
    promoted_model_path: Path | None
    promotion_archive_path: Path | None
    promotion_reference_source: str | None
    promotion_reference_metrics: dict[str, float] | None
    champion_metrics: dict[str, object] | None
    summary_path: Path
    observability_summary_path: Path | None
    train_metrics: dict[str, float]
    val_metrics: dict[str, float]
    test_metrics: dict[str, float]
    current_metrics: dict[str, float]
    drift_summary: dict[str, object]
    retrain_recommended: bool
    retrain_reasons: list[str]
    retrain_promoted: bool
    history_store_path: Path | None = None
    registry_store_path: Path | None = None
    model_registry: dict[str, object] | None = None


def prepare_customer_churn_frame(frame: pd.DataFrame) -> pd.DataFrame:
    working = frame.copy()
    working.columns = [str(column).strip() for column in working.columns]
    working = working.dropna(how="any").reset_index(drop=True)

    if CUSTOMER_CHURN_ID_COLUMN in working.columns:
        working = working.drop(columns=[CUSTOMER_CHURN_ID_COLUMN])

    if CUSTOMER_CHURN_TARGET_COLUMN not in working.columns:
        raise ValueError(f"Missing target column: {CUSTOMER_CHURN_TARGET_COLUMN}")

    working[CUSTOMER_CHURN_TARGET_COLUMN] = coerce_binary_target(working[CUSTOMER_CHURN_TARGET_COLUMN])

    for column in CUSTOMER_CHURN_NUMERIC_FEATURES:
        if column not in working.columns:
            raise ValueError(f"Missing numeric column: {column}")
        working[column] = pd.to_numeric(working[column], errors="coerce")

    for column in CUSTOMER_CHURN_CATEGORICAL_FEATURES:
        if column not in working.columns:
            raise ValueError(f"Missing categorical column: {column}")
        working[column] = working[column].astype(str).str.strip()

    required_columns = (
        CUSTOMER_CHURN_NUMERIC_FEATURES
        + CUSTOMER_CHURN_CATEGORICAL_FEATURES
        + [CUSTOMER_CHURN_TARGET_COLUMN]
    )
    working = working.dropna(subset=required_columns).reset_index(drop=True)
    working[CUSTOMER_CHURN_TARGET_COLUMN] = working[CUSTOMER_CHURN_TARGET_COLUMN].astype(int)
    return working


def split_train_val_test(
    frame: pd.DataFrame,
    *,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if val_size <= 0 or test_size <= 0:
        raise ValueError("Validation and test sizes must be positive.")
    if val_size + test_size >= 1:
        raise ValueError("Validation size + test size must be less than 1.")

    train_val_df, test_df = split_frame(
        frame,
        target_column=CUSTOMER_CHURN_TARGET_COLUMN,
        test_size=test_size,
        random_state=random_state,
    )
    adjusted_val_size = val_size / (1.0 - test_size)
    train_df, val_df = split_frame(
        train_val_df,
        target_column=CUSTOMER_CHURN_TARGET_COLUMN,
        test_size=adjusted_val_size,
        random_state=random_state + 1,
    )
    return train_df, val_df, test_df


def _aggregate_feature_importance(feature_importance: pd.DataFrame) -> pd.DataFrame:
    if feature_importance.empty:
        return feature_importance
    grouped = feature_importance.copy()
    grouped["base_feature"] = grouped["feature"].astype(str).str.split("__", n=1).str[0]
    aggregated = (
        grouped.groupby("base_feature", as_index=False)
        .agg(
            total_absolute_weight=("absolute_weight", "sum"),
            max_absolute_weight=("absolute_weight", "max"),
            mean_weight=("weight", "mean"),
        )
        .sort_values("total_absolute_weight", ascending=False)
        .reset_index(drop=True)
    )
    return aggregated


def _fit_model(train_df: pd.DataFrame) -> tuple[TabularPreprocessor, LogisticRegressionGD, ModelBundle]:
    preprocessor = TabularPreprocessor(
        numeric_features=list(CUSTOMER_CHURN_NUMERIC_FEATURES),
        categorical_features=list(CUSTOMER_CHURN_CATEGORICAL_FEATURES),
    )
    x_train = preprocessor.fit_transform(train_df)
    y_train = train_df[CUSTOMER_CHURN_TARGET_COLUMN].astype(int).to_numpy()

    model = LogisticRegressionGD(
        learning_rate=0.08,
        epochs=120,
        l2=0.001,
        tol=1e-5,
    )
    model.fit(x_train, y_train)

    bundle = ModelBundle(
        preprocessor=preprocessor,
        model=model,
        target_column=CUSTOMER_CHURN_TARGET_COLUMN,
        feature_columns=list(preprocessor.feature_names),
        metadata={
            "dataset": "customer_churn_dataset-training-master.csv",
            "task": "customer_churn_baseline",
            "numeric_features": CUSTOMER_CHURN_NUMERIC_FEATURES,
            "categorical_features": CUSTOMER_CHURN_CATEGORICAL_FEATURES,
        },
    )
    return preprocessor, model, bundle


def simulate_current_batch(
    heldout_frame: pd.DataFrame,
    *,
    random_state: int = 42,
    drift_strength: float = 0.35,
) -> pd.DataFrame:
    current = heldout_frame.copy().reset_index(drop=True)
    rng = np.random.default_rng(random_state)
    n_rows = len(current)
    if n_rows == 0:
        return current

    numeric_shifts = {
        "Age": (1.0 + drift_strength * 0.05, 1.0),
        "Tenure": (1.0 - drift_strength * 0.20, -2.0),
        "Usage Frequency": (1.0 - drift_strength * 0.30, -1.5),
        "Support Calls": (1.0 + drift_strength * 0.55, 2.5),
        "Payment Delay": (1.0 + drift_strength * 0.45, 1.5),
        "Total Spend": (1.0 - drift_strength * 0.12, -8.0),
        "Last Interaction": (1.0 + drift_strength * 0.25, 1.2),
    }

    for column, (scale, offset) in numeric_shifts.items():
        noise = rng.normal(0.0, 0.6 + drift_strength * 0.4, size=n_rows)
        shifted = pd.to_numeric(current[column], errors="coerce").to_numpy(dtype=float)
        shifted = shifted * scale + offset + noise
        if column in {"Age", "Tenure", "Usage Frequency", "Support Calls", "Payment Delay", "Last Interaction"}:
            shifted = np.clip(np.rint(shifted), 0, None)
        else:
            shifted = np.clip(shifted, 0, None)
        current[column] = shifted

    # Push the categorical mix toward more churn-prone patterns.
    contract_choices = np.array(["Monthly", "Quarterly", "Annual"])
    contract_probs = np.array([0.74, 0.18, 0.08])
    subscription_choices = np.array(["Basic", "Standard", "Premium"])
    subscription_probs = np.array([0.70, 0.22, 0.08])

    current["Contract Length"] = rng.choice(contract_choices, size=n_rows, p=contract_probs)
    current["Subscription Type"] = rng.choice(subscription_choices, size=n_rows, p=subscription_probs)
    current["Gender"] = np.where(rng.random(n_rows) < 0.58, "Female", "Male")

    return current


def _save_predictions(path: Path, frame: pd.DataFrame, probabilities: np.ndarray, threshold: float) -> Path:
    output = _prediction_frame(frame, probabilities, threshold)
    path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(path, index=False)
    return path


def _prediction_frame(frame: pd.DataFrame, probabilities: np.ndarray, threshold: float) -> pd.DataFrame:
    output = frame.copy()
    output["prediction_probability"] = probabilities
    output["prediction"] = (probabilities >= threshold).astype(int)
    return output


def run_customer_churn_pipeline(
    data_path: str | Path,
    output_dir: str | Path,
    *,
    random_state: int = 42,
    val_size: float = 0.15,
    test_size: float = 0.15,
    probability_threshold: float = 0.5,
    drift_threshold: float = 0.2,
    performance_drop_threshold: float = 0.05,
) -> CustomerChurnRunResult:
    raw_frame = load_frame(data_path)
    cleaned = prepare_customer_churn_frame(raw_frame)

    output_root = Path(output_dir).expanduser().resolve()
    reports_dir = output_root / "reports"
    data_dir = output_root / "data"
    reports_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    cleaned_data_path = data_dir / "cleaned_customer_churn.csv"
    cleaned.to_csv(cleaned_data_path, index=False)

    train_df, val_df, test_df = split_train_val_test(
        cleaned,
        val_size=val_size,
        test_size=test_size,
        random_state=random_state,
    )

    preprocessor, model, bundle = _fit_model(train_df)

    train_probabilities = bundle.predict_proba(train_df)
    val_probabilities = bundle.predict_proba(val_df)
    test_probabilities = bundle.predict_proba(test_df)

    train_predictions = _prediction_frame(train_df, train_probabilities, probability_threshold)
    val_predictions = _prediction_frame(val_df, val_probabilities, probability_threshold)
    test_predictions = _prediction_frame(test_df, test_probabilities, probability_threshold)

    train_metrics = classification_metrics(
        train_df[CUSTOMER_CHURN_TARGET_COLUMN],
        train_probabilities,
        threshold=probability_threshold,
    )
    val_metrics = classification_metrics(
        val_df[CUSTOMER_CHURN_TARGET_COLUMN],
        val_probabilities,
        threshold=probability_threshold,
    )
    test_metrics = classification_metrics(
        test_df[CUSTOMER_CHURN_TARGET_COLUMN],
        test_probabilities,
        threshold=probability_threshold,
    )
    bundle.metrics = {
        "train": train_metrics,
        "validation": val_metrics,
        "test": test_metrics,
    }

    model_path = output_root / "model.pkl"
    bundle.save(model_path)

    metrics_path = reports_dir / "metrics.json"
    metrics_path.write_text(json.dumps(bundle.metrics, indent=2, sort_keys=True))

    feature_importance = bundle.explain(top_n=len(bundle.feature_columns))
    feature_importance_path = reports_dir / "feature_importance.csv"
    feature_importance.to_csv(feature_importance_path, index=False)

    grouped_feature_importance = _aggregate_feature_importance(feature_importance)
    grouped_feature_importance_path = reports_dir / "feature_importance_grouped.csv"
    grouped_feature_importance.to_csv(grouped_feature_importance_path, index=False)

    train_predictions_path = reports_dir / "train_predictions.csv"
    val_predictions_path = reports_dir / "validation_predictions.csv"
    test_predictions_path = reports_dir / "test_predictions.csv"
    _save_predictions(train_predictions_path, train_df, train_probabilities, probability_threshold)
    _save_predictions(val_predictions_path, val_df, val_probabilities, probability_threshold)
    _save_predictions(test_predictions_path, test_df, test_probabilities, probability_threshold)

    current_batch = simulate_current_batch(val_df, random_state=random_state + 7)
    current_batch_path = data_dir / "simulated_current_batch.csv"
    current_batch.to_csv(current_batch_path, index=False)

    drift_summary = drift_report(
        train_df,
        current_batch,
        numeric_features=CUSTOMER_CHURN_NUMERIC_FEATURES,
        categorical_features=CUSTOMER_CHURN_CATEGORICAL_FEATURES,
    )
    current_probabilities = bundle.predict_proba(current_batch)
    current_metrics = classification_metrics(
        current_batch[CUSTOMER_CHURN_TARGET_COLUMN],
        current_probabilities,
        threshold=probability_threshold,
    )
    current_predictions = _prediction_frame(current_batch, current_probabilities, probability_threshold)

    retrain_recommended, retrain_reasons = should_retrain(
        drift_summary,
        drift_threshold=drift_threshold,
        current_metrics=current_metrics,
        baseline_metrics=test_metrics,
        performance_drop_threshold=performance_drop_threshold,
    )

    drift_report_path = reports_dir / "drift_report.json"
    drift_report_path.write_text(
        json.dumps(
            {
                "drift_summary": drift_summary,
                "current_metrics": current_metrics,
                "baseline_test_metrics": test_metrics,
                "retrain_recommended": retrain_recommended,
                "retrain_reasons": retrain_reasons,
            },
            indent=2,
            sort_keys=True,
        )
    )

    project_root = Path.cwd().resolve()
    retrain_config = DriftGuardConfig(
        project_name="DriftGuard Customer Churn",
        base_dir=str(project_root),
        data_path=str(cleaned_data_path),
        current_data_path=str(current_batch_path),
        target_column=CUSTOMER_CHURN_TARGET_COLUMN,
        timestamp_column="",
        id_column=CUSTOMER_CHURN_ID_COLUMN,
        test_size=test_size,
        random_state=random_state,
        learning_rate=0.08,
        epochs=120,
        l2=0.001,
        drift_threshold=drift_threshold,
        performance_drop_threshold=performance_drop_threshold,
        probability_threshold=probability_threshold,
        artifacts_dir=str(output_root),
        reports_dir=str(reports_dir),
        model_path=str(model_path),
        numeric_features=list(CUSTOMER_CHURN_NUMERIC_FEATURES),
        categorical_features=list(CUSTOMER_CHURN_CATEGORICAL_FEATURES),
    )

    retrain_result = retrain_if_needed(
        train_df,
        current_batch,
        retrain_config,
        production_model_path=model_path,
    )

    final_bundle = ModelBundle.load(model_path)
    retrain_summary_path = retrain_result.report_path
    promotion_summary_path = reports_dir / "promotion_summary.json"
    candidate_model_path = retrain_result.candidate_root / "model.pkl" if retrain_result.candidate_root else None
    champion_metrics = final_bundle.metrics if final_bundle.metrics else None

    promotion_summary_path.write_text(
        json.dumps(
            {
                "retrain_summary_path": str(retrain_summary_path) if retrain_summary_path else None,
                "promotion_archive_path": str(retrain_result.promotion_archive_path)
                if retrain_result.promotion_archive_path
                else None,
                "candidate_observability_summary_path": str(retrain_result.candidate_root / "reports" / "observability_summary.json")
                if retrain_result.candidate_root
                else None,
                "candidate_model_path": str(candidate_model_path) if candidate_model_path else None,
                "promoted_model_path": str(retrain_result.promoted_model_path)
                if retrain_result.promoted_model_path
                else None,
                "promotion_reference_source": retrain_result.promotion_reference_source,
                "promotion_reference_metrics": retrain_result.promotion_reference_metrics,
                "retrained": retrain_result.retrained,
                "promoted": retrain_result.promoted,
                "reasons": retrain_result.reasons,
                "drift_summary": retrain_result.drift_summary,
                "current_metrics": retrain_result.current_metrics,
                "baseline_metrics": retrain_result.baseline_metrics,
                "candidate_metrics": retrain_result.candidate_metrics,
                "champion_metrics": champion_metrics,
                "production_model_path": str(model_path),
                "staging_root": str(retrain_result.candidate_root) if retrain_result.candidate_root else None,
                "production_root": str(output_root),
                "observability_summary_path": str(output_root / "reports" / "observability_summary.json"),
                "registry_store_path": str(retrain_result.registry_store_path)
                if retrain_result.registry_store_path
                else None,
                "candidate_version_id": retrain_result.candidate_version_id,
                "archived_version_id": retrain_result.archived_version_id,
                "promoted_version_id": retrain_result.promoted_version_id,
                "registry_snapshot": retrain_result.registry_snapshot,
            },
            indent=2,
            sort_keys=True,
        )
    )

    summary_path = reports_dir / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "source_data_path": str(Path(data_path).expanduser().resolve()),
                "output_dir": str(output_root),
                "train_rows": int(len(train_df)),
                "validation_rows": int(len(val_df)),
                "test_rows": int(len(test_df)),
                "train_metrics": train_metrics,
                "validation_metrics": val_metrics,
                "test_metrics": test_metrics,
                "current_metrics": current_metrics,
                "drift_summary": drift_summary,
                "retrain_recommended": retrain_recommended,
                "retrain_reasons": retrain_reasons,
                "retrain_promoted": retrain_result.promoted,
                "retrain_summary_path": str(retrain_summary_path) if retrain_summary_path else None,
                "promotion_summary_path": str(promotion_summary_path),
                "promotion_archive_path": str(retrain_result.promotion_archive_path)
                if retrain_result.promotion_archive_path
                else None,
                "promoted_model_path": str(retrain_result.promoted_model_path)
                if retrain_result.promoted_model_path
                else None,
                "promotion_reference_source": retrain_result.promotion_reference_source,
                "promotion_reference_metrics": retrain_result.promotion_reference_metrics,
                "candidate_model_path": str(candidate_model_path) if candidate_model_path else None,
                "champion_metrics": champion_metrics,
                "numeric_features": CUSTOMER_CHURN_NUMERIC_FEATURES,
                "categorical_features": CUSTOMER_CHURN_CATEGORICAL_FEATURES,
                "model_path": str(model_path),
                "metrics_path": str(metrics_path),
                "feature_importance_path": str(feature_importance_path),
                "grouped_feature_importance_path": str(grouped_feature_importance_path),
                "current_batch_path": str(current_batch_path),
                "observability_summary_path": str(output_root / "reports" / "observability_summary.json"),
            },
            indent=2,
            sort_keys=True,
        )
    )

    observability_result = record_observability(
        artifact_root=output_root,
        report_dir=reports_dir,
        stage_name="customer_churn",
        run_name="DriftGuard customer churn pipeline",
        metrics={
            "train": train_metrics,
            "validation": val_metrics,
            "test": test_metrics,
            "current": current_metrics,
            "drift": drift_summary,
        },
        params={
            "data_path": str(Path(data_path).expanduser().resolve()),
            "random_state": random_state,
            "val_size": val_size,
            "test_size": test_size,
            "probability_threshold": probability_threshold,
            "drift_threshold": drift_threshold,
            "performance_drop_threshold": performance_drop_threshold,
            "numeric_features": CUSTOMER_CHURN_NUMERIC_FEATURES,
            "categorical_features": CUSTOMER_CHURN_CATEGORICAL_FEATURES,
        },
        tags={
            "stage": "customer_churn",
            "project": "DriftGuard Customer Churn",
            "model_type": "logistic_regression_gd",
        },
        artifact_paths={
            "cleaned_data": cleaned_data_path,
            "train_predictions": train_predictions_path,
            "validation_predictions": val_predictions_path,
            "test_predictions": test_predictions_path,
            "current_batch": current_batch_path,
            "model": model_path,
            "metrics": metrics_path,
            "feature_importance": feature_importance_path,
            "feature_importance_grouped": grouped_feature_importance_path,
            "drift_report": drift_report_path,
            "retrain_summary": retrain_summary_path,
            "promotion_summary": promotion_summary_path,
            "summary": summary_path,
        },
        numeric_features=list(CUSTOMER_CHURN_NUMERIC_FEATURES),
        categorical_features=list(CUSTOMER_CHURN_CATEGORICAL_FEATURES),
        drift_reference_frame=train_df,
        drift_current_frame=current_batch,
        classification_reference_frame=train_predictions,
        classification_current_frame=current_predictions,
        classification_target_column=CUSTOMER_CHURN_TARGET_COLUMN,
        classification_prediction_column="prediction",
        classification_probability_column="prediction_probability",
        experiment_name="DriftGuard Customer Churn::monitoring",
        model_registry=retrain_result.registry_snapshot,
    )

    return CustomerChurnRunResult(
        output_dir=output_root,
        cleaned_data_path=cleaned_data_path,
        train_predictions_path=train_predictions_path,
        val_predictions_path=val_predictions_path,
        test_predictions_path=test_predictions_path,
        current_batch_path=current_batch_path,
        model_path=model_path,
        metrics_path=metrics_path,
        feature_importance_path=feature_importance_path,
        grouped_feature_importance_path=grouped_feature_importance_path,
        drift_report_path=drift_report_path,
        retrain_summary_path=retrain_summary_path,
        promotion_summary_path=promotion_summary_path,
        candidate_model_path=candidate_model_path,
        promoted_model_path=retrain_result.promoted_model_path,
        promotion_archive_path=retrain_result.promotion_archive_path,
        promotion_reference_source=retrain_result.promotion_reference_source,
        promotion_reference_metrics=retrain_result.promotion_reference_metrics,
        champion_metrics=champion_metrics,
        summary_path=summary_path,
        observability_summary_path=observability_result.summary_path,
        train_metrics=train_metrics,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        current_metrics=current_metrics,
        drift_summary=drift_summary,
        retrain_recommended=retrain_recommended,
        retrain_reasons=retrain_reasons,
        retrain_promoted=retrain_result.promoted,
        history_store_path=observability_result.history_store_path,
        registry_store_path=retrain_result.registry_store_path,
        model_registry=observability_result.model_registry,
    )
