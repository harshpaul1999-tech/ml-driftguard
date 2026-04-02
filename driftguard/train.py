from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import DriftGuardConfig, load_config
from .data import coerce_binary_target, dataset_profile, infer_feature_columns, load_frame, split_frame
from .model import LogisticRegressionGD, ModelBundle, TabularPreprocessor
from .observability import record_observability


@dataclass
class TrainingResult:
    artifact_root: Path
    model_path: Path
    report_dir: Path
    profile_path: Path
    metrics_path: Path
    predictions_path: Path
    feature_weights_path: Path
    observability_summary_path: Path | None
    train_metrics: dict[str, float]
    test_metrics: dict[str, float]
    feature_columns: list[str]
    numeric_features: list[str]
    categorical_features: list[str]
    history_store_path: Path | None = None
    model_registry: dict[str, object] | None = None


def _resolve_feature_lists(frame: pd.DataFrame, config: DriftGuardConfig) -> tuple[list[str], list[str]]:
    if config.numeric_features or config.categorical_features:
        return list(config.numeric_features), list(config.categorical_features)
    return infer_feature_columns(
        frame,
        target_column=config.target_column,
        timestamp_column=config.timestamp_column or None,
        id_column=config.id_column or None,
        exclusions=config.feature_exclusions,
    )


def _artifact_paths(config: DriftGuardConfig, output_dir: str | Path | None = None) -> tuple[Path, Path, Path]:
    if output_dir is None:
        artifact_root = config.resolve(Path(config.model_path).parent)
    else:
        artifact_root = config.resolve(output_dir)
    report_dir = artifact_root / "reports"
    model_path = artifact_root / "model.pkl"
    return artifact_root, report_dir, model_path


def train_from_dataframe(
    frame: pd.DataFrame,
    config: DriftGuardConfig,
    *,
    output_dir: str | Path | None = None,
) -> TrainingResult:
    artifact_root, report_dir, model_path = _artifact_paths(config, output_dir=output_dir)
    artifact_root.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    working = frame.copy().reset_index(drop=True)
    working[config.target_column] = coerce_binary_target(working[config.target_column])

    if config.timestamp_column in working.columns and config.timestamp_column:
        working[config.timestamp_column] = pd.to_datetime(working[config.timestamp_column], errors="coerce")

    numeric_features, categorical_features = _resolve_feature_lists(working, config)
    train_df, test_df = split_frame(
        working,
        target_column=config.target_column,
        timestamp_column=config.timestamp_column or None,
        test_size=config.test_size,
        random_state=config.random_state,
    )

    preprocessor = TabularPreprocessor(numeric_features=numeric_features, categorical_features=categorical_features)
    x_train = preprocessor.fit_transform(train_df)
    x_test = preprocessor.transform(test_df)
    y_train = train_df[config.target_column].astype(int).to_numpy()
    y_test = test_df[config.target_column].astype(int).to_numpy()

    model = LogisticRegressionGD(
        learning_rate=config.learning_rate,
        epochs=config.epochs,
        l2=config.l2,
    )
    model.fit(x_train, y_train)

    bundle = ModelBundle(
        preprocessor=preprocessor,
        model=model,
        target_column=config.target_column,
        feature_columns=list(preprocessor.feature_names),
        metadata={
            "project_name": config.project_name,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "artifact_root": str(artifact_root),
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
        },
    )

    train_metrics = bundle.evaluate(train_df, threshold=config.probability_threshold)
    test_metrics = bundle.evaluate(test_df, threshold=config.probability_threshold)
    bundle.metrics = {"train": train_metrics, "test": test_metrics}
    bundle.save(model_path)

    profile = dataset_profile(working, target_column=config.target_column)
    profile_path = report_dir / "dataset_profile.json"
    metrics_path = report_dir / "metrics.json"
    predictions_path = report_dir / "holdout_predictions.csv"
    feature_weights_path = report_dir / "feature_weights.csv"

    profile_path.write_text(json.dumps(profile, indent=2, sort_keys=True))
    metrics_path.write_text(json.dumps(bundle.metrics, indent=2, sort_keys=True))

    holdout_predictions = test_df.copy()
    holdout_predictions["prediction_probability"] = bundle.predict_proba(test_df)
    holdout_predictions["prediction"] = (
        holdout_predictions["prediction_probability"] >= config.probability_threshold
    ).astype(int)
    holdout_predictions.to_csv(predictions_path, index=False)

    bundle.explain(top_n=min(25, len(bundle.feature_columns))).to_csv(feature_weights_path, index=False)

    summary_path = report_dir / "training_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "artifact_root": str(artifact_root),
                "model_path": str(model_path),
                "report_dir": str(report_dir),
                "observability_summary_path": str(report_dir / "observability_summary.json"),
                "feature_count": len(bundle.feature_columns),
                "train_rows": int(len(train_df)),
                "test_rows": int(len(test_df)),
                "feature_columns": bundle.feature_columns,
                "numeric_features": numeric_features,
                "categorical_features": categorical_features,
                "train_metrics": train_metrics,
                "test_metrics": test_metrics,
            },
            indent=2,
            sort_keys=True,
        )
    )

    train_predictions = train_df.copy()
    train_predictions["prediction_probability"] = bundle.predict_proba(train_df)
    train_predictions["prediction"] = (
        train_predictions["prediction_probability"] >= config.probability_threshold
    ).astype(int)

    observability_result = record_observability(
        artifact_root=artifact_root,
        report_dir=report_dir,
        stage_name="train",
        run_name=f"{config.project_name} train",
        metrics={
            "train": train_metrics,
            "test": test_metrics,
        },
        params={
            "project_name": config.project_name,
            "target_column": config.target_column,
            "learning_rate": config.learning_rate,
            "epochs": config.epochs,
            "l2": config.l2,
            "test_size": config.test_size,
            "random_state": config.random_state,
            "probability_threshold": config.probability_threshold,
            "drift_threshold": config.drift_threshold,
            "performance_drop_threshold": config.performance_drop_threshold,
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
        },
        tags={
            "stage": "train",
            "project": config.project_name,
            "model_type": "logistic_regression_gd",
        },
        artifact_paths={
            "model": model_path,
            "profile": profile_path,
            "metrics": metrics_path,
            "predictions": predictions_path,
            "feature_weights": feature_weights_path,
            "summary": summary_path,
            "training_summary": summary_path,
        },
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        drift_reference_frame=train_df,
        drift_current_frame=test_df,
        classification_reference_frame=train_predictions,
        classification_current_frame=holdout_predictions,
        classification_target_column=config.target_column,
        classification_prediction_column="prediction",
        classification_probability_column="prediction_probability",
        experiment_name=f"{config.project_name}::train",
    )

    return TrainingResult(
        artifact_root=artifact_root,
        model_path=model_path,
        report_dir=report_dir,
        profile_path=profile_path,
        metrics_path=metrics_path,
        predictions_path=predictions_path,
        feature_weights_path=feature_weights_path,
        observability_summary_path=observability_result.summary_path,
        history_store_path=observability_result.history_store_path,
        model_registry=observability_result.model_registry,
        train_metrics=train_metrics,
        test_metrics=test_metrics,
        feature_columns=bundle.feature_columns,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )


def train_from_config(config_path: str | Path) -> TrainingResult:
    config = load_config(config_path)
    data_path = config.resolve(config.data_path)
    frame = load_frame(data_path, parse_dates=[config.timestamp_column] if config.timestamp_column else None)
    return train_from_dataframe(frame, config)
