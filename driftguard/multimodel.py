from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from .churn import (
    CUSTOMER_CHURN_CATEGORICAL_FEATURES,
    CUSTOMER_CHURN_NUMERIC_FEATURES,
    CUSTOMER_CHURN_TARGET_COLUMN,
    prepare_customer_churn_frame,
    simulate_current_batch,
    split_train_val_test,
)
from .data import load_frame, split_frame
from .monitor import classification_metrics, drift_report, should_retrain


@dataclass
class SklearnChampionBundle:
    model_name: str
    pipeline: Any
    target_column: str
    feature_columns: list[str]
    numeric_features: list[str]
    categorical_features: list[str]
    metadata: dict[str, object] = field(default_factory=dict)
    metrics: dict[str, object] = field(default_factory=dict)

    def predict_proba(self, frame: pd.DataFrame) -> Any:
        return self.pipeline.predict_proba(frame[self.feature_columns])[:, 1]

    def predict(self, frame: pd.DataFrame, *, threshold: float = 0.5) -> Any:
        probabilities = self.predict_proba(frame)
        return (probabilities >= threshold).astype(int)

    def save(self, path: str | Path) -> Path:
        try:
            import joblib
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "joblib is not installed. Install the modeling extra to save the multi-model bundle."
            ) from exc

        destination = Path(path).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, destination)
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "SklearnChampionBundle":
        try:
            import joblib
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "joblib is not installed. Install the modeling extra to load the multi-model bundle."
            ) from exc

        source = Path(path).expanduser().resolve()
        return joblib.load(source)


@dataclass
class MultiModelCustomerChurnRunResult:
    output_dir: Path
    cleaned_data_path: Path
    current_batch_path: Path
    champion_bundle_path: Path
    leaderboard_path: Path
    retrain_leaderboard_path: Path | None
    drift_report_path: Path
    promotion_summary_path: Path
    summary_path: Path
    champion_model_name: str
    baseline_champion_name: str
    retrain_recommended: bool
    retrain_reasons: list[str]
    retrain_promoted: bool
    baseline_test_metrics: dict[str, float]
    baseline_current_metrics: dict[str, float]
    champion_test_metrics: dict[str, float]
    champion_current_metrics: dict[str, float]
    drift_summary: dict[str, object]
    leaderboard: list[dict[str, object]]
    retrain_leaderboard: list[dict[str, object]]
    sample_prediction: dict[str, object]


def _require_modeling_dependencies() -> dict[str, Any]:
    try:
        from sklearn.base import clone
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
        from xgboost import XGBClassifier
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "The multi-model churn pipeline requires scikit-learn and xgboost. "
            "Install the modeling extra with pip install -e \".[modeling]\"."
        ) from exc

    return {
        "clone": clone,
        "ColumnTransformer": ColumnTransformer,
        "RandomForestClassifier": RandomForestClassifier,
        "SimpleImputer": SimpleImputer,
        "LogisticRegression": LogisticRegression,
        "Pipeline": Pipeline,
        "OneHotEncoder": OneHotEncoder,
        "StandardScaler": StandardScaler,
        "XGBClassifier": XGBClassifier,
    }


def _build_preprocessor(deps: dict[str, Any]) -> Any:
    numeric_transformer = deps["Pipeline"](
        [
            ("imputer", deps["SimpleImputer"](strategy="median")),
            ("scaler", deps["StandardScaler"]()),
        ]
    )
    categorical_transformer = deps["Pipeline"](
        [
            ("imputer", deps["SimpleImputer"](strategy="most_frequent")),
            (
                "onehot",
                deps["OneHotEncoder"](handle_unknown="ignore"),
            ),
        ]
    )
    return deps["ColumnTransformer"](
        [
            ("num", numeric_transformer, list(CUSTOMER_CHURN_NUMERIC_FEATURES)),
            ("cat", categorical_transformer, list(CUSTOMER_CHURN_CATEGORICAL_FEATURES)),
        ]
    )


def _build_candidate_estimators(random_state: int, deps: dict[str, Any]) -> dict[str, Any]:
    return {
        "logistic_regression": deps["LogisticRegression"](
            max_iter=2000,
            class_weight="balanced",
            solver="liblinear",
            random_state=random_state,
        ),
        "random_forest": deps["RandomForestClassifier"](
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        ),
        "xgboost": deps["XGBClassifier"](
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def _build_pipeline(estimator: Any, deps: dict[str, Any]) -> Any:
    return deps["Pipeline"](
        [
            ("preprocessor", _build_preprocessor(deps)),
            ("model", estimator),
        ]
    )


def _evaluate_pipeline(
    pipeline: Any,
    frame: pd.DataFrame,
    *,
    threshold: float,
) -> dict[str, float]:
    probabilities = pipeline.predict_proba(frame[_customer_churn_feature_columns()])[:, 1]
    return classification_metrics(
        frame[CUSTOMER_CHURN_TARGET_COLUMN],
        probabilities,
        threshold=threshold,
    )


def _customer_churn_feature_columns() -> list[str]:
    return list(CUSTOMER_CHURN_NUMERIC_FEATURES) + list(CUSTOMER_CHURN_CATEGORICAL_FEATURES)


def _sorted_rows(rows: list[dict[str, object]], *keys: str) -> list[dict[str, object]]:
    def _sort_key(item: dict[str, object]) -> tuple[Any, ...]:
        values: list[Any] = []
        for key in keys:
            value = item.get(key)
            values.append(float(value) if isinstance(value, (int, float)) else float("-inf"))
        return tuple(values)

    return sorted(rows, key=_sort_key, reverse=True)


def _default_prediction_sample() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Age": 35,
                "Gender": "Male",
                "Tenure": 12,
                "Usage Frequency": 7,
                "Support Calls": 1,
                "Payment Delay": 0,
                "Subscription Type": "Standard",
                "Contract Length": "Annual",
                "Total Spend": 2400,
                "Last Interaction": 3,
            }
        ]
    )


def run_multimodel_customer_churn_pipeline(
    data_path: str | Path,
    output_dir: str | Path,
    *,
    random_state: int = 42,
    val_size: float = 0.15,
    test_size: float = 0.15,
    probability_threshold: float = 0.5,
    drift_threshold: float = 0.2,
    performance_drop_threshold: float = 0.05,
) -> MultiModelCustomerChurnRunResult:
    deps = _require_modeling_dependencies()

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

    feature_columns = _customer_churn_feature_columns()
    candidates = _build_candidate_estimators(random_state=random_state, deps=deps)
    pipelines: dict[str, Any] = {}
    metrics_by_model: dict[str, dict[str, dict[str, float]]] = {}
    leaderboard_rows: list[dict[str, object]] = []

    for model_name, estimator in candidates.items():
        pipeline = _build_pipeline(deps["clone"](estimator), deps)
        pipeline.fit(train_df[feature_columns], train_df[CUSTOMER_CHURN_TARGET_COLUMN])

        train_metrics = _evaluate_pipeline(pipeline, train_df, threshold=probability_threshold)
        val_metrics = _evaluate_pipeline(pipeline, val_df, threshold=probability_threshold)
        test_metrics = _evaluate_pipeline(pipeline, test_df, threshold=probability_threshold)

        pipelines[model_name] = pipeline
        metrics_by_model[model_name] = {
            "train": train_metrics,
            "validation": val_metrics,
            "test": test_metrics,
        }
        leaderboard_rows.append(
            {
                "model": model_name,
                "train_roc_auc": train_metrics["roc_auc"],
                "validation_roc_auc": val_metrics["roc_auc"],
                "test_roc_auc": test_metrics["roc_auc"],
                "validation_f1": val_metrics["f1"],
                "test_f1": test_metrics["f1"],
            }
        )

    leaderboard_rows = _sorted_rows(leaderboard_rows, "validation_roc_auc", "validation_f1")
    baseline_champion_name = str(leaderboard_rows[0]["model"])
    baseline_champion = pipelines[baseline_champion_name]
    baseline_test_metrics = metrics_by_model[baseline_champion_name]["test"]

    current_batch = simulate_current_batch(val_df, random_state=random_state + 7)
    current_batch_path = data_dir / "simulated_current_batch.csv"
    current_batch.to_csv(current_batch_path, index=False)

    drift_summary = drift_report(
        train_df,
        current_batch,
        numeric_features=CUSTOMER_CHURN_NUMERIC_FEATURES,
        categorical_features=CUSTOMER_CHURN_CATEGORICAL_FEATURES,
    )
    baseline_current_metrics = _evaluate_pipeline(
        baseline_champion,
        current_batch,
        threshold=probability_threshold,
    )
    retrain_recommended, retrain_reasons = should_retrain(
        drift_summary,
        drift_threshold=drift_threshold,
        current_metrics=baseline_current_metrics,
        baseline_metrics=baseline_test_metrics,
        performance_drop_threshold=performance_drop_threshold,
    )

    retrain_leaderboard_rows: list[dict[str, object]] = []
    champion_name = baseline_champion_name
    champion_pipeline = baseline_champion
    champion_test_metrics = baseline_test_metrics
    champion_current_metrics = baseline_current_metrics
    retrain_promoted = False
    promotion_reference_metrics: dict[str, float] | None = None
    promoted_metrics: dict[str, float] | None = None

    if retrain_recommended:
        current_train_df, current_eval_df = split_frame(
            current_batch,
            target_column=CUSTOMER_CHURN_TARGET_COLUMN,
            test_size=test_size,
            random_state=random_state + 19,
        )
        retrain_source = pd.concat([train_df, val_df, current_train_df], ignore_index=True)

        for model_name, estimator in candidates.items():
            candidate_pipeline = _build_pipeline(deps["clone"](estimator), deps)
            candidate_pipeline.fit(retrain_source[feature_columns], retrain_source[CUSTOMER_CHURN_TARGET_COLUMN])
            current_eval_metrics = _evaluate_pipeline(
                candidate_pipeline,
                current_eval_df,
                threshold=probability_threshold,
            )
            test_metrics = _evaluate_pipeline(
                candidate_pipeline,
                test_df,
                threshold=probability_threshold,
            )
            retrain_leaderboard_rows.append(
                {
                    "model": model_name,
                    "current_eval_roc_auc": current_eval_metrics["roc_auc"],
                    "current_eval_f1": current_eval_metrics["f1"],
                    "test_roc_auc": test_metrics["roc_auc"],
                    "test_f1": test_metrics["f1"],
                }
            )
            pipelines[f"{model_name}__candidate"] = candidate_pipeline
            metrics_by_model[f"{model_name}__candidate"] = {
                "current_eval": current_eval_metrics,
                "test": test_metrics,
            }

        retrain_leaderboard_rows = _sorted_rows(
            retrain_leaderboard_rows,
            "current_eval_roc_auc",
            "current_eval_f1",
        )
        best_candidate_name = str(retrain_leaderboard_rows[0]["model"])
        baseline_eval_metrics = _evaluate_pipeline(
            baseline_champion,
            current_eval_df,
            threshold=probability_threshold,
        )
        best_candidate_metrics = metrics_by_model[f"{best_candidate_name}__candidate"]["current_eval"]

        if float(best_candidate_metrics["roc_auc"]) > float(baseline_eval_metrics["roc_auc"]):
            champion_name = best_candidate_name
            champion_pipeline = pipelines[f"{best_candidate_name}__candidate"]
            champion_test_metrics = metrics_by_model[f"{best_candidate_name}__candidate"]["test"]
            champion_current_metrics = _evaluate_pipeline(
                champion_pipeline,
                current_batch,
                threshold=probability_threshold,
            )
            retrain_promoted = True
            promotion_reference_metrics = baseline_eval_metrics
            promoted_metrics = best_candidate_metrics
        else:
            promotion_reference_metrics = baseline_eval_metrics
            promoted_metrics = baseline_eval_metrics

    champion_bundle = SklearnChampionBundle(
        model_name=champion_name,
        pipeline=champion_pipeline,
        target_column=CUSTOMER_CHURN_TARGET_COLUMN,
        feature_columns=feature_columns,
        numeric_features=list(CUSTOMER_CHURN_NUMERIC_FEATURES),
        categorical_features=list(CUSTOMER_CHURN_CATEGORICAL_FEATURES),
        metadata={
            "dataset": Path(data_path).expanduser().resolve().name,
            "pipeline": "customer_churn_multimodel",
            "baseline_champion": baseline_champion_name,
            "promoted": retrain_promoted,
            "probability_threshold": probability_threshold,
        },
        metrics={
            "baseline_test": baseline_test_metrics,
            "baseline_current": baseline_current_metrics,
            "champion_test": champion_test_metrics,
            "champion_current": champion_current_metrics,
            "leaderboard": leaderboard_rows,
            "retrain_leaderboard": retrain_leaderboard_rows,
        },
    )
    champion_bundle_path = output_root / "champion_model.joblib"
    champion_bundle.save(champion_bundle_path)

    leaderboard_path = reports_dir / "multimodel_leaderboard.json"
    leaderboard_path.write_text(json.dumps(leaderboard_rows, indent=2, sort_keys=True))

    retrain_leaderboard_path: Path | None = None
    if retrain_leaderboard_rows:
        retrain_leaderboard_path = reports_dir / "multimodel_retrain_leaderboard.json"
        retrain_leaderboard_path.write_text(json.dumps(retrain_leaderboard_rows, indent=2, sort_keys=True))

    drift_report_path = reports_dir / "multimodel_drift_report.json"
    drift_report_path.write_text(
        json.dumps(
            {
                "drift_summary": drift_summary,
                "baseline_current_metrics": baseline_current_metrics,
                "baseline_test_metrics": baseline_test_metrics,
                "retrain_recommended": retrain_recommended,
                "retrain_reasons": retrain_reasons,
            },
            indent=2,
            sort_keys=True,
        )
    )

    sample_frame = _default_prediction_sample()
    sample_probability = float(champion_bundle.predict_proba(sample_frame)[0])
    sample_prediction = int(sample_probability >= probability_threshold)
    sample_prediction_payload = {
        "input": sample_frame.iloc[0].to_dict(),
        "probability": sample_probability,
        "prediction": sample_prediction,
        "threshold": probability_threshold,
        "model_name": champion_name,
    }

    promotion_summary_path = reports_dir / "multimodel_promotion_summary.json"
    promotion_summary_path.write_text(
        json.dumps(
            {
                "baseline_champion": baseline_champion_name,
                "promoted_model": champion_name,
                "promoted": retrain_promoted,
                "retrain_recommended": retrain_recommended,
                "retrain_reasons": retrain_reasons,
                "promotion_reference_metrics": promotion_reference_metrics,
                "promoted_metrics": promoted_metrics,
                "baseline_test_metrics": baseline_test_metrics,
                "baseline_current_metrics": baseline_current_metrics,
                "champion_test_metrics": champion_test_metrics,
                "champion_current_metrics": champion_current_metrics,
                "sample_prediction": sample_prediction_payload,
            },
            indent=2,
            sort_keys=True,
        )
    )

    summary_path = reports_dir / "multimodel_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "source_data_path": str(Path(data_path).expanduser().resolve()),
                "output_dir": str(output_root),
                "leaderboard_path": str(leaderboard_path),
                "retrain_leaderboard_path": str(retrain_leaderboard_path) if retrain_leaderboard_path else None,
                "drift_report_path": str(drift_report_path),
                "promotion_summary_path": str(promotion_summary_path),
                "champion_bundle_path": str(champion_bundle_path),
                "baseline_champion": baseline_champion_name,
                "champion_model": champion_name,
                "retrain_recommended": retrain_recommended,
                "retrain_reasons": retrain_reasons,
                "retrain_promoted": retrain_promoted,
                "baseline_test_metrics": baseline_test_metrics,
                "baseline_current_metrics": baseline_current_metrics,
                "champion_test_metrics": champion_test_metrics,
                "champion_current_metrics": champion_current_metrics,
                "drift_summary": drift_summary,
                "sample_prediction": sample_prediction_payload,
            },
            indent=2,
            sort_keys=True,
        )
    )

    return MultiModelCustomerChurnRunResult(
        output_dir=output_root,
        cleaned_data_path=cleaned_data_path,
        current_batch_path=current_batch_path,
        champion_bundle_path=champion_bundle_path,
        leaderboard_path=leaderboard_path,
        retrain_leaderboard_path=retrain_leaderboard_path,
        drift_report_path=drift_report_path,
        promotion_summary_path=promotion_summary_path,
        summary_path=summary_path,
        champion_model_name=champion_name,
        baseline_champion_name=baseline_champion_name,
        retrain_recommended=retrain_recommended,
        retrain_reasons=retrain_reasons,
        retrain_promoted=retrain_promoted,
        baseline_test_metrics=baseline_test_metrics,
        baseline_current_metrics=baseline_current_metrics,
        champion_test_metrics=champion_test_metrics,
        champion_current_metrics=champion_current_metrics,
        drift_summary=drift_summary,
        leaderboard=leaderboard_rows,
        retrain_leaderboard=retrain_leaderboard_rows,
        sample_prediction=sample_prediction_payload,
    )
