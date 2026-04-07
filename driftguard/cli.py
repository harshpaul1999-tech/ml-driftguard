from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config
from .churn import run_customer_churn_pipeline
from .data import infer_feature_columns, load_frame
from .monitor import drift_report
from .multimodel import run_multimodel_customer_churn_pipeline
from .retrain import retrain_if_needed
from .serve import bootstrap_serve, run_server
from .train import train_from_config


def _load_current_reference(config_path: str | Path, current_path: str | Path | None = None):
    config = load_config(config_path)
    reference = load_frame(
        config.resolve(config.data_path),
        parse_dates=[config.timestamp_column] if config.timestamp_column else None,
    )
    if current_path is None:
        current_path = config.current_data_path
    current = load_frame(
        config.resolve(current_path),
        parse_dates=[config.timestamp_column] if config.timestamp_column else None,
    )
    return config, reference, current


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="driftguard", description="DriftGuard ML pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train the baseline model")
    train_parser.add_argument("--config", default="configs/default.json")

    monitor_parser = subparsers.add_parser("monitor", help="Generate a drift report")
    monitor_parser.add_argument("--config", default="configs/default.json")
    monitor_parser.add_argument("--current", default=None, help="Optional override for the current batch CSV")

    retrain_parser = subparsers.add_parser("retrain", help="Retrain when drift or decay is detected")
    retrain_parser.add_argument("--config", default="configs/default.json")
    retrain_parser.add_argument("--current", default=None, help="Optional override for the current batch CSV")

    serve_parser = subparsers.add_parser("serve", help="Run the prediction API")
    serve_parser.add_argument("--model-path", default="artifacts/customer_churn/model.pkl")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("--threshold", type=float, default=0.5)

    bootstrap_serve_parser = subparsers.add_parser(
        "bootstrap-serve",
        help="Bootstrap a model if needed and run the prediction API",
    )
    bootstrap_serve_parser.add_argument("--model-path", default="artifacts/customer_churn/model.pkl")
    bootstrap_serve_parser.add_argument("--bootstrap-config", default="configs/default.json")
    bootstrap_serve_parser.add_argument("--host", default="127.0.0.1")
    bootstrap_serve_parser.add_argument("--port", type=int, default=8000)
    bootstrap_serve_parser.add_argument("--threshold", type=float, default=0.5)

    churn_parser = subparsers.add_parser("customer-churn", help="Run the customer churn project pipeline")
    churn_parser.add_argument(
        "--data-path",
        required=True,
        help="Path to customer_churn_dataset-training-master.csv",
    )
    churn_parser.add_argument(
        "--output-dir",
        default="artifacts/customer_churn",
        help="Directory where model artifacts and reports will be saved",
    )
    churn_parser.add_argument("--random-state", type=int, default=42)
    churn_parser.add_argument("--val-size", type=float, default=0.15)
    churn_parser.add_argument("--test-size", type=float, default=0.15)
    churn_parser.add_argument("--threshold", type=float, default=0.5)
    churn_parser.add_argument("--drift-threshold", type=float, default=0.2)
    churn_parser.add_argument("--performance-drop-threshold", type=float, default=0.05)

    multimodel_parser = subparsers.add_parser(
        "customer-churn-multimodel",
        help="Run the multi-model customer churn pipeline",
    )
    multimodel_parser.add_argument(
        "--data-path",
        required=True,
        help="Path to customer_churn_dataset-training-master.csv",
    )
    multimodel_parser.add_argument(
        "--output-dir",
        default="artifacts/customer_churn_multimodel",
        help="Directory where the multi-model artifacts and reports will be saved",
    )
    multimodel_parser.add_argument("--random-state", type=int, default=42)
    multimodel_parser.add_argument("--val-size", type=float, default=0.15)
    multimodel_parser.add_argument("--test-size", type=float, default=0.15)
    multimodel_parser.add_argument("--threshold", type=float, default=0.5)
    multimodel_parser.add_argument("--drift-threshold", type=float, default=0.2)
    multimodel_parser.add_argument("--performance-drop-threshold", type=float, default=0.05)

    args = parser.parse_args(argv)

    if args.command == "train":
        result = train_from_config(args.config)
        print(json.dumps(
            {
                "artifact_root": str(result.artifact_root),
                "model_path": str(result.model_path),
                "report_dir": str(result.report_dir),
                "observability_summary_path": str(result.observability_summary_path)
                if result.observability_summary_path
                else None,
                "history_store_path": str(result.history_store_path) if result.history_store_path else None,
                "model_registry": result.model_registry,
                "train_metrics": result.train_metrics,
                "test_metrics": result.test_metrics,
            },
            indent=2,
            sort_keys=True,
        ))
        return 0

    if args.command == "monitor":
        config, reference, current = _load_current_reference(args.config, args.current)
        numeric_features, categorical_features = (
            (list(config.numeric_features), list(config.categorical_features))
            if config.numeric_features or config.categorical_features
            else infer_feature_columns(
                reference,
                target_column=config.target_column,
                timestamp_column=config.timestamp_column or None,
                id_column=config.id_column or None,
                exclusions=config.feature_exclusions,
            )
        )
        report = drift_report(
            reference,
            current,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    if args.command == "retrain":
        config, reference, current = _load_current_reference(args.config, args.current)
        result = retrain_if_needed(reference, current, config)
        print(json.dumps(
            {
                "retrained": result.retrained,
                "promoted": result.promoted,
                "reasons": result.reasons,
                "drift_summary": result.drift_summary,
                "current_metrics": result.current_metrics,
                "baseline_metrics": result.baseline_metrics,
                "candidate_metrics": result.candidate_metrics,
                "candidate_root": str(result.candidate_root) if result.candidate_root else None,
                "candidate_observability_summary_path": str(result.candidate_root / "reports" / "observability_summary.json")
                if result.candidate_root
                else None,
                "registry_store_path": str(result.registry_store_path) if result.registry_store_path else None,
                "candidate_version_id": result.candidate_version_id,
                "archived_version_id": result.archived_version_id,
                "promoted_version_id": result.promoted_version_id,
                "registry_snapshot": result.registry_snapshot,
            },
            indent=2,
            sort_keys=True,
        ))
        return 0

    if args.command == "serve":
        run_server(
            args.model_path,
            host=args.host,
            port=args.port,
            probability_threshold=args.threshold,
        )
        return 0

    if args.command == "bootstrap-serve":
        bootstrap_serve(
            args.model_path,
            bootstrap_config=args.bootstrap_config,
            host=args.host,
            port=args.port,
            probability_threshold=args.threshold,
        )
        return 0

    if args.command == "customer-churn":
        result = run_customer_churn_pipeline(
            args.data_path,
            args.output_dir,
            random_state=args.random_state,
            val_size=args.val_size,
            test_size=args.test_size,
            probability_threshold=args.threshold,
            drift_threshold=args.drift_threshold,
            performance_drop_threshold=args.performance_drop_threshold,
        )
        print(json.dumps(
            {
                "output_dir": str(result.output_dir),
                "cleaned_data_path": str(result.cleaned_data_path),
                "train_predictions_path": str(result.train_predictions_path),
                "val_predictions_path": str(result.val_predictions_path),
                "test_predictions_path": str(result.test_predictions_path),
                "current_batch_path": str(result.current_batch_path),
                "model_path": str(result.model_path),
                "metrics_path": str(result.metrics_path),
                "feature_importance_path": str(result.feature_importance_path),
                "grouped_feature_importance_path": str(result.grouped_feature_importance_path),
                "drift_report_path": str(result.drift_report_path),
                "retrain_summary_path": str(result.retrain_summary_path) if result.retrain_summary_path else None,
                "promotion_summary_path": str(result.promotion_summary_path),
                "candidate_model_path": str(result.candidate_model_path) if result.candidate_model_path else None,
                "promoted_model_path": str(result.promoted_model_path) if result.promoted_model_path else None,
                "promotion_archive_path": str(result.promotion_archive_path) if result.promotion_archive_path else None,
                "promotion_reference_source": result.promotion_reference_source,
                "promotion_reference_metrics": result.promotion_reference_metrics,
                "champion_metrics": result.champion_metrics,
                "summary_path": str(result.summary_path),
                "observability_summary_path": str(result.observability_summary_path)
                if result.observability_summary_path
                else None,
                "train_metrics": result.train_metrics,
                "val_metrics": result.val_metrics,
                "test_metrics": result.test_metrics,
                "current_metrics": result.current_metrics,
                "drift_summary": result.drift_summary,
                "retrain_recommended": result.retrain_recommended,
                "retrain_reasons": result.retrain_reasons,
                "retrain_promoted": result.retrain_promoted,
                "history_store_path": str(result.history_store_path) if result.history_store_path else None,
                "registry_store_path": str(result.registry_store_path) if result.registry_store_path else None,
                "model_registry": result.model_registry,
            },
            indent=2,
            sort_keys=True,
        ))
        return 0

    if args.command == "customer-churn-multimodel":
        result = run_multimodel_customer_churn_pipeline(
            args.data_path,
            args.output_dir,
            random_state=args.random_state,
            val_size=args.val_size,
            test_size=args.test_size,
            probability_threshold=args.threshold,
            drift_threshold=args.drift_threshold,
            performance_drop_threshold=args.performance_drop_threshold,
        )
        print(json.dumps(
            {
                "output_dir": str(result.output_dir),
                "cleaned_data_path": str(result.cleaned_data_path),
                "current_batch_path": str(result.current_batch_path),
                "champion_bundle_path": str(result.champion_bundle_path),
                "leaderboard_path": str(result.leaderboard_path),
                "retrain_leaderboard_path": str(result.retrain_leaderboard_path)
                if result.retrain_leaderboard_path
                else None,
                "drift_report_path": str(result.drift_report_path),
                "promotion_summary_path": str(result.promotion_summary_path),
                "summary_path": str(result.summary_path),
                "baseline_champion_name": result.baseline_champion_name,
                "champion_model_name": result.champion_model_name,
                "retrain_recommended": result.retrain_recommended,
                "retrain_reasons": result.retrain_reasons,
                "retrain_promoted": result.retrain_promoted,
                "baseline_test_metrics": result.baseline_test_metrics,
                "baseline_current_metrics": result.baseline_current_metrics,
                "champion_test_metrics": result.champion_test_metrics,
                "champion_current_metrics": result.champion_current_metrics,
                "drift_summary": result.drift_summary,
                "leaderboard": result.leaderboard,
                "retrain_leaderboard": result.retrain_leaderboard,
                "sample_prediction": result.sample_prediction,
            },
            indent=2,
            sort_keys=True,
        ))
        return 0

    return 1
