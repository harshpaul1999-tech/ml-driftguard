from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import DriftGuardConfig
from .data import coerce_binary_target
from .model import ModelBundle
from .monitor import drift_report, should_retrain
from .train import train_from_dataframe
from .versioning import ModelRegistryStore, load_registry_snapshot


@dataclass
class RetrainResult:
    retrained: bool
    promoted: bool
    reasons: list[str]
    drift_summary: dict[str, object]
    current_metrics: dict[str, float] | None
    baseline_metrics: dict[str, float] | None
    candidate_metrics: dict[str, float] | None
    candidate_root: Path | None
    production_root: Path | None
    promotion_archive_path: Path | None
    promoted_model_path: Path | None
    promotion_reference_source: str | None
    promotion_reference_metrics: dict[str, float] | None
    report_path: Path | None
    registry_store_path: Path | None = None
    candidate_version_id: str | None = None
    archived_version_id: str | None = None
    promoted_version_id: str | None = None
    registry_snapshot: dict[str, object] | None = None


def _copy_tree(source_dir: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    model_file = source_dir / "model.pkl"
    if model_file.exists():
        shutil.copy2(model_file, target_dir / "model.pkl")

    source_reports = source_dir / "reports"
    target_reports = target_dir / "reports"
    if source_reports.exists():
        target_reports.mkdir(parents=True, exist_ok=True)
        for item in source_reports.iterdir():
            if item.is_file():
                shutil.copy2(item, target_reports / item.name)


def retrain_if_needed(
    reference_frame: pd.DataFrame,
    current_frame: pd.DataFrame,
    config: DriftGuardConfig,
    *,
    production_model_path: str | Path | None = None,
) -> RetrainResult:
    current_frame = current_frame.copy().reset_index(drop=True)
    current_frame[config.target_column] = coerce_binary_target(current_frame[config.target_column])

    if config.timestamp_column in reference_frame.columns and config.timestamp_column:
        reference_frame = reference_frame.copy()
        reference_frame[config.timestamp_column] = pd.to_datetime(reference_frame[config.timestamp_column], errors="coerce")
    if config.timestamp_column in current_frame.columns and config.timestamp_column:
        current_frame[config.timestamp_column] = pd.to_datetime(current_frame[config.timestamp_column], errors="coerce")

    if config.numeric_features or config.categorical_features:
        numeric_features = list(config.numeric_features)
        categorical_features = list(config.categorical_features)
    else:
        from .data import infer_feature_columns

        numeric_features, categorical_features = infer_feature_columns(
            reference_frame,
            target_column=config.target_column,
            timestamp_column=config.timestamp_column or None,
            id_column=config.id_column or None,
            exclusions=config.feature_exclusions,
        )

    drift_summary = drift_report(
        reference_frame,
        current_frame,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )

    baseline_path = config.resolve(production_model_path) if production_model_path else config.resolve(config.model_path)
    baseline_bundle = ModelBundle.load(baseline_path) if baseline_path.exists() else None
    current_metrics = baseline_bundle.evaluate(current_frame, threshold=config.probability_threshold) if baseline_bundle else None
    baseline_metrics = baseline_bundle.metrics.get("test") if baseline_bundle and baseline_bundle.metrics else None
    production_root = baseline_path.parent if baseline_path.exists() else config.resolve(Path(config.model_path).parent)
    registry_store_path = production_root / "registry" / "model_registry.sqlite"
    existing_registry = load_registry_snapshot(registry_store_path, limit=1)
    parent_version_id = None
    if existing_registry and existing_registry.get("latest_version"):
        parent_version_id = existing_registry["latest_version"].get("version_id")

    should_run, reasons = should_retrain(
        drift_summary,
        drift_threshold=config.drift_threshold,
        current_metrics=current_metrics,
        baseline_metrics=baseline_metrics,
        performance_drop_threshold=config.performance_drop_threshold,
    )
    if not should_run:
        return RetrainResult(
            retrained=False,
            promoted=False,
            reasons=reasons,
            drift_summary=drift_summary,
            current_metrics=current_metrics,
            baseline_metrics=baseline_metrics,
            candidate_metrics=None,
            candidate_root=None,
            production_root=production_root,
            promotion_archive_path=None,
            promoted_model_path=None,
            promotion_reference_source=None,
            promotion_reference_metrics=current_metrics or baseline_metrics,
            report_path=None,
            registry_store_path=registry_store_path,
            registry_snapshot=existing_registry,
        )

    staging_root = production_root / "staging"
    candidate_result = train_from_dataframe(current_frame, config, output_dir=staging_root)
    candidate_bundle = ModelBundle.load(candidate_result.model_path)
    candidate_metrics = candidate_bundle.metrics.get("test") if candidate_bundle.metrics else candidate_result.test_metrics
    registry_store = ModelRegistryStore(registry_store_path)
    candidate_version = registry_store.record_snapshot(
        source_dir=candidate_result.artifact_root,
        stage_name="customer_churn",
        run_name="DriftGuard customer churn pipeline",
        state="candidate",
        promoted=False,
        parent_version_id=parent_version_id,
        artifact_root=candidate_result.artifact_root,
        report_dir=candidate_result.report_dir,
        metrics=candidate_metrics,
        notes=reasons,
    )
    candidate_auc = candidate_metrics.get("roc_auc") if candidate_metrics else None
    promotion_reference_metrics = current_metrics or baseline_metrics
    promotion_reference_source = "current_metrics" if current_metrics else "baseline_metrics"
    reference_auc = promotion_reference_metrics.get("roc_auc") if promotion_reference_metrics else None

    promoted = False
    archived_version = None
    promoted_version = None
    if candidate_auc is None:
        promoted = False
    elif reference_auc is None:
        promoted = True
    elif candidate_auc >= float(reference_auc) - config.performance_drop_threshold:
        promoted = True

    promotion_archive_path = None
    if promoted:
        archived_version = registry_store.record_snapshot(
            source_dir=production_root,
            stage_name="customer_churn",
            run_name="DriftGuard customer churn pipeline",
            state="archived_champion",
            promoted=False,
            parent_version_id=parent_version_id,
            artifact_root=production_root,
            report_dir=production_root / "reports",
            metrics=current_metrics or baseline_metrics,
            notes=["Archived the previous production champion before promotion."],
        )
        promotion_archive_path = Path(archived_version.version_dir)
        _copy_tree(staging_root, production_root)
        promoted_version = registry_store.record_snapshot(
            source_dir=production_root,
            stage_name="customer_churn",
            run_name="DriftGuard customer churn pipeline",
            state="promoted_champion",
            promoted=True,
            parent_version_id=archived_version.version_id,
            artifact_root=production_root,
            report_dir=production_root / "reports",
            metrics=candidate_metrics,
            notes=["Promoted retrained candidate after drift review."],
        )

    registry_snapshot = registry_store.snapshot(limit=5)
    report_path = candidate_result.report_dir / "retrain_summary.json"
    report_path.write_text(
        json.dumps(
            {
                "retrained": True,
                "promoted": promoted,
                "reasons": reasons,
                "drift_summary": drift_summary,
                "current_metrics": current_metrics,
                "baseline_metrics": baseline_metrics,
                "candidate_metrics": candidate_metrics,
                "candidate_root": str(candidate_result.artifact_root),
                "candidate_observability_summary_path": str(candidate_result.observability_summary_path)
                if candidate_result.observability_summary_path
                else None,
                "production_root": str(production_root),
                "promotion_reference_source": promotion_reference_source,
                "promotion_reference_metrics": promotion_reference_metrics,
                "promotion_archive_path": str(promotion_archive_path) if promotion_archive_path else None,
                "promoted_model_path": str(production_root / "model.pkl") if promoted else None,
                "registry_store_path": str(registry_store_path),
                "candidate_version_id": candidate_version.version_id,
                "archived_version_id": archived_version.version_id if archived_version else None,
                "promoted_version_id": promoted_version.version_id if promoted_version else None,
                "registry_snapshot": registry_snapshot,
            },
            indent=2,
            sort_keys=True,
        )
    )

    return RetrainResult(
        retrained=True,
        promoted=promoted,
        reasons=reasons,
        drift_summary=drift_summary,
        current_metrics=current_metrics,
        baseline_metrics=baseline_metrics,
        candidate_metrics=candidate_metrics,
        candidate_root=candidate_result.artifact_root,
        production_root=production_root,
        promotion_archive_path=promotion_archive_path,
        promoted_model_path=production_root / "model.pkl" if promoted else None,
        promotion_reference_source=promotion_reference_source,
        promotion_reference_metrics=promotion_reference_metrics,
        report_path=report_path,
        registry_store_path=registry_store_path,
        candidate_version_id=candidate_version.version_id,
        archived_version_id=archived_version.version_id if archived_version else None,
        promoted_version_id=promoted_version.version_id if promoted_version else None,
        registry_snapshot=registry_snapshot,
    )
