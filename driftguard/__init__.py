"""DriftGuard package."""

from .config import DriftGuardConfig, load_config, save_config
from .churn import (
    CUSTOMER_CHURN_CATEGORICAL_FEATURES,
    CUSTOMER_CHURN_ID_COLUMN,
    CUSTOMER_CHURN_NUMERIC_FEATURES,
    CUSTOMER_CHURN_TARGET_COLUMN,
    CustomerChurnRunResult,
    prepare_customer_churn_frame,
    run_customer_churn_pipeline,
    simulate_current_batch,
    split_train_val_test,
)
from .model import LogisticRegressionGD, ModelBundle, TabularPreprocessor
from .alerts import AlertEvent, AlertReport, build_alert_report
from .history import HistoryEntry, MetricsHistoryStore, load_history_snapshot
from .multimodel import (
    MultiModelCustomerChurnRunResult,
    SklearnChampionBundle,
    run_multimodel_customer_churn_pipeline,
)
from .observability import ObservabilityResult, load_observability_summary, record_observability
from .monitor import classification_metrics, compute_psi, drift_report
from .versioning import ModelRegistryStore, ModelVersionRecord, load_registry_snapshot
from .train import train_from_config, train_from_dataframe

__all__ = [
    "DriftGuardConfig",
    "CUSTOMER_CHURN_CATEGORICAL_FEATURES",
    "CUSTOMER_CHURN_ID_COLUMN",
    "CUSTOMER_CHURN_NUMERIC_FEATURES",
    "CUSTOMER_CHURN_TARGET_COLUMN",
    "CustomerChurnRunResult",
    "LogisticRegressionGD",
    "ModelBundle",
    "MultiModelCustomerChurnRunResult",
    "ObservabilityResult",
    "AlertEvent",
    "AlertReport",
    "HistoryEntry",
    "MetricsHistoryStore",
    "ModelRegistryStore",
    "ModelVersionRecord",
    "SklearnChampionBundle",
    "TabularPreprocessor",
    "classification_metrics",
    "compute_psi",
    "drift_report",
    "build_alert_report",
    "load_history_snapshot",
    "load_observability_summary",
    "load_registry_snapshot",
    "prepare_customer_churn_frame",
    "load_config",
    "save_config",
    "record_observability",
    "run_customer_churn_pipeline",
    "run_multimodel_customer_churn_pipeline",
    "simulate_current_batch",
    "split_train_val_test",
    "train_from_config",
    "train_from_dataframe",
]
