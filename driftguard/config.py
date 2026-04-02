from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping


@dataclass
class DriftGuardConfig:
    project_name: str = "DriftGuard"
    base_dir: str = ""
    data_path: str = "data/sample_churn_reference.csv"
    current_data_path: str = "data/sample_churn_current.csv"
    target_column: str = "churn"
    timestamp_column: str = "event_date"
    id_column: str = "customer_id"
    test_size: float = 0.25
    random_state: int = 42
    learning_rate: float = 0.05
    epochs: int = 800
    l2: float = 0.001
    drift_threshold: float = 0.2
    performance_drop_threshold: float = 0.05
    probability_threshold: float = 0.5
    artifacts_dir: str = "artifacts"
    reports_dir: str = "artifacts/reports"
    model_path: str = "artifacts/model.pkl"
    numeric_features: list[str] = field(default_factory=list)
    categorical_features: list[str] = field(default_factory=list)
    feature_exclusions: list[str] = field(default_factory=list)

    def project_root(self) -> Path:
        if self.base_dir:
            return Path(self.base_dir).expanduser().resolve()
        return Path.cwd().resolve()

    def resolve(self, value: str | Path) -> Path:
        candidate = Path(value).expanduser()
        if candidate.is_absolute():
            return candidate.resolve()
        return (self.project_root() / candidate).resolve()

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_mapping(
        cls,
        mapping: Mapping[str, Any],
        *,
        base_dir: str | Path | None = None,
    ) -> "DriftGuardConfig":
        payload = dict(mapping)
        if base_dir is not None:
            payload["base_dir"] = str(Path(base_dir).expanduser().resolve())
        payload.setdefault("numeric_features", [])
        payload.setdefault("categorical_features", [])
        payload.setdefault("feature_exclusions", [])
        return cls(**payload)


def load_config(path: str | Path, *, base_dir: str | Path | None = None) -> DriftGuardConfig:
    config_path = Path(path).expanduser().resolve()
    payload = json.loads(config_path.read_text())
    if base_dir is None:
        base_dir = config_path.parent.parent
    return DriftGuardConfig.from_mapping(payload, base_dir=base_dir)


def save_config(config: DriftGuardConfig, path: str | Path) -> Path:
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(config.as_dict(), indent=2, sort_keys=True))
    return destination

