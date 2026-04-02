from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_tree(source: Path, target: Path) -> None:
    if not source.exists():
        return
    if source.is_dir():
        target.mkdir(parents=True, exist_ok=True)
        for item in source.iterdir():
            destination = target / item.name
            if item.is_dir():
                shutil.copytree(item, destination, dirs_exist_ok=True)
            else:
                shutil.copy2(item, destination)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _first_existing(*candidates: Path | None) -> Path | None:
    for candidate in candidates:
        if candidate is not None and candidate.exists():
            return candidate
    return None


@dataclass
class ModelVersionRecord:
    id: int | None
    version_id: str
    created_at: str
    stage_name: str
    run_name: str
    state: str
    promoted: bool
    source_root: str
    artifact_root: str | None
    report_dir: str | None
    registry_root: str
    version_dir: str
    manifest_path: str
    model_path: str
    model_sha256: str
    parent_version_id: str | None
    metrics_json: str
    notes_json: str

    def to_snapshot(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "version_id": self.version_id,
            "created_at": self.created_at,
            "stage_name": self.stage_name,
            "run_name": self.run_name,
            "state": self.state,
            "promoted": self.promoted,
            "source_root": self.source_root,
            "artifact_root": self.artifact_root,
            "report_dir": self.report_dir,
            "registry_root": self.registry_root,
            "version_dir": self.version_dir,
            "manifest_path": self.manifest_path,
            "model_path": self.model_path,
            "model_sha256": self.model_sha256,
            "parent_version_id": self.parent_version_id,
            "metrics": json.loads(self.metrics_json) if self.metrics_json else {},
            "notes": json.loads(self.notes_json) if self.notes_json else [],
        }


class ModelRegistryStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.registry_root = self.path.parent
        self.versions_root = self.registry_root / "versions"
        self.versions_root.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def _ensure_schema(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS model_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    version_id TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    stage_name TEXT NOT NULL,
                    run_name TEXT NOT NULL,
                    state TEXT NOT NULL,
                    promoted INTEGER NOT NULL,
                    source_root TEXT NOT NULL,
                    artifact_root TEXT,
                    report_dir TEXT,
                    registry_root TEXT NOT NULL,
                    version_dir TEXT NOT NULL,
                    manifest_path TEXT NOT NULL,
                    model_path TEXT NOT NULL,
                    model_sha256 TEXT NOT NULL,
                    parent_version_id TEXT,
                    metrics_json TEXT NOT NULL,
                    notes_json TEXT NOT NULL
                )
                """
            )
            connection.commit()

    def _next_version_id(self, model_sha256: str) -> str:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        version_id = f"{timestamp}-{model_sha256[:12]}"
        suffix = 1
        candidate = version_id
        while (self.versions_root / candidate).exists():
            suffix += 1
            candidate = f"{version_id}-{suffix}"
        return candidate

    def _latest_version_id(self) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT version_id
                FROM model_versions
                ORDER BY id DESC
                LIMIT 1
                """
            ).fetchone()
        return str(row["version_id"]) if row is not None else None

    def record_snapshot(
        self,
        *,
        source_dir: str | Path,
        stage_name: str,
        run_name: str,
        state: str,
        promoted: bool = False,
        parent_version_id: str | None = None,
        artifact_root: str | Path | None = None,
        report_dir: str | Path | None = None,
        metrics: Mapping[str, Any] | None = None,
        notes: Iterable[str] | None = None,
        copy_reports: bool = True,
    ) -> ModelVersionRecord:
        source_root = Path(source_dir).expanduser().resolve()
        model_path = source_root / "model.pkl"
        if not model_path.exists() or model_path.is_dir():
            raise FileNotFoundError(f"Could not locate a model bundle in {source_root}")

        resolved_artifact_root = Path(artifact_root).expanduser().resolve() if artifact_root else source_root
        resolved_report_dir = Path(report_dir).expanduser().resolve() if report_dir else source_root / "reports"
        model_sha256 = _sha256_file(model_path)
        version_id = self._next_version_id(model_sha256)
        version_dir = self.versions_root / version_id
        version_dir.mkdir(parents=True, exist_ok=True)
        resolved_parent_version_id = parent_version_id or self._latest_version_id()

        copied_model_path = version_dir / "model.pkl"
        shutil.copy2(model_path, copied_model_path)

        resolved_version_report_dir = version_dir / "reports"
        if copy_reports:
            reports_source = _first_existing(resolved_report_dir, source_root / "reports")
            if reports_source is not None and reports_source.exists() and reports_source.is_dir():
                shutil.copytree(reports_source, resolved_version_report_dir, dirs_exist_ok=True)

        manifest = {
            "version_id": version_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "stage_name": stage_name,
            "run_name": run_name,
            "state": state,
            "promoted": promoted,
            "source_root": str(source_root),
            "artifact_root": str(resolved_artifact_root),
            "report_dir": str(resolved_report_dir),
            "registry_root": str(self.registry_root),
            "version_dir": str(version_dir),
            "model_path": str(copied_model_path),
            "model_sha256": model_sha256,
            "parent_version_id": resolved_parent_version_id,
            "metrics": _json_safe(metrics or {}),
            "notes": list(notes or []),
        }
        manifest_path = version_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))

        record = ModelVersionRecord(
            id=None,
            version_id=version_id,
            created_at=manifest["created_at"],
            stage_name=stage_name,
            run_name=run_name,
            state=state,
            promoted=promoted,
            source_root=str(source_root),
            artifact_root=str(resolved_artifact_root),
            report_dir=str(resolved_report_dir),
            registry_root=str(self.registry_root),
            version_dir=str(version_dir),
            manifest_path=str(manifest_path),
            model_path=str(copied_model_path),
            model_sha256=model_sha256,
            parent_version_id=resolved_parent_version_id,
            metrics_json=json.dumps(_json_safe(metrics or {}), sort_keys=True),
            notes_json=json.dumps(list(notes or []), sort_keys=True),
        )

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO model_versions (
                    version_id,
                    created_at,
                    stage_name,
                    run_name,
                    state,
                    promoted,
                    source_root,
                    artifact_root,
                    report_dir,
                    registry_root,
                    version_dir,
                    manifest_path,
                    model_path,
                    model_sha256,
                    parent_version_id,
                    metrics_json,
                    notes_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.version_id,
                    record.created_at,
                    record.stage_name,
                    record.run_name,
                    record.state,
                    int(record.promoted),
                    record.source_root,
                    record.artifact_root,
                    record.report_dir,
                    record.registry_root,
                    record.version_dir,
                    record.manifest_path,
                    record.model_path,
                    record.model_sha256,
                    record.parent_version_id,
                    record.metrics_json,
                    record.notes_json,
                ),
            )
            connection.commit()

        return record

    def list_versions(self, *, limit: int = 10) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM model_versions
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [ModelVersionRecord(**dict(row)).to_snapshot() for row in rows]

    def count(self) -> int:
        with self._connect() as connection:
            row = connection.execute("SELECT COUNT(*) AS count FROM model_versions").fetchone()
        return int(row["count"] if row is not None else 0)

    def snapshot(self, *, limit: int = 10) -> dict[str, Any]:
        recent_versions = self.list_versions(limit=limit)
        return {
            "store_path": str(self.path),
            "registry_root": str(self.registry_root),
            "entry_count": self.count(),
            "latest_version": recent_versions[0] if recent_versions else None,
            "recent_versions": recent_versions,
        }


def load_registry_snapshot(path: str | Path, *, limit: int = 10) -> dict[str, Any] | None:
    source = Path(path).expanduser().resolve()
    if not source.exists():
        return None
    return ModelRegistryStore(source).snapshot(limit=limit)
