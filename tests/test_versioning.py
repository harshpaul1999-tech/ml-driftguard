from __future__ import annotations

from pathlib import Path

from driftguard.versioning import ModelRegistryStore, load_registry_snapshot


def test_registry_store_records_versions_and_manifests(tmp_path: Path) -> None:
    source_dir = tmp_path / "production"
    reports_dir = source_dir / "reports"
    reports_dir.mkdir(parents=True)
    (source_dir / "model.pkl").write_bytes(b"model-bytes")
    (reports_dir / "summary.json").write_text("{}")

    store = ModelRegistryStore(tmp_path / "registry.sqlite")
    record = store.record_snapshot(
        source_dir=source_dir,
        stage_name="customer_churn",
        run_name="demo-run",
        state="promoted_champion",
        promoted=True,
        artifact_root=source_dir,
        report_dir=reports_dir,
        metrics={"test": {"roc_auc": 0.95}},
        notes=["promoted"],
    )

    assert Path(record.manifest_path).exists()
    assert Path(record.version_dir).exists()
    snapshot = load_registry_snapshot(store.path)
    assert snapshot is not None
    assert snapshot["entry_count"] == 1
    assert snapshot["latest_version"]["promoted"] is True
    assert Path(snapshot["latest_version"]["version_dir"]).exists()
