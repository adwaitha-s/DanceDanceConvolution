"""Every new dancer model is copied out of the live training database."""

import sqlite3

from ddc import training
from ddc.training_store import TrainingStore


def test_backups_go_to_the_configured_folder_and_keep_only_the_newest(tmp_path, monkeypatch):
    store = TrainingStore(tmp_path / "runs")
    store.sync_status("")          # touch the database so it exists
    shared = tmp_path / "shared drive"
    monkeypatch.setenv(training.BACKUP_DIR_ENV, str(shared))
    paths = [training.backup_after_training(tmp_path / "runs", store, keep=2)["path"]
             for _ in range(3)]
    kept = sorted(p.name for p in shared.glob("*.sqlite3"))
    assert kept == sorted(p.split("/")[-1] for p in paths[1:])
    with sqlite3.connect(paths[-1]) as copy:
        assert copy.execute("SELECT COUNT(*) FROM settings").fetchone()[0] >= 1


def test_a_failed_backup_is_reported_not_raised(tmp_path, monkeypatch):
    store = TrainingStore(tmp_path)
    store.sync_status("")
    blocker = tmp_path / "not a folder"
    blocker.write_text("")
    monkeypatch.setenv(training.BACKUP_DIR_ENV, str(blocker))
    result = training.backup_after_training(tmp_path, store)
    assert result["status"] == "failed" and result["folder"] == str(blocker)


def test_model_saved_distinguishes_a_new_checkpoint(tmp_path):
    store = TrainingStore(tmp_path)
    assert not store.model_saved("v1")
    with store.connect() as db:
        db.execute("INSERT INTO model_versions VALUES ('v1', 'now', '{}', NULL, NULL)")
    assert store.model_saved("v1") and not store.model_saved("v1", with_checkpoint=True)
