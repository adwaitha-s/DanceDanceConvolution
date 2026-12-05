"""The dancer model trains on exactly the first fifteen validated videos."""

import json

import numpy as np
import pytest

from ddc.training_features import PREDICTOR_IDS
from ddc.training_store import TrainingStore


def _validated_run(training, root, name, label):
    run = root / name
    run.mkdir()
    (run / "meta.json").write_text(json.dumps({"frames": 180, "fps": 30}))
    (run / "tracking.jsonl").write_text('{"frame": 0, "t": 0, "people": []}\n')
    (run / "labels.csv").write_text(
        "track_id,label\n0," + ("dancer" if label else "non_dancer") + "\n")
    (run / "training_review.json").write_text(json.dumps({"signature": training.signature(run)}))
    return run


def test_fifteen_validated_runs_freeze_training_and_later_predictions_are_read_only(tmp_path, monkeypatch):
    import ddc.training as training

    training.arm(tmp_path)
    assert TrainingStore(tmp_path).state()["target"] == 15
    values = {fid: float(index + 1) for index, fid in enumerate(PREDICTOR_IDS)}
    def inventory(path, merges):
        count = {"clip15": 2, "pending": 0}.get(path.parent.name, 1)
        return [{"track_id": tid, "frames_present": 180, "values": values.copy()}
                for tid in range(count)]
    monkeypatch.setattr(training, "collect_feature_inventory", inventory)
    monkeypatch.setattr(training, "_feature_rows", lambda run, merges, sig: [
        {"track_id": 0, "frames_present": 180, "values": values.copy()}])
    sequence = np.ones((9, len(PREDICTOR_IDS)), np.float32)
    monkeypatch.setattr(training, "_sequences", lambda *args: (
        {0: {"sequence": sequence, "coverage": 1., "feature_ids": list(PREDICTOR_IDS)}},
        {"start_s": 0., "end_s": 5.}))
    def sequences(run, merges):
        count = 2 if run.name == "clip15" else 1
        return ({tid: {"sequence": sequence, "coverage": 1., "feature_ids": list(PREDICTOR_IDS)}
                 for tid in range(count)}, {"start_s": 0., "end_s": 5.})
    monkeypatch.setattr(training, "middle_sequences", sequences)

    fits = []
    def fit(records):
        fits.append(tuple(sorted({record["run"] for record in records})))
        return {"feature_ids": PREDICTOR_IDS[:5], "ranking_coefficients": [.2] * 5,
                "coefficient": [.2] * 5, "intercept": 0., "medians": [0.] * 5,
                "mean": [0.] * 5, "std": [1.] * 5,
                "runs": sorted({record["run"] for record in records}),
                "reviewed_tracks": len(records)}
    monkeypatch.setattr(training, "fit_lasso", fit)
    monkeypatch.setattr(training, "fit_calibration", lambda records, model: {})
    monkeypatch.setattr(training, "dancer_probability", lambda linear, calibration: .3)
    trained = []
    def train(samples, output, features, fingerprint, epochs):
        trained.append(len(samples))
        output.mkdir(exist_ok=True)
        (output / "feature_lstm.pt").write_bytes(b"checkpoint")
        return {"fingerprint": fingerprint, "runs": sorted({s["run"] for s in samples}),
                "samples": len(samples)}
    monkeypatch.setattr(training, "train_lstm", train)
    holdout_dancer_lstm_probability = .99
    monkeypatch.setattr(training, "predict_lstm", lambda samples, checkpoint, fingerprint: {
        (sample["run"], sample["track_id"]): ({"predicted_label": "dancer", "probability":
                                              holdout_dancer_lstm_probability if sample["run"] == "clip15" else .8}
                                             if sample["track_id"] == 0 else
                                             {"predicted_label": "non_dancer", "probability": .1})
        for sample in samples})

    for index in range(2):
        run = _validated_run(training, tmp_path, f"clip{index:02d}", index % 2)
        training.register_run(tmp_path, run.name)
    pending = tmp_path / "pending"
    pending.mkdir()
    (pending / "meta.json").write_text('{"frames": 180}')
    (pending / "tracking.jsonl").write_text('{"frame": 0, "t": 0, "people": []}\n')
    assert training.register_run(tmp_path, "pending")["runs"] == ["clip00", "clip01"]
    rolling = training.refresh(tmp_path, import_excel=False, export=False)
    assert rolling["status"] == "rolling_trained"
    assert rolling["runs"] == ["clip00", "clip01"]
    assert not rolling["frozen"]
    assert trained == [2]

    third = _validated_run(training, tmp_path, "clip02", 0)
    model, predictions = training.predict_run(tmp_path, third.name)
    assert model["ensemble"]["lasso_weight"] == .5
    assert predictions[0]["dancer_probability"] == pytest.approx(.55)
    assert predictions[0]["method"] == "Weighted LASSO + LSTM"
    training.register_run(tmp_path, third.name)
    training.refresh(tmp_path, import_excel=False, export=False)
    third_snapshot = TrainingStore(tmp_path).latest_snapshot()
    third_review = third_snapshot["runs"][2]["blend_review"]
    assert third_review["lasso_weight"] == .5
    assert third_review["next_lasso_weight"] > .5
    assert third_review["paired_tracks"] == 1
    assert third_snapshot["runs"][2]["tracks"][0]["blend_prediction"]["dancer_probability"] == pytest.approx(.55)
    assert trained == [2, 3]  # The clip-2 checkpoint scores clip 3 before its review is used.

    for index in range(3, 16):
        run = _validated_run(training, tmp_path, f"clip{index:02d}", index % 2)
        training.register_run(tmp_path, run.name)
    assert training.register_run(tmp_path, "clip15")["runs"] == [f"clip{i:02d}" for i in range(15)]
    final = training.refresh(tmp_path, import_excel=False, export=False)
    assert final["status"] == "trained"
    assert final["membership_closed"] and final["frozen"]
    assert trained == list(range(2, 16))
    fits_before = len(fits)
    store = TrainingStore(tmp_path)
    reviews = [run["blend_review"] for run in store.latest_snapshot()["runs"]]
    assert [review["lasso_weight"] for review in reviews[:3]] == [.5, .5, .5]
    assert [review["paired_tracks"] for review in reviews[:3]] == [0, 0, 1]
    assert all(current["next_lasso_weight"] == following["lasso_weight"]
               for current, following in zip(reviews, reviews[1:]))
    with store.connect() as db:
        snapshot_before = db.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]
        reviews_before = db.execute("SELECT COUNT(*) FROM review_batches").fetchone()[0]

    # The sixteenth reviewed video may be classified, but cannot update the cohort.
    training.register_run(tmp_path, "clip15")
    assert training.refresh(tmp_path, import_excel=False, export=False)["runs"] == final["runs"]
    model, predictions = training.predict_run(tmp_path, "clip15")
    assert model["feature_ids"] == PREDICTOR_IDS[:5]
    ensemble = model["ensemble"]
    assert ensemble["validation_videos"] == 13
    assert ensemble["lasso_weight"] + ensemble["lstm_weight"] == pytest.approx(1)
    assert predictions[0]["dancer_probability"] == pytest.approx(
        .3 * ensemble["lasso_weight"] + holdout_dancer_lstm_probability * ensemble["lstm_weight"])
    assert predictions[0]["method"] == "Weighted LASSO + LSTM"

    from openpyxl import load_workbook
    from ddc.evaluation import RECORD, WORKBOOK, evaluation_note, export_evaluation

    import app
    monkeypatch.setattr(app, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(app, "_LAST", {})
    with pytest.raises(app.gr.Error, match="no persistent people found"):
        app.run_detect(pending.name)
    assert json.loads((pending / RECORD).read_text())["rows"] == []

    holdout = tmp_path / "clip15"
    (holdout / "labels.csv").write_text("track_id,label\n0,dancer\n1,non_dancer\n")
    validation = holdout / "prediction_validation.json"
    validation.write_text('{"review_action": "compare_confirmed"}')
    assert WORKBOOK in evaluation_note(tmp_path, holdout.name, (model, predictions))
    record = json.loads((holdout / RECORD).read_text())
    assert record["labels"] == {}
    assert record["rows"][0]["dancer_probability"] == predictions[0]["dancer_probability"]

    monkeypatch.setattr(training, "middle_sequences", lambda *args: ({}, {}))
    _, fallback = training.predict_run(tmp_path, "clip15")
    assert fallback[0]["dancer_probability"] == .3
    assert fallback[0]["method"] == "LASSO probability fallback"

    # Explicit labels update the evaluation while preserving the prediction seen before review.
    validation.write_text('{"review_action": "saved_review"}')
    assert WORKBOOK in training.refresh_after_review(tmp_path, holdout.name)
    assert "frozen" in training.refresh_after_review(tmp_path, "clip00")
    book = load_workbook(export_evaluation(tmp_path), data_only=True)
    assert book.sheetnames == ["Overview", "Run clip15", "Run pending"]
    assert [cell.value for cell in book["Overview"][10][1:5]] == [
        "Evaluated runs", 2, "Persistent tracks", 2]
    sheet = book["Run clip15"]
    assert sheet["C6"].value == "Frozen holdout"
    assert sheet["E12"].value == pytest.approx(.3)
    assert sheet["F12"].value == pytest.approx(holdout_dancer_lstm_probability)
    assert sheet["G12"].value == pytest.approx(predictions[0]["dancer_probability"])
    assert sheet["H12"].value == "non_dancer"
    assert sheet["E12"].number_format == "0.00%"
    assert sheet["K12"].value == "dancer"
    non_dancer_probability = .3 * ensemble["lasso_weight"] + .1 * ensemble["lstm_weight"]
    assert sheet["G13"].value == pytest.approx(non_dancer_probability)
    assert sheet["J13"].value == sheet["K13"].value == "non_dancer"
    stats = list(sheet.values)
    group = next(row for row in stats if row[1:4] == ("Weighted predictor", "Predicted", "non_dancer"))
    assert group[4:7] == pytest.approx((1, non_dancer_probability, non_dancer_probability))
    book.close()
    assert len(fits) == fits_before and trained == list(range(2, 16))
    with store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0] == snapshot_before
        assert db.execute("SELECT COUNT(*) FROM review_batches").fetchone()[0] == reviews_before


def test_weight_favors_probability_of_the_reviewed_class():
    from ddc.training import _next_lasso_weight

    assert _next_lasso_weight([(0, .25, .8)]) > .5
    assert _next_lasso_weight([(1, .25, .8)]) < .5
    assert _next_lasso_weight([(1, .75, .75)]) == .5
