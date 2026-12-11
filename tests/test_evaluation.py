import csv
import io
import subprocess
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import imageio_ffmpeg
from fastapi.testclient import TestClient

from evaluation import evaluation


def test_variable_rate_review_survives_reopen(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    client = TestClient(evaluation.app)
    source = tmp_path / "rehearsal.mp4"
    subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-f", "lavfi",
        "-i", "testsrc2=size=96x64:rate=10:duration=1",
        "-vf", "setpts='if(lt(N,4),N,4+(N-4)*2)'", "-fps_mode", "vfr",
        "-c:v", "libx264", str(source),
    ], check=True)
    upload = {"video": (source.name, source.read_bytes(), "video/mp4")}
    first, second = [client.post("/api/runs", files=upload) for _ in range(2)]
    assert first.status_code == second.status_code == 201
    first_url, second_url = ["/api/runs/" + res.json()["id"] for res in (first, second)]
    assert first_url != second_url
    assert client.get(first_url).json()["frames"] == [
        0, 100000, 200000, 300000, 400000, 600000, 800000, 1000000, 1200000, 1400000
    ]
    assert client.get(first_url + "/video", headers={"range": "bytes=0-31"}).status_code == 206

    note_url = first_url + "/notes/" + str(uuid4())
    note = {"frame": 8, "comment": 'Turn, then hold.\nCheck "landing".'}
    for _ in range(2):
        assert len(client.put(note_url, json=note).json()) == 1
    note["comment"] += " ✓"
    assert client.put(note_url, json=note).status_code == 200

    def add_note(frame):
        return client.put(first_url + "/notes/" + str(uuid4()),
                          json={"frame": frame, "comment": "Check timing"}).status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(add_note, [6, 8])) == [200, 200]

    reopened = TestClient(evaluation.app)
    assert len(reopened.get("/api/runs").json()) == 2
    assert reopened.get(second_url).json()["notes"] == []
    notes = reopened.get(first_url).json()["notes"]
    assert [row["frame"] for row in notes] == [6, 8, 8]
    stored = tmp_path / first.json()["id"]
    assert (stored / "source.mp4").read_bytes() == source.read_bytes()
    download = reopened.get(first_url + "/notes.csv")
    assert download.content == (stored / "notes.csv").read_bytes()
    csv_rows = list(csv.DictReader(io.StringIO(download.content.decode("utf-8-sig"))))
    assert csv_rows[1] == {**notes[1], "frame": "8", "timestamp": "00:00:01.000", "comment": note["comment"]}


def test_failed_upload_leaves_no_run(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    client = TestClient(evaluation.app)
    response = client.post("/api/runs", files={"video": ("broken.mp4", b"unreadable")})
    assert response.status_code == 422
    assert client.get("/api/runs").json() == []
    assert list(tmp_path.iterdir()) == []


def _clip(path):
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-f", "lavfi",
                    "-i", "testsrc2=size=96x64:rate=10:duration=1", "-c:v", "libx264", str(path)],
                   check=True)
    return path


def test_notes_record_reviewer_dancer_category_and_can_be_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    client = TestClient(evaluation.app)
    source = _clip(tmp_path / "clip.mp4")
    run_url = "/api/runs/" + client.post(
        "/api/runs", files={"video": (source.name, source.read_bytes(), "video/mp4")}).json()["id"]
    first, second = (run_url + "/notes/" + str(uuid4()) for _ in range(2))
    note = {"frame": 3, "comment": "Arms late", "reviewer": "Sam", "dancer": "Dancer 2",
            "category": "Arms"}
    client.put(first, json=note)
    client.put(second, json={"frame": 5, "comment": "Nice", "reviewer": "Ana"})
    # Editing keeps the original reviewer but updates the tags.
    edited = client.put(first, json={**note, "reviewer": "Someone else", "category": "Timing"}).json()
    assert {k: edited[0][k] for k in ("reviewer", "dancer", "category")} == {
        "reviewer": "Sam", "dancer": "Dancer 2", "category": "Timing"}
    assert client.put(first, json={**note, "category": "Feet"}).status_code == 422

    assert [row["comment"] for row in client.delete(first).json()] == ["Nice"]
    assert client.delete(first).status_code == 404
    rows = list(csv.DictReader(io.StringIO(client.get(run_url + "/notes.csv").text.lstrip("﻿"))))
    assert rows[0]["reviewer"] == "Ana" and set(evaluation.NOTE_FIELDS) <= set(rows[0])


def test_older_notes_without_new_columns_still_open(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    folder = tmp_path / "run-20261130-000000-abcdef12"
    folder.mkdir()
    (folder / "notes.csv").write_text("timestamp,comment,frame,id\n00:00:00.100,Old,2,x\n",
                                      encoding="utf-8-sig")
    assert evaluation.read_notes(folder) == [{
        "timestamp": "00:00:00.100", "comment": "Old", "frame": 2, "id": "x",
        "reviewer": "", "dancer": "", "category": "", "app_run": ""}]


def test_app_runs_are_reviewed_in_place_without_copying_the_video(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "ROOT", tmp_path / "evaluation")
    monkeypatch.setattr(evaluation, "APP_RUNS", tmp_path / "runs")
    (tmp_path / "evaluation").mkdir()
    app_run = tmp_path / "runs" / "20261026-154125"
    app_run.mkdir(parents=True)
    _clip(app_run / "source.mp4")
    (app_run / "meta.json").write_text('{"video": "IMG_5251.MOV", "duration_s": 1.0}')
    (app_run / "labels.csv").write_text("track_id,label\n0,dancer\n1,non_dancer\n2,dancer\n")
    (tmp_path / "runs" / "20261026-999999").mkdir()          # no video: not listed
    client = TestClient(evaluation.app)

    listed = client.get("/api/app-runs").json()
    assert [(r["name"], r["video"], r["dancers"], r["review"]) for r in listed] == [
        ("20261026-154125", "IMG_5251.MOV", 2, None)]
    made = client.post("/api/app-runs/20261026-154125").json()
    assert made["app_run"] == "20261026-154125" and made["dancers"] == 2
    review = tmp_path / "evaluation" / made["id"]
    assert (review / "preview.mp4").exists() and not list(review.glob("source.*"))
    # Opening it again reuses the same review, so every reviewer's notes land together.
    assert client.post("/api/app-runs/20261026-154125").json()["id"] == made["id"]
    assert client.get("/api/app-runs").json()[0]["review"] == made["id"]
    saved = client.put(f"/api/runs/{made['id']}/notes/{uuid4()}",
                       json={"frame": 1, "comment": "Check", "reviewer": "Sam"}).json()
    assert saved[0]["app_run"] == "20261026-154125"
    assert client.post("/api/app-runs/20261026-999999").status_code == 404
    assert client.post("/api/app-runs/..%2Fsecret").status_code == 404
