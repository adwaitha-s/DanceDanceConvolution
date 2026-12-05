"""Local web UI: upload a dance video, pick the dancers, see who deviates and when.

One page, three steps:
  1. Video    -- upload a clip (pose tracking runs once) or reopen a previous run
  2. Dancers  -- vet the automatically predicted dancers, choose the reference
  3. Results  -- deviation overlay video next to the timeline, kept in sync

Usage:
    python app.py
"""

from __future__ import annotations

import base64
import functools
import json
import os
import re
import subprocess
import time
from html import escape
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from ddc.analyze import _save_source_video, analyze_run, detect_tracks
from ddc.coaching import SCORE_EXPLANATION, feedback_moments, joint_feedback, key_moments
from ddc.evaluation import evaluation_note
from ddc.overlay_cache import render_dancer_overlay
from ddc.feature_registry import validate_checklist, load_merges, review_is_current
from ddc import identity
from ddc.dancer_features import load_labels
from ddc.identity_learning import initialize_predictions, save_merge_review
from ddc.io import load_jsonl
from ddc.palette import dancer_color
from ddc.tracking import stable_track_ids
from ddc.plots import timeline_figure, tracks_figure
from ddc.skeleton import BODY
from ddc.training import predict_run
from video_pipeline import analyze_video_mediapipe, analyze_video_rtmw, analyze_video_yolo

MODEL_YOLO = "YOLO (body only, fast)"
MODEL_MEDIAPIPE = "MediaPipe (body + hands, tracking only -- can't be compared)"
MODEL_RTMW = "RTMW (body + hands, multi-person, recommended)"

REF_COMPOSITE = "Composite of all dancers"
REF_DANCER = "One of the dancers in this video"
REF_SOLO = "Separate solo video"
REF_MODES = {REF_COMPOSITE: "composite", REF_DANCER: "dancer", REF_SOLO: "solo"}

RUNS_DIR = Path(os.environ.get("DDC_RUNS_DIR") or Path(__file__).parent / "runs")

TAB_VIDEO, TAB_DANCERS, TAB_RESULTS = "video", "dancers", "results"
NO_RUN_HINT = "*Analyze a video or open a previous run in step 1 first.*"
NO_RESULT_HINT = "*Pick the dancers in step 2 and click **Compare dancers** to see results here.*"


def _friendly(what: str):
    """Turn unexpected failures in a long callback into a readable toast instead of a
    raw traceback (gr.Error raised on purpose passes straight through)."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except gr.Error:
                raise
            except subprocess.CalledProcessError as e:
                raise gr.Error(f"{what} failed: {Path(str(e.cmd[0])).name} could not process the "
                               "video (is the file a playable video?).")
            except Exception as e:
                raise gr.Error(f"{what} failed: {e}")
        return wrapper
    return deco


def _frame_progress(progress, lo: float, hi: float, desc: str):
    """`on_progress(done, total)` callback that maps a frame loop onto [lo, hi] of the bar."""
    def cb(done, total):
        if done % 5 and done != total:
            return
        frac = min(done / total, 1.0) if total > 0 else 0.0
        progress(lo + (hi - lo) * frac,
                 desc=f"{desc} ({done}/{total} frames)" if total > 0 else f"{desc} ({done} frames)")
    return cb


def _run_label(run_dir: Path) -> str:
    """Human-readable name for a run: when, which video, how long."""
    try:
        when = time.strftime("%b %d %H:%M", time.strptime(run_dir.name, "%Y%m%d-%H%M%S"))
    except ValueError:
        when = run_dir.name
    video, duration = None, None
    try:
        meta = json.loads((run_dir / "meta.json").read_text())
        video, duration = meta.get("video"), meta.get("duration_s")
    except (OSError, ValueError):
        # Runs made before meta.json existed: the overlay still gives the length.
        overlay = run_dir / "overlay.mp4"
        if overlay.exists():
            cap = cv2.VideoCapture(str(overlay))
            fps, frames = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
            cap.release()
            duration = frames / fps if fps > 0 and frames > 0 else None
    parts = [when] + ([video] if video else []) + ([f"{duration:.0f} s"] if duration else [])
    return " · ".join(parts)


def _comparable(run_dir: Path) -> bool:
    tracking = run_dir / "tracking.jsonl"
    if not tracking.exists() or tracking.stat().st_size == 0:
        return False
    try:
        return json.loads((run_dir / "meta.json").read_text()).get("model") != MODEL_MEDIAPIPE
    except (OSError, ValueError):
        return True


def _run_status(run_dir: Path) -> str:
    """How far a run got, so runs of the same video can be told apart in the list."""
    if (run_dir / "deviation.csv").exists():
        return " · compared"
    if (run_dir / "labels.csv").exists():
        return " · dancers reviewed"
    return ""


def list_runs() -> list[tuple[str, str]]:
    """(label, run name) for every run that can be compared, newest first."""
    if not RUNS_DIR.exists():
        return []
    names = sorted((p.name for p in RUNS_DIR.iterdir() if p.is_dir() and _comparable(p)),
                   reverse=True)
    return [(_run_label(RUNS_DIR / n) + _run_status(RUNS_DIR / n), n) for n in names]


def _runs_update(value=None):
    runs = list_runs()
    if value is None and runs:
        value = runs[0][1]
    return gr.update(choices=runs, value=value)


@_friendly("Pose tracking")
def run_analysis(video_path: str, model_choice: str, track: bool, num_people: int,
                 progress=gr.Progress()):
    """Step 1: pose-track the upload into a new run and keep the source video with it,
    so the later steps never ask for the same file again.

    Returns (overlay, jsonl, note, run dropdown update, run to open or None)."""
    if not video_path:
        raise gr.Error("Upload a video first.")

    progress(0, desc="Preparing video...")
    run_dir = RUNS_DIR / time.strftime("%Y%m%d-%H%M%S")
    if run_dir.exists():
        run_dir = RUNS_DIR / f"{run_dir.name}-{time.time_ns()}"
    run_dir.mkdir(parents=True, exist_ok=False)
    out_jsonl = run_dir / "tracking.jsonl"
    out_video = run_dir / "overlay.mp4"

    model_name = {MODEL_YOLO: "YOLO", MODEL_RTMW: "RTMW",
                  MODEL_MEDIAPIPE: "MediaPipe"}.get(model_choice, "MediaPipe")
    progress(0.02, desc=f"Loading {model_name} pose model...")
    on_progress = _frame_progress(progress, 0.02, 0.95, f"Analyzing {model_name} poses")
    if model_choice == MODEL_YOLO:
        summary = analyze_video_yolo(video_path, str(out_jsonl), str(out_video), track=track,
                                     on_progress=on_progress)
    elif model_choice == MODEL_RTMW:
        summary = analyze_video_rtmw(video_path, str(out_jsonl), str(out_video),
                                     on_progress=on_progress)
    else:
        summary = analyze_video_mediapipe(
            video_path, str(out_jsonl), str(out_video),
            num_poses=num_people, num_hands=num_people * 2, on_progress=on_progress,
        )
    if not summary["frames"]:
        raise gr.Error("No frames could be read from that video.")

    progress(0.97, desc="Saving...")
    _save_source_video(run_dir, video_path)
    duration = summary["frames"] / summary["fps"] if summary["fps"] else 0.0
    (run_dir / "meta.json").write_text(json.dumps({
        "video": Path(video_path).name, "model": model_choice,
        "frames": summary["frames"], "fps": summary["fps"], "duration_s": round(duration, 2),
    }, indent=2))

    note = (f"Tracked **{summary['frames']} frames** ({duration:.1f} s), up to "
            f"**{summary['max_people_detected']} people** in a frame.")
    if model_choice != MODEL_MEDIAPIPE:
        progress(.975, desc="Applying saved track-identity learning...")
        learned = initialize_predictions(run_dir)
        if learned:
            note += f" Saved merge learning joined {sum(len(g) - 1 for g in learned)} duplicate track(s)."
    if model_choice == MODEL_MEDIAPIPE:
        progress(.98, desc="Recording predictor evaluation...")
        note += evaluation_note(RUNS_DIR, run_dir.name)
        note += (" MediaPipe output is tracking-only: use the files below, or analyze with "
                 "RTMW or YOLO to compare dancers.")
        progress(1, desc="Pose analysis complete")
        return str(out_video), str(out_jsonl), note, gr.skip(), None
    progress(1, desc="Pose analysis complete")
    return str(out_video), str(out_jsonl), note, _runs_update(run_dir.name), run_dir.name


_LAST: dict = {}


def _predict_people(run_name, groups, tracks):
    """Score the people currently shown and pick the predicted dancers.

    Returns (selected labels, note). Scoring uses the same merged track ids as
    the list on screen and the current saved LASSO/LSTM model snapshot.
    """
    labels = [tr.label for tr in tracks]
    try:
        model, predictions = predict_run(RUNS_DIR, run_name, merge_groups=groups)
    except ValueError as e:
        # Before a trained model exists, let the user supply the first labels.
        _LAST["predictions"] = []
        _LAST.pop("model", None)
        return (labels,
                f"Automatic screening needs validated examples first: {e}. All tracks are selected for review.")

    predicted_ids = frozenset(item["track_id"] for item in predictions
                              if item["predicted_label"] == "dancer")
    selected = [tr.label for tr in tracks if tr.track_id in predicted_ids]
    _LAST["predictions"] = predictions
    _LAST["model"] = model
    _LAST["predicted_selected_ids"] = predicted_ids
    # The preview video is NOT rendered here -- it re-encodes the whole clip and takes
    # a while, so it is only built when asked (see run_render_overlay).
    weights = "; ".join(f"{item['feature_name']}: {item['standardized_coefficient']:+.3f}"
                        for item in model["selected_features"])
    methods = sorted({item.get("method") or model.get("prediction_method") or "LASSO"
                      for item in predictions})
    method_note = ", ".join(methods) if methods else model.get("prediction_method", "LASSO")
    blend = model.get("ensemble")
    blend_note = (f" Blend weights are {blend['lasso_weight']:.0%} LASSO and "
                  f"{blend['lstm_weight']:.0%} LSTM." if blend and "Weighted LASSO + LSTM" in methods else "")
    note = (f"Automatic checklist: {len(selected)} predicted dancer(s). Top-five model has "
            f"{model['reviewed_tracks']} validated track labels across {len(model['runs'])} run(s). "
            f"Predictions use {method_note} from the saved model.{blend_note} "
            f"The selected LASSO features and standardized weights are: {weights}. "
            "Compare confirms the original predictions unless you first Save reviewed labels. "
            "Save records checklist corrections.")
    if model.get("evaluation_eligible") and load_merges(RUNS_DIR / run_name) == (groups or []):
        note += evaluation_note(RUNS_DIR, run_name, (model, predictions))
    return selected, note.strip()


def _review_status(track_choice) -> str:
    """One line saying whether the ticked dancers are recorded in the label registry."""
    ids = _LAST.get("track_ids")
    if not ids:
        return ""
    current = frozenset(ids[c] for c in (track_choice or []) if c in ids)
    if _LAST.get("saved_selection") == current:
        return "✅ Labels saved."
    if _LAST.get("predictions") and "saved_selection" not in _LAST:
        return ("Matches the automatic selection -- Compare confirms all predictions."
                if current == _LAST.get("predicted_selected_ids") else
                "🟠 **Unsaved changes** -- Save records edits; Compare confirms the original predictions.")
    if _LAST.get("predictions") and current == _LAST.get("predicted_selected_ids"):
        return "Matches the automatic selection -- it is confirmed when you compare."
    if not _LAST.get("predictions") and "saved_selection" not in _LAST:
        return "Not recorded yet -- click *Save reviewed labels* to teach the automatic selection."
    return "🟠 **Unsaved changes** -- click *Save reviewed labels* to record them."


def _show_people(run_name, groups, progress=None):
    """(Re)render the people list for the current merges and remember it.

    Merging renumbers the people, so predictions are recomputed for the new numbering and
    any earlier save/validation state is dropped.
    """
    folder = RUNS_DIR / run_name
    try:
        tracks = detect_tracks(folder, merge_groups=groups or None)
    except ValueError as e:
        note = evaluation_note(RUNS_DIR, run_name) if load_merges(folder) == (groups or []) else ""
        raise gr.Error(f"{e}{note}") from e
    labels = [tr.label for tr in tracks]
    _LAST["track_run"] = run_name
    _LAST["track_labels"] = labels
    _LAST["track_ids"] = {tr.label: tr.track_id for tr in tracks}
    _LAST["merges"] = groups
    for stale in ("saved_selection", "saved_validation", "predicted_selected_ids"):
        _LAST.pop(stale, None)
    if progress is not None:
        progress(0.5, desc="Predicting dancers...")
    selected, note = _predict_people(run_name, groups, tracks)
    # Reopening a reviewed run must not let Compare overwrite saved corrections.
    if ((folder / "labels.csv").exists() and load_merges(folder) == (groups or [])
            and review_is_current(folder)):
        saved = load_labels(folder / "labels.csv")
        if set(saved) == set(_LAST["track_ids"].values()):
            _LAST["saved_selection"] = frozenset(tid for tid, label in saved.items() if label)
            validation_path = folder / "prediction_validation.json"
            _LAST["saved_validation"] = json.loads(validation_path.read_text()) if validation_path.exists() else {}
            selected = [label for label in labels if _LAST["track_ids"][label] in _LAST["saved_selection"]]
    elif (folder / "labels.csv").exists() and not review_is_current(folder):
        note += " Tracking identities changed; review and save this run's dancer labels again."
    if _LAST.get("predictions"):
        headline = (f"**{len(selected)} of {len(labels)} people** were automatically selected as "
                    "dancers. Untick anyone who isn't dancing, tick anyone who was missed.")
    else:
        headline = ("Automatic selection isn't available yet, so **everyone is ticked**. "
                    "Untick anyone who isn't dancing.")
    _LAST["thumbs"] = {tr.track_id: _thumb_uri(tr.thumbnail) for tr in tracks}
    return (_people_css(tracks), gr.update(choices=labels, value=selected), gr.update(choices=labels, value=None),
            gr.update(choices=labels, value=[]), tracks_figure(tracks),
            gr.update(value=None, visible=False), note, headline,  # preview is on demand
            _review_status(selected), gr.update(interactive=True),
            ("Saved corrections restored. Save again after making changes."
             if groups and load_merges(folder) == groups else
             f"Unsaved: {_describe_history()} — click Save corrections to keep them. "
             "Undo removes the last change."
             if groups or load_merges(folder) else
             "Fix who's who below, then save to teach future analyses."))


def _thumb_uri(image, height: int = 160) -> str:
    """Small JPEG data URI of an RGB crop, for use in CSS (empty if there is no crop)."""
    if image is None or not getattr(image, "size", 0):
        return ""
    h, w = image.shape[:2]
    if h > height:
        image = cv2.resize(image, (max(1, round(w * height / h)), height),
                           interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 80])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode() if ok else ""


def _card_rule(selectors, k: int, uri: str, color: str | None = None, caption: str = "") -> str:
    """CSS giving the k-th (1-based) checkbox/radio card in each list its picture."""
    # ":root" outranks the app stylesheet, which Gradio prefixes with its container class.
    before = ", ".join(f":root {s} .wrap > label:nth-child({k})::before" for s in selectors)
    image = f"url('{uri}')" if uri else "none"
    rule = f"{before} {{ background-image: {image};"
    rule += f" border-bottom-color: {color}; }}" if color else " }"
    if caption:
        after = ", ".join(f":root {s} .wrap > label:nth-child({k})::after" for s in selectors)
        rule += f' {after} {{ content: "{caption}"; }}'
    return rule


def _people_css(tracks) -> str:
    """Per-run styles that put each person's thumbnail on their step-2 checkbox cards.

    The checkboxes stay Gradio's own (they hold the state); this only decorates them,
    in the same order and timeline color as the "When each person is visible" plot."""
    rules = [_card_rule(("#ddc_track_select", "#ddc_merge_select"), k + 1,
                        _thumb_uri(tr.thumbnail), dancer_color(k))
             for k, tr in enumerate(tracks)]
    return f"<style>{''.join(rules)}</style>"


def _results_css(names, scores) -> str:
    """Thumbnail and score on each step-3 dancer card ("All dancers" is card 1)."""
    thumbs, ids = _LAST.get("thumbs", {}), _LAST.get("compared_ids", [])
    rules = []
    for d, (tid, score) in enumerate(zip(ids, scores)):
        caption = ("reference" if score == "reference" else
                   f"{score:.1f} / 100" if isinstance(score, float) else "no score")
        rules.append(_card_rule(("#ddc_report_dancer",), d + 2, thumbs.get(tid, ""),
                                caption=caption))
    return f"<style>{''.join(rules)}</style>"


N_PEOPLE_OUTPUTS = 11   # length of the tuple _show_people returns
N_RESULT_OUTPUTS = 17   # step-3 components begin_review blanks (`result_outputs`)


def begin_review(run_name):
    """Jump to step 2 for `run_name` and blank everything left over from another run."""
    if not run_name:
        return [gr.skip()] * (2 + N_PEOPLE_OUTPUTS + N_RESULT_OUTPUTS)
    return (gr.Tabs(selected=TAB_DANCERS),
            f"### {_run_label(RUNS_DIR / run_name)}",
            # step 2
            None, gr.update(choices=[], value=[]), gr.update(choices=[], value=None),
            gr.update(choices=[], value=[]), None, gr.update(value=None, visible=False), "",
            "Finding people...", "", gr.update(interactive=False), "",
            # step 3
            NO_RESULT_HINT, None, None, [], [], "", None, "", [], [], "", "", gr.update(open=False),
            gr.update(choices=["All dancers"], value="All dancers"), "",
            gr.update(value=None, visible=False), "")


def _describe_history() -> str:
    names = {"merge": "merge", "split": "split", "swap": "swap", "remove": "removal"}
    edits = _LAST.get("history", [])
    if not edits:
        return "all corrections reset"
    counts: dict[str, int] = {}
    for e in edits:
        counts[e["op"]] = counts.get(e["op"], 0) + 1
    return ", ".join(f"{n} {names[op]}{'s' if n > 1 else ''}" for op, n in counts.items())


def _show_history(run_name, history, progress=None):
    """Show the people after replaying `history`, the user's ordered identity edits."""
    previous = _LAST.get("history", [])
    _LAST["history"] = list(history)          # the status line describes it
    try:
        return _show_people(run_name, identity.canonical(history, _LAST["n_auto"]), progress)
    except Exception:
        _LAST["history"] = previous           # a rejected edit leaves the old state in place
        raise


def _picked(labels, choice, n: int | None, what: str) -> list[int]:
    """Displayed person indices for the ticked boxes; `n` = how many must be ticked."""
    picked = sorted(labels.index(c) for c in (choice or []))
    if n is not None and len(picked) != n:
        raise gr.Error(f"Tick exactly {n} {'person' if n == 1 else 'people'} to {what}.")
    return picked


def _frame_at(seconds) -> int:
    if seconds is None:
        raise gr.Error("Enter a time in seconds.")
    t = _LAST["t"]
    return int(min(np.searchsorted(t, float(seconds) - 1e-6), len(t) - 1))


def _edit(run_name, edit, progress):
    _require_people(run_name)
    try:
        return _show_history(run_name, _LAST.get("history", []) + [edit], progress)
    except ValueError as e:
        raise gr.Error(str(e))


@_friendly("Finding people")
def run_detect(run_name, progress=gr.Progress()):
    """Find every stabilized person track in the run and show a thumbnail
    for each, so the user can rule out bystanders/audience before anything is
    scored -- the tracker has no notion of "dancer" vs. "person on camera",
    it keeps anyone visible for more than ~15 frames. Fragments of one person
    that the tracker lost and re-found are joined automatically; "Merge" below
    fixes any it missed.
    """
    if not run_name:
        return [gr.skip()] * N_PEOPLE_OUTPUTS
    progress(0.1, desc="Finding people in the clip...")
    _LAST.clear()
    folder = RUNS_DIR / run_name
    det = load_jsonl(folder / "tracking.jsonl")
    _, _LAST["n_auto"] = stable_track_ids(det)
    _LAST["t"] = det.t
    return _show_history(run_name, identity.from_saved(load_merges(folder)), progress)


def _require_people(run_name):
    labels = _LAST.get("track_labels")
    if not run_name or not labels or _LAST.get("track_run") != run_name:
        raise gr.Error("Open a run in step 1 first.")
    return labels


@_friendly("Merging")
def run_merge(run_name, merge_choice, progress=gr.Progress()):
    """Treat the ticked people as one person (adds to any earlier corrections)."""
    labels = _require_people(run_name)
    picked = _picked(labels, merge_choice, None, "merge")
    if len(picked) < 2:
        raise gr.Error("Tick at least two people to merge.")
    progress(0.1, desc="Merging...")
    return _edit(run_name, {"op": "merge", "groups": [picked]}, progress)


@_friendly("Splitting")
def run_split(run_name, merge_choice, t_from, progress=gr.Progress()):
    """From `t_from` on, the ticked person becomes a new person (e.g. after an ID swap)."""
    labels = _require_people(run_name)
    (person,) = _picked(labels, merge_choice, 1, "split")
    progress(0.1, desc="Splitting...")
    return _edit(run_name, {"op": "split", "person": person, "frame": _frame_at(t_from)}, progress)


@_friendly("Swapping")
def run_swap(run_name, merge_choice, t_from, t_to, progress=gr.Progress()):
    """Exchange the two ticked people between `t_from` and `t_to` (tracker swapped them)."""
    labels = _require_people(run_name)
    people = _picked(labels, merge_choice, 2, "swap")
    progress(0.1, desc="Swapping...")
    return _edit(run_name, {"op": "swap", "people": people,
                            "frames": [_frame_at(t_from), _frame_at(t_to)]}, progress)


@_friendly("Removing")
def run_remove(run_name, merge_choice, t_from, t_to, progress=gr.Progress()):
    """Drop the ticked person's detections between `t_from` and `t_to` (someone else
    picked up under their number, e.g. a passer-by in front of them)."""
    labels = _require_people(run_name)
    (person,) = _picked(labels, merge_choice, 1, "remove")
    progress(0.1, desc="Removing...")
    return _edit(run_name, {"op": "remove", "person": person,
                            "frames": [_frame_at(t_from), _frame_at(t_to)]}, progress)


@_friendly("Undoing")
def run_undo(run_name, progress=gr.Progress()):
    _require_people(run_name)
    history = _LAST.get("history", [])
    if not history:
        raise gr.Error("Nothing to undo.")
    progress(0.1, desc="Undoing...")
    return _show_history(run_name, history[:-1], progress)


@_friendly("Resetting corrections")
def run_reset_merges(run_name, progress=gr.Progress()):
    _require_people(run_name)
    progress(0.1, desc="Resetting corrections...")
    return _show_history(run_name, [], progress)


@_friendly("Saving merges")
def run_save_merges(run_name, progress=gr.Progress()):
    _require_people(run_name)
    progress(.2, desc="Saving corrections and learning track identities...")
    report = save_merge_review(RUNS_DIR / run_name, _LAST.get("merges", []))
    progress(1, desc="Corrections saved")
    if report["status"] == "training_failed":
        return f"Corrections saved. Identity model training needs attention: {report['error']}"
    counts = f"{report['positive_pairs']} same-person and {report['negative_pairs']} different-person examples."
    if report["status"] == "ready":
        return ("✅ Corrections saved. Identity model updated for future analyses using " + counts
                + " Review dancer labels again if the merges changed.")
    return ("✅ Corrections saved. Collected " + counts
            + " Learning needs both a merged pair and separate people visible together."
            + " Review dancer labels again if the merges changed.")


@_friendly("Refreshing saved merges")
def refresh_saved_merges(run_name, save_message, progress=gr.Progress()):
    """Re-score the saved merged identities and retain the merge-learning result."""
    _require_people(run_name)
    shown = list(_show_history(run_name, identity.from_saved(load_merges(RUNS_DIR / run_name)),
                               progress))
    shown[-1] = save_message
    return shown


def update_ref_choices(track_choice, current):
    """Reference-dancer dropdown offers only the people currently ticked as dancers."""
    choices = list(track_choice or [])
    return gr.update(choices=choices, value=current if current in choices else None)


@_friendly("Rendering the preview")
def run_render_overlay(run_name, track_choice, progress=gr.Progress()):
    """Render (or reuse) the preview showing only the people currently ticked as dancers."""
    _require_people(run_name)
    if not track_choice:
        raise gr.Error("Tick at least one person as a dancer to preview.")
    dancers = [_LAST["track_ids"][c] for c in track_choice]
    result = render_dancer_overlay(
        RUNS_DIR / run_name, dancers, list(_LAST["track_ids"].values()),
        merge_groups=_LAST.get("merges"), progress=lambda f, d: progress(f, desc=d))
    how = ("reused an identical earlier render" if result["cached"]
           else f"rendered in {result['seconds']:.0f} s")
    return gr.update(value=result["overlay"], visible=True,
                     label=f"Preview: ticked dancers only ({how})")


def save_review(run_name, track_choice, progress=gr.Progress()):
    """Persist the current checklist without starting pose comparison."""
    _require_people(run_name)
    selected = [_LAST["track_ids"][choice] for choice in (track_choice or [])]
    progress(.25, desc="Saving reviewed dancer labels...")
    try:
        outcome = validate_checklist(RUNS_DIR, run_name, selected, _LAST.get("predictions", []),
                                     merge_groups=_LAST.get("merges"), prediction_model=_LAST.get("model"))
        _LAST["saved_selection"] = frozenset(selected)
        _LAST["saved_validation"] = outcome["validation"]
        workbook_note = outcome.get("registry_note", "")
    except (RuntimeError, ValueError) as e:
        raise gr.Error(f"Could not save the reviewed checklist: {e}")
    progress(1, desc="Reviewed labels saved")
    validation = outcome["validation"]
    state = validation["status"].replace("_", " ")
    return (f"✅ **Labels saved.** Predictor labels {state}; "
            f"{len(validation['corrected_track_ids'])} track correction(s) recorded. "
            f"{workbook_note}{outcome.get('training_note', '')}")


def _validate_comparison(run_name, selected):
    """Compare confirms predictions only when no saved review already exists."""
    current = frozenset(selected)
    if "saved_selection" in _LAST:
        if current != _LAST["saved_selection"]:
            return " Saved validation labels retained. Unsaved checklist edits were not recorded."
        validation = _LAST.get("saved_validation", {})
        return (f" Saved validation labels retained; "
                f"{len(validation.get('corrected_track_ids', []))} recorded correction(s).")
    predictions = _LAST.get("predictions", [])
    if not predictions:
        return " No predictor labels are available yet. Use Save reviewed labels to record the manual checklist."
    baseline = [p["track_id"] for p in predictions if p["predicted_label"] == "dancer"]
    try:
        outcome = validate_checklist(RUNS_DIR, run_name, baseline, predictions,
                                     merge_groups=_LAST.get("merges"), review_action="compare_confirmed",
                                     prediction_model=_LAST.get("model"))
        _LAST["saved_selection"] = frozenset(baseline)
        _LAST["saved_validation"] = outcome["validation"]
        if (_LAST.get("model") or {}).get("evaluation_eligible"):
            note = " Predictor selections used for comparison. Save reviewed labels to score accuracy."
        else:
            note = " Predictor labels validated all correct; 0 corrections."
        if current != frozenset(baseline):
            note += " Unsaved checklist edits were not recorded."
        return note + outcome.get("registry_note", "") + outcome.get("training_note", "")
    except (RuntimeError, ValueError) as exc:
        return f" Checklist validation could not be saved: {exc}"


def results_overview(res, names, practice_rows):
    """A small, escaped score summary; the full analysis stays in the detail panel."""
    score = f"{res.coaching.overall:.1f}" if res.coaching.overall is not None else "N/A"
    ref = res.dev.reference_track
    reference = (f"Reference: {names[ref]} · not scored" if ref is not None else
                 "Compared with the solo reference" if res.dev.mode == "solo" else
                 "Compared with the group · differences do not establish who is correct")
    cards = []
    for name, dancer in zip(names, res.coaching.dancers):
        if dancer["reference"]:
            continue
        value = f'{dancer["score"]:.1f}' if dancer["score"] is not None else "N/A"
        coverage = f'{dancer["valid_frames"]}/{dancer["total_frames"]} comparable frames'
        cards.append(f'<div class="ddc-dancer"><h3>{escape(name)}</h3>'
                     f'<p class="ddc-dancer-score">{value}<span> / 100</span></p>'
                     f'<p class="ddc-muted">{coverage}</p></div>')
    note = ""
    if any(d["coverage"] < 0.5 for d in res.coaching.dancers if not d["reference"]):
        note += '<p class="ddc-coverage-note">Limited pose coverage. Open detailed feedback before interpreting these scores.</p>'
    if not practice_rows:
        note += '<p class="ddc-muted">No practice moments to show. Detailed feedback includes pose coverage and individual joint notes.</p>'
    return (f'<section class="ddc-overview" aria-label="Movement similarity overview">'
            f'<div class="ddc-overall"><div><p class="ddc-eyebrow">Movement similarity</p>'
            f'<p class="ddc-overall-score">{score}<span> / 100</span></p></div>'
            f'<div class="ddc-score-context"><p>{escape(reference)}</p>'
            f'<p class="ddc-muted">A practice guide, not a validated accuracy percentage.</p></div></div>'
            f'<div class="ddc-dancer-grid">{"".join(cards)}</div>{note}</section>')


def practice_preview(key_rows):
    """Render every detected priority moment as an accessible replay card."""
    if not key_rows:
        return ('<p class="ddc-empty">No qualifying practice moments found. '
                'Open detailed feedback to check pose coverage and individual notes.</p>')
    cards = []
    for rank, row in enumerate(key_rows, 1):
        dancers, peak, start, end, region, joint = row[:6]
        cards.append(
            f'<li><button type="button" class="ddc-moment" data-ddc-time="{float(peak):.6f}" '
            f'aria-label="Replay moment {rank}: {escape(str(joint), quote=True)} at {peak:.2f} seconds">'
            f'<span class="ddc-moment-number">{rank:02d}</span>'
            f'<span class="ddc-moment-copy"><strong>Review {escape(str(joint))}</strong>'
            f'<span>{escape(str(dancers))}</span>'
            f'<span class="ddc-moment-range">{start:.2f}–{end:.2f} s · {escape(str(region))}</span></span>'
            f'<span class="ddc-moment-play"><span>{peak:.2f} s</span><span aria-hidden="true">↗</span></span>'
            '</button></li>')
    return ('<ol class="ddc-moments" aria-label="All priority practice moments">'
            + ''.join(cards) + '</ol>')


@_friendly("Comparison")
def run_compare(run_name, track_choice, loo_choice, rotate, smooth,
                ref_choice, ref_dancer, solo_video, solo_offset, time_tolerance=0.0, report_style="Guided review",
                progress=gr.Progress()):
    _require_people(run_name)
    progress(0.02, desc="Updating validation labels...")
    selected = [_LAST["track_ids"][c] for c in (track_choice or [])]
    validation_note = _validate_comparison(run_name, selected)
    if not track_choice:
        raise gr.Error("Select at least one person as a dancer to compare." + validation_note)
    loo = {"Auto (on for 3+ dancers)": None, "On": True, "Off": False}[loo_choice]
    mode = REF_MODES[ref_choice]
    ref_idx = None
    if mode == "dancer":
        if ref_dancer not in track_choice:
            raise gr.Error("Pick which dancer is the reference.")
        ref_idx = sorted(selected).index(_LAST["track_ids"][ref_dancer])
    elif mode == "solo" and not solo_video:
        raise gr.Error("Upload a solo reference video.")
    progress(0.05, desc="Analyzing solo reference video..." if mode == "solo"
             else "Building reference and deviation...")
    try:
        res = analyze_run(RUNS_DIR / run_name, leave_one_out=loo,
                          rotate=rotate, smooth=int(smooth), selected_tracks=selected,
                          reference_mode=mode, reference_dancer=ref_idx,
                          solo_video=solo_video, solo_offset=float(solo_offset or 0),
                          merge_groups=_LAST.get("merges") or None,
                          time_tolerance=float(time_tolerance or 0),
                          on_progress=_frame_progress(progress, 0.15, 0.95,
                                                      "Rendering deviation overlay"))
    except ValueError as e:
        raise gr.Error(str(e))
    _LAST["res"] = res
    progress(0.97, desc="Plotting...")

    # Dancers are renumbered 1..N among the ticked people, so say who is who whenever
    # "Dancer 2" isn't "Person 2".
    person = {tid: label.split("  (")[0] for label, tid in _LAST["track_ids"].items()}
    people = [person[tid] for tid in sorted(selected)]
    renumbered = any(p != f"Person {d + 1}" for d, p in enumerate(people))
    names = [f"Dancer {d + 1} ({p})" if renumbered else f"Dancer {d + 1}"
             for d, p in enumerate(people)]

    _LAST["names"] = names
    _LAST["compared_ids"] = sorted(selected)
    card_scores = ["reference" if c["reference"] else c["score"] for c in res.coaching.dancers]
    rows, moments = [], []
    for d, s in enumerate(res.summary):
        if d == res.dev.reference_track:
            continue
        c = res.coaching.dancers[d]
        rows.append([names[d], round(c["score"], 1) if c["score"] is not None else "N/A",
                     f'{c["valid_frames"]}/{c["total_frames"]} ({c["coverage"]:.0%})',
                     round(s["mean_dev"], 3) if np.isfinite(s["mean_dev"]) else "N/A",
                     c["strength"], c["improvement"]])
        moments += [[names[d], t, joint, score] for t, score, joint in s["worst_moments"]]
    moments.sort(key=lambda m: -m[3])

    note = ""
    if res.dev.reference_track is not None:
        note = f"Reference: **{names[res.dev.reference_track]}** (not scored)."
    if res.n_tracks == 2 and mode == "composite":
        note = ("Only 2 dancers: the composite is their midpoint, so deviation is symmetric "
                "(it measures how far apart they are, not who is off).")
    overall = res.coaching.overall
    overall_label = f"{overall:.1f}/100" if overall is not None else "N/A — insufficient comparable pose data"
    note = f"**Overall movement similarity: {overall_label}** (heuristic).\n\n" + note
    feedback = [[names[d], tm, message] for d, tm, message in
                feedback_moments(res.dev, res.norm, res.coaching, res.t, res.rotate)]
    try:
        priority = key_moments(res.norm, res.t)
    except ValueError as e:
        # Practice moments are an extra; bad timestamps shouldn't sink the whole result.
        priority = []
        note += f"\n\nPractice moments unavailable: {e}."
    key_rows = [[f"{names[m.dancers[0]]} & {names[m.dancers[1]]}", m.peak,
                 m.start, m.end, m.region, m.joint.replace("_", " "),
                 round(m.mean_deviation, 3), m.comparable_joints]
                for m in priority]
    _LAST["report_rows"] = (rows, moments, feedback, key_rows)
    _LAST["report_pairs"] = [tuple(names[d] for d in m.dancers) for m in priority]
    max_t = float(res.t[-1])
    return (gr.Tabs(selected=TAB_RESULTS), f"### {_run_label(RUNS_DIR / run_name)}",
            res.overlay_path, timeline_figure(res.dev, res.t), rows, moments,
            note + validation_note, res.csv_path, gr.update(maximum=max_t, value=0),
            frame_detail(0), _review_status(track_choice), feedback, key_rows,
            results_overview(res, names, key_rows), practice_preview(key_rows), gr.update(open=False),
            gr.update(choices=["All dancers"] + names, value="All dancers"),
            dancer_report("All dancers", report_style), gr.update(value=None, visible=False),
            _results_css(names, card_scores))


def _short_feedback(message):
    """Coaching line without its timestamp, distance, or the repeated "Review ..." instruction."""
    short = message.split(". Review")[0].rstrip(".")
    short = re.sub(r" at [0-9]+\.[0-9]+ seconds", "", short)
    return re.sub(r" by [0-9]+\.[0-9]+ torso lengths", "", short) + "."


def _joint_moments(dancer):
    """(time, title, short message) for the dancer's own timestamped joint suggestions."""
    moments = []
    for _, stamp, message in _report_rows(dancer)[2]:
        if not np.isfinite(stamp):
            continue
        joint = next((name.replace("_", " ") for name in BODY
                      if message.startswith(f"Your {name.replace('_', ' ')} ")), None)
        moments.append((float(stamp), f"Review your {joint}" if joint else "Review this moment",
                        _short_feedback(message)))
    return moments


def _score_notes(c):
    """Strength/focus summary (whole clip) and any coverage warning for a scored dancer."""
    strength = c["strength"].split(" (")[0].replace("Closest region: ", "Closest match: ")
    focus = c["improvement"].split(" (")[0]
    if c["score"] is None:
        note = '<p class="ddc-coverage-note">Not enough reliable pose data to give a score or coaching advice.</p>'
    elif c["coverage"] < .5:
        note = '<p class="ddc-coverage-note">Limited pose coverage; this score may be misleading.</p>'
    else:
        note = ''
    return strength, focus, note


def _score_text(c):
    return f'{c["score"]:.1f}<span> / 100</span>' if c["score"] is not None else 'N/A'


def dancer_brief(dancer):
    """A short practice brief; full measurements remain in the analysis panel."""
    names = _LAST.get("names", [])
    if dancer == "All dancers":
        return '<p class="ddc-empty">Choose a dancer to see their score, one focus, and two moments to review. Full group details are below.</p>'
    if dancer not in names or _LAST.get("res") is None:
        return '<p class="ddc-empty">Compare dancers to load an individual report.</p>'
    c = _LAST["res"].coaching.dancers[names.index(dancer)]
    heading = f'<header class="ddc-brief-header"><div><p class="ddc-eyebrow">Your practice brief</p><h3>{escape(dancer)}</h3></div>'
    if c["reference"]:
        body = heading + '</header><p>Reference dancer · not scored.</p><p>Open Full analysis to review pairwise moments involving this dancer.</p>'
    else:
        strength, focus, note = _score_notes(c)
        body = (heading + f'<p class="ddc-dancer-score">{_score_text(c)}</p></header>'
                '<div class="ddc-brief-highlights">'
                f'<div><p class="ddc-eyebrow">Going well · whole clip</p><p>{escape(strength)}</p></div>'
                f'<div><p class="ddc-eyebrow">Focus next · whole clip</p><p>{escape(focus)}</p></div></div>'
                + note)
        own = _joint_moments(dancer)[:2]
        if own:
            body += '<h4>Biggest single moments</h4><div class="ddc-brief-moments">'
            for stamp, _, short in own:
                body += (f'<button type="button" class="ddc-brief-moment" data-ddc-time="{stamp:.6f}" '
                         f'aria-label="Replay {escape(dancer, quote=True)} at {stamp:.2f} seconds">'
                         f'<span class="ddc-brief-time">{stamp:.2f} s <span aria-hidden="true">↗</span></span>'
                         f'<span>{escape(short)}</span></button>')
            body += '</div>'
        elif c["score"] is not None:
            body += '<p class="ddc-muted">No specific moments to show. Full analysis includes pose coverage and joint details.</p>'
        body += (f'<p class="ddc-brief-footnote">{c["valid_frames"]}/{c["total_frames"]} comparable frames · '
                 'Similarity is a practice guide, not a validated accuracy percentage. '
                 'Closest match is relative; pose differences can be intentional.</p>')
    return f'<section class="ddc-brief" aria-label="Individual dancer report">{body}</section>'


def dancer_report(dancer, style="Guided review"):
    """Two report styles over the same cached evidence, for team comparison."""
    return dancer_brief(dancer) if style == "Quick brief" else guided_dancer_report(dancer)


def _review_moments(dancer):
    """Use existing timestamped evidence, scoped to one dancer, without new claims."""
    moments = _joint_moments(dancer)
    # Reference dancers have no scored joint suggestions. Pair comparisons are neutral.
    if not moments:
        for row in _report_rows(dancer)[3]:
            if np.isfinite(row[1]):
                moments.append((float(row[1]), f"Review {row[5]}",
                                f"Pose difference between {row[0]}. Review the video; "
                                "this does not establish which dancer should change."))
    return moments


def guided_dancer_report(dancer):
    """One visible moment at a time; full analysis and exports remain available."""
    names = _LAST.get("names", [])
    if dancer == "All dancers":
        return '<p class="ddc-empty">Choose a dancer above to start a guided review, one moment at a time. Full group details are below.</p>'
    if dancer not in names or _LAST.get("res") is None:
        return '<p class="ddc-empty">Compare dancers to load an individual report.</p>'
    c = _LAST["res"].coaching.dancers[names.index(dancer)]
    score = 'Reference · not scored' if c["reference"] else _score_text(c)
    body = (f'<header class="ddc-review-header"><h3>{escape(dancer)}</h3>'
            f'<p class="ddc-dancer-score">{score}</p></header>')
    if not c["reference"]:
        strength, focus, note = _score_notes(c)
        body += (f'<div class="ddc-review-summary"><p><span>Going well · whole clip</span>{escape(strength)}</p>'
                 f'<p><span>Focus next · whole clip</span>{escape(focus)}</p></div>' + note)
    moments = _review_moments(dancer)
    if moments:
        # One live region for the deck, so only the newly shown card is announced.
        body += '<div class="ddc-review-deck" data-review-index="0" aria-live="polite">'
        for i, (stamp, title, message) in enumerate(moments):
            hidden = ' hidden' if i else ''
            body += (f'<article class="ddc-review-step" data-review-time="{stamp:.6f}"{hidden}>'
                     f'<div class="ddc-review-meta"><p>Moment {i + 1} of {len(moments)}</p>'
                     f'<p>{stamp:.2f} s</p></div><h4>{escape(title)}</h4><p>{escape(message)}</p>'
                     f'<button type="button" class="ddc-replay" data-ddc-time="{stamp:.6f}" '
                     f'aria-label="Replay {escape(dancer, quote=True)} at {stamp:.2f} seconds">'
                     'Replay this moment</button></article>')
        if len(moments) > 1:
            dots = ''.join(f'<button type="button" class="ddc-review-dot" data-review-go="{i}" '
                           f'aria-label="Go to moment {i + 1}" aria-current="{"step" if i == 0 else "false"}"></button>'
                           for i in range(len(moments)))
            body += ('<nav class="ddc-review-nav" aria-label="Practice moment navigation">'
                     '<button type="button" data-review-delta="-1" disabled>Previous</button>'
                     f'<div class="ddc-review-dots">{dots}</div>'
                     '<button type="button" data-review-delta="1">Next moment</button></nav>')
        body += '</div>'
    else:
        body += '<p class="ddc-empty">No specific moments to show. Full analysis includes pose coverage and joint details.</p>'
    if not c["reference"]:
        body += f'<p class="ddc-brief-footnote">{c["valid_frames"]}/{c["total_frames"]} comparable frames.</p>'
    body += ('<p class="ddc-brief-footnote">Similarity is a practice guide, not a validated accuracy percentage. '
             'Closest match is relative; pose differences can be intentional.</p>')
    return f'<section class="ddc-review" aria-label="Individual dancer report">{body}</section>'


def _report_rows(dancer):
    """(summary, worst moments, feedback, priority moments) rows for `dancer`, or for everyone."""
    rows, moments, feedback, priority = _LAST.get("report_rows", ([], [], [], []))
    if dancer != "All dancers":
        rows, moments, feedback = ([r for r in table if r[0] == dancer]
                                  for table in (rows, moments, feedback))
        priority = [r for r, pair in zip(priority, _LAST.get("report_pairs", []))
                    if dancer in pair]
    return rows, moments, feedback, priority


_REPORT_CSS = """
body { font: 15px/1.6 system-ui, sans-serif; color: #252939; background: #fffefa;
       max-width: 760px; margin: 40px auto; padding: 0 20px; }
h1 { font-size: 26px; margin-bottom: 4px; } h2 { font-size: 18px; margin-top: 32px; }
.muted { color: #697082; font-size: 13px; }
.score { font-size: 44px; font-weight: 600; margin: 16px 0 0; }
table { width: 100%; border-collapse: collapse; font-size: 14px; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid #dedde5; vertical-align: top; }
th { color: #697082; font-weight: 500; }
"""


def _html_table(headers, rows):
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>"
                   for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def dancer_report_file(dancer):
    """Write the selected dancer's report as a standalone HTML page in the run folder.

    Returns its path, or None for "All dancers" / before a comparison. Practice moments
    and worst moments are rounded for reading; the CSV keeps the full-precision data.
    """
    res, names = _LAST.get("res"), _LAST.get("names", [])
    if res is None or dancer == "All dancers" or dancer not in names:
        return None
    c = res.coaching.dancers[names.index(dancer)]
    _, moments, feedback, priority = _report_rows(dancer)
    parts = [f"<h1>{escape(dancer)}</h1>",
             f'<p class="muted">{escape(_run_label(res.run_dir))} · generated '
             f'{time.strftime("%b %d %Y %H:%M")}</p>']
    if c["reference"]:
        parts.append("<p>Reference dancer · not scored. Practice moments involving this "
                     "dancer are listed below.</p>")
    else:
        score = f'{c["score"]:.1f} / 100' if c["score"] is not None else "N/A"
        parts += [f'<p class="score">{score}</p>',
                  f'<p class="muted">Movement similarity · {c["valid_frames"]}/{c["total_frames"]} '
                  f'comparable frames ({c["coverage"]:.0%})</p>',
                  f'<p><strong>Strength / closest region:</strong> {escape(c["strength"])}</p>',
                  f'<p><strong>Area to review:</strong> {escape(c["improvement"])}</p>']
        if c["coverage"] < .5:
            parts.append("<p>Limited pose coverage; interpret this score cautiously.</p>")
    parts += ["<h2>Personalized feedback</h2>",
              _html_table(["Time (s)", "Suggestion"], [[f"{tm:.2f}", msg] for _, tm, msg in feedback])
              if feedback else '<p class="muted">No substantial differences found.</p>',
              "<h2>Practice moments</h2>",
              _html_table(["Dancers", "Peak (s)", "Review range (s)", "Region", "Joint"],
                          [[r[0], f"{r[1]:.2f}", f"{r[2]:.2f}–{r[3]:.2f}", r[4], r[5]]
                           for r in priority])
              if priority else '<p class="muted">No qualifying practice moments.</p>',
              "<h2>Worst moments</h2>",
              _html_table(["Time (s)", "Joint", "Deviation (torso lengths)"],
                          [[f"{tm:.2f}", j, f"{s:.2f}"] for _, tm, j, s in moments])
              if moments else '<p class="muted">None.</p>',
              f'<h2>About these scores</h2><p class="muted">{escape(SCORE_EXPLANATION)}</p>']
    slug = "".join(ch if ch.isalnum() else "-" for ch in dancer.lower()).strip("-")
    path = res.run_dir / "reports" / f"{slug}.html"
    path.parent.mkdir(exist_ok=True)
    path.write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
                    f'<meta name="viewport" content="width=device-width, initial-scale=1">'
                    f"<title>{escape(dancer)} · dance feedback</title><style>{_REPORT_CSS}</style>"
                    f"</head><body>{''.join(parts)}</body></html>", encoding="utf-8")
    return str(path)


def _report_download(dancer):
    path = dancer_report_file(dancer)
    return gr.update(value=path, visible=path is not None)


def filter_dancer_report(dancer, t_sec, style="Guided review"):
    """Filter by exact dancer identity, keeping the cached full analysis intact."""
    rows, moments, feedback, priority = _report_rows(dancer)
    return (rows, moments, feedback, priority, frame_detail(t_sec, dancer), dancer_report(dancer, style),
            _report_download(dancer))


def jump_to_moment(rows, evt: gr.SelectData):
    """Clicking a worst-moment row moves the time slider (and so the video) there."""
    return float(rows.iloc[evt.index[0], 1])


def frame_detail(t_sec, dancer="All dancers"):
    res = _LAST.get("res")
    if res is None:
        return "Run an analysis first."
    f = int(np.argmin(np.abs(res.t - t_sec)))
    lines = [f"t={res.t[f]:.2f}s (frame {f}), {int(res.dev.n_present[f])} dancer(s) present"]
    names = _LAST.get("names", [f"Dancer {i + 1}" for i in range(res.n_tracks)])
    for d in range(res.n_tracks):
        if dancer != "All dancers" and names[d] != dancer:
            continue
        if d == res.dev.reference_track:
            lines.append(f"{names[d]}: reference (not scored)")
            continue
        name = names[d]
        j = res.coaching.joint[f, d]
        if not np.isfinite(j).any():
            lines.append(f"{name}: insufficient comparable pose data (dancer or reference missing, "
                         "too few reliable joints, or no peer for the composite).")
            continue
        score = res.coaching.frame_score[f, d]
        lines.append(f"{name}: movement similarity {score:.1f}/100; "
                     f"deviation {res.coaching.deviation[f, d]:.2f} torso lengths.")
        top = np.flatnonzero(np.isfinite(j))
        top = top[np.argsort(-j[top])][:3]
        lines.extend(joint_feedback(res.dev, res.norm, res.coaching, f, d, i, res.t[f], res.rotate)
                     for i in top)
    return "\n".join(lines)


# Runs in the browser before `frame_detail`: any change of the time slider (dragging it,
# clicking a worst-moment row) also moves the video. `ddcSeek` is defined in _SYNC_JS.
_SEEK_ON_SLIDER_JS = "(t, dancer) => { if (window.ddcSeek) window.ddcSeek(t); return [t, dancer]; }"
# Each step starts at the top of the page, not wherever the previous step was scrolled to.
_SCROLL_TOP_JS = "() => { window.scrollTo({top: 0, behavior: 'smooth'}); }"
_SCROLL_TOP_JS_KEEP = "(run) => { window.scrollTo({top: 0, behavior: 'smooth'}); return run; }"

with gr.Blocks(title="DanceDanceConvolution") as demo:
    active_run = gr.State(None)   # the run steps 2 and 3 are working on

    gr.Markdown("# DanceDanceConvolution\n"
                "A clearer view of your movement. A little more focus for your next practice.",
                elem_id="ddc_header")
    with gr.Tabs() as tabs:
        with gr.Tab("1 · Video", id=TAB_VIDEO):
            with gr.Row():
                with gr.Column(scale=3):
                    video_in = gr.Video(label="Dance video", elem_id="ddc_in_video")
                    with gr.Accordion("Pose model (advanced)", open=False):
                        model_choice = gr.Radio(
                            [MODEL_RTMW, MODEL_YOLO, MODEL_MEDIAPIPE],
                            value=MODEL_RTMW, label="Model",
                        )
                        track = gr.Checkbox(
                            value=True, label="Persistent per-person IDs (YOLO ByteTrack)",
                            visible=False,
                        )
                        num_people = gr.Slider(
                            minimum=1, maximum=12, step=1, value=4, visible=False,
                            label="Number of people in video (MediaPipe only -- YOLO/RTMW have no cap)",
                        )
                    run_btn = gr.Button("Analyze video", variant="primary", interactive=False)
                    analysis_progress = gr.Markdown(min_height=48, elem_id="ddc_pose_progress")
                    analysis_note = gr.Markdown()
                with gr.Column(scale=2):
                    gr.Markdown("**Or open a video you already analyzed**")
                    run_dd = gr.Dropdown(list_runs(), value=(list_runs() or [(None, None)])[0][1],
                                         label="Previous runs")
                    open_btn = gr.Button("Open run")
                    with gr.Accordion("Raw tracking output", open=False):
                        video_out = gr.Video(label="Pose overlay video")
                        json_out = gr.File(label="Tracking JSONL (per-frame keypoints)")

        with gr.Tab("2 · Dancers", id=TAB_DANCERS):
            run_title = gr.Markdown(NO_RUN_HINT)
            with gr.Row():
                with gr.Column(scale=3):
                    people_headline = gr.Markdown()
                    # Per-run <style> that puts each person's thumbnail on their cards below.
                    people_css = gr.HTML(elem_id="ddc_people_css")
                    track_select = gr.CheckboxGroup(
                        label="Include as dancer", choices=[], elem_id="ddc_track_select",
                        info="Each card's colour matches that person's row in the timeline.")
                    with gr.Row(elem_id="ddc_tick_row", equal_height=True):
                        tick_all_btn = gr.Button("Tick all", size="sm", scale=0, min_width=90)
                        tick_none_btn = gr.Button("Untick all", size="sm", scale=0, min_width=90)
                        review_status = gr.Markdown()
                        save_review_btn = gr.Button("Save reviewed labels", size="sm", scale=0,
                                                    min_width=180)
                    with gr.Accordion("Fix who's who: merge, split, swap", open=False):
                        gr.Markdown("Fragments are joined automatically when the tracker lost "
                                    "someone and found them again. Fix what it got wrong:\n"
                                    "- **Merge**: tick the same person listed more than once.\n"
                                    "- **Split from**: tick one person whose track turns into "
                                    "someone else at that time; from then on they're a new person.\n"
                                    "- **Swap**: tick two people the tracker swapped between "
                                    "*From* and *To*.\n"
                                    "- **Remove**: tick one person to drop their detections "
                                    "between *From* and *To*.\n\n"
                                    "Merges renumber people; splits add the new person at the end. "
                                    "Undo steps back one change. Save corrections to keep them "
                                    "and teach future analyses. Use the timeline on the right to "
                                    "find times.")
                        merge_select = gr.CheckboxGroup(label="People to fix", choices=[],
                                                       elem_id="ddc_merge_select")
                        with gr.Row():
                            fix_from = gr.Number(label="From (s)", value=None, minimum=0,
                                                 min_width=90)
                            fix_to = gr.Number(label="To (s)", value=None, minimum=0, min_width=90)
                        with gr.Row():
                            merge_btn = gr.Button("Merge", size="sm")
                            split_btn = gr.Button("Split from", size="sm")
                            swap_btn = gr.Button("Swap", size="sm")
                            remove_btn = gr.Button("Remove", size="sm")
                        with gr.Row():
                            undo_btn = gr.Button("Undo", size="sm")
                            reset_merge_btn = gr.Button("Reset all", size="sm")
                            save_merge_btn = gr.Button("Save corrections", size="sm",
                                                       variant="primary")
                        merge_status = gr.Markdown()
                    with gr.Accordion("How the automatic selection was made", open=False):
                        predictor_note = gr.Markdown()
                with gr.Column(scale=2):
                    render_overlay_btn = gr.Button(
                        "Render preview of the ticked dancers (takes a while)", size="sm")
                    predicted_overlay = gr.Video(label="Preview: predicted dancers only",
                                                 elem_id="ddc_pred_video", visible=False)
                    tracks_plot = gr.Plot(label="When each person is visible")

            with gr.Group():
                ref_choice = gr.Radio([REF_COMPOSITE, REF_DANCER, REF_SOLO], value=REF_COMPOSITE,
                                      label="Compare each dancer against")
                ref_dancer = gr.Dropdown(
                    [], value=None, visible=False,
                    label="Reference dancer (everyone else is scored against this person)")
                solo_video = gr.Video(label="Solo reference video", visible=False)
                solo_offset = gr.Number(
                    value=0, visible=False,
                    label="Solo offset (s): seconds into the solo video that line up with the "
                          "start of the group video (negative = solo starts later)")
            with gr.Accordion("Advanced settings", open=False):
                loo_choice = gr.Radio(
                    ["Auto (on for 3+ dancers)", "On", "Off"], value="Auto (on for 3+ dancers)",
                    label="Leave-one-out composite",
                    info="Score each dancer against the consensus of the other dancers, so "
                         "their own mistakes don't pull the reference toward them.")
                rotate = gr.Checkbox(
                    value=False, label="Normalize torso rotation",
                    info="Turn every dancer to face the same way before comparing. Use when "
                         "dancers face different directions on purpose.")
                smooth = gr.Slider(
                    1, 15, step=2, value=5, label="Composite smoothing (frames)",
                    info="Averages the reference pose over this many frames. Higher is "
                         "steadier but blurs fast moves.")
                time_tolerance = gr.Slider(
                    0, 1, step=0.05, value=0, label="Timing tolerance (s)",
                    info="How far ahead of or behind the reference a dancer may be before it "
                         "counts as a difference. 0 is strictest (same instant only); raise it "
                         "to forgive small timing slips and score shape alone.")
            cmp_btn = gr.Button("Compare dancers", variant="primary", interactive=False)
            cmp_progress = gr.Markdown(min_height=40)   # where the Compare progress bar shows

        with gr.Tab("3 · Results", id=TAB_RESULTS):
            result_title = gr.Markdown(NO_RESULT_HINT, elem_id="ddc_result_title")
            gr.Markdown("### Review your practice\nPick a dancer to see their score and the moments worth replaying.")
            report_style = gr.Radio(["Quick brief", "Guided review"], value="Guided review",
                                    label="Report style", interactive=True,
                                    info="Compare both designs using the same analysis. Switching styles does not rerun pose detection.")
            with gr.Row(equal_height=False, elem_id="ddc_report_row"):
                report_dancer = gr.Radio(["All dancers"], value="All dancers",
                                         label="Feedback report for", interactive=True, scale=3,
                                         elem_id="ddc_report_dancer")
                report_download = gr.DownloadButton("Download report", visible=False, scale=1)
            results_css = gr.HTML(elem_id="ddc_results_css")
            with gr.Row(elem_id="ddc_practice_row"):
                with gr.Column(scale=3, elem_id="ddc_video_col"):
                    cmp_video = gr.Video(label="Your movement · green = close, red = different",
                                         elem_id="ddc_cmp_video")
                    t_slider = gr.Slider(0, 1, step=0.05, value=0, label="Inspect time (s)",
                                         elem_id="ddc_t_slider")
                with gr.Column(scale=2, min_width=280, elem_id="ddc_practice_col"):
                    individual_report = gr.HTML(elem_id="ddc_individual_report")

            with gr.Accordion("Full analysis · tables, timeline & export", open=False, elem_id="ddc_full_analysis") as details_panel:
                overview = gr.HTML(elem_id="ddc_score_overview")
                gr.Markdown("### Group practice moments\nAll detected priorities remain available here.")
                practice_tbl = gr.HTML(elem_id="ddc_practice_preview")
                cmp_note = gr.Markdown()
                summary_tbl = gr.Dataframe(
                    headers=["Dancer", "Similarity / 100", "Comparable frames", "Mean raw deviation",
                             "Strength / closest region", "Area to review"],
                    interactive=False, wrap=True, label="Per-dancer coaching summary (heuristic scores)",
                    # Fixed widths for the short numeric columns so wrapping only hits the prose.
                    column_widths=["14%", "12%", "14%", "12%", "24%", "24%"])
                timeline = gr.Plot(label="Group timeline (all dancers) — click to inspect a moment", elem_id="ddc_timeline")
                detail = gr.Textbox(label="At this moment", lines=6)
                gr.Markdown("### Priority practice moments for the selected dancer\n"
                            "Up to five sustained pairwise pose differences, ranked by peak mean "
                            "deviation. The review range gives you the surrounding section to practice. "
                            "These do not establish who is early or late.")
                key_moments_tbl = gr.Dataframe(
                    headers=["Dancers", "Peak time (s)", "Review from (s)", "Review to (s)",
                             "Largest region difference", "Joint to review", "Mean pose difference",
                             "Comparable joints"], interactive=False,
                    label="Priority practice moments — click a row to inspect")
                moments_tbl = gr.Dataframe(
                    headers=["Dancer", "Time (s)", "Joint", "Deviation"], interactive=False,
                    label="Worst moments — click a row to inspect")
                feedback_tbl = gr.Dataframe(
                    headers=["Dancer", "Time (s)", "Suggestion"], interactive=False, wrap=True,
                    label="Personalized feedback — click a row to inspect")
                with gr.Accordion("How scores and feedback work", open=False):
                    gr.Markdown(SCORE_EXPLANATION)
                    gr.Markdown("Priority moments need two dancers sharing at least six reliable "
                                "joints, with at least one differing by 0.15 torso lengths for 0.25 "
                                "seconds. Reference dancers can be compared without receiving a score. "
                                "An empty list means no qualifying event was found with enough data; "
                                "it does not certify synchronization.")
                csv_out = gr.File(label="Download full group per-frame analysis · CSV")

    people_outputs = [people_css, track_select, ref_dancer, merge_select, tracks_plot,
                      predicted_overlay, predictor_note, people_headline, review_status, cmp_btn, merge_status]
    result_outputs = [result_title, cmp_video, timeline, summary_tbl, moments_tbl, cmp_note,
                      csv_out, detail, feedback_tbl, key_moments_tbl, overview, practice_tbl, details_panel, report_dancer, individual_report, report_download,
                      results_css]
    review_reset_outputs = [tabs, run_title] + people_outputs + result_outputs

    demo.load(_runs_update, outputs=run_dd)
    video_in.change(lambda v: gr.update(interactive=v is not None), inputs=video_in,
                    outputs=run_btn)
    model_choice.change(
        lambda choice: (gr.update(visible=choice == MODEL_YOLO),
                        gr.update(visible=choice == MODEL_MEDIAPIPE)),
        inputs=model_choice, outputs=[track, num_people],
    )

    # Both ways into step 2 share one chain: set the active run, clear the old run's
    # leftovers and switch tab, then find people.
    run_btn.click(
        run_analysis,
        inputs=[video_in, model_choice, track, num_people],
        outputs=[video_out, json_out, analysis_note, run_dd, active_run],
        show_progress="full",
        show_progress_on=analysis_progress,
    ).success(begin_review, inputs=active_run, outputs=review_reset_outputs,
              show_progress="hidden",
              js=_SCROLL_TOP_JS_KEEP
    ).success(run_detect, inputs=active_run, outputs=people_outputs,
              show_progress_on=track_select)
    open_btn.click(
        lambda run: run, inputs=run_dd, outputs=active_run,
    ).success(begin_review, inputs=active_run, outputs=review_reset_outputs,
              show_progress="hidden",
              js=_SCROLL_TOP_JS_KEEP
    ).success(run_detect, inputs=active_run, outputs=people_outputs,
              show_progress_on=track_select)

    merge_btn.click(run_merge, inputs=[active_run, merge_select], outputs=people_outputs,
                    show_progress_on=track_select)
    reset_merge_btn.click(run_reset_merges, inputs=active_run, outputs=people_outputs,
                          show_progress_on=track_select)
    split_btn.click(run_split, inputs=[active_run, merge_select, fix_from], outputs=people_outputs,
                    show_progress_on=track_select)
    swap_btn.click(run_swap, inputs=[active_run, merge_select, fix_from, fix_to],
                   outputs=people_outputs, show_progress_on=track_select)
    remove_btn.click(run_remove, inputs=[active_run, merge_select, fix_from, fix_to],
                     outputs=people_outputs, show_progress_on=track_select)
    undo_btn.click(run_undo, inputs=active_run, outputs=people_outputs,
                   show_progress_on=track_select)
    save_merge_btn.click(run_save_merges, inputs=active_run, outputs=merge_status,
                         show_progress_on=merge_status
    ).success(refresh_saved_merges, inputs=[active_run, merge_status], outputs=people_outputs,
              show_progress_on=track_select)
    track_select.change(update_ref_choices, inputs=[track_select, ref_dancer],
                        outputs=ref_dancer)
    track_select.change(_review_status, inputs=track_select, outputs=review_status)
    tick_all_btn.click(lambda: gr.update(value=_LAST.get("track_labels", [])), outputs=track_select)
    tick_none_btn.click(lambda: gr.update(value=[]), outputs=track_select)
    ref_choice.change(
        lambda c: (gr.update(visible=c == REF_DANCER), gr.update(visible=c == REF_SOLO),
                   gr.update(visible=c == REF_SOLO), gr.update(visible=c == REF_COMPOSITE)),
        inputs=ref_choice, outputs=[ref_dancer, solo_video, solo_offset, loo_choice])
    save_review_btn.click(save_review, inputs=[active_run, track_select], outputs=review_status)
    render_overlay_btn.click(run_render_overlay, inputs=[active_run, track_select],
                             outputs=predicted_overlay, show_progress_on=predicted_overlay)
    cmp_btn.click(run_compare,
                  inputs=[active_run, track_select, loo_choice, rotate, smooth,
                          ref_choice, ref_dancer, solo_video, solo_offset, time_tolerance, report_style],
                  outputs=[tabs, result_title, cmp_video, timeline, summary_tbl, moments_tbl,
                           cmp_note, csv_out, t_slider, detail, review_status, feedback_tbl,
                           key_moments_tbl, overview, practice_tbl, details_panel, report_dancer, individual_report, report_download,
                           results_css],
                  show_progress_on=cmp_progress
                  ).success(lambda: None, js=_SCROLL_TOP_JS).then(
                      _runs_update, inputs=active_run, outputs=run_dd)
    report_dancer.change(filter_dancer_report, inputs=[report_dancer, t_slider, report_style],
                         outputs=[summary_tbl, moments_tbl, feedback_tbl, key_moments_tbl,
                                  detail, individual_report, report_download]).then(
                             lambda: gr.update(open=False), outputs=details_panel)
    # Style only changes how the cached report is presented; tables stay as they are.
    report_style.change(dancer_report, inputs=[report_dancer, report_style],
                        outputs=individual_report)
    t_slider.change(frame_detail, inputs=[t_slider, report_dancer], outputs=detail, js=_SEEK_ON_SLIDER_JS)
    moments_tbl.select(jump_to_moment, inputs=moments_tbl, outputs=t_slider
    ).then(frame_detail, inputs=[t_slider, report_dancer], outputs=detail, js=_SEEK_ON_SLIDER_JS)

    feedback_tbl.select(jump_to_moment, inputs=feedback_tbl, outputs=t_slider
    ).then(frame_detail, inputs=[t_slider, report_dancer], outputs=detail, js=_SEEK_ON_SLIDER_JS)
    key_moments_tbl.select(jump_to_moment, inputs=key_moments_tbl, outputs=t_slider
    ).then(frame_detail, inputs=[t_slider, report_dancer], outputs=detail, js=_SEEK_ON_SLIDER_JS)



# Local fonts, warm paper/ink colors, and restrained accents in both color modes.
_THEME = gr.themes.Base(
    primary_hue="stone", secondary_hue="stone", neutral_hue="stone",
    font=["ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=["ui-monospace", "Consolas", "monospace"],
    radius_size="sm",
).set(
    body_background_fill="#f5f3ee", body_background_fill_dark="#171a22",
    body_text_color="#252939", body_text_color_dark="#eeedf5",
    body_text_color_subdued="#697082", body_text_color_subdued_dark="#b2b6c8",
    background_fill_primary="#fffefa", background_fill_primary_dark="#222632",
    background_fill_secondary="#ebeaf1", background_fill_secondary_dark="#2a3040",
    block_background_fill="#fffefa", block_background_fill_dark="#222632",
    block_border_color="#dedde5", block_border_color_dark="#3c4254",
    border_color_primary="#dedde5", border_color_primary_dark="#3c4254",
    input_background_fill="#fffefa", input_background_fill_dark="#222632",
    block_shadow="none", block_shadow_dark="none",
    button_primary_background_fill="#515d87", button_primary_background_fill_dark="#c3cbed",
    button_primary_background_fill_hover="#3f4b73", button_primary_background_fill_hover_dark="#dde2fa",
    button_primary_text_color="#fffefa", button_primary_text_color_dark="#171a22",
    button_primary_border_color="#515d87", button_primary_border_color_dark="#c3cbed",
    button_primary_shadow="none", button_primary_shadow_dark="none",
)

_CSS = """
/* Person cards: thumbnails on the step-2 checklists and the step-3 dancer picker.
   Pictures and colors come from the per-run <style> in #ddc_people_css / #ddc_results_css. */
#ddc_people_css, #ddc_results_css { display: none !important; }
#ddc_track_select .wrap, #ddc_merge_select .wrap, #ddc_report_dancer .wrap {
  display: grid; grid-template-columns: repeat(auto-fill, minmax(124px, 1fr)); gap: 10px; }
#ddc_track_select .wrap > label, #ddc_merge_select .wrap > label, #ddc_report_dancer .wrap > label {
  display: grid; grid-template-columns: auto minmax(0, 1fr); column-gap: 6px; row-gap: 8px;
  align-items: start; margin: 0; padding: 8px; font-size: 12px; line-height: 1.35; cursor: pointer; }
#ddc_track_select .wrap > label::before, #ddc_merge_select .wrap > label::before,
#ddc_report_dancer .wrap > label::before {
  content: ''; grid-column: 1 / -1; grid-row: 1; height: 128px; border-radius: 6px;
  /* No background-image / border-bottom-color here: the per-run rules set those, and
     Gradio's container prefix would otherwise make these generic rules win. */
  background-color: var(--background-fill-secondary); background-position: center;
  background-size: contain; background-repeat: no-repeat;
  border-bottom-width: 4px; border-bottom-style: solid; transition: opacity .15s, filter .15s; }
#ddc_track_select .wrap > label > input, #ddc_merge_select .wrap > label > input,
#ddc_report_dancer .wrap > label > input { grid-row: 2; margin: 1px 0 0; }
#ddc_track_select .wrap > label > span, #ddc_merge_select .wrap > label > span,
#ddc_report_dancer .wrap > label > span { grid-row: 2; margin: 0 !important; overflow-wrap: anywhere; }
#ddc_track_select .wrap > label:not(:has(input:checked))::before { opacity: .35; filter: grayscale(1); }
#ddc_merge_select .wrap > label:has(input:checked),
#ddc_report_dancer .wrap > label:has(input:checked) { outline: 2px solid var(--body-text-color); outline-offset: -2px; }
#ddc_report_dancer .wrap { grid-template-columns: repeat(auto-fill, minmax(112px, 1fr)); }
#ddc_report_dancer .wrap > label::before { height: 96px; border-bottom-width: 0; }
#ddc_report_dancer .wrap > label:first-child::before {
  content: 'Whole group'; display: grid; place-items: center; font-size: 13px;
  color: var(--body-text-color-subdued); }
#ddc_report_dancer .wrap > label::after {
  grid-column: 1 / -1; grid-row: 3; font-size: 13px; font-weight: 600;
  font-variant-numeric: tabular-nums; }
#ddc_tick_row { align-items: center; }
#ddc_report_row { align-items: flex-start; }
.gradio-container { max-width: 1240px !important; padding: 32px 28px 56px !important; }
#ddc_header { padding: 24px 28px; margin-bottom: 24px; border: 1px solid var(--border-color-primary); border-radius: 18px; background: var(--background-fill-primary); }
#ddc_header h1 { font-size: clamp(24px, 3vw, 34px); font-weight: 600; letter-spacing: -0.045em; }
#ddc_header p, .ddc_small_note p { color: var(--body-text-color-subdued); }
.tabs > .tab-nav { gap: 8px; padding-bottom: 12px; }
#ddc_result_title h3 { font-size: 13px; font-weight: 400; color: var(--body-text-color-subdued); margin: 8px 0; }
#ddc_score_overview, #ddc_practice_preview { padding: 0; border: 0; background: transparent; }
.ddc-overview { color: var(--body-text-color); display: grid; grid-template-columns: 1.2fr 1fr; gap: 16px; padding: 12px 0 24px; }
.ddc-overall { padding: 24px; border-radius: 18px; background: var(--button-primary-background-fill); color: var(--button-primary-text-color); display: flex; flex-direction: column; justify-content: space-between; gap: 16px; }
.ddc-overview p, .ddc-overview h3 { margin: 0; }
.ddc-overview .ddc-overall p, .ddc-overview .ddc-overall span { color: var(--button-primary-text-color) !important; }
.ddc-eyebrow { font-size: 12px; letter-spacing: .09em; text-transform: uppercase; }
.ddc-overall-score { font-size: clamp(48px, 7vw, 72px); font-weight: 500; line-height: 1.2; letter-spacing: -.06em; font-variant-numeric: tabular-nums; }
.ddc-overall-score span, .ddc-dancer-score span { font-size: 14px; font-weight: 400; letter-spacing: 0; opacity: .75; }
.ddc-score-context { font-size: 13px; line-height: 1.65; }
.ddc-overview .ddc-muted { font-size: 12px; line-height: 1.7; opacity: .8; }
.ddc-dancer-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(135px, 1fr)); gap: 12px; }
.ddc-dancer { padding: 20px; border: 1px solid var(--border-color-primary); border-radius: 18px; background: var(--background-fill-primary); }
.ddc-dancer h3 { font-size: 13px; font-weight: 500; }
.ddc-dancer-score { font-size: 32px; line-height: 1.8; letter-spacing: -.035em; }
.ddc-overview > .ddc-coverage-note, .ddc-overview > .ddc-muted { grid-column: 1 / -1; }
#ddc_practice_row { gap: 24px; align-items: flex-start; }
#ddc_practice_col { gap: 14px; }
#ddc_practice_col h3, #ddc_full_analysis h3 { font-size: 21px; font-weight: 600; letter-spacing: -.035em; }
#ddc_practice_col p { font-size: 13px; line-height: 1.65; }
.ddc_small_note p { font-size: 12px !important; line-height: 1.65; }
.ddc-moments { list-style: none !important; margin: 0 !important; padding: 0 !important; display: grid; gap: 10px; }
.ddc-moment { width: 100%; display: flex; align-items: flex-start; gap: 14px; padding: 18px; text-align: left; color: var(--body-text-color); background: var(--background-fill-primary); border: 1px solid var(--border-color-primary); border-radius: 16px; cursor: pointer; transition: border-color .15s, background .15s; font: inherit; }
.ddc-moment:hover { border-color: var(--button-primary-background-fill); background: var(--background-fill-secondary); }
.ddc-moment:focus-visible { outline: 2px solid var(--body-text-color); outline-offset: 3px; }
.ddc-moment-number { font-size: 12px; color: var(--body-text-color-subdued); padding-top: 3px; font-variant-numeric: tabular-nums; }
.ddc-moment-copy { display: grid; gap: 6px; flex: 1; min-width: 0; overflow-wrap: anywhere; }
.ddc-moment-copy strong { font-size: 15px; font-weight: 600; }
.ddc-moment-copy > span { font-size: 12px; color: var(--body-text-color-subdued); line-height: 1.5; }
.ddc-moment-range { font-variant-numeric: tabular-nums; }
.ddc-moment-play { display: grid; gap: 12px; justify-items: end; white-space: nowrap; font-size: 12px; font-variant-numeric: tabular-nums; }
.ddc-moment-play > span:last-child { font-size: 20px; }
.ddc-empty { padding: 20px; border: 1px dashed var(--border-color-primary); border-radius: 16px; color: var(--body-text-color-subdued); }
#ddc_cmp_video { border-radius: 18px; overflow: hidden; }
#ddc_cmp_video video { max-height: 58vh; width: 100%; object-fit: contain; }
#ddc_pred_video video, #ddc_in_video video { max-height: 60vh; object-fit: contain; }
#ddc_video_col { position: sticky; top: 12px; align-self: flex-start; }
#ddc_individual_report { padding: 0; border: 0; background: transparent; }
.ddc-review { padding: 24px; border: 1px solid var(--border-color-primary); border-radius: 18px; background: var(--background-fill-primary); }
.ddc-review-header { display: flex; align-items: center; justify-content: space-between; gap: 16px; border-bottom: 1px solid var(--border-color-primary); padding-bottom: 12px; }
.ddc-review h3, .ddc-review h4, .ddc-review p { margin: 0; }
.ddc-review .ddc-dancer-score { font-size: 24px; }
.ddc-review-summary { display: grid; gap: 12px; padding: 16px 0; }
.ddc-review-summary p { font-size: 13px; }
.ddc-review-summary span { display: block; color: var(--body-text-color-subdued); font-size: 11px; text-transform: uppercase; letter-spacing: .06em; margin-bottom: 4px; }
.ddc-review-step[hidden] { display: none !important; }
.ddc-review-meta { display: flex; justify-content: space-between; gap: 16px; border-top: 1px solid var(--border-color-primary); padding: 16px 0; color: var(--body-text-color-subdued); font-size: 12px; font-variant-numeric: tabular-nums; }
.ddc-review h4 { font-size: 23px; line-height: 1.3; letter-spacing: -.03em; margin-bottom: 12px; }
.ddc-review-step > p { font-size: 15px; line-height: 1.7; }
.ddc-review button { font: inherit; cursor: pointer; }
.ddc-replay { width: 100%; margin: 20px 0; padding: 14px; border-radius: 10px; border: 1px solid var(--button-primary-background-fill); background: var(--button-primary-background-fill); color: var(--button-primary-text-color); }
.ddc-review-nav { display: grid; grid-template-columns: auto minmax(0, 1fr) auto; align-items: center; gap: 8px; padding: 12px 0; border-top: 1px solid var(--border-color-primary); }
.ddc-review-nav > button { border: 1px solid var(--border-color-primary); background: var(--background-fill-secondary); color: var(--body-text-color); border-radius: 8px; padding: 10px; font-size: 12px; white-space: nowrap; }
.ddc-review-nav > button:disabled { opacity: .4; cursor: default; }
.ddc-review-dots { display: flex; flex-wrap: wrap; justify-content: center; }
#ddc_individual_report .ddc-review-dot { width: 18px; height: 28px; padding: 0; margin: 0; min-width: 0; border: none; background: transparent; position: relative; }
.ddc-review-dot::after { content: ''; display: block; width: 7px; height: 7px; border-radius: 50%; background: var(--body-text-color-subdued); opacity: .35; margin: auto; }
.ddc-review-dot[aria-current=step]::after { opacity: 1; background: var(--body-text-color); }
.ddc-review button:focus-visible { outline: 2px solid var(--body-text-color); outline-offset: 3px; }
.ddc-review .ddc-brief-footnote { color: var(--body-text-color-subdued); font-size: 11px; line-height: 1.6; margin-top: 16px; }
.ddc-brief { padding: 24px; border: 1px solid var(--border-color-primary); border-radius: 18px; background: var(--background-fill-primary); }
.ddc-brief-header { display: flex; justify-content: space-between; gap: 20px; align-items: center; }
.ddc-brief h3, .ddc-brief h4 { margin: 0; }
.ddc-brief h4 { font-size: 15px; margin: 24px 0 12px; }
.ddc-brief .ddc-eyebrow { font-size: 11px; color: var(--body-text-color-subdued); margin: 0 0 6px; }
.ddc-brief-highlights { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; padding: 20px 0; border-top: 1px solid var(--border-color-primary); }
.ddc-brief-highlights p { margin: 0; font-size: 15px; }
.ddc-brief-moments { display: grid; gap: 10px; }
.ddc-brief-moment { display: flex; gap: 18px; width: 100%; padding: 16px; text-align: left; border: 1px solid var(--border-color-primary); border-radius: 12px; background: var(--background-fill-secondary); color: var(--body-text-color); font: inherit; font-size: 14px; line-height: 1.65; cursor: pointer; }
.ddc-brief-time { flex: 0 0 62px; font-variant-numeric: tabular-nums; font-weight: 600; }
.ddc-brief-moment:hover { border-color: var(--body-text-color-subdued); }
.ddc-brief-moment:focus-visible { outline: 2px solid var(--body-text-color); outline-offset: 3px; }
.ddc-brief-footnote { color: var(--body-text-color-subdued); font-size: 12px; line-height: 1.65; margin: 20px 0 0; }
#ddc_full_analysis { margin-top: 24px; border: 1px solid var(--border-color-primary); border-radius: 16px; }
#ddc_full_analysis > button { padding: 20px; font-size: 15px; }
#ddc_full_analysis > button:focus-visible { outline: 2px solid var(--body-text-color); outline-offset: 3px; }
#ddc_timeline .ddc-playhead { position: absolute; width: 2px; margin-left: -1px; background: #8895c5; opacity: .85; pointer-events: none; z-index: 5; display: none; }
@media (max-width: 700px) {
  .gradio-container { padding: 20px 16px 40px !important; }
  #ddc_header { padding: 20px; }
  .ddc-overview { grid-template-columns: 1fr; }
  .ddc-overall { padding: 22px; }
  #ddc_video_col { position: static; }
  #ddc_practice_row { gap: 16px; }
}
"""

# Video <-> timeline sync for the Results step. gr.Plot has no click/select event of its
# own (only 'change') and nothing in Gradio reports the playing video's time without a
# server round trip, so this is done client-side against the DOM:
#   * click on the Plotly timeline -> seek the video, move the "Inspect time" slider
#     (firing its native release event so `frame_detail` runs the normal Gradio way)
#   * video playing/seeking -> a playhead line drawn over the plot follows it. It is a
#     positioned <div>, not a Plotly shape, so the heatmap isn't redrawn every frame.
#   * video paused or scrubbed -> the slider (and so the frame detail) follows.
# Slider -> video goes through `_SEEK_ON_SLIDER_JS` on the slider's own listener.
# The figure's div and the <video> are recreated on every "Compare" run, so this polls
# for them (cheap) rather than hooking once. Must be injected via `launch(head=...)` --
# `demo.load(js=...)` with no `fn` is a documented no-op in Gradio 6, it never actually runs.
_SYNC_JS = """
<script>
(() => {
  const plot = () => document.querySelector('#ddc_timeline .js-plotly-plot');
  const video = () => document.querySelector('#ddc_cmp_video video');

  window.ddcSeek = (t) => {
    const v = video();
    t = Number(t);
    if (!v || !isFinite(t)) return;
    // Tolerance stops slider -> video -> slider echoing (the slider snaps to 0.05 s).
    if (Math.abs(v.currentTime - t) > 0.06) v.currentTime = t;
    drawPlayhead();
  };

  function setSlider(t) {
    const input = document.querySelector('#ddc_t_slider input[type=range]');
    if (!input || Math.abs(Number(input.value) - t) < 0.03) return;
    const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
    setter.call(input, String(t));
    // Gradio's Slider only round-trips to Python on release (pointerup/mouseup),
    // not on a plain 'input'/'change' dispatch -- fire both so the value sticks
    // and the frame-detail callback actually runs.
    input.dispatchEvent(new Event('input', {bubbles: true}));
    input.dispatchEvent(new Event('change', {bubbles: true}));
    input.dispatchEvent(new PointerEvent('pointerup', {bubbles: true}));
    input.dispatchEvent(new MouseEvent('mouseup', {bubbles: true}));
  }

  document.addEventListener('click', (event) => {
    const nav = event.target.closest?.('button[data-review-delta], button[data-review-go]');
    if (nav && nav.closest('#ddc_individual_report')) {
      const deck = nav.closest('.ddc-review-deck');
      const steps = [...deck.querySelectorAll('.ddc-review-step')];
      const current = Number(deck.dataset.reviewIndex || 0);
      const target = nav.hasAttribute('data-review-go') ? Number(nav.dataset.reviewGo)
        : current + Number(nav.dataset.reviewDelta);
      const next = Math.max(0, Math.min(steps.length - 1, target));
      if (!Number.isInteger(next) || !steps[next]) return;
      deck.dataset.reviewIndex = String(next);
      steps.forEach((step, i) => { step.hidden = i !== next; });
      deck.querySelector('[data-review-delta="-1"]').disabled = next === 0;
      deck.querySelector('[data-review-delta="1"]').disabled = next === steps.length - 1;
      deck.querySelectorAll('[data-review-go]').forEach((dot, i) => {
        dot.setAttribute('aria-current', i === next ? 'step' : 'false');
      });
      const t = Number(steps[next].dataset.reviewTime);
      video()?.pause();
      window.ddcSeek(t);
      setSlider(t);
      return;
    }

    const card = event.target.closest?.('button[data-ddc-time]');
    if (!card || !card.closest('#ddc_practice_preview, #ddc_individual_report')) return;
    const t = Number(card.dataset.ddcTime);
    if (!Number.isFinite(t) || t < 0) return;
    window.ddcSeek(t);
    setSlider(t);
    if (card.classList.contains('ddc-replay')) video()?.play().catch(() => {});
  });

  function drawPlayhead() {
    const gd = plot(), v = video();
    if (!gd || !gd._fullLayout || !gd._fullLayout.xaxis) return;
    const host = gd.querySelector('.svg-container') || gd;
    let line = host.querySelector('.ddc-playhead');
    if (!line) {
      line = document.createElement('div');
      line.className = 'ddc-playhead';
      host.appendChild(line);
    }
    const fl = gd._fullLayout, xa = fl.xaxis;
    const ys = Object.keys(fl).filter((k) => /^yaxis\\d*$/.test(k)).map((k) => fl[k]);
    const x = v ? xa.l2p(v.currentTime) : NaN;
    if (!isFinite(x) || x < 0 || x > xa._length || !ys.length) {
      line.style.display = 'none';
      return;
    }
    const top = Math.min(...ys.map((a) => a._offset));
    const bottom = Math.max(...ys.map((a) => a._offset + a._length));
    line.style.display = 'block';
    line.style.left = (xa._offset + x) + 'px';
    line.style.top = top + 'px';
    line.style.height = (bottom - top) + 'px';
  }

  function follow() {
    const v = video();
    drawPlayhead();
    if (v && !v.paused && !v.ended) requestAnimationFrame(follow);
  }

  function attach() {
    const gd = plot();
    if (gd && gd.on && !gd._ddcHooked) {
      gd._ddcHooked = true;
      gd.on('plotly_click', (ev) => {
        if (!ev.points || !ev.points.length) return;
        const t = Number(ev.points[0].x);
        window.ddcSeek(t);
        setSlider(t);
      });
      gd.on('plotly_relayout', drawPlayhead);
      gd.on('plotly_afterplot', drawPlayhead);
      drawPlayhead();
    }
    const v = video();
    if (v && !v._ddcHooked) {
      v._ddcHooked = true;
      v.addEventListener('play', follow);
      v.addEventListener('timeupdate', drawPlayhead);
      v.addEventListener('seeked', () => { drawPlayhead(); if (v.paused) setSlider(v.currentTime); });
      v.addEventListener('pause', () => setSlider(v.currentTime));
      drawPlayhead();
    }
  }
  setInterval(attach, 500);
  window.addEventListener('resize', drawPlayhead);
})();
</script>
"""

if __name__ == "__main__":
    RUNS_DIR.mkdir(exist_ok=True)
    demo.launch(server_name="127.0.0.1", server_port=int(os.environ.get("PORT", 7860)), share=False, show_error=True,
                head=_SYNC_JS, css=_CSS, theme=_THEME, allowed_paths=[str(RUNS_DIR)])
