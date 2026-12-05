"""Report frozen-model evaluations for runs outside the training cohort."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
from pathlib import Path
from statistics import mean, median, pstdev

from filelock import FileLock, Timeout

from .dancer_features import load_labels
from .training_store import DATABASE, LEGACY_DATABASE, TrainingStore

WORKBOOK = "predictor_evaluation.xlsx"
RECORD = "lstm_evaluation.json"
PREDICTORS = ("LASSO", "LSTM", "Weighted predictor")
PROBABILITY_KEYS = ("lasso_probability", "lstm_probability", "dancer_probability")
HOLDOUT = "Frozen holdout"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _frozen_snapshot(root):
    if not any((root / name).exists() for name in (DATABASE, LEGACY_DATABASE)):
        return {}
    snapshot = TrainingStore(root).latest_snapshot()
    return snapshot if snapshot.get("state", {}).get("frozen") else {}


def _capture(root, run_name, fingerprint, prediction=None):
    from .training import _write, predict_run, signature

    run = root / run_name
    sig = signature(run)
    file = run / RECORD
    previous = _read(file)
    if (previous.get("signature") == sig and previous.get("fingerprint") == fingerprint
            and previous.get("rows") is not None):
        record = {**previous}
    else:
        if prediction is not None and prediction[0].get("fingerprint") != fingerprint:
            prediction = None
        model, predictions = prediction if prediction is not None else predict_run(root, run_name)
        if not model["evaluation_eligible"] or model["fingerprint"] != fingerprint:
            return False
        record = {"run": run_name, "video": _read(run / "meta.json").get("video", run_name),
                  "signature": sig, "fingerprint": model["fingerprint"], "ensemble": model["ensemble"],
                  "rows": [{key: row[key] for key in ("track_id", "frames_present", *PROBABILITY_KEYS,
                                                       "predicted_label", "method", "lstm_status")}
                           for row in predictions]}
    review = _read(run / "training_review.json")
    validation = _read(run / "prediction_validation.json")
    record["labels"] = {}
    if (review.get("signature") == sig and validation.get("review_action") == "saved_review"
            and (run / "labels.csv").exists()):
        record["labels"] = {str(tid): label for tid, label in load_labels(run / "labels.csv").items()}
    if record == previous:
        return False
    _write(file, record)
    return True


def _track_label(value, threshold=.5):
    return None if value is None else "dancer" if value >= threshold else "non_dancer"


def _samples(records, key, *, paired=False):
    for record in records:
        labels = record["labels"]
        for row in record["rows"]:
            probability = row[key]
            if probability is None or (paired and row["lstm_probability"] is None):
                continue
            predicted = row["predicted_label"] if key == "dancer_probability" else _track_label(probability)
            yield probability, predicted, labels.get(str(row["track_id"]))


def _accuracy(samples):
    reviewed = [(p, pred == "dancer", label) for p, pred, label in samples if label is not None]
    tp = sum(pred and actual == 1 for _, pred, actual in reviewed)
    tn = sum(not pred and actual == 0 for _, pred, actual in reviewed)
    fp = sum(pred and actual == 0 for _, pred, actual in reviewed)
    fn = sum(not pred and actual == 1 for _, pred, actual in reviewed)
    count = len(reviewed)
    accuracy = (tp + tn) / count if count else None
    balanced = (tp / (tp + fn) + tn / (tn + fp)) / 2 if tp + fn and tn + fp else None
    brier = mean((p - actual) ** 2 for p, _, actual in reviewed) if count else None
    return count, accuracy, balanced, brier, tp, tn, fp, fn


def _probability_stats(values):
    if not values:
        return (0, None, None, None, None, None)
    return len(values), mean(values), median(values), pstdev(values), min(values), max(values)


def _sheet_name(run_name):
    name = re.sub(r"[\\/*?:\[\]]", "-", run_name).strip("'")
    if name != run_name or len(name) > 27:
        name = name[:17] + "-" + hashlib.sha256(run_name.encode()).hexdigest()[:9]
    return f"Run {name}"


def _append(sheet, values):
    # Treat filenames, run IDs and methods as literal text, even if they start with "=".
    sheet.append([None, *values])
    for cell in sheet[sheet.max_row][1:]:
        if cell.data_type == "f":
            cell.data_type = "s"
    return sheet.max_row


def _format_percentages(sheet, row, columns, places=1):
    for column in columns:
        sheet.cell(row, column).number_format = f"0.{places * '0'}%"


def _header(sheet, fields):
    from openpyxl.styles import Alignment, Font, PatternFill

    row = _append(sheet, fields)
    for cell in sheet[row][1:1 + len(fields)]:
        cell.fill = PatternFill("solid", fgColor="233B50")
        cell.font = Font(name="Helvetica Neue", size=10, bold=True, color="FFFFFF")
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    sheet.row_dimensions[row].height = 28
    return row


def _base_sheet(sheet, title, widths):
    from openpyxl.styles import Border, Font, Side
    from openpyxl.utils import get_column_letter

    sheet.sheet_view.showGridLines = False
    sheet.sheet_format.defaultRowHeight = 14
    sheet.column_dimensions["A"].width = 2.83
    for index, width in enumerate(widths, 2):
        sheet.column_dimensions[get_column_letter(index)].width = width
        sheet.cell(2, index).border = Border(bottom=Side(style="thin", color="A7BDC9"))
    sheet["B2"] = title
    sheet["B2"].font = Font(name="Helvetica Neue", size=14, bold=True, color="233B50")
    sheet.row_dimensions[2].height = 22
    sheet["B3"] = sheet.title


def _section(sheet, title):
    from openpyxl.styles import Font

    row = sheet.max_row + 2
    sheet.cell(row, 2, title).font = Font(name="Helvetica Neue", size=10, bold=True, color="233B50")


def _report_statistics(sheet, records, *, show_paired=False):
    _header(sheet, ("Predictor", "Reviewed and scored", "Accuracy", "Balanced accuracy", "Brier score",
                    "True dancers", "True non-dancers", "False dancers", "Missed dancers"))
    for key, name in zip(PROBABILITY_KEYS, PREDICTORS):
        row = _append(sheet, [name, *_accuracy(_samples(records, key))])
        _format_percentages(sheet, row, (4, 5))
        sheet.cell(row, 6).number_format = "0.0000"

    if show_paired:
        _section(sheet, "Accuracy on tracks scored by both LASSO and LSTM")
        _header(sheet, ("Predictor", "Reviewed and scored", "Accuracy", "Balanced accuracy", "Brier score",
                        "True dancers", "True non-dancers", "False dancers", "Missed dancers"))
        for key, name in zip(PROBABILITY_KEYS, PREDICTORS):
            row = _append(sheet, [name, *_accuracy(_samples(records, key, paired=True))])
            _format_percentages(sheet, row, (4, 5))
            sheet.cell(row, 6).number_format = "0.0000"

    _section(sheet, "Dancer probability by label")
    _header(sheet, ("Predictor", "Label source", "Label", "Scored tracks", "Mean P(dancer)",
                    "Median P(dancer)", "Population SD", "Min P(dancer)", "Max P(dancer)"))
    for key, name in zip(PROBABILITY_KEYS, PREDICTORS):
        samples = list(_samples(records, key))
        for source in ("Predicted", "Review"):
            for label in ("dancer", "non_dancer"):
                values = [p for p, pred, actual in samples
                          if (pred if source == "Predicted" else _track_label(actual)) == label]
                row = _append(sheet, [name, source, label, *_probability_stats(values)])
                _format_percentages(sheet, row, range(6, 11))


def _write_run(book, record):
    from openpyxl.utils import get_column_letter

    sheet = book.create_sheet(_sheet_name(record["run"]))
    _base_sheet(sheet, "Track predictions", (22, 21, 17, 21, 21, 22, 19, 20, 22, 18, 22, 25, 30, 38))
    rows, labels = record["rows"], record["labels"]
    ensemble = record["ensemble"]
    sheet["B5"], sheet["C5"] = "Video", record["video"]
    sheet["C5"].data_type = "s"
    _append(sheet, ["Evaluation basis", record["basis"]])
    weight_row = _append(sheet, ["LASSO weight", ensemble["lasso_weight"], "LSTM weight",
                                 ensemble["lstm_weight"], "Dancer threshold", ensemble["threshold"]])
    _format_percentages(sheet, weight_row, (3, 5, 7))
    _append(sheet, ["Tracks", len(rows), "Labeled tracks", sum(str(row["track_id"]) in labels for row in rows),
                    "LSTM coverage", sum(row["lstm_probability"] is not None for row in rows) / len(rows)
                    if rows else None])
    _format_percentages(sheet, sheet.max_row, (7,))
    _append(sheet, ["Model fingerprint", record["fingerprint"]])
    _append(sheet, ["All probability columns show P(dancer). Blank cells indicate unavailable scores or labels."])
    fields = ("Track ID", "Person", "Frames present", "LASSO P(dancer)", "LSTM P(dancer)",
              "Weighted P(dancer)", "LASSO label", "LSTM label", "Weighted label", "Reviewed label",
              "Weighted correct", "Review source", "Prediction method", "LSTM status")
    header = _header(sheet, fields)
    for row in rows:
        tid = row["track_id"]
        lasso, lstm, weighted = (row[key] for key in PROBABILITY_KEYS)
        actual = _track_label(labels.get(str(tid)))
        predicted = row["predicted_label"]
        display_row = _append(sheet, [tid, tid + 1, row["frames_present"], lasso, lstm, weighted,
                                     _track_label(lasso), _track_label(lstm), predicted, actual,
                                     predicted == actual if actual and predicted else None,
                                     "saved review" if actual else None, row["method"], row["lstm_status"]])
        _format_percentages(sheet, display_row, (5, 6, 7), places=2)
    if not rows:
        _append(sheet, ["No persistent person tracks detected."])
    sheet.auto_filter.ref = f"B{header}:{get_column_letter(1 + len(fields))}{header + len(rows)}"
    sheet.freeze_panes = f"D{header + 1}"
    _section(sheet, "Performance against saved labels")
    _report_statistics(sheet, [record])
    return sheet


def _write_workbook(root, snapshot):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils.indexed_list import IndexedList
    from openpyxl.worksheet.hyperlink import Hyperlink
    from openpyxl.writer.theme import theme_xml

    from .training import evaluation_eligible

    book = Workbook()
    # Unstyled and number-formatted cells both inherit workbook style index zero.
    body_font = Font(name="Helvetica Neue", size=10, color="233B50")
    body_alignment = Alignment(vertical="center")
    book._fonts = IndexedList([body_font])
    book._alignments = IndexedList([body_alignment])
    book._named_styles[0].font = body_font
    book._named_styles[0].alignment = body_alignment
    book.loaded_theme = theme_xml.replace('typeface="Cambria"', 'typeface="Helvetica Neue"').replace(
        'typeface="Calibri"', 'typeface="Helvetica Neue"')
    book.calculation.calcMode = "autoNoTable"
    book.calculation.iterate = True
    book.calculation.iterateCount = 100
    book.calculation.iterateDelta = .001
    overview = book.active
    overview.title = "Overview"
    _base_sheet(overview, "Dancer predictor evaluation", (24, 34, 19, 23, 20, 22, 23, 22, 22))

    ensemble = (snapshot.get("model") or {}).get("ensemble")
    state = snapshot.get("state", {})
    fingerprint = (snapshot.get("lstm") or {}).get("fingerprint")
    holdout = []
    if ensemble:
        for path in sorted(root.glob(f"*/{RECORD}")):
            record = _read(path)
            if evaluation_eligible(state, record["run"]) and record.get("fingerprint") == fingerprint:
                holdout.append({**record, "basis": HOLDOUT})

    overview["B5"] = "All probability columns show P(dancer), including tracks labeled non_dancer."
    _append(overview, ["A score at or above the threshold is labeled dancer. Brier score ranges from 0 to 1, with lower values better."])
    if ensemble:
        row = _append(overview, ["Frozen LASSO weight", ensemble["lasso_weight"], "Frozen LSTM weight",
                                 ensemble["lstm_weight"], "Dancer threshold", ensemble["threshold"]])
        _format_percentages(overview, row, (3, 5, 7))
    else:
        _append(overview, ["Awaiting a frozen weighted model from the 15-clip cohort."])
    _section(overview, "Frozen holdout runs")
    _append(overview, ["Evaluated runs", len(holdout), "Persistent tracks",
                       sum(len(record["rows"]) for record in holdout)])
    _append(overview, ["Holdout accuracy uses explicit Save reviewed labels."])
    if holdout:
        _report_statistics(overview, holdout, show_paired=True)
    else:
        _append(overview, ["No post-cohort runs are available in the saved run directory."])

    _section(overview, "Runs")
    _header(overview, ("Run", "Video", "Evaluation basis", "Tracks", "Labeled tracks", "LSTM coverage",
                       "LASSO accuracy", "LSTM accuracy", "Weighted accuracy"))
    for record in holdout:
        sheet = _write_run(book, record)
        rows, labels = record["rows"], record["labels"]
        row = _append(overview, [record["run"], record["video"], record["basis"], len(rows),
                                 sum(str(row["track_id"]) in labels for row in rows),
                                 sum(row["lstm_probability"] is not None for row in rows) / len(rows)
                                 if rows else None,
                                 *(_accuracy(_samples([record], key))[1] for key in PROBABILITY_KEYS)])
        _format_percentages(overview, row, range(7, 11))
        overview.cell(row, 2).hyperlink = Hyperlink(ref=f"B{row}", location=f"'{sheet.title}'!B2",
                                                   display=record["run"])
        overview.cell(row, 2).font = Font(name="Helvetica Neue", size=10, color="336B87", underline="single")

    for sheet in book:
        sheet.sheet_properties.pageSetUpPr.fitToPage = True
        sheet.page_setup.orientation = "landscape"
        sheet.page_setup.fitToWidth = 1
        sheet.page_setup.fitToHeight = 0
        for side in ("left", "right", "top", "bottom"):
            setattr(sheet.page_margins, side, .25)

    destination = root / WORKBOOK
    fd, temp = tempfile.mkstemp(dir=root, suffix=".xlsx")
    os.close(fd)
    try:
        book.save(temp)
        os.replace(temp, destination)
    finally:
        Path(temp).unlink(missing_ok=True)
    return destination


def _pending(root):
    target = root / WORKBOOK
    return (not target.exists()
            or any(path.stat().st_mtime_ns > target.stat().st_mtime_ns for path in root.glob(f"*/{RECORD}")))


def evaluation_note(runs_dir, run_name, prediction=None):
    """Capture a saved run and report workbook errors without blocking the app."""
    from .training import evaluation_eligible

    root = Path(runs_dir)
    try:
        with FileLock(str(root / ".evaluation.lock"), timeout=30):
            snapshot = _frozen_snapshot(root)
            fingerprint = (snapshot.get("lstm") or {}).get("fingerprint")
            if not fingerprint or not evaluation_eligible(snapshot["state"], run_name):
                return ""
            if _capture(root, run_name, fingerprint, prediction) or _pending(root):
                _write_workbook(root, snapshot)
        return f" Evaluation recorded in {WORKBOOK}."
    except (ImportError, OSError, ValueError, RuntimeError, sqlite3.Error, Timeout) as exc:
        return f" Evaluation update pending ({exc}). Retry with python -m ddc.training export-evaluation."


def export_evaluation(runs_dir):
    """Backfill saved holdout runs and retry the workbook without fitting either model."""
    from .training import evaluation_eligible

    root = Path(runs_dir)
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".evaluation.lock"), timeout=30):
        snapshot = _frozen_snapshot(root)
        state = snapshot.get("state", {})
        fingerprint = (snapshot.get("lstm") or {}).get("fingerprint")
        if fingerprint:
            for meta in sorted(root.glob("*/meta.json")):
                run = meta.parent
                tracking = run / "tracking.jsonl"
                if evaluation_eligible(state, run.name) and tracking.is_file() and tracking.stat().st_size:
                    _capture(root, run.name, fingerprint)
        return _write_workbook(root, snapshot)
