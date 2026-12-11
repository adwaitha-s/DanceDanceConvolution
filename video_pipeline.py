"""Video-in -> tracking JSON + overlay video pipeline.

Wraps the detection logic already in pose_demo.py (YOLO) and
mediapipe_pose_demo.py (MediaPipe) to process a full video file end-to-end,
with no live preview window: read every frame, run pose detection, write an
annotated overlay video, and write one JSON Lines record per frame. Used by
app.py (the web UI) and reusable standalone.

Unlike the live demo scripts (which timestamp records by wall-clock time),
records here are timestamped by position in the video (frame_idx / fps),
since that is what matters for post-hoc analysis of a recorded clip.
"""

from __future__ import annotations

import contextlib
import functools
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2

import pose_demo
import mediapipe_pose_demo as mpd

# COCO-WholeBody keypoint layout (rtmlib's Wholebody): 0-16 body (COCO-17,
# same order/names as pose_demo.py), 17-22 feet, 23-90 face (skipped here --
# not needed for body/hand tracking and it would triple the JSONL size),
# 91-111 left hand, 112-132 right hand (same 21-point order as
# mediapipe_pose_demo.HAND_LANDMARK_NAMES).
RTMW_FOOT_NAMES = [
    "left_big_toe", "left_small_toe", "left_heel",
    "right_big_toe", "right_small_toe", "right_heel",
]
RTMW_BODY_SLICE = slice(0, 17)
RTMW_FOOT_SLICE = slice(17, 23)
RTMW_LEFT_HAND_SLICE = slice(91, 112)
RTMW_RIGHT_HAND_SLICE = slice(112, 133)


def _best_device() -> str:
    """'mps' on a Mac with PyTorch's Metal backend available, else 'cpu'.

    Pose inference (RTMW/YOLO), not video encoding, is what pegs every core on
    a fresh Analyze run -- both are CPU-only by default. ultralytics (YOLO)
    doesn't fall back on its own if 'mps' isn't actually usable, so this is
    checked once here rather than hardcoded; rtmlib's own device mapping for
    RTMW already does its own equivalent check internally (see Wholebody(...)
    below), so it doesn't need this helper.
    """
    try:
        import torch
        return "mps" if torch.backends.mps.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _parse_rate(rate: str) -> float:
    num, _, den = rate.partition("/")
    return float(num) / float(den or 1) if float(den or 1) else 0.0


@contextlib.contextmanager
def _cfr_source(video_path: str):
    """Yield a constant-frame-rate copy of video_path if it's variable-frame-rate.

    OpenCV reads VFR frames back-to-back and reports a single guessed fps, so
    writing the overlay at that fps makes playback speed drift against the
    original wherever the source's real frame timing differed. Resampling to
    CFR at the source's true average rate first (frames dup/dropped to match
    real timestamps) keeps overlay timing, frame indices, and JSONL `t`
    aligned with the source's real clock. No-op if ffmpeg/ffprobe are missing
    or the source is already CFR.
    """
    if shutil.which("ffprobe") is None or shutil.which("ffmpeg") is None:
        yield video_path
        return
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=r_frame_rate,avg_frame_rate",
         "-of", "csv=p=0", video_path],
        capture_output=True, text=True,
    )
    try:
        r_rate, avg_rate = (_parse_rate(x) for x in probe.stdout.strip().split(","))
    except ValueError:
        yield video_path
        return
    if avg_rate <= 0 or abs(r_rate - avg_rate) / avg_rate < 0.01:
        yield video_path
        return

    avg_str = probe.stdout.strip().split(",")[1]
    with tempfile.TemporaryDirectory() as tmp:
        cfr_path = str(Path(tmp) / "cfr.mp4")
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", video_path, "-an",
             "-vf", f"fps={avg_str}", "-c:v", "libx264", "-crf", "23",
             "-preset", "veryfast", "-pix_fmt", "yuv420p", cfr_path],
            check=True,
        )
        yield cfr_path


def _cfr_input(fn):
    @functools.wraps(fn)
    def wrapper(video_path, *args, **kwargs):
        with _cfr_source(video_path) as path:
            return fn(path, *args, **kwargs)
    return wrapper


@functools.lru_cache(maxsize=1)
def _has_videotoolbox() -> bool:
    if sys.platform != "darwin" or shutil.which("ffmpeg") is None:
        return False
    out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    return "h264_videotoolbox" in out


def open_video(video_path) -> cv2.VideoCapture:
    """Open a video for sequential reading, hardware-decoded on macOS when safe.

    OpenCV's default FFmpeg backend decodes in software on every core, which for
    4K HEVC phone footage costs ~15x the CPU of AVFoundation's VideoToolbox
    decode. AVFoundation is only used when it agrees with the FFmpeg backend on
    frame size (it does not apply rotation metadata) and on frame rate, and only
    for readers that go front to back -- seeking stays on the default backend.

    The frame-rate check guards frame alignment: tracking data is indexed by the
    FFmpeg backend's frames. On an iPhone HEVC clip whose stream starts with
    decode-only frames (negative timestamps), AVFoundation returned one extra
    leading frame, shifting every frame by one against the tracking data; that
    clip was also the only one of six tested where the two backends reported
    different frame rates (29.67 vs 29.99). The reported frame *counts* are not
    usable for this -- they differ by 1-2 even on clips that align exactly.
    """
    default = cv2.VideoCapture(str(video_path))
    if sys.platform != "darwin" or not default.isOpened():
        return default
    hw = cv2.VideoCapture(str(video_path), cv2.CAP_AVFOUNDATION)
    same_size = all(int(hw.get(prop)) == int(default.get(prop))
                    for prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    fps = default.get(cv2.CAP_PROP_FPS)
    same_rate = fps > 0 and abs(hw.get(cv2.CAP_PROP_FPS) - fps) <= 1e-3 * fps
    if hw.isOpened() and same_size and same_rate:
        default.release()
        return hw
    hw.release()
    return default


def _reencode_h264(raw_path: Path, final_path: Path) -> Path:
    """Re-encode to H.264/yuv420p with ffmpeg so browsers can play it inline.

    Use the bundled FFmpeg if there is no system executable on PATH. On macOS,
    prefer the VideoToolbox hardware encoder when the system FFmpeg supports it.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        try:
            from imageio_ffmpeg import get_ffmpeg_exe

            ffmpeg = get_ffmpeg_exe()
        except (ImportError, RuntimeError) as exc:
            raise RuntimeError(
                "Browser-playable overlays require FFmpeg. Install the project dependencies "
                "or make FFmpeg available on PATH."
            ) from exc
    base = [ffmpeg, "-y", "-loglevel", "error", "-i", str(raw_path)]
    tail = ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(final_path)]
    done = False
    if _has_videotoolbox():
        done = subprocess.run(base + ["-c:v", "h264_videotoolbox", "-q:v", "55"] + tail).returncode == 0
    if not done:
        subprocess.run(base + ["-c:v", "libx264", "-preset", "veryfast"] + tail, check=True)
    raw_path.unlink()
    return final_path


@_cfr_input
def analyze_video_yolo(
    video_path: str,
    out_jsonl: str,
    out_video: str,
    model: str = "yolo11n-pose.pt",
    device: str | None = None,
    conf: float = 0.5,
    imgsz: int = 640,
    track: bool = True,
    on_progress=None,
) -> dict:
    """Run YOLO pose over every frame of video_path. Returns a summary dict."""
    device = device or _best_device()
    yolo = pose_demo.YOLO(model)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video {video_path!r}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_video = Path(out_video)
    raw_video = out_video.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    predict_kwargs = dict(conf=conf, imgsz=imgsz, device=device, verbose=False)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_idx = 0
    max_people = 0
    try:
        with open(out_jsonl, "w") as f:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if track:
                    results = yolo.track(frame, persist=True, **predict_kwargs)
                else:
                    results = yolo.predict(frame, **predict_kwargs)
                result = results[0]

                record = pose_demo.frame_to_record(frame_idx, frame_idx / fps, result)
                f.write(json.dumps(record) + "\n")
                max_people = max(max_people, len(record["people"]))

                writer.write(result.plot())
                frame_idx += 1
                if on_progress is not None:
                    on_progress(frame_idx, total)
    finally:
        cap.release()
        writer.release()

    _reencode_h264(raw_video, out_video)
    return {"frames": frame_idx, "fps": round(fps, 2), "max_people_detected": max_people}


@_cfr_input
def analyze_video_mediapipe(
    video_path: str,
    out_jsonl: str,
    out_video: str,
    num_poses: int = 1,
    num_hands: int = 2,
    min_conf: float = 0.5,
    on_progress=None,
) -> dict:
    """Run MediaPipe pose+hands over every frame of video_path. Returns a summary dict."""
    pose_model = mpd.ensure_model(mpd.MODELS_DIR / "pose_landmarker_lite.task", mpd.POSE_MODEL_URL)
    hand_model = mpd.ensure_model(mpd.MODELS_DIR / "hand_landmarker.task", mpd.HAND_MODEL_URL)

    # IMAGE mode, not VIDEO: MediaPipe's VIDEO/LIVE_STREAM running mode caps
    # PoseLandmarker at 1 detected person regardless of num_poses (tested
    # against mediapipe==0.10.31) -- its cross-frame tracking optimization
    # only carries forward a single person's ROI. Since we're processing a
    # pre-recorded file frame-by-frame anyway (not a live stream), running
    # each frame as an independent IMAGE detection sidesteps that and
    # correctly finds all people, at the cost of the temporal smoothing
    # VIDEO mode would otherwise provide.
    pose_landmarker = mpd.PoseLandmarker.create_from_options(mpd.PoseLandmarkerOptions(
        base_options=mpd.BaseOptions(model_asset_path=str(pose_model)),
        running_mode=mpd.RunningMode.IMAGE,
        num_poses=num_poses,
        min_pose_detection_confidence=min_conf,
    ))
    hand_landmarker = mpd.HandLandmarker.create_from_options(mpd.HandLandmarkerOptions(
        base_options=mpd.BaseOptions(model_asset_path=str(hand_model)),
        running_mode=mpd.RunningMode.IMAGE,
        num_hands=num_hands,
        min_hand_detection_confidence=min_conf,
    ))

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video {video_path!r}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_video = Path(out_video)
    raw_video = out_video.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_idx = 0
    max_people = 0
    max_hands = 0
    try:
        with open(out_jsonl, "w") as f:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mpd.mp.Image(image_format=mpd.mp.ImageFormat.SRGB, data=rgb)

                pose_result = pose_landmarker.detect(mp_image)
                hand_result = hand_landmarker.detect(mp_image)

                record = {
                    "frame": frame_idx,
                    "t": round(frame_idx / fps, 4),
                    "poses": mpd.pose_to_record(pose_result, width, height),
                    "hands": mpd.hands_to_record(hand_result, width, height),
                }
                f.write(json.dumps(record) + "\n")
                max_people = max(max_people, len(record["poses"]))
                max_hands = max(max_hands, len(record["hands"]))

                for pose in record["poses"]:
                    pts = [(int(x), int(y)) for x, y, *_ in pose["landmarks"].values()]
                    mpd.draw_landmarks(frame, pts, mpd.POSE_CONNECTIONS, (0, 255, 0))
                for hand in record["hands"]:
                    pts = [(int(x), int(y)) for x, y, *_ in hand["landmarks"].values()]
                    color = (255, 0, 0) if hand["handedness"] == "Left" else (0, 0, 255)
                    mpd.draw_landmarks(frame, pts, mpd.HAND_CONNECTIONS, color)
                writer.write(frame)
                frame_idx += 1
                if on_progress is not None:
                    on_progress(frame_idx, total)
    finally:
        cap.release()
        writer.release()
        pose_landmarker.close()
        hand_landmarker.close()

    _reencode_h264(raw_video, out_video)
    return {
        "frames": frame_idx, "fps": round(fps, 2),
        "max_people_detected": max_people, "max_hands_detected": max_hands,
    }


def _rtmw_person_to_record(person_id: int, bbox, keypoints, scores, conf_thr: float) -> dict:
    def kp_dict(names, kp_slice):
        pts = keypoints[kp_slice]
        scs = scores[kp_slice]
        return {
            name: [round(float(x), 1), round(float(y), 1), round(float(s), 3)]
            for name, (x, y), s in zip(names, pts, scs)
        }

    entry = {
        "id": person_id,
        "bbox": [round(float(v), 1) for v in bbox],
        "conf": round(float(scores[RTMW_BODY_SLICE].mean()), 3),
        "keypoints": kp_dict(pose_demo.KEYPOINT_NAMES, RTMW_BODY_SLICE),
    }
    entry["keypoints"].update(kp_dict(RTMW_FOOT_NAMES, RTMW_FOOT_SLICE))
    # "left_hand_"/"right_hand_" prefix, not just "left_"/"right_" -- the
    # hand's own wrist landmark would otherwise collide with the body's
    # left_wrist/right_wrist key.
    left_hand = kp_dict([f"left_hand_{n}" for n in mpd.HAND_LANDMARK_NAMES], RTMW_LEFT_HAND_SLICE)
    right_hand = kp_dict([f"right_hand_{n}" for n in mpd.HAND_LANDMARK_NAMES], RTMW_RIGHT_HAND_SLICE)
    if max((v[2] for v in left_hand.values()), default=0) >= conf_thr:
        entry["keypoints"].update(left_hand)
    if max((v[2] for v in right_hand.values()), default=0) >= conf_thr:
        entry["keypoints"].update(right_hand)
    return entry


@_cfr_input
def analyze_video_rtmw(
    video_path: str,
    out_jsonl: str,
    out_video: str,
    mode: str = "lightweight",
    hand_conf: float = 0.3,
    on_progress=None,
) -> dict:
    """Run RTMW (RTMPose whole-body, via rtmlib) over every frame of video_path.

    Unlike MediaPipe's separate body/hand models, RTMW is a single top-down
    pipeline (person detector + per-person pose) so body and hand keypoints
    come out already linked to the same person -- no post-hoc matching
    needed, and no artificial cap on how many people it finds. `mode` is
    "performance" (most accurate, slowest), "balanced", or "lightweight"
    (fastest, default -- good enough accuracy for most footage and ~4x
    faster on CPU).
    """
    from rtmlib import RTMPose, Wholebody, draw_skeleton

    # The detector (YOLOX) and pose net are built separately below because
    # only one of them can safely run on CoreML. rtmlib maps device="mps" to
    # onnxruntime's CoreMLExecutionProvider, which looks like it should work
    # for both (this Mac has it, and rtmlib assigns most of each graph to it
    # without error) -- but the detector crashes at actual inference time:
    # CoreML infers a different output rank than the graph's static shape
    # ("CoreML static output shape ... and inferred shape ... have different
    # ranks"), a real onnxruntime/CoreML bug with that model's dynamic shapes,
    # not something rtmlib falls back from gracefully. Verified by testing
    # actual inference, not just session construction -- so the detector
    # stays on CPU unconditionally.
    #
    # The pose net (RTMPose, called once per detected person -- the dominant
    # per-frame cost once there's more than one dancer) has no such problem:
    # verified both for correctness (on a real frame, CPU vs. CoreML keypoints
    # matched to within ~1px, scores within ~0.002) and for speed (on a
    # 3-person frame, 74ms/frame on CPU vs. 17ms/frame on CoreML). So it's
    # the one part of RTMW that's safe and worth offloading.
    wholebody = Wholebody(mode=mode, backend="onnxruntime", device="cpu")
    if _best_device() == "mps":
        wholebody.pose_model = RTMPose(
            Wholebody.MODE[mode]["pose"],
            model_input_size=Wholebody.MODE[mode]["pose_input_size"],
            to_openpose=False, backend="onnxruntime", device="mps")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video {video_path!r}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_video = Path(out_video)
    raw_video = out_video.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_idx = 0
    max_people = 0
    max_hands = 0
    try:
        with open(out_jsonl, "w") as f:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                bboxes = wholebody.det_model(frame)
                keypoints, scores = wholebody.pose_model(frame, bboxes=bboxes)

                people = [
                    _rtmw_person_to_record(i, bbox, kp, sc, hand_conf)
                    for i, (bbox, kp, sc) in enumerate(zip(bboxes, keypoints, scores))
                ]

                record = {"frame": frame_idx, "t": round(frame_idx / fps, 4), "people": people}
                f.write(json.dumps(record) + "\n")
                max_people = max(max_people, len(people))
                hands_this_frame = sum(
                    ("left_hand_wrist" in p["keypoints"]) + ("right_hand_wrist" in p["keypoints"])
                    for p in people
                )
                max_hands = max(max_hands, hands_this_frame)

                if len(keypoints):
                    # Draw only what's in the JSONL (body/feet/hands) -- zero
                    # out the 68 face-keypoint scores rather than pull them
                    # from the drawing library's own hardcoded point set.
                    draw_scores = scores.copy()
                    draw_scores[:, 23:91] = 0
                    frame = draw_skeleton(frame, keypoints, draw_scores, kpt_thr=0.3)
                writer.write(frame)
                frame_idx += 1
                if on_progress is not None:
                    on_progress(frame_idx, total)
    finally:
        cap.release()
        writer.release()

    _reencode_h264(raw_video, out_video)
    return {
        "frames": frame_idx, "fps": round(fps, 2),
        "max_people_detected": max_people, "max_hands_detected": max_hands,
    }
