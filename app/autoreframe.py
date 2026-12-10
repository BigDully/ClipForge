"""Automatic subject-following crop ("auto reframe") for vertical and square clips.

Cropping a 16:9 video to 9:16 keeps only about a third of the width, so a centred
crop often cuts the speaker in half. This module finds the main face over the
clip with OpenCV's YuNet detector (a 230 KB ONNX model, CPU only) and turns its
movement into a short list of crop keyframes in the same shape the manual
Reframe editor produces (``{"time", "pos_x", "pos_y", "zoom"}``), so the render
pipeline needs no special case.

It behaves like a careful camera operator:

* it follows a face only when one is **clearly the subject** (much bigger than the
  others and not a tiny background face) and never flicks between people;
* it **cuts** with the video: shot changes are detected, and the camera jumps to
  the new shot instead of gliding across it;
* within a shot it is damped - a dead zone for small movements, and never more than
  one crop-width of travel per 0.7 s;
* if it is not confident (subject often missing, tracking unstable) it returns
  ``None`` and the clip keeps the plain centred crop, so it can only help.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
from pathlib import Path
from statistics import median
from typing import List, Optional, Sequence, Tuple

from .ffmpeg_bin import ffmpeg_exe
from .paths import ASSETS_DIR

logger = logging.getLogger(__name__)

MODEL_PATH = ASSETS_DIR / "models" / "face_detection_yunet_2023mar.onnx"

# -- sampling ---------------------------------------------------------------
FRAME_FPS = 12              # frames read from the clip (cheap shot-cut detection on all of them)
DETECT_EVERY = 3            # face detection on every 3rd frame  -> 4 detections per second
DETECT_WIDTH = 640          # frames are downscaled to this width for detection
CUT_THRESHOLD = 24.0        # mean |difference| of 32x18 greyscale frames that marks a shot change
                            # (measured: real cuts 35-111, normal motion / slow pans < 9)
SCORE_THRESHOLD = 0.6
MIN_FACE_AREA = 0.005       # ignore faces smaller than 0.5% of the frame (background crowd)

# -- who to follow ----------------------------------------------------------
DOMINANCE = 1.4             # to lock on, the biggest face must be this much bigger than the next
SWITCH_RATIO = 1.4          # to leave the current face, another must stay this much bigger...
SWITCH_SEC = 1.5            # ...for this long
LOSE_SEC = 0.75             # without any face this long, the lock is dropped
HOLD_SEC = 1.5              # after losing the face keep the camera still this long, then ease to centre

# -- camera -----------------------------------------------------------------
DEAD_ZONE = 0.18            # of a crop width: subject movement smaller than this is ignored
FOLLOW_GAIN = 0.35          # fraction of the remaining distance covered per 0.25 s
MAX_SPEED_SEC = 0.7         # seconds the camera needs to move one crop-width at most
SNAP_DISTANCE = 0.9         # jump (in crop widths) inside one shot that counts as tracking instability

# -- confidence gates, applied per shot (a shot that fails keeps the centred crop) --
MIN_COVERAGE = 0.6          # fraction of the shot that must have a followed subject
MIN_SUBJECT_AREA = 0.008    # median area of the followed face (0.8% of the frame)
AMBIGUOUS_MAX = 0.35        # shots where the biggest face does NOT clearly dominate (group, crowd,
                            # split screen) in more than this share of samples: no single subject
MAX_JUMPS_PER_SEC = 1 / 12  # unexplained subject jumps allowed inside a shot
MAX_TRAVEL_RATE = 0.05      # camera travel (crop-widths per second) above which a shot is judged
                            # unreliable and centred (measured: steady subjects 0.0, crowd shots 0.08-0.15)...
MIN_STEADINESS = 0.6        # ...unless the motion is one steady walk (net move / total travel): a
                            # presenter crossing the stage, not a tracker hopping between faces
MIN_MOVEMENT = 2.0          # pan (percentage points from centre) below which a plain crop is identical
MAX_CUTS = 6                # more shot changes than this in one clip: too choppy to follow

# -- keyframes --------------------------------------------------------------
KEYFRAME_EPSILON = 0.8      # percentage points of pan error allowed when simplifying
MAX_KEYFRAMES = 30

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform.startswith("win") else 0
_VIDEO_SIZE = re.compile(r"Video:.*?(\d{2,5})x(\d{2,5})")

Face = Tuple[float, float, float]        # (centre x, centre y, area) in 0..1 frame units
Sample = Tuple[float, List[Face]]        # (time in seconds from clip start, faces seen then)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def probe_size(source: Path) -> Optional[Tuple[int, int]]:
    """(width, height) of the first video stream, or None."""
    try:
        proc = subprocess.run(
            [ffmpeg_exe(), "-hide_banner", "-i", str(source)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            stdin=subprocess.DEVNULL, timeout=30, creationflags=_NO_WINDOW,
        )
        m = _VIDEO_SIZE.search(proc.stderr or "")
        return (int(m.group(1)), int(m.group(2))) if m else None
    except Exception:  # noqa: BLE001
        return None


def crop_fractions(src_w: int, src_h: int, out_aspect: float) -> Tuple[float, float]:
    """Fraction of the source (width, height) the cover-crop window occupies."""
    src_aspect = src_w / src_h
    if src_aspect >= out_aspect:
        return out_aspect / src_aspect, 1.0
    return 1.0, src_aspect / out_aspect


def auto_reframe_keyframes(
    source: Path, start: float, end: float, out_aspect: float,
    src_size: Optional[Tuple[int, int]] = None,
) -> Optional[List[dict]]:
    """Crop keyframes that keep the main face in frame, or None to keep a centred crop.

    ``out_aspect`` is output width / height (9/16 for vertical, 1.0 for square).
    Times are seconds from the clip's own start.
    """
    try:
        size = src_size or probe_size(source)
        if not size:
            return None
        cw, ch = crop_fractions(size[0], size[1], out_aspect)
        if cw >= 0.98 and ch >= 0.98:
            return None  # source already has the target shape: nothing to pan
        axis = "x" if cw < 0.98 else "y"
        crop_span = cw if axis == "x" else ch

        found = detect_faces(source, start, end, size)
        if found is None:
            return None
        samples, cuts = found
        return plan_camera(samples, cuts, crop_span, axis, end - start)
    except Exception:  # noqa: BLE001 - reframing is an enhancement, never a failure
        logger.warning("Auto reframe failed; using a centred crop.", exc_info=True)
        return None


def plan_camera(
    samples: Sequence[Sample], cuts: Sequence[float], crop_span: float, axis: str, duration: float
) -> Optional[List[dict]]:
    """Track -> per-shot gates -> camera path. Pure (no video), so it is unit-tested directly.

    A shot is followed only if it has a single clear subject that is visible most of
    the time. Any other shot (group, crowd, split screen, no face) keeps the centred
    crop, so the feature can fix a badly framed shot without touching a good one.
    """
    if not samples:
        return None
    targets, areas = choose_track(samples, cuts, axis)
    times = [t for t, _ in samples]
    any_followed = False
    for shot, _ in _split_shots(times, cuts):
        n = len(shot)
        ambiguous = sum(1 for i in shot if _is_ambiguous(samples[i][1])) / n
        followed = [areas[i] for i in shot if areas[i] is not None]
        ok = (
            n >= 4
            and ambiguous <= AMBIGUOUS_MAX
            and len(followed) >= MIN_COVERAGE * n
            and median(followed) >= MIN_SUBJECT_AREA
        )
        if ok:
            any_followed = True
        else:
            for i in shot:
                targets[i] = None
    if not any_followed:
        return None
    return camera_keyframes(samples, targets, cuts, crop_span, axis, duration)


def _is_ambiguous(faces: Sequence[Face]) -> bool:
    """Two or more faces and the biggest is not clearly bigger than the runner-up."""
    if len(faces) < 2:
        return False
    areas = sorted((f[2] for f in faces), reverse=True)
    return areas[0] < DOMINANCE * areas[1]


def _split_shots(times: Sequence[float], cuts: Sequence[float]) -> List[Tuple[List[int], Optional[float]]]:
    """Sample indexes grouped into shots, each with the time of the cut that starts it."""
    boundaries = sorted(c for c in cuts if times and times[0] < c <= times[-1])
    shots: List[List[int]] = [[]]
    b = 0
    for i, t in enumerate(times):
        while b < len(boundaries) and boundaries[b] <= t:
            shots.append([])
            b += 1
        shots[-1].append(i)
    return [(shot, boundary) for shot, boundary in zip(shots, [None] + boundaries) if shot]


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #
def detect_faces(
    source: Path, start: float, end: float, size: Tuple[int, int]
) -> Optional[Tuple[List[Sample], List[float]]]:
    """(samples, shot-cut times) across [start, end], or None if unavailable."""
    if not MODEL_PATH.is_file():
        logger.info("Face model not found at %s; skipping auto reframe.", MODEL_PATH)
        return None
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # quiet OpenCV's DNN backend chatter
    try:
        import cv2
        import numpy as np
    except ImportError:
        logger.info("OpenCV is not installed; skipping auto reframe.")
        return None

    dw = DETECT_WIDTH
    dh = max(2, int(round(size[1] * dw / size[0] / 2)) * 2)
    detector = cv2.FaceDetectorYN.create(str(MODEL_PATH), "", (dw, dh), SCORE_THRESHOLD, 0.3, 10)
    frame_bytes = dw * dh * 3

    cmd = [
        ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
        "-ss", f"{start:.3f}", "-t", f"{max(0.1, end - start):.3f}", "-i", str(source),
        "-an", "-sn", "-vf", f"fps={FRAME_FPS},scale={dw}:{dh}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            stdin=subprocess.DEVNULL, creationflags=_NO_WINDOW)
    samples: List[Sample] = []
    cuts: List[float] = []
    previous = None
    index = 0
    try:
        while True:
            raw = proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(dh, dw, 3)
            t = index / FRAME_FPS

            small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (32, 18), interpolation=cv2.INTER_AREA)
            small = small.astype(np.float32)
            is_cut = previous is not None and float(np.abs(small - previous).mean()) > CUT_THRESHOLD
            previous = small
            if is_cut:
                cuts.append(t)

            if index % DETECT_EVERY == 0 or is_cut:  # always look at the first frame of a new shot
                _, found = detector.detect(frame)
                faces: List[Face] = []
                if found is not None:
                    for row in found:
                        x, y, w, h = (float(v) for v in row[:4])
                        area = (w * h) / (dw * dh)
                        if area >= MIN_FACE_AREA:
                            faces.append(((x + w / 2) / dw, (y + h / 2) / dh, area))
                samples.append((t, faces))
            index += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()
    return (samples, cuts) if samples else None


# --------------------------------------------------------------------------- #
# Tracking (pure)
# --------------------------------------------------------------------------- #
def choose_track(
    samples: Sequence[Sample], cuts: Sequence[float], axis: str = "x"
) -> Tuple[List[Optional[float]], List[Optional[float]]]:
    """Follow ONE clearly dominant face; returns (centre on ``axis``, face area) per sample.

    Both are None where nobody is being followed. The lock is dropped at every shot
    cut and re-acquired only when one face is clearly the biggest.
    """
    idx = 0 if axis == "x" else 1
    targets: List[Optional[float]] = []
    areas: List[Optional[float]] = []
    current: Optional[Face] = None
    last_seen = 0.0
    challenger_since: Optional[float] = None
    cut_iter = iter(sorted(cuts))
    next_cut = next(cut_iter, None)

    def dist(a: Face, b: Face) -> float:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    for t, faces in samples:
        while next_cut is not None and next_cut <= t:   # a shot change since the last sample
            current, challenger_since = None, None
            next_cut = next(cut_iter, None)

        if faces:
            last_seen = t
            ranked = sorted(faces, key=lambda f: -f[2])
            biggest = ranked[0]
            if current is None:
                if len(ranked) == 1 or biggest[2] >= DOMINANCE * ranked[1][2]:
                    current, challenger_since = biggest, None
            else:
                nearest = min(faces, key=lambda f: dist(f, current))
                if biggest is not nearest and biggest[2] > SWITCH_RATIO * nearest[2]:
                    challenger_since = t if challenger_since is None else challenger_since
                    if t - challenger_since >= SWITCH_SEC:
                        current, challenger_since = biggest, None
                    else:
                        current = nearest
                else:
                    challenger_since = None
                    current = nearest
        elif current is not None and t - last_seen > LOSE_SEC:
            current, challenger_since = None, None

        targets.append(current[idx] if current else None)
        areas.append(current[2] if current else None)
    return targets, areas


# --------------------------------------------------------------------------- #
# Camera (pure)
# --------------------------------------------------------------------------- #
def camera_keyframes(
    samples: Sequence[Sample], targets: Sequence[Optional[float]], cuts: Sequence[float],
    crop_span: float, axis: str, duration: float, stats: Optional[dict] = None,
) -> Optional[List[dict]]:
    """Damped follow-camera through ``targets``; simplified keyframes, or None.

    ``crop_span`` is the crop window's size as a fraction of the frame on the panning
    axis. Positions are 0-100 % of the pannable range (50 = centred). Each shot is
    planned on its own and the camera jumps at the cut.
    """
    if crop_span >= 0.999 or not any(t is not None for t in targets):
        return None

    times = [t for t, _ in samples]
    kept = _split_shots(times, cuts)

    half = crop_span / 2
    lo, hi = half, 1.0 - half
    span = 1.0 - crop_span
    jumps = 0
    segments: List[Tuple[List[Tuple[float, float]], Optional[float]]] = []  # (points, cut time)

    for shot, boundary in kept:
        raw = [targets[i] for i in shot]
        # Gaps: hold the last position briefly, then head back to the centre.
        filled: List[float] = []
        last: Optional[float] = next((v for v in raw if v is not None), None)
        gap_start: Optional[float] = None
        for i, v in zip(shot, raw):
            if v is not None:
                last, gap_start = v, None
            else:
                gap_start = times[i] if gap_start is None else gap_start
                if times[i] - gap_start > HOLD_SEC:
                    last = 0.5
            filled.append(0.5 if last is None else last)

        smooth = [median(filled[max(0, j - 2): j + 3]) for j in range(len(filled))]
        cam = min(hi, max(lo, smooth[0]))
        path = [cam]
        for j in range(1, len(shot)):
            dt = max(1e-3, times[shot[j]] - times[shot[j - 1]])
            target = min(hi, max(lo, smooth[j]))
            delta = target - cam
            if abs(delta) > SNAP_DISTANCE * crop_span:
                cam = target                      # subject jumped inside one shot: unreliable, count it
                jumps += 1
            elif abs(delta) > DEAD_ZONE * crop_span:
                step = crop_span / MAX_SPEED_SEC * dt
                cam += max(-step, min(step, delta * min(1.0, FOLLOW_GAIN * dt * 4.0)))
            path.append(cam)
        shot_len = max(1.0, times[shot[-1]] - times[shot[0]])
        travel = sum(abs(b - a) for a, b in zip(path, path[1:]))
        rate = travel / crop_span / shot_len
        steadiness = abs(path[-1] - path[0]) / travel if travel > 0 else 1.0
        if stats is not None:
            stats.setdefault("rates", []).append(round(rate, 3))
        if rate > MAX_TRAVEL_RATE and steadiness < MIN_STEADINESS:
            path = [min(hi, max(lo, 0.5))] * len(path)  # the camera never settles: keep this shot centred
        segments.append(
            ([(times[i], max(0.0, min(100.0, (c - half) / span * 100.0))) for i, c in zip(shot, path)], boundary)
        )

    if len(kept) - 1 > MAX_CUTS:
        return None  # fast-cut montage: shots are too short to frame meaningfully
    if jumps > max(1.0, MAX_JUMPS_PER_SEC * duration):
        return None  # the tracked person keeps changing inside a shot: not reliable
    if max(abs(p - 50.0) for seg, _ in segments for _, p in seg) < MIN_MOVEMENT:
        return None  # the subject is centred: the plain (faster) centred crop is identical

    epsilon = KEYFRAME_EPSILON
    while True:
        points: List[Tuple[float, float]] = []
        for seg, boundary in segments:
            simplified = _simplify(seg, epsilon)
            if boundary is not None and points:
                # jump at the cut: hold the old position right up to it, then the new one
                points.append((max(points[-1][0], boundary - 0.02), points[-1][1]))
                points.append((boundary, simplified[0][1]))
            points.extend(simplified)
        if len(points) <= MAX_KEYFRAMES or epsilon > 100.0:  # 100 pp collapses every shot to 2 points
            break
        epsilon *= 1.5

    key = "pos_x" if axis == "x" else "pos_y"
    other = "pos_y" if axis == "x" else "pos_x"
    return [{"time": round(t, 3), key: round(p, 2), other: 50.0, "zoom": 100.0} for t, p in points]


def _simplify(points: Sequence[Tuple[float, float]], epsilon: float) -> List[Tuple[float, float]]:
    """Ramer-Douglas-Peucker on (time, position): fewest points within ``epsilon``."""
    if len(points) < 3:
        return list(points)
    (t0, p0), (t1, p1) = points[0], points[-1]
    worst, worst_i = 0.0, 0
    for i in range(1, len(points) - 1):
        t, p = points[i]
        line = p0 + (p1 - p0) * ((t - t0) / (t1 - t0) if t1 > t0 else 0.0)
        err = abs(p - line)
        if err > worst:
            worst, worst_i = err, i
    if worst <= epsilon:
        return [points[0], points[-1]]
    left = _simplify(points[: worst_i + 1], epsilon)
    right = _simplify(points[worst_i:], epsilon)
    return left[:-1] + right
