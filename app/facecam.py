"""Find a streamer's webcam overlay in a gaming stream.

A facecam is a small face that stays in the SAME place for minutes while the
game moves around it. We sample frames spread over the recording, detect faces
with the bundled YuNet model, and look for one spot where a small face shows up
in most samples. Faces in the game itself (cutscenes, other players' cams in a
replay) move or come and go, so they do not form a stable cluster.

The result is the region to show in the top band of a "cam on top, gameplay
below" vertical clip, as fractions of the source frame, or None when there is no
facecam (a full-screen camera stream, a game with no cam).
"""

from __future__ import annotations

import logging
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from .autoreframe import MODEL_PATH, probe_size
from .ffmpeg_bin import ffmpeg_exe

logger = logging.getLogger(__name__)

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform.startswith("win") else 0
DETECT_W = 960
SAMPLES = 24
TOP_ASPECT = 1080 / 730   # shape of the top band (see clipper.STREAM_TOP_FRAC)


def find_facecam(source: Path, duration: float) -> Optional[List[float]]:
    """[x, y, w, h] (0..1 of the frame) of the region to show as the cam, or None."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    if not MODEL_PATH.is_file():
        return None
    size = probe_size(source)
    if not size or size[0] <= size[1]:
        return None  # vertical source: already phone-shaped, nothing to split
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
    dw = DETECT_W
    dh = max(2, int(round(size[1] * dw / size[0] / 2)) * 2)
    detector = cv2.FaceDetectorYN.create(str(MODEL_PATH), "", (dw, dh), 0.6, 0.3, 20)
    fps = max(0.02, SAMPLES / max(duration, 1.0))
    proc = subprocess.Popen(
        [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-i", str(source), "-an", "-sn",
         "-vf", f"fps={fps:.4f},scale={dw}:{dh}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, creationflags=_NO_WINDOW,
    )
    frames = 0
    faces: List[Tuple[float, float, float, float]] = []  # x, y, w, h in 0..1
    grays = []
    try:
        while True:
            raw = proc.stdout.read(dw * dh * 3)
            if len(raw) < dw * dh * 3:
                break
            frames += 1
            img = np.frombuffer(raw, dtype=np.uint8).reshape(dh, dw, 3)
            grays.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            _, found = detector.detect(img)
            for row in (found if found is not None else []):
                x, y, w, h = (float(v) for v in row[:4])
                faces.append((x / dw, y / dh, w / dw, h / dh))
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()
    region = choose_cam(faces, frames)
    if region and frames >= 6:
        box = overlay_box(np.stack(grays).astype(np.float32).std(axis=0), region, cv2, np)
        if box:
            region = fit_band(box)
    return region


def overlay_box(std, region: List[float], cv2, np) -> Optional[List[float]]:
    """The webcam overlay's rectangle, from motion.

    Over minutes of gameplay the game behind changes all the time while the
    streamer's room barely does, so the cam is a block of low-motion pixels
    (with a moving person in it, which the morphological close fills in). We
    take the low-motion blob around the face and return its bounding box
    [x, y, w, h] 0..1, or None if it does not look like a webcam box.
    """
    hgt, wid = std.shape
    low = (std < 14).astype(np.uint8)
    low = cv2.morphologyEx(low, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(low, connectivity=4)
    x, y, w, h = region
    cx, cy = int((x + w / 2) * wid), int((y + h * 0.45) * hgt)
    # The streamer's head moves, so the pixel under the face may count as motion:
    # take the static region that dominates the area around the face instead.
    r = max(6, int(w / 3.6 * wid * 1.5))
    window = labels[max(0, cy - r): cy + r, max(0, cx - r): cx + r]
    vals, counts = np.unique(window[window > 0], return_counts=True)
    if not len(vals):
        return None
    lab = int(vals[int(np.argmax(counts))])
    bx, by, bw, bh, area = stats[lab]
    fw, fh = w / 3.6, None
    if bw / wid > 0.5 or bh / hgt > 0.6 or bw / wid < fw * 2.0:
        return None  # a static game screen, not a cam box
    if area < 0.6 * bw * bh:
        return None  # ragged blob: not a rectangle overlay
    return [float(bx) / wid, float(by) / hgt, float(bw) / wid, float(bh) / hgt]


def fit_band(box: List[float]) -> List[float]:
    """Trim the overlay box to the top band's shape (keeps its centre)."""
    x, y, w, h = box
    frame_aspect = 16 / 9
    aspect = (w * frame_aspect) / h  # pixel aspect of the box
    if aspect > TOP_ASPECT:  # too wide: trim the sides
        nw = h * TOP_ASPECT / frame_aspect
        x += (w - nw) / 2
        w = nw
    else:  # too tall: trim top and bottom (keep a bit more headroom)
        nh = w * frame_aspect / TOP_ASPECT
        y += (h - nh) * 0.4
        h = nh
    return [round(x, 4), round(y, 4), round(w, 4), round(h, 4)]


def choose_cam(faces: List[Tuple[float, float, float, float]], frames: int) -> Optional[List[float]]:
    """Pure part: pick the stable small face and turn it into a cam region."""
    if frames < 4 or not faces:
        return None
    best: List[Tuple[float, float, float, float]] = []
    for f in faces:
        cx, cy = f[0] + f[2] / 2, f[1] + f[3] / 2
        group = [g for g in faces if abs(g[0] + g[2] / 2 - cx) < 0.03 and abs(g[1] + g[3] / 2 - cy) < 0.05]
        if len(group) > len(best):
            best = group
    if len(best) < max(3, 0.45 * frames):
        return None
    fx = statistics.median(g[0] for g in best)
    fy = statistics.median(g[1] for g in best)
    fw = statistics.median(g[2] for g in best)
    fh = statistics.median(g[3] for g in best)
    if fw * fh > 0.05:
        return None  # a big face: a camera stream, not a cam overlay - normal reframe handles it
    # Frame the face like a webcam shot: a bit of shoulders and background around it.
    # Widths are in frame-width units, heights in frame-height units; a 16:9 frame
    # means one height unit is 16/9 of a width unit in pixels.
    frame_aspect = 16 / 9
    w = min(0.45, fw * 3.6)
    h = w * frame_aspect / TOP_ASPECT
    if h > 0.6:
        h = 0.6
        w = h * TOP_ASPECT / frame_aspect
    cx = fx + fw / 2
    cy = fy + fh / 2
    x = min(max(0.0, cx - w / 2), 1.0 - w)
    y = min(max(0.0, cy - h * 0.45), 1.0 - h)
    return [round(x, 4), round(y, 4), round(w, 4), round(h, 4)]
