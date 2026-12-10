"""Reference photos for the video generator: a character to animate, a person to bring to life.

A photo becomes the **first frame** of a scene and the prompt describes what happens next. This
module stores uploaded photos (as PNG, orientation fixed, size capped) and crops them to the
vertical frame of the chosen quality around a focus point the user picks, so a face is never cut
off by a blind centre crop.

Ids are 32-char hex uuids generated here, so an id can never reach a file outside the folder.
"""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import BinaryIO, Optional

from .paths import GEN_DIR

IMAGES_DIR = GEN_DIR / "images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MAX_BYTES = 30 * 1024 * 1024
MAX_SIDE = 4096
MIN_SIDE = 64
_ID_RE = re.compile(r"^[0-9a-f]{32}$")


class InvalidImageError(ValueError):
    pass


def _np_cv2():
    import cv2
    import numpy as np

    return cv2, np


def _imread(path: Path):
    cv2, np = _np_cv2()
    # imdecode (not imread) so non-ASCII Windows paths work.
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def _imwrite_png(path: Path, image) -> None:
    cv2, _np = _np_cv2()
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise InvalidImageError("Could not write the image.")
    buf.tofile(str(path))


def save_upload(filename: str, fileobj: BinaryIO) -> dict:
    """Store an uploaded photo and return ``{image_id, width, height, url}``."""
    cv2, np = _np_cv2()
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise InvalidImageError(
            f"Unsupported file type '{ext or 'unknown'}'. Use a photo ({', '.join(sorted(ALLOWED_EXTS))})."
        )
    data = fileobj.read(MAX_BYTES + 1)
    if not data:
        raise InvalidImageError("The uploaded file is empty.")
    if len(data) > MAX_BYTES:
        raise InvalidImageError(f"That photo is larger than {MAX_BYTES // (1024 * 1024)} MB.")
    # IMREAD_COLOR applies the EXIF orientation and drops any transparency.
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise InvalidImageError("That file could not be read as a picture.")
    h, w = image.shape[:2]
    if min(h, w) < MIN_SIDE:
        raise InvalidImageError(f"That picture is too small (at least {MIN_SIDE} pixels on each side).")
    if max(h, w) > MAX_SIDE:
        scale = MAX_SIDE / max(h, w)
        image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        h, w = image.shape[:2]
    image_id = uuid.uuid4().hex
    _imwrite_png(IMAGES_DIR / f"{image_id}.png", image)
    return {"image_id": image_id, "width": w, "height": h, "url": f"/gen-images/{image_id}.png"}


def image_path(image_id: str) -> Optional[Path]:
    """The stored photo for an id, or None (bad id or removed)."""
    if not _ID_RE.match(image_id or ""):
        return None
    p = IMAGES_DIR / f"{image_id}.png"
    return p if p.is_file() else None


def crop_box(img_w: int, img_h: int, out_w: int, out_h: int, focus_x: float, focus_y: float) -> tuple:
    """The largest ``out_w:out_h`` rectangle inside the image, centred as close to the focus
    point as the borders allow. Returns ``(x, y, w, h)`` in image pixels."""
    aspect = out_w / out_h
    if img_w / img_h > aspect:      # image is wider than the frame: crop the sides
        box_h, box_w = img_h, img_h * aspect
    else:                           # image is taller than the frame: crop top and bottom
        box_w, box_h = img_w, img_w / aspect
    x = min(max(focus_x * img_w - box_w / 2, 0), img_w - box_w)
    y = min(max(focus_y * img_h - box_h / 2, 0), img_h - box_h)
    return round(x), round(y), max(1, round(box_w)), max(1, round(box_h))


def crop_to(image_id: str, out_w: int, out_h: int, focus_x: float, focus_y: float, out_path: Path) -> Path:
    """Write the photo cropped around the focus point and resized to exactly ``out_w x out_h``."""
    cv2, _np = _np_cv2()
    src = image_path(image_id)
    if src is None:
        raise InvalidImageError("A photo used in this video no longer exists. Upload it again.")
    image = _imread(src)
    if image is None:
        raise InvalidImageError("A photo used in this video could not be read.")
    h, w = image.shape[:2]
    x, y, bw, bh = crop_box(w, h, out_w, out_h, focus_x, focus_y)
    patch = image[y:y + bh, x:x + bw]
    interp = cv2.INTER_AREA if bw >= out_w else cv2.INTER_CUBIC
    _imwrite_png(out_path, cv2.resize(patch, (out_w, out_h), interpolation=interp))
    return out_path
