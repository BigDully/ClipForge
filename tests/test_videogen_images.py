"""Reference photos: upload, validation, focus-aware vertical crop, and their use in jobs/series."""

import io
import json
import time

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from app import series, videogen_images, videogen_jobs
from test_videogen import gen_env  # noqa: F401  (fixture: temp dirs + fake worker)


@pytest.fixture
def images_dir(tmp_path, monkeypatch):
    d = tmp_path / "images"
    d.mkdir()
    monkeypatch.setattr(videogen_images, "IMAGES_DIR", d)
    return d


def _png(width, height, color=(40, 80, 200)):
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = color
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return io.BytesIO(buf.tobytes())


def _split_png(width, height):
    """Left half red, right half blue (BGR)."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, : width // 2] = (0, 0, 255)
    img[:, width // 2:] = (255, 0, 0)
    return io.BytesIO(cv2.imencode(".png", img)[1].tobytes())


# ------------------------------------------------------------------ crop maths


def test_crop_box_follows_the_focus_and_stays_inside_the_photo():
    # Wide photo -> 9:16: the full height is kept, only a slice of the width.
    x, y, w, h = videogen_images.crop_box(4000, 3000, 1088, 1920, 0.5, 0.4)
    assert (y, h) == (0, 3000) and abs(w / h - 1088 / 1920) < 0.002 and abs(x - (2000 - w / 2)) <= 1
    assert videogen_images.crop_box(4000, 3000, 1088, 1920, 0.0, 0.4)[0] == 0                   # clamped left
    x_r, _, w_r, _ = videogen_images.crop_box(4000, 3000, 1088, 1920, 1.0, 0.4)
    assert x_r + w_r == 4000                                                                    # clamped right
    # Tall photo: the full width is kept, a slice of the height around the focus.
    x, y, w, h = videogen_images.crop_box(1000, 3000, 1088, 1920, 0.5, 0.4)
    assert (x, w) == (0, 1000) and abs(y - (0.4 * 3000 - h / 2)) <= 1
    assert videogen_images.crop_box(1000, 3000, 1088, 1920, 0.5, 0.0)[1] == 0
    # A photo that already has the right shape is used whole.
    assert videogen_images.crop_box(544, 960, 1088, 1920, 0.2, 0.9) == (0, 0, 544, 960)


def test_crop_to_writes_the_exact_size_around_the_chosen_point(images_dir, tmp_path):
    info = videogen_images.save_upload("two.png", _split_png(1200, 800))
    left = videogen_images.crop_to(info["image_id"], 512, 960, 0.05, 0.5, tmp_path / "é-dir-left.png")
    right = videogen_images.crop_to(info["image_id"], 512, 960, 0.95, 0.5, tmp_path / "right.png")
    for path in (left, right):
        assert cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR).shape[:2] == (960, 512)
    pix = lambda p: tuple(cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)[480, 256])  # noqa: E731
    assert pix(left) == (0, 0, 255) and pix(right) == (255, 0, 0)        # red side vs blue side


# ------------------------------------------------------------------ upload validation


def test_upload_stores_a_png_and_reports_its_size(images_dir):
    info = videogen_images.save_upload("Me.JPG", _png(800, 600))
    assert (info["width"], info["height"]) == (800, 600)
    assert info["url"] == f"/gen-images/{info['image_id']}.png"
    assert videogen_images.image_path(info["image_id"]) == images_dir / f"{info['image_id']}.png"


def test_upload_rejects_what_is_not_a_usable_photo(images_dir, monkeypatch):
    bad = videogen_images.InvalidImageError
    with pytest.raises(bad, match="Unsupported"):
        videogen_images.save_upload("clip.mp4", _png(200, 200))
    with pytest.raises(bad, match="empty"):
        videogen_images.save_upload("a.png", io.BytesIO(b""))
    with pytest.raises(bad, match="could not be read"):
        videogen_images.save_upload("a.png", io.BytesIO(b"definitely not an image"))
    with pytest.raises(bad, match="too small"):
        videogen_images.save_upload("a.png", _png(30, 30))
    monkeypatch.setattr(videogen_images, "MAX_BYTES", 100)
    with pytest.raises(bad, match="larger than"):
        videogen_images.save_upload("a.png", _png(400, 400))


def test_huge_photos_are_scaled_down(images_dir):
    info = videogen_images.save_upload("pano.png", _png(5000, 100))
    assert info["width"] == videogen_images.MAX_SIDE and info["height"] < 100


def test_image_ids_cannot_escape_the_folder(images_dir):
    for bad in ("../../etc/passwd", "x" * 32, "", "A" * 32, "0" * 31):
        assert videogen_images.image_path(bad) is None


# ------------------------------------------------------------------ jobs


def _wait(job, timeout=60):
    end = time.time() + timeout
    while job.status not in videogen_jobs.TERMINAL and time.time() < end:
        time.sleep(0.1)
    return job.snapshot()


def test_a_photo_needs_the_rights_acknowledgement():
    ref = {"image_id": "a" * 32}
    with pytest.raises(ValidationError, match="right to use"):
        videogen_jobs.VideoGenRequest(scenes=[{"prompt": "she turns around", "image": ref}])
    ok = videogen_jobs.VideoGenRequest(scenes=[{"prompt": "she turns around", "image": ref}], photo_rights=True)
    assert ok.scenes[0].image.focus_y == 0.4                       # faces sit a little above the middle
    with pytest.raises(ValidationError):
        videogen_jobs.VideoGenRequest(scenes=[{"prompt": "x y z", "image": {"image_id": "../bad"}}], photo_rights=True)
    videogen_jobs.VideoGenRequest(scenes=[{"prompt": "no photo, no acknowledgement needed"}])


def test_the_photo_becomes_the_first_frame_cropped_to_the_quality(gen_env, images_dir, monkeypatch):
    tmp_path, entries = gen_env
    dump = tmp_path / "spec.json"
    monkeypatch.setenv("FAKE_SPEC_DUMP", str(dump))
    info = videogen_images.save_upload("hero.png", _split_png(1200, 800))
    job = videogen_jobs.start_job(videogen_jobs.VideoGenRequest(
        scenes=[{"prompt": "the hero waves", "seconds": 2, "image": {"image_id": info["image_id"], "focus_x": 0.1}},
                {"prompt": "and walks away", "seconds": 2}],
        engine="ltx23", quality="draft", photo_rights=True))
    snap = _wait(job)
    assert snap["status"] == "done", snap
    spec = json.loads(dump.read_text())
    assert spec["scenes"][0]["image"].endswith("photo_0.png") and "image" not in spec["scenes"][1]
    assert entries[0]["settings"]["photos"] == [1]


def test_unknown_or_unsupported_photos_are_refused_up_front(gen_env, images_dir):
    ghost = {"image_id": "b" * 32}
    with pytest.raises(ValueError, match="no longer exists"):
        videogen_jobs.start_job(videogen_jobs.VideoGenRequest(
            scenes=[{"prompt": "a missing photo", "image": ghost}], engine="ltx23", photo_rights=True))
    real = videogen_images.save_upload("p.png", _png(300, 300))
    with pytest.raises(ValueError, match="cannot start a scene from a photo"):
        videogen_jobs.start_job(videogen_jobs.VideoGenRequest(
            scenes=[{"prompt": "wan cannot", "image": {"image_id": real["image_id"]}}], engine="wan22-5b", photo_rights=True))


# ------------------------------------------------------------------ series


def test_series_photos_reach_the_episode_jobs(gen_env, images_dir):
    info = videogen_images.save_upload("cast.png", _png(600, 900))
    ref = {"image_id": info["image_id"], "focus_x": 0.3}
    req = series.SeriesRequest(
        title="S", style="look", quality="draft", engine="ltx23", photo_rights=True,
        episodes=[{"scenes": [{"prompt": "first scene here", "seconds": 2, "image": ref}, {"prompt": "second scene", "seconds": 2}]}])
    job_req = series.episode_request(req, 0, 1, None)
    assert job_req.scenes[0].image.image_id == info["image_id"] and job_req.scenes[0].image.focus_x == 0.3
    assert job_req.scenes[1].image is None and job_req.photo_rights is True


def test_a_series_with_photos_needs_the_acknowledgement(gen_env, images_dir):
    info = videogen_images.save_upload("cast.png", _png(600, 900))
    body = dict(title="S", engine="ltx23", quality="draft", episodes=[
        {"scenes": [{"prompt": "a scene with a face", "seconds": 2, "image": {"image_id": info["image_id"]}}]}])
    with pytest.raises(ValueError, match="right to use"):
        series.start_run(series.SeriesRequest(**body))
    run = series.start_run(series.SeriesRequest(**body, photo_rights=True))
    end = time.time() + 60
    while run.snapshot()["status"] != "done" and time.time() < end:
        time.sleep(0.2)
    assert run.snapshot()["items"][0]["status"] == "done"


# ------------------------------------------------------------------ HTTP


def test_upload_endpoint(client, images_dir):
    r = client.post("/api/videogen/image", files={"file": ("me.png", _png(640, 480).getvalue(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert (body["width"], body["height"]) == (640, 480) and body["url"].startswith("/gen-images/")
    assert (images_dir / f"{body['image_id']}.png").exists()
    bad = client.post("/api/videogen/image", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert bad.status_code == 400 and "Unsupported" in bad.json()["detail"]


def test_generate_endpoint_demands_the_acknowledgement(client):
    body = {"scenes": [{"prompt": "she smiles", "image": {"image_id": "c" * 32}}], "engine": "ltx23"}
    r = client.post("/api/videogen/generate", json=body)
    assert r.status_code == 422 and "right to use" in json.dumps(r.json())
