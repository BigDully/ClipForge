"""Auto reframe: tracking, camera, gates - pure logic on synthetic face data, plus cut detection on real video."""

import subprocess

import pytest

from app import autoreframe as ar
from app.ffmpeg_bin import ffmpeg_exe

CROP = 9 / 16 / (16 / 9)          # crop window / frame width for a 16:9 -> 9:16 crop (0.316)
FPS = 4


def shot(cx, seconds, start=0.0, area=0.03, extra=()):
    """Samples of one face at ``cx`` for ``seconds`` (4 detections per second)."""
    n = int(seconds * FPS)
    return [(start + i / FPS, [(cx, 0.4, area), *extra]) for i in range(n)]


def positions(kf):
    return [k["pos_x"] for k in kf]


# --------------------------------------------------------------------------- #
# Tracking
# --------------------------------------------------------------------------- #
def test_locks_onto_the_dominant_face_and_ignores_a_tiny_background_face():
    samples = shot(0.7, 3, area=0.03, extra=[(0.2, 0.4, 0.006)])
    targets, areas = ar.choose_track(samples, [])
    assert all(t == pytest.approx(0.7) for t in targets)
    assert all(a == pytest.approx(0.03) for a in areas)


def test_does_not_lock_when_no_face_is_clearly_bigger():
    samples = [(i / FPS, [(0.3, 0.4, 0.02), (0.7, 0.4, 0.021)]) for i in range(12)]
    targets, _ = ar.choose_track(samples, [])
    assert all(t is None for t in targets)


def test_keeps_the_lock_through_a_short_dropout_then_drops_it():
    samples = shot(0.7, 1) + [(1 + i / FPS, []) for i in range(12)]  # face vanishes for 3 s
    targets, _ = ar.choose_track(samples, [])
    assert targets[4 + 1] == pytest.approx(0.7)       # 0.25 s into the dropout: still held
    assert targets[-1] is None                         # 3 s later: lock dropped


def test_only_switches_to_a_bigger_face_after_it_dominates_for_a_while():
    """Two people: a big face appears at 0.2 while we follow one at 0.7."""
    a = [(i / FPS, [(0.7, 0.4, 0.03)]) for i in range(8)]
    b = [(2 + i / FPS, [(0.7, 0.4, 0.02), (0.2, 0.4, 0.05)]) for i in range(20)]  # 2.5x bigger, 5 s
    targets, _ = ar.choose_track(a + b, [])
    assert targets[8] == pytest.approx(0.7)            # just appeared: not yet
    assert targets[-1] == pytest.approx(0.2)           # dominated long enough: switched


def test_a_shot_cut_resets_the_lock():
    samples = shot(0.7, 2) + shot(0.3, 2, start=2.0)
    targets, _ = ar.choose_track(samples, cuts=[2.0])
    assert targets[7] == pytest.approx(0.7)
    assert targets[8] == pytest.approx(0.3)            # new shot: immediately on the new face


# --------------------------------------------------------------------------- #
# Camera
# --------------------------------------------------------------------------- #
def test_off_centre_subject_gets_a_steady_pan_to_them():
    samples = shot(0.8, 6)
    kf = ar.plan_camera(samples, [], CROP, "x", 6)
    assert kf is not None
    expected = (0.8 - CROP / 2) / (1 - CROP) * 100
    assert all(p == pytest.approx(expected, abs=1.0) for p in positions(kf))
    assert all(k["zoom"] == 100.0 and k["pos_y"] == 50.0 for k in kf)


def test_a_centred_subject_keeps_the_plain_centred_crop():
    assert ar.plan_camera(shot(0.5, 6), [], CROP, "x", 6) is None


def test_camera_never_moves_faster_than_the_speed_limit():
    walk = [(i / FPS, [(0.3 + 0.45 * min(1.0, i / (3 * FPS)), 0.4, 0.03)]) for i in range(7 * FPS)]  # crosses the frame in 3 s
    kf = ar.plan_camera(walk, [], CROP, "x", 7)
    assert kf is not None and positions(kf)[-1] > 75
    limit_pp_per_s = (CROP / ar.MAX_SPEED_SEC) / (1 - CROP) * 100
    for a, b in zip(kf, kf[1:]):
        dt = b["time"] - a["time"]
        if dt > 0:
            assert abs(b["pos_x"] - a["pos_x"]) / dt <= limit_pp_per_s * 1.25


def test_small_subject_movements_are_ignored_by_the_dead_zone():
    wobble = [(i / FPS, [(0.75 + (0.01 if i % 2 else -0.01), 0.4, 0.03)]) for i in range(24)]
    kf = ar.plan_camera(wobble, [], CROP, "x", 6)
    assert kf is not None and max(positions(kf)) - min(positions(kf)) < 3


def test_the_camera_jumps_at_a_cut_instead_of_gliding():
    samples = shot(0.8, 3) + shot(0.25, 3, start=3.0)
    kf = ar.plan_camera(samples, [3.0], CROP, "x", 6)
    assert kf is not None
    jumps = [(a, b) for a, b in zip(kf, kf[1:]) if b["time"] - a["time"] <= 0.03 and abs(b["pos_x"] - a["pos_x"]) > 30]
    assert len(jumps) == 1 and jumps[0][1]["time"] == pytest.approx(3.0, abs=0.05)


def test_many_cuts_return_promptly_with_no_reframe():
    """Regression: simplification used to loop forever when cuts alone exceeded the keyframe cap."""
    samples, cuts = [], []
    for k in range(20):
        samples += shot(0.8 if k % 2 else 0.25, 1, start=float(k))
        cuts.append(float(k))
    assert ar.plan_camera(samples, cuts[1:], CROP, "x", 20) is None


def test_keyframes_never_exceed_the_cap():
    samples, cuts = [], []
    for k in range(ar.MAX_CUTS + 1):
        samples += shot(0.85 if k % 2 else 0.2, 2, start=2.0 * k)
        cuts.append(2.0 * k)
    kf = ar.plan_camera(samples, cuts[1:], CROP, "x", 2.0 * (ar.MAX_CUTS + 1))
    assert kf is None or len(kf) <= ar.MAX_KEYFRAMES + 2 * ar.MAX_CUTS


# --------------------------------------------------------------------------- #
# Gates: keep the centred crop unless one clear, steady subject exists
# --------------------------------------------------------------------------- #
def test_group_shots_are_left_centred():
    group = [(i / FPS, [(0.3, 0.4, 0.02), (0.7, 0.4, 0.021)]) for i in range(24)]
    assert ar.plan_camera(group, [], CROP, "x", 6) is None


def test_wide_shots_with_only_small_faces_are_left_centred():
    assert ar.plan_camera(shot(0.85, 6, area=0.006), [], CROP, "x", 6) is None


def test_a_subject_that_is_rarely_visible_is_left_centred():
    samples = shot(0.85, 1) + [(1 + i / FPS, []) for i in range(20)]
    assert ar.plan_camera(samples, [], CROP, "x", 6) is None


def test_an_unstable_track_that_keeps_jumping_is_left_centred():
    samples = [(i / FPS, [(0.2 if (i // 4) % 2 == 0 else 0.8, 0.4, 0.03)]) for i in range(120)]
    assert ar.plan_camera(samples, [], CROP, "x", 30) is None


def test_a_steady_walk_is_followed_but_hopping_between_faces_is_not():
    walk = [(i / FPS, [(0.25 + 0.5 * i / 120, 0.4, 0.03)]) for i in range(121)]                 # 0.25 -> 0.75 over 30 s
    assert ar.plan_camera(walk, [], CROP, "x", 30) is not None
    hops = [(i / FPS, [(0.3 if (i // 12) % 2 == 0 else 0.55, 0.4, 0.03)]) for i in range(121)]  # back and forth
    assert ar.plan_camera(hops, [], CROP, "x", 30) is None


def test_a_good_shot_is_followed_even_when_another_shot_is_not():
    """Single speaker for 4 s, then a two-person group shot: follow the first, centre the second."""
    group = [(4 + i / FPS, [(0.3, 0.4, 0.02), (0.7, 0.4, 0.021)]) for i in range(16)]
    kf = ar.plan_camera(shot(0.85, 4) + group, [4.0], CROP, "x", 8)
    assert kf is not None
    assert positions(kf)[0] > 80 and positions(kf)[-1] == pytest.approx(50.0, abs=1.0)


def test_portrait_source_pans_vertically():
    kf = ar.plan_camera([(i / FPS, [(0.5, 0.8, 0.03)]) for i in range(24)], [], 0.5, "y", 6)
    assert kf is not None and all(k["pos_x"] == 50.0 and k["pos_y"] > 80 for k in kf)


# --------------------------------------------------------------------------- #
# Geometry + real video
# --------------------------------------------------------------------------- #
def test_crop_fractions():
    cw, ch = ar.crop_fractions(1920, 1080, 9 / 16)
    assert cw == pytest.approx(0.3164, abs=1e-3) and ch == 1.0
    assert ar.crop_fractions(1080, 1920, 9 / 16) == (1.0, 1.0)
    cw, ch = ar.crop_fractions(1080, 1920, 1.0)
    assert cw == 1.0 and ch == pytest.approx(0.5625)


def test_probe_size(sample_video):
    assert ar.probe_size(sample_video) == (1280, 720)
    assert ar.probe_size(sample_video.with_name("missing.mp4")) is None


@pytest.fixture(scope="module")
def two_shot_video(tmp_path_factory):
    """4 s video: red for 2 s, then blue - one hard cut at 2.0 s, no faces."""
    out = tmp_path_factory.mktemp("cuts") / "cut.mp4"
    graph = "color=red:s=640x360:d=2:r=25[a];color=blue:s=640x360:d=2:r=25[b];[a][b]concat=n=2:v=1:a=0,format=yuv420p"
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-filter_complex", graph, "-c:v", "libx264", str(out)], check=True)
    return out


def test_detects_the_shot_cut_in_real_video(two_shot_video):
    pytest.importorskip("cv2")
    found = ar.detect_faces(two_shot_video, 0.0, 4.0, (640, 360))
    assert found is not None
    samples, cuts = found
    assert len(cuts) == 1 and cuts[0] == pytest.approx(2.0, abs=0.15)
    assert len(samples) >= 12 and all(faces == [] for _, faces in samples)


def test_no_faces_means_no_reframe(two_shot_video):
    pytest.importorskip("cv2")
    assert ar.auto_reframe_keyframes(two_shot_video, 0.0, 4.0, 9 / 16, (640, 360)) is None


def test_missing_model_or_opencv_degrades_to_none(monkeypatch, two_shot_video):
    monkeypatch.setattr(ar, "MODEL_PATH", two_shot_video.with_name("nope.onnx"))
    assert ar.auto_reframe_keyframes(two_shot_video, 0.0, 4.0, 9 / 16, (640, 360)) is None


def test_source_already_the_right_shape_is_skipped_without_decoding(monkeypatch, two_shot_video):
    monkeypatch.setattr(ar, "detect_faces", lambda *a, **k: pytest.fail("should not analyse"))
    assert ar.auto_reframe_keyframes(two_shot_video, 0.0, 4.0, 640 / 360, (640, 360)) is None
