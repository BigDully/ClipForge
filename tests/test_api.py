"""HTTP-level behaviour: security gates, job lifecycle, SSE termination."""

import json
import time

import pytest

from app import jobs
from app.models import GenerateRequest


def _job(url="https://example.com/video"):
    return jobs.create_job(GenerateRequest(video_url=url))


def test_health_reports_ffmpeg(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert isinstance(body["ffmpeg"], bool)


# --------------------------------------------------------------------------- #
# Security
# --------------------------------------------------------------------------- #
def test_foreign_host_header_is_rejected(client):
    """DNS-rebinding defence: a page on evil.example resolving to 127.0.0.1."""
    assert client.get("/health", headers={"host": "evil.example"}).status_code == 400


def test_cors_allows_localhost_dev_server_but_not_other_sites(client):
    def preflight(origin):
        return client.options(
            "/api/generate",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )

    assert preflight("http://localhost:5173").headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert preflight("http://127.0.0.1:8000").headers.get("access-control-allow-origin") == "http://127.0.0.1:8000"
    assert "access-control-allow-origin" not in preflight("https://evil.example").headers
    assert "access-control-allow-origin" not in preflight("http://localhost.evil.example").headers


@pytest.mark.parametrize(
    "bad", ["ytsearch:cats", "file:///C:/Windows/win.ini", r"C:\videos\a.mp4", "javascript:alert(1)", "http://"]
)
def test_generate_rejects_non_http_sources(client, bad):
    r = client.post("/api/generate", json={"video_url": bad})
    assert r.status_code == 422
    assert "http" in r.text.lower()


def test_generate_requires_a_source(client):
    assert client.post("/api/generate", json={}).status_code == 422


def test_prefetch_rejects_non_http_sources(client):
    assert client.post("/api/prefetch", json={"video_url": "ytsearch:cats"}).status_code == 400


def test_source_max_height_is_bounded(client):
    r = client.post("/api/generate", json={"video_url": "https://example.com/v", "source_max_height": 50})
    assert r.status_code == 422


# --------------------------------------------------------------------------- #
# Job lifecycle
# --------------------------------------------------------------------------- #
def test_cancelled_job_never_resurrects():
    job = _job()
    job.set_stage("rendering", 0.5, "working")
    job.cancel()
    job.set_stage("rendering", 0.9, "still going")  # a late update from the worker thread
    job.add_clip({"index": 0})
    job.finish([{"index": 0}])
    snap = job.snapshot()
    assert snap["status"] == "cancelled"
    assert snap["clips"] == []
    assert job.is_terminal


def test_sse_stream_ends_when_a_job_is_cancelled(client):
    job = _job()
    job.set_stage("transcribing", 0.4, "working")
    job.cancel()
    with client.stream("GET", f"/api/progress/{job.id}") as r:
        events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
    assert events and events[-1]["status"] == "cancelled"


def test_cancel_endpoint(client):
    job = _job()
    assert client.post(f"/api/cancel/{job.id}").json() == {"status": "cancelled"}
    assert client.get(f"/api/result/{job.id}").json()["status"] == "cancelled"
    assert client.post("/api/cancel/nope").status_code == 404


def test_finished_jobs_are_pruned():
    for _ in range(jobs._KEEP_FINISHED_MAX + 15):
        j = _job()
        j.fail("boom")
    _job()  # creating a job triggers pruning
    finished = [j for j in jobs._JOBS.values() if j.finished_at is not None]
    assert len(finished) <= jobs._KEEP_FINISHED_MAX


def test_stale_finished_jobs_expire(monkeypatch):
    old = _job()
    old.fail("boom")
    old.finished_at = time.monotonic() - jobs._KEEP_FINISHED_SECONDS - 5
    _job()
    assert jobs.get_job(old.id) is None
