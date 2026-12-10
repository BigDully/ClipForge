"""Live mode: watch a Twitch or Kick stream and clip it automatically while it runs.

One :class:`LiveSession` per channel, three threads:

* **recorder** - streamlink (Twitch ads filtered out) piped into ffmpeg, which
  cuts the stream into short ``.ts`` segments without re-encoding. If the
  connection drops it reconnects; when the channel goes offline the session ends.
* **chat** - reads the public chat anonymously (Twitch IRC, Kick realtime) and
  keeps a timestamp per message. Chat exploding is the best signal that
  something clip-worthy just happened.
* **analyzer** - every few minutes, joins the new segments (plus a short lead-in
  for context) into one file, builds a per-second *hype* curve from chat rate and
  loudness, and runs the normal ClipForge pipeline on it (Whisper, selection
  pulled toward hype peaks, 9:16 reframe, captions, render). Each clip gets a
  TikTok description with hashtags (``app.describe``). Moments already clipped
  are never clipped twice.

Everything is in memory (sessions end with the server); clips land in the
normal Library like any other job.
"""

from __future__ import annotations

import csv
import json
import logging
import re
import shutil
import socket
import statistics
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from . import describe, facecam, history, jobs, pretranscribe, voices
from .ffmpeg_bin import ffmpeg_exe
from .models import GenerateRequest
from .paths import DOWNLOADS_DIR, ROOT_DIR

logger = logging.getLogger("ai_video_clipper.live")

LIVE_DIR = ROOT_DIR / "live"
SEGMENT_SECONDS = 10
LEAD_SECONDS = 45          # context kept before each new chunk (a moment may straddle chunks)
CHAT_DELAY = 5             # chat reacts ~5 s after what it reacts to
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform.startswith("win") else 0
_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
_HYPE_WORDS = re.compile(
    r"\b(kekw|lul|lmao|lmfao|omegalul|pog|poggers|pogchamp|w+|l+|ez|clip|clipit|mdr+|ptdr+|xd+|wtf|omg|"
    r"monkas|pepelaugh|sadge|hahaha+|ahaha+|jpp|pardon|gg|noway|holy)\b",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------- #
# Channel parsing + metadata
# --------------------------------------------------------------------------- #
def parse_channel(text: str, platform: Optional[str] = None) -> tuple[str, str]:
    """'twitch.tv/zerator', 'https://kick.com/xqc', 'kick:xqc' or 'zerator' -> (platform, slug)."""
    raw = (text or "").strip()
    m = re.search(r"(twitch\.tv|kick\.com)/([A-Za-z0-9_\-]+)", raw, re.IGNORECASE)
    if m:
        return ("kick" if "kick" in m.group(1).lower() else "twitch"), m.group(2).lower()
    m = re.match(r"^(twitch|kick)\s*[:/]\s*([A-Za-z0-9_\-]+)$", raw, re.IGNORECASE)
    if m:
        return m.group(1).lower(), m.group(2).lower()
    if re.match(r"^@?[A-Za-z0-9_\-]{2,40}$", raw):
        plat = (platform or "twitch").lower()
        if plat not in ("twitch", "kick"):
            raise ValueError("Platform must be Twitch or Kick.")
        return plat, raw.lstrip("@").lower()
    raise ValueError("Enter a Twitch or Kick channel name or link (e.g. twitch.tv/zerator or kick.com/xqc).")


def channel_url(platform: str, slug: str) -> str:
    return f"https://www.twitch.tv/{slug}" if platform == "twitch" else f"https://kick.com/{slug}"


def _kick_channel(slug: str) -> dict:
    import requests

    r = requests.get(f"https://kick.com/api/v2/channels/{slug}",
                     headers={"User-Agent": _UA, "Accept": "application/json"}, timeout=15)
    r.raise_for_status()
    return r.json()


def probe(platform: str, slug: str) -> dict:
    """Is the channel live, which qualities exist, title / category / display name."""
    from streamlink import Streamlink

    session = Streamlink()
    session.set_option("twitch-disable-ads", True)
    url = channel_url(platform, slug)
    info: dict = {"platform": platform, "slug": slug, "name": slug, "title": None, "category": None,
                  "streams": [], "live": False}
    try:
        plugin_name, plugin_cls, resolved = session.resolve_url(url)
        plugin = plugin_cls(session, resolved)
        streams = plugin.streams()
        info["streams"] = list(streams.keys())
        info["live"] = bool(streams)
        info["title"] = plugin.get_title()
        info["category"] = plugin.get_category()
        info["name"] = plugin.get_author() or slug
    except Exception as exc:  # noqa: BLE001
        logger.info("probe %s failed: %s", url, exc)
    if platform == "kick":
        try:
            ch = _kick_channel(slug)
            info["kick_id"] = ch.get("id")
            info["chatroom_id"] = (ch.get("chatroom") or {}).get("id") or ch.get("chatroom_id")
            info["name"] = (ch.get("user") or {}).get("username") or info["name"]
            ls = ch.get("livestream") or {}
            info["title"] = info["title"] or ls.get("session_title")
            cats = ls.get("categories") or []
            if cats and not info["category"]:
                info["category"] = cats[0].get("name")
        except Exception as exc:  # noqa: BLE001
            logger.info("kick channel lookup failed: %s", exc)
    return info


def pick_quality(names: List[str], max_height: int, prefer_portrait: bool) -> str:
    """Best stream name not taller than ``max_height`` (a vertical feed first when asked)."""
    def height(n: str) -> int:
        m = re.match(r"(\d+)p", n)
        return int(m.group(1)) if m else 0

    portrait = sorted((n for n in names if n.endswith("_portrait")), key=height, reverse=True)
    if prefer_portrait and portrait:
        return portrait[0]
    land = [n for n in names if re.match(r"^\d+p", n) and not n.endswith("_portrait")]
    ok = sorted((n for n in land if height(n) <= max_height), key=lambda n: (height(n), "60" in n), reverse=True)
    if ok:
        return ok[0]
    return "best"


# --------------------------------------------------------------------------- #
# Session
# --------------------------------------------------------------------------- #
@dataclass
class _Segment:
    path: Path
    duration: float
    wall_start: float
    wall_end: float


@dataclass
class LiveSettings:
    interval_min: float = 5.0        # analyse every N minutes
    max_clips: int = 2               # at most this many clips per analysed chunk
    min_score: float = 55.0          # only clips at least this good are rendered
    prefer_portrait: bool = True     # use the streamer's own vertical feed when there is one
    stream_layout: bool = True       # webcam on top + gameplay below when a facecam is found
    streamer_voice_only: bool = True  # captions from the streamer's voice only (not the game's)
    max_height: int = 1080
    generate: dict = field(default_factory=dict)  # GenerateRequest fields (captions, format...)


class LiveSession:
    def __init__(self, platform: str, slug: str, settings: LiveSettings) -> None:
        self.id = uuid.uuid4().hex
        self.platform = platform
        self.slug = slug
        self.settings = settings
        self.info: dict = {}
        self.status = "starting"        # starting | recording | reconnecting | ended | stopped | error
        self.message = "Checking the channel…"
        self.started_at = time.time()
        self.dir = LIVE_DIR / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.segments: List[_Segment] = []
        self.chat: deque = deque(maxlen=200_000)  # (wall time, weight)
        self.chat_connected = False
        self.clips: List[dict] = []
        self.clipped: List[tuple] = []  # wall-time ranges already clipped
        self.cursor: Optional[float] = None  # wall time analysed up to
        self.chunks_done = 0
        self.current_job: Optional[str] = None
        self.analysis_message = ""
        self.next_analysis_at: Optional[float] = None
        self.quality = ""
        self.facecam: Optional[List[float]] = None
        self.total_recorded = 0.0
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._procs: List[subprocess.Popen] = []
        self._ended = threading.Event()

    # -- public ---------------------------------------------------------------
    def start(self) -> None:
        threading.Thread(target=self._run, name=f"live-{self.slug}", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        self._kill_procs()
        if self.status not in ("ended", "error"):
            self.status = "stopped"
            self.message = "Stopped. Clipping what was recorded since the last check…"

    def snapshot(self) -> dict:
        now = time.time()
        with self._lock:
            recorded = self.total_recorded
            chat_recent = sum(1 for t, _ in self.chat if t > now - 60)
            spark = self._spark(now)
            clips = list(self.clips)
        job = jobs.get_job(self.current_job) if self.current_job else None
        job_snap = job.snapshot() if job else None
        return {
            "id": self.id,
            "platform": self.platform,
            "slug": self.slug,
            "name": self.info.get("name") or self.slug,
            "title": self.info.get("title"),
            "category": self.info.get("category"),
            "url": channel_url(self.platform, self.slug),
            "status": self.status,
            "message": self.message,
            "quality": self.quality,
            "facecam": self.facecam,
            "started_at": self.started_at,
            "elapsed": now - self.started_at,
            "recorded_seconds": round(recorded, 1),
            "chat_connected": self.chat_connected,
            "chat_per_min": chat_recent,
            "hype_spark": spark,
            "chunks_done": self.chunks_done,
            "next_analysis_in": max(0, round(self.next_analysis_at - now)) if self.next_analysis_at else None,
            "analysis_message": self.analysis_message,
            "job": {"stage": job_snap["stage"], "progress": job_snap["progress"], "message": job_snap["message"]} if job_snap and job_snap["status"] not in jobs.TERMINAL_STATUSES else None,
            "clips": clips,
            "settings": {
                "interval_min": self.settings.interval_min,
                "max_clips": self.settings.max_clips,
                "min_score": self.settings.min_score,
            },
        }

    # -- orchestration --------------------------------------------------------
    def _run(self) -> None:
        try:
            self.info = probe(self.platform, self.slug)
            if not self.info.get("live"):
                self.status = "error"
                self.message = f"{self.slug} is not live on {self.platform.title()} right now."
                return
            self.quality = pick_quality(self.info["streams"], self.settings.max_height, self.settings.prefer_portrait)
            threading.Thread(target=self._chat_loop, name=f"chat-{self.slug}", daemon=True).start()
            analyzer = threading.Thread(target=self._analyze_loop, name=f"analyze-{self.slug}", daemon=True)
            analyzer.start()
            self._record_loop()
            self._ended.set()
            analyzer.join()
        except Exception as exc:  # noqa: BLE001 - never let a thread die silently
            logger.exception("[live %s] crashed", self.slug)
            self.status = "error"
            self.message = f"Unexpected error: {exc}"
        finally:
            self._kill_procs()
            self._cleanup_segments(keep_after=float("inf"))
            voices.drop_profile(self.id)

    # -- recorder -------------------------------------------------------------
    def _record_loop(self) -> None:
        part = 0
        offline_checks = 0
        while not self._stop.is_set():
            part += 1
            self.status = "recording"
            self.message = f"Recording {self.quality}…"
            seg_list = self.dir / f"list_{part}.csv"
            start_num = len(self.segments) + 1000 * part
            streamlink = [
                sys.executable, "-m", "streamlink", "--stdout", "--loglevel", "error",
                "--twitch-disable-ads", "--stream-segment-threads", "2",
                "--hls-live-edge", "3",
                channel_url(self.platform, self.slug), f"{self.quality},best",
            ]
            ffmpeg = [
                ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-fflags", "+genpts",
                "-i", "pipe:0", "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy",
                "-f", "segment", "-segment_time", str(SEGMENT_SECONDS), "-segment_format", "mpegts",
                "-reset_timestamps", "1", "-segment_start_number", str(start_num),
                "-segment_list", str(seg_list), "-segment_list_type", "csv",
                str(self.dir / "seg_%07d.ts"),
            ]
            sl = subprocess.Popen(streamlink, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  stdin=subprocess.DEVNULL, creationflags=_NO_WINDOW)
            ff = subprocess.Popen(ffmpeg, stdin=sl.stdout, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
            sl.stdout.close()
            self._procs = [sl, ff]
            seen = 0
            got_any = False
            while ff.poll() is None and not self._stop.is_set():
                seen, new = self._read_segment_list(seg_list, seen)
                got_any = got_any or new
                time.sleep(1.0)
            self._read_segment_list(seg_list, seen)
            self._kill_procs()
            if self._stop.is_set():
                break
            # Stream dropped: still live? Reconnect; offline twice in a row: the live ended.
            self.status = "reconnecting"
            self.message = "Connection lost, reconnecting…"
            time.sleep(5)
            info = probe(self.platform, self.slug)
            if info.get("live"):
                offline_checks = 0
                self.info.update({k: v for k, v in info.items() if v})
                continue
            offline_checks += 1
            if offline_checks >= 2 or not got_any:
                self.status = "ended"
                self.message = "The live has ended. Clipping the last part…"
                break
            time.sleep(20)

    def _read_segment_list(self, seg_list: Path, seen: int) -> tuple[int, bool]:
        if not seg_list.exists():
            return seen, False
        try:
            rows = list(csv.reader(seg_list.read_text(encoding="utf-8", errors="replace").splitlines()))
        except OSError:
            return seen, False
        now = time.time()
        new = False
        for row in rows[seen:]:
            if len(row) < 3:
                continue
            path = self.dir / row[0]
            try:
                dur = max(0.0, float(row[2]) - float(row[1]))
            except ValueError:
                continue
            if dur <= 0.2 or not path.exists():
                continue
            with self._lock:
                self.segments.append(_Segment(path, dur, now - dur, now))
                self.total_recorded += dur
            new = True
        return len(rows), new

    def _kill_procs(self) -> None:
        for p in self._procs:
            try:
                if p.poll() is None:
                    p.kill()
            except OSError:
                pass
        self._procs = []

    # -- chat -----------------------------------------------------------------
    def _chat_loop(self) -> None:
        while not self._stop.is_set() and not self._ended.is_set():
            try:
                if self.platform == "twitch":
                    self._twitch_chat()
                else:
                    self._kick_chat()
            except Exception as exc:  # noqa: BLE001 - chat is a bonus signal; retry quietly
                logger.info("[live %s] chat error: %s", self.slug, exc)
            self.chat_connected = False
            if self._stop.wait(10):
                break

    def _add_msg(self, text: str) -> None:
        weight = 1.0
        if _HYPE_WORDS.search(text or ""):
            weight += 0.6
        letters = [c for c in text if c.isalpha()]
        if len(letters) >= 4 and sum(c.isupper() for c in letters) / len(letters) > 0.7:
            weight += 0.4
        with self._lock:
            self.chat.append((time.time(), weight))

    def _twitch_chat(self) -> None:
        s = socket.create_connection(("irc.chat.twitch.tv", 6667), timeout=15)
        try:
            s.sendall(f"NICK justinfan{uuid.uuid4().int % 90000 + 10000}\r\nJOIN #{self.slug}\r\n".encode())
            s.settimeout(2)
            self.chat_connected = True
            buf = b""
            last = time.time()
            while not self._stop.is_set() and not self._ended.is_set():
                try:
                    data = s.recv(65536)
                except socket.timeout:
                    if time.time() - last > 330:
                        raise ConnectionError("chat silent for too long")
                    continue
                if not data:
                    raise ConnectionError("chat closed")
                last = time.time()
                buf += data
                *lines, buf = buf.split(b"\r\n")
                for line in lines:
                    if line.startswith(b"PING"):
                        s.sendall(b"PONG :tmi.twitch.tv\r\n")
                    elif b" PRIVMSG #" in line:
                        text = line.split(b" :", 1)[-1].decode("utf-8", "replace")
                        self._add_msg(text)
        finally:
            s.close()

    def _kick_chat(self) -> None:
        import requests
        from websockets.sync.client import connect

        chan_id = self.info.get("kick_id")
        room = self.info.get("chatroom_id")
        if not chan_id or not room:
            ch = _kick_channel(self.slug)
            chan_id, room = ch.get("id"), (ch.get("chatroom") or {}).get("id")
        headers = {"User-Agent": _UA, "Accept": "application/json, text/plain, */*",
                   "Origin": "https://kick.com", "Referer": "https://kick.com/"}
        client = str(uuid.uuid4())
        conn = requests.post(
            f"https://web.kick.com/api/v1/realtime/channels/{chan_id}/chat/connection",
            json={"client": {"id": client, "type": "web"},
                  "capabilities": {"accepted_providers": [{"provider": "centrifugo"}]}},
            headers=headers, timeout=15).json()
        url = next(c["credentials"]["url"] for c in conn["data"]["connections"] if c["provider"] == "centrifugo")
        token = requests.post("https://web.kick.com/api/v1/realtime/auth/connection",
                              json={"client_id": client}, headers=headers, timeout=15).json()["data"]["token"]
        with connect(url, open_timeout=15, additional_headers={"Origin": "https://kick.com", "User-Agent": _UA}) as ws:
            ws.send(json.dumps({"id": 1, "connect": {"token": token, "name": "js"}}))
            ws.send(json.dumps({"id": 2, "subscribe": {"channel": f"chatrooms.{room}.v2"}}))
            self.chat_connected = True
            opened = time.time()
            while not self._stop.is_set() and not self._ended.is_set():
                if time.time() - opened > 2400:  # token lasts ~45 min: reconnect with a fresh one
                    return
                try:
                    msg = ws.recv(timeout=2)
                except TimeoutError:
                    continue
                for line in str(msg).split("\n"):
                    if not line.strip():
                        continue
                    frame = json.loads(line)
                    if frame == {}:
                        ws.send("{}")  # centrifugo ping -> pong
                        continue
                    pub = (frame.get("push") or {}).get("pub")
                    if not pub:
                        continue
                    ev = pub.get("data")
                    ev = json.loads(ev) if isinstance(ev, str) else ev
                    if not isinstance(ev, dict) or "ChatMessage" not in str(ev.get("event")):
                        continue
                    payload = ev.get("data")
                    payload = json.loads(payload) if isinstance(payload, str) else (payload or {})
                    self._add_msg(str(payload.get("content") or ""))

    # -- hype -----------------------------------------------------------------
    def _chat_rate(self, t0: float, seconds: int) -> List[float]:
        counts = [0.0] * max(0, seconds)
        with self._lock:
            msgs = [(t, w) for t, w in self.chat if t0 <= t < t0 + seconds]
        for t, w in msgs:
            counts[int(t - t0)] += w
        return counts

    def _spark(self, now: float) -> List[float]:
        """Chat activity over the last 10 minutes in 10-s buckets (for the UI)."""
        t0 = now - 600
        buckets = [0.0] * 60
        for t, w in self.chat:
            if t >= t0:
                buckets[min(59, int((t - t0) / 10))] += w
        return buckets

    def _hype_curve(self, chunk: Path, wall0: float, duration: float) -> List[float]:
        n = int(duration) + 1
        # Chat: messages per second, shifted back by the reaction delay, smoothed,
        # relative to this stream's normal pace (a 50 msg/s chat and a 1 msg/s chat
        # both "explode" relative to themselves).
        rate = self._chat_rate(wall0 + CHAT_DELAY, n)
        smooth = [sum(rate[max(0, k - 3): k + 4]) / 7.0 for k in range(n)]
        with self._lock:
            hist_t0 = time.time() - 1800
            hist = [(t, w) for t, w in self.chat if t >= hist_t0]
        if hist:
            span = max(60.0, time.time() - max(hist_t0, self.started_at))
            per_sec = [0.0] * int(span + 1)
            base_t = time.time() - span
            for t, w in hist:
                k = int(t - base_t)
                if 0 <= k < len(per_sec):
                    per_sec[k] += w
            sm = [sum(per_sec[max(0, k - 3): k + 4]) / 7.0 for k in range(len(per_sec))]
            baseline = max(0.08, statistics.median(sm))
        else:
            baseline = 1.0
        chat_h = [min(1.0, max(0.0, (v / baseline - 1.3) / 2.7)) for v in smooth]
        chat_total = sum(rate)

        audio_h = _loudness_curve(chunk, n)
        if chat_total >= 25:
            return [round(0.65 * c + 0.35 * a, 3) for c, a in zip(chat_h, audio_h)]
        return [round(a, 3) for a in audio_h]

    # -- analyzer -------------------------------------------------------------
    def _analyze_loop(self) -> None:
        interval = max(60.0, self.settings.interval_min * 60.0)
        self.next_analysis_at = time.time() + interval
        while True:
            finished = self._ended.is_set() or self._stop.is_set()
            if not finished:
                if time.time() < self.next_analysis_at:
                    time.sleep(1.0)
                    continue
            with self._lock:
                fresh = [s for s in self.segments if self.cursor is None or s.wall_end > self.cursor]
            fresh_secs = sum(s.duration for s in fresh)
            if fresh_secs >= (20 if finished else interval * 0.5):
                try:
                    self._analyze_chunk()
                except Exception as exc:  # noqa: BLE001
                    logger.exception("[live %s] chunk analysis failed", self.slug)
                    self.analysis_message = f"Last check failed: {exc}"
            if finished:
                break
            self.next_analysis_at = time.time() + interval
        if self.status == "stopped":
            self.message = "Stopped."
        elif self.status == "ended":
            self.message = "The live has ended."
        self.next_analysis_at = None

    def _analyze_chunk(self) -> None:
        with self._lock:
            if self.cursor is None:
                chunk_segs = list(self.segments)
            else:
                chunk_segs = [s for s in self.segments if s.wall_end > self.cursor - LEAD_SECONDS]
        chunk_segs = [s for s in chunk_segs if s.path.exists()]
        if not chunk_segs:
            return
        new_cursor = chunk_segs[-1].wall_end
        wall0 = chunk_segs[0].wall_start
        # Lay segments end to end in chunk time (their wall times are approximate).
        offsets, acc = [], 0.0
        for s in chunk_segs:
            offsets.append(acc)
            acc += s.duration
        duration = acc

        source_id = uuid.uuid4().hex
        out = DOWNLOADS_DIR / f"{source_id}.mp4"
        listing = self.dir / f"concat_{source_id}.txt"
        listing.write_text("".join(f"file '{s.path.as_posix()}'\n" for s in chunk_segs), encoding="utf-8")
        self.analysis_message = "Preparing the latest minutes…"
        proc = subprocess.run(
            [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
             "-i", str(listing), "-c", "copy", "-bsf:a", "aac_adtstoasc", "-movflags", "+faststart", str(out)],
            capture_output=True, text=True, creationflags=_NO_WINDOW, stdin=subprocess.DEVNULL,
        )
        listing.unlink(missing_ok=True)
        if proc.returncode != 0 or not out.exists():
            raise RuntimeError((proc.stderr or "ffmpeg concat failed").strip()[-300:])

        hype = self._hype_curve(out, wall0, duration)
        cam = None
        if self.settings.stream_layout and (self.settings.generate or {}).get("aspect_ratio", "9:16") == "9:16":
            self.analysis_message = "Looking for the webcam…"
            try:
                cam = facecam.find_facecam(out, duration)
            except Exception:  # noqa: BLE001 - layout is a bonus; a plain crop still works
                logger.warning("[live %s] facecam detection failed", self.slug, exc_info=True)
        self.facecam = cam
        # Map moments already clipped (wall time) into this chunk's timeline.
        avoid = []
        for a, b in self.clipped:
            if b > wall0 and a < wall0 + duration:
                avoid.append([max(0.0, a - wall0), min(duration, b - wall0)])

        label_time = time.strftime("%H:%M", time.localtime(wall0))
        name = self.info.get("name") or self.slug
        gen = dict(self.settings.generate or {})
        for k in ("video_url", "upload_id", "download_id", "hype", "avoid_ranges", "min_score", "num_clips",
                  "stream_layout", "voice_profile"):
            gen.pop(k, None)
        req = GenerateRequest(
            **gen,
            stream_layout=cam,
            voice_profile=self.id if self.settings.streamer_voice_only else None,
            upload_id=source_id,
            upload_name=f"LIVE {self.platform.title()} · {name} · {label_time}",
            num_clips=self.settings.max_clips,
            hype=hype,
            avoid_ranges=avoid,
            min_score=self.settings.min_score,
        )
        job = jobs.create_job(req)
        self.current_job = job.id
        self.analysis_message = "Finding the best moments…"
        jobs._run_pipeline(job)  # runs here: this thread exists for exactly that
        self.current_job = None
        self.chunks_done += 1
        self.cursor = new_cursor
        snap = job.snapshot()
        if snap["status"] == "error":
            self.analysis_message = f"Last check: {snap.get('error') or 'failed'}"
            out.unlink(missing_ok=True)
        else:
            made = snap.get("clips") or []
            if not made:
                self.analysis_message = f"Checked {label_time}: no moment strong enough, nothing clipped."
                out.unlink(missing_ok=True)
            else:
                self.analysis_message = f"Checked {label_time}: {len(made)} new clip(s)."
            transcript = pretranscribe.cached(source_id, req.language) or pretranscribe.cached(source_id, None) or {}
            for clip in made:
                start, end = float(clip["start"]), float(clip["end"])
                text = clip.get("text") or ""  # the caption words: the streamer's own, when filtered
                desc = describe.describe_clip(
                    streamer=name, platform=self.platform, category=self.info.get("category"),
                    stream_title=self.info.get("title"), language=clip.get("language") or transcript.get("language"),
                    title=clip.get("title") or "", text=text, reason=clip.get("reason") or "",
                )
                entry = {**clip, "clip_id": snap.get("clip_id"), "description": desc,
                         "wall_start": wall0 + start, "made_at": time.time()}
                with self._lock:
                    self.clips.insert(0, entry)
                    self.clipped.append((wall0 + start - 2, wall0 + end + 2))
                try:
                    txt = Path("clips") / snap["clip_id"] / f"{clip['index']}.txt"
                    (ROOT_DIR / txt).write_text(desc, encoding="utf-8")
                    history.update_clip(snap["clip_id"], clip["index"], description=desc)
                except Exception:  # noqa: BLE001
                    logger.warning("could not save description", exc_info=True)
        self._cleanup_segments(keep_after=new_cursor - LEAD_SECONDS - 5)

    def _cleanup_segments(self, keep_after: float) -> None:
        with self._lock:
            old = [s for s in self.segments if s.wall_end < keep_after]
            self.segments = [s for s in self.segments if s.wall_end >= keep_after]
        for s in old:
            try:
                s.path.unlink(missing_ok=True)
            except OSError:
                pass
        if keep_after == float("inf"):
            shutil.rmtree(self.dir, ignore_errors=True)


def _loudness_curve(path: Path, n: int) -> List[float]:
    """Per-second loudness relative to the chunk's median, 0..1 (shouting, explosions, music drops)."""
    import numpy as np

    proc = subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-i", str(path), "-vn", "-ac", "1",
         "-ar", "8000", "-f", "s16le", "pipe:1"],
        capture_output=True, creationflags=_NO_WINDOW, stdin=subprocess.DEVNULL,
    )
    pcm = np.frombuffer(proc.stdout or b"", dtype=np.int16).astype(np.float32)
    if pcm.size < 8000:
        return [0.0] * n
    secs = pcm.size // 8000
    frames = pcm[: secs * 8000].reshape(secs, 8000)
    rms = np.sqrt(np.mean(frames ** 2, axis=1)) + 1.0
    db = 20 * np.log10(rms)
    med = float(np.median(db))
    curve = np.clip((db - med - 3.0) / 10.0, 0.0, 1.0)
    out = [round(float(v), 3) for v in curve[:n]]
    return out + [0.0] * (n - len(out))


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
_SESSIONS: Dict[str, LiveSession] = {}
_REG_LOCK = threading.Lock()


def start_session(channel: str, platform: Optional[str], settings: LiveSettings) -> LiveSession:
    plat, slug = parse_channel(channel, platform)
    with _REG_LOCK:
        for s in _SESSIONS.values():
            if s.platform == plat and s.slug == slug and s.status in ("starting", "recording", "reconnecting"):
                return s
        session = LiveSession(plat, slug, settings)
        _SESSIONS[session.id] = session
    session.start()
    return session


def get_session(session_id: str) -> Optional[LiveSession]:
    with _REG_LOCK:
        return _SESSIONS.get(session_id)


def list_sessions() -> List[dict]:
    with _REG_LOCK:
        sessions = list(_SESSIONS.values())
    return [s.snapshot() for s in sorted(sessions, key=lambda s: -s.started_at)]


def remove_session(session_id: str) -> bool:
    with _REG_LOCK:
        s = _SESSIONS.get(session_id)
        if not s or s.status in ("starting", "recording", "reconnecting"):
            return False
        del _SESSIONS[session_id]
        return True


def cleanup_orphans() -> None:
    """Delete recording folders left by a previous run (sessions live in memory only)."""
    if not LIVE_DIR.is_dir():
        return
    with _REG_LOCK:
        active = set(_SESSIONS)
    for d in LIVE_DIR.iterdir():
        if d.is_dir() and d.name not in active and re.fullmatch(r"[0-9a-f]{32}", d.name):
            shutil.rmtree(d, ignore_errors=True)


def stop_all() -> None:
    with _REG_LOCK:
        sessions = list(_SESSIONS.values())
    for s in sessions:
        s.stop()
