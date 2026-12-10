# ClipForge 1.4.0

Generation release: create original videos from a prompt, locally.

## Photo to video
- **Start any scene from a photo** (AI Video and Mini-series): animate a character or bring a
  person to life. The photo is the scene's first frame, cropped to the vertical frame around a
  focus point you pick; the prompt describes what happens next. A one-line acknowledgement that
  the photos are yours (or the people agreed) is required before generating.

## Viral mini-series
- **New: Mini-series tab** - from one premise to a numbered TikTok series. A local language model
  (Ollama) writes the script with a hook per episode and a cliffhanger at the end of each one; every
  scene is editable. A shared "look & characters" text keeps the cast recognisable, episodes can
  continue from the last frame of the previous one, and each is stamped "PARTIE n/N". Episodes are
  generated in order (a failed one never stops the series) and posted to TikTok with a numbered
  caption pattern, labelled AI-generated.
- TikTok bulk posting accepts one caption per clip (`captions`).

## AI video generator
- **New: AI Video tab** - text-to-video running on your own GPU: no account, no online service,
  no third-party content filter (and none added by ClipForge).
- **LTX-2.3 (22B) is the default model**: native 1080p (1088x1920), scenes up to **10 s**, the
  model's own **sound**, and far more coherent motion than the first 5B model, which stays as a
  lighter fallback. Prompts have no practical length limit (20,000 characters).
- Multi-scene videos (up to 8 scenes) with optional "same look" continuity (each scene starts from
  the last frame of the previous one), Draft / Standard presets, optional music mixed under the
  model's sound, exported at 1080x1920.
- **One-time, optional setup** from the tab itself, into `~/.clipforge-gen`, so the base app stays
  small and updates keep the downloads (PyTorch + libraries about 5 GB; LTX-2.3 about 96 GB).
- Runs in an isolated process: a GPU out-of-memory can't crash the app; progress, ETA, cancel.
- Results go to the Library and the TikTok bulk-post panel; posts are sent with TikTok's
  "AI-generated content" label.

---

# ClipForge 1.3.0

Sponsors and distribution release: never clip an ad, and post straight to TikTok.

## Skip sponsors
- **New: sponsor/promo detection** (`app/commercial.py`). Reads the transcript for the cues a real
  sponsor read has - a disclosure, a promo code, "link in the description", a discount, a
  self-promo plug - across English, French, Spanish, German, Portuguese and Italian, and the
  selector never cuts a clip that overlaps one. If a video turns out to be nothing but ads, no
  clip is made instead of clipping one anyway. On by default, with an off switch and a preview
  endpoint (`GET /api/commercial/{source_id}`).
- **Optional local LLM pass** (`CLIPFORGE_SPONSOR_LLM`, off/auto/a model name) via Ollama to catch
  subtler pitches the word cues miss; any failure falls back to the word cues alone.

## Post to TikTok
- **New: bulk-post to TikTok** straight from the Export screen or the Library - select clips,
  write one shared caption, post them all. Uses TikTok's official Content Posting API (Direct
  Post) via OAuth 2.0 + PKCE with a local loopback login (no browser extension, no password
  ever touches ClipForge).
- Requires your own free TikTok developer app (TikTok issues credentials per app, not per user) -
  see the README for the one-time setup. Posts privately until your app passes TikTok's review,
  which is a TikTok-side restriction on every new app.
- Each clip uploads independently, so one failing never stops the others; a live per-clip status
  is shown while posting.

---

# ClipForge 1.2.0

Speed and framing release. Measured with the real pipeline on an RTX 5090: **4-minute video 49.5 s -> 19.9 s, 18-minute video 222 s -> 58 s.**

## Faster
- **Batched GPU transcription** (faster-whisper `BatchedInferencePipeline`): 5x-8x faster, sentence-level segments kept, same accuracy. Falls back to standard mode automatically (e.g. GPU out of memory).
- **NVENC hardware encoding**, auto-detected with a test encode and tuned to match x264 CRF 18 in SSIM/PSNR; if a real render ever fails with it, that clip is redone on the CPU and NVENC is switched off for the session.
- **Clips render in parallel** (still delivered to the UI in order); a failing clip stops the queue immediately, cancelling stops running ffmpeg processes.
- **H.264 preferred at equal resolution** when downloading (about 5x cheaper to decode than AV1); a fixed crop now crops before scaling.

## Better output
- **Auto-reframe:** the crop follows the speaker's face with a damped virtual camera, cutting with shot changes. Conservative by design - group shots, crowds, split screens and unreliable tracking keep the centred crop. On/off switch in the settings screen.
- **Even volume:** the voice is brought to about -14 LUFS with a peak limiter (short-form platform standard). On/off switch in the settings screen.

## Robustness
- **`ClipForge.exe` is now a one-dir build** (`ClipForge.exe` + `_internal`): the earlier one-file build could show a "Failed to remove temporary directory" warning when closing after a GPU session.
- Node/Deno/Bun are passed to yt-dlp when installed (YouTube increasingly wants a JavaScript runtime).
- `packaging/run.ps1` now stops with a clear message when `pip` fails instead of marking the install as done.

---

# ClipForge 1.1.0

Selection, reliability and security release.

## Better clips
- **New clip selector.** Sliding-window candidates starting at every sentence (instead of one fixed tiling of the video), scored 0-100 on opening hook, pace, dead air, topic focus, vocabulary richness, concrete numbers, a finished ending and length fit, minus filler words and intro/outro/sponsor chatter. Picks are diversified so clips are not five takes on the same topic. Each clip now reports its `score` and `reason`, shown in the review and export screens.
- **Real titles.** Titles come from the most hook-like early sentence, with filler openers ("so um...") stripped, instead of the first seven words.
- **Fixed-length clips are exactly that length** (end-of-video stubs are no longer picked), and the start is chosen where the cut lands on a sentence end.
- **Sharper vertical crops.** Sources download at up to 1440p by default (was 1080p); pick 720p-4K in Settings -> Video quality or with `CLIPFORGE_MAX_HEIGHT`. Downloads retry on flaky connections and fetch fragments in parallel.
- **Higher render quality:** x264 CRF 18 / `fast`, AAC 192 k (configurable).

## Fixes
- **Cancelling a job now really cancels.** Previously a late progress update flipped a cancelled job back to "running" and the progress stream never ended. Cancel now also aborts an in-flight download and kills the running ffmpeg.
- Progress streams stop when the browser tab closes; finished jobs are pruned from memory.
- ffmpeg is located automatically (`CLIPFORGE_FFMPEG`, `./ffmpeg/`, `PATH`, or the `imageio-ffmpeg` binary) - a plain `pip install` no longer needs a system ffmpeg.
- Validation errors (e.g. a bad link) show a readable message instead of `[object Object]`.

## Security
- CORS restricted to localhost (the old `*` let any website in your browser call this local API), foreign `Host` headers rejected (DNS rebinding), and only `http(s)` links accepted as sources.

## Project
- 87 automated tests as of 1.2.0, including full renders through real ffmpeg; GitHub Actions CI.
- `ClipForge.bat` now runs from the local folder instead of downloading application code from GitHub on every start.
- Removed third-party branding, personal social links and bundled commercial music tracks; README rewritten.

---

# Previous release: 1.0.0 (Beta)

**Release date:** 2026-07-15
**Build:** 1
**Platform:** Windows 10/11 (64-bit)
**Distribution:** `.exe` installer (Inno Setup) — a portable ZIP build remains available for advanced users
**Price:** Free
**Stage:** Public Beta

> This is an early beta. The core pipeline (download/upload → transcribe → auto-clip → caption → render) is stable and has been tested end-to-end, but you will find rough edges. Please report anything that breaks.

---

## What's new in this build

- **Fixed — cinematic effects combining in export.** Verified end-to-end (frontend payload, backend render, and a full real render through the actual API) that enabling multiple effects together (e.g. Bottom Fade + Glow) sends and renders all of them — none get dropped when another is toggled on.
- **Reworked — Bottom Fade effect.** Replaced the linear opacity ramp with an eased (smoothstep) curve, applied identically in both the live preview and the final render. The result is a soft, photographic falloff with no visible seam or "black bar" edge.
- **Redesigned editor layout.** CapCut-inspired 3-panel workspace: style/transcript tools on the left, canvas in the center, export & settings on the right, timeline along the bottom.
- **New — Corner style option.** Square-format clips can now use sharp or rounded corners.
- **New — dark + lime visual theme**, applied across the whole app (landing page, sidebar, and editor).
- **New — Windows installer.** Start Menu and Desktop shortcuts, a clean per-user install (no admin required), and a proper uninstaller. Launching no longer shows a visible console window.
- **New — "Stop ClipForge" shortcut**, since closing the browser tab alone doesn't quit the background server (see Known Limitations).
- GPU/CPU compute device selection (unchanged from earlier internal builds, confirmed working in this release).

## Installation

1. Download `ClipForge-Setup-v1.0.0-beta.exe`.
2. Run it — no admin rights needed, it installs to your user profile.
3. Choose whether to add a desktop shortcut, then finish the wizard.
4. Launch **ClipForge** from the Start Menu (or the desktop shortcut). Your default browser opens automatically once the app is ready.
5. First launch may take a little longer while the local Whisper model warms up.

To fully close the app, use the **Stop ClipForge** shortcut (Start Menu) — closing the browser tab alone leaves the local server running so an accidental tab close doesn't interrupt a render in progress.

## Known limitations (Beta)

- **Windows only.** macOS/Linux are not packaged yet.
- **Runs as a local web app in your browser**, not a native window — this keeps the app lightweight, but it means there's no taskbar app icon while it's open, and closing the tab doesn't stop the server (use "Stop ClipForge").
- **Internet is required to fetch a video from a URL** (yt-dlp needs to reach the source). Uploading your own video file works fully offline.
- **GPU acceleration needs an NVIDIA (CUDA) card.** Other machines automatically fall back to CPU, which is noticeably slower for transcription.
- **No auto-update yet.** Future versions will need a manual reinstall over the old one.
- **Very long source videos** (well over an hour) are not yet specifically optimized and will take longer to transcribe.
- This is a **beta** — expect UI rough edges and the occasional bug as more features are added.

## Disclaimer

ClipForge Version 1 Beta is an early release of a personal project, shared publicly because people who saw it asked for access. It is provided free, as-is, with no guarantee of uptime, support response time, or data durability — please keep separate copies of anything important. Feedback and bug reports are very welcome and will directly shape the next version.
