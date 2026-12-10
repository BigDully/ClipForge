# ClipForge — local AI video clipper

Turn any video link or file into short, reframed, captioned clips — **entirely on your
own machine**. No OpenAI/Anthropic/cloud AI calls, no API keys. The only network use is
yt-dlp fetching the source video and a one-time download of the Whisper model (~1.5 GB)
and caption fonts.

```
URL / file → download (yt-dlp) → transcribe with word timestamps (faster-whisper)
           → pick the best moments (local scoring, optional local Ollama)
           → cut + reframe (9:16 · 16:9 · rounded 1:1) + burn styled captions (ASS) with ffmpeg
           → .mp4 clips, each with a title, a 0–100 score and the reason it was chosen
```

## Quick start

**Windows, nothing installed:** double-click `ClipForge.bat`. It installs a portable
Python, the libraries and ffmpeg *inside this folder* on first run, then opens the app.

**Windows `.exe`:** `packaging\build_launcher.ps1` then `packaging\build_portable.ps1 -SkipModel -SkipZip`
produce a self-contained folder (~2.6 GB, embedded Python + CUDA runtime + ffmpeg) whose
`ClipForge.exe` you double-click; see [packaging/README.md](packaging/README.md).

**Any OS:**

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app                 # then open http://127.0.0.1:8000
```

ffmpeg is found automatically, in this order: `CLIPFORGE_FFMPEG` → `./ffmpeg/` → your
`PATH` → the static binary shipped by the `imageio-ffmpeg` package (installed by
`requirements.txt`), so a plain `pip install` works even without a system ffmpeg.
`GET /health` reports whether one was found.

An NVIDIA GPU (CUDA 12 + cuDNN) speeds up transcription; the app auto-detects it and
falls back to CPU. The **Compute** selector can force either.

## What it does

- **Sources:** paste a link (YouTube and anything else yt-dlp supports) or upload a file.
- **Best moments, not just even slices** — see [How clips are chosen](#how-clips-are-chosen).
- **Sharp vertical crops:** the source is downloaded at up to **1440p by default**
  (choose 720p–4K in *Settings → Video quality*). A 9:16 crop of a 16:9 video keeps only
  about a third of the width, so a 1080p source ends up upscaled; a higher one does not.
- **Output formats:** 9:16, 16:9, or a rounded 1:1 square on a 9:16 canvas with a title.
- **19 caption styles** plus full customisation (font, colour, karaoke fill, position,
  animation), cinematic effects (grades, glow, vignette, grain, gradients, letterbox),
  watermark/signature, and background music that ducks under the voice.
- **Manual reframe:** keyframe the crop position and zoom over time, re-render one clip.
- **Library** of everything you generated (persisted in `clips/history.json`).
- **Auto-reframe:** when cropping a widescreen video to vertical/square, the crop follows the
  speaker's face (see [Auto-reframe](#auto-reframe)). Can be switched off per job.
- **Even volume:** the voice is brought to about -14 LUFS (the level TikTok, Reels and Shorts
  play at) with a peak limiter. Can be switched off per job.
- **Render quality:** GPU (NVENC) or CPU (x264 CRF 18) encoding, AAC 192 k.
- **Skip sponsors:** detects sponsor reads and self-promotion in the transcript (promo codes,
  "link in the description", "sponsored by", subscribe/merch plugs, in English, French, Spanish,
  German, Portuguese and Italian) and never cuts a clip that contains one — see
  [Skipping sponsors](#skipping-sponsors). Can be switched off per job.
- **Post to TikTok:** select several rendered clips, write one caption, post them all — see
  [Posting to TikTok](#posting-to-tiktok).

## Speed

Measured on an RTX 5090 / 32-core CPU with the full pipeline, real Whisper `large-v3`, 3 clips:

| Video | Before | Now |
| --- | --- | --- |
| 4-minute interview | 49.5 s | 19.9 s |
| 18-minute speech | 222 s | 58 s |

Where it comes from: Whisper runs in **batched mode** on the GPU (5x-8x faster with sentence-level
segments kept and the same accuracy), clips are rendered **in parallel** and encoded with **NVENC**
when the GPU supports it (CPU x264 otherwise, automatically), sources are downloaded as **H.264**
when available at the same resolution (it decodes about 5x faster than AV1), and fixed crops are
cropped before scaling. NVENC settings (`p4`, `-cq 26`) were tuned to match x264 CRF 18 in SSIM/PSNR.

## Auto-reframe

Face detection uses OpenCV's YuNet model (`assets/models/face_detection_yunet_2023mar.onnx`,
MIT-licensed, from [opencv_zoo](https://github.com/opencv/opencv_zoo)); it runs on the CPU in about
2 s per 30 s of video. It is deliberately **conservative** - it can only help, never make a shot
worse than the centred crop:

- it follows a face only when one is clearly the subject (much bigger than the others, not a tiny
  background face), and only in shots where that subject is visible most of the time;
- shot changes are detected and the camera **cuts** with the video instead of gliding across it;
- inside a shot the camera is damped (dead zone, at most one crop-width per 0.7 s);
- group shots, crowds, split screens, choppy montages and shots where the tracker keeps changing
  its mind keep the centred crop.

Known limit: it does not know who is *speaking*. With two people of similar size in frame it stays
centred rather than guess. The manual Reframe editor still lets you correct any clip.

## Skipping sponsors

`app/commercial.py` reads the transcript for the same kind of cues a human editor would look
for — a disclosure ("this video is sponsored by…", "in partnership with…"), a call to action
(a promo code, "link in the description", a discount, a free trial, a URL), or the creator's
own plugs (subscribe, merch, Patreon, another channel). It groups nearby cues into one passage,
stretches it to the read's real start/end (a "but first…" lead-in, an "anyway, back to the
video" hand-back), and hands the result to the selector as a no-go zone: a clip may start right
after one or stop right before one, but never overlaps it. Recognises English, French, Spanish,
German, Portuguese and Italian phrasing. If a whole video turns out to be nothing but ads, no
clip is made rather than clipping one anyway.

This is evidence-based, not a keyword blocklist — a lone "sponsor" or "code" in an ordinary
sentence does not trigger it; it looks for the combination a real read has. It is a heuristic
like the rest of the selector, not a guarantee: check the flagged passages shown after
generating (or `GET /api/commercial/{source_id}`) before you rely on it for a monetised video.

**Optional local LLM:** with `USE_OLLAMA=1` (or set `CLIPFORGE_SPONSOR_LLM` to a specific
model), a local model also reads the transcript in overlapping chunks and can catch a
subtler pitch the word cues miss (e.g. naming a product without any of the usual phrasing).
Any failure — Ollama not running, a bad answer — silently falls back to the word cues alone.

## Posting to TikTok

Select clips (right after generating, or later from the Library), write **one caption**, and
post all of them at once — see `app/tiktok.py`.

TikTok issues API credentials per developer app, not per end user, so ClipForge cannot ship a
shared one; you create your own **free** app once:

1. Sign in at [developers.tiktok.com/apps](https://developers.tiktok.com/apps) and create an app.
2. Add the **Content Posting API** product and enable the `video.publish` scope.
3. Under **Login Kit**, add `http://127.0.0.1:*` as a redirect URI (ClipForge runs a temporary
   login server on a random local port — TikTok's own "Login Kit for Desktop" flow).
4. Paste the app's client key and client secret into ClipForge's **Post to TikTok** panel (or set
   `CLIPFORGE_TIKTOK_CLIENT_KEY` / `CLIPFORGE_TIKTOK_CLIENT_SECRET`), then click **Connect TikTok
   account** — your browser opens TikTok's own login page; ClipForge never sees your password.

**Until TikTok reviews your app, it can only post privately** (visible only to you) — that is a
restriction TikTok puts on every unaudited app, not a ClipForge limitation. Submit your app for
review on developers.tiktok.com once you've tried it out to lift that. Credentials and tokens
are stored locally in `config/` (gitignored) and never leave your machine except in calls to
TikTok's own API.

Each clip uploads independently, so one failing (a deleted file, a transient TikTok error)
never stops the others; the panel shows a live status per clip.

## AI video generator

The **AI Video** tab creates new vertical videos from a text prompt, entirely on your PC - no
account, no online service, and no third-party content filter in between. ClipForge adds no
prompt filter of its own; the only "negative prompt" (used by the older Wan model) is an editable
list of image-quality defects (blur, watermark, bad anatomy...). What you generate and publish is
your responsibility, and TikTok's own community rules apply to anything you post.

- **Model.** The default is [LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3) (Lightricks,
  22 billion parameters, distilled): native **1080p** (1088x1920, drawn at half size then upscaled
  and refined by the model itself), scenes of **up to 10 s**, and the model generates the
  **sound** along with the picture. The older, smaller Wan 2.2 (5B) stays available as a lighter
  fallback (720p, 5 s, no sound). LTX-2.3 is released under the LTX Video 2 open-source license
  (free below a revenue threshold - read it if you use the videos commercially).
- **Scenes.** Write one prompt per scene (up to 8 scenes; prompts can be as long as you like -
  detailed ones work best). With "keep the same look" on, each scene starts from the last frame of
  the previous one, so a multi-scene video keeps the same subject and style. Scenes are joined,
  exported at 1080x1920, and optionally mixed with a music track from your library (under the
  model's own sound).
- **Start from a photo.** Attach a picture to any scene (LTX): a character to animate, a person
  to bring to life. The photo becomes the **first frame** and the prompt describes what happens
  next (movement, camera, sound), not what the photo already shows. It is cropped to the vertical
  frame around a focus point you click, so a face is never cut off. Photos are also available per
  scene in the mini-series. Before generating you tick one box confirming the photos are yours or
  that the people shown agreed - an acknowledgement, not a content filter; the API requires
  `photo_rights: true` whenever a scene has an `image`.
- **Quality presets.** Draft (512x960) to test a prompt quickly; Standard (1088x1920, 1080p).
  Seeds can be reused to repeat a result.
- **One-time setup.** The first visit offers to install PyTorch (CUDA), the video libraries and
  Lightricks' LTX pipelines (about 5 GB); the first generation downloads the model (about 96 GB:
  the 22B checkpoint and its Gemma text encoder, which is then converted once to bf16). Everything
  lives in `~/.clipforge-gen` (override with `CLIPFORGE_GEN_HOME`) - a short path on purpose, since
  Windows paths top out at 260 characters - so updating or reinstalling ClipForge keeps it. Needs
  an NVIDIA GPU with 32 GB of VRAM for LTX (it was developed on an RTX 5090); PyTorch is installed
  with CUDA 12.8, which RTX 50-series cards require. The LTX pipelines are fetched from the pinned
  `v1.4.2` release of Lightricks' GitHub repository.
- **Memory.** The 22B model runs in fp8 with its weights kept on the GPU (`CLIPFORGE_LTX_OFFLOAD`
  can switch to `cpu`/`disk` offloading, `CLIPFORGE_LTX_QUANT` to another quantization).
- **Isolated.** The model runs in a separate process, so an out-of-memory error can never take
  the app down and the GPU is fully released afterwards. One video is generated at a time.
- **Straight to TikTok.** Generated videos land in the Library and can be posted with the same
  bulk-post panel; they are sent with TikTok's "AI-generated content" label.

## Viral mini-series

The **Mini-series** tab turns one idea into a numbered TikTok series - "Part 1/6" ... "Part 6/6" -
made with the local AI video generator above.

1. **The idea.** Describe the premise, pick a genre, the number of episodes, scenes per episode,
   scene length and the dialogue language.
2. **The script.** A local language model ([Ollama](https://ollama.com), the largest installed
   model; override with `CLIPFORGE_SERIES_LLM`) writes the whole series with the structure that
   works on TikTok: a hook in the first seconds of every episode, escalating stakes, a cliffhanger
   at the end of every episode but the last, and a twist in the finale. It is unloaded from the GPU
   right after, which the video model needs. No Ollama? Type the episodes by hand. Everything is
   editable (series title, every episode, every scene prompt), and the script is kept in the
   browser between visits.
3. **One look, one cast.** A "look & characters" text (appearance of every recurring character and
   place) is added before every scene of every episode, so people stay recognisable. Scenes of an
   episode continue from each other, and each episode can start from the **last frame of the
   previous one** (LTX).
4. **Generate.** Episodes are made one after the other (pick which ones), each with the part number
   burned in at the top, optional music, 1080x1920 with the model's sound. A failed episode does not
   stop the series. Try the Draft quality on one episode first.
5. **Post.** The finished episodes go to the TikTok bulk-post panel with a caption pattern
   (`{series} - Part {n}/{total} #fyp`, using `{n}`, `{total}`, `{title}`, `{series}`), posted in
   order and labelled "AI-generated".

Generation is slow, honestly: expect roughly a minute and a half of GPU time per second of
1080p video on an RTX 5090 (Draft is several times faster), so a six-part series of 15-second
episodes is a few hours - start it before you go to bed.

## How clips are chosen

`app/selector.py` is a transparent local heuristic — not cloud "virality" detection.

1. The transcript is split into sentence units (from word timestamps when available).
2. A sliding window starts at every plausible sentence start and ends on plausible
   sentence ends, producing thousands of candidates rather than one fixed tiling.
3. Each candidate gets a 0–100 score: **opening hook** (question, number, strong words in
   the first ~8 s, penalty for starting mid-thought), **pace**, **dead air**, **topic
   focus**, **vocabulary richness**, **concrete numbers**, **emphasis**, **a finished
   ending**, **length fit** — minus **filler words** and **intro / outro / sponsor
   chatter**.
4. Clips are picked greedily with a diversity penalty, so they don't overlap *and* aren't
   five takes on the same topic. Titles come from the most hook-like early sentence.

With a fixed **clip length** every clip is exactly that long; the selector only decides
where to start (preferring cuts that land on a sentence end). Without one, the length
adapts to how many clips you asked for.

**Optional local LLM:** run [Ollama](https://ollama.com) and set `USE_OLLAMA=1` (optionally
`OLLAMA_MODEL`, default: the first installed model) to blend a local model's rating into
the top candidates within a 2-minute budget. Everything still stays on `localhost`.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `CLIPFORGE_MAX_HEIGHT` | `1440` | Highest source resolution to download (UI/API value wins). |
| `CLIPFORGE_FFMPEG` | – | Path to a specific ffmpeg binary. |
| `CLIPFORGE_ENCODER` | `auto` | `auto` (NVENC if a test encode works, else CPU), `nvenc`, or `cpu`. |
| `CLIPFORGE_CRF` / `CLIPFORGE_PRESET` | `18` / `fast` | x264 quality / speed of CPU renders. |
| `CLIPFORGE_NVENC_CQ` | CRF + 8 | NVENC quality (lower = better); 26 matches CRF 18. |
| `CLIPFORGE_RENDER_WORKERS` | auto | Clips rendered at once (3 with NVENC, 1-3 on the CPU by core count). |
| `CLIPFORGE_NORMALIZE` | `1` | Set `0` to disable volume normalisation everywhere. |
| `CLIPFORGE_WHISPER_MODEL` | auto by GPU/RAM | Force a model, e.g. `turbo` (about 4x faster, slightly less accurate), `large-v3`, `medium`. |
| `CLIPFORGE_WHISPER_BATCH` | auto by GPU memory | Batch size for GPU transcription; `0` turns batching off. |
| `CLIPFORGE_COOKIES_FILE` / `CLIPFORGE_COOKIES_BROWSER` | – | cookies.txt or browser (`chrome`, `firefox`…) for YouTube sign-in / bot checks. |
| `CLIPFORGE_ALLOWED_HOSTS` | – | Extra Host names/IPs to accept (see Security). |
| `CLIPFORGE_ALLOWED_ORIGINS` | – | Extra CORS origins to accept (see Security). |
| `USE_OLLAMA`, `OLLAMA_MODEL`, `OLLAMA_URL` | off | Local-LLM re-scoring (clip selection). |
| `CLIPFORGE_SPONSOR_LLM` | `auto` | `off` to disable, a model name to force one, `auto` to use the smallest installed Ollama model — for sponsor detection. |
| `CLIPFORGE_GEN_HOME` | `~/.clipforge-gen` | Where the AI video generator keeps its libraries and the model (about 130 GB with both models). |
| `CLIPFORGE_SERIES_LLM` | largest Ollama model | Ollama model used to write mini-series scripts. |
| `CLIPFORGE_GEN_PYTHON` | the app's Python | Interpreter the generator worker runs under. |
| `CLIPFORGE_LTX_OFFLOAD` / `CLIPFORGE_LTX_QUANT` | `none` / `fp8-cast` | LTX weight placement (`none`, `cpu`, `disk`) and quantization (`fp8-cast`, `fp8-scaled-mm`). |
| `CLIPFORGE_TIKTOK_CLIENT_KEY` / `CLIPFORGE_TIKTOK_CLIENT_SECRET` | – | Your TikTok developer app's credentials (overrides the Settings-panel value). |

## Security

The server is meant for your own machine. It can delete files and open a file manager, so
it only answers the app's own pages: CORS is limited to `localhost` / `127.0.0.1` (any
port) and requests with a foreign `Host` header are rejected, which blocks other websites
from driving it through your browser — including DNS-rebinding tricks. Only `http(s)://`
links are accepted as sources. To use it from another device, start uvicorn with
`--host 0.0.0.0` **and** list that device's address in `CLIPFORGE_ALLOWED_HOSTS`; do that
only on a network you trust, since the API has no login.

## API

`POST /api/generate` starts a job and returns `{ "job_id" }`; `GET /api/progress/{id}` streams
Server-Sent Events until the job is `done`, `error` or `cancelled`.

| Endpoint | Description |
| --- | --- |
| `POST /api/upload` | Upload a video → `upload_id`. |
| `POST /api/prefetch` `{video_url, source_max_height?}` · `GET /api/prefetch/{id}` | Download a link in the background → `download_id`. |
| `POST /api/pretranscribe` · `GET /api/pretranscribe/{id}` | Transcribe ahead of Generate. |
| `POST /api/generate` | Start a job. Body: `video_url` **or** `upload_id` (+ `download_id`), `aspect_ratio`, `fit_mode`, `num_clips`, `clip_length`, `caption_style`, `caption_overrides`, `cinematic`, `music_*`, `signature`, `language`, `device`, `source_max_height`, `auto_reframe`, `normalize_audio`, `skip_sponsors`. |
| `GET /api/progress/{id}` · `GET /api/result/{id}` | Live progress (SSE) / one-shot snapshot. Clips carry `title`, `start`, `end`, `url`, `score`, `reason`, `auto_reframed`; the snapshot's `commercial` lists skipped `{start, end, kind, score, cues}` passages. |
| `POST /api/cancel/{id}` | Stop a job — kills the download or the running ffmpeg. |
| `GET /api/history` · `DELETE /api/clip/{id}/{index}` · `POST /api/reveal` | Library management. |
| `GET/POST /api/clip/{id}/{index}/reframe` | Manual crop keyframes; re-render one clip. |
| `GET /api/commercial/{source_id}` | Sponsor/promo passages in the prepared transcript, without generating anything. |
| `GET /api/devices` · `POST /api/warmup` · `GET /api/model-status` · `GET /health` | Compute and readiness. |
| `GET /api/tiktok/status` · `POST/DELETE /api/tiktok/app` | Whether a TikTok app/account is configured; save or forget the app's credentials. |
| `POST /api/tiktok/login/start` · `GET /api/tiktok/login/status/{state}` · `DELETE /api/tiktok/account` | Connect/disconnect a TikTok account (OAuth + PKCE, local loopback callback). |
| `POST /api/tiktok/post-batch` `{clips, caption, captions?, privacy_level?}` · `GET/POST /api/tiktok/post-batch/{id}[/cancel]` | Post several clips with one shared caption; poll per-clip status. |
| `POST /api/videogen/image` (multipart `file`) | Upload a reference photo -> `{image_id, width, height, url}`; use it as a scene's `image: {image_id, focus_x, focus_y}`. |
| `GET /api/videogen/status` · `POST /api/videogen/install[/cancel]` | Generator install state, GPU, model download state, quality presets; one-time install. |
| `POST /api/videogen/generate` `{engine, scenes, quality, continuity, upscale, music, negative_prompt, seed}` · `GET /api/videogen/jobs/{id}` · `POST .../cancel` | Generate a video from scene prompts (409 if one is running); poll progress, ETA and the finished clip. |
| `GET /api/series/info` · `POST /api/series/script` | Local language model availability + genres; write a whole mini-series script (title, look & characters, episodes). |
| `POST /api/series/generate` `{title, style, episodes, only, quality, continuity, episode_continuity, badge, music...}` · `GET /api/series/runs/{id}` · `POST .../cancel` | Make the episodes one after the other; poll per-episode progress and clips. |

Interactive docs: `http://127.0.0.1:8000/docs`.

## Development

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest                                   # selector, API, security, and full ffmpeg render tests

cd web && npm ci
npm run dev                              # http://localhost:5173, proxies /api to :8000
npm run build                            # refresh web/dist (committed so end users need no Node)
```

The end-to-end tests render real clips with ffmpeg; only the download and Whisper steps
are stubbed, so they need no network or GPU.

```
app/         FastAPI backend (main, jobs, selector, transcriber, captions, clipper, downloader…)
web/         React dashboard (Vite); the built bundle lives in web/dist
tests/       pytest suite
packaging/   Windows launcher, portable-bundle builder, Inno Setup installer script
assets/      fonts (auto-fetched), masks, music (add your own royalty-free tracks), the YuNet face model
config/      TikTok app credentials + connected-account tokens (gitignored, local only)
```

## Troubleshooting

- **`ffmpeg was not found`** — `pip install imageio-ffmpeg`, install ffmpeg, or set
  `CLIPFORGE_FFMPEG`.
- **YouTube "sign in / not a bot"** — log in to YouTube in your browser, then set
  `CLIPFORGE_COOKIES_BROWSER=chrome` (or point `CLIPFORGE_COOKIES_FILE` at a cookies.txt).
- **`libcudnn…` / CUDA errors** — cuDNN mismatch; install CUDA 12 + matching cuDNN, or let it
  fall back to CPU. See the [faster-whisper docs](https://github.com/SYSTRAN/faster-whisper#gpu).
- **First run is slow** — the ~1.5 GB Whisper model downloads once.
- **Background music** — none is bundled. Drop `.mp3` / `.m4a` / `.wav` files you have the
  rights to use into `assets/music/`, or upload them in the app.

## Origins

Derived from [Ai-Haris/clipping-tool](https://github.com/Ai-Haris/clipping-tool). That
repository does not state a license, so check with its author before redistributing.
