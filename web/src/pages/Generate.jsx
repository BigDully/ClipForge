import { useEffect, useRef, useState } from "react";
import { api } from "../api.js";
import { Icons } from "../components/Icons.jsx";
import TikTokPostPanel from "../components/TikTokPostPanel.jsx";
import PhotoPicker, { PhotoRights, photoPayload } from "../components/PhotoPicker.jsx";

const MAX_SCENES = 8;
const newScene = () => ({ prompt: "", seconds: 5, photo: null });

// Length choices for one scene: every second up to 6, then every 2 s up to the engine's maximum.
function secondsOptions(max) {
  const opts = [];
  for (let n = 2; n <= Math.min(6, max); n += 1) opts.push(n);
  for (let n = 8; n <= max; n += 2) opts.push(n);
  return opts;
}

function fmtEta(s) {
  if (s == null) return "";
  const m = Math.floor(s / 60);
  return m > 0 ? `${m} min ${Math.round(s % 60)} s left` : `${Math.round(s)} s left`;
}

// Text-to-video generator that runs on the local GPU (Wan 2.2). The heavy parts (PyTorch and the
// ~34 GB model) are installed/downloaded on first use; this page walks through that, then
// generates a vertical TikTok-sized video from one or several scene prompts.
export default function Generate() {
  const [status, setStatus] = useState(null);
  const [scenes, setScenes] = useState([newScene()]);
  const [engineId, setEngineId] = useState(null);
  const [quality, setQuality] = useState("standard");
  const [continuity, setContinuity] = useState(true);
  const [upscale, setUpscale] = useState(true);
  const [negative, setNegative] = useState("");
  const [seed, setSeed] = useState("");
  const [tracks, setTracks] = useState([]);
  const [music, setMusic] = useState("");
  const [photoRights, setPhotoRights] = useState(false);
  const [job, setJob] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const timer = useRef(null);
  const alive = useRef(true);

  const refresh = () => api.videogenStatus().then((s) => {
    if (!alive.current) return s;
    setStatus(s);
    setNegative((n) => n || s.default_negative_prompt || "");
    return s;
  }).catch(() => null);

  useEffect(() => {
    alive.current = true;
    refresh();
    api.music().then((m) => setTracks(m.tracks || m || [])).catch(() => {});
    return () => { alive.current = false; clearTimeout(timer.current); };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // Keep polling while the one-time install runs.
  const installState = status?.install?.state;
  useEffect(() => {
    if (installState !== "running") return undefined;
    const t = setInterval(refresh, 1500);
    return () => clearInterval(t);
  }, [installState]); // eslint-disable-line react-hooks/exhaustive-deps

  // Pick up a generation that is already running (e.g. after a page refresh).
  useEffect(() => {
    if (status?.active_job && !job) follow(status.active_job);
  }, [status?.active_job]); // eslint-disable-line react-hooks/exhaustive-deps

  function follow(id) {
    setBusy(true);
    const poll = async () => {
      try {
        const snap = await api.videogenJob(id);
        if (!alive.current) return;
        setJob(snap);
        if (["done", "error", "cancelled"].includes(snap.status)) { setBusy(false); refresh(); return; }
      } catch { /* server hiccup - keep trying */ }
      timer.current = setTimeout(poll, 1500);
    };
    poll();
  }

  async function install() {
    setError("");
    try { await api.videogenInstall(); await refresh(); } catch (e) { setError(e.message); }
  }

  async function generate() {
    setError(""); setJob(null);
    const filled = scenes.filter((s) => s.prompt.trim().length >= 3);
    if (filled.length === 0) { setError("Write a prompt for at least one scene."); return; }
    if (filled.some((s) => s.photo) && !photoRights) { setError("Tick the box confirming you have the right to use the photo(s)."); return; }
    setBusy(true);
    try {
      const payload = {
        scenes: filled.map((s) => ({ prompt: s.prompt.trim(), seconds: Number(s.seconds), image: photoPayload(s.photo) })),
        photo_rights: photoRights,
        engine: eng.id, quality, continuity, upscale,
        negative_prompt: negative,
        seed: seed.trim() === "" ? null : Number(seed),
        music: music || null,
      };
      const { job_id } = await api.videogenGenerate(payload);
      follow(job_id);
    } catch (e) { setBusy(false); setError(e.message); }
  }

  async function cancel() {
    if (job) { await api.videogenCancel(job.id).catch(() => {}); }
  }

  const setScene = (i, patch) => setScenes((all) => all.map((s, j) => (j === i ? { ...s, ...patch } : s)));
  const inst = status?.install;

  if (!status) return <div className="empty">Loading…</div>;
  const eng = status.engines.find((e) => e.id === (engineId || status.default_engine)) || status.engine;
  const maxSeconds = eng.max_seconds;
  const choices = secondsOptions(maxSeconds);
  const pickEngine = (id) => {
    const next = status.engines.find((e) => e.id === id);
    setEngineId(id);
    if (!next.qualities.some((q) => q.id === quality)) setQuality(next.qualities.some((q) => q.id === "standard") ? "standard" : next.qualities[0].id);
    setScenes((all) => all.map((sc) => ({ ...sc, seconds: Math.min(Number(sc.seconds), next.max_seconds) })));
  };

  // ---- Step 1: one-time install ------------------------------------------------------
  if (!status.installed) {
    return (
      <div className="card">
        <div className="card-h"><h2><Icons.film /> {status.needs_update ? "Update the AI video generator" : "Set up the AI video generator"}</h2></div>
        <div className="note" style={{ marginTop: 0 }}>
          The generator runs <b>entirely on your PC</b> with the open-weight model <b>{eng.label}</b> — no account, no
          online service and no content filter from a third party. {status.needs_update
            ? "A new version adds the LTX-2.3 model (native 1080p, longer scenes, sound); this installs its libraries."
            : "It needs a one-time setup:"}
        </div>
        <ul className="note" style={{ lineHeight: 1.7 }}>
          <li>PyTorch + video libraries — about <b>5 GB</b>{status.needs_update ? " (PyTorch is kept, only the new parts are added)" : ""}, installed now.</li>
          <li>The model — about <b>{eng.size_gb} GB</b>, downloaded the first time you generate.</li>
          <li>Disk space free: <b>{status.free_disk_gb ?? "?"} GB</b>. {!status.has_nvidia && <b style={{ color: "var(--danger)" }}>No NVIDIA GPU detected — generation needs one.</b>}</li>
        </ul>
        {inst.state === "running" ? (
          <>
            <div className="track"><div className="fill" style={{ width: `${Math.round(((inst.step - 1 + 0.5) / inst.steps) * 100)}%` }} /></div>
            <div className="note"><span className="spinner" /> {inst.message}</div>
            <button className="btn btn-cancel" onClick={() => api.videogenInstallCancel()}>Cancel</button>
          </>
        ) : (
          <button className="btn btn-primary" onClick={install}>Install the generator</button>
        )}
        {inst.state === "error" && <div className="error">{inst.error}</div>}
        {error && <div className="error">{error}</div>}
      </div>
    );
  }

  const running = busy && job && !["done", "error", "cancelled"].includes(job.status);
  const downloading = job?.status === "loading" && job.download?.needed;

  return (
    <>
      <div className="card">
        <div className="card-h"><h2>Model</h2><span className="hint">{status.gpu || "GPU"}</span></div>
        <div className="row" style={{ flexWrap: "wrap" }}>
          {status.engines.map((e) => (
            <button key={e.id} disabled={running} className={"btn" + (eng.id === e.id ? " btn-primary" : "")} onClick={() => pickEngine(e.id)}>
              {e.label}
            </button>
          ))}
        </div>
        <div className="note">
          {eng.description} Scenes up to <b>{maxSeconds} s</b>{eng.has_audio ? <>, <b>with sound</b></> : ", no sound"}.
          {!eng.model_ready && <> The model (about {eng.size_gb} GB) downloads the first time you generate with it.</>}
        </div>
      </div>

      <div className="card">
        <div className="card-h">
          <h2><Icons.film /> Scenes</h2>
          <span className="hint">{eng.label}</span>
        </div>

        {scenes.map((s, i) => (
          <div key={i} style={{ marginBottom: 14 }}>
            <label className="fieldlabel">Scene {i + 1}</label>
            <textarea
              className="title-area" rows={5} value={s.prompt} disabled={running}
              onChange={(e) => setScene(i, { prompt: e.target.value })}
              placeholder={i === 0
                ? "Describe the shot: subject, action, setting, light, camera. e.g. A fox running through a snowy forest at dawn, cinematic, slow tracking shot"
                : "What happens next…"}
            />
            {eng.start_image && (
              <PhotoPicker value={s.photo} disabled={running} onChange={(photo) => setScene(i, { photo })} />
            )}
            <div className="note" style={{ margin: "4px 0 0" }}>
              {s.photo ? "Describe what happens next — the movement, the camera, the sound — not what the photo already shows. " : ""}{s.prompt.length.toLocaleString()} characters — long, detailed prompts (subject, action, setting, light, camera, mood) give better results.
            </div>
            <div className="row" style={{ marginTop: 6, justifyContent: "space-between" }}>
              <label className="note" style={{ margin: 0 }}>
                Length{" "}
                <select value={s.seconds} disabled={running} onChange={(e) => setScene(i, { seconds: e.target.value })}>
                  {choices.map((n) => <option key={n} value={n}>{n} s</option>)}
                </select>
              </label>
              {scenes.length > 1 && !running && (
                <button className="btn btn-ghost" onClick={() => setScenes((all) => all.filter((_, j) => j !== i))}><Icons.x /> Remove</button>
              )}
            </div>
          </div>
        ))}
        {scenes.length < MAX_SCENES && !running && (
          <button className="btn btn-ghost" onClick={() => setScenes((all) => [...all, newScene()])}><Icons.create /> Add a scene</button>
        )}
      </div>

      <div className="card">
        <div className="card-h"><h2>Options</h2></div>

        <label className="fieldlabel">Quality</label>
        <div className="row" style={{ flexWrap: "wrap" }}>
          {eng.qualities.map((q) => (
            <button key={q.id} disabled={running} className={"btn" + (quality === q.id ? " btn-primary" : "")} onClick={() => setQuality(q.id)} title={q.note}>
              {q.label} <span style={{ opacity: 0.7, fontWeight: 400 }}>· {q.width}×{q.height}</span>
            </button>
          ))}
        </div>
        <div className="note">{eng.qualities.find((q) => q.id === quality)?.note}. Start with Draft to test a prompt quickly.</div>

        {scenes.length > 1 && (
          <label className="checkrow">
            <input type="checkbox" checked={continuity} disabled={running} onChange={(e) => setContinuity(e.target.checked)} />
            <span><b>Keep the same look between scenes</b> — each scene starts from the last frame of the previous one.</span>
          </label>
        )}
        <label className="checkrow">
          <input type="checkbox" checked={upscale} disabled={running} onChange={(e) => setUpscale(e.target.checked)} />
          <span><b>Export at 1080×1920</b> (TikTok's native size) instead of the model's raw size.</span>
        </label>

        {scenes.some((s) => s.photo) && <PhotoRights checked={photoRights} onChange={setPhotoRights} disabled={running} />}

        <label className="fieldlabel">Background music (optional)</label>
        <select value={music} disabled={running} onChange={(e) => setMusic(e.target.value)}>
          <option value="">No music</option>
          {tracks.map((t) => <option key={t.file} value={t.file}>{t.name}</option>)}
        </select>

        <details style={{ marginTop: 16 }}>
          <summary className="note" style={{ cursor: "pointer" }}>Advanced</summary>
          <label className="fieldlabel">Things to avoid (negative prompt)</label>
          <textarea className="title-area" rows={2} value={negative} disabled={running} onChange={(e) => setNegative(e.target.value)} />
          <label className="fieldlabel">Seed (blank = random; reuse a seed to repeat a result)</label>
          <input type="number" min="0" value={seed} disabled={running} onChange={(e) => setSeed(e.target.value)} />
        </details>

        <button className="btn btn-primary btn-block" style={{ marginTop: 16 }} disabled={running} onClick={generate}>
          {running && <span className="spinner" />}{running ? "Generating…" : "Generate video"}
        </button>
      </div>

      {error && <div className="error">{error}</div>}

      {job && job.status !== "done" && (
        <div className="card">
          <div className="card-h"><h2>{job.status === "error" ? "Failed" : job.status === "cancelled" ? "Cancelled" : "Working"}</h2>
            {job.eta_seconds != null && running && <span className="hint">{fmtEta(job.eta_seconds)}</span>}</div>
          {running && (
            <>
              <div className="track">
                <div className={"fill" + (downloading ? "" : "")} style={{
                  width: `${Math.round((downloading ? Math.min(1, job.download.downloaded_gb / job.download.total_gb) : job.progress) * 100)}%`,
                }} />
              </div>
              <div className="note">
                {downloading
                  ? `Downloading the model: ${job.download.downloaded_gb} / ${job.download.total_gb} GB (one time only)`
                  : job.message}
              </div>
              <button className="btn btn-cancel" onClick={cancel}>Cancel</button>
            </>
          )}
          {job.status === "error" && <div className="error" style={{ whiteSpace: "pre-wrap" }}>{job.error}</div>}
        </div>
      )}

      {job?.status === "done" && job.clip && (
        <>
          <div className="card">
            <div className="card-h"><h2>Your video</h2><span className="hint">Saved in the Library</span></div>
            <div className="clips">
              <div className="clip">
                <video src={job.clip.url} controls loop preload="metadata" />
                <div className="meta">
                  <h3>{job.clip.title}</h3>
                  <div className="acts">
                    <a href={job.clip.url} download={job.clip.filename}>Download</a>
                  </div>
                </div>
              </div>
            </div>
          </div>
          <TikTokPostPanel items={[{ clip_id: job.clip.clip_id, index: 0, url: job.clip.url, filename: job.clip.filename, title: job.clip.title }]} />
          <div className="note">Videos posted from here are labelled “AI-generated” on TikTok, as TikTok's rules require.</div>
        </>
      )}
    </>
  );
}
