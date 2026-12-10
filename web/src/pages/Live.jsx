import { useEffect, useState } from "react";
import { api } from "../api.js";
import { Icons } from "../components/Icons.jsx";
import { getFlag, setFlag } from "../prefs.js";

const ACTIVE = ["starting", "recording", "reconnecting"];

function fmtDur(s) {
  s = Math.max(0, Math.round(s || 0));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return h ? `${h}h${String(m).padStart(2, "0")}` : `${m}:${String(sec).padStart(2, "0")}`;
}

function load(key, fallback) {
  try { const v = localStorage.getItem(key); return v == null ? fallback : JSON.parse(v); } catch { return fallback; }
}
function save(key, v) { try { localStorage.setItem(key, JSON.stringify(v)); } catch { /* ignore */ } }

function Spark({ values }) {
  const max = Math.max(1, ...values);
  return (
    <div className="live-spark" aria-label="Chat activity, last 10 minutes">
      {values.map((v, i) => <span key={i} style={{ height: `${Math.max(4, (v / max) * 100)}%` }} />)}
    </div>
  );
}

function CopyButton({ text, label = "Copy description" }) {
  const [done, setDone] = useState(false);
  return (
    <button className="btn btn-primary" onClick={async () => {
      try { await navigator.clipboard.writeText(text); } catch {
        const ta = document.createElement("textarea"); ta.value = text; document.body.appendChild(ta); ta.select();
        document.execCommand("copy"); ta.remove();
      }
      setDone(true); setTimeout(() => setDone(false), 1500);
    }}>{done ? <><Icons.check /> Copied</> : label}</button>
  );
}

function LiveClip({ c }) {
  const [desc, setDesc] = useState(c.description || "");
  return (
    <div className="live-clip">
      <video src={c.url} controls preload="metadata" />
      <div className="live-clip-body">
        <div className="live-clip-top">
          <b>{c.title || `Clip ${c.index + 1}`}</b>
          {c.score != null && <span className="sect-badge">{Math.round(c.score)}/100</span>}
        </div>
        {c.reason && <div className="note" style={{ margin: "4px 0 8px" }}>{c.reason}</div>}
        <textarea className="live-desc" value={desc} onChange={(e) => setDesc(e.target.value)} rows={5} />
        <div className="row" style={{ marginTop: 8, flexWrap: "wrap" }}>
          <CopyButton text={desc} />
          <a className="btn" href={c.url} download={c.filename || ""}><Icons.download /> Download</a>
        </div>
      </div>
    </div>
  );
}

function SessionCard({ s, onChange }) {
  const active = ACTIVE.includes(s.status);
  const statusText = { starting: "Starting", recording: "LIVE", reconnecting: "Reconnecting", ended: "Live ended", stopped: "Stopped", error: "Error" }[s.status] || s.status;
  return (
    <div className="card">
      <div className="card-h">
        <div className="row" style={{ gap: 12, minWidth: 0 }}>
          <span className={"live-dot " + (active ? "on" : "")} />
          <div style={{ minWidth: 0 }}>
            <h2 style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
              <a href={s.url} target="_blank" rel="noreferrer">{s.name}</a>
              <span className="sect-badge">{s.platform === "kick" ? "Kick" : "Twitch"}</span>
              <span className={"sect-badge " + (active ? "live-badge" : "")}>{statusText}</span>
            </h2>
            <div className="note" style={{ margin: 0 }}>
              {[s.category, s.title].filter(Boolean).join(" · ") || s.url}
            </div>
          </div>
        </div>
        {active
          ? <button className="btn" onClick={() => api.liveStop(s.id).then(onChange)}><Icons.x /> Stop</button>
          : <button className="btn btn-ghost" onClick={() => api.liveRemove(s.id).then(onChange).catch(() => {})}><Icons.trash /> Remove</button>}
      </div>

      <div className="kpis" style={{ marginBottom: 12 }}>
        <div className="kpi"><div className="v">{fmtDur(s.recorded_seconds)}</div><div className="k">Recorded{s.quality ? ` · ${s.quality}` : ""}</div></div>
        <div className="kpi"><div className="v">{s.chat_connected ? s.chat_per_min : "—"}</div><div className="k">Chat msgs / min</div></div>
        <div className="kpi"><div className="v">{s.clips.length}</div><div className="k">Clips made</div></div>
        <div className="kpi"><div className="v">{s.job ? "…" : s.next_analysis_in != null ? fmtDur(s.next_analysis_in) : "—"}</div><div className="k">{s.job ? "Analysing now" : "Next check"}</div></div>
      </div>

      <Spark values={s.hype_spark || []} />
      <div className="note" style={{ marginTop: 6 }}>
        {s.job ? `${s.job.message} (${Math.round((s.job.progress || 0) * 100)}%)` : (s.analysis_message || s.message)}
      </div>
      {s.status === "error" && <div className="error" style={{ marginTop: 8 }}>{s.message}</div>}

      {s.clips.length > 0 && (
        <div className="live-clips">
          {s.clips.map((c) => <LiveClip key={c.url} c={c} />)}
        </div>
      )}
    </div>
  );
}

export default function Live({ initialChannel }) {
  const [channel, setChannel] = useState(() => initialChannel || load("cf-live-channel", ""));
  const [platform, setPlatform] = useState(() => load("cf-live-platform", "twitch"));
  const [interval, setInterval_] = useState(() => load("cf-live-interval", 5));
  const [maxClips, setMaxClips] = useState(() => load("cf-live-max", 2));
  const [minScore, setMinScore] = useState(() => load("cf-live-min", 55));
  const [style, setStyle] = useState(() => load("cf-live-style", ""));
  const [portrait, setPortrait] = useState(() => getFlag("cf-live-portrait", true));
  const [camLayout, setCamLayout] = useState(() => getFlag("cf-live-camlayout", true));
  const [voiceOnly, setVoiceOnly] = useState(() => getFlag("cf-live-voiceonly", true));
  const [styles, setStyles] = useState([]);
  const [sessions, setSessions] = useState([]);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => { api.captionStyles().then((s) => { setStyles(s); if (!style && s[0]) setStyle(s[0].id); }).catch(() => {}); }, []);

  const refresh = () => api.liveList().then(setSessions).catch(() => {});
  useEffect(() => { refresh(); const t = setInterval(refresh, 2000); return () => clearInterval(t); }, []);

  const looksKick = /kick\.com/i.test(channel);
  const looksTwitch = /twitch\.tv/i.test(channel);

  async function start() {
    setError(""); setBusy(true);
    save("cf-live-channel", channel); save("cf-live-platform", platform); save("cf-live-interval", interval);
    save("cf-live-max", maxClips); save("cf-live-min", minScore); save("cf-live-style", style); setFlag("cf-live-portrait", portrait); setFlag("cf-live-camlayout", camLayout); setFlag("cf-live-voiceonly", voiceOnly);
    try {
      await api.liveStart({
        channel, platform, interval_min: Number(interval), max_clips: Number(maxClips), min_score: Number(minScore),
        prefer_portrait: portrait, stream_layout: camLayout, streamer_voice_only: voiceOnly,
        generate: { caption_style: style || undefined, aspect_ratio: "9:16", auto_reframe: true, normalize_audio: true },
      });
      refresh();
    } catch (e) { setError(e.message || String(e)); }
    setBusy(false);
  }

  return (
    <div style={{ display: "grid", gap: 16 }}>
      <div className="card">
        <div className="card-h"><h2>Clip a live stream</h2><span className="hint">Twitch · Kick</span></div>
        <div className="row" style={{ flexWrap: "wrap" }}>
          <input type="text" style={{ flex: "1 1 280px", width: "auto" }} placeholder="twitch.tv/channel, kick.com/channel or a channel name"
            value={channel} onChange={(e) => setChannel(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter" && channel.trim()) start(); }} />
          {!looksKick && !looksTwitch && (
            <select style={{ width: "auto" }} value={platform} onChange={(e) => setPlatform(e.target.value)}>
              <option value="twitch">Twitch</option>
              <option value="kick">Kick</option>
            </select>
          )}
          <button className="btn btn-primary" disabled={!channel.trim() || busy} onClick={start}>
            {busy ? "Connecting…" : "Start clipping"}
          </button>
        </div>
        {error && <div className="error" style={{ marginTop: 10 }}>{error}</div>}

        <div className="live-opts">
          <label><span className="fieldlabel">Check every</span>
            <select value={interval} onChange={(e) => setInterval_(e.target.value)}>
              {[2, 3, 5, 10, 15].map((m) => <option key={m} value={m}>{m} min</option>)}
            </select></label>
          <label><span className="fieldlabel">Clips per check (max)</span>
            <select value={maxClips} onChange={(e) => setMaxClips(e.target.value)}>
              {[1, 2, 3, 4].map((n) => <option key={n} value={n}>{n}</option>)}
            </select></label>
          <label><span className="fieldlabel">Only clips scoring ≥ {minScore}</span>
            <input type="range" min="0" max="90" step="5" value={minScore} onChange={(e) => setMinScore(Number(e.target.value))} /></label>
          <label><span className="fieldlabel">Caption style</span>
            <select value={style} onChange={(e) => setStyle(e.target.value)}>
              {styles.map((s) => <option key={s.id} value={s.id}>{s.label}</option>)}
            </select></label>
        </div>
        <label className="checkrow" style={{ marginTop: 12, display: "flex", gap: 8, alignItems: "center" }}>
          <input type="checkbox" checked={portrait} onChange={(e) => setPortrait(e.target.checked)} />
          <span>Use the streamer's own vertical feed when they broadcast one (Twitch)</span>
        </label>
        <label className="checkrow" style={{ marginTop: 8, display: "flex", gap: 8, alignItems: "center" }}>
          <input type="checkbox" checked={camLayout} onChange={(e) => setCamLayout(e.target.checked)} />
          <span>Gaming streams: webcam on top, gameplay below (when a webcam overlay is found)</span>
        </label>
        <label className="checkrow" style={{ marginTop: 8, display: "flex", gap: 8, alignItems: "center" }}>
          <input type="checkbox" checked={voiceOnly} onChange={(e) => setVoiceOnly(e.target.checked)} />
          <span>Captions from the streamer's voice only (ignore game dialogue and other voices)</span>
        </label>
        <div className="note" style={{ marginTop: 12 }}>
          Everything is automatic: ClipForge records the live, watches the chat and the volume, and every few minutes
          cuts the moments where it popped off into 9:16 clips with captions. Each clip comes with a TikTok description
          and hashtags to copy. Leave this tab open or not, it keeps running until the live ends or you stop it.
        </div>
      </div>

      {sessions.length === 0
        ? <div className="empty">No live being clipped yet. Paste a channel above.</div>
        : sessions.map((s) => <SessionCard key={s.id} s={s} onChange={refresh} />)}
    </div>
  );
}
