import { useEffect, useState } from "react";
import { api } from "../api.js";
import { SOURCE_QUALITIES, getSourceHeight, setSourceHeight } from "../prefs.js";

export default function Settings() {
  const [d, setD] = useState(null);
  const [height, setHeight] = useState(getSourceHeight());
  useEffect(() => { api.devices().then(setD).catch(() => setD({ devices: [], cuda_available: false })); }, []);

  const current = SOURCE_QUALITIES.find((q) => q.value === height);

  return (
    <div style={{ display: "grid", gap: 16, maxWidth: 560 }}>
      <div className="card">
        <div className="card-h"><h2>Video quality</h2></div>
        <div className="row" style={{ justifyContent: "space-between", padding: "10px 0" }}>
          <span className="note" style={{ margin: 0 }}>Highest source resolution to download</span>
          <select
            value={height}
            onChange={(e) => { const v = Number(e.target.value); setHeight(v); setSourceHeight(v); }}
          >
            {SOURCE_QUALITIES.map((q) => <option key={q.value} value={q.value}>{q.label}</option>)}
          </select>
        </div>
        <div className="note">
          {current?.hint} Applies to links you paste (uploaded files are used as they are).
          Cropping a widescreen video to 9:16 keeps only about a third of the picture, so a
          higher source resolution gives noticeably sharper clips.
        </div>
      </div>

      <div className="card">
        <div className="card-h"><h2>Compute</h2></div>
        {!d ? <div className="note">Checking…</div> : (
          <>
            <div className="row" style={{ justifyContent: "space-between", padding: "10px 0", borderBottom: "1px solid var(--line)" }}>
              <span className="note" style={{ margin: 0 }}>GPU (CUDA)</span>
              <b>{d.cuda_available ? (d.gpu_name || "Available") : "Not available"}</b>
            </div>
            <div className="row" style={{ justifyContent: "space-between", padding: "10px 0", borderBottom: "1px solid var(--line)" }}>
              <span className="note" style={{ margin: 0 }}>Active device</span>
              <b>{(d.default || "—").toUpperCase()}</b>
            </div>
            <div className="row" style={{ justifyContent: "space-between", padding: "10px 0" }}>
              <span className="note" style={{ margin: 0 }}>Available</span>
              <b>{(d.devices || []).map((x) => x.toUpperCase()).join(" · ") || "—"}</b>
            </div>
            <div className="note" style={{ marginTop: 16 }}>
              Everything runs locally — yt-dlp downloads, faster-whisper transcribes, and ffmpeg renders.
              No video or audio leaves this machine.
            </div>
          </>
        )}
      </div>
    </div>
  );
}
