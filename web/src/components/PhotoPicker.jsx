import { useRef, useState } from "react";
import { api } from "../api.js";
import { Icons } from "./Icons.jsx";

const ASPECT = 1088 / 1920; // the vertical frame the video is made in

// The part of the photo the video will use: the largest 9:16 rectangle centred as close to the
// focus point as the photo's borders allow (same maths as the server's crop).
export function cropRect(w, h, fx, fy) {
  let bw, bh;
  if (w / h > ASPECT) { bh = h; bw = h * ASPECT; } else { bw = w; bh = w / ASPECT; }
  const x = Math.min(Math.max(fx * w - bw / 2, 0), w - bw);
  const y = Math.min(Math.max(fy * h - bh / 2, 0), h - bh);
  return { x, y, w: bw, h: bh };
}

// Attach a photo to a scene: the scene starts from it ("animate this character / this person").
// `value` is null or { image_id, url, width, height, focus_x, focus_y }.
export default function PhotoPicker({ value, onChange, disabled }) {
  const input = useRef(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [over, setOver] = useState(false);

  async function upload(file) {
    if (!file) return;
    setError(""); setBusy(true);
    try {
      const info = await api.videogenImage(file);
      onChange({ ...info, focus_x: 0.5, focus_y: 0.4 });
    } catch (e) { setError(e.message); }
    setBusy(false);
  }

  function pickFocus(e) {
    if (disabled) return;
    const r = e.currentTarget.getBoundingClientRect();
    onChange({
      ...value,
      focus_x: Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)),
      focus_y: Math.min(1, Math.max(0, (e.clientY - r.top) / r.height)),
    });
  }

  if (!value) {
    return (
      <div
        className={"photo-drop" + (over ? " over" : "")}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); if (!disabled) upload(e.dataTransfer.files?.[0]); }}
      >
        <input ref={input} type="file" accept="image/png,image/jpeg,image/webp,image/bmp" style={{ display: "none" }}
          onChange={(e) => { upload(e.target.files?.[0]); e.target.value = ""; }} />
        <button type="button" className="btn btn-ghost" disabled={disabled || busy} onClick={() => input.current?.click()}>
          {busy ? <span className="spinner" /> : <Icons.create />} {busy ? "Uploading…" : "Start from a photo (optional)"}
        </button>
        <div className="note" style={{ margin: "4px 0 0" }}>
          A character to animate, a person to bring to life. Drop a picture here or click. The scene starts from it — describe what happens next.
        </div>
        {error && <div className="error" style={{ marginTop: 6 }}>{error}</div>}
      </div>
    );
  }

  const rect = cropRect(value.width, value.height, value.focus_x, value.focus_y);
  return (
    <div className="photo-set">
      <div className="photo-frame" onClick={pickFocus} title="Click to choose what stays in the frame">
        <img src={value.url} alt="Reference" draggable={false} />
        <div className="photo-crop" style={{
          left: `${(rect.x / value.width) * 100}%`, top: `${(rect.y / value.height) * 100}%`,
          width: `${(rect.w / value.width) * 100}%`, height: `${(rect.h / value.height) * 100}%`,
        }} />
      </div>
      <div style={{ flex: 1, minWidth: 0 }}>
        <div className="note" style={{ margin: 0 }}>
          The bright frame is what the video uses. <b>Click the photo</b> to move it (put the face inside).
        </div>
        <button type="button" className="btn btn-ghost" style={{ marginTop: 8 }} disabled={disabled} onClick={() => onChange(null)}>
          <Icons.x /> Remove the photo
        </button>
      </div>
    </div>
  );
}

// The server-side payload for a scene's photo.
export const photoPayload = (photo) => (photo ? { image_id: photo.image_id, focus_x: photo.focus_x, focus_y: photo.focus_y } : null);

// One acknowledgement for the whole video. Not a content filter: it states whose photos these are.
export function PhotoRights({ checked, onChange, disabled }) {
  return (
    <label className="checkrow">
      <input type="checkbox" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      <span><b>I have the right to use these photos</b> — they show me, or the people shown agreed to appear in AI videos.
        Videos you post are labelled “AI-generated” on TikTok.</span>
    </label>
  );
}
