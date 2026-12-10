import { useEffect, useRef, useState } from "react";
import { api } from "../api.js";
import { Icons } from "./Icons.jsx";

const CAPTION_LIMIT = 2200; // TikTok's own limit (UTF-16 code units); we count JS chars, close enough to warn early

// Post several rendered clips to TikTok at once, sharing ONE caption.
//
// `items`: [{ clip_id, index, url, filename, title }] — every clip offered for posting.
// Handles its own setup (developer-app credentials, account connect/disconnect) inline,
// collapsed behind a header so it stays out of the way until the user opens it.
// With `template` set, the caption is a pattern filled in for every clip - {n} (part number), {total},
// {title} and {series} come from each item's `n`, `total`, `title` and the `seriesTitle` prop - so a
// mini-series is posted as "Part 1/6", "Part 2/6"...
export function fillCaption(template, item, total, seriesTitle) {
  return template
    .replaceAll("{n}", String(item.n ?? ""))
    .replaceAll("{total}", String(total ?? ""))
    .replaceAll("{title}", item.title || "")
    .replaceAll("{series}", seriesTitle || "");
}

export default function TikTokPostPanel({ items, template = false, seriesTitle = "", defaultCaption = "" }) {
  const [open, setOpen] = useState(false);
  const [status, setStatus] = useState(null); // { app_configured, account }
  const [checked, setChecked] = useState(() => new Set(items.map((_, i) => i)));
  const [caption, setCaption] = useState(defaultCaption);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [batch, setBatch] = useState(null); // { id, items: [...] }
  const [appForm, setAppForm] = useState({ client_key: "", client_secret: "" });
  const [savingApp, setSavingApp] = useState(false);
  const pollRef = useRef(null);
  const loginPollRef = useRef(null);

  const refresh = () => api.tiktokStatus().then(setStatus).catch(() => setStatus({ app_configured: false, account: null }));
  useEffect(() => { if (open && !status) refresh(); }, [open]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => () => { clearTimeout(pollRef.current); clearTimeout(loginPollRef.current); }, []);

  async function saveApp(e) {
    e.preventDefault();
    setSavingApp(true); setError("");
    try {
      await api.tiktokSaveApp(appForm.client_key.trim(), appForm.client_secret.trim());
      setAppForm({ client_key: "", client_secret: "" });
      await refresh();
    } catch (err) { setError(err.message); }
    setSavingApp(false);
  }

  async function forgetApp() {
    if (!confirm("Forget this TikTok app (and disconnect the account)?")) return;
    await api.tiktokDeleteApp();
    await refresh();
  }

  async function connect() {
    setError(""); setBusy(true);
    try {
      const { state, authorize_url } = await api.tiktokLoginStart();
      window.open(authorize_url, "_blank"); // the backend also tries to open it server-side
      const poll = async () => {
        try {
          const s = await api.tiktokLoginStatus(state);
          if (s.status === "pending") { loginPollRef.current = setTimeout(poll, 1500); return; }
          setBusy(false);
          if (s.status === "success") await refresh();
          else setError(s.message || "Could not connect your TikTok account.");
        } catch (err) { setBusy(false); setError(err.message); }
      };
      poll();
    } catch (err) { setBusy(false); setError(err.message); }
  }

  async function disconnect() {
    await api.tiktokDisconnect();
    await refresh();
  }

  function toggle(i) {
    setChecked((prev) => { const s = new Set(prev); s.has(i) ? s.delete(i) : s.add(i); return s; });
  }

  async function post() {
    setError(""); setBusy(true); setBatch(null);
    try {
      const clips = items.filter((_, i) => checked.has(i)).map((c) => ({ clip_id: c.clip_id, index: c.index }));
      const chosen = items.filter((_, i) => checked.has(i));
      const captions = template ? chosen.map((c) => fillCaption(caption, c, c.total ?? items.length, seriesTitle)) : null;
      const { batch_id } = await api.tiktokPostBatch(clips, caption, null, captions);
      const poll = async () => {
        try {
          const snap = await api.tiktokPostBatchStatus(batch_id);
          setBatch(snap);
          if (snap.status !== "done") pollRef.current = setTimeout(poll, 1200);
          else setBusy(false);
        } catch { setBusy(false); }
      };
      poll();
    } catch (err) { setBusy(false); setError(err.message); }
  }

  const selectedCount = checked.size;
  const account = status?.account;

  return (
    <div className="card">
      <div className="card-h" style={{ cursor: "pointer" }} onClick={() => setOpen((o) => !o)}>
        <h2><Icons.send /> Post to TikTok</h2>
        <span className="hint">{open ? "Hide" : (account ? `Connected as ${account.display_name || account.open_id}` : "Set up")}</span>
      </div>

      {open && (
        <>
          {!status ? (
            <div className="note">Checking…</div>
          ) : !status.app_configured ? (
            <>
              <div className="note">
                TikTok requires every app to use its own developer credentials — ClipForge can't ship a
                shared one. Create a free app at{" "}
                <a href="https://developers.tiktok.com/apps" target="_blank" rel="noreferrer">developers.tiktok.com</a>,
                add the <b>Content Posting API</b> product with the <code>video.publish</code> scope, add
                {" "}<code>http://127.0.0.1:*</code> as a redirect URI under Login Kit, then paste its keys below.
                Until TikTok reviews your app, it can only post <b>privately</b> (visible only to you) — see the README.
              </div>
              <form onSubmit={saveApp}>
                <label className="fieldlabel">Client key</label>
                <input type="text" value={appForm.client_key} onChange={(e) => setAppForm((f) => ({ ...f, client_key: e.target.value }))} required />
                <label className="fieldlabel">Client secret</label>
                <input type="text" value={appForm.client_secret} onChange={(e) => setAppForm((f) => ({ ...f, client_secret: e.target.value }))} required />
                <button className="btn btn-primary" style={{ marginTop: 14 }} disabled={savingApp} type="submit">
                  {savingApp ? "Saving…" : "Save"}
                </button>
              </form>
            </>
          ) : !account ? (
            <>
              <div className="note">Your TikTok app is configured. Connect the account you want to post to.</div>
              <button className="btn btn-primary" style={{ marginTop: 10 }} disabled={busy} onClick={connect}>
                {busy && <span className="spinner" />}{busy ? "Waiting for TikTok…" : "Connect TikTok account"}
              </button>
              <div className="note">
                <button className="btn btn-ghost" style={{ padding: "2px 0" }} onClick={forgetApp}>Use a different app</button>
              </div>
            </>
          ) : (
            <>
              <div className="row" style={{ justifyContent: "space-between", marginBottom: 14 }}>
                <span className="note" style={{ margin: 0 }}>Connected as <b>{account.display_name || account.open_id}</b></span>
                <button className="btn btn-ghost" onClick={disconnect}>Disconnect</button>
              </div>

              <label className="fieldlabel">Clips to post ({selectedCount}/{items.length} selected)</label>
              <div className="clips" style={{ gap: 8 }}>
                {items.map((c, i) => (
                  <label key={c.index} className="checkrow" style={{ marginTop: 0 }}>
                    <input type="checkbox" checked={checked.has(i)} onChange={() => toggle(i)} />
                    <span>{c.title || c.filename || `Clip ${c.index + 1}`}</span>
                  </label>
                ))}
              </div>

              <label className="fieldlabel">{template ? "Caption pattern (filled in for every episode)" : "Caption (used on every selected clip)"}</label>
              <textarea
                className="title-area" rows={3} value={caption}
                onChange={(e) => setCaption(e.target.value)}
                placeholder={template ? "{series} — Part {n}/{total} #miniseries #fyp" : "Same caption for all of them — e.g. hashtags, a hook, a link…"}
              />
              {template && (
                <div className="note" style={{ marginTop: 4 }}>
                  Use <code>{"{n}"}</code> (part number), <code>{"{total}"}</code>, <code>{"{title}"}</code> and <code>{"{series}"}</code>.
                  Part 1: <i>{fillCaption(caption || "…", items[0] || {}, items[0]?.total ?? items.length, seriesTitle)}</i>
                </div>
              )}
              <div className="note" style={{ marginTop: 4, color: caption.length > CAPTION_LIMIT ? "var(--danger)" : undefined }}>
                {caption.length}/{CAPTION_LIMIT}
              </div>
              <div className="note">
                Posts as publicly as your TikTok app is currently allowed to — <b>private (only you)</b> until
                your app passes TikTok's review.
              </div>

              <button
                className="btn btn-primary btn-block" style={{ marginTop: 14 }}
                disabled={busy || selectedCount === 0} onClick={post}
              >
                {busy && <span className="spinner" />}
                {busy ? "Posting…" : `Post ${selectedCount} clip${selectedCount === 1 ? "" : "s"} to TikTok`}
              </button>
            </>
          )}

          {error && <div className="error">{error}</div>}

          {batch && (
            <div className="clips" style={{ marginTop: 16 }}>
              {batch.items.map((it) => {
                const src = items.find((c) => c.index === it.index && c.clip_id === it.clip_id);
                return (
                  <div key={`${it.clip_id}:${it.index}`} className="row" style={{ justifyContent: "space-between", padding: "8px 0", borderBottom: "1px solid var(--line)" }}>
                    <span className="note" style={{ margin: 0 }}>{src?.title || `Clip ${it.index + 1}`}</span>
                    <span className="note" style={{ margin: 0 }}>
                      {it.status === "done" && <><Icons.check /> {it.message}</>}
                      {it.status === "failed" && <span style={{ color: "var(--danger)" }}>Failed — {it.message}</span>}
                      {it.status === "cancelled" && "Cancelled"}
                      {(it.status === "uploading" || it.status === "processing" || it.status === "queued") && (
                        <><span className="spinner" />{it.message || "Queued…"}</>
                      )}
                    </span>
                  </div>
                );
              })}
            </div>
          )}
        </>
      )}
    </div>
  );
}
