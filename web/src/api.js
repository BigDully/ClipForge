// Thin API client for the FastAPI backend. All paths are proxied by Vite in dev
// (see vite.config.js) so these are plain same-origin fetches.

async function jget(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path} → ${r.status}`);
  return r.json();
}

// FastAPI returns `detail` as a string for our own errors but as a list of
// {msg} objects for request-validation errors (HTTP 422).
function errorText(data, fallback) {
  const d = data && data.detail;
  if (typeof d === "string") return d;
  if (Array.isArray(d)) {
    const msg = d.map((e) => String((e && e.msg) || "").replace(/^Value error,\s*/, "")).filter(Boolean).join(" ");
    if (msg) return msg;
  }
  return fallback;
}

async function jpost(path, body) {
  const r = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(errorText(data, `${path} → ${r.status}`));
  return data;
}

export const api = {
  health: () => jget("/health"),
  modelStatus: () => jget("/api/model-status"),
  devices: () => jget("/api/devices"),
  captionStyles: () => jget("/api/caption-styles"),
  liveList: () => jget("/api/live"),
  liveStart: (payload) => jpost("/api/live/start", payload),
  liveStop: (id) => jpost(`/api/live/${id}/stop`, {}),
  liveRemove: async (id) => {
    const r = await fetch(`/api/live/${id}`, { method: "DELETE" });
    if (!r.ok) throw new Error("Stop the session first.");
  },
  fonts: () => jget("/api/fonts"),
  history: () => jget("/api/history"),
  generate: (payload) => jpost("/api/generate", payload),
  cancel: (jobId) => jpost(`/api/cancel/${jobId}`, {}),
  musicSuggest: (sourceId, language) => jget(`/api/music-suggest/${sourceId}` + (language ? `?language=${encodeURIComponent(language)}` : "")),
  transcript: (sourceId, language) => jget(`/api/transcript/${sourceId}` + (language ? `?language=${encodeURIComponent(language)}` : "")),
  result: (jobId) => jget(`/api/result/${jobId}`),
  prefetch: (video_url, source_max_height) => jpost("/api/prefetch", { video_url, source_max_height }),
  prefetchStatus: (id) => jget(`/api/prefetch/${id}`),
  pretranscribe: (source_id, device, language) => jpost("/api/pretranscribe", { source_id, device, language }),
  pretranscribeStatus: (id) => jget(`/api/pretranscribe/${id}`),
  deleteClip: async (clipId, index) => {
    const r = await fetch(`/api/clip/${clipId}/${index}`, { method: "DELETE" });
    return r.ok;
  },
  clipSourceUrl: (clipId, index) => `/api/clip/${clipId}/${index}/source`,
  reframeInfo: (clipId, index) => jget(`/api/clip/${clipId}/${index}/reframe`),
  reframeClip: (clipId, index, keyframes) => jpost(`/api/clip/${clipId}/${index}/reframe`, { keyframes }),
  music: () => jget("/api/music"),
  uploadMusic: async (file) => {
    const fd = new FormData();
    fd.append("file", file);
    const r = await fetch("/api/music/upload", { method: "POST", body: fd });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d.detail || "Music upload failed.");
    return d; // { name, file }
  },
  uploadFont: async (file) => {
    const fd = new FormData();
    fd.append("file", file);
    const r = await fetch("/api/fonts/upload", { method: "POST", body: fd });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d.detail || "Font upload failed.");
    return d; // { family, file }
  },
  upload: async (file, onProgress) =>
    new Promise((resolve, reject) => {
      const fd = new FormData();
      fd.append("file", file);
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/upload");
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable && onProgress) onProgress(Math.round((e.loaded / e.total) * 100));
      };
      xhr.onload = () => {
        let d = {};
        try { d = JSON.parse(xhr.responseText); } catch {}
        if (xhr.status === 200 && d.upload_id) resolve(d);
        else reject(new Error(d.detail || "Upload failed."));
      };
      xhr.onerror = () => reject(new Error("Upload failed — network error."));
      xhr.send(fd);
    }),

  // -- TikTok direct-post ---------------------------------------------------
  videogenStatus: () => jget("/api/videogen/status"),
  videogenImage: async (file) => {
    const fd = new FormData();
    fd.append("file", file);
    const r = await fetch("/api/videogen/image", { method: "POST", body: fd });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(errorText(d, "Photo upload failed."));
    return d; // { image_id, width, height, url }
  },
  videogenInstall: () => jpost("/api/videogen/install", {}),
  videogenInstallCancel: () => jpost("/api/videogen/install/cancel", {}),
  videogenGenerate: (payload) => jpost("/api/videogen/generate", payload),
  videogenJob: (id) => jget(`/api/videogen/jobs/${id}`),
  videogenCancel: (id) => jpost(`/api/videogen/jobs/${id}/cancel`, {}),
  tiktokStatus: () => jget("/api/tiktok/status"),
  tiktokSaveApp: (client_key, client_secret) => jpost("/api/tiktok/app", { client_key, client_secret }),
  tiktokDeleteApp: async () => { await fetch("/api/tiktok/app", { method: "DELETE" }); },
  tiktokLoginStart: () => jpost("/api/tiktok/login/start", {}),
  tiktokLoginStatus: (state) => jget(`/api/tiktok/login/status/${encodeURIComponent(state)}`),
  tiktokDisconnect: async () => { await fetch("/api/tiktok/account", { method: "DELETE" }); },
  tiktokPostBatch: (clips, caption, privacy_level, captions) =>
    jpost("/api/tiktok/post-batch", { clips, caption, privacy_level, ...(captions ? { captions } : {}) }),
  seriesInfo: () => jget("/api/series/info"),
  seriesScript: (payload) => jpost("/api/series/script", payload),
  seriesGenerate: (payload) => jpost("/api/series/generate", payload),
  seriesRun: (id) => jget(`/api/series/runs/${id}`),
  seriesCancel: (id) => jpost(`/api/series/runs/${id}/cancel`, {}),
  tiktokPostBatchStatus: (id) => jget(`/api/tiktok/post-batch/${id}`),
  tiktokPostBatchCancel: (id) => jpost(`/api/tiktok/post-batch/${id}/cancel`, {}),
};

// Subscribe to a job's Server-Sent Events. Returns a close() fn.
export function streamProgress(jobId, onSnap, onError) {
  const es = new EventSource(`/api/progress/${jobId}`);
  es.onmessage = (ev) => {
    try { onSnap(JSON.parse(ev.data)); } catch {}
  };
  es.onerror = async () => {
    es.close();
    // Fall back to a one-shot result fetch so we don't lose the final state.
    try {
      const r = await fetch(`/api/result/${jobId}`);
      if (r.ok) { onSnap(await r.json()); return; }
    } catch {}
    if (onError) onError();
  };
  return () => es.close();
}
