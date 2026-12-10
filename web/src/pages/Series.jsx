import { useEffect, useRef, useState } from "react";
import { api } from "../api.js";
import { Icons } from "../components/Icons.jsx";
import TikTokPostPanel from "../components/TikTokPostPanel.jsx";
import PhotoPicker, { PhotoRights, photoPayload } from "../components/PhotoPicker.jsx";

const DRAFT_KEY = "cf-series-draft-v1";
const LANGUAGES = ["French", "English", "Spanish", "German", "Portuguese", "Italian", "Arabic"];
const blankScene = (seconds = 5) => ({ prompt: "", seconds, photo: null });
const blankEpisode = (seconds = 5) => ({ title: "", scenes: [blankScene(seconds)], make: true });

function loadDraft() {
  try { return JSON.parse(localStorage.getItem(DRAFT_KEY) || "null") || {}; } catch { return {}; }
}

function secondsOptions(max) {
  const opts = [];
  for (let n = 2; n <= Math.min(6, max); n += 1) opts.push(n);
  for (let n = 8; n <= max; n += 2) opts.push(n);
  return opts;
}

function fmtDuration(total) {
  const m = Math.floor(total / 60);
  return m > 0 ? `${m} min ${Math.round(total % 60)} s` : `${Math.round(total)} s`;
}

const STATUS_LABEL = { queued: "Waiting", generating: "Generating…", done: "Done", failed: "Failed", cancelled: "Cancelled" };

// Viral mini-series: write (or type) a script of numbered episodes that each end on a cliffhanger,
// generate them one after the other with a shared look and cast, and post them to TikTok as
// "Part 1/N", "Part 2/N"...
export default function Series({ goTo }) {
  const draft = useRef(loadDraft()).current;
  const [gen, setGen] = useState(null);        // /api/videogen/status
  const [info, setInfo] = useState(null);      // /api/series/info
  const [tracks, setTracks] = useState([]);

  const [premise, setPremise] = useState(draft.premise || "");
  const [genre, setGenre] = useState(draft.genre || "mystery");
  const [episodeCount, setEpisodeCount] = useState(draft.episodeCount || 6);
  const [scenesPer, setScenesPer] = useState(draft.scenesPer || 3);
  const [sceneSeconds, setSceneSeconds] = useState(draft.sceneSeconds || 5);
  const [language, setLanguage] = useState(draft.language || "French");
  const [notes, setNotes] = useState(draft.notes || "");

  const [title, setTitle] = useState(draft.title || "");
  const [style, setStyle] = useState(draft.style || "");
  const [episodes, setEpisodes] = useState(draft.episodes || []);

  const [quality, setQuality] = useState(draft.quality || "standard");
  const [episodeContinuity, setEpisodeContinuity] = useState(draft.episodeContinuity ?? true);
  const [continuity, setContinuity] = useState(draft.continuity ?? true);
  const [badge, setBadge] = useState(draft.badge ?? true);
  const [badgeTemplate, setBadgeTemplate] = useState(draft.badgeTemplate || "PARTIE {n}/{total}");
  const [music, setMusic] = useState(draft.music || "");
  const [photoRights, setPhotoRights] = useState(false);

  const [writing, setWriting] = useState(false);
  const [error, setError] = useState("");
  const [run, setRun] = useState(null);
  const [busy, setBusy] = useState(false);
  const timer = useRef(null);
  const alive = useRef(true);

  useEffect(() => {
    alive.current = true;
    api.videogenStatus().then((s) => alive.current && setGen(s)).catch(() => {});
    api.seriesInfo().then((i) => alive.current && setInfo(i)).catch(() => setInfo({ llm: null, genres: [] }));
    api.music().then((m) => alive.current && setTracks(m.tracks || m || [])).catch(() => {});
    return () => { alive.current = false; clearTimeout(timer.current); };
  }, []);

  // Keep the script across reloads (only the text, never generated videos).
  useEffect(() => {
    try {
      localStorage.setItem(DRAFT_KEY, JSON.stringify({
        premise, genre, episodeCount, scenesPer, sceneSeconds, language, notes, title, style, episodes,
        quality, episodeContinuity, continuity, badge, badgeTemplate, music,
      }));
    } catch { /* storage unavailable: fine */ }
  }, [premise, genre, episodeCount, scenesPer, sceneSeconds, language, notes, title, style, episodes,
    quality, episodeContinuity, continuity, badge, badgeTemplate, music]);

  const eng = gen ? (gen.engines.find((e) => e.id === gen.default_engine) || gen.engine) : null;

  async function writeScript() {
    setError(""); setWriting(true);
    try {
      const out = await api.seriesScript({
        premise, genre, episodes: Number(episodeCount), scenes_per_episode: Number(scenesPer),
        scene_seconds: Number(sceneSeconds), dialogue_language: language, notes, engine: eng.id,
      });
      setTitle(out.title); setStyle(out.style);
      setEpisodes(out.episodes.map((e) => ({ ...e, make: true })));
    } catch (e) { setError(e.message); }
    setWriting(false);
  }

  const setEp = (i, patch) => setEpisodes((all) => all.map((e, j) => (j === i ? { ...e, ...patch } : e)));
  const setScene = (i, k, patch) => setEp(i, { scenes: episodes[i].scenes.map((s, j) => (j === k ? { ...s, ...patch } : s)) });

  function follow(runId) {
    setBusy(true);
    const poll = async () => {
      try {
        const snap = await api.seriesRun(runId);
        if (!alive.current) return;
        setRun(snap);
        if (snap.status === "done") { setBusy(false); return; }
      } catch { /* keep trying */ }
      timer.current = setTimeout(poll, 2000);
    };
    poll();
  }

  async function generate() {
    setError(""); setRun(null);
    const only = episodes.map((e, i) => (e.make ? i + 1 : null)).filter(Boolean);
    if (only.length === 0) { setError("Select at least one episode."); return; }
    const hasPhoto = episodes.some((e, i) => e.make && e.scenes.some((s) => s.photo));
    if (hasPhoto && !photoRights) { setError("Tick the box confirming you have the right to use the photo(s)."); return; }
    const bad = episodes.findIndex((e, i) => e.make && e.scenes.some((s) => s.prompt.trim().length < 3));
    if (bad >= 0) { setError(`Episode ${bad + 1} has an empty scene.`); return; }
    setBusy(true);
    try {
      const { run_id } = await api.seriesGenerate({
        title: title.trim() || "Mini-series", style, quality, engine: eng.id, only,
        continuity, episode_continuity: episodeContinuity, badge, badge_template: badgeTemplate,
        music: music || null, photo_rights: photoRights,
        episodes: episodes.map((e) => ({
          title: e.title,
          scenes: e.scenes.map((s) => ({ prompt: s.prompt, seconds: Number(s.seconds), image: photoPayload(s.photo) })),
        })),
      });
      follow(run_id);
    } catch (e) { setBusy(false); setError(e.message); }
  }

  if (!gen || !info) return <div className="empty">Loading…</div>;

  if (!gen.installed) {
    return (
      <div className="card">
        <div className="card-h"><h2><Icons.series /> Viral mini-series</h2></div>
        <div className="note" style={{ marginTop: 0 }}>
          Mini-series are made with the local AI video generator, which still needs its one-time setup.
        </div>
        <button className="btn btn-primary" style={{ marginTop: 10 }} onClick={() => goTo("generate")}>Open AI Video to set it up</button>
      </div>
    );
  }

  const choices = secondsOptions(eng.max_seconds);
  const selected = episodes.filter((e) => e.make);
  const totalSeconds = selected.reduce((t, e) => t + e.scenes.reduce((a, s) => a + Number(s.seconds), 0), 0);
  const running = busy && run && run.status !== "done";
  const finished = (run?.items || []).filter((i) => i.status === "done" && i.clip);
  const postItems = finished.map((i) => ({
    clip_id: i.clip.clip_id, index: 0, url: i.clip.url, filename: i.clip.filename,
    title: episodes[i.episode - 1]?.title || i.clip.title, n: i.episode, total: run.total,
  }));

  return (
    <>
      <div className="card">
        <div className="card-h"><h2><Icons.series /> The idea</h2><span className="hint">{eng.label}</span></div>
        <label className="fieldlabel">Premise — who, what happens, what is at stake</label>
        <textarea
          className="title-area" rows={4} value={premise} disabled={writing || running}
          onChange={(e) => setPremise(e.target.value)}
          placeholder="e.g. A night-shift nurse notices the same patient is admitted every full moon — and never ages."
        />
        <div className="row" style={{ flexWrap: "wrap", marginTop: 12, gap: 14 }}>
          <label className="note" style={{ margin: 0 }}>Genre{" "}
            <select value={genre} disabled={writing || running} onChange={(e) => setGenre(e.target.value)}>
              {info.genres.map((g) => <option key={g.id} value={g.id}>{g.label}</option>)}
            </select>
          </label>
          <label className="note" style={{ margin: 0 }}>Episodes{" "}
            <input type="number" min="1" max="20" style={{ width: 64 }} value={episodeCount} disabled={writing || running} onChange={(e) => setEpisodeCount(e.target.value)} />
          </label>
          <label className="note" style={{ margin: 0 }}>Scenes each{" "}
            <select value={scenesPer} disabled={writing || running} onChange={(e) => setScenesPer(e.target.value)}>
              {[1, 2, 3, 4, 5, 6].map((n) => <option key={n} value={n}>{n}</option>)}
            </select>
          </label>
          <label className="note" style={{ margin: 0 }}>Scene length{" "}
            <select value={sceneSeconds} disabled={writing || running} onChange={(e) => setSceneSeconds(e.target.value)}>
              {choices.map((n) => <option key={n} value={n}>{n} s</option>)}
            </select>
          </label>
          <label className="note" style={{ margin: 0 }}>Dialogue{" "}
            <select value={language} disabled={writing || running} onChange={(e) => setLanguage(e.target.value)}>
              {LANGUAGES.map((l) => <option key={l} value={l}>{l}</option>)}
            </select>
          </label>
        </div>
        <details style={{ marginTop: 12 }}>
          <summary className="note" style={{ cursor: "pointer" }}>Extra instructions for the writer (optional)</summary>
          <textarea className="title-area" rows={2} value={notes} disabled={writing || running} onChange={(e) => setNotes(e.target.value)}
            placeholder="Tone, characters you want, an ending to aim for, things to avoid…" />
        </details>
        <div className="row" style={{ marginTop: 14, flexWrap: "wrap" }}>
          <button className="btn btn-primary" disabled={writing || running || premise.trim().length < 10 || !info.llm} onClick={writeScript}>
            {writing && <span className="spinner" />}{writing ? "Writing the script…" : "Write the script with AI"}
          </button>
          <button className="btn btn-ghost" disabled={writing || running}
            onClick={() => { setEpisodes((all) => [...all, blankEpisode(Number(sceneSeconds))]); }}>
            <Icons.create /> Add an episode by hand
          </button>
        </div>
        <div className="note">
          {info.llm
            ? <>The script is written locally by <b>{info.llm}</b> (Ollama) — hook in the first seconds, a cliffhanger at the end of every episode, a twist in the last one. It can take a minute or two.</>
            : <>No local language model found. Install <a href="https://ollama.com" target="_blank" rel="noreferrer">Ollama</a> and a model (e.g. <code>ollama pull qwen3</code>) to have the script written for you, or add the episodes by hand.</>}
        </div>
      </div>

      {error && <div className="error">{error}</div>}

      {episodes.length > 0 && (
        <div className="card">
          <div className="card-h"><h2>Script</h2><span className="hint">{episodes.length} episode{episodes.length === 1 ? "" : "s"}</span></div>
          <label className="fieldlabel">Series title</label>
          <input type="text" value={title} disabled={running} onChange={(e) => setTitle(e.target.value)} />
          <label className="fieldlabel">Look &amp; characters — added before every scene so everyone stays recognisable</label>
          <textarea className="title-area" rows={5} value={style} disabled={running} onChange={(e) => setStyle(e.target.value)}
            placeholder="e.g. Cinematic, desaturated teal tones, 35mm. MARA: 30, short black hair, yellow raincoat, tired eyes. The lighthouse: weathered white tower on black rocks, always stormy." />

          {episodes.map((ep, i) => (
            <details key={i} open={i === 0} style={{ marginTop: 14, borderTop: "1px solid var(--line)", paddingTop: 12 }}>
              <summary style={{ cursor: "pointer", fontWeight: 600 }}>
                Part {i + 1}{ep.title ? ` — ${ep.title}` : ""}
                <span className="note" style={{ marginLeft: 8 }}>
                  {ep.scenes.length} scene{ep.scenes.length === 1 ? "" : "s"} · {ep.scenes.reduce((a, s) => a + Number(s.seconds), 0)} s
                </span>
              </summary>
              <label className="checkrow">
                <input type="checkbox" checked={ep.make} disabled={running} onChange={(e) => setEp(i, { make: e.target.checked })} />
                <span>Make this episode</span>
              </label>
              <label className="fieldlabel">Episode title</label>
              <input type="text" value={ep.title} disabled={running} onChange={(e) => setEp(i, { title: e.target.value })} />
              {ep.scenes.map((sc, k) => (
                <div key={k} style={{ marginTop: 10 }}>
                  <label className="fieldlabel">Scene {k + 1}</label>
                  <textarea className="title-area" rows={4} value={sc.prompt} disabled={running} onChange={(e) => setScene(i, k, { prompt: e.target.value })} />
                  {eng.start_image && (
                    <PhotoPicker value={sc.photo} disabled={running} onChange={(photo) => setScene(i, k, { photo })} />
                  )}
                  <div className="row" style={{ justifyContent: "space-between", marginTop: 4 }}>
                    <label className="note" style={{ margin: 0 }}>Length{" "}
                      <select value={sc.seconds} disabled={running} onChange={(e) => setScene(i, k, { seconds: e.target.value })}>
                        {choices.map((n) => <option key={n} value={n}>{n} s</option>)}
                      </select>
                    </label>
                    {ep.scenes.length > 1 && !running && (
                      <button className="btn btn-ghost" onClick={() => setEp(i, { scenes: ep.scenes.filter((_, j) => j !== k) })}><Icons.x /> Remove scene</button>
                    )}
                  </div>
                </div>
              ))}
              <div className="row" style={{ marginTop: 8 }}>
                {ep.scenes.length < 8 && !running && (
                  <button className="btn btn-ghost" onClick={() => setEp(i, { scenes: [...ep.scenes, blankScene(Number(sceneSeconds))] })}><Icons.create /> Add a scene</button>
                )}
                {!running && (
                  <button className="btn btn-ghost" onClick={() => setEpisodes((all) => all.filter((_, j) => j !== i))}><Icons.x /> Remove episode</button>
                )}
              </div>
            </details>
          ))}
        </div>
      )}

      {episodes.length > 0 && (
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
          <div className="note">Try Draft on one episode first: it is much faster and shows whether the look and the story work.</div>

          {eng.start_image && (
            <label className="checkrow">
              <input type="checkbox" checked={episodeContinuity} disabled={running} onChange={(e) => setEpisodeContinuity(e.target.checked)} />
              <span><b>Continue each episode from the previous one</b> — its first scene starts from the last frame of the episode before (smoother story, same place and people).</span>
            </label>
          )}
          <label className="checkrow">
            <input type="checkbox" checked={continuity} disabled={running} onChange={(e) => setContinuity(e.target.checked)} />
            <span><b>Keep the same look between scenes</b> of an episode.</span>
          </label>
          <label className="checkrow">
            <input type="checkbox" checked={badge} disabled={running} onChange={(e) => setBadge(e.target.checked)} />
            <span><b>Show the part number</b> at the top of every episode.</span>
          </label>
          {badge && (
            <input type="text" style={{ marginTop: 6 }} value={badgeTemplate} disabled={running} onChange={(e) => setBadgeTemplate(e.target.value)}
              title="{n} = part number, {total} = number of parts" />
          )}
          {episodes.some((e) => e.scenes.some((s) => s.photo)) && <PhotoRights checked={photoRights} onChange={setPhotoRights} disabled={running} />}
          <label className="fieldlabel">Background music (optional, mixed under the model's sound)</label>
          <select value={music} disabled={running} onChange={(e) => setMusic(e.target.value)}>
            <option value="">No music</option>
            {tracks.map((t) => <option key={t.file} value={t.file}>{t.name}</option>)}
          </select>

          <button className="btn btn-primary btn-block" style={{ marginTop: 16 }} disabled={running || selected.length === 0} onClick={generate}>
            {running && <span className="spinner" />}
            {running ? "Generating the series…" : `Generate ${selected.length} episode${selected.length === 1 ? "" : "s"} (${fmtDuration(totalSeconds)} of video)`}
          </button>
          <div className="note">Episodes are generated one after the other on your GPU. You can leave this page; come back to follow progress.</div>
        </div>
      )}

      {run && (
        <div className="card">
          <div className="card-h"><h2>{run.title}</h2>
            {running && <button className="btn btn-cancel" style={{ margin: 0 }} onClick={() => api.seriesCancel(run.id)}>Cancel</button>}
          </div>
          {run.items.map((it) => (
            <div key={it.episode} style={{ padding: "8px 0", borderBottom: "1px solid var(--line)" }}>
              <div className="row" style={{ justifyContent: "space-between" }}>
                <span>Part {it.episode}{it.title ? ` — ${it.title}` : ""}</span>
                <span className="note" style={{ margin: 0, color: it.status === "failed" ? "var(--danger)" : undefined }}>
                  {it.status === "generating" && <span className="spinner" />}{STATUS_LABEL[it.status] || it.status}
                </span>
              </div>
              {it.status === "generating" && (
                <>
                  <div className="track" style={{ marginTop: 6 }}>
                    <div className="fill" style={{
                      width: `${Math.round((it.download?.needed ? Math.min(1, it.download.downloaded_gb / it.download.total_gb) : it.progress) * 100)}%`,
                    }} />
                  </div>
                  <div className="note" style={{ margin: "4px 0 0" }}>
                    {it.download?.needed ? `Downloading the model: ${it.download.downloaded_gb} / ${it.download.total_gb} GB (one time only)` : it.message}
                    {it.scene_count > 1 && !it.download?.needed ? ` — scene ${it.scene}/${it.scene_count}` : ""}
                  </div>
                </>
              )}
              {it.status === "failed" && <div className="error" style={{ whiteSpace: "pre-wrap" }}>{it.error}</div>}
            </div>
          ))}
        </div>
      )}

      {finished.length > 0 && (
        <>
          <div className="card">
            <div className="card-h"><h2>Episodes</h2><span className="hint">Saved in the Library</span></div>
            <div className="clips">
              {finished.map((it) => (
                <div className="clip" key={it.episode}>
                  <video src={it.clip.url} controls loop preload="metadata" />
                  <div className="meta">
                    <h3>Part {it.episode}{episodes[it.episode - 1]?.title ? ` — ${episodes[it.episode - 1].title}` : ""}</h3>
                    <div className="acts"><a href={it.clip.url} download={it.clip.filename}>Download</a></div>
                  </div>
                </div>
              ))}
            </div>
          </div>
          <TikTokPostPanel items={postItems} template seriesTitle={run.title}
            defaultCaption={"{series} — Part {n}/{total} #miniseries #fyp"} />
          <div className="note">Episodes are posted in order, Part 1 first, labelled “AI-generated” on TikTok.</div>
        </>
      )}
    </>
  );
}
