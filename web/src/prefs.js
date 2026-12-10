// Small persisted user preferences (per browser, localStorage).

const HEIGHT_KEY = "cf-source-height";

// A 9:16 crop of a 16:9 video keeps only ~1/3 of the frame width, so the source
// resolution directly decides how sharp the clip is.
export const SOURCE_QUALITIES = [
  { value: 720, label: "720p", hint: "Fastest, smallest download. Vertical crops look soft." },
  { value: 1080, label: "1080p", hint: "Good for 16:9 output or square mode." },
  { value: 1440, label: "1440p (recommended)", hint: "Sharp vertical crops at a reasonable size." },
  { value: 2160, label: "4K", hint: "Sharpest result. Big downloads, slower rendering." },
];

export const DEFAULT_SOURCE_HEIGHT = 1440;

export function getSourceHeight() {
  try {
    const v = Number(localStorage.getItem(HEIGHT_KEY));
    if (SOURCE_QUALITIES.some((q) => q.value === v)) return v;
  } catch { /* storage unavailable */ }
  return DEFAULT_SOURCE_HEIGHT;
}

export function setSourceHeight(value) {
  try { localStorage.setItem(HEIGHT_KEY, String(value)); } catch { /* ignore */ }
}

// Remembered on/off switches (e.g. auto-reframe), per browser.
export function getFlag(key, fallback) {
  try {
    const v = localStorage.getItem(key);
    if (v === "1") return true;
    if (v === "0") return false;
  } catch { /* storage unavailable */ }
  return fallback;
}

export function setFlag(key, value) {
  try { localStorage.setItem(key, value ? "1" : "0"); } catch { /* ignore */ }
}
