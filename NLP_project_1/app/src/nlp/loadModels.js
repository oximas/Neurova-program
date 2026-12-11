// Fetches the static JSON model files (no other network access) and caches them in module scope.
import { buildLemmaSets } from "./processEnglish.js";
import { buildTfidfModel } from "./tfidfModel.js";

const BASE = `${import.meta.env.BASE_URL}models/`;
const cache = new Map();   // file -> Promise

function fetchJson(file) {
  if (!cache.has(file)) {
    const p = fetch(BASE + file).then((r) => {
      if (!r.ok) throw new Error(`Could not load ${file} (HTTP ${r.status})`);
      return r.json();
    });
    p.catch(() => cache.delete(file));   // allow Retry after a failure
    cache.set(file, p);
  }
  return cache.get(file);
}

const state = { base: null, en: null };

/** Arabic model + stopwords + known English words: needed for language detection and Arabic analysis. */
export function loadBase() {
  if (!state.base) {
    state.base = Promise.all([fetchJson("ar_model.json"), fetchJson("stopwords.json"), fetchJson("known_en_words.json")])
      .then(([ar, sw, known]) => ({
        arModel: buildTfidfModel(ar),
        stopwords: { arSet: new Set(sw.ar), enSet: new Set(sw.en) },
        knownEn: new Set(known),
      }))
      .catch((e) => { state.base = null; throw e; });
  }
  return state.base;
}

/** English model + lemma map: large, loaded in the background or on demand. */
export function loadEnglish() {
  if (!state.en) {
    state.en = Promise.all([fetchJson("en_model.json"), fetchJson("en_lemma_map.json")])
      .then(([en, lemmaMap]) => {
        const { terms, known } = buildLemmaSets(lemmaMap, en.vocab);
        return { enModel: buildTfidfModel(en), enLemmaMap: lemmaMap, enKnownLemmas: known, enTerms: terms };
      })
      .catch((e) => { state.en = null; throw e; });
  }
  return state.en;
}

/** Start the background download of the English files after first paint. */
export function preloadEnglishWhenIdle(onReady) {
  const go = () => { loadEnglish().then((m) => onReady?.(m)).catch(() => {}); };
  if (typeof requestIdleCallback === "function") requestIdleCallback(go, { timeout: 3000 });
  else setTimeout(go, 300);
}
