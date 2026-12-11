// Port of process_en() (phase2, section 2) with the browser lemma fallback described in spec 7.2.
// Training used POS-tagging + WordNet, which cannot run in a browser, so lemmas come from a lookup table
// learned from the training data (en_lemma_map.json) plus suffix rules for unseen words.
import { isAlpha, pySplit } from "./pyText.js";

/**
 * Build the two lookup sets from the loaded files.
 *   terms  = unigram terms of the English model (these are already lemmas: the model was trained on lemmatized text)
 *   known  = terms + all lemma-map values ("known lemma/term" of spec 7.2)
 */
export function buildLemmaSets(lemmaMap, enVocab) {
  const terms = new Set();
  for (const term of enVocab) if (!term.includes(" ")) terms.add(term);
  const known = new Set(terms);
  for (const lemma of Object.values(lemmaMap)) known.add(lemma);
  return { terms, known };
}

const RULES = [
  (w) => (w.endsWith("ies") ? w.slice(0, -3) + "y" : null),
  (w) => (w.endsWith("es") ? w.slice(0, -2) : null),
  (w) => (w.endsWith("s") ? w.slice(0, -1) : null),
  (w) => (w.endsWith("ed") ? w.slice(0, -2) : null),
  (w) => (w.endsWith("ing") ? w.slice(0, -3) : null),
  (w) => (w.endsWith("ing") ? w.slice(0, -3) + "e" : null),
  (w) => (w.endsWith("ed") ? w.slice(0, -2) + "e" : null),
];

export function lemmatize(token, lemmaMap, knownLemmas, terms) {
  if (Object.prototype.hasOwnProperty.call(lemmaMap, token)) return lemmaMap[token];   // 1. learned lookup
  // Guard (change vs. spec 7.2): the lookup only stores words whose lemma differs from the word, so a word that is
  // absent from it may simply be one the lemmatizer left alone ("thing", "nothing", "yes"). If it is already a term
  // of the model it is a lemma: keep it instead of suffix-stripping it ("thing" -> "th").
  if (terms.has(token)) return token;
  for (const rule of RULES) {
    const cand = rule(token);
    if (cand && cand !== token && knownLemmas.has(cand)) return cand;
  }
  return token;
}

/**
 * @param {string} textClean output of cleanEnglish
 * @param {Set<string>} enStop
 * @param {Record<string,string>} lemmaMap
 * @param {Set<string>} knownLemmas
 * @param {Set<string>} terms
 */
export function processEnglish(textClean, enStop, lemmaMap, knownLemmas, terms) {
  const out = [];
  for (const w of pySplit(textClean)) {
    if (enStop.has(w)) continue;
    if (w.length === 1 && isAlpha(w)) continue;
    out.push(lemmatize(w, lemmaMap, knownLemmas, terms));
  }
  return out.join(" ");
}
