// Port of detect_language() from phase3_models.ipynb (section 5). Rule-based, no model.
const AR_LET = /[\u0621-\u064A]/gu;
const LAT_LET = /[A-Za-z]/gu;

/**
 * @param {string} text
 * @param {Set<string>} knownEn words that appear >= 25 times in the English training reviews
 * @returns {"english"|"arabic"|"other"}
 */
export function detectLanguage(text, knownEn, knownShare = 0.6) {
  const s = String(text);
  const a = (s.match(AR_LET) ?? []).length;
  const l = (s.match(LAT_LET) ?? []).length;
  if (a + l === 0) return "other";
  const arShare = a / (a + l);
  if (arShare >= 0.9 && a >= 2) return "arabic";
  if (arShare <= 0.1 && l >= 2) {
    const s2 = s.toLowerCase().replace(/[’'`]/gu, "");
    const toks = (s2.match(/[a-z0-9]+/gu) ?? []).filter((t) => t.length > 1 && !/^[0-9]+$/.test(t));
    if (toks.length === 0) return "other";
    let known = 0;
    for (const t of toks) if (/^[a-z]+$/.test(t) && knownEn.has(t)) known++;
    return known / toks.length >= knownShare ? "english" : "other";
  }
  return "other";
}
