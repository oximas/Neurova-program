// Port of process_ar() (phase2, section 2): stopwords -> drop 1-letter -> ISRI stem (alphabetic tokens only).
import { isAlpha, pySplit } from "./pyText.js";
import { isriStem } from "./isri.js";

/**
 * @param {string} textClean output of cleanArabic
 * @param {Set<string>} arStop
 * @param {Record<string,string>|null} stemMap optional lookup used first (only shipped if the ISRI port is not exact)
 */
export function processArabic(textClean, arStop, stemMap = null) {
  const out = [];
  for (const w of pySplit(textClean)) {
    if (arStop.has(w)) continue;
    const alpha = isAlpha(w);
    if (w.length === 1 && alpha) continue;   // Python len() counts code points; every kept char here is BMP
    if (!alpha) { out.push(w); continue; }
    out.push(stemMap && Object.prototype.hasOwnProperty.call(stemMap, w) ? stemMap[w] : isriStem(w));
  }
  return out.join(" ");
}
