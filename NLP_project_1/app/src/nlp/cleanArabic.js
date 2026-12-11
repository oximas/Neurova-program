// Port of clean_ar() from phase2_preprocessing.ipynb (section 1). Order of steps matters.
import { collapseWs, htmlUnescape, HTML_RE, URL_RE, WS } from "./pyText.js";

const AR_DIGIT_MAP = new Map();
"٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹".split("").forEach((c, i) => AR_DIGIT_MAP.set(c, "01234567890123456789"[i]));
const AR_DIGITS_RE = /[٠-٩۰-۹]/gu;

const TASHKEEL_RE = /[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]/gu;
const AR_LETTER_NORM = { "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ئ": "ي", "ؤ": "و", "ة": "ه" };
const AR_LETTER_NORM_RE = /[أإآٱىئؤة]/gu;
const AR_KEEP_RE = new RegExp(`[^\\u0621-\\u063A\\u0641-\\u064A0-9${WS}]`, "gu");
const AR_REPEAT_RE = /([\u0621-\u064A])\1{2,}/gu;

export function cleanArabic(input) {
  let t = String(input).normalize("NFKC");
  t = htmlUnescape(t);
  t = t.replace(HTML_RE, " ").replace(URL_RE, " ");
  t = t.replace(AR_DIGITS_RE, (c) => AR_DIGIT_MAP.get(c));
  t = t.replace(TASHKEEL_RE, "").replace(/\u0640/gu, "");
  t = t.replace(AR_LETTER_NORM_RE, (c) => AR_LETTER_NORM[c]);
  t = t.replace(AR_KEEP_RE, " ");
  t = t.replace(AR_REPEAT_RE, "$1");
  t = t.replace(/ا{2,}/gu, "ا");
  return collapseWs(t);
}
