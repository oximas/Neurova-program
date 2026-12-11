// Port of clean_en() from phase2_preprocessing.ipynb (section 1). Order of steps matters.
import { collapseWs, htmlUnescape, HTML_RE, URL_RE, WS } from "./pyText.js";

const NOT_AZ09_WS_RE = new RegExp(`[^a-z0-9${WS}]`, "gu");
const EN_REPEAT_RE = /([a-z])\1{2,}/gu;

export function cleanEnglish(input) {
  let t = htmlUnescape(String(input));
  t = t.replace(HTML_RE, " ").replace(URL_RE, " ");
  t = t.normalize("NFKD").replace(/\p{M}/gu, "");
  t = t.toLowerCase();
  t = t.replace(/[’'`´]/gu, "");
  t = t.replace(NOT_AZ09_WS_RE, " ");
  t = t.replace(EN_REPEAT_RE, "$1$1");
  return collapseWs(t);
}
