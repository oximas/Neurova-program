// Small helpers that reproduce Python's str behaviour (the models were trained with Python).
import { ENTITIES, INVALID_CHARREFS, INVALID_CODEPOINT_RANGES } from "./htmlEntities.js";

// Python's str.isspace() / regex \s set (NOT the same as JS \s: it has \x1c-\x1f and \x85, no \ufeff).
export const WS = "\\t\\n\\v\\f\\r\\x1c-\\x1f \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
export const WS_RUN_RE = new RegExp(`[${WS}]+`, "gu");
const WS_EDGE_RE = new RegExp(`^[${WS}]+|[${WS}]+$`, "gu");
const WS_SPLIT_RE = new RegExp(`[${WS}]+`, "u");

/** re.sub(r"\s+", " ", t).strip() */
export function collapseWs(t) {
  return t.replace(WS_RUN_RE, " ").replace(WS_EDGE_RE, "");
}

/** str.split() : split on any whitespace, drop empties */
export function pySplit(s) {
  return s.split(WS_SPLIT_RE).filter(Boolean);
}

/** str.isalpha() */
export function isAlpha(s) {
  return /^\p{L}+$/u.test(s);
}

export const HTML_RE = /<[^>]+>/gu;
export const URL_RE = new RegExp(`https?://[^${WS}]+|www\\.[^${WS}]+`, "gu");

// ---- html.unescape (same algorithm as CPython's html module) --------------------------------
function isInvalidCodepoint(n) {
  for (const [a, b] of INVALID_CODEPOINT_RANGES) if (n >= a && n <= b) return true;
  return false;
}

const CHARREF_RE = /&(#[0-9]+;?|#[xX][0-9a-fA-F]+;?|[^\t\n\f <&#;]{1,32};?)/g;

function replaceCharref(match, s) {
  if (s[0] === "#") {
    const num = s[1] === "x" || s[1] === "X" ? parseInt(s.slice(2).replace(";", ""), 16) : parseInt(s.slice(1).replace(";", ""), 10);
    if (Object.prototype.hasOwnProperty.call(INVALID_CHARREFS, num)) return INVALID_CHARREFS[num];
    if ((num >= 0xd800 && num <= 0xdfff) || num > 0x10ffff) return "\uFFFD";
    if (isInvalidCodepoint(num)) return "";
    return String.fromCodePoint(num);
  }
  if (Object.prototype.hasOwnProperty.call(ENTITIES, s)) return ENTITIES[s];
  for (let x = s.length - 1; x > 1; x--) {
    const head = s.slice(0, x);
    if (Object.prototype.hasOwnProperty.call(ENTITIES, head)) return ENTITIES[head] + s.slice(x);
  }
  return "&" + s;
}

export function htmlUnescape(s) {
  if (!s.includes("&")) return s;
  return s.replace(CHARREF_RE, (m, g1) => replaceCharref(m, g1));
}
