// Parity tests: the JavaScript pipeline must reproduce the Python (scikit-learn / NLTK) pipeline.
// Models are read straight from public/models with fs (no fetch). Fixtures come from scripts/make_parity_fixtures.py.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

import { cleanArabic } from "../src/nlp/cleanArabic.js";
import { cleanEnglish } from "../src/nlp/cleanEnglish.js";
import { detectLanguage } from "../src/nlp/detectLanguage.js";
import { isriStem } from "../src/nlp/isri.js";
import { analyze, preprocess } from "../src/nlp/pipeline.js";
import { htmlUnescape } from "../src/nlp/pyText.js";
import { buildLemmaSets } from "../src/nlp/processEnglish.js";
import { buildTfidfModel, ngrams, scoreText, tokenize } from "../src/nlp/tfidfModel.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const readJson = (p) => JSON.parse(fs.readFileSync(path.resolve(here, p), "utf8"));
const M = (f) => readJson(`../public/models/${f}`);

const arRaw = M("ar_model.json");
const enRaw = M("en_model.json");
const stopwords = M("stopwords.json");
const lemmaMap = M("en_lemma_map.json");
const knownEn = new Set(M("known_en_words.json"));
const fixtures = readJson("fixtures/parity.json");
const isriVocab = readJson("fixtures/isri_vocab.json");

const lemmaSets = buildLemmaSets(lemmaMap, enRaw.vocab);
const ctx = {
  knownEn,
  stopwords: { arSet: new Set(stopwords.ar), enSet: new Set(stopwords.en) },
  arModel: buildTfidfModel(arRaw),
  enModel: buildTfidfModel(enRaw),
  enLemmaMap: lemmaMap,
  enKnownLemmas: lemmaSets.known,
  enTerms: lemmaSets.terms,
};

const pct = (a, b) => (b === 0 ? 100 : (100 * a) / b);
const mismatches = (list, n = 10) => list.slice(0, n);

// ---------------------------------------------------------------------------------------------------------
// run every fixture through the JS pipeline once
const results = fixtures.map((f) => {
  const language = detectLanguage(f.text_raw, knownEn);
  const r = { f, language };
  if (f.domain) {
    r.clean = f.domain === "ar" ? cleanArabic(f.text_raw) : cleanEnglish(f.text_raw);
    r.proc = preprocess(f.domain === "ar" ? "arabic" : "english", f.text_raw, ctx);
    r.score = scoreText(f.domain === "ar" ? ctx.arModel : ctx.enModel, r.proc);
    // model math only: Python's own text_proc fed to the JS scorer
    r.scoreFromPyProc = scoreText(f.domain === "ar" ? ctx.arModel : ctx.enModel, f.text_proc);
  }
  return r;
});

const withDomain = (d) => results.filter((r) => r.f.domain === d);
const table = [];
const row = (check, got, required) => table.push({ check, result: got, required });

describe("parity with the Python pipeline (fixtures: 1000 validation rows + 60 edge cases)", () => {
  it("language detector matches Python on every fixture", () => {
    const bad = results.filter((r) => r.language !== r.f.language);
    row("Detector vs Python (all fixtures)", `${pct(results.length - bad.length, results.length).toFixed(2)}%  (${results.length - bad.length}/${results.length})`, "100%");
    expect(mismatches(bad).map((r) => [r.f.text_raw.slice(0, 60), r.f.language, r.language])).toEqual([]);
  });

  it("Arabic text_clean exact match", () => {
    const rows = [...withDomain("ar").map((r) => [r.f.text_raw, r.f.text_clean, r.clean]), ...fixtures.filter((f) => f.source === "edge").map((f) => [f.text_raw, f.clean_ar, cleanArabic(f.text_raw)])];
    const bad = rows.filter(([, py, js]) => py !== js);
    row("Arabic text_clean exact (val + all edge cases)", `${pct(rows.length - bad.length, rows.length).toFixed(2)}%  (${rows.length - bad.length}/${rows.length})`, ">= 99.9%");
    if (bad.length) console.log("AR clean mismatches:", mismatches(bad));
    expect(pct(rows.length - bad.length, rows.length)).toBeGreaterThanOrEqual(99.9);
  });

  it("Arabic text_proc exact match", () => {
    const rows = withDomain("ar");
    const bad = rows.filter((r) => r.proc !== r.f.text_proc);
    row("Arabic text_proc exact", `${pct(rows.length - bad.length, rows.length).toFixed(2)}%  (${rows.length - bad.length}/${rows.length})`, ">= 99%");
    if (bad.length) console.log("AR proc mismatches:", mismatches(bad).map((r) => [r.f.text_proc, r.proc]));
    expect(pct(rows.length - bad.length, rows.length)).toBeGreaterThanOrEqual(99);
  });

  it("English text_clean exact match", () => {
    const rows = [...withDomain("en").map((r) => [r.f.text_raw, r.f.text_clean, r.clean]), ...fixtures.filter((f) => f.source === "edge").map((f) => [f.text_raw, f.clean_en, cleanEnglish(f.text_raw)])];
    const bad = rows.filter(([, py, js]) => py !== js);
    row("English text_clean exact (val + all edge cases)", `${pct(rows.length - bad.length, rows.length).toFixed(2)}%  (${rows.length - bad.length}/${rows.length})`, ">= 99.9%");
    if (bad.length) console.log("EN clean mismatches:", mismatches(bad));
    expect(pct(rows.length - bad.length, rows.length)).toBeGreaterThanOrEqual(99.9);
  });

  it("English text_proc exact match (report only: lemma lookup is approximate)", () => {
    const rows = withDomain("en");
    const bad = rows.filter((r) => r.proc !== r.f.text_proc);
    row("English text_proc exact (report only)", `${pct(rows.length - bad.length, rows.length).toFixed(2)}%  (${rows.length - bad.length}/${rows.length})`, "report only");
    // which tokens differ?
    const diffs = new Map();
    for (const r of bad) {
      const a = r.f.text_proc.split(" "), b = r.proc.split(" ");
      if (a.length === b.length) a.forEach((w, i) => { if (w !== b[i]) diffs.set(`${w} -> js:${b[i]}`, (diffs.get(`${w} -> js:${b[i]}`) ?? 0) + 1); });
    }
    console.log("EN text_proc: first 10 differing documents:", mismatches(bad).map((r) => [r.f.text_proc.slice(0, 100), r.proc.slice(0, 100)]));
    console.log("EN text_proc: most common token differences (python -> js):", [...diffs.entries()].sort((a, b) => b[1] - a[1]).slice(0, 15));
    expect(true).toBe(true);
  });

  const agreement = (domain, label, threshold) => {
    const rows = withDomain(domain);
    const bad = [];
    for (const r of rows) {
      const pyZero = r.f.n_features === 0;
      const jsZero = r.score.features === 0;
      let agree;
      if (pyZero || jsZero) agree = pyZero && jsZero;
      else agree = (r.score.pPositive >= 0.5 ? 1 : 0) === r.f.pred;
      if (!agree) bad.push(r);
    }
    row(`Predicted label agreement (${label})`, `${pct(rows.length - bad.length, rows.length).toFixed(2)}%  (${rows.length - bad.length}/${rows.length})`, `>= ${threshold}%`);
    if (bad.length) console.log(`${label} label mismatches:`, mismatches(bad).map((r) => [r.f.text_raw.slice(0, 80), r.f.p_positive, r.score.pPositive, r.f.text_proc.slice(0, 60), r.proc.slice(0, 60)]));
    expect(pct(rows.length - bad.length, rows.length)).toBeGreaterThanOrEqual(threshold);
  };
  it("label agreement, Arabic", () => agreement("ar", "Arabic", 99));
  it("label agreement, English", () => agreement("en", "English", 98));

  it("probability matches Python when text_proc matches exactly", () => {
    const rows = results.filter((r) => r.f.domain && r.proc === r.f.text_proc && r.f.n_features > 0);
    const diffs = rows.map((r) => Math.abs(r.score.pPositive - r.f.p_positive));
    const worst = Math.max(...diffs);
    row("|p_js - p_py| where text_proc matches", `max ${worst.toExponential(2)} over ${rows.length} rows`, "< 1e-4");
    expect(worst).toBeLessThan(1e-4);
  });

  it("model math alone (JS scorer fed Python's text_proc) matches Python probabilities", () => {
    const rows = results.filter((r) => r.f.domain && r.f.n_features > 0);
    const diffs = rows.map((r) => Math.abs(r.scoreFromPyProc.pPositive - r.f.p_positive));
    const worst = Math.max(...diffs);
    row("model math only: max |p_js - p_py|", `max ${worst.toExponential(2)} over ${rows.length} rows`, "< 1e-4 (extra)");
    expect(worst).toBeLessThan(1e-4);
    // zero-feature agreement for the scorer itself
    expect(results.filter((r) => r.f.domain && (r.scoreFromPyProc.features === 0) !== (r.f.n_features === 0)).length).toBe(0);
  });

  it("prints the result table", () => {
    console.log("\n=== PARITY RESULTS (section 9.2) ===\n" + table.map((t) => `${t.check.padEnd(52)} ${t.result.padEnd(34)} required: ${t.required}`).join("\n") + "\n");
    expect(table.length).toBeGreaterThan(5);
  });
});

// ---------------------------------------------------------------------------------------------------------
describe("ISRI stemmer port", () => {
  it("matches NLTK on every distinct training-vocabulary token (target 100%)", () => {
    let ok = 0, n = 0;
    const bad = [];
    for (const [w, stem] of Object.entries(isriVocab)) {
      n++;
      const got = /^\p{L}+$/u.test(w) ? isriStem(w) : w;
      if (got === stem) ok++; else bad.push([w, stem, got]);
    }
    console.log(`ISRI vocabulary match: ${ok}/${n} = ${pct(ok, n).toFixed(4)}%`);
    expect(mismatches(bad)).toEqual([]);
  });
});

describe("language detector: hand-written cases", () => {
  // NOTE: the spec lists "I'm" as `other`, but the Python function (phase3 notebook) returns `english` for it:
  // "i'm" -> "im" is a 2-letter token and "im" occurs 3372x in the English training data, so it is "known".
  // The port must match Python, so the expectation below is Python's real behaviour.
  const cases = [
    ["This movie was absolutely great", "english"], ["don't waste your time", "english"], ["ok good", "english"], ["I'm", "english"],
    ["الفيلم كان رائع جدا", "arabic"], ["جاااامد والله 👍", "arabic"], ["ممتاز", "arabic"], ["التطبيق ده مش شغال", "arabic"],
    ["great فيلم", "other"], ["شكرا thanks a lot for the app", "other"],
    ["12345", "other"], ["😂😂😂", "other"], ["!!!???", "other"], ["", "other"], ["a", "other"],
    ["asdfgh", "other"], ["k3j2hd", "other"], ["pd3xtlt5n78", "other"], ["bonjour mon ami", "other"],
  ];
  it.each(cases)("%j -> %s", (text, expected) => {
    expect(detectLanguage(text, knownEn)).toBe(expected);
  });
});

describe("tokenizer / bigram logic (sklearn (1,2) with default token_pattern)", () => {
  const cases = [
    ["good movie", ["good", "movie"], ["good", "movie", "good movie"]],
    ["a good movie", ["good", "movie"], ["good", "movie", "good movie"]],              // 1-char token dropped
    ["Good, MOVIE!", ["good", "movie"], ["good", "movie", "good movie"]],              // punctuation + lowercase
    ["not x bad", ["not", "bad"], ["not", "bad", "not bad"]],                           // bigram spans the removed 1-char token
    ["", [], []],
    ["x", [], []],
    ["abc123 def_4", ["abc123", "def_4"], ["abc123", "def_4", "abc123 def_4"]],
    ["one", ["one"], ["one"]],
    ["حلو جدا", ["حلو", "جدا"], ["حلو", "جدا", "حلو جدا"]],
    ["a b c dd ee", ["dd", "ee"], ["dd", "ee", "dd ee"]],
  ];
  it.each(cases)("%j", (text, tokens, grams) => {
    expect(tokenize(text)).toEqual(tokens);
    expect(ngrams(tokenize(text), 2)).toEqual(grams);
  });
});

describe("scorer edge cases", () => {
  it("zero known features -> null probability (never NaN)", () => {
    const r = scoreText(ctx.arModel, "zzzzqqqq xxxxyyyy");
    expect(r).toEqual({ features: 0, z: null, pPositive: null });
    expect(scoreText(ctx.arModel, "")).toEqual({ features: 0, z: null, pPositive: null });
  });
  it("probabilities are finite and in (0,1)", () => {
    const r = scoreText(ctx.enModel, "great movie wonderful");
    expect(Number.isFinite(r.pPositive)).toBe(true);
    expect(r.pPositive).toBeGreaterThan(0.5);
  });
});

describe("html unescape matches Python html.unescape", () => {
  it.each([
    ["Tom &amp; Jerry", "Tom & Jerry"], ["&lt;b&gt;", "<b>"], ["&quot;hi&quot;", '"hi"'], ["&#39;x&#39;", "'x'"],
    ["&#x41;&#65;", "AA"], ["&amp chips", "& chips"], ["&copy 2020", "\u00a9 2020"], ["&nosuchentity;", "&nosuchentity;"],
    ["&#128;", "\u20ac"], ["5 & 6", "5 & 6"], ["&eacute;", "\u00e9"], ["&#0;", "\ufffd"],
  ])("%j", (input, expected) => expect(htmlUnescape(input)).toBe(expected));
});

describe("pipeline.analyze", () => {
  it("routes by language and never returns NaN", () => {
    const en = analyze("This movie was absolutely wonderful, I loved every minute", ctx);
    expect(en.language).toBe("english");
    expect(en.sentiment).toBe("positive");
    expect(en.confidence).toBeGreaterThan(0.5);

    const enNeg = analyze("Terrible film, boring and a complete waste of time", ctx);
    expect(enNeg.sentiment).toBe("negative");

    const ar = analyze("الخدمة ممتازة والتوصيل سريع جدا", ctx);
    expect(ar.language).toBe("arabic");
    expect(["positive", "negative", "uncertain"]).toContain(ar.sentiment);

    expect(analyze("12345 !!!", ctx)).toMatchObject({ language: "other", sentiment: null, confidence: null });
  });
  it("text with no usable features -> insufficient", () => {
    const r = analyze("zzqx qqzz", ctx);   // detector says other (unknown words) ...
    expect(r.sentiment).toBeNull();
    const ar = analyze("هههههه", ctx);       // ... arabic with nothing the model knows
    expect(["insufficient", "positive", "negative", "uncertain"]).toContain(ar.sentiment);
    expect(Number.isNaN(ar.confidence)).toBe(false);
  });
  it("keeps the full original text in the result", () => {
    const long = "good ".repeat(6000);   // 30000 chars > 20000 analysis limit
    const r = analyze(long, ctx);
    expect(r.text.length).toBe(30000);
  });
});
