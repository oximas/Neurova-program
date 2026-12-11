import { useCallback, useEffect, useRef, useState } from "react";
import { analyze, detectLanguage, truncateForAnalysis, MAX_ANALYSIS_CHARS } from "./nlp/pipeline.js";
import { loadBase, loadEnglish, preloadEnglishWhenIdle } from "./nlp/loadModels.js";

// Edit this to point the footer link at your repository.
export const REPO_URL = "https://github.com/oximas/Neurova-program/tree/main/NLP_project_1";

const COLLAPSE_AFTER = 600;

const EXAMPLES = [
  { label: "Positive · English", text: "One of the best films I have seen this year. Wonderful acting and a beautiful story." },
  { label: "Negative · English", text: "A boring, predictable movie. I regret wasting two hours on it." },
  { label: "Positive · Arabic", text: "التطبيق ممتاز والتوصيل سريع جدا، تجربة رائعة وأنصح الجميع بها" },
  { label: "Negative · Arabic", text: "الخدمة سيئة جدا والطلب وصل متأخر وبارد، ما أنصح فيه أبدا" },
  { label: "Unsupported", text: "12345 !!!" },
];

const LANGUAGE_LABEL = { arabic: "Arabic", english: "English", other: "Other / unsupported" };

function describeSentiment(r) {
  switch (r.sentiment) {
    case "positive":
    case "negative":
    case "uncertain": {
      const pct = Math.min(99, Math.round(r.confidence * 100));   // a probability is never shown as a literal 100%
      const word = { positive: "Positive", negative: "Negative", uncertain: "Uncertain" }[r.sentiment];
      return { word, text: `${word} · ${pct}%`, pct, tone: r.sentiment };
    }
    case "insufficient":
      return { text: "Not enough information", pct: null, tone: "none" };
    default:
      return { text: "Not available", pct: null, tone: "none" };
  }
}

function Logo() {
  const [loaded, setLoaded] = useState(false);
  return (
    <div className="brand">
      <img
        className="brand-logo"
        src={`${import.meta.env.BASE_URL}logo.png`}
        alt="Neurova AI"
        hidden={!loaded}
        onLoad={() => setLoaded(true)}
        onError={() => setLoaded(false)}
      />
      {!loaded && (
        <div className="wordmark" aria-label="Neurova AI">
          <span className="wordmark-glyph" aria-hidden="true">N</span>
          <span className="wordmark-text">NEUROVA AI</span>
        </div>
      )}
    </div>
  );
}

function Result({ result }) {
  const [expanded, setExpanded] = useState(false);
  const long = result.text.length > COLLAPSE_AFTER;
  const shown = long && !expanded ? result.text.slice(0, COLLAPSE_AFTER) + "…" : result.text;
  const s = describeSentiment(result);

  return (
    <section className="card result" aria-live="polite" aria-label="Analysis result">
      <div className="row">
        <h2 className="row-label">User Text</h2>
        <div className="usertext" dir="auto">{shown}</div>
        {long && (
          <button type="button" className="link-btn" onClick={() => setExpanded((v) => !v)} aria-expanded={expanded}>
            {expanded ? "Show less" : "Show more"}
          </button>
        )}
      </div>

      <div className="row">
        <h2 className="row-label">Language</h2>
        <span className={`pill pill-lang lang-${result.language}`}>{LANGUAGE_LABEL[result.language]}</span>
      </div>

      <div className="row">
        <h2 className="row-label">Sentiment</h2>
        <span className={`pill pill-sent tone-${s.tone}`}>{s.text}</span>
        {s.pct !== null && (
          <div className={`bar tone-${s.tone}`} aria-hidden="true">
            <div className="bar-fill" style={{ width: `${s.pct}%` }} />
          </div>
        )}
      </div>
    </section>
  );
}

export default function App() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [runId, setRunId] = useState(0);
  const [baseReady, setBaseReady] = useState(false);
  const [waiting, setWaiting] = useState(false);       // the current request is waiting for a model download
  const [error, setError] = useState(null);
  const lastText = useRef("");
  const textareaRef = useRef(null);

  // Start the small files right away; the large English model follows after first paint.
  useEffect(() => {
    let alive = true;
    loadBase().then(() => alive && setBaseReady(true)).catch((e) => alive && setError(e.message));
    preloadEnglishWhenIdle();
    return () => { alive = false; };
  }, []);

  const run = useCallback(async (value) => {
    if (!value.trim()) return;
    lastText.current = value;
    setError(null);
    try {
      const base = await loadBase();
      setBaseReady(true);
      const used = truncateForAnalysis(value);
      let ctx = base;
      if (detectLanguage(used, base.knownEn) === "english") {
        setWaiting(true);
        ctx = { ...base, ...(await loadEnglish()) };
      }
      setResult(analyze(value, ctx));
      setRunId((n) => n + 1);
    } catch (e) {
      setError(e?.message || "Something went wrong while loading the models.");
    } finally {
      setWaiting(false);
    }
  }, []);

  const onKeyDown = (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      run(text);
    }
  };

  const clear = () => {
    setText("");
    setResult(null);
    setError(null);
    textareaRef.current?.focus();
  };

  const useExample = (ex) => {
    setText(ex.text);
    run(ex.text);
  };

  const empty = text.trim().length === 0;
  const loadingModels = !baseReady || waiting;

  return (
    <div className="page">
      <div className="glow glow-blue" aria-hidden="true" />
      <div className="glow glow-violet" aria-hidden="true" />

      <main className="shell">
        <header className="header">
          <Logo />
          <h1 className="title">Multilingual Review Sentiment</h1>
          <p className="subtitle">Arabic and English · classical NLP · runs entirely in your browser</p>
        </header>

        <section className="card input-card">
          <label htmlFor="review" className="field-label">Your review</label>
          <div className="field">
            <textarea
              id="review"
              ref={textareaRef}
              rows={6}
              dir="auto"
              value={text}
              placeholder="Type or paste a review in Arabic or English…"
              onChange={(e) => setText(e.target.value)}
              onKeyDown={onKeyDown}
            />
          </div>
          <div className="meta">
            <span className="counter">{text.length.toLocaleString()} characters</span>
            {text.length > MAX_ANALYSIS_CHARS && (
              <span className="note">Only the first {MAX_ANALYSIS_CHARS.toLocaleString()} characters are analyzed.</span>
            )}
          </div>

          <div className="actions">
            <button type="button" className="btn btn-primary" disabled={empty} onClick={() => run(text)}>
              Analyze
            </button>
            <button type="button" className="btn btn-ghost" onClick={clear} disabled={empty && !result}>
              Clear
            </button>
            <span className="hint">Ctrl/⌘ + Enter</span>
            {loadingModels && !error && <span className="status" role="status">Loading models…</span>}
          </div>

          {error && (
            <div className="error" role="alert">
              <span>{error}</span>
              <button type="button" className="btn btn-ghost btn-small" onClick={() => (lastText.current ? run(lastText.current) : loadBase().then(() => { setBaseReady(true); setError(null); }).catch((e) => setError(e.message)))}>
                Retry
              </button>
            </div>
          )}

          <div className="examples" role="group" aria-label="Examples">
            <span className="examples-label">Try an example</span>
            {EXAMPLES.map((ex) => (
              <button key={ex.label} type="button" className="chip" onClick={() => useExample(ex)}>
                {ex.label}
              </button>
            ))}
          </div>
        </section>

        {result && <Result key={runId} result={result} />}

        <footer className="footer">
          <span>No data leaves your browser.</span>
          <a href={REPO_URL} target="_blank" rel="noopener noreferrer">Source on GitHub</a>
        </footer>
      </main>
    </div>
  );
}
