// scikit-learn TfidfVectorizer.transform() + LogisticRegression.predict_proba() for a binary model, in plain JS.
// Float64 math, sparse (only the non-zero columns are touched).

/** Build a model object once at load time from the exported JSON. */
export function buildTfidfModel(raw) {
  const index = new Map();
  raw.vocab.forEach((term, i) => index.set(term, i));
  return {
    index,
    idf: Float64Array.from(raw.idf),
    coef: Float64Array.from(raw.coef),
    intercept: raw.intercept,
    sublinear: raw.sublinear_tf,
    ngramMax: raw.ngram_range[1],
    vocab: raw.vocab,
  };
}

/** sklearn default token_pattern (?u)\b\w\w+\b : maximal runs of 2+ word characters (after lowercasing). */
export function tokenize(text) {
  return text.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) ?? [];
}

/** Unigrams + bigrams of adjacent tokens of the filtered token list (sklearn _word_ngrams for (1,2)). */
export function ngrams(tokens, maxN = 2) {
  const out = tokens.slice();
  for (let n = 2; n <= maxN; n++) {
    for (let i = 0; i + n <= tokens.length; i++) out.push(tokens.slice(i, i + n).join(" "));
  }
  return out;
}

/**
 * @returns {{ features: number, z: number|null, pPositive: number|null }}
 *   features = number of distinct known terms found. If 0, z/pPositive are null (never divide by zero).
 */
export function scoreText(model, textProc) {
  const counts = new Map();
  for (const term of ngrams(tokenize(textProc), model.ngramMax)) {
    const col = model.index.get(term);
    if (col !== undefined) counts.set(col, (counts.get(col) ?? 0) + 1);
  }
  if (counts.size === 0) return { features: 0, z: null, pPositive: null };

  const cols = [];
  const vals = [];
  let sq = 0;
  for (const [col, c] of counts) {
    const tf = model.sublinear ? 1 + Math.log(c) : c;
    const v = tf * model.idf[col];
    cols.push(col);
    vals.push(v);
    sq += v * v;
  }
  const norm = Math.sqrt(sq);
  let z = model.intercept;
  for (let i = 0; i < cols.length; i++) z += model.coef[cols[i]] * (vals[i] / norm);
  return { features: counts.size, z, pPositive: 1 / (1 + Math.exp(-z)) };
}
