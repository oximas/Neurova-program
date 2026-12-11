"""Export everything the browser app needs from the Python artefacts.

Run from anywhere:  python app/scripts/export_models.py
Writes to app/public/models/ (and app/tests/fixtures/isri_vocab.json for the tests).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nlp_ref as ref  # noqa: E402

ROOT, MODELS, DATA = ref.ROOT, ref.MODELS_DIR, ref.DATA
FIXTURES = ref.APP / "tests" / "fixtures"
MODELS.mkdir(parents=True, exist_ok=True)
FIXTURES.mkdir(parents=True, exist_ok=True)

SHIP_STEM_MAP = "--ship-stem-map" in sys.argv   # only needed if the JS ISRI port is not 100% exact


def r6(x):
    return float(f"{float(x):.6g}")


def dump(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
    print(f"  wrote {path.relative_to(ROOT)}  ({path.stat().st_size / 1e6:.2f} MB)")


# ------------------------------------------------------------------ 1. checks
print("== 1. checks")
for name, fn in [("ar", "Arabic_model_weights.pkl"), ("en", "English_model_weights.pkl")]:
    b = joblib.load(ROOT / fn)
    m, v = b["model"], b["vectorizer"]
    print(f"  {fn}: model_name={b['model_name']} params={b['params']} type={type(m).__name__}")
    if not isinstance(m, LogisticRegression):
        sys.exit(
            f"STOP: {fn} holds {type(m).__name__}, not LogisticRegression. Run this at the end of "
            'phase3_models.ipynb and re-save:\n  save_bundle("English_model_weights.pkl", "LogReg", '
            'en_best["LogReg"][1], en_best["LogReg"][2], en_vec)')
    p = v.get_params()
    print("    vectorizer:", {k: p[k] for k in ("ngram_range", "sublinear_tf", "lowercase", "norm", "use_idf", "smooth_idf", "token_pattern")})
    assert list(m.classes_) == [0, 1] and b["classes"] == {0: "negative", 1: "positive"}
    assert m.coef_.shape == (1, len(v.vocabulary_))

    # ------------------------------------------------------------ 2. model json
    vocab = [None] * len(v.vocabulary_)
    for term, idx in v.vocabulary_.items():
        vocab[idx] = term
    assert all(t is not None for t in vocab)
    idf = [r6(x) for x in v.idf_]
    coef = [r6(x) for x in m.coef_[0]]
    assert len(vocab) == len(idf) == len(coef)
    dump({
        "version": 1, "language": name, "classes": ["negative", "positive"],
        "vocab": vocab, "idf": idf, "coef": coef, "intercept": r6(m.intercept_[0]),
        "ngram_range": list(p["ngram_range"]), "sublinear_tf": bool(p["sublinear_tf"]),
    }, MODELS / f"{name}_model.json")
    if name == "en" and (MODELS / "en_model.json").stat().st_size > 5e6:
        print("  !! WARNING: en_model.json is larger than 5 MB. Not pruning silently - tell the user.")

# ------------------------------------------------------------------ 3. stopwords
print("== 2. stopwords")
EN_STOP, AR_STOP = ref.build_stoplists()
dump({"en": sorted(EN_STOP), "ar": sorted(AR_STOP)}, MODELS / "stopwords.json")
print(f"  {len(EN_STOP)} English / {len(AR_STOP)} Arabic stopwords")

# ------------------------------------------------------------------ 4. English lemma map
print("== 3. english lemma map")
en_tr = pd.read_csv(DATA / "en_train.csv", usecols=["text_nolemma", "text_proc"]).fillna("")
pairs, bad = defaultdict(Counter), 0
for nol, proc in zip(en_tr["text_nolemma"], en_tr["text_proc"]):
    a, b = nol.split(), proc.split()
    if len(a) != len(b):
        bad += 1
        continue
    for tok, lem in zip(a, b):
        pairs[tok][lem] += 1
print(f"  misaligned rows skipped: {bad} (expected 0)")
lemma_map = {}
for tok, c in pairs.items():
    lem = c.most_common(1)[0][0]
    if lem != tok:
        lemma_map[tok] = lem
dump(dict(sorted(lemma_map.items())), MODELS / "en_lemma_map.json")
print(f"  {len(pairs)} distinct tokens, {len(lemma_map)} with lemma != token")

# ------------------------------------------------------------------ 5. Arabic stem map / ISRI vocabulary
print("== 4. arabic stem map")
ar_tr = pd.read_csv(DATA / "ar_train.csv", usecols=["text_nostem"]).fillna("")
vocab_ar = sorted({t for s in ar_tr["text_nostem"] for t in s.split()})
st = ref.isri()
full = {t: (st.stem(t) if t.isalpha() else t) for t in vocab_ar}
dump(full, FIXTURES / "isri_vocab.json")                       # every token -> python stem (used by the vitest ISRI test)
stem_map = {w: s for w, s in full.items() if s != w}
if SHIP_STEM_MAP:
    dump(stem_map, MODELS / "ar_stem_map.json")
else:
    old = MODELS / "ar_stem_map.json"
    if old.exists():
        old.unlink()
    print(f"  ar_stem_map.json NOT shipped ({len(stem_map)} entries); use --ship-stem-map if the JS ISRI port is not 100% exact")

# ------------------------------------------------------------------ 6. known English words
print("== 5. known english words")
en_clean = pd.read_csv(DATA / "en_train.csv", usecols=["text_clean"])["text_clean"].astype(str)
cnt = Counter(w for t in en_clean for w in t.split() if w.isalpha())
KNOWN_MIN_COUNT = 25
known = sorted(w for w, c in cnt.items() if c >= KNOWN_MIN_COUNT)
dump(known, MODELS / "known_en_words.json")
print(f"  {len(known)} known words | counts:", {w: cnt[w] for w in ["hd", "bonjour", "mon", "ami", "im"]})

print("\nFile sizes:")
for p in sorted(MODELS.glob("*.json")):
    print(f"  {p.name:24s} {p.stat().st_size / 1e6:7.2f} MB")
