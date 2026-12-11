"""Generate app/tests/fixtures/parity.json: Python ground truth the JavaScript port is tested against.

  * 500 Arabic + 500 English rows sampled from ar_val.csv / en_val.csv (random_state=42, text_raw <= 1500 chars)
  * 60 hand-written edge cases

For every row we store what the REAL Python pipeline produces (detector, clean_*, process_* with the real NLTK
POS-aware lemmatizer and ISRI stemmer, and the loaded pickle's predict_proba).

Run:  python app/scripts/make_parity_fixtures.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nlp_ref as ref  # noqa: E402

ROOT, MODELS, DATA = ref.ROOT, ref.MODELS_DIR, ref.DATA
OUT = ref.APP / "tests" / "fixtures" / "parity.json"
MAX_CHARS = 1500

EN_STOP, AR_STOP = ref.build_stoplists()
KNOWN_EN = set(json.load(open(MODELS / "known_en_words.json", encoding="utf-8")))
BUNDLES = {"ar": joblib.load(ROOT / "Arabic_model_weights.pkl"), "en": joblib.load(ROOT / "English_model_weights.pkl")}


def clean(domain, text):
    return ref.clean_ar(text) if domain == "ar" else ref.clean_en(text)


def proc(domain, text_clean):
    return ref.process_ar(text_clean, AR_STOP)[1] if domain == "ar" else ref.process_en(text_clean, EN_STOP)[1]


def score(domain, text_proc):
    b = BUNDLES[domain]
    X = b["vectorizer"].transform([text_proc])
    p = float(b["model"].predict_proba(X)[0, 1])
    return p, int(b["model"].predict(X)[0]), int(X.nnz)


def record(src, text, domain):
    """domain: 'ar' | 'en' | None (None = nothing to score)"""
    rec = {"source": src, "text_raw": text, "language": ref.detect_language(text, KNOWN_EN), "domain": domain,
           "text_clean": None, "text_proc": None, "n_features": None, "p_positive": None, "pred": None}
    if domain:
        rec["text_clean"] = clean(domain, text)
        rec["text_proc"] = proc(domain, rec["text_clean"])
        rec["p_positive"], rec["pred"], rec["n_features"] = score(domain, rec["text_proc"])
    return rec


EDGE = [
    "", "   \n\t  ", "a", "I'm", "ok", "ok good", "😂😂😂", "👍🏽", "!!!???", "12345", "12345 !!!", "٣٤٥ ١٢٣", "asdfgh",
    "k3j2hd", "pd3xtlt5n78", "bonjour mon ami", "HELLO WORLD THIS IS GREAT", "This movie was absolutely great",
    "This movie was awful, a total waste of time!!!", "I don't like it, it wasn't good", "don't waste your time", "can't wait, won't stop",
    "It’s the best ‘app’ ever `really` ´yes´", "sooooo gooooood and baaaaad", "Soooo goood!!!!! Loooved it", "The café was très nice, naïve résumé",
    "<br />Great<br /><br />movie <b>really</b> good", "Visit https://example.com/page?x=1 or www.test.org now, great deal", "Tom &amp; Jerry &quot;classic&quot; &#39;fun&#39; &lt;3 &eacute;",
    "Fish &amp chips &copy 2020 &hellip; &#x41; &#65; &nbsp;nice", "ridiculous 10/10 would recommend 100%", "terrible. awful. horrible. never again",
    "I loved it. The actors were amazing and the plot kept me engaged the whole time.", "The batteries lasted only two days and the screens were scratched",
    "الفيلم كان رائع جدا", "جاااامد والله 👍", "ممتاز", "التطبيق ده مش شغال", "الخدمة سيئة جدا ولا أنصح بها أبدا", "الاكل كان لذيذ والتوصيل سريع شكرا لكم",
    "رائـــــع جـــدا", "الْحَمْدُ لِلَّهِ، خدمة ممتازة", "أحلى تطبيق، إنه ممتاز وآمن ومريح", "ما عجبني ابدا، تجربة مؤسفة ولن أكررها", "التوصيل تأخر ساعتين!!! ١٠/١٠ مستحيل",
    "great فيلم", "شكرا thanks a lot for the app", "مطعم جميل Great food", "فيلم 😍😍 جميل جدا", "تطبيق <b>ممتاز</b> https://x.com جدا جدا",
    "ﷲ أكبر، ﻣﻤﺘﺎز", "٠١٢٣٤٥٦٧٨٩ ۰۱۲۳۴۵۶۷۸۹ جيد", "جيد جدا ١٠٠٪", "لالالالا لاااا", "مممممم حلو", "bad bad bad bad bad bad", "good good good good good, great",
    "Привет мир", "你好 hello 世界", "this is the 1st test of the 2nd kind",
]
assert len(EDGE) == 60, len(EDGE)

rows = []
rng_state = 42
for domain, fn in [("ar", "ar_val.csv"), ("en", "en_val.csv")]:
    df = pd.read_csv(DATA / fn)
    df = df[df["text_raw"].astype(str).str.len() <= MAX_CHARS]
    samp = df.sample(n=500, random_state=rng_state).reset_index(drop=True)
    agree_clean = agree_proc = 0
    for _, r in samp.iterrows():
        rec = record(f"val-{domain}", str(r["text_raw"]), domain)
        agree_clean += rec["text_clean"] == r["text_clean"]
        agree_proc += rec["text_proc"] == r["text_proc"]
        rows.append(rec)
    print(f"{domain}: python re-implementation vs notebook csv: text_clean {agree_clean}/500, text_proc {agree_proc}/500")

for t in EDGE:
    lang = ref.detect_language(t, KNOWN_EN)
    rec = record("edge", t, {"arabic": "ar", "english": "en"}.get(lang))
    rec["clean_ar"], rec["clean_en"] = ref.clean_ar(t), ref.clean_en(t)
    rows.append(rec)

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, separators=(",", ":"))
print(f"wrote {OUT.relative_to(ROOT)}: {len(rows)} rows, {OUT.stat().st_size / 1e6:.2f} MB")
print("detector counts on val samples:",
      pd.crosstab(pd.Series([r["source"] for r in rows if r["source"] != "edge"]),
                  pd.Series([r["language"] for r in rows if r["source"] != "edge"])).to_dict())
