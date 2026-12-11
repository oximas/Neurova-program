"""Reference (Python) implementation of the Neurova NLP pipeline.

Everything here is copied from the notebooks and is the SOURCE OF TRUTH the
JavaScript port in app/src/nlp/ is tested against:

  * clean_ar / clean_en / stoplists / process_*   -> phase2_preprocessing.ipynb
  * detect_language                               -> phase3_models.ipynb (section 5)

Do not "improve" anything here: change the notebooks first, then mirror it.
"""
import html
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # NLP_project_1/
APP = ROOT / "app"
MODELS_DIR = APP / "public" / "models"
DATA = ROOT / "data" / "processed"

# ---------------------------------------------------------------- cleaning
HTML_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+")

AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
TASHKEEL_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
AR_LETTER_NORM = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ئ": "ي", "ؤ": "و", "ة": "ه"})
AR_KEEP_RE = re.compile(r"[^\u0621-\u063A\u0641-\u064A0-9\s]")
AR_REPEAT_RE = re.compile(r"([\u0621-\u064A])\1{2,}")
NORMALIZE_AR_LETTERS = True


def clean_ar(t):
    t = unicodedata.normalize("NFKC", str(t))
    t = html.unescape(t)
    t = HTML_RE.sub(" ", t)
    t = URL_RE.sub(" ", t)
    t = t.translate(AR_DIGITS)
    t = TASHKEEL_RE.sub("", t).replace("\u0640", "")
    if NORMALIZE_AR_LETTERS:
        t = t.translate(AR_LETTER_NORM)
    t = AR_KEEP_RE.sub(" ", t)
    t = AR_REPEAT_RE.sub(r"\1", t)
    if NORMALIZE_AR_LETTERS:
        t = re.sub(r"ا{2,}", "ا", t)
    return re.sub(r"\s+", " ", t).strip()


EN_REPEAT_RE = re.compile(r"([a-z])\1{2,}")


def clean_en(t):
    t = html.unescape(str(t))
    t = HTML_RE.sub(" ", t)
    t = URL_RE.sub(" ", t)
    t = unicodedata.normalize("NFKD", t)
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = t.lower()
    t = re.sub(r"[’'`´]", "", t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = EN_REPEAT_RE.sub(r"\1\1", t)
    return re.sub(r"\s+", " ", t).strip()


# ---------------------------------------------------------------- stoplists
def build_stoplists():
    from nltk.corpus import stopwords

    en_keep = {"no", "nor", "not", "never", "very", "too", "but", "against"}
    en_stop = set(stopwords.words("english")) - en_keep
    ar_keep = {"لا", "لم", "لن", "ما", "ليس", "ليست", "غير", "بدون", "عدم", "مش", "مو", "ابدا", "نهائيا"}
    ar_stop = {clean_ar(w) for w in stopwords.words("arabic")} - {""} - {clean_ar(w) for w in ar_keep}
    return en_stop, ar_stop


# ---------------------------------------------------------------- processing
WN_POS = {"J": "a", "V": "v", "N": "n", "R": "r"}
_lemmatizer = None
_isri = None


def isri():
    global _isri
    if _isri is None:
        from nltk.stem.isri import ISRIStemmer
        _isri = ISRIStemmer()
    return _isri


def process_ar(text_clean, ar_stop):
    """-> (text_nostem, text_proc) for ONE cleaned Arabic text."""
    toks = [w for w in text_clean.split() if w not in ar_stop and not (len(w) == 1 and w.isalpha())]
    st = isri()
    return " ".join(toks), " ".join(st.stem(w) if w.isalpha() else w for w in toks)


def process_en(text_clean, en_stop):
    """-> (text_nolemma, text_proc) for ONE cleaned English text (POS-aware WordNet)."""
    global _lemmatizer
    from nltk.stem import WordNetLemmatizer
    from nltk.tag import pos_tag_sents

    if _lemmatizer is None:
        _lemmatizer = WordNetLemmatizer()
    toks = text_clean.split()
    sent = pos_tag_sents([toks])[0]
    keep = [(w, tg) for w, tg in sent if w not in en_stop and not (len(w) == 1 and w.isalpha())]
    return (" ".join(w for w, _ in keep),
            " ".join(_lemmatizer.lemmatize(w, WN_POS.get(tg[0], "n")) for w, tg in keep))


# ---------------------------------------------------------------- language detector
AR_LET = re.compile(r"[\u0621-\u064A]")
LAT_LET = re.compile(r"[A-Za-z]")


def detect_language(text, known_en, known_share=0.6):
    s = str(text)
    a, l = len(AR_LET.findall(s)), len(LAT_LET.findall(s))
    if a + l == 0:
        return "other"
    ar_share = a / (a + l)
    if ar_share >= 0.9 and a >= 2:
        return "arabic"
    if ar_share <= 0.1 and l >= 2:
        s2 = re.sub(r"[’'`]", "", s.lower())
        toks = [t for t in re.findall(r"[a-z0-9]+", s2) if len(t) > 1 and not t.isdigit()]
        if not toks:
            return "other"
        known = sum(t.isalpha() and t in known_en for t in toks) / len(toks)
        return "english" if known >= known_share else "other"
    return "other"
