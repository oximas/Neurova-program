# Neurova · Multilingual Review Sentiment

Arabic and English review sentiment. Classical NLP (TF-IDF + Logistic Regression) that runs **entirely in the
browser**: no server, no API, no data leaves the page.

## Run it

```bash
cd NLP_project_1/app
npm install
npm run dev        # http://localhost:5173
npm test           # parity tests: JS pipeline vs the Python pipeline
npm run build      # production build in dist/
```

## How it works

`text -> language detector -> clean -> stopwords + stem/lemma -> TF-IDF (1-2 grams) -> Logistic Regression -> %`

* Everything in `src/nlp/` is a JavaScript port of the Python code in the notebooks
  (`phase2_preprocessing.ipynb`, `phase3_models.ipynb`), including NLTK's ISRI Arabic stemmer.
* The trained models are exported to JSON in `public/models/` (vocabulary, IDF, coefficients, intercept).
* English lemmatization used a POS tagger in training, which cannot run in a browser. The app uses a lookup table
  learned from the training data plus suffix rules, so English preprocessing is *approximate*.

## Parity with Python

`tests/parity.test.js` compares the JS pipeline with Python on 1,000 validation rows + 60 edge cases
(`tests/fixtures/parity.json`). Measured: language detector 100%, Arabic cleaning/stemming 100% exact,
Arabic labels 100%, English labels ~99%.

## Re-exporting after retraining

```bash
pip install -r ../requirements.txt
python scripts/export_models.py          # .pkl -> public/models/*.json
python scripts/make_parity_fixtures.py   # regenerate Python ground truth
npm test
```

Needs `data/processed/` from Phase 2 (lemma map, known-word list and fixtures are built from it).

## Deploy

Pushing to `main` runs `.github/workflows/neurova-nlp-pages.yml` (repo root), which tests, builds and publishes
to GitHub Pages. Logo: drop `logo.png` in `public/` (optional; a text wordmark is shown without it).
