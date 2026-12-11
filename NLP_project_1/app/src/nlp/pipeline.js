// analyze(text, ctx) -> { text, language, sentiment, confidence }
//   language   "arabic" | "english" | "other"
//   sentiment  "positive" | "negative" | "uncertain" | "insufficient" | null   (null = language "other")
//   confidence max(p, 1-p) in [0.5, 1] or null
import { cleanArabic } from "./cleanArabic.js";
import { cleanEnglish } from "./cleanEnglish.js";
import { detectLanguage } from "./detectLanguage.js";
import { processArabic } from "./processArabic.js";
import { processEnglish } from "./processEnglish.js";
import { scoreText } from "./tfidfModel.js";

export const MAX_ANALYSIS_CHARS = 20000;
export const UNCERTAIN_BELOW = 0.55;   // confidence under this is shown as "Uncertain"

export { detectLanguage };

export function truncateForAnalysis(text) {
  if (text.length <= MAX_ANALYSIS_CHARS) return text;
  let cut = text.slice(0, MAX_ANALYSIS_CHARS);
  const last = cut.charCodeAt(cut.length - 1);
  if (last >= 0xd800 && last <= 0xdbff) cut = cut.slice(0, -1);   // do not split a surrogate pair
  return cut;
}

/** Text -> text_proc (what the TF-IDF vectorizer sees) for an already-routed language. */
export function preprocess(language, text, ctx) {
  if (language === "arabic") return processArabic(cleanArabic(text), ctx.stopwords.arSet, ctx.arStemMap ?? null);
  return processEnglish(cleanEnglish(text), ctx.stopwords.enSet, ctx.enLemmaMap, ctx.enKnownLemmas, ctx.enTerms);
}

/**
 * @param {string} text original user text
 * @param {object} ctx loaded models: { knownEn:Set, stopwords:{arSet,enSet}, arModel, enModel?, enLemmaMap?, enKnownLemmas?, enTerms?, arStemMap? }
 *                    (the English parts are only needed when the text is English)
 */
export function analyze(text, ctx) {
  const used = truncateForAnalysis(text);
  const language = detectLanguage(used, ctx.knownEn);
  if (language === "other") return { text, language, sentiment: null, confidence: null };

  const procText = preprocess(language, used, ctx);
  const model = language === "arabic" ? ctx.arModel : ctx.enModel;
  const { features, pPositive } = scoreText(model, procText);
  if (features === 0 || pPositive === null) return { text, language, sentiment: "insufficient", confidence: null };

  const confidence = Math.max(pPositive, 1 - pPositive);
  const label = pPositive >= 0.5 ? "positive" : "negative";
  return { text, language, sentiment: confidence < UNCERTAIN_BELOW ? "uncertain" : label, confidence, pPositive };
}
