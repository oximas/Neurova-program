// Faithful port of nltk.stem.isri.ISRIStemmer (NLTK 3.x). Constant tables and every step of stem() are kept
// in the same order as the Python source. All Arabic letters involved are in the BMP, so JS UTF-16
// indexing equals Python code-point indexing here.

const P3 = ["\u0643\u0627\u0644", "\u0628\u0627\u0644", "\u0648\u0644\u0644", "\u0648\u0627\u0644"];
const P2 = ["\u0627\u0644", "\u0644\u0644"];
const P1 = ["\u0644", "\u0628", "\u0641", "\u0633", "\u0648", "\u064a", "\u062a", "\u0646", "\u0627"];
const S3 = ["\u062a\u0645\u0644", "\u0647\u0645\u0644", "\u062a\u0627\u0646", "\u062a\u064a\u0646", "\u0643\u0645\u0644"];
const S2 = [
  "\u0648\u0646", "\u0627\u062a", "\u0627\u0646", "\u064a\u0646", "\u062a\u0646", "\u0643\u0645", "\u0647\u0646", "\u0646\u0627",
  "\u064a\u0627", "\u0647\u0627", "\u062a\u0645", "\u0643\u0646", "\u0646\u064a", "\u0648\u0627", "\u0645\u0627", "\u0647\u0645",
];
const S1 = ["\u0629", "\u0647", "\u064a", "\u0643", "\u062a", "\u0627", "\u0646"];

const PR4 = { 0: ["\u0645"], 1: ["\u0627"], 2: ["\u0627", "\u0648", "\u064a"], 3: ["\u0629"] };
const PR53 = {
  0: ["\u0627", "\u062a"],
  1: ["\u0627", "\u064a", "\u0648"],
  2: ["\u0627", "\u062a", "\u0645"],
  3: ["\u0645", "\u064a", "\u062a"],
  4: ["\u0645", "\u062a"],
  5: ["\u0627", "\u0648"],
  6: ["\u0627", "\u0645"],
};

const RE_SHORT_VOWELS = /[\u064B-\u0652]/gu;
const RE_INITIAL_HAMZA = /^[\u0622\u0623\u0625]/u;

const STOP_WORDS = new Set([
  "\u064a\u0643\u0648\u0646", "\u0648\u0644\u064a\u0633", "\u0648\u0643\u0627\u0646", "\u0643\u0630\u0644\u0643", "\u0627\u0644\u062a\u064a",
  "\u0648\u0628\u064a\u0646", "\u0639\u0644\u064a\u0647\u0627", "\u0645\u0633\u0627\u0621", "\u0627\u0644\u0630\u064a", "\u0648\u0643\u0627\u0646\u062a",
  "\u0648\u0644\u0643\u0646", "\u0648\u0627\u0644\u062a\u064a", "\u062a\u0643\u0648\u0646", "\u0627\u0644\u064a\u0648\u0645", "\u0627\u0644\u0644\u0630\u064a\u0646",
  "\u0639\u0644\u064a\u0647", "\u0643\u0627\u0646\u062a", "\u0644\u0630\u0644\u0643", "\u0623\u0645\u0627\u0645", "\u0647\u0646\u0627\u0643",
  "\u0645\u0646\u0647\u0627", "\u0645\u0627\u0632\u0627\u0644", "\u0644\u0627\u0632\u0627\u0644", "\u0644\u0627\u064a\u0632\u0627\u0644", "\u0645\u0627\u064a\u0632\u0627\u0644",
  "\u0627\u0635\u0628\u062d", "\u0623\u0635\u0628\u062d", "\u0623\u0645\u0633\u0649", "\u0627\u0645\u0633\u0649", "\u0623\u0636\u062d\u0649",
  "\u0627\u0636\u062d\u0649", "\u0645\u0627\u0628\u0631\u062d", "\u0645\u0627\u0641\u062a\u0626", "\u0645\u0627\u0627\u0646\u0641\u0643", "\u0644\u0627\u0633\u064a\u0645\u0627",
  "\u0648\u0644\u0627\u064a\u0632\u0627\u0644", "\u0627\u0644\u062d\u0627\u0644\u064a", "\u0627\u0644\u064a\u0647\u0627", "\u0627\u0644\u0630\u064a\u0646", "\u0641\u0627\u0646\u0647",
  "\u0648\u0627\u0644\u0630\u064a", "\u0648\u0647\u0630\u0627", "\u0644\u0647\u0630\u0627", "\u0641\u0643\u0627\u0646", "\u0633\u062a\u0643\u0648\u0646",
  "\u0627\u0644\u064a\u0647", "\u064a\u0645\u0643\u0646", "\u0628\u0647\u0630\u0627", "\u0627\u0644\u0630\u0649",
]);

function norm(word, num) {
  if (num === 1) word = word.replace(RE_SHORT_VOWELS, "");
  else if (num === 2) word = word.replace(RE_INITIAL_HAMZA, "\u0627");
  else if (num === 3) {
    word = word.replace(RE_SHORT_VOWELS, "");
    word = word.replace(RE_INITIAL_HAMZA, "\u0627");
  }
  return word;
}

function pre32(word) {
  if (word.length >= 6) for (const p of P3) if (word.startsWith(p)) return word.slice(3);
  if (word.length >= 5) for (const p of P2) if (word.startsWith(p)) return word.slice(2);
  return word;
}

function suf32(word) {
  if (word.length >= 6) for (const s of S3) if (word.endsWith(s)) return word.slice(0, -3);
  if (word.length >= 5) for (const s of S2) if (word.endsWith(s)) return word.slice(0, -2);
  return word;
}

function waw(word) {
  if (word.length >= 4 && word.slice(0, 2) === "\u0648\u0648") word = word.slice(1);
  return word;
}

function suf1(word) {
  for (const s of S1) if (word.endsWith(s)) return word.slice(0, -1);
  return word;
}

function pre1(word) {
  for (const p of P1) if (word.startsWith(p)) return word.slice(1);
  return word;
}

function proW4(word) {
  if (PR4[0].includes(word[0])) word = word.slice(1);
  else if (PR4[1].includes(word[1])) word = word.slice(0, 1) + word.slice(2);
  else if (PR4[2].includes(word[2])) word = word.slice(0, 2) + word[3];
  else if (PR4[3].includes(word[3])) word = word.slice(0, -1);
  else {
    word = suf1(word);
    if (word.length === 4) word = pre1(word);
  }
  return word;
}

function proW53(word) {
  if (PR53[0].includes(word[2]) && word[0] === "\u0627") word = word[1] + word.slice(3);
  else if (PR53[1].includes(word[3]) && word[0] === "\u0645") word = word.slice(1, 3) + word[4];
  else if (PR53[2].includes(word[0]) && word[4] === "\u0629") word = word.slice(1, 4);
  else if (PR53[3].includes(word[0]) && word[2] === "\u062a") word = word[1] + word.slice(3);
  else if (PR53[4].includes(word[0]) && word[2] === "\u0627") word = word[1] + word.slice(3);
  else if (PR53[5].includes(word[2]) && word[4] === "\u0629") word = word.slice(0, 2) + word[3];
  else if (PR53[6].includes(word[0]) && word[1] === "\u0646") word = word.slice(2);
  else if (word[3] === "\u0627" && word[0] === "\u0627") word = word.slice(1, 3) + word[4];
  else if (word[4] === "\u0646" && word[3] === "\u0627") word = word.slice(0, 3);
  else if (word[3] === "\u064a" && word[0] === "\u062a") word = word.slice(1, 3) + word[4];
  else if (word[3] === "\u0648" && word[1] === "\u0627") word = word[0] + word[2] + word[4];
  else if (word[2] === "\u0627" && word[1] === "\u0648") word = word[0] + word.slice(3);
  else if (word[3] === "\u0626" && word[2] === "\u0627") word = word.slice(0, 2) + word[4];
  else if (word[4] === "\u0629" && word[1] === "\u0627") word = word[0] + word.slice(2, 4);
  else if (word[4] === "\u064a" && word[2] === "\u0627") word = word.slice(0, 2) + word[3];
  else {
    word = suf1(word);
    if (word.length === 5) word = pre1(word);
  }
  return word;
}

function proW54(word) {
  if (PR53[2].includes(word[0])) word = word.slice(1);
  else if (word[4] === "\u0629") word = word.slice(0, 4);
  else if (word[2] === "\u0627") word = word.slice(0, 2) + word.slice(3);
  return word;
}

function endW5(word) {
  if (word.length === 4) word = proW4(word);
  else if (word.length === 5) word = proW54(word);
  return word;
}

function proW6(word) {
  if (word.startsWith("\u0627\u0633\u062a") || word.startsWith("\u0645\u0633\u062a")) word = word.slice(3);
  else if (word[0] === "\u0645" && word[3] === "\u0627" && word[5] === "\u0629") word = word.slice(1, 3) + word[4];
  else if (word[0] === "\u0627" && word[2] === "\u062a" && word[4] === "\u0627") word = word[1] + word[3] + word[5];
  else if (word[0] === "\u0627" && word[3] === "\u0648" && word[2] === word[4]) word = word[1] + word.slice(4);
  else if (word[0] === "\u062a" && word[2] === "\u0627" && word[4] === "\u064a") word = word[1] + word[3] + word[5];
  else {
    word = suf1(word);
    if (word.length === 6) word = pre1(word);
  }
  return word;
}

function proW64(word) {
  if (word[0] === "\u0627" && word[4] === "\u0627") word = word.slice(1, 4) + word[5];
  else if (word.startsWith("\u0645\u062a")) word = word.slice(2);
  return word;
}

function endW6(word) {
  if (word.length === 5) {
    word = proW53(word);
    word = endW5(word);
  } else if (word.length === 6) word = proW64(word);
  return word;
}

/** ISRIStemmer().stem(token) */
export function isriStem(token) {
  token = norm(token, 1);
  if (STOP_WORDS.has(token)) return token;
  token = pre32(token);
  token = suf32(token);
  token = waw(token);
  token = norm(token, 2);
  if (token.length === 4) token = proW4(token);
  else if (token.length === 5) {
    token = proW53(token);
    token = endW5(token);
  } else if (token.length === 6) {
    token = proW6(token);
    token = endW6(token);
  } else if (token.length === 7) {
    token = suf1(token);
    if (token.length === 7) token = pre1(token);
    if (token.length === 6) {
      token = proW6(token);
      token = endW6(token);
    }
  }
  return token;
}
