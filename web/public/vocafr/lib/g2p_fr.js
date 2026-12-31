// Pure JavaScript runtime for FrenchG2P + deterministic French Micro-TN (zero dependencies).
// Reads GGUF v3 files (standalone or merged into TinyVoca V2-F GGUF, F32 or GGML Q8_0)
// via readGGUF from ./tiny-voca.js and outputs { symbols, ids, stress } for TinyVoca.synthesize.

import { readGGUF } from "./tiny-voca.js";
import { multiplyInto, depthwiseInto, ropeTable, attentionHeadTiled } from "./kernels.js";

export const MICRO_TN_VERSION = 7;

export class NothingToPronounce extends Error {
  constructor(message = "the text has nothing to pronounce") {
    super(message);
    this.name = "NothingToPronounce";
  }
}

// ---------------------------------------------------------------------------
// 1. Deterministic French Micro-TN (exact parity with tiny_voca.g2p_fr)
// ---------------------------------------------------------------------------

// Unicode word-boundary helpers matching Python 3's Unicode \b and \w.
const W = "[\\p{L}\\p{N}_]";
const NW = "[^\\p{L}\\p{N}_]";
const BL = `(?<!${W})`;
const BR = `(?!${W})`;

const MONTHS = [
  "janvier", "février", "mars", "avril", "mai", "juin",
  "juillet", "août", "septembre", "octobre", "novembre", "décembre",
];
const UNITS = [
  "zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf",
  "dix", "onze", "douze", "treize", "quatorze", "quinze", "seize", "dix-sept", "dix-huit", "dix-neuf",
];
const TENS = { 2: "vingt", 3: "trente", 4: "quarante", 5: "cinquante", 6: "soixante" };
const ROMAN_VALS = { I: 1, V: 5, X: 10, L: 50, C: 100, D: 500, M: 1000 };
const ROMAN_VALID = /^M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})$/;
const PRE_NFKC_APOS_MAP = {
  "‘": "'", "’": "'", "‚": "'", "‛": "'", "`": "'", "´": "'",
  "ʼ": "'", "ʻ": "'", "ʹ": "'", "′": "'",
};
const QUOTE_MAP = {
  "“": '"', "”": '"', "„": '"', "‟": '"', "«": '"', "»": '"',
  "–": "—", "―": "—", "‐": "-", "‑": "-", "−": "-",
  "[": "(", "{": "(", "]": ")", "}": ")",
};
const EMAIL_LOCAL_INITIALISMS = new Set(["dpo", "rh", "drh", "sav", "ceo", "cto", "pdg", "hr", "it"]);
const CCTLD_INITIALISMS = new Set(["fr", "uk", "ch", "be", "de", "ca", "io", "eu", "ai", "tv", "it", "es", "nl", "jp"]);
const CAPS_KEEP_ACRONYMS = new Set([
  "IA", "API", "URL", "SQL", "CPU", "GPU", "USB", "VIP",
  "CEO", "CTO", "CFO", "OK", "DJ", "JO", "IP", "IT", "IOS", "UI", "UX",
  "VR", "AR", "XR", "FAQ", "SAV", "IDE", "SDK", "CLI", "LED", "UHD",
  "CIA", "NSA", "FBI", "IBM", "AMD", "ARM", "AWS", "GCP",
  "ENA", "ENS", "HEC", "IUT", "CPAM", "CNIL", "INSEE", "INRIA",
  "EDF", "RATP", "IFOP", "AFP", "IGN", "ONU", "OMS", "ONG", "OPEP", "PIB",
  "TVA", "ADN", "ARN", "VIH", "IRM", "USA", "UE", "UK", "EUR", "USD", "CHF",
  "GBP", "JPY", "OGM", "PME", "PMI", "PDG", "DRH", "CDI", "CDD", "RSA", "RER",
  "CHU", "ZAC", "ZFE", "DPE", "GES", "EURL", "SARL", "SASU", "SCI", "GIE",
  "CSE", "EHPAD", "URSSAF", "AFNOR", "ESA", "NATO",
  "ONNX", "GGUF", "JSON", "WAV", "WASM", "YAML", "TOML", "CUDA", "BIOS",
  "UEFI", "UUID", "SIMD", "ASIC", "FPGA", "NVME", "HDMI",
  "OLED", "EPUB", "DOCX", "XLSX", "PPTX", "JPEG", "AVIF", "WEBP", "HEIC",
  "FLAC", "VOIP", "IBAN", "SEPA", "RGPD", "SIRET", "SIREN", "ARCEP",
  "ANSSI", "INSERM", "CNES", "ADEME",
  "UDP", "UTF", "ASCII", "GIF", "ASR", "OCR", "VRAM", "SATA", "PCIE",
  "DDR", "NFC", "LTE", "ADSL", "FTTH",
]);
const CAPS_LOWER_UNITS_ABBRS = new Set([
  "KM", "CM", "MM", "KG", "MG", "ML", "CL", "DL", "KW", "MW", "DB",
  "MS", "NS", "HZ", "KHZ", "MHZ", "GHZ", "KWH",
  "MME", "MMES", "MLLE", "MLLES", "CF", "PP",
]);
const CAPS_ROMAN_CTX = new Set([
  "CHAPITRE", "TOME", "ACTE", "SCÈNE", "SCENE", "LIVRE", "PARTIE", "VOLUME", "ARTICLE", "SIÈCLE", "SIECLE",
  "LOUIS", "HENRI", "CHARLES", "FRANÇOIS", "FRANCOIS", "PHILIPPE", "NAPOLÉON", "NAPOLEON",
  "ÉDOUARD", "EDOUARD", "GEORGE", "GEORGES", "ALBERT", "PIE", "LÉON", "LEON",
]);
const CAPS_VOWEL_RE = /[AEIOUYÀÂÄÉÈÊËÎÏÔÖÙÛÜŸŒÆ]/;
const CAPS_UPPER_RE = /[A-ZÀ-ÖØ-ÞŒŸ]/;
const CAPS_LOWER_RE = /[a-zà-öø-ÿœ]/;
const CAPS_WORD_RE = /[A-ZÀ-ÖØ-ÞŒŸ]+/g;
const CAPS_ROMAN_NUM_RE = /^(?:X{0,3}(?:IX|IV|V?I{0,3}))$/;
const MIXED_FRAC_WORDS = {
  "½": "et demi",
  "¼": "et un quart",
  "¾": "et trois quarts",
  "⅓": "et un tiers",
  "⅔": "et deux tiers",
};
const UNIT_ID_NOUNS = new Set([
  "bâtiment", "batiment", "escalier", "porte", "salle", "ligne", "chapitre",
  "classe", "annexe", "terminal", "hall", "zone", "lot", "bloc", "niveau",
  "quai", "rang", "section", "secteur", "groupe", "type", "catégorie",
  "categorie", "étage", "etage", "tome", "volume", "article", "dossier",
  "bureau", "allée", "allee", "pavillon", "aile", "entrée", "entree",
  "tranche", "phase", "étape", "etape", "couloir", "voie", "rangée",
  "rangee", "place", "case", "box",
]);
const DOT_THOUSANDS_RE = /^[1-9]\d{0,2}(?:\.\d{3})+$/;
const CAP_SENTENCE_START_RE = /^\s+["'“‘(\[«]?[A-ZÀ-ÖØ-ÞŒŸ]/;

const FR_CHAR_SET = new Set([
  " ", "'", "-", ",", ".", "?", "!", ";", ":", '"', "(", ")", "—", "…",
  ..."abcdefghijklmnopqrstuvwxyz",
  ..."ABCDEFGHIJKLMNOPQRSTUVWXYZ",
  ..."àâäæçéèêëîïôöœùûüÿ",
  ..."ÀÂÄÆÇÉÈÊËÎÏÔÖŒÙÛÜŸ",
]);

const FR_MONTH_AFTER_DAY =
  "(?:1er|[12]?\\d|3[01])\\s+" +
  "(?:janv\\.|févr\\.|avr\\.|juill?\\.|sept\\.|oct\\.|nov\\.|déc\\.|" +
  `(?:janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre)${BR})`;

const FR_DAYS_ABBR = [
  [new RegExp(`${BL}([Ll])un\\.\\s*(?=${FR_MONTH_AFTER_DAY})`, "giu"), "lundi "],
  [new RegExp(`${BL}([Mm])ar\\.\\s*(?=${FR_MONTH_AFTER_DAY})`, "giu"), "mardi "],
  [new RegExp(`${BL}([Mm])er\\.\\s*(?=${FR_MONTH_AFTER_DAY})`, "giu"), "mercredi "],
  [new RegExp(`${BL}([Jj])eu\\.\\s*(?=${FR_MONTH_AFTER_DAY})`, "giu"), "jeudi "],
  [new RegExp(`${BL}([Vv])en\\.\\s*(?=${FR_MONTH_AFTER_DAY})`, "giu"), "vendredi "],
  [new RegExp(`${BL}([Ss])am\\.\\s*(?=${FR_MONTH_AFTER_DAY})`, "giu"), "samedi "],
  [new RegExp(`${BL}([Dd])im\\.\\s*(?=${FR_MONTH_AFTER_DAY})`, "giu"), "dimanche "],
];

// Match day abbreviations case-sensitively on the 2nd/3rd letters (lun./Lun., not LUN.) while allowing
// case-insensitive month names in lookahead: verify the day body manually in callback.
const FR_DAY_PREFIX_CHECK = /^[LlMmJjVvSsDd][a-z]{2}\./;

const FR_OTHER_MONTH =
  "(?:janv\\.|févr\\.|avr\\.|juill?\\.|oct\\.|nov\\.|déc\\.|" +
  `(?:janvier|février|mars|avril|mai|juin|juillet|août|octobre|novembre|décembre)${BR})`;

const FR_MONTHS_ABBR = [
  [new RegExp(`${BL}([Jj])anv\\.`, "gu"), "janvier"],
  [new RegExp(`${BL}([Ff])évr\\.`, "gu"), "février"],
  [new RegExp(`${BL}([Aa])vr\\.`, "gu"), "avril"],
  [new RegExp(`${BL}([Jj])uill?\\.`, "gu"), "juillet"],
  [new RegExp(`${BL}(\\d{1,2}|1er|premier)\\s+sept\\.`, "giu"), null],
  [new RegExp(`${BL}([Ss])ept\\.(?=\\s+(?:(?:19|20)\\d{2}${BR}|(?:à|au|-|–|—)\\s+${FR_OTHER_MONTH}))`, "gu"), "septembre"],
  [new RegExp(`${BL}([Oo])ct\\.`, "gu"), "octobre"],
  [new RegExp(`${BL}([Nn])ov\\.`, "gu"), "novembre"],
  [new RegExp(`${BL}([Dd])éc\\.`, "gu"), "décembre"],
];

const UNIT_NUM_SRC = "(?<!\\d)(?:[1-9]\\d{0,2}(?:[ .]\\d{3})+|\\d+)(?:[.,]\\d+)?";

const MEASUREMENT_UNITS = [
  [new RegExp(`(${UNIT_NUM_SRC})\\s*[Kk]o/s${BR}`, "gu"), "kilooctet par seconde", "kilooctets par seconde", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*Mo/s${BR}`, "gu"), "mégaoctet par seconde", "mégaoctets par seconde", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*Go/s${BR}`, "gu"), "gigaoctet par seconde", "gigaoctets par seconde", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*To/s${BR}`, "gu"), "téraoctet par seconde", "téraoctets par seconde", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*(?:[Kk]b/s|[Kk]bps)${BR}`, "gu"), "kilobit par seconde", "kilobits par seconde", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*(?:Mb/s|Mbps)${BR}`, "gu"), "mégabit par seconde", "mégabits par seconde", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*(?:Gb/s|Gbps)${BR}`, "gu"), "gigabit par seconde", "gigabits par seconde", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*[Kk]o${BR}`, "gu"), "kilooctet", "kilooctets", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*Mo${BR}`, "gu"), "mégaoctet", "mégaoctets", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*Go${BR}`, "gu"), "gigaoctet", "gigaoctets", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*To${BR}`, "gu"), "téraoctet", "téraoctets", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*kHz${BR}`, "gu"), "kilohertz", "kilohertz", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*MHz${BR}`, "gu"), "mégahertz", "mégahertz", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*kWh${BR}`, "gu"), "kilowattheure", "kilowattheures", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*MWh${BR}`, "gu"), "mégawattheure", "mégawattheures", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*kW${BR}`, "gu"), "kilowatt", "kilowatts", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*MW${BR}`, "gu"), "mégawatt", "mégawatts", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*dB${BR}`, "gu"), "décibel", "décibels", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*mA${BR}`, "gu"), "milliampère", "milliampères", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*ms${BR}`, "gu"), "milliseconde", "millisecondes", true],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*us${BR}`, "gu"), "microseconde", "microsecondes", true],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*mg${BR}`, "gu"), "milligramme", "milligrammes", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*ml${BR}`, "gu"), "millilitre", "millilitres", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*cl${BR}`, "gu"), "centilitre", "centilitres", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*dl${BR}`, "gu"), "décilitre", "décilitres", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*ha${BR}`, "gu"), "hectare", "hectares", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*min${BR}`, "gu"), "minute", "minutes", true],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*kg${BR}`, "gu"), "kilogramme", "kilogrammes", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*km${BR}`, "gu"), "kilomètre", "kilomètres", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*cm${BR}`, "gu"), "centimètre", "centimètres", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*mm${BR}`, "gu"), "millimètre", "millimètres", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*g(?![\\p{L}\\p{N}_'’ʼ])`, "gu"), "gramme", "grammes", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*m(?![\\p{L}\\p{N}_'’ʼ])`, "gu"), "mètre", "mètres", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*[Ll](?![\\p{L}\\p{N}_'’ʼ])`, "gu"), "litre", "litres", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s+s(?![\\p{L}\\p{N}_'’ʼ])`, "gu"), "seconde", "secondes", true],
];

const SINGLE_LETTER_UNITS = [
  [new RegExp(`(${UNIT_NUM_SRC})\\s*V(?![\\p{L}\\p{N}_'’ʼ])`, "gu"), "volt", "volts", false],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*A(?![\\p{L}\\p{N}_'’ʼ])`, "gu"), "ampère", "ampères", true],
  [new RegExp(`(${UNIT_NUM_SRC})\\s*W(?![\\p{L}\\p{N}_'’ʼ])`, "gu"), "watt", "watts", false],
];

export function intToFrench(n) {
  if (typeof n === "string") return intToFrenchStr(n);
  n = Math.trunc(Number(n));
  if (n < 0) return "moins " + intToFrench(-n);
  if (n < 20) return UNITS[n];
  if (n < 70) {
    const t = Math.trunc(n / 10), u = n % 10;
    if (u === 0) return TENS[t];
    return u === 1 ? `${TENS[t]} et un` : `${TENS[t]}-${UNITS[u]}`;
  }
  if (n < 80) {
    const u = n - 60;
    return u === 11 ? "soixante et onze" : `soixante-${UNITS[u]}`;
  }
  if (n < 100) {
    const u = n - 80;
    return u === 0 ? "quatre-vingts" : `quatre-vingt-${UNITS[u]}`;
  }
  if (n < 1000) {
    const h = Math.trunc(n / 100), rest = n % 100;
    const prefix = h === 1 ? "cent" : rest === 0 ? `${UNITS[h]} cents` : `${UNITS[h]} cent`;
    return rest === 0 ? prefix : `${prefix} ${intToFrench(rest)}`;
  }
  if (n < 1_000_000) {
    const k = Math.trunc(n / 1000), rest = n % 1000;
    const prefix = k === 1 ? "mille" : `${intToFrench(k)} mille`;
    return rest === 0 ? prefix : `${prefix} ${intToFrench(rest)}`;
  }
  if (n < 1_000_000_000) {
    const m = Math.trunc(n / 1_000_000), rest = n % 1_000_000;
    const prefix = `${intToFrench(m)} ${m === 1 ? "million" : "millions"}`;
    return rest === 0 ? prefix : `${prefix} ${intToFrench(rest)}`;
  }
  if (n < 1_000_000_000_000) {
    const b = Math.trunc(n / 1_000_000_000), rest = n % 1_000_000_000;
    const prefix = `${intToFrench(b)} ${b === 1 ? "milliard" : "milliards"}`;
    return rest === 0 ? prefix : `${prefix} ${intToFrench(rest)}`;
  }
  return String(n).split("").map((d) => UNITS[Number(d)]).join(" ");
}

function intToFrenchStr(digits, feminine = false) {
  const clean = String(digits).replace(/[ .]/g, "");
  if (clean.length >= 13) {
    return clean.split("").map((d) => UNITS[Number(d)]).join(" ");
  }
  const n = Number(clean);
  let word = intToFrench(n);
  if (feminine && n % 10 === 1 && n % 100 !== 11 && word.endsWith("un")) {
    word = word + "e";
  }
  return word;
}

function ordinalFr(n, feminine = false, plural = false) {
  let base;
  if (n === 1) {
    base = feminine ? "première" : "premier";
  } else {
    let word = intToFrench(n);
    if (word.endsWith("vingts") || word.endsWith("cents")) word = word.slice(0, -1);
    if (word.endsWith("e")) word = word.slice(0, -1);
    else if (word.endsWith("q")) word += "u";
    else if (word.endsWith("f")) word = word.slice(0, -1) + "v";
    base = word + "ième";
  }
  return plural ? base + "s" : base;
}

function romanToInt(token) {
  if (!token || !ROMAN_VALID.test(token)) return null;
  let total = 0, prev = 0;
  for (let i = token.length - 1; i >= 0; i--) {
    const val = ROMAN_VALS[token[i]];
    total = val < prev ? total - val : total + val;
    prev = val;
  }
  return total;
}

function parseNumericValue(numStr) {
  let s = numStr.trim().replace(/\s+/g, "");
  if (s.includes(",")) {
    s = s.replace(/\./g, "").replace(",", ".");
  } else if (DOT_THOUSANDS_RE.test(s)) {
    s = s.replace(/\./g, "");
  }
  const val = Number(s);
  return Number.isFinite(val) ? val : 2;
}

const INT_PLAIN_OR_GROUPED_RE = /^(?:[1-9]\d{0,2}(?:[ .]\d{3})+|[1-9]\d*)$/;
const ELIDE_DE_UNITS_RE = /^(?:[aeiouyàâäéèêëîïôöùûüœæ]|hectare|heure)/i;

function isRoundMillionInt(numStr) {
  const s = numStr.trim();
  if (!INT_PLAIN_OR_GROUPED_RE.test(s)) return false;
  const clean = s.replace(/[ .]/g, "");
  if (clean.length >= 13) return false;
  const n = Number(clean);
  return n >= 1_000_000 && n % 1_000_000 === 0;
}

function unitWithMillionPrep(unit) {
  if (unit.startsWith("de ") || unit.startsWith("d'")) return unit;
  return ELIDE_DE_UNITS_RE.test(unit) ? `d'${unit}` : `de ${unit}`;
}

function formatUnit(numStr, singular, plural, feminine = false) {
  const val = parseNumericValue(numStr);
  const unit = Math.abs(val) < 2 ? singular : plural;
  const s = numStr.trim();
  if (isRoundMillionInt(s)) {
    return `${intToFrenchStr(s)} ${unitWithMillionPrep(unit)}`;
  }
  if (/^(?:[1-9]\d{0,2}(?:[ .]\d{3})+|\d+)$/.test(s)) {
    return `${intToFrenchStr(s, feminine)} ${unit}`;
  }
  return `${s} ${unit}`;
}

function phonePair(pair) {
  if (pair === "00") return "zéro zéro";
  if (pair.length === 2 && pair[0] === "0") return `zéro ${intToFrench(Number(pair[1]))}`;
  return intToFrench(Number(pair));
}

function spellDecimal(wholeStr, fracStr) {
  const s = wholeStr.trim();
  const whole = (s.length > 1 && s.startsWith("0") && !s.includes(" ") && !s.includes("."))
    ? spellLeadingZeros(s)
    : intToFrenchStr(s);
  const frac = fracStr.length > 1 && fracStr[0] === "0"
    ? fracStr.split("").map((d) => UNITS[Number(d)]).join(" ")
    : intToFrenchStr(fracStr);
  return `${whole} virgule ${frac}`;
}

function spellLeadingZeros(digits, feminine = false) {
  if (/^0+$/.test(digits)) return Array.from(digits, () => "zéro").join(" ");
  const stripped = digits.replace(/^0+/, "");
  const nZeros = digits.length - stripped.length;
  const prefix = Array.from({ length: nZeros }, () => "zéro").join(" ");
  return `${prefix} ${intToFrenchStr(stripped, feminine)}`;
}

function expandYearSpan(match, y1s, y2s) {
  const y1 = Number(y1s), y2 = Number(y2s);
  if (y2s.length === 4 && y1 < y2 && y2 <= y1 + 10) return `${y1s} ${y2s}`;
  if (y2s.length === 2 && y2 === (y1 + 1) % 100) return `${y1s} ${y2s}`;
  return match;
}

const NON_NFD_LATIN_MAP = {
  ø: "o", Ø: "O", ł: "l", Ł: "L", đ: "d", Đ: "D",
  ð: "d", Ð: "D", þ: "th", Þ: "Th", ß: "ss", ı: "i", İ: "I",
};

function foldNonFrenchDiacritics(text) {
  let out = "";
  for (const ch of text) {
    if (FR_CHAR_SET.has(ch) || /\s/.test(ch)) {
      out += ch;
      continue;
    }
    if (ch in NON_NFD_LATIN_MAP) {
      out += NON_NFD_LATIN_MAP[ch];
      continue;
    }
    if (/\p{L}/u.test(ch)) {
      const base = ch.normalize("NFD").replace(/\p{M}/gu, "");
      if (base && Array.from(base).every((c) => FR_CHAR_SET.has(c))) {
        out += base;
        continue;
      }
    }
    out += ch;
  }
  return out;
}

function normalizeAllCapsSentence(text) {
  if (!text || !CAPS_UPPER_RE.test(text) || CAPS_LOWER_RE.test(text)) return text;
  const matches = Array.from(text.matchAll(CAPS_WORD_RE));
  if (matches.filter((m) => m[0].length >= 2).length < 2) return text;

  const keepUpper = (idx) => {
    const m = matches[idx];
    const tok = m[0];
    const start = m.index;
    const end = start + tok.length;
    if (CAPS_KEEP_ACRONYMS.has(tok)) return true;
    if (tok.length >= 2 && tok.length <= 5 && !CAPS_VOWEL_RE.test(tok) && !CAPS_LOWER_UNITS_ABBRS.has(tok)) return true;
    if (tok.length === 1) {
      const prevCh = start > 0 ? text[start - 1] : "";
      if ((tok === "C" || tok === "F") && /°[ \t\u00a0\u202f]*$/.test(text.slice(0, start))) return true;
      if ((tok === "L" || tok === "V" || tok === "A" || tok === "W") && /[0-9][ \t\u00a0\u202f]*$/.test(text.slice(0, start)) && (end === text.length || !/\p{L}/u.test(String.fromCodePoint(text.codePointAt(end))))) return true;
      if (tok === "M" && end < text.length && text[end] === "." && ["", " ", "\t", "\u00a0", "\u202f", "\n", "(", '"', "«"].includes(prevCh)) return true;
      if (tok === "M" && end < text.length && (text[end] === "€" || text[end] === "$" || text[end] === "£") && /[0-9][ \t\u00a0\u202f]*$/.test(text.slice(0, start))) return true;
      if (tok === "N" && text.slice(start, start + 4) === "N.B.") return true;
      if (tok === "B" && start >= 2 && text.slice(start - 2, start + 2) === "N.B.") return true;
    }
    if (idx > 0 && CAPS_ROMAN_NUM_RE.test(tok) && CAPS_ROMAN_CTX.has(matches[idx - 1][0])) {
      const prevEnd = matches[idx - 1].index + matches[idx - 1][0].length;
      if (!text.slice(prevEnd, start).trim()) return true;
    }
    return false;
  };

  const keepFlags = matches.map((_, i) => keepUpper(i));
  if (!matches.some((m, i) => !keepFlags[i] && m[0].length >= 2)) return text;

  let out = "";
  let cursor = 0;
  let capitalizedFirst = false;
  for (let i = 0; i < matches.length; i++) {
    const m = matches[i];
    const tok = m[0];
    out += text.slice(cursor, m.index);
    if (keepFlags[i]) {
      out += tok;
      if (!capitalizedFirst) capitalizedFirst = true;
    } else {
      let low = tok.toLowerCase();
      if (!capitalizedFirst) {
        low = low[0].toUpperCase() + low.slice(1);
        capitalizedFirst = true;
      }
      out += low;
    }
    cursor = m.index + tok.length;
  }
  out += text.slice(cursor);
  return out;
}

export function prepareFrenchStructure(text) {
  if (!text || !text.trim()) return text;
  text = text.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  text = text.split("\n").map((ln) => normalizeAllCapsSentence(ln)).join("\n");
  let lines = text.split("\n");
  if (lines.some((ln) => /^\s*[-•*]\s+\S/.test(ln))) {
    lines = lines.map((ln) => {
      const m = ln.match(/^\s*[-•*]\s+(.+?)\s*$/);
      if (!m) return ln;
      const item = m[1];
      return ".!?…,:;".includes(item.slice(-1)) ? item : item + ".";
    });
    text = lines.join("\n");
  }
  const numLines = lines.filter((ln) => /^\s*\d{1,2}[.)]\s+\S/.test(ln)).length;
  const afterColon = lines.some((ln, i) => i > 0 && lines[i - 1].trimEnd().endsWith(":") && /^\s*1[.)]\s+\S/.test(ln));
  if (numLines >= 2 || afterColon) {
    lines = lines.map((ln) => {
      const m = ln.match(/^\s*(\d{1,2})[.)]\s+(.+?)\s*$/);
      if (!m) return ln;
      const item = m[2];
      return `${m[1]}, ${".!?…,:;".includes(item.slice(-1)) ? item : item + "."}`;
    });
    text = lines.join("\n");
  }

  text = text.replace(/(?<=\S)\s+»/g, "»").replace(/«\s+/g, "«");
  text = text.replace(/^\s*—\s*/, "").replace(/(?<=[.!?…])\s+—\s+(?=[A-ZÀ-ÖØ-ÞŒ«"])/g, " ");

  for (const [re, repl] of FR_DAYS_ABBR) {
    text = text.replace(re, (match, first) => {
      if (!FR_DAY_PREFIX_CHECK.test(match)) return match;
      return first === first.toUpperCase() ? repl[0].toUpperCase() + repl.slice(1) : repl;
    });
  }
  for (const [re, repl] of FR_MONTHS_ABBR) {
    text = text.replace(re, (match, g1, offset, full) => {
      const suffix = CAP_SENTENCE_START_RE.test(full.slice(offset + match.length)) ? "." : "";
      if (repl === null) return `${g1} septembre${suffix}`;
      const word = g1 === g1.toUpperCase() ? repl[0].toUpperCase() + repl.slice(1) : repl;
      return word + suffix;
    });
  }

  const keepDot = (word) => (match, offset, full) =>
    word + (CAP_SENTENCE_START_RE.test(full.slice(offset + match.length)) ? "." : "");

  text = text.replace(new RegExp(`${BL}N\\.B\\.`, "gu"), "Nota béné");
  text = text.replace(new RegExp(`${BL}c\\.-à-d\\.`, "giu"), "c'est-à-dire");
  text = text.replace(new RegExp(`${BL}et\\s+suiv\\.`, "giu"), keepDot("et suivantes"));
  text = text.replace(new RegExp(`${BL}hab\\./km²`, "giu"), "habitants par kilomètre carré");
  text = text.replace(/(?<![\d,.])1\s*c\.\s*à\s*s\./giu, "une cuillère à soupe");
  text = text.replace(new RegExp(`${BL}(\\d+)\\s*c\\.\\s*à\\s*s\\.`, "giu"), (_, n) => `${intToFrenchStr(n, true)} cuillères à soupe`);
  text = text.replace(/(?<![\d,.])1\s*c\.\s*à\s*c\./giu, "une cuillère à café");
  text = text.replace(new RegExp(`${BL}(\\d+)\\s*c\\.\\s*à\\s*c\\.`, "giu"), (_, n) => `${intToFrenchStr(n, true)} cuillères à café`);
  text = text.replace(new RegExp(`${BL}Pr\\.?\\s+(?=[A-ZÀ-ÖØ-ÞŒ])`, "gu"), "Professeur ");
  text = text.replace(new RegExp(`${BL}Me\\.?\\s+(?=[A-ZÀ-ÖØ-ÞŒ])`, "gu"), "Maître ");
  text = text.replace(new RegExp(`${BL}Dr\\.?\\s+(?=[A-ZÀ-ÖØ-ÞŒ])`, "gu"), "Docteur ");
  text = text.replace(new RegExp(`${BL}Av\\.\\s+(?=(?:[A-ZÀ-ÖØ-ÞŒ]|(?:de|du|des)\\s|d['’]|l['’]))(?!J\\.-?C)`, "gu"), "Avenue ");
  text = text.replace(new RegExp(`${BL}av\\.\\s+(?=(?:[A-ZÀ-ÖØ-ÞŒ]|(?:de|du|des)\\s|d['’]|l['’]))(?!J\\.-?C)`, "gu"), "avenue ");
  text = text.replace(new RegExp(`${BL}Bd\\.[ \\t\\u00a0\\u202f]+(?=(?:[A-ZÀ-ÖØ-ÞŒ]|(?:de|du|des)[ \\t\\u00a0\\u202f]|d['’]|l['’]))`, "gu"), "Boulevard ");
  text = text.replace(new RegExp(`${BL}bd\\.[ \\t\\u00a0\\u202f]+(?=(?:[A-ZÀ-ÖØ-ÞŒ]|(?:de|du|des)[ \\t\\u00a0\\u202f]|d['’]|l['’]))`, "gu"), "boulevard ");
  text = text.replace(new RegExp(`${BL}Bd[ \\t\\u00a0\\u202f]+(?=[A-ZÀ-ÖØ-ÞŒ])`, "gu"), "Boulevard ");
  text = text.replace(/((?:^|[ \t\u00a0\u202f,(])[0-9]{1,4}(?:[ \t\u00a0\u202f]*(?:bis|ter))?,?[ \t\u00a0\u202f]+)(?:Bd|bd)[ \t\u00a0\u202f]+(?=(?:[A-ZÀ-ÖØ-ÞŒ]|(?:de|du|des)[ \t\u00a0\u202f]|d['’]|l['’]))/gu, "$1boulevard ");
  text = text.replace(new RegExp(`${BL}Rte\\.[ \\t\\u00a0\\u202f]+(?=(?:[A-ZÀ-ÖØ-ÞŒ]|(?:de|du|des|nationale|départementale|forestière)[ \\t\\u00a0\\u202f]|d['’]|l['’]))`, "gu"), "Route ");
  text = text.replace(new RegExp(`${BL}rte\\.[ \\t\\u00a0\\u202f]+(?=(?:[A-ZÀ-ÖØ-ÞŒ]|(?:de|du|des|nationale|départementale|forestière)[ \\t\\u00a0\\u202f]|d['’]|l['’]))`, "gu"), "route ");
  text = text.replace(/((?:^|[ \t\u00a0\u202f,(])[0-9]{1,4}(?:[ \t\u00a0\u202f]*(?:bis|ter))?,?[ \t\u00a0\u202f]+)(?:Rte|rte)[ \t\u00a0\u202f]+(?=(?:[A-ZÀ-ÖØ-ÞŒ]|(?:de|du|des|nationale|départementale|forestière)[ \t\u00a0\u202f]|d['’]|l['’]))/gu, "$1route ");
  text = text.replace(new RegExp(`${BL}(?:Rte|RTE)[ \\t\\u00a0\\u202f]+(?=(?:[Nn]ationale|[Dd]épartementale|[Ff]orestière|NATIONALE|DÉPARTEMENTALE|FORESTIÈRE)${BR})`, "gu"), "Route ");
  text = text.replace(new RegExp(`${BL}rte[ \\t\\u00a0\\u202f]+(?=(?:nationale|départementale|forestière)${BR})`, "gu"), "route ");
  text = text.replace(new RegExp(`${BL}St\\.\\s+(?=[A-ZÀ-ÖØ-ÞŒ])`, "gu"), "Saint ");
  text = text.replace(new RegExp(`${BL}Ste\\.\\s+(?=[A-ZÀ-ÖØ-ÞŒ])`, "gu"), "Sainte ");
  text = text.replace(new RegExp(`${BL}Bât\\.\\s*`, "gu"), "Bâtiment ");
  text = text.replace(new RegExp(`${BL}bât\\.\\s*`, "gu"), "bâtiment ");
  text = text.replace(new RegExp(`${BL}Esc\\.\\s*`, "gu"), "Escalier ");
  text = text.replace(new RegExp(`${BL}esc\\.\\s*`, "gu"), "escalier ");
  text = text.replace(new RegExp(`${BL}Pp\\.\\s*(?=\\d)`, "gu"), "Pages ");
  text = text.replace(new RegExp(`${BL}pp\\.\\s*(?=\\d)`, "gu"), "pages ");
  text = text.replace(new RegExp(`${BL}Art\\.\\s*(?=\\d)`, "gu"), "Article ");
  text = text.replace(new RegExp(`${BL}art\\.\\s*(?=\\d)`, "gu"), "article ");
  text = text.replace(new RegExp(`${BL}Tél\\.\\s*`, "gu"), "Téléphone ");
  text = text.replace(new RegExp(`${BL}tél\\.\\s*`, "gu"), "téléphone ");
  text = text.replace(new RegExp(`(?<![A-ZÀ-ÖØ-ÞŒ]\\.\\s)(?<!\\.)${BL}M\\.\\s+(?=[A-Za-zÀ-ÖØ-öø-ÿŒœ])`, "gu"), "Monsieur ");
  text = text.replace(new RegExp(`${BL}MM\\.\\s*`, "gu"), "Messieurs ");
  text = text.replace(new RegExp(`${BL}Mme${BR}\\.?\\s*`, "gu"), "Madame ");
  text = text.replace(new RegExp(`${BL}mme${BR}\\.?\\s*`, "gu"), "madame ");
  text = text.replace(new RegExp(`${BL}Mlle${BR}\\.?\\s*`, "gu"), "Mademoiselle ");
  text = text.replace(new RegExp(`${BL}mlle${BR}\\.?\\s*`, "gu"), "mademoiselle ");
  text = text.replace(new RegExp(`${BL}Mgr\\.?\\s+`, "gu"), "Monseigneur ");
  text = text.replace(new RegExp(`${BL}av\\.\\s*J\\.-?C\\.?`, "gu"), keepDot("avant Jésus-Christ"));
  text = text.replace(new RegExp(`${BL}ap\\.\\s*J\\.-?C\\.?`, "gu"), keepDot("après Jésus-Christ"));
  text = text.replace(new RegExp(`${BL}par\\s+ex\\.`, "gu"), "par exemple");
  text = text.replace(new RegExp(`${BL}[Cc]f\\.\\s*`, "gu"), "confère ");
  text = text.replace(new RegExp(`${BL}etc\\.`, "gu"), keepDot("et cetera"));
  text = text.replace(new RegExp(`${BL}hab\\./`, "gu"), "habitants par ");
  text = text.replace(new RegExp(`${BL}p\\.\\s*(?=\\d)`, "gu"), "page ");
  text = text.replace(new RegExp(`${BL}fig\\.\\s*(?=\\d)`, "gu"), "figure ");
  text = text.replace(new RegExp(`${BL}vol\\.\\s*(?=\\d)`, "gu"), "volume ");
  text = text.replace(new RegExp(`${BL}Chap\\.\\s*(?=\\d|[IVX]+${BR})`, "gu"), "Chapitre ");
  text = text.replace(new RegExp(`${BL}chap\\.\\s*(?=\\d|[IVX]+${BR})`, "gu"), "chapitre ");
  text = text.replace(new RegExp(`${BL}env\\.\\s*(?=\\d)`, "gu"), "environ ");
  return text;
}

export function normalizeFrenchForG2P(text) {
  // 0. Structural & abbreviation cleanup.
  text = prepareFrenchStructure(text);

  // 1. Pre-NFKC apostrophes, nº/n°, vulgar fractions, superscripts & micro prefix.
  text = text.replace(/[‘’‚‛`´ʼʻʹ′]/g, (c) => PRE_NFKC_APOS_MAP[c] || c);
  text = text.replace(new RegExp(`${BL}[nN][°º]\\s*`, "gu"), "numéro ");
  text = text.replace(/(\d)\s*([½¼¾⅓⅔])/g, (_, d, f) => `${d} ${MIXED_FRAC_WORDS[f]}`);
  text = text.replace(/(?<!\d)½/g, "1/2").replace(/(?<!\d)¼/g, "1/4").replace(/(?<!\d)¾/g, "3/4")
             .replace(/(?<!\d)⅓/g, "1/3").replace(/(?<!\d)⅔/g, "2/3");
  text = text.replace(/≥/g, " supérieur ou égal à ").replace(/≤/g, " inférieur ou égal à ").replace(/≠/g, " différent de ");
  text = text.replace(/(?<=[0-9A-Za-zÀ-ÖØ-öø-ÿŒœ)%°])[ \t\u00a0\u202f]*>=[ \t\u00a0\u202f]*(?=[-+]?[0-9]|[A-Za-zÀ-ÖØ-öø-ÿŒœ(])/g, " supérieur ou égal à ");
  text = text.replace(/(?<=[0-9A-Za-zÀ-ÖØ-öø-ÿŒœ)%°])[ \t\u00a0\u202f]*<=[ \t\u00a0\u202f]*(?=[-+]?[0-9]|[A-Za-zÀ-ÖØ-öø-ÿŒœ(])/g, " inférieur ou égal à ");
  text = text.replace(/(?<=[0-9A-Za-zÀ-ÖØ-öø-ÿŒœ)%°])[ \t\u00a0\u202f]*!=[ \t\u00a0\u202f]*(?=[-+]?[0-9]|[A-Za-zÀ-ÖØ-öø-ÿŒœ(])/g, " différent de ");
  text = text.replace(/(^|[ \t\u00a0\u202f\n(])>=[ \t\u00a0\u202f]*(?=[-+]?[0-9])/g, "$1supérieur ou égal à ");
  text = text.replace(/(^|[ \t\u00a0\u202f\n(])<=[ \t\u00a0\u202f]*(?=[-+]?[0-9])/g, "$1inférieur ou égal à ");
  text = text.replace(/(^|[ \t\u00a0\u202f\n(])!=[ \t\u00a0\u202f]*(?=[-+]?[0-9])/g, "$1différent de ");
  text = text.replace(/(?<=[0-9A-Za-zÀ-ÖØ-öø-ÿŒœ)%°])[ \t\u00a0\u202f]+>[ \t\u00a0\u202f]+(?=[-+]?[0-9]|[A-Za-zÀ-ÖØ-öø-ÿŒœ(])/g, " supérieur à ");
  text = text.replace(/(?<=[0-9A-Za-zÀ-ÖØ-öø-ÿŒœ)%°])[ \t\u00a0\u202f]+<[ \t\u00a0\u202f]+(?=[-+]?[0-9]|[A-Za-zÀ-ÖØ-öø-ÿŒœ(])/g, " inférieur à ");
  const heartGuard = `(?!3(?!(?:[0-9%°€$£]|[.,][0-9]|[ \\t\\u00a0\\u202f]*(?:ms|min|km|cm|mm|kg|mg|ml|cl|dl|Go|Mo|Ko|To|Hz|kHz|MHz|GHz|dB|kW|MW|[µμ][sgm]|(?:k|c|m)?m[²³]|[smgLlhWVA])(?![A-Za-zÀ-ÖØ-öø-ÿŒœ]))))`;
  text = text.replace(/((?:(?<![0-9A-Za-zÀ-ÖØ-öø-ÿŒœ</=.])[0-9]+(?:[.,][0-9]+)?|[)%°]))[ \t\u00a0\u202f]*>[ \t\u00a0\u202f]*(?=[-+]?[0-9]|[A-Za-zÀ-ÖØ-öø-ÿŒœ](?![A-Za-zÀ-ÖØ-öø-ÿŒœ>]))/g, "$1 supérieur à ");
  text = text.replace(new RegExp(`((?:(?<![0-9A-Za-zÀ-ÖØ-öø-ÿŒœ</=.])[0-9]+(?:[.,][0-9]+)?|[)%°]))[ \\t\\u00a0\\u202f]*<[ \\t\\u00a0\\u202f]*(?=${heartGuard}[-+]?[0-9]|[A-Za-zÀ-ÖØ-öø-ÿŒœ](?![A-Za-zÀ-ÖØ-öø-ÿŒœ>]))`, "gu"), "$1 inférieur à ");
  text = text.replace(/((?<![A-Za-zÀ-ÖØ-öø-ÿŒœ</=])[A-Za-zÀ-ÖØ-öø-ÿŒœ])[ \t\u00a0\u202f]*>[ \t\u00a0\u202f]*(?=[-+]?[0-9]|[A-Za-zÀ-ÖØ-öø-ÿŒœ](?![A-Za-zÀ-ÖØ-öø-ÿŒœ>]))/g, "$1 supérieur à ");
  text = text.replace(new RegExp(`((?<![A-Za-zÀ-ÖØ-öø-ÿŒœ</=])[A-Za-zÀ-ÖØ-öø-ÿŒœ])[ \\t\\u00a0\\u202f]*<[ \\t\\u00a0\\u202f]*(?=${heartGuard}[-+]?[0-9]|[A-Za-zÀ-ÖØ-öø-ÿŒœ](?![A-Za-zÀ-ÖØ-öø-ÿŒœ>]))`, "gu"), "$1 inférieur à ");
  text = text.replace(/(?<=[^ \t\u00a0\u202f\n])[ \t\u00a0\u202f]+>(?=[-+]?[0-9])/g, " supérieur à ");
  text = text.replace(new RegExp(`(^|[ \\t\\u00a0\\u202f\\n])<(?=${heartGuard}[-+]?[0-9])`, "gu"), "$1inférieur à ");
  text = text.replace(new RegExp(`(${UNIT_NUM_SRC})\\s*m[³3]/s(?![\\p{L}\\p{N}_²³])`, "gu"), (_, n) => formatUnit(n, "mètre cube par seconde", "mètres cubes par seconde"));
  text = text.replace(new RegExp(`(${UNIT_NUM_SRC})\\s*m[³3]/h(?![\\p{L}\\p{N}_²³])`, "gu"), (_, n) => formatUnit(n, "mètre cube par heure", "mètres cubes par heure"));
  text = text.replace(new RegExp(`(${UNIT_NUM_SRC})\\s*km²(?![\\p{L}\\p{N}_²³])`, "gu"), (_, n) => formatUnit(n, "kilomètre carré", "kilomètres carrés"));
  text = text.replace(new RegExp(`(${UNIT_NUM_SRC})\\s*cm²(?![\\p{L}\\p{N}_²³])`, "gu"), (_, n) => formatUnit(n, "centimètre carré", "centimètres carrés"));
  text = text.replace(new RegExp(`(${UNIT_NUM_SRC})\\s*mm²(?![\\p{L}\\p{N}_²³])`, "gu"), (_, n) => formatUnit(n, "millimètre carré", "millimètres carrés"));
  text = text.replace(new RegExp(`(${UNIT_NUM_SRC})\\s*m²(?![\\p{L}\\p{N}_²³])`, "gu"), (_, n) => formatUnit(n, "mètre carré", "mètres carrés"));
  text = text.replace(new RegExp(`(${UNIT_NUM_SRC})\\s*cm³(?![\\p{L}\\p{N}_²³])`, "gu"), (_, n) => formatUnit(n, "centimètre cube", "centimètres cubes"));
  text = text.replace(new RegExp(`(${UNIT_NUM_SRC})\\s*mm³(?![\\p{L}\\p{N}_²³])`, "gu"), (_, n) => formatUnit(n, "millimètre cube", "millimètres cubes"));
  text = text.replace(new RegExp(`(${UNIT_NUM_SRC})\\s*m³(?![\\p{L}\\p{N}_²³])`, "gu"), (_, n) => formatUnit(n, "mètre cube", "mètres cubes"));
  text = text.replace(new RegExp(`${BL}km²`, "gu"), " kilomètres carrés")
             .replace(new RegExp(`${BL}cm²`, "gu"), " centimètres carrés")
             .replace(new RegExp(`${BL}mm²`, "gu"), " millimètres carrés")
             .replace(new RegExp(`${BL}m²`, "gu"), " mètres carrés")
             .replace(new RegExp(`${BL}cm³`, "gu"), " centimètres cubes")
             .replace(new RegExp(`${BL}mm³`, "gu"), " millimètres cubes")
             .replace(new RegExp(`${BL}m³`, "gu"), " mètres cubes");
  text = text.replace(new RegExp(`(${UNIT_NUM_SRC})\\s*²(?![\\p{L}\\p{N}_²³])`, "gu"), "$1 au carré");
  text = text.replace(new RegExp(`(${UNIT_NUM_SRC})\\s*³(?![\\p{L}\\p{N}_²³])`, "gu"), "$1 au cube");
  text = text.replace(new RegExp(`(${UNIT_NUM_SRC})\\s*[µμ]s${BR}`, "gu"), (_, n) => formatUnit(n, "microseconde", "microsecondes", true))
             .replace(new RegExp(`(${UNIT_NUM_SRC})\\s*[µμ]g${BR}`, "gu"), (_, n) => formatUnit(n, "microgramme", "microgrammes"))
             .replace(new RegExp(`(${UNIT_NUM_SRC})\\s*[µμ]m${BR}`, "gu"), (_, n) => formatUnit(n, "micromètre", "micromètres"));
  text = text.replace(/[µμ]/g, "micro");

  text = text.normalize("NFKC")
             .replace(/[‘’‚‛`´ʼʻʹ′]/g, (c) => PRE_NFKC_APOS_MAP[c] || c)
             .replace(/[“”„‟«»–―‐‑−\[\]{}]/g, (c) => QUOTE_MAP[c] || c);
  text = text.replace(/\.{3,}/g, "…").replace(/-{2,}|\s-\s/g, "—");
  text = text.replace(new RegExp(`${BL}([Gg]rand)'(?=[bcdfghjklmnpqrstvwxzçBDFGHJKLMNPQRSTVWXZÇ])`, "gu"), "$1-");

  // 2. Emails, URLs & phone numbers.
  const cleanDomain = (dom) => {
    const parts = dom.split(".");
    if (parts.length >= 2 && CCTLD_INITIALISMS.has(parts[parts.length - 1].toLowerCase())) {
      parts[parts.length - 1] = parts[parts.length - 1].toUpperCase();
    }
    return parts.map((p) => p.replace(/-/g, " tiret ")).join(" point ");
  };
  const cleanHost = (h) => (/^www\./i.test(h) ? "trois double vé point " + cleanDomain(h.slice(4)) : cleanDomain(h));
  text = text.replace(new RegExp(`${BL}([A-Za-z0-9._%+\\-]+)@([A-Za-z0-9.\\-]+\\.[A-Za-z]{2,})${BR}`, "gu"), (_, u, d) => {
    const user = EMAIL_LOCAL_INITIALISMS.has(u.toLowerCase())
      ? u.toUpperCase()
      : u.replace(/\./g, " point ").replace(/_/g, " ").replace(/-/g, " tiret ");
    return `${user} arobase ${cleanDomain(d)}`;
  });
  text = text.replace(new RegExp(`${BL}https?://([A-Za-z0-9.\\-]+[A-Za-z0-9\\-]+(?:/(?:[^\\s,;)]*[^\\s,;).!?])?)?)`, "gu"), (_, raw) => {
    const clean = raw.replace(/\/+$/, "");
    const slash = clean.indexOf("/");
    if (slash !== -1) {
      const host = clean.slice(0, slash), path = clean.slice(slash + 1);
      return `${cleanHost(host)} slash ${path.replace(/\//g, " slash ").replace(/\./g, " point ").replace(/[-_]/g, " ")}`;
    }
    return cleanHost(clean);
  });
  text = text.replace(new RegExp(`(?<=${W})@(?=${W})`, "gu"), " arobase ").replace(/_/g, " ");

  text = text.replace(new RegExp(`(?<!${W})\\+(33|32|41|352|1)[\\s.\\-]?(\\d)[\\s.\\-](\\d{2})[\\s.\\-](\\d{2})[\\s.\\-](\\d{2})[\\s.\\-](\\d{2})(?!\\d)`, "gu"),
    (_, c, d, p1, p2, p3, p4) => `plusse ${intToFrench(Number(c))}, ${intToFrench(Number(d))}, ${phonePair(p1)}, ${phonePair(p2)}, ${phonePair(p3)}, ${phonePair(p4)}`);
  text = text.replace(/(?<!\d)(0[1-9])[\s.\-](\d{2})[\s.\-](\d{2})[\s.\-](\d{2})[\s.\-](\d{2})(?!\d)/g,
    (_, p0, p1, p2, p3, p4) => `${phonePair(p0)}, ${phonePair(p1)}, ${phonePair(p2)}, ${phonePair(p3)}, ${phonePair(p4)}`);
  text = text.replace(/(?<!\d)(0[1-9])(\d{2})(\d{2})(\d{2})(\d{2})(?!\d)/g,
    (_, p0, p1, p2, p3, p4) => `${phonePair(p0)}, ${phonePair(p1)}, ${phonePair(p2)}, ${phonePair(p3)}, ${phonePair(p4)}`);

  // 3. Signs & everyday symbols.
  text = text.replace(/±/g, " plus ou moins ").replace(/&/g, " et ")
             .replace(/×/g, " fois ").replace(/÷/g, " divisé par ");
  text = text.replace(/(?<![<>!=])=(?![>=])/g, " égale ").replace(/§/g, " paragraphe ");
  text = text.replace(/~\s*(?=\d)/g, "environ ").replace(/~/g, " environ ");
  text = text.replace(/#\s*(?=\d)/g, "numéro ").replace(/#/g, " dièse ");
  text = text.replace(new RegExp(`(?<!${W})\\+(?=\\d)`, "gu"), "plusse ").replace(/\+/g, " plusse ");
  text = text.replace(new RegExp(`(?<![\\p{L}\\p{N}_.,-])-(?=\\d+(?:[.,]\\d+)?(?![/-]\\d))`, "gu"), "moins ");

  // 4. Dates & year spans.
  const fmtDate = (d, m, y) => `${Number(d) === 1 ? "premier" : intToFrench(Number(d))} ${MONTHS[Number(m) - 1]} ${intToFrench(Number(y))}`;
  text = text.replace(new RegExp(`${BL}(0?[1-9]|[12]\\d|3[01])/(0?[1-9]|1[0-2])/([12]\\d{3})${BR}`, "gu"), (_, d, m, y) => fmtDate(d, m, y));
  text = text.replace(new RegExp(`${BL}([12]\\d{3})-(0[1-9]|1[0-2])-(0[1-9]|[12]\\d|3[01])${BR}`, "gu"), (_, y, m, d) => fmtDate(d, m, y));
  text = text.replace(new RegExp(`(?<!/)${BL}((?:19|20)\\d{2})/(\\d{4}|\\d{2})${BR}(?!/\\d)`, "gu"), expandYearSpan);
  text = text.replace(new RegExp(`${BL}(le|du|au)\\s+(0[1-9]|[12]\\d|3[01])/(0[1-9]|1[0-2])${BR}(?!/\\d)`, "giu"),
    (_, p, d, m) => `${p} ${Number(d) === 1 ? "premier" : intToFrench(Number(d))} ${MONTHS[Number(m) - 1]}`);

  // 5. Fractions, dimensions & multipliers.
  text = text.replace(new RegExp(`${BL}24\\s*h\\s*/\\s*24${BR}`, "giu"), "vingt-quatre heures sur vingt-quatre");
  text = text.replace(new RegExp(`${BL}7\\s*j\\s*/\\s*7${BR}`, "giu"), "sept jours sur sept");
  text = text.replace(new RegExp(`(?<![\\d,.])1(?:/|\\u2044)2\\s*(?:heure|h)(?![\\p{L}\\p{N}_'’ʼ])`, "giu"), "une demi-heure");
  text = text.replace(new RegExp(`(?<![\\d,.])1(?:/|\\u2044)2\\s*[Ll](?![\\p{L}\\p{N}_'’ʼ])`, "gu"), "un demi-litre");
  text = text.replace(new RegExp(`(?<![\\d,.])1(?:/|\\u2044)4\\s*[Ll](?![\\p{L}\\p{N}_'’ʼ])`, "gu"), "un quart de litre");
  text = text.replace(new RegExp(`(?<![\\d,.])3(?:/|\\u2044)4\\s*[Ll](?![\\p{L}\\p{N}_'’ʼ])`, "gu"), "trois quarts de litre");
  text = text.replace(new RegExp(`(?<![\\d,.])1(?:/|\\u2044)2\\s*kg(?![\\p{L}\\p{N}_'’ʼ])`, "gu"), "un demi-kilogramme");
  text = text.replace(new RegExp(`(?<![\\d,.])1(?:/|\\u2044)2\\s*km(?![\\p{L}\\p{N}_'’ʼ])`, "gu"), "un demi-kilomètre");
  text = text.replace(new RegExp(`(?<![\\d,.])1(?:/|\\u2044)2${BR}`, "gu"), "un demi")
             .replace(new RegExp(`(?<![\\d,.])1(?:/|\\u2044)3${BR}`, "gu"), "un tiers")
             .replace(new RegExp(`(?<![\\d,.])2(?:/|\\u2044)3${BR}`, "gu"), "deux tiers")
             .replace(new RegExp(`(?<![\\d,.])1(?:/|\\u2044)4${BR}`, "gu"), "un quart")
             .replace(new RegExp(`(?<![\\d,.])3(?:/|\\u2044)4${BR}`, "gu"), "trois quarts");
  text = text.replace(/(?<=\d)\s*[xX]\s*(?=\d)/g, " fois ");
  text = text.replace(new RegExp(`(?<![\\d,.])(${UNIT_NUM_SRC})\\s*[xX]${BR}`, "gu"), (_, n) => formatUnit(n, "fois", "fois", true));

  // 6. Clock times ("1h30min", "14h30", "21h30", "9h05", "8h", "14:30").
  const clockHead = (h) => h === 0 ? "zéro heure" : h === 1 ? "une heure" : `${intToFrenchStr(String(h), true)} heures`;
  const fmtClockMin = (_, hStr, mStr) => {
    const h = Number(hStr), m = Number(mStr);
    const head = clockHead(h);
    if (m === 0) return head;
    return `${head} ${intToFrenchStr(String(m), true)} ${m < 2 ? "minute" : "minutes"}`;
  };
  const fmtClock = (_, hStr, mStr) => {
    const h = Number(hStr);
    const head = clockHead(h);
    return !mStr || mStr === "00" ? head : `${head} ${intToFrench(Number(mStr))}`;
  };
  const fmtMinSec = (_, mStr, sStr) => {
    const m = Number(mStr), s = Number(sStr);
    return `${intToFrenchStr(String(m), true)} ${m < 2 ? "minute" : "minutes"} ${intToFrenchStr(String(s), true)} ${s < 2 ? "seconde" : "secondes"}`;
  };
  // Large/grouped/decimal hour durations FIRST so "10 000 h", "1 000 000 h", "1,5 h" are never parsed as clock times.
  text = text.replace(
    new RegExp(`(?<![\\d.])([1-9]\\d{0,2}(?:[ .]\\d{3})+|[1-9]\\d{3,}|\\d+[.,]\\d+)\\s*[hH]${BR}`, "gu"),
    (_, n) => formatUnit(n, "heure", "heures", true),
  );
  text = text.replace(new RegExp(`(?<![\\d.,])${BL}(\\d{1,2}|[1-9]\\d{2})\\s*min\\s*([0-5]?\\d)\\s*s(?![\\p{L}\\p{N}_'’ʼ])`, "gu"), fmtMinSec);
  text = text.replace(new RegExp(`(?<![\\d.,])${BL}(\\d{1,2}|[1-9]\\d{2})\\s*[hH]\\s*([0-5]\\d)\\s*min${BR}`, "gu"), fmtClockMin);
  text = text.replace(new RegExp(`(?<![\\d.,])${BL}(\\d{1,2}|[1-9]\\d{2})\\s*[hH](?:\\s*([0-5]\\d))?${BR}`, "gu"), fmtClock);
  text = text.replace(new RegExp(`${BL}([01]?\\d|2[0-3]):([0-5]\\d)${BR}`, "gu"), fmtClock);

  // 7. Compound inline prices/heights & currencies.
  const numSrc = "(?<![\\d.])(?:[1-9]\\d{0,2}(?:[ .]\\d{3})+|\\d+)";
  const euroCents = (_, w, c) => {
    const rawWhole = w.trim();
    const cleanWhole = rawWhole.replace(/[ .]/g, "");
    const cn = Number(c);
    let wholeWord, wn, isRoundM;
    if (cleanWhole.length > 1 && cleanWhole.startsWith("0") && !rawWhole.includes(" ") && !rawWhole.includes(".")) {
      wholeWord = spellLeadingZeros(cleanWhole);
      wn = Number(cleanWhole);
      isRoundM = false;
    } else if (cleanWhole.length >= 13) {
      wholeWord = intToFrenchStr(rawWhole);
      wn = 2;
      isRoundM = false;
    } else {
      wn = Number(cleanWhole);
      wholeWord = wn === 1 ? "un" : intToFrench(wn);
      isRoundM = wn >= 1_000_000 && wn % 1_000_000 === 0;
    }
    const unit = isRoundM ? "d'euros" : (wn < 2 ? "euro" : "euros");
    const base = `${wholeWord} ${unit}`;
    if (cn === 0) return base;
    if (cn < 10 || isRoundM) {
      const cUnit = cn === 1 ? "centime" : "centimes";
      return `${base} et ${intToFrench(cn)} ${cUnit}`;
    }
    return `${base} ${intToFrench(cn)}`;
  };
  text = text.replace(new RegExp(`(${numSrc})\\s*€\\s*(\\d{2})${BR}`, "gu"), euroCents);
  text = text.replace(new RegExp(`${BL}(\\d{1,2})\\s*m\\s*(\\d{2})${BR}`, "gu"),
    (_, m1, cm) => `${Number(m1) === 1 ? "un mètre" : intToFrench(Number(m1)) + " mètres"} ${intToFrench(Number(cm))}`);

  for (const [esc, sm, pm, smd, pmd, kl] of [
    ["€", "million d'euros", "millions d'euros", "milliard d'euros", "milliards d'euros", "mille euros"],
    [`EUR${BR}`, "million d'euros", "millions d'euros", "milliard d'euros", "milliards d'euros", "mille euros"],
    ["\\$", "million de dollars", "millions de dollars", "milliard de dollars", "milliards de dollars", "mille dollars"],
    [`USD${BR}`, "million de dollars", "millions de dollars", "milliard de dollars", "milliards de dollars", "mille dollars"],
    [`CHF${BR}`, "million de francs suisses", "millions de francs suisses", "milliard de francs suisses", "milliards de francs suisses", "mille francs suisses"],
    ["£", "million de livres", "millions de livres", "milliard de livres", "milliards de livres", "mille livres"],
  ]) {
    text = text.replace(new RegExp(`(${numSrc}(?:[.,]\\d+)?)\\s*Md\\s*${esc}`, "gu"), (_, n) => formatUnit(n, smd, pmd));
    text = text.replace(new RegExp(`(${numSrc}(?:[.,]\\d+)?)\\s*M\\s*${esc}`, "gu"), (_, n) => formatUnit(n, sm, pm));
    text = text.replace(new RegExp(`(${numSrc}(?:[.,]\\d+)?)\\s*[kK]\\s*${esc}`, "gu"), (_, n) => (n.trim() === "1" ? kl : `${n} ${kl}`));
  }

  text = text.replace(new RegExp(`(${numSrc})[.,](\\d{2})\\s*(?:€|EUR${BR})`, "gu"), euroCents);
  text = text.replace(new RegExp(`(?<![\\d,.])1\\s*(?:€|EUR${BR})`, "gu"), "un euro");
  text = text.replace(new RegExp(`(${numSrc}(?:[.,]\\d+)?)\\s*(?:€|EUR${BR})`, "gu"), (_, n) => formatUnit(n, "euro", "euros"));
  text = text.replace(new RegExp(`(?:€|EUR${BR})\\s*(${numSrc})[.,](\\d{2})${BR}`, "gu"), euroCents);
  text = text.replace(new RegExp(`(?:€|EUR${BR})\\s*(${numSrc}(?:[.,]\\d+)?)${BR}`, "gu"), (_, n) => formatUnit(n, "euro", "euros"));
  text = text.replace(/€/g, " euros ");
  text = text.replace(new RegExp(`(?:\\$|USD${BR})\\s*(${numSrc}(?:[.,]\\d+)?)${BR}`, "gu"), (_, n) => formatUnit(n, "dollar", "dollars"));
  text = text.replace(new RegExp(`(${numSrc}(?:[.,]\\d+)?)\\s*(?:\\$|USD${BR})`, "gu"), (_, n) => formatUnit(n, "dollar", "dollars"));
  text = text.replace(/\$/g, " dollars ");
  text = text.replace(new RegExp(`CHF${BR}\\s*(${numSrc}(?:[.,]\\d+)?)${BR}`, "gu"), (_, n) => formatUnit(n, "franc suisse", "francs suisses"));
  text = text.replace(new RegExp(`(${numSrc}(?:[.,]\\d+)?)\\s*CHF${BR}`, "gu"), (_, n) => formatUnit(n, "franc suisse", "francs suisses"));
  text = text.replace(new RegExp(`£\\s*(${numSrc}(?:[.,]\\d+)?)${BR}`, "gu"), (_, n) => formatUnit(n, "livre", "livres", true));
  text = text.replace(new RegExp(`(${numSrc}(?:[.,]\\d+)?)\\s*£`, "gu"), (_, n) => formatUnit(n, "livre", "livres", true));
  text = text.replace(/£/g, " livres ");
  text = text.replace(
    new RegExp(`(${numSrc})\\s+(euros|dollars|francs|livres)${BR}`, "giu"),
    (m, n, u) => (isRoundMillionInt(n) ? `${intToFrenchStr(n)} ${unitWithMillionPrep(u)}` : m),
  );

  // 8. Temperatures, percentages, computing & SI units.
  text = text.replace(new RegExp(`(${UNIT_NUM_SRC})\\s*°\\s*C${BR}`, "gu"), (_, n) => formatUnit(n, "degré Celsius", "degrés Celsius"));
  text = text.replace(new RegExp(`(${UNIT_NUM_SRC})\\s*°\\s*F${BR}`, "gu"), (_, n) => formatUnit(n, "degré Fahrenheit", "degrés Fahrenheit"));
  text = text.replace(new RegExp(`(${UNIT_NUM_SRC})\\s*°(?=${W})`, "gu"), (_, n) => formatUnit(n, "degré", "degrés") + " ");
  text = text.replace(new RegExp(`(${UNIT_NUM_SRC})\\s*°`, "gu"), (_, n) => formatUnit(n, "degré", "degrés"));
  text = text.replace(new RegExp(`°\\s*C${BR}`, "gu"), " degrés Celsius")
             .replace(new RegExp(`°\\s*F${BR}`, "gu"), " degrés Fahrenheit")
             .replace(/°/g, " degrés ");
  text = text.replace(/%/g, " pour cent")
             .replace(new RegExp(`(${UNIT_NUM_SRC})\\s*km/h${BR}`, "gu"), (_, n) => formatUnit(n, "kilomètre par heure", "kilomètres par heure"))
             .replace(new RegExp(`(${UNIT_NUM_SRC})\\s*m/s${BR}`, "gu"), (_, n) => formatUnit(n, "mètre par seconde", "mètres par seconde"))
             .replace(new RegExp(`(?<![\\p{L}_])km/h${BR}`, "gu"), " kilomètres par heure")
             .replace(new RegExp(`(?<![\\p{L}_])m/s${BR}`, "gu"), " mètres par seconde");

  for (const [re, sing, plur, fem] of MEASUREMENT_UNITS) {
    text = text.replace(re, (_, n) => formatUnit(n, sing, plur, fem));
  }
  text = text.replace(new RegExp(`(?<![\\p{L}\\p{N}_.,-])(\\d{1,3}(?:[.,]\\d+)?)s(?![\\p{L}\\p{N}_'’ʼ])`, "gu"),
    (_, n) => formatUnit(n, "seconde", "secondes", true));
  for (const [re, sing, plur, isAmp] of SINGLE_LETTER_UNITS) {
    text = text.replace(re, (match, n, offset, full) => {
      const prev = full.slice(0, offset).match(/([A-Za-zÀ-ÖØ-öø-ÿŒœ]+)\.?\s*$/);
      if (prev && UNIT_ID_NOUNS.has(prev[1].toLowerCase())) return match;
      if (isAmp && /^(?:19|20)\d{2}$/.test(n) && /^\s+[a-zà-öø-ÿœ]/.test(full.slice(offset + match.length))) return match;
      return formatUnit(n, sing, plur, false);
    });
  }

  // 9. Remaining slashes & standalone W / contextual Y.
  text = text.replace(/(?<=\d)(?:\/|\u2044)(?=\d)/g, " sur ").replace(/[\/\u2044]/g, " ");
  text = text.replace(new RegExp(`(?<![A-Za-zÀ-ÖØ-öø-ÿŒœ'-])${BL}W${BR}(?![A-Za-zÀ-ÖØ-öø-ÿŒœ'-])`, "gu"), "double vé");
  text = text.replace(
    new RegExp(`${BL}(axe|axes|chromosomes?|génération|variable|lettre|point|courbe|coordonnée|série|type|plan|modèle)\\s+Y${BR}`, "giu"),
    "$1 i grec",
  );
  if (text.trim() === "Y") text = "i grec";

  // 10. Ordinals & contextual Roman numerals.
  text = text.replace(new RegExp(`(?<!\\d)(\\d{1,3}(?:[ .]\\d{3})+|\\d+)(er|ers|re|res|ère|ères|e|es|ème|èmes)${BR}`, "gu"), (m, d, suf) => {
    const val = Number(d.replace(/[ .]/g, ""));
    if (val < 1 || val >= 1_000_000) return m;
    return ordinalFr(val, suf.includes("re") || suf.includes("ère"), suf.endsWith("s"));
  });
  text = text.replace(
    new RegExp(`${BL}((?:II|III|IV|V|VI|VII|VIII|IX|X|XI|XII|XIII|XIV|XV|XVI|XVII|XVIII|XIX|XX|XXI|XXII|XXIII|XXIV|XXV|XXVI|XXVII|XXVIII|XXIX|XXX)(?:e|es|ème|èmes)|I(?:er|ers|re|res|ère|ères))${BR}`, "gu"),
    (m) => {
      const rm = m.match(/^([IVXLCDM]+)(er|ers|re|res|ère|ères|e|es|ème|èmes)$/);
      const val = rm ? romanToInt(rm[1]) : null;
      if (!val) return m;
      return ordinalFr(val, rm[2].includes("re") || rm[2].includes("ère"), rm[2].endsWith("s"));
    },
  );
  text = text.replace(
    new RegExp(`${BL}(Louis|Henri|Charles|François|Philippe|Napoléon|Jean-Paul|Benoît|Pie|Léon|Clément|Innocent|Grégoire|Alexandre|Édouard|George|Georges|Albert|Baudouin|Léopold|[Tt]ome|[Cc]hapitre|[Aa]cte|[Ss]cène|[Ll]ivre|[Pp]artie|[Vv]olume|[Aa]rticle|[Ss]iècle)\\s+([IVX]+)${BR}`, "gu"),
    (m, head, rom) => { const v = romanToInt(rom); return v ? `${head} ${intToFrench(v)}` : m; },
  );

  // 11. Hyphenated numeric ranges & glued letter/digit boundaries.
  text = text.replace(/(?<=\d)-(?=\d)/g, " ");
  text = text.replace(/(?<=[A-Za-zÀ-ÖØ-öø-ÿŒœ])(?=\d)/g, " ");
  text = text.replace(/(?<=\d)(?=[A-Za-zÀ-ÖØ-öø-ÿŒœ])/g, " ");

  // 12. Decimals, grouped thousands (before leading-zero codes so "1 000" -> "mille"!), versions & plain integers.
  text = text.replace(new RegExp(`(${numSrc}),(\\d+)${BR}`, "gu"), (_, w, f) => spellDecimal(w, f));
  text = text.replace(/(?<![\d.])([1-9]\d{0,2}(?:\.\d{3})+)(?!\d|\.\d)/g, (_, d) => intToFrenchStr(d));
  text = text.replace(/(?<!\d)([1-9]\d{0,2}(?: \d{3})+)(?!\d)/g, (_, d) => intToFrenchStr(d));
  text = text.replace(/(?<!\d)(\d+(?:\.\d+){2,})(?!\d)/g, (_, v) =>
    v.split(".").map((p) => (p.length > 1 && p.startsWith("0") ? spellLeadingZeros(p) : intToFrenchStr(p))).join(" point "));
  text = text.replace(/(?<!\d)(\d+)\.(\d+)(?!\d)/g, (_, w, f) => spellDecimal(w, f));
  text = text.replace(/(?<!\d)(0\d+)(?!\d)/g, (_, d) => spellLeadingZeros(d));
  text = text.replace(/(?<!\d)(\d+)(?!\d)/g, (_, d) => intToFrenchStr(d));

  text = foldNonFrenchDiacritics(text);
  return text.replace(/\s+/g, " ").trim();
}

// ---------------------------------------------------------------------------
// 2. French-aware sentence splitting (parity with tiny_voca.infer & worker.js)
// ---------------------------------------------------------------------------

const FR_ABBREVIATIONS = /(?:^|[\s"“(\[\u00AB])(?:m|mm|mme|mlle|mr|mrs|ms|dr|prof|mgr|sr|jr|st|ste|vs|etc|no|inc|ltd|co|ex|cf|av|ap|bd|fig|vol|chap|art|env|e\.g|i\.e|a\.m|p\.m)\.$/i;
const FR_UPPER_INITIAL = /(?:^|[\s"“(\[\u00AB])[A-Z\u00C0-\u00D6\u00D8-\u00DE\u0152\u0178]\.$/;

export function sentencesFr(text) {
  const parts = [];
  let current = "";
  for (const piece of text.replace(/\s+/g, " ").trim().split(/(?<=[.!?…]["'”’)\]\u00BB]?)\s+(?=["'“‘(\[\u00AB]?[A-Z\u00C0-\u00D6\u00D8-\u00DE\u0152\u01780-9])/)) {
    current = current ? current + " " + piece : piece;
    if (!FR_ABBREVIATIONS.test(current) && !FR_UPPER_INITIAL.test(current)) { parts.push(current); current = ""; }
  }
  if (current) parts.push(current);
  return parts.filter((part) => /[\p{L}\p{N}]/u.test(part));
}

export function finishedFr(text) {
  const body = text.replace(/\s+$/, "");
  if (!body) return text;
  const last = body.split(/\s+/).pop();
  const marked = /[\p{L}\p{N}]/u.test(last)
    ? /[.!?…,;:]["'”’)\]»]*$/.test(last)
    : /[.!?…]/.test(last) || /^[,;:]$/.test(last);
  return marked ? text : body + ".";
}

function hasPronounceableContent(text, phonemizer) {
  const s = String(text || "");
  if (!s) return false;
  if (phonemizer && phonemizer.pronounceableChars && typeof phonemizer.pronounceableChars.has === "function") {
    for (const ch of s) {
      if (phonemizer.pronounceableChars.has(ch)) return true;
    }
    return false;
  }
  return /[A-Za-zÀ-ÖØ-öø-ÿŒœÆæ]/.test(s);
}

function splitLongTextSpans(text, baseOffset = 0) {
  const cpAt = (utf16Pos) => Array.from(text.slice(0, utf16Pos)).length;
  const clauseRe = /(?<=[,;:—])\s+/g;
  const rawClause = [];
  let lastIdx = 0;
  let m;
  while ((m = clauseRe.exec(text)) !== null) {
    rawClause.push({ s: text.slice(lastIdx, m.index), a: lastIdx, b: m.index });
    lastIdx = m.index + m[0].length;
  }
  if (rawClause.length > 0) {
    rawClause.push({ s: text.slice(lastIdx), a: lastIdx, b: text.length });
    const pieces = [];
    for (const item of rawClause) {
      const lead = item.s.match(/^\s*/)[0].length;
      const trail = item.s.match(/\s*$/)[0].length;
      const a = item.a + lead;
      const b = item.b - trail;
      if (b > a) pieces.push({ text: text.slice(a, b), start: baseOffset + cpAt(a), end: baseOffset + cpAt(b) });
    }
    if (pieces.length > 1) return pieces;
  }
  const wordSpans = [];
  const wordRe = /\S+/g;
  while ((m = wordRe.exec(text)) !== null) {
    wordSpans.push({ a: m.index, b: m.index + m[0].length });
  }
  if (wordSpans.length < 2) return [];
  const half = Math.ceil(wordSpans.length / 2);
  const a0 = wordSpans[0].a, b0 = wordSpans[half - 1].b;
  const a1 = wordSpans[half].a, b1 = wordSpans[wordSpans.length - 1].b;
  return [
    { text: text.slice(a0, b0), start: baseOffset + cpAt(a0), end: baseOffset + cpAt(b0) },
    { text: text.slice(a1, b1), start: baseOffset + cpAt(a1), end: baseOffset + cpAt(b1) },
  ];
}

function splitIndivisibleCharSpans(text, baseOffset = 0) {
  const chars = Array.from(text);
  if (chars.length < 2) return [];
  const half = Math.ceil(chars.length / 2);
  return [
    { text: chars.slice(0, half).join(""), start: baseOffset, end: baseOffset + half },
    { text: chars.slice(half).join(""), start: baseOffset + half, end: baseOffset + chars.length },
  ];
}

function fitNormalizedFr(norm, phonemizer, limit, { start = 0, end = null, fromSplit = false } = {}) {
  const clean = String(norm || "").trim();
  if (!clean) return [];
  const chars = Array.from(clean);
  const spanEnd = end ?? (start + chars.length);
  if (!Number.isInteger(limit) || limit < 3) {
    throw new Error(`Invalid phoneme limit for fitSentenceFr: ${limit}`);
  }
  const maxChars = (phonemizer.config && phonemizer.config.max_chars) || 512;
  const splitParts = (parts) => {
    const out = [];
    for (const part of parts) {
      const sub = fitNormalizedFr(part.text, phonemizer, limit, { start: part.start, end: part.end, fromSplit: true });
      if (!sub.length && hasPronounceableContent(part.text, phonemizer)) {
        throw new Error(
          `Perte partielle bloquée lors du découpage sur [${part.start}..${part.end}] : ${JSON.stringify(part.text.slice(0, 40))}`,
        );
      }
      out.push(...sub);
    }
    return out;
  };
  // Pre-split before running neural attention so O(N^2) work stays bounded by max_chars.
  if (chars.length > maxChars) {
    const parts = splitLongTextSpans(clean, start);
    if (parts.length > 1) return splitParts(parts);
    const chunks = [];
    for (let i = 0; i < chars.length; i += maxChars) {
      const slice = chars.slice(i, i + maxChars);
      chunks.push({ text: slice.join(""), start: start + i, end: start + i + slice.length });
    }
    return splitParts(chunks);
  }
  let result;
  try {
    result = phonemizer.phonemizeNormalized(clean);
  } catch (error) {
    if (error instanceof NothingToPronounce || error.message === "the text has nothing to pronounce") {
      if (hasPronounceableContent(clean, phonemizer)) {
        const ctx = fromSplit ? " après découpage" : "";
        throw new Error(
          `Échec de phonétisation sur le fragment prononçable [${start}..${spanEnd}] (${JSON.stringify(clean.slice(0, 40))})${ctx}`,
        );
      }
      return [];
    }
    throw error;
  }
  if (result.ids.length <= limit) {
    const phonemes = result.symbols.map((symbol, i) => ["", "ˈ", "ˌ"][result.stress[i]] + symbol).slice(1, -1).join(" ");
    return [{ ids: result.ids, stress: result.stress, phonemes, text: clean, span: [start, spanEnd] }];
  }
  const parts = splitLongTextSpans(clean, start);
  if (parts.length >= 2) {
    const out = splitParts(parts);
    if (out.length) return out;
  }
  // Indivisible single token exceeded the phonetic budget: bisect by Unicode code points
  // without re-running Micro-TN so no text is silently dropped.
  const halves = splitIndivisibleCharSpans(clean, start);
  if (halves.length >= 2) {
    const out = splitParts(halves);
    if (out.length) return out;
  }
  throw new Error(
    `Segment trop long pour la limite phonétique (${result.ids.length} > ${limit}) sur [${start}..${spanEnd}] : ${JSON.stringify(clean.slice(0, 40))}`,
  );
}

export function fitSentenceFr(sentence, phonemizer, limit) {
  const norm = normalizeFrenchForG2P(sentence);
  if (!norm) return [];
  return fitNormalizedFr(norm, phonemizer, limit);
}

export function interSentencePauseSeconds(text, speed = 1.0) {
  const trimmed = String(text || "").replace(/["'”’)\]\u00BB\s]+$/u, "");
  let base = 0.0;
  if (trimmed.endsWith("?")) base = 0.26;
  else if (trimmed.endsWith("…") || trimmed.endsWith("...")) base = 0.28;
  else if (trimmed.endsWith("!")) base = 0.24;
  else if (trimmed.endsWith(".")) base = 0.22;
  else if (/[,;:—]$/.test(trimmed)) base = 0.08;
  if (!base) return 0;
  const rate = Number.isFinite(speed) && speed > 0 ? Math.max(0.5, Math.min(2.0, speed)) : 1.0;
  return base / rate;
}

export function interSentencePauseSamples(text, sampleRate = 24000, speed = 1.0) {
  return Math.round(interSentencePauseSeconds(text, speed) * sampleRate);
}

export function appendSilence(samples, silenceSamples) {
  if (!(silenceSamples > 0)) return samples;
  const out = new Float32Array(samples.length + silenceSamples);
  out.set(samples, 0);
  return out;
}

export function utterancesOfFr(text, phonemizer, limit) {
  const structured = prepareFrenchStructure(text);
  return sentencesFr(finishedFr(structured)).flatMap((sentence) => fitSentenceFr(sentence, phonemizer, limit));
}

// ---------------------------------------------------------------------------
// 3. Bounded Scratch Buffer Pool & Optimized Neural Kernels (4x2 blocked GEMM)
// ---------------------------------------------------------------------------

const MAX_POOL_KEYS = 64;
const MAX_PER_BUCKET = 8;
const lent = [];
const spare = new Map();

function floats(count) {
  const bucket = spare.get(count);
  const array = bucket && bucket.length ? bucket.pop() : new Float32Array(count);
  lent.push(array);
  return array;
}

function giveBack(mark) {
  const returned = lent.splice(mark);
  for (let i = 0; i < returned.length; i++) {
    const array = returned[i];
    let bucket = spare.get(array.length);
    if (!bucket) {
      if (spare.size >= MAX_POOL_KEYS) {
        const oldestKey = spare.keys().next().value;
        spare.delete(oldestKey);
      }
      bucket = [];
      spare.set(array.length, bucket);
    }
    if (bucket.length < MAX_PER_BUCKET) bucket.push(array);
  }
}

function erf(x) {
  if (Math.abs(x) > 6) return Math.sign(x);
  let term = x, sum = x;
  for (let n = 1; Math.abs(term) > 1e-17 * Math.abs(sum); n++) sum += term *= 2 * x * x / (2 * n + 1);
  return 2 / Math.sqrt(Math.PI) * Math.exp(-x * x) * sum;
}

const GELU = Float64Array.from({ length: 16 * 4096 + 1 }, (_, n) => 0.5 * (n / 4096 - 8) * (1 + erf((n / 4096 - 8) / Math.SQRT2)));
function geluInPlace(x) {
  for (let i = 0; i < x.length; i++) {
    if (x[i] >= 8) continue;
    const at = (Math.max(x[i], -8) + 8) * 4096, low = Math.floor(at);
    x[i] = GELU[low] + (at - low) * (GELU[low + 1] - GELU[low]);
  }
  return x;
}

function multiply(x, count, weight, bias, outputs, inputs, out = null) {
  return multiplyInto(x, count, weight, bias, outputs, inputs, out || floats(count * outputs));
}

function normalize(x, count, { weight, bias, rms }) {
  const width = weight.length, y = floats(x.length);
  if (rms) {
    for (let t = 0; t < count; t++) {
      const row = t * width;
      let spread = 0;
      for (let i = 0; i < width; i++) spread += x[row + i] ** 2;
      const scale = 1 / Math.sqrt(spread / width + 1e-6);
      for (let i = 0; i < width; i++) y[row + i] = x[row + i] * scale * weight[i];
    }
    return y;
  }
  for (let t = 0; t < count; t++) {
    const row = t * width;
    let mean = 0, spread = 0;
    for (let i = 0; i < width; i++) mean += x[row + i];
    mean /= width;
    for (let i = 0; i < width; i++) spread += (x[row + i] - mean) ** 2;
    const scale = 1 / Math.sqrt(spread / width + 1e-5);
    for (let i = 0; i < width; i++) y[row + i] = (x[row + i] - mean) * scale * weight[i] + bias[i];
  }
  return y;
}

function depthwise(x, count, weight, bias, channels, taps, dilation = 1) {
  return depthwiseInto(x, count, weight, bias, channels, taps, dilation, floats(count * channels));
}

function attention(x, count, blk, heads, turn, ropeHalf) {
  const channels = blk.out.shape[0], width = channels / heads, half = width >> 1;
  const qkv = multiply(x, count, blk.qkv.weight, blk.qkv.bias, 3 * channels, channels);
  const mixed = floats(count * channels), scale = 1 / Math.sqrt(width);
  const queries = floats(count * width), keys = floats(count * width), values = floats(width * count);

  for (let h = 0; h < heads; h++) {
    for (let t = 0; t < count; t++) {
      const q = t * 3 * channels + h * width, k = q + channels, v = k + channels, row = t * width;
      if (ropeHalf) {
        for (let j = 0; j < half; j++) {
          const cos = turn[row + 2 * j], sin = turn[row + 2 * j + 1];
          queries[row + j] = qkv[q + j] * cos - qkv[q + j + half] * sin;
          queries[row + j + half] = qkv[q + j] * sin + qkv[q + j + half] * cos;
          keys[row + j] = qkv[k + j] * cos - qkv[k + j + half] * sin;
          keys[row + j + half] = qkv[k + j] * sin + qkv[k + j + half] * cos;
        }
      } else {
        for (let i = 0; i < width; i += 2) {
          const cos = turn[row + i], sin = turn[row + i + 1];
          queries[row + i] = qkv[q + i] * cos - qkv[q + i + 1] * sin;
          queries[row + i + 1] = qkv[q + i] * sin + qkv[q + i + 1] * cos;
          keys[row + i] = qkv[k + i] * cos - qkv[k + i + 1] * sin;
          keys[row + i + 1] = qkv[k + i] * sin + qkv[k + i + 1] * cos;
        }
      }
      for (let i = 0; i < width; i++) values[i * count + t] = qkv[v + i];
    }
    attentionHeadTiled(queries, keys, values, count, width, scale, mixed, channels, h * width);
  }
  return multiply(mixed, count, blk.out.weight, blk.out.bias, channels, channels);
}

// ---------------------------------------------------------------------------
// 4. FrenchG2P Class + Drop-in fromGGUF() Factory
// ---------------------------------------------------------------------------

export class FrenchG2P {
  constructor(ggufOrBuffer) {
    const file = ggufOrBuffer.tensors ? ggufOrBuffer : readGGUF(ggufOrBuffer);
    const { meta, tensors, files } = file;
    if (!meta["g2p.config_json"]) throw new Error("missing g2p.config_json in GGUF metadata");
    this.config = JSON.parse(meta["g2p.config_json"]);
    this.microTnVersion = meta["g2p.micro_tn_version"] ?? null;
    if (this.microTnVersion !== null && this.microTnVersion > MICRO_TN_VERSION) {
      console.warn(
        `FrenchG2P: GGUF was trained with micro_tn_version=${this.microTnVersion}, ` +
        `runtime uses MICRO_TN_VERSION=${MICRO_TN_VERSION}`,
      );
    }
    const normType = this.config.norm_type || "layernorm";
    if (normType !== "layernorm" && normType !== "rmsnorm") throw new Error(`unsupported norm_type: ${normType}`);
    const rms = normType === "rmsnorm";
    if (this.config.rope_layout && this.config.rope_layout !== "half" && this.config.rope_layout !== "interleaved") {
      throw new Error(`unsupported rope_layout: ${this.config.rope_layout}`);
    }

    this.charVocab = JSON.parse(meta["g2p.char_vocab_json"]);
    this.charToId = new Map(this.charVocab.map((c, i) => [c, i]));
    this.unkId = this.charToId.get("<unk>");
    this.pronounceableChars = new Set(this.charVocab.filter((c) => c.length === 1 && /\p{L}/u.test(c)));
    this.ctcPairs = JSON.parse(meta["g2p.ctc_pairs_json"]);
    this.symbols = JSON.parse(meta["g2p.symbols_json"]);
    this.symbolToId = new Map(this.symbols.map((s, i) => [s, i]));
    this.punctSet = new Set([",", ".", "?", "!", ";", ":", '"', "'", "(", ")", "—", "…"]);
    this.specialSet = new Set(["<pad>", "<bos>", "<eos>", "<sp>", "<unk>", ...this.punctSet]);
    this.phoneSet = new Set(this.symbols.filter((s) => !this.specialSet.has(s)));

    // Guard merged GGUFs against silent vocabulary mismatch with the acoustic TinyVoca model.
    if (files && files["config.json"]) {
      const acoustic = JSON.parse(new TextDecoder().decode(files["config.json"]));
      if (acoustic && acoustic.vocab) {
        const acousticSymbols = Object.entries(acoustic.vocab)
          .sort((a, b) => a[1] - b[1])
          .map(([sym]) => sym);
        if (
          acousticSymbols.length !== this.symbols.length ||
          acousticSymbols.some((sym, i) => sym !== this.symbols[i])
        ) {
          throw new Error("G2P symbol inventory does not match merged TinyVoca config.json vocab");
        }
      }
    }

    const get = (name) => {
      const found = tensors["g2p/" + name] || tensors["g2p." + name];
      if (!found) throw new Error(`missing G2P tensor: g2p/${name}`);
      return found;
    };
    const normLayer = (name) => {
      const w = get(name + ".weight");
      if (rms) return { weight: w.data, bias: null, rms: true };
      const b = get(name + ".bias");
      return { weight: w.data, bias: b.data, rms: false };
    };
    const linLayer = (name) => {
      const w = get(name + ".weight"), b = get(name + ".bias");
      return { weight: w.data, bias: b.data, shape: w.shape };
    };

    this.emb = get("embedding.weight").data;
    this.blocks = this.config.blocks.map((spec, idx) => {
      const p = `encoder.blocks.${idx}`;
      if (spec === "attn") {
        return {
          kind: "attn",
          norm1: normLayer(`${p}.norm1`),
          qkv: linLayer(`${p}.attention.qkv`),
          out: linLayer(`${p}.attention.out`),
          norm2: normLayer(`${p}.norm2`),
          dw: linLayer(`${p}.depthwise`),
          expand: linLayer(`${p}.expand`),
          project: linLayer(`${p}.project`),
        };
      }
      if (spec === "convnext" || (typeof spec === "string" && spec.startsWith("convnext:"))) {
        const dilation = spec.includes(":") ? Number(spec.split(":")[1]) : 1;
        if (!Number.isInteger(dilation) || dilation < 1) throw new Error(`invalid block spec: ${spec}`);
        return {
          kind: "convnext",
          dilation,
          dw: linLayer(`${p}.depthwise`),
          norm: normLayer(`${p}.norm`),
          expand: linLayer(`${p}.expand`),
          project: linLayer(`${p}.project`),
        };
      }
      throw new Error(`invalid block spec: ${spec}`);
    });
    this.encNorm = normLayer("encoder.norm");
    this.upsample = linLayer("upsample");
    this.head = linLayer("head");
    this._hasAttn = this.blocks.some((b) => b.kind === "attn");
    this._turn = null;
    this._turnLen = 0;
  }

  _ropeTable(count) {
    if (!this._hasAttn) return null;
    return ropeTable(count, this.config.channels / this.config.heads);
  }

  encodeChars(text) {
    // Iterate Unicode code points (Array.from) to match Python str indexing on astral chars / emojis.
    const chars = Array.from(text);
    const out = new Int32Array(chars.length);
    for (let i = 0; i < chars.length; i++) out[i] = this.charToId.get(chars[i]) ?? this.unkId;
    return out;
  }

  _forwardPooled(charIds, outLogits = null) {
    const count = charIds.length, C = this.config.channels, heads = this.config.heads;
    if (count < 1) throw new Error("charIds must not be empty");
    const ropeHalf = this.config.rope_layout === "half";
    let x = floats(count * C);
    for (let t = 0; t < count; t++) {
      const src = charIds[t] * C;
      x.set(this.emb.subarray(src, src + C), t * C);
    }

    const turn = this._ropeTable(count);
    for (const blk of this.blocks) {
      if (blk.kind === "attn") {
        const m1 = lent.length;
        const a = attention(normalize(x, count, blk.norm1), count, blk, heads, turn, ropeHalf);
        for (let i = 0; i < x.length; i++) x[i] += a[i];
        giveBack(m1);

        const m2 = lent.length;
        const y = depthwise(normalize(x, count, blk.norm2), count, blk.dw.weight, blk.dw.bias, C, blk.dw.shape[2], 1);
        const f = multiply(geluInPlace(multiply(y, count, blk.expand.weight, blk.expand.bias, blk.expand.shape[0], C)), count, blk.project.weight, blk.project.bias, C, blk.project.shape[1]);
        for (let i = 0; i < x.length; i++) x[i] += f[i];
        giveBack(m2);
      } else {
        const m1 = lent.length;
        const y = depthwise(x, count, blk.dw.weight, blk.dw.bias, C, blk.dw.shape[2], blk.dilation);
        const n = normalize(y, count, blk.norm);
        const f = multiply(geluInPlace(multiply(n, count, blk.expand.weight, blk.expand.bias, blk.expand.shape[0], C)), count, blk.project.weight, blk.project.bias, C, blk.project.shape[1]);
        for (let i = 0; i < x.length; i++) x[i] += f[i];
        giveBack(m1);
      }
    }
    const xn = normalize(x, count, this.encNorm);
    const up = geluInPlace(multiply(xn, count, this.upsample.weight, this.upsample.bias, this.upsample.shape[0], C));
    const steps = count * this.config.upsample;
    return multiply(up, steps, this.head.weight, this.head.bias, this.head.shape[0], C, outLogits);
  }

  forwardLogits(charIds) {
    const steps = charIds.length * this.config.upsample;
    const out = new Float32Array(steps * this.head.shape[0]);
    const mark = lent.length;
    try {
      return this._forwardPooled(charIds, out);
    } finally {
      giveBack(mark);
    }
  }

  phonemizeNormalized(normText) {
    const chars = Array.from(normText || "");
    if (!chars.length || !chars.some((ch) => this.pronounceableChars.has(ch))) {
      throw new NothingToPronounce();
    }
    const unknown = [...new Set(chars.filter((ch) => !this.charToId.has(ch)))];
    const charIds = this.encodeChars(normText);
    const V = this.head.shape[0], steps = charIds.length * this.config.upsample;
    const mark = lent.length;
    try {
      const logits = this._forwardPooled(charIds);
      const symbols = ["<bos>"], ids = [this.symbolToId.get("<bos>")], stress = [0];
      let prev = 0;
      for (let t = 0; t < steps; t++) {
        const off = t * V;
        let best = 0, bestVal = logits[off];
        for (let v = 1; v < V; v++) {
          if (logits[off + v] > bestVal) { bestVal = logits[off + v]; best = v; }
        }
        if (best !== 0 && best !== prev) {
          const pair = this.ctcPairs[best];
          if (pair) {
            const [symId, st] = pair;
            const sym = this.symbols[symId];
            const lastSym = symbols[symbols.length - 1];
            if (sym === "<sp>") {
              if (!this.phoneSet.has(lastSym)) { prev = best; continue; }
              symbols.push(sym); ids.push(symId); stress.push(0);
            } else if (this.punctSet.has(sym)) {
              if (lastSym === "<sp>") { symbols.pop(); ids.pop(); stress.pop(); }
              if (symbols[symbols.length - 1] === sym) { prev = best; continue; }
              symbols.push(sym); ids.push(symId); stress.push(0);
            } else {
              symbols.push(sym); ids.push(symId); stress.push(st);
            }
          }
        }
        prev = best;
      }
      if (symbols[symbols.length - 1] === "<sp>") { symbols.pop(); ids.pop(); stress.pop(); }
      symbols.push("<eos>");
      ids.push(this.symbolToId.get("<eos>"));
      stress.push(0);
      if (!symbols.some((s) => this.phoneSet.has(s))) throw new NothingToPronounce();
      return { symbols, ids, stress, unknown };
    } finally {
      giveBack(mark);
    }
  }

  phonemize(text, { useTN = true } = {}) {
    if (typeof text !== "string" || !text.trim()) throw new NothingToPronounce();
    const norm = useTN ? normalizeFrenchForG2P(text) : text.trim();
    return this.phonemizeNormalized(norm);
  }
}

// Drop-in replacement for ./dizione/engine.js `fromGGUF(file)` used by js/say.mjs.
export function fromGGUF(ggufOrBuffer) {
  return new FrenchG2P(ggufOrBuffer);
}

// Synthesize an utterance, recursively splitting on clauses, words or code points if TinyVoca hits max_frames.
export function synthesizeSplitFr(voca, phonemizer, utt, { voice, speed = 1.0, spPauseThreshold, seedRef = { n: 0 }, limit } = {}) {
  const tokenLimit = limit ?? (voca.config.max_tokens - 12);
  const synthOpts = spPauseThreshold === undefined
    ? { voice, speed, seed: seedRef.n++ }
    : { voice, speed, spPauseThreshold, seed: seedRef.n++ };
  try {
    const out = voca.synthesize(utt.ids, utt.stress, synthOpts);
    return [{
      phonemes: utt.phonemes,
      audio: out.audio,
      durations: out.durations,
      f0: out.f0,
    }];
  } catch (error) {
    if (!String(error && error.message || "").includes("too long")) throw error;
    const text = String(utt.text || "").trim();
    const baseStart = Array.isArray(utt.span) && Number.isInteger(utt.span[0]) ? utt.span[0] : 0;
    let pieces = splitLongTextSpans(text, baseStart);
    if (pieces.length < 2) pieces = splitIndivisibleCharSpans(text, baseStart);
    if (pieces.length < 2) throw error;
    const out = [];
    for (const part of pieces) {
      const subs = fitNormalizedFr(part.text, phonemizer, tokenLimit, { start: part.start, end: part.end, fromSplit: true });
      if (!subs.length && hasPronounceableContent(part.text, phonemizer)) {
        throw new Error(
          `Perte partielle bloquée lors de la synthèse découpée sur [${part.start}..${part.end}] : ${JSON.stringify(part.text.slice(0, 40))}`,
        );
      }
      for (const sub of subs) {
        const rendered = synthesizeSplitFr(voca, phonemizer, sub, { voice, speed, spPauseThreshold, seedRef, limit: tokenLimit });
        if (!rendered.length) {
          throw new Error(`Échec de synthèse sur le sous-segment [${sub.span ? sub.span.join("..") : "?"}]`);
        }
        out.push(...rendered);
      }
    }
    if (!out.length) throw error;
    return out;
  }
}
