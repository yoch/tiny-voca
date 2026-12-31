"""Neural French G2P (non-autoregressive CTC) + lightweight deterministic micro-TN.

Drop-in replacement for eSpeak NG + phonetic/liaison rules in ``tiny_voca.text``,
designed to emit exact ``(ids, stress)`` sequences compatible with ``v2f_fr5v_115k``
(54-symbol inventory) while reusing ``tiny_voca.model.Stack`` (RoPE Attention +
ConvNeXt) so weights pack directly into the same GGUF Q8_0 / ONNX runtime.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import inspect
from pathlib import Path
import re
import unicodedata

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .model import Stack, length_mask
from .text import (
    BOS,
    EOS,
    NothingToPronounce,
    PAD,
    PHONE_SET,
    PHONES,
    PUNCTUATION,
    SP,
    SYMBOL_TO_ID,
    SYMBOLS,
    Phonemized,
)

# Bump whenever Micro-TN rules change so exported GGUF/ONNX metadata tracks parity.
MICRO_TN_VERSION = 7

# Default pretrained neural FrenchG2P weights hosted on Hugging Face (Apache-2.0, zero eSpeak).
# PyTorch FP32 checkpoint (~5.0 MB): requires no extra runtime beyond torch and is bit-exact across CPUs.
DEFAULT_G2P_ID = "g2p_4blk_wide_v4"
DEFAULT_G2P_REPO = "ymelka/tiny-voca-french"
DEFAULT_G2P_REVISION = "cb6769a5aca83a76a1a620aa0691aba74a0bd80d"
DEFAULT_G2P_FILENAME = "g2p/g2p_4blk_wide_v4_best.pt"
DEFAULT_G2P_SHA256 = "398e91aac292688e22159c36a75e674e10de8229aa31e4179829c21a159f5f99"

# ---------------------------------------------------------------------------
# 1. Input character vocabulary (case-sensitive French orthography + punct)
# ---------------------------------------------------------------------------

CHAR_PAD = "<pad>"
CHAR_UNK = "<unk>"
_CHAR_LIST = (
    CHAR_PAD,
    CHAR_UNK,
    " ",
    "'",
    "-",
    *tuple(p for p in PUNCTUATION if p != "'"),
    *"abcdefghijklmnopqrstuvwxyz",
    *"ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    *"àâäæçéèêëîïôöœùûüÿ",
    *"ÀÂÄÆÇÉÈÊËÎÏÔÖŒÙÛÜŸ",
)
CHAR_VOCAB: tuple[str, ...] = tuple(dict.fromkeys(_CHAR_LIST))
CHAR_TO_ID: dict[str, int] = {ch: idx for idx, ch in enumerate(CHAR_VOCAB)}
_CHAR_SET: frozenset[str] = frozenset(CHAR_VOCAB)
_PRONOUNCEABLE_CHARS: frozenset[str] = frozenset(ch for ch in CHAR_VOCAB if len(ch) == 1 and ch.isalpha())

# ---------------------------------------------------------------------------
# 2. Output joint CTC vocabulary:
#    blank (0) + 13 non-phone symbols (SP + 12 PUNCT, stress=0) + 37 PHONES x 3 stress = 125
# ---------------------------------------------------------------------------

CTC_BLANK = 0
_CTC_VECTORIZE_MIN_FRAMES = 96
_EMITTED_NON_PHONES: tuple[str, ...] = (SP, *PUNCTUATION)

CTC_ID_TO_PAIR: tuple[tuple[int, int] | None, ...] = (
    None,
    *((SYMBOL_TO_ID[s], 0) for s in _EMITTED_NON_PHONES),
    *((SYMBOL_TO_ID[p], st) for p in PHONES for st in (0, 1, 2)),
)
PAIR_TO_CTC_ID: dict[tuple[int, int], int] = {
    pair: idx for idx, pair in enumerate(CTC_ID_TO_PAIR) if pair is not None
}
CTC_VOCAB_SIZE: int = len(CTC_ID_TO_PAIR)  # 125


def encode_chars(text: str) -> list[int]:
    """Encode normalized French text into case-sensitive character IDs."""
    unk_id = CHAR_TO_ID[CHAR_UNK]
    return [CHAR_TO_ID.get(ch, unk_id) for ch in text]


def encode_ctc_targets(ids: tuple[int, ...] | list[int], stress: tuple[int, ...] | list[int]) -> list[int]:
    """Losslessly convert a ``TinyVoca`` (ids, stress) sequence into CTC target IDs."""
    if len(ids) != len(stress):
        raise ValueError(f"ids ({len(ids)}) and stress ({len(stress)}) lengths differ")
    bos_id, eos_id, pad_id = SYMBOL_TO_ID[BOS], SYMBOL_TO_ID[EOS], SYMBOL_TO_ID[PAD]
    out: list[int] = []
    for sym_id, st in zip(ids, stress):
        if sym_id in (bos_id, eos_id, pad_id):
            continue
        if not (0 <= sym_id < len(SYMBOLS)):
            raise ValueError(f"symbol id out of range: {sym_id}")
        sym = SYMBOLS[sym_id]
        st_int = int(st)
        if sym not in PHONE_SET and st_int != 0:
            raise ValueError(f"non-phone symbol {sym!r} cannot carry non-zero stress {st_int}")
        ctc_id = PAIR_TO_CTC_ID.get((sym_id, st_int))
        if ctc_id is None:
            raise ValueError(f"cannot encode unmapped symbol/stress into CTC target: {sym!r} (stress={st_int})")
        out.append(ctc_id)
    return out


def decode_ctc_greedy(
    ctc_ids: list[int] | np.ndarray | torch.Tensor, unknown_chars: tuple[str, ...] = (),
) -> Phonemized:
    """Collapse greedy CTC output into ``Phonemized`` enforcing ``tiny_voca.text.tokenize`` invariants:
    - starts with ``<bos>`` (stress 0) and ends with ``<eos>`` (stress 0),
    - ``<sp>`` only appears strictly between two ``PHONE_SET`` tokens (never adjacent to punct/edges),
    - consecutive identical punctuation marks are collapsed,
    - raises ``NothingToPronounce`` when no ``PHONE_SET`` token is emitted.
    """
    if (
        isinstance(ctc_ids, torch.Tensor)
        and ctc_ids.layout == torch.strided
        and ctc_ids.dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
        and ctc_ids.ndim == 1
    ):
        # For short sequences, materializing the list costs less than a mask.
        if ctc_ids.numel() < _CTC_VECTORIZE_MIN_FRAMES:
            ctc_ids = ctc_ids.tolist()
        else:
            ctc_ids = ctc_ids.numpy(force=True)
    if type(ctc_ids) is np.ndarray and ctc_ids.ndim == 1 and ctc_ids.dtype.kind in "iu":
        if ctc_ids.size >= _CTC_VECTORIZE_MIN_FRAMES:
            # Keep one blank per run so identical phones on either side stay distinct.
            run_start = np.empty(ctc_ids.size, dtype=np.bool_)
            run_start[0] = True
            np.not_equal(ctc_ids[1:], ctc_ids[:-1], out=run_start[1:])
            ctc_ids = ctc_ids[run_start]
        ctc_ids = ctc_ids.tolist()

    symbols: list[str] = [BOS]
    ids: list[int] = [SYMBOL_TO_ID[BOS]]
    stress: list[int] = [0]
    prev = CTC_BLANK
    has_phone = False
    for tok in ctc_ids:
        if tok != CTC_BLANK and tok != prev:
            prev = tok
            if not (0 < tok < CTC_VOCAB_SIZE):
                raise ValueError(f"CTC class id out of range: {tok}")
            sym_id, st = CTC_ID_TO_PAIR[tok]
            sym = SYMBOLS[sym_id]
            if sym in PHONE_SET:
                has_phone = True
            elif sym == SP:
                if symbols[-1] not in PHONE_SET:
                    continue
            else:
                if symbols[-1] == SP:
                    symbols.pop()
                    ids.pop()
                    stress.pop()
                if symbols[-1] == sym:
                    continue
            symbols.append(sym)
            ids.append(sym_id)
            stress.append(st)
        prev = tok
    if symbols[-1] == SP:
        symbols.pop()
        ids.pop()
        stress.pop()
    symbols.append(EOS)
    ids.append(SYMBOL_TO_ID[EOS])
    stress.append(0)
    if not has_phone:
        raise NothingToPronounce("the text has nothing to pronounce")
    return Phonemized(tuple(symbols), tuple(ids), tuple(stress), unknown_chars)


# ---------------------------------------------------------------------------
# 3. Lightweight deterministic Micro-TN (zero eSpeak, zero pronunciation dict)
# ---------------------------------------------------------------------------

_PRE_NFKC_APOS = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "`": "'", "´": "'",
    "ʼ": "'", "ʻ": "'", "ʹ": "'", "′": "'",
})
_QUOTES_TN = str.maketrans({
    "“": '"', "”": '"', "„": '"', "‟": '"', "«": '"', "»": '"',
    "–": "—", "―": "—", "‐": "-", "‑": "-", "−": "-",
    "[": "(", "{": "(", "]": ")", "}": ")",
})
_MONTHS = (
    "janvier", "février", "mars", "avril", "mai", "juin",
    "juillet", "août", "septembre", "octobre", "novembre", "décembre",
)
_UNITS = (
    "zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf",
    "dix", "onze", "douze", "treize", "quatorze", "quinze", "seize", "dix-sept", "dix-huit", "dix-neuf",
)
_TENS = {2: "vingt", 3: "trente", 4: "quarante", 5: "cinquante", 6: "soixante"}
_ROMAN_VALS = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
_ROMAN_VALID = re.compile(r"^M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})$")
_ROMAN_ORD_RE = re.compile(
    r"\b((?:II|III|IV|V|VI|VII|VIII|IX|X|XI|XII|XIII|XIV|XV|XVI|XVII|XVIII|XIX|"
    r"XX|XXI|XXII|XXIII|XXIV|XXV|XXVI|XXVII|XXVIII|XXIX|XXX)(?:e|es|ème|èmes)|"
    r"I(?:er|ers|re|res|ère|ères))\b"
)
_ROMAN_CTX_RE = re.compile(
    r"\b(Louis|Henri|Charles|François|Philippe|Napoléon|Jean-Paul|Benoît|Pie|Léon|Clément|"
    r"Innocent|Grégoire|Alexandre|Édouard|George|Georges|Albert|Baudouin|Léopold|"
    r"[Tt]ome|[Cc]hapitre|[Aa]cte|[Ss]cène|[Ll]ivre|[Pp]artie|[Vv]olume|[Aa]rticle|[Ss]iècle)\s+([IVX]+)\b"
)
_ARABIC_ORD_RE = re.compile(r"(?<!\d)(\d{1,3}(?:[ .]\d{3})+|\d+)(er|ers|re|res|ère|ères|e|es|ème|èmes)\b")
_MONSIEUR_RE = re.compile(r"(?<![A-ZÀ-ÖØ-ÞŒ]\.\s)(?<!\.)\bM\.\s+(?=[A-Za-zÀ-ÖØ-öø-ÿŒœ])")
_FR_PHONE_SPLIT_RE = re.compile(r"(?<!\d)(0[1-9])[\s.\-](\d{2})[\s.\-](\d{2})[\s.\-](\d{2})[\s.\-](\d{2})(?!\d)")
_FR_PHONE_COMPACT_RE = re.compile(r"(?<!\d)(0[1-9])(\d{2})(\d{2})(\d{2})(\d{2})(?!\d)")
_FR_INTL_PHONE_RE = re.compile(r"(?<!\w)\+(33|32|41|352|1)[\s.\-]?(\d)[\s.\-](\d{2})[\s.\-](\d{2})[\s.\-](\d{2})[\s.\-](\d{2})(?!\d)")
_EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+\-]+)@([A-Za-z0-9.\-]+\.[A-Za-z]{2,})\b")
_URL_RE = re.compile(r"\bhttps?://([A-Za-z0-9.\-]+[A-Za-z0-9\-](?:/(?:[^\s,;)]*[^\s,;).!?])?)?)")
_EMAIL_LOCAL_INITIALISMS = frozenset({"dpo", "rh", "drh", "sav", "ceo", "cto", "pdg", "hr", "it"})
_CCTLD_INITIALISMS = frozenset({"fr", "uk", "ch", "be", "de", "ca", "io", "eu", "ai", "tv", "it", "es", "nl", "jp"})
_CAP_SENTENCE_START_RE = re.compile(r"""^\s+["'“‘(\[«]?[A-ZÀ-ÖØ-ÞŒŸ]""")

# ALL-CAPS sentence normalization (Micro-TN v6): preserve genuine letter-spelled acronyms
# (zero collisions with common French words in Lexique383) while lowering shouted prose.
_CAPS_KEEP_ACRONYMS = frozenset({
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
})
_CAPS_LOWER_UNITS_ABBRS = frozenset({
    "KM", "CM", "MM", "KG", "MG", "ML", "CL", "DL", "KW", "MW", "DB",
    "MS", "NS", "HZ", "KHZ", "MHZ", "GHZ", "KWH",
    "MME", "MMES", "MLLE", "MLLES", "CF", "PP",
})
_CAPS_ROMAN_CTX = frozenset({
    "CHAPITRE", "TOME", "ACTE", "SCÈNE", "SCENE", "LIVRE", "PARTIE", "VOLUME", "ARTICLE", "SIÈCLE", "SIECLE",
    "LOUIS", "HENRI", "CHARLES", "FRANÇOIS", "FRANCOIS", "PHILIPPE", "NAPOLÉON", "NAPOLEON",
    "ÉDOUARD", "EDOUARD", "GEORGE", "GEORGES", "ALBERT", "PIE", "LÉON", "LEON",
})
_CAPS_VOWEL_RE = re.compile(r"[AEIOUYÀÂÄÉÈÊËÎÏÔÖÙÛÜŸŒÆ]")
_CAPS_UPPER_RE = re.compile(r"[A-ZÀ-ÖØ-ÞŒŸ]")
_CAPS_LOWER_RE = re.compile(r"[a-zà-öø-ÿœ]")
_CAPS_WORD_RE = re.compile(r"[A-ZÀ-ÖØ-ÞŒŸ]+")
_CAPS_ROMAN_NUM_RE = re.compile(r"^(?:X{0,3}(?:IX|IV|V?I{0,3}))$")

_FR_MONTH_AFTER_DAY = (
    r"(?:1er|[12]?\d|3[01])\s+"
    r"(?i:janv\.|févr\.|avr\.|juill?\.|sept\.|oct\.|nov\.|déc\.|"
    r"(?:janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre)\b)"
)
_FR_DAYS_ABBR = (
    (re.compile(rf"\b([Ll])un\.\s*(?={_FR_MONTH_AFTER_DAY})"), "lundi "),
    (re.compile(rf"\b([Mm])ar\.\s*(?={_FR_MONTH_AFTER_DAY})"), "mardi "),
    (re.compile(rf"\b([Mm])er\.\s*(?={_FR_MONTH_AFTER_DAY})"), "mercredi "),
    (re.compile(rf"\b([Jj])eu\.\s*(?={_FR_MONTH_AFTER_DAY})"), "jeudi "),
    (re.compile(rf"\b([Vv])en\.\s*(?={_FR_MONTH_AFTER_DAY})"), "vendredi "),
    (re.compile(rf"\b([Ss])am\.\s*(?={_FR_MONTH_AFTER_DAY})"), "samedi "),
    (re.compile(rf"\b([Dd])im\.\s*(?={_FR_MONTH_AFTER_DAY})"), "dimanche "),
)
_FR_OTHER_MONTH = (
    r"(?i:janv\.|févr\.|avr\.|juill?\.|oct\.|nov\.|déc\.|"
    r"(?:janvier|février|mars|avril|mai|juin|juillet|août|octobre|novembre|décembre)\b)"
)
_FR_MONTHS_ABBR = (
    (re.compile(r"\b([Jj])anv\."), "janvier"),
    (re.compile(r"\b([Ff])évr\."), "février"),
    (re.compile(r"\b([Aa])vr\."), "avril"),
    (re.compile(r"\b([Jj])uill?\."), "juillet"),
    (re.compile(r"\b(\d{1,2}|1er|premier)\s+sept\.", re.IGNORECASE), None),
    (re.compile(rf"\b([Ss])ept\.(?=\s+(?:(?:19|20)\d{{2}}\b|(?:à|au|-|–|—)\s+{_FR_OTHER_MONTH}))"), "septembre"),
    (re.compile(r"\b([Oo])ct\."), "octobre"),
    (re.compile(r"\b([Nn])ov\."), "novembre"),
    (re.compile(r"\b([Dd])éc\."), "décembre"),
)

_UNIT_ID_NOUNS = frozenset({
    "bâtiment", "batiment", "escalier", "porte", "salle", "ligne", "chapitre",
    "classe", "annexe", "terminal", "hall", "zone", "lot", "bloc", "niveau",
    "quai", "rang", "section", "secteur", "groupe", "type", "catégorie",
    "categorie", "étage", "etage", "tome", "volume", "article", "dossier",
    "bureau", "allée", "allee", "pavillon", "aile", "entrée", "entree",
    "tranche", "phase", "étape", "etape", "couloir", "voie", "rangée",
    "rangee", "place", "case", "box",
})
_UNIT_NUM = r"(?<!\d)(?:[1-9]\d{0,2}(?:[ .]\d{3})+|\d+)(?:[.,]\d+)?"
_SINGLE_LETTER_UNITS = (
    (re.compile(rf"({_UNIT_NUM})\s*V\b(?!['’ʼ])"), "volt", "volts", False, False),
    (re.compile(rf"({_UNIT_NUM})\s*A\b(?!['’ʼ])"), "ampère", "ampères", False, True),
    (re.compile(rf"({_UNIT_NUM})\s*W\b(?!['’ʼ])"), "watt", "watts", False, False),
)
_MEASUREMENT_UNITS: tuple[tuple[re.Pattern[str], str, str, bool], ...] = (
    (re.compile(rf"({_UNIT_NUM})\s*[Kk]o/s\b"), "kilooctet par seconde", "kilooctets par seconde", False),
    (re.compile(rf"({_UNIT_NUM})\s*Mo/s\b"), "mégaoctet par seconde", "mégaoctets par seconde", False),
    (re.compile(rf"({_UNIT_NUM})\s*Go/s\b"), "gigaoctet par seconde", "gigaoctets par seconde", False),
    (re.compile(rf"({_UNIT_NUM})\s*To/s\b"), "téraoctet par seconde", "téraoctets par seconde", False),
    (re.compile(rf"({_UNIT_NUM})\s*(?:[Kk]b/s|[Kk]bps)\b"), "kilobit par seconde", "kilobits par seconde", False),
    (re.compile(rf"({_UNIT_NUM})\s*(?:Mb/s|Mbps)\b"), "mégabit par seconde", "mégabits par seconde", False),
    (re.compile(rf"({_UNIT_NUM})\s*(?:Gb/s|Gbps)\b"), "gigabit par seconde", "gigabits par seconde", False),
    (re.compile(rf"({_UNIT_NUM})\s*[Kk]o\b"), "kilooctet", "kilooctets", False),
    (re.compile(rf"({_UNIT_NUM})\s*Mo\b"), "mégaoctet", "mégaoctets", False),
    (re.compile(rf"({_UNIT_NUM})\s*Go\b"), "gigaoctet", "gigaoctets", False),
    (re.compile(rf"({_UNIT_NUM})\s*To\b"), "téraoctet", "téraoctets", False),
    (re.compile(rf"({_UNIT_NUM})\s*kHz\b"), "kilohertz", "kilohertz", False),
    (re.compile(rf"({_UNIT_NUM})\s*MHz\b"), "mégahertz", "mégahertz", False),
    (re.compile(rf"({_UNIT_NUM})\s*kWh\b"), "kilowattheure", "kilowattheures", False),
    (re.compile(rf"({_UNIT_NUM})\s*MWh\b"), "mégawattheure", "mégawattheures", False),
    (re.compile(rf"({_UNIT_NUM})\s*kW\b"), "kilowatt", "kilowatts", False),
    (re.compile(rf"({_UNIT_NUM})\s*MW\b"), "mégawatt", "mégawatts", False),
    (re.compile(rf"({_UNIT_NUM})\s*dB\b"), "décibel", "décibels", False),
    (re.compile(rf"({_UNIT_NUM})\s*mA\b"), "milliampère", "milliampères", False),
    (re.compile(rf"({_UNIT_NUM})\s*ms\b"), "milliseconde", "millisecondes", True),
    (re.compile(rf"({_UNIT_NUM})\s*us\b"), "microseconde", "microsecondes", True),
    (re.compile(rf"({_UNIT_NUM})\s*mg\b"), "milligramme", "milligrammes", False),
    (re.compile(rf"({_UNIT_NUM})\s*ml\b"), "millilitre", "millilitres", False),
    (re.compile(rf"({_UNIT_NUM})\s*cl\b"), "centilitre", "centilitres", False),
    (re.compile(rf"({_UNIT_NUM})\s*dl\b"), "décilitre", "décilitres", False),
    (re.compile(rf"({_UNIT_NUM})\s*ha\b"), "hectare", "hectares", False),
    (re.compile(rf"({_UNIT_NUM})\s*min\b"), "minute", "minutes", True),
    (re.compile(rf"({_UNIT_NUM})\s*kg\b"), "kilogramme", "kilogrammes", False),
    (re.compile(rf"({_UNIT_NUM})\s*km\b"), "kilomètre", "kilomètres", False),
    (re.compile(rf"({_UNIT_NUM})\s*cm\b"), "centimètre", "centimètres", False),
    (re.compile(rf"({_UNIT_NUM})\s*mm\b"), "millimètre", "millimètres", False),
    (re.compile(rf"({_UNIT_NUM})\s*g\b(?!['’ʼ])"), "gramme", "grammes", False),
    (re.compile(rf"({_UNIT_NUM})\s*m\b(?!['’ʼ])"), "mètre", "mètres", False),
    (re.compile(rf"({_UNIT_NUM})\s*[Ll]\b(?!['’ʼ])"), "litre", "litres", False),
    (re.compile(rf"({_UNIT_NUM})\s+s\b(?!['’ʼ])"), "seconde", "secondes", True),
)

_DOT_THOUSANDS_RE = re.compile(r"^[1-9]\d{0,2}(?:\.\d{3})+$")
_MIXED_FRAC_WORDS = {
    "½": "et demi",
    "¼": "et un quart",
    "¾": "et trois quarts",
    "⅓": "et un tiers",
    "⅔": "et deux tiers",
}
_STANDALONE_Y_CTX_RE = re.compile(
    r"\b(axe|axes|chromosomes?|génération|variable|lettre|point|courbe|coordonnée|série|type|plan|modèle)\s+Y\b",
    re.IGNORECASE,
)


def int_to_french(n: int) -> str:
    """Deterministic French cardinal number spelling for 0 <= n < 10**12."""
    if n < 0:
        return "moins " + int_to_french(-n)
    if n < 20:
        return _UNITS[n]
    if n < 70:
        t, u = divmod(n, 10)
        if u == 0:
            return _TENS[t]
        return f"{_TENS[t]} et un" if u == 1 else f"{_TENS[t]}-{_UNITS[u]}"
    if n < 80:
        u = n - 60
        return "soixante et onze" if u == 11 else f"soixante-{_UNITS[u]}"
    if n < 100:
        u = n - 80
        return "quatre-vingts" if u == 0 else f"quatre-vingt-{_UNITS[u]}"
    if n < 1000:
        h, rest = divmod(n, 100)
        prefix = "cent" if h == 1 else f"{_UNITS[h]} cents" if rest == 0 else f"{_UNITS[h]} cent"
        return prefix if rest == 0 else f"{prefix} {int_to_french(rest)}"
    if n < 1_000_000:
        k, rest = divmod(n, 1000)
        prefix = "mille" if k == 1 else f"{int_to_french(k)} mille"
        return prefix if rest == 0 else f"{prefix} {int_to_french(rest)}"
    if n < 1_000_000_000:
        m, rest = divmod(n, 1_000_000)
        unit = "million" if m == 1 else "millions"
        prefix = f"{int_to_french(m)} {unit}"
        return prefix if rest == 0 else f"{prefix} {int_to_french(rest)}"
    if n < 1_000_000_000_000:
        b, rest = divmod(n, 1_000_000_000)
        unit = "milliard" if b == 1 else "milliards"
        prefix = f"{int_to_french(b)} {unit}"
        return prefix if rest == 0 else f"{prefix} {int_to_french(rest)}"
    return " ".join(_UNITS[int(d)] for d in str(n))


def _int_to_french_str(digits: str, feminine: bool = False) -> str:
    clean = re.sub(r"[ .]", "", digits)
    if len(clean) >= 13:
        return " ".join(_UNITS[int(d)] for d in clean)
    n = int(clean)
    word = int_to_french(n)
    if feminine and n % 10 == 1 and n % 100 != 11 and word.endswith("un"):
        word = word + "e"
    return word


def _ordinal_fr(n: int, feminine: bool = False, plural: bool = False) -> str:
    if n == 1:
        base = "première" if feminine else "premier"
    else:
        word = int_to_french(n)
        if word.endswith(("vingts", "cents")):
            word = word[:-1]
        if word.endswith("e"):
            word = word[:-1]
        elif word.endswith("q"):
            word += "u"
        elif word.endswith("f"):
            word = word[:-1] + "v"
        base = word + "ième"
    return base + "s" if plural else base


def _roman_to_int(token: str) -> int | None:
    if not token or not _ROMAN_VALID.match(token):
        return None
    total, prev = 0, 0
    for ch in reversed(token):
        val = _ROMAN_VALS[ch]
        total = total - val if val < prev else total + val
        prev = val
    return total


def _parse_numeric_value(num_str: str) -> float:
    s = num_str.strip().replace(" ", "")
    if "," in s:
        s = s.replace(".", "").replace(",", ".")
    elif _DOT_THOUSANDS_RE.match(s):
        s = s.replace(".", "")
    try:
        return float(s)
    except ValueError:
        return 2.0


_INT_PLAIN_OR_GROUPED_RE = re.compile(r"^(?:[1-9]\d{0,2}(?:[ .]\d{3})+|[1-9]\d*)$")
_ELIDE_DE_UNITS_RE = re.compile(r"^(?:[aeiouyàâäéèêëîïôöùûüœæ]|hectare|heure)", re.IGNORECASE)


def _is_round_million_int(num_str: str) -> bool:
    s = num_str.strip()
    if not _INT_PLAIN_OR_GROUPED_RE.match(s):
        return False
    clean = re.sub(r"[ .]", "", s)
    if len(clean) >= 13:
        return False
    n = int(clean)
    return n >= 1_000_000 and n % 1_000_000 == 0


def _unit_with_million_prep(unit: str) -> str:
    if unit.startswith(("de ", "d'")):
        return unit
    return f"d'{unit}" if _ELIDE_DE_UNITS_RE.match(unit) else f"de {unit}"


def _format_unit(num_str: str, singular: str, plural: str, feminine: bool = False) -> str:
    val = _parse_numeric_value(num_str)
    unit = singular if abs(val) < 2.0 else plural
    s = num_str.strip()
    if _is_round_million_int(s):
        return f"{_int_to_french_str(s)} {_unit_with_million_prep(unit)}"
    if re.fullmatch(r"(?:[1-9]\d{0,2}(?:[ .]\d{3})+|\d+)", s):
        return f"{_int_to_french_str(s, feminine=feminine)} {unit}"
    return f"{s} {unit}"


def _phone_pair(pair: str) -> str:
    if pair == "00":
        return "zéro zéro"
    if len(pair) == 2 and pair.startswith("0"):
        return f"zéro {int_to_french(int(pair[1]))}"
    return int_to_french(int(pair))


def _spell_decimal(whole_str: str, frac_str: str) -> str:
    s = whole_str.strip()
    if len(s) > 1 and s.startswith("0") and " " not in s and "." not in s:
        whole = _spell_leading_zeros(s)
    else:
        whole = _int_to_french_str(s)
    if frac_str.startswith("0") and len(frac_str) > 1:
        frac = " ".join(_UNITS[int(d)] for d in frac_str)
    else:
        frac = _int_to_french_str(frac_str)
    return f"{whole} virgule {frac}"


def _spell_leading_zeros(digits: str, feminine: bool = False) -> str:
    if digits == "0" * len(digits):
        return " ".join("zéro" for _ in digits)
    n_zeros = len(digits) - len(digits.lstrip("0"))
    rest = digits[n_zeros:]
    prefix = " ".join("zéro" for _ in range(n_zeros))
    return f"{prefix} {_int_to_french_str(rest, feminine=feminine)}"


def _expand_year_span(m: re.Match[str]) -> str:
    y1_s, y2_s = m[1], m[2]
    y1, y2 = int(y1_s), int(y2_s)
    if len(y2_s) == 4 and y1 < y2 <= y1 + 10:
        return f"{y1_s} {y2_s}"
    if len(y2_s) == 2 and y2 == (y1 + 1) % 100:
        return f"{y1_s} {y2_s}"
    return m[0]


_NON_NFD_LATIN_MAP = {
    "ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "đ": "d", "Đ": "D",
    "ð": "d", "Ð": "D", "þ": "th", "Þ": "Th", "ß": "ss", "ı": "i", "İ": "I",
}


def _fold_non_french_diacritics(text: str) -> str:
    """Fold non-French Latin letters (ñ, á, ã, ø, ł, ß…) to ASCII base letters
    while leaving every French letter in CHAR_VOCAB untouched."""
    out: list[str] = []
    for ch in text:
        if ch in _CHAR_SET or ch.isspace():
            out.append(ch)
            continue
        if ch in _NON_NFD_LATIN_MAP:
            out.append(_NON_NFD_LATIN_MAP[ch])
            continue
        if ch.isalpha():
            base = "".join(c for c in unicodedata.normalize("NFD", ch) if not unicodedata.combining(c))
            if base and all(c in _CHAR_SET for c in base):
                out.append(base)
                continue
        out.append(ch)
    return "".join(out)


def _normalize_all_caps_sentence(text: str) -> str:
    """Lowercase shouted ALL-CAPS French sentences while preserving genuine acronyms,
    SI temperature/volume letters (°C, °F, 2 L), and contextual Roman numerals."""
    if not text or not _CAPS_UPPER_RE.search(text) or _CAPS_LOWER_RE.search(text):
        return text
    matches = list(_CAPS_WORD_RE.finditer(text))
    if sum(1 for m in matches if len(m.group(0)) >= 2) < 2:
        return text

    def _keep_upper(idx: int) -> bool:
        m = matches[idx]
        tok = m.group(0)
        start, end = m.start(), m.end()
        if tok in _CAPS_KEEP_ACRONYMS:
            return True
        if 2 <= len(tok) <= 5 and not _CAPS_VOWEL_RE.search(tok) and tok not in _CAPS_LOWER_UNITS_ABBRS:
            return True
        # Preserve °C / °F, N.B., M./M€ and standalone unit letters immediately after a digit (e.g. "2 L", "230 V")
        if len(tok) == 1:
            prev_ch = text[start - 1] if start > 0 else ""
            if tok in ("C", "F") and re.search(r"°[ \t\u00a0\u202f]*$", text[:start]):
                return True
            if tok in ("L", "V", "A", "W") and re.search(r"[0-9][ \t\u00a0\u202f]*$", text[:start]) and (end == len(text) or not text[end].isalpha()):
                return True
            if tok == "M" and end < len(text) and text[end] == "." and prev_ch in ("", " ", "\t", "\u00a0", "\u202f", "\n", "(", '"', "«"):
                return True
            if tok == "M" and end < len(text) and text[end] in ("€", "$", "£") and re.search(r"[0-9][ \t\u00a0\u202f]*$", text[:start]):
                return True
            if tok == "N" and text[start : start + 4] == "N.B.":
                return True
            if tok == "B" and start >= 2 and text[start - 2 : start + 2] == "N.B.":
                return True
        # Preserve contextual Roman numerals (e.g. "CHAPITRE IV", "LOUIS XIV")
        if idx > 0 and _CAPS_ROMAN_NUM_RE.match(tok) and matches[idx - 1].group(0) in _CAPS_ROMAN_CTX:
            if not text[matches[idx - 1].end() : start].strip():
                return True
        return False

    keep_flags = [_keep_upper(i) for i in range(len(matches))]
    if not any(not keep_flags[i] and len(matches[i].group(0)) >= 2 for i in range(len(matches))):
        return text

    parts: list[str] = []
    cursor = 0
    capitalized_first = False
    for i, m in enumerate(matches):
        parts.append(text[cursor : m.start()])
        tok = m.group(0)
        if keep_flags[i]:
            parts.append(tok)
            if not capitalized_first:
                capitalized_first = True
        else:
            low = tok.lower()
            if not capitalized_first:
                low = low[0].upper() + low[1:]
                capitalized_first = True
            parts.append(low)
        cursor = m.end()
    parts.append(text[cursor:])
    return "".join(parts)


def prepare_french_structure_for_g2p(text: str) -> str:
    """Pre-splitting French structural cleanup (parity with JS ``prepareFrenchStructure``).

    Must run BEFORE sentence splitting so bullet lists, numbered lists, dialogue
    dashes, guillemets and period-bearing abbreviations (Pr., Me., Dr., Bât.,
    Esc., Tél., janv., déc., etc.) split cleanly without stray periods or breaks.
    """
    if not text or not text.strip():
        return text
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(_normalize_all_caps_sentence(ln) for ln in text.split("\n"))
    lines = text.split("\n")
    if any(re.match(r"^\s*[-•*]\s+\S", ln) for ln in lines):
        rebuilt: list[str] = []
        for ln in lines:
            m = re.match(r"^\s*[-•*]\s+(.+?)\s*$", ln)
            if m:
                item = m[1]
                if item[-1:] not in ".!?…,:;":
                    item = item + "."
                rebuilt.append(item)
            else:
                rebuilt.append(ln)
        text = "\n".join(rebuilt)
        lines = text.split("\n")
    num_lines = sum(1 for ln in lines if re.match(r"^\s*\d{1,2}[.)]\s+\S", ln))
    after_colon = any(
        lines[i - 1].rstrip().endswith(":") and re.match(r"^\s*1[.)]\s+\S", ln)
        for i, ln in enumerate(lines) if i > 0
    )
    if num_lines >= 2 or after_colon:
        rebuilt = []
        for ln in lines:
            m = re.match(r"^\s*(\d{1,2})[.)]\s+(.+?)\s*$", ln)
            if m:
                item = m[2]
                if item[-1:] not in ".!?…,:;":
                    item = item + "."
                rebuilt.append(f"{m[1]}, {item}")
            else:
                rebuilt.append(ln)
        text = "\n".join(rebuilt)

    text = re.sub(r"(?<=\S)\s+»", "»", text)
    text = re.sub(r"«\s+", "«", text)
    text = re.sub(r"^\s*—\s*", "", text)
    text = re.sub(r"(?<=[.!?…])\s+—\s+(?=[A-ZÀ-ÖØ-ÞŒ«\"])", " ", text)

    for pat, repl in _FR_DAYS_ABBR:
        text = pat.sub(lambda m, r=repl: (r.capitalize() if m[1].isupper() else r), text)
    for pat, repl in _FR_MONTHS_ABBR:
        def _month_sub(m: re.Match[str], r=repl) -> str:
            suffix = "." if _CAP_SENTENCE_START_RE.match(m.string[m.end():]) else ""
            if r is None:
                return f"{m[1]} septembre{suffix}"
            word = r.capitalize() if m[1].isupper() else r
            return word + suffix
        text = pat.sub(_month_sub, text)

    def _keep_dot(word: str):
        return lambda m: word + ("." if _CAP_SENTENCE_START_RE.match(m.string[m.end():]) else "")

    text = re.sub(r"\bN\.B\.", "Nota béné", text)
    text = re.sub(r"\bc\.-à-d\.", "c'est-à-dire", text, flags=re.IGNORECASE)
    text = re.sub(r"\bet\s+suiv\.", _keep_dot("et suivantes"), text, flags=re.IGNORECASE)
    text = re.sub(r"\bhab\./km²", "habitants par kilomètre carré", text, flags=re.IGNORECASE)
    text = re.sub(r"(?<![\d,.])1\s*c\.\s*à\s*s\.", "une cuillère à soupe", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(\d+)\s*c\.\s*à\s*s\.", lambda m: f"{_int_to_french_str(m[1], feminine=True)} cuillères à soupe", text, flags=re.IGNORECASE)
    text = re.sub(r"(?<![\d,.])1\s*c\.\s*à\s*c\.", "une cuillère à café", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(\d+)\s*c\.\s*à\s*c\.", lambda m: f"{_int_to_french_str(m[1], feminine=True)} cuillères à café", text, flags=re.IGNORECASE)
    text = re.sub(r"\bPr\.?\s+(?=[A-ZÀ-ÖØ-ÞŒ])", "Professeur ", text)
    text = re.sub(r"\bMe\.?\s+(?=[A-ZÀ-ÖØ-ÞŒ])", "Maître ", text)
    text = re.sub(r"\bDr\.?\s+(?=[A-ZÀ-ÖØ-ÞŒ])", "Docteur ", text)
    text = re.sub(r"\bAv\.\s+(?=(?:[A-ZÀ-ÖØ-ÞŒ]|(?:de|du|des)\s|d['’]|l['’]))(?!J\.-?C)", "Avenue ", text)
    text = re.sub(r"\bav\.\s+(?=(?:[A-ZÀ-ÖØ-ÞŒ]|(?:de|du|des)\s|d['’]|l['’]))(?!J\.-?C)", "avenue ", text)
    text = re.sub(r"\bBd\.[ \t\u00a0\u202f]+(?=(?:[A-ZÀ-ÖØ-ÞŒ]|(?:de|du|des)[ \t\u00a0\u202f]|d['’]|l['’]))", "Boulevard ", text)
    text = re.sub(r"\bbd\.[ \t\u00a0\u202f]+(?=(?:[A-ZÀ-ÖØ-ÞŒ]|(?:de|du|des)[ \t\u00a0\u202f]|d['’]|l['’]))", "boulevard ", text)
    text = re.sub(r"\bBd[ \t\u00a0\u202f]+(?=[A-ZÀ-ÖØ-ÞŒ])", "Boulevard ", text)
    text = re.sub(r"((?:^|[ \t\u00a0\u202f,(])[0-9]{1,4}(?:[ \t\u00a0\u202f]*(?:bis|ter))?,?[ \t\u00a0\u202f]+)(?:Bd|bd)[ \t\u00a0\u202f]+(?=(?:[A-ZÀ-ÖØ-ÞŒ]|(?:de|du|des)[ \t\u00a0\u202f]|d['’]|l['’]))", r"\1boulevard ", text)
    text = re.sub(r"\bRte\.[ \t\u00a0\u202f]+(?=(?:[A-ZÀ-ÖØ-ÞŒ]|(?:de|du|des|nationale|départementale|forestière)[ \t\u00a0\u202f]|d['’]|l['’]))", "Route ", text)
    text = re.sub(r"\brte\.[ \t\u00a0\u202f]+(?=(?:[A-ZÀ-ÖØ-ÞŒ]|(?:de|du|des|nationale|départementale|forestière)[ \t\u00a0\u202f]|d['’]|l['’]))", "route ", text)
    text = re.sub(r"((?:^|[ \t\u00a0\u202f,(])[0-9]{1,4}(?:[ \t\u00a0\u202f]*(?:bis|ter))?,?[ \t\u00a0\u202f]+)(?:Rte|rte)[ \t\u00a0\u202f]+(?=(?:[A-ZÀ-ÖØ-ÞŒ]|(?:de|du|des|nationale|départementale|forestière)[ \t\u00a0\u202f]|d['’]|l['’]))", r"\1route ", text)
    text = re.sub(r"\b(?:Rte|RTE)[ \t\u00a0\u202f]+(?=(?:[Nn]ationale|[Dd]épartementale|[Ff]orestière|NATIONALE|DÉPARTEMENTALE|FORESTIÈRE)\b)", "Route ", text)
    text = re.sub(r"\brte[ \t\u00a0\u202f]+(?=(?:nationale|départementale|forestière)\b)", "route ", text)
    text = re.sub(r"\bSt\.\s+(?=[A-ZÀ-ÖØ-ÞŒ])", "Saint ", text)
    text = re.sub(r"\bSte\.\s+(?=[A-ZÀ-ÖØ-ÞŒ])", "Sainte ", text)
    text = re.sub(r"\bBât\.\s*", "Bâtiment ", text)
    text = re.sub(r"\bbât\.\s*", "bâtiment ", text)
    text = re.sub(r"\bEsc\.\s*", "Escalier ", text)
    text = re.sub(r"\besc\.\s*", "escalier ", text)
    text = re.sub(r"\bPp\.\s*(?=\d)", "Pages ", text)
    text = re.sub(r"\bpp\.\s*(?=\d)", "pages ", text)
    text = re.sub(r"\bArt\.\s*(?=\d)", "Article ", text)
    text = re.sub(r"\bart\.\s*(?=\d)", "article ", text)
    text = re.sub(r"\bTél\.\s*", "Téléphone ", text)
    text = re.sub(r"\btél\.\s*", "téléphone ", text)
    text = _MONSIEUR_RE.sub("Monsieur ", text)
    text = re.sub(r"\bMM\.\s*", "Messieurs ", text)
    text = re.sub(r"\bMme\b\.?\s*", "Madame ", text)
    text = re.sub(r"\bmme\b\.?\s*", "madame ", text)
    text = re.sub(r"\bMlle\b\.?\s*", "Mademoiselle ", text)
    text = re.sub(r"\bmlle\b\.?\s*", "mademoiselle ", text)
    text = re.sub(r"\bMgr\.?\s+", "Monseigneur ", text)
    text = re.sub(r"\bav\.\s*J\.-?C\.?", _keep_dot("avant Jésus-Christ"), text)
    text = re.sub(r"\bap\.\s*J\.-?C\.?", _keep_dot("après Jésus-Christ"), text)
    text = re.sub(r"\bpar\s+ex\.", "par exemple", text)
    text = re.sub(r"\b[Cc]f\.\s*", "confère ", text)
    text = re.sub(r"\betc\.", _keep_dot("et cetera"), text)
    text = re.sub(r"\bhab\./", "habitants par ", text)
    text = re.sub(r"\bp\.\s*(?=\d)", "page ", text)
    text = re.sub(r"\bfig\.\s*(?=\d)", "figure ", text)
    text = re.sub(r"\bvol\.\s*(?=\d)", "volume ", text)
    text = re.sub(r"\bChap\.\s*(?=\d|[IVX]+\b)", "Chapitre ", text)
    text = re.sub(r"\bchap\.\s*(?=\d|[IVX]+\b)", "chapitre ", text)
    text = re.sub(r"\benv\.\s*(?=\d)", "environ ", text)
    return text


# After structural cleanup and _PRE_NFKC_APOS folding, these letters and marks
# are NFKC-stable and need no diacritic folding. Excluding all other characters
# rules out digits, operators, URLs, slashes/units, compatibility forms and
# typography changes. Of the remaining rules, only ellipses, dash runs/spaced
# hyphens, Grand', standalone W/Y (including contextual lowercase y) and Roman
# numerals can fire.
# MAINTENANCE: any new rule in normalize_french_for_g2p() that can match these
# allowed characters MUST also be added to _MICRO_TN_PROSE_EXCLUSION_RE.
_MICRO_TN_PROSE_EXCLUSION_RE = re.compile(
    r"""[^a-zA-ZàâäæçéèêëîïôöœùûüÿÀÂÄÆÇÉÈÊËÎÏÔÖŒÙÛÜŸ .,!?;:'"()—-]|"""
    r"\.{3}|--| - |\b(?:[Gg]rand'|[WYy]\b|[IVX]+(?=[eèr]|\b))"
)


def normalize_french_for_g2p(text: str) -> str:
    """Minimal deterministic French TN (numbers, dates, times, units, symbols).

    Produces clean orthographic French with zero raw digits so the neural G2P
    never has to expand arbitrary multi-digit numerals.
    """
    # 0. Structural & abbreviation cleanup (idempotent if caller already ran it).
    text = prepare_french_structure_for_g2p(text)

    # 1. Pre-NFKC apostrophes (folded before the prose fast path so curly ’ prose qualifies).
    text = text.translate(_PRE_NFKC_APOS)
    if not _MICRO_TN_PROSE_EXCLUSION_RE.search(text):
        return re.sub(r"\s+", " ", text).strip()

    # 1b. nº/n°, vulgar fractions, superscripts & micro prefix.
    text = re.sub(r"\b[nN][°º]\s*", "numéro ", text)
    text = re.sub(r"(\d)\s*([½¼¾⅓⅔])", lambda m: f"{m[1]} {_MIXED_FRAC_WORDS[m[2]]}", text)
    text = re.sub(r"(?<!\d)½", "1/2", text)
    text = re.sub(r"(?<!\d)¼", "1/4", text)
    text = re.sub(r"(?<!\d)¾", "3/4", text)
    text = re.sub(r"(?<!\d)⅓", "1/3", text)
    text = re.sub(r"(?<!\d)⅔", "2/3", text)
    # Comparison operators (before m²/µs so "<3 µs" & "<3 m²" keep digit 3; guarded against HTML, <3 hearts, markdown quotes & arrows).
    text = text.replace("≥", " supérieur ou égal à ")
    text = text.replace("≤", " inférieur ou égal à ")
    text = text.replace("≠", " différent de ")
    text = re.sub(r"(?<=[0-9A-Za-zÀ-ÖØ-öø-ÿŒœ)%°])[ \t\u00a0\u202f]*>=[ \t\u00a0\u202f]*(?=[-+]?[0-9]|[A-Za-zÀ-ÖØ-öø-ÿŒœ(])", " supérieur ou égal à ", text)
    text = re.sub(r"(?<=[0-9A-Za-zÀ-ÖØ-öø-ÿŒœ)%°])[ \t\u00a0\u202f]*<=[ \t\u00a0\u202f]*(?=[-+]?[0-9]|[A-Za-zÀ-ÖØ-öø-ÿŒœ(])", " inférieur ou égal à ", text)
    text = re.sub(r"(?<=[0-9A-Za-zÀ-ÖØ-öø-ÿŒœ)%°])[ \t\u00a0\u202f]*!=[ \t\u00a0\u202f]*(?=[-+]?[0-9]|[A-Za-zÀ-ÖØ-öø-ÿŒœ(])", " différent de ", text)
    text = re.sub(r"(^|[ \t\u00a0\u202f\n(])>=[ \t\u00a0\u202f]*(?=[-+]?[0-9])", r"\1supérieur ou égal à ", text)
    text = re.sub(r"(^|[ \t\u00a0\u202f\n(])<=[ \t\u00a0\u202f]*(?=[-+]?[0-9])", r"\1inférieur ou égal à ", text)
    text = re.sub(r"(^|[ \t\u00a0\u202f\n(])!=[ \t\u00a0\u202f]*(?=[-+]?[0-9])", r"\1différent de ", text)
    text = re.sub(r"(?<=[0-9A-Za-zÀ-ÖØ-öø-ÿŒœ)%°])[ \t\u00a0\u202f]+>[ \t\u00a0\u202f]+(?=[-+]?[0-9]|[A-Za-zÀ-ÖØ-öø-ÿŒœ(])", " supérieur à ", text)
    text = re.sub(r"(?<=[0-9A-Za-zÀ-ÖØ-öø-ÿŒœ)%°])[ \t\u00a0\u202f]+<[ \t\u00a0\u202f]+(?=[-+]?[0-9]|[A-Za-zÀ-ÖØ-öø-ÿŒœ(])", " inférieur à ", text)
    _heart_guard = r"(?!3(?!(?:[0-9%°€$£]|[.,][0-9]|[ \t\u00a0\u202f]*(?:ms|min|km|cm|mm|kg|mg|ml|cl|dl|Go|Mo|Ko|To|Hz|kHz|MHz|GHz|dB|kW|MW|[µμ][sgm]|(?:k|c|m)?m[²³]|[smgLlhWVA])(?![A-Za-zÀ-ÖØ-öø-ÿŒœ]))))"
    text = re.sub(r"((?:(?<![0-9A-Za-zÀ-ÖØ-öø-ÿŒœ</=.])[0-9]+(?:[.,][0-9]+)?|[)%°]))[ \t\u00a0\u202f]*>[ \t\u00a0\u202f]*(?=[-+]?[0-9]|[A-Za-zÀ-ÖØ-öø-ÿŒœ](?![A-Za-zÀ-ÖØ-öø-ÿŒœ>]))", r"\1 supérieur à ", text)
    text = re.sub(rf"((?:(?<![0-9A-Za-zÀ-ÖØ-öø-ÿŒœ</=.])[0-9]+(?:[.,][0-9]+)?|[)%°]))[ \t\u00a0\u202f]*<[ \t\u00a0\u202f]*(?={_heart_guard}[-+]?[0-9]|[A-Za-zÀ-ÖØ-öø-ÿŒœ](?![A-Za-zÀ-ÖØ-öø-ÿŒœ>]))", r"\1 inférieur à ", text)
    text = re.sub(r"((?<![A-Za-zÀ-ÖØ-öø-ÿŒœ</=])[A-Za-zÀ-ÖØ-öø-ÿŒœ])[ \t\u00a0\u202f]*>[ \t\u00a0\u202f]*(?=[-+]?[0-9]|[A-Za-zÀ-ÖØ-öø-ÿŒœ](?![A-Za-zÀ-ÖØ-öø-ÿŒœ>]))", r"\1 supérieur à ", text)
    text = re.sub(rf"((?<![A-Za-zÀ-ÖØ-öø-ÿŒœ</=])[A-Za-zÀ-ÖØ-öø-ÿŒœ])[ \t\u00a0\u202f]*<[ \t\u00a0\u202f]*(?={_heart_guard}[-+]?[0-9]|[A-Za-zÀ-ÖØ-öø-ÿŒœ](?![A-Za-zÀ-ÖØ-öø-ÿŒœ>]))", r"\1 inférieur à ", text)
    text = re.sub(r"(?<=[^ \t\u00a0\u202f\n])[ \t\u00a0\u202f]+>(?=[-+]?[0-9])", " supérieur à ", text)
    text = re.sub(rf"(^|[ \t\u00a0\u202f\n])<(?={_heart_guard}[-+]?[0-9])", r"\1inférieur à ", text)
    text = re.sub(rf"({_UNIT_NUM})\s*m[³3]/s(?![\w²³])", lambda m: _format_unit(m[1], "mètre cube par seconde", "mètres cubes par seconde"), text)
    text = re.sub(rf"({_UNIT_NUM})\s*m[³3]/h(?![\w²³])", lambda m: _format_unit(m[1], "mètre cube par heure", "mètres cubes par heure"), text)
    text = re.sub(rf"({_UNIT_NUM})\s*km²(?![\w²³])", lambda m: _format_unit(m[1], "kilomètre carré", "kilomètres carrés"), text)
    text = re.sub(rf"({_UNIT_NUM})\s*cm²(?![\w²³])", lambda m: _format_unit(m[1], "centimètre carré", "centimètres carrés"), text)
    text = re.sub(rf"({_UNIT_NUM})\s*mm²(?![\w²³])", lambda m: _format_unit(m[1], "millimètre carré", "millimètres carrés"), text)
    text = re.sub(rf"({_UNIT_NUM})\s*m²(?![\w²³])", lambda m: _format_unit(m[1], "mètre carré", "mètres carrés"), text)
    text = re.sub(rf"({_UNIT_NUM})\s*cm³(?![\w²³])", lambda m: _format_unit(m[1], "centimètre cube", "centimètres cubes"), text)
    text = re.sub(rf"({_UNIT_NUM})\s*mm³(?![\w²³])", lambda m: _format_unit(m[1], "millimètre cube", "millimètres cubes"), text)
    text = re.sub(rf"({_UNIT_NUM})\s*m³(?![\w²³])", lambda m: _format_unit(m[1], "mètre cube", "mètres cubes"), text)
    text = re.sub(r"\bkm²", " kilomètres carrés", text)
    text = re.sub(r"\bcm²", " centimètres carrés", text)
    text = re.sub(r"\bmm²", " millimètres carrés", text)
    text = re.sub(r"\bm²", " mètres carrés", text)
    text = re.sub(r"\bcm³", " centimètres cubes", text)
    text = re.sub(r"\bmm³", " millimètres cubes", text)
    text = re.sub(r"\bm³", " mètres cubes", text)
    text = re.sub(rf"({_UNIT_NUM})\s*²(?![\w²³])", r"\1 au carré", text)
    text = re.sub(rf"({_UNIT_NUM})\s*³(?![\w²³])", r"\1 au cube", text)
    text = re.sub(rf"({_UNIT_NUM})\s*[µμ]s\b", lambda m: _format_unit(m[1], "microseconde", "microsecondes", feminine=True), text)
    text = re.sub(rf"({_UNIT_NUM})\s*[µμ]g\b", lambda m: _format_unit(m[1], "microgramme", "microgrammes"), text)
    text = re.sub(rf"({_UNIT_NUM})\s*[µμ]m\b", lambda m: _format_unit(m[1], "micromètre", "micromètres"), text)
    text = text.replace("µ", "micro").replace("μ", "micro")

    text = unicodedata.normalize("NFKC", text).translate(_PRE_NFKC_APOS).translate(_QUOTES_TN)
    text = re.sub(r"\.{3,}", "…", text)
    text = re.sub(r"-{2,}|\s-\s", "—", text)
    text = re.sub(r"\b([Gg]rand)'(?=[bcdfghjklmnpqrstvwxzçBDFGHJKLMNPQRSTVWXZÇ])", r"\1-", text)

    # 2. Emails, URLs & phone numbers (preserving leading zeros & speakable separators).
    def _clean_domain(dom: str) -> str:
        parts = dom.split(".")
        if len(parts) >= 2 and parts[-1].lower() in _CCTLD_INITIALISMS:
            parts[-1] = parts[-1].upper()
        return " point ".join(p.replace("-", " tiret ") for p in parts)

    def _clean_url_host(host: str) -> str:
        if re.match(r"^www\.", host, flags=re.IGNORECASE):
            return "trois double vé point " + _clean_domain(host[4:])
        return _clean_domain(host)

    def _email_sub(m: re.Match[str]) -> str:
        raw_user = m[1]
        if raw_user.lower() in _EMAIL_LOCAL_INITIALISMS:
            user = raw_user.upper()
        else:
            user = raw_user.replace(".", " point ").replace("_", " ").replace("-", " tiret ")
        dom = _clean_domain(m[2])
        return f"{user} arobase {dom}"

    def _url_sub(m: re.Match[str]) -> str:
        raw = m[1].rstrip("/")
        if "/" in raw:
            host, path = raw.split("/", 1)
            path_s = path.replace("/", " slash ").replace(".", " point ").replace("-", " ").replace("_", " ")
            return f"{_clean_url_host(host)} slash {path_s}"
        return _clean_url_host(raw)

    text = _EMAIL_RE.sub(_email_sub, text)
    text = _URL_RE.sub(_url_sub, text)
    text = re.sub(r"(?<=\w)@(?=\w)", " arobase ", text)
    text = text.replace("_", " ")

    text = _FR_INTL_PHONE_RE.sub(
        lambda m: f"plusse {int_to_french(int(m[1]))}, {int_to_french(int(m[2]))}, {_phone_pair(m[3])}, {_phone_pair(m[4])}, {_phone_pair(m[5])}, {_phone_pair(m[6])}",
        text,
    )
    text = _FR_PHONE_SPLIT_RE.sub(
        lambda m: f"{_phone_pair(m[1])}, {_phone_pair(m[2])}, {_phone_pair(m[3])}, {_phone_pair(m[4])}, {_phone_pair(m[5])}",
        text,
    )
    text = _FR_PHONE_COMPACT_RE.sub(
        lambda m: f"{_phone_pair(m[1])}, {_phone_pair(m[2])}, {_phone_pair(m[3])}, {_phone_pair(m[4])}, {_phone_pair(m[5])}",
        text,
    )

    # 3. Signs & everyday symbols.
    text = text.replace("±", " plus ou moins ")
    text = text.replace("&", " et ")
    text = text.replace("×", " fois ")
    text = text.replace("÷", " divisé par ")
    text = re.sub(r"(?<![<>!=])=(?![>=])", " égale ", text)
    text = text.replace("§", " paragraphe ")
    text = re.sub(r"~\s*(?=\d)", "environ ", text)
    text = text.replace("~", " environ ")
    text = re.sub(r"#\s*(?=\d)", "numéro ", text)
    text = text.replace("#", " dièse ")
    text = re.sub(r"(?<!\w)\+(?=\d)", "plusse ", text)
    text = text.replace("+", " plusse ")
    text = re.sub(r"(?<![\w.,-])-(?=\d+(?:[.,]\d+)?(?![/-]\d))", "moins ", text)

    # 4. Dates (DD/MM/YYYY, YYYY-MM-DD, year spans 2011/12 & 2013/2014, short dates "du 01/05 au 14/07").
    def _date(day: str, month: str, year: str) -> str:
        d = "premier" if int(day) == 1 else int_to_french(int(day))
        return f"{d} {_MONTHS[int(month) - 1]} {int_to_french(int(year))}"

    text = re.sub(r"\b(0?[1-9]|[12]\d|3[01])/(0?[1-9]|1[0-2])/([12]\d{3})\b", lambda m: _date(m[1], m[2], m[3]), text)
    text = re.sub(r"\b([12]\d{3})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b", lambda m: _date(m[3], m[2], m[1]), text)
    text = re.sub(r"(?<!/)\b((?:19|20)\d{2})/(\d{4}|\d{2})\b(?!/\d)", _expand_year_span, text)
    text = re.sub(
        r"\b(le|du|au)\s+(0[1-9]|[12]\d|3[01])/(0[1-9]|1[0-2])\b(?!/\d)",
        lambda m: f"{m[1]} {'premier' if int(m[2]) == 1 else int_to_french(int(m[2]))} {_MONTHS[int(m[3]) - 1]}",
        text,
        flags=re.IGNORECASE,
    )

    # 5. Fractions, dimensions (4x4) & multipliers (1/2 heure, 1/2 L, 1/2 kg, 3/4, 24h/24, 7j/7, 2x).
    text = re.sub(r"\b24\s*h\s*/\s*24\b", "vingt-quatre heures sur vingt-quatre", text, flags=re.IGNORECASE)
    text = re.sub(r"\b7\s*j\s*/\s*7\b", "sept jours sur sept", text, flags=re.IGNORECASE)
    text = re.sub(r"(?<![\d,.])1(?:/|\u2044)2\s*(?:heure|h)\b(?!['’ʼ])", "une demi-heure", text, flags=re.IGNORECASE)
    text = re.sub(r"(?<![\d,.])1(?:/|\u2044)2\s*[Ll]\b(?!['’ʼ])", "un demi-litre", text)
    text = re.sub(r"(?<![\d,.])1(?:/|\u2044)4\s*[Ll]\b(?!['’ʼ])", "un quart de litre", text)
    text = re.sub(r"(?<![\d,.])3(?:/|\u2044)4\s*[Ll]\b(?!['’ʼ])", "trois quarts de litre", text)
    text = re.sub(r"(?<![\d,.])1(?:/|\u2044)2\s*kg\b(?!['’ʼ])", "un demi-kilogramme", text)
    text = re.sub(r"(?<![\d,.])1(?:/|\u2044)2\s*km\b(?!['’ʼ])", "un demi-kilomètre", text)
    text = re.sub(r"(?<![\d,.])1(?:/|\u2044)2\b", "un demi", text)
    text = re.sub(r"(?<![\d,.])1(?:/|\u2044)3\b", "un tiers", text)
    text = re.sub(r"(?<![\d,.])2(?:/|\u2044)3\b", "deux tiers", text)
    text = re.sub(r"(?<![\d,.])1(?:/|\u2044)4\b", "un quart", text)
    text = re.sub(r"(?<![\d,.])3(?:/|\u2044)4\b", "trois quarts", text)
    text = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", " fois ", text)
    text = re.sub(rf"(?<![\d,.])({_UNIT_NUM})\s*[xX]\b", lambda m: _format_unit(m[1], "fois", "fois", feminine=True), text)

    # 6. Clock times ("1h30min", "14h30", "21h30", "9h05", "8h", "14:30").
    def _clock_head(hour: int) -> str:
        if hour == 0:
            return "zéro heure"
        if hour == 1:
            return "une heure"
        return f"{_int_to_french_str(str(hour), feminine=True)} heures"

    def _clock_min(m: re.Match[str]) -> str:
        hour, mins = int(m[1]), int(m[2])
        head = _clock_head(hour)
        if mins == 0:
            return head
        unit = "minute" if mins < 2 else "minutes"
        return f"{head} {_int_to_french_str(str(mins), feminine=True)} {unit}"

    def _clock(m: re.Match[str]) -> str:
        hour, mins = int(m[1]), m[2]
        head = _clock_head(hour)
        return head if (mins is None or mins == "00") else f"{head} {int_to_french(int(mins))}"

    def _min_sec(m: re.Match[str]) -> str:
        mins, secs = int(m[1]), int(m[2])
        m_u = "minute" if mins < 2 else "minutes"
        s_u = "seconde" if secs < 2 else "secondes"
        return f"{_int_to_french_str(str(mins), feminine=True)} {m_u} {_int_to_french_str(str(secs), feminine=True)} {s_u}"

    # Large/grouped/decimal hour durations FIRST so "10 000 h", "1 000 000 h", "1,5 h" are never parsed as clock times.
    text = re.sub(
        r"(?<![\d.])([1-9]\d{0,2}(?:[ .]\d{3})+|[1-9]\d{3,}|\d+[.,]\d+)\s*[hH]\b",
        lambda m: _format_unit(m[1], "heure", "heures", feminine=True),
        text,
    )
    text = re.sub(r"(?<![\d.,])\b(\d{1,2}|[1-9]\d{2})\s*min\s*([0-5]?\d)\s*s\b(?!['’ʼ])", _min_sec, text)
    text = re.sub(r"(?<![\d.,])\b(\d{1,2}|[1-9]\d{2})\s*[hH]\s*([0-5]\d)\s*min\b", _clock_min, text)
    text = re.sub(r"(?<![\d.,])\b(\d{1,2}|[1-9]\d{2})\s*[hH](?:\s*([0-5]\d))?\b", _clock, text)
    text = re.sub(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", _clock, text)

    # 7. Compound inline prices/heights ("5€50", "1m80") & currencies.
    num = r"(?<![\d.])(?:[1-9]\d{0,2}(?:[ .]\d{3})+|\d+)"

    def _euro_cents(m: re.Match[str]) -> str:
        raw_whole = m[1].strip()
        clean_whole = re.sub(r"[ .]", "", raw_whole)
        cents_n = int(m[2])
        if len(clean_whole) > 1 and clean_whole.startswith("0") and " " not in raw_whole and "." not in raw_whole:
            whole_word = _spell_leading_zeros(clean_whole)
            whole_n = int(clean_whole)
            is_round_m = False
        elif len(clean_whole) >= 13:
            whole_word = _int_to_french_str(raw_whole)
            whole_n = 2
            is_round_m = False
        else:
            whole_n = int(clean_whole)
            whole_word = "un" if whole_n == 1 else int_to_french(whole_n)
            is_round_m = whole_n >= 1_000_000 and whole_n % 1_000_000 == 0
        unit = "d'euros" if is_round_m else ("euro" if whole_n < 2 else "euros")
        base = f"{whole_word} {unit}"
        if cents_n == 0:
            return base
        if cents_n < 10 or is_round_m:
            c_unit = "centime" if cents_n == 1 else "centimes"
            return f"{base} et {int_to_french(cents_n)} {c_unit}"
        return f"{base} {int_to_french(cents_n)}"

    text = re.sub(rf"({num})\s*€\s*(\d{{2}})\b", _euro_cents, text)
    text = re.sub(r"\b(\d{1,2})\s*m\s*(\d{2})\b", lambda m: f"{'un mètre' if int(m[1]) == 1 else int_to_french(int(m[1])) + ' mètres'} {int_to_french(int(m[2]))}", text)

    for pat_sym, sing_m, plur_m, sing_md, plur_md, k_lbl in (
        ("€", "million d'euros", "millions d'euros", "milliard d'euros", "milliards d'euros", "mille euros"),
        (r"EUR\b", "million d'euros", "millions d'euros", "milliard d'euros", "milliards d'euros", "mille euros"),
        (r"\$", "million de dollars", "millions de dollars", "milliard de dollars", "milliards de dollars", "mille dollars"),
        (r"USD\b", "million de dollars", "millions de dollars", "milliard de dollars", "milliards de dollars", "mille dollars"),
        (r"CHF\b", "million de francs suisses", "millions de francs suisses", "milliard de francs suisses", "milliards de francs suisses", "mille francs suisses"),
        ("£", "million de livres", "millions de livres", "milliard de livres", "milliards de livres", "mille livres"),
    ):
        text = re.sub(rf"({num}(?:[.,]\d+)?)\s*Md\s*{pat_sym}", lambda m, s=sing_md, p=plur_md: _format_unit(m[1], s, p), text)
        text = re.sub(rf"({num}(?:[.,]\d+)?)\s*M\s*{pat_sym}", lambda m, s=sing_m, p=plur_m: _format_unit(m[1], s, p), text)
        text = re.sub(rf"({num}(?:[.,]\d+)?)\s*[kK]\s*{pat_sym}", lambda m, kl=k_lbl: kl if m[1].strip() == "1" else f"{m[1]} {kl}", text)

    text = re.sub(rf"({num})[.,](\d{{2}})\s*(?:€|EUR\b)", _euro_cents, text)
    text = re.sub(r"(?<![\d,.])1\s*(?:€|EUR\b)", "un euro", text)
    text = re.sub(rf"({num}(?:[.,]\d+)?)\s*(?:€|EUR\b)", lambda m: _format_unit(m[1], "euro", "euros"), text)
    text = re.sub(rf"(?:€|EUR\b)\s*({num})[.,](\d{{2}})\b", _euro_cents, text)
    text = re.sub(rf"(?:€|EUR\b)\s*({num}(?:[.,]\d+)?)\b", lambda m: _format_unit(m[1], "euro", "euros"), text)
    text = text.replace("€", " euros ")
    text = re.sub(rf"(?:\$|USD\b)\s*({num}(?:[.,]\d+)?)\b", lambda m: _format_unit(m[1], "dollar", "dollars"), text)
    text = re.sub(rf"({num}(?:[.,]\d+)?)\s*(?:\$|USD\b)", lambda m: _format_unit(m[1], "dollar", "dollars"), text)
    text = text.replace("$", " dollars ")
    text = re.sub(rf"CHF\b\s*({num}(?:[.,]\d+)?)\b", lambda m: _format_unit(m[1], "franc suisse", "francs suisses"), text)
    text = re.sub(rf"({num}(?:[.,]\d+)?)\s*CHF\b", lambda m: _format_unit(m[1], "franc suisse", "francs suisses"), text)
    text = re.sub(rf"£\s*({num}(?:[.,]\d+)?)\b", lambda m: _format_unit(m[1], "livre", "livres", feminine=True), text)
    text = re.sub(rf"({num}(?:[.,]\d+)?)\s*£", lambda m: _format_unit(m[1], "livre", "livres", feminine=True), text)
    text = text.replace("£", " livres ")
    text = re.sub(
        rf"({num})\s+(euros|dollars|francs|livres)\b",
        lambda m: f"{_int_to_french_str(m[1])} {_unit_with_million_prep(m[2])}" if _is_round_million_int(m[1]) else m[0],
        text,
        flags=re.IGNORECASE,
    )

    # 8. Temperatures, percentages, computing & SI units (with identifier guard on V/A/W).
    text = re.sub(rf"({_UNIT_NUM})\s*°\s*C\b", lambda m: _format_unit(m[1], "degré Celsius", "degrés Celsius"), text)
    text = re.sub(rf"({_UNIT_NUM})\s*°\s*F\b", lambda m: _format_unit(m[1], "degré Fahrenheit", "degrés Fahrenheit"), text)
    text = re.sub(rf"({_UNIT_NUM})\s*°(?=\w)", lambda m: _format_unit(m[1], "degré", "degrés") + " ", text)
    text = re.sub(rf"({_UNIT_NUM})\s*°", lambda m: _format_unit(m[1], "degré", "degrés"), text)
    text = re.sub(r"°\s*C\b", " degrés Celsius", text)
    text = re.sub(r"°\s*F\b", " degrés Fahrenheit", text)
    text = text.replace("°", " degrés ")
    text = text.replace("%", " pour cent")
    text = re.sub(rf"({_UNIT_NUM})\s*km/h\b", lambda m: _format_unit(m[1], "kilomètre par heure", "kilomètres par heure"), text)
    text = re.sub(rf"({_UNIT_NUM})\s*m/s\b", lambda m: _format_unit(m[1], "mètre par seconde", "mètres par seconde"), text)
    text = re.sub(r"(?<![A-Za-zÀ-ÖØ-öø-ÿŒœ_])km/h\b", " kilomètres par heure", text)
    text = re.sub(r"(?<![A-Za-zÀ-ÖØ-öø-ÿŒœ_])m/s\b", " mètres par seconde", text)
    for pat, sing, plur, fem in _MEASUREMENT_UNITS:
        text = pat.sub(lambda m, s=sing, p=plur, f=fem: _format_unit(m[1], s, p, f), text)
    text = re.sub(r"(?<![\w.,-])(\d{1,3}(?:[.,]\d+)?)s\b(?!['’ʼ])", lambda m: _format_unit(m[1], "seconde", "secondes", True), text)
    for pat, sing, plur, fem, is_amp in _SINGLE_LETTER_UNITS:
        def _sub_1l(m: re.Match[str], s=sing, p=plur, f=fem, amp=is_amp) -> str:
            prev = re.search(r"([A-Za-zÀ-ÖØ-öø-ÿŒœ]+)\.?\s*$", m.string[: m.start()])
            if prev and prev[1].lower() in _UNIT_ID_NOUNS:
                return m[0]
            if amp and re.fullmatch(r"(?:19|20)\d{2}", m[1]) and re.match(r"\s+[a-zà-öø-ÿœ]", m.string[m.end() :]):
                return m[0]
            return _format_unit(m[1], s, p, f)
        text = pat.sub(_sub_1l, text)

    # 9. Remaining slashes & standalone W / contextual Y.
    text = re.sub(r"(?<=\d)(?:/|\u2044)(?=\d)", " sur ", text)
    text = text.replace("/", " ").replace("\u2044", " ")
    text = re.sub(r"(?<![A-Za-zÀ-ÖØ-öø-ÿŒœ'-])\bW\b(?![A-Za-zÀ-ÖØ-öø-ÿŒœ'-])", "double vé", text)
    text = _STANDALONE_Y_CTX_RE.sub(r"\1 i grec", text)
    if text.strip() == "Y":
        text = "i grec"

    # 10. Ordinals & contextual Roman numerals (before splitting glued digit-letter boundaries).
    def _arabic_ord(m: re.Match[str]) -> str:
        val = int(re.sub(r"[ .]", "", m[1]))
        if not (1 <= val < 1_000_000):
            return m[0]
        return _ordinal_fr(val, feminine=("re" in m[2] or "ère" in m[2]), plural=m[2].endswith("s"))

    text = _ARABIC_ORD_RE.sub(_arabic_ord, text)
    text = _ROMAN_ORD_RE.sub(
        lambda m: (
            lambda rm: _ordinal_fr(_roman_to_int(rm[1]), feminine=("re" in rm[2] or "ère" in rm[2]), plural=rm[2].endswith("s"))
            if rm and _roman_to_int(rm[1])
            else m[0]
        )(re.match(r"^([IVXLCDM]+)(er|ers|re|res|ère|ères|e|es|ème|èmes)$", m[0])),
        text,
    )
    text = _ROMAN_CTX_RE.sub(lambda m: f"{m[1]} {int_to_french(_roman_to_int(m[2]))}" if _roman_to_int(m[2]) else m[0], text)

    # 11. Hyphenated numeric ranges & glued letter/digit boundaries (MP3, 5G, 20-3, 2020-2024).
    text = re.sub(r"(?<=\d)-(?=\d)", " ", text)
    text = re.sub(r"(?<=[A-Za-zÀ-ÖØ-öø-ÿŒœ])(?=\d)", " ", text)
    text = re.sub(r"(?<=\d)(?=[A-Za-zÀ-ÖØ-öø-ÿŒœ])", " ", text)

    # 12. Decimals, grouped thousands (before leading-zero codes so "1 000" -> "mille"!), versions & plain integers.
    text = re.sub(rf"({num}),(\d+)\b", lambda m: _spell_decimal(m[1], m[2]), text)
    text = re.sub(r"(?<![\d.])([1-9]\d{0,2}(?:\.\d{3})+)(?!\d|\.\d)", lambda m: _int_to_french_str(m[1]), text)
    text = re.sub(r"(?<!\d)([1-9]\d{0,2}(?: \d{3})+)(?!\d)", lambda m: _int_to_french_str(m[1]), text)
    text = re.sub(
        r"(?<!\d)(\d+(?:\.\d+){2,})(?!\d)",
        lambda m: " point ".join(
            _spell_leading_zeros(p) if (len(p) > 1 and p.startswith("0")) else _int_to_french_str(p)
            for p in m[1].split(".")
        ),
        text,
    )
    text = re.sub(r"(?<!\d)(\d+)\.(\d+)(?!\d)", lambda m: _spell_decimal(m[1], m[2]), text)
    text = re.sub(r"(?<!\d)(0\d+)(?!\d)", lambda m: _spell_leading_zeros(m[1]), text)
    text = re.sub(r"(?<!\d)(\d+)(?!\d)", lambda m: _int_to_french_str(m[1]), text)

    text = _fold_non_french_diacritics(text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# 4. Neural G2P model (pure Stack + upsample x3 + CTC head)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class G2PConfig:
    char_vocab_size: int = len(CHAR_VOCAB)
    ctc_vocab_size: int = CTC_VOCAB_SIZE
    channels: int = 160            # multiple of 32 for GGML Q8_0 packing
    heads: int = 4
    feedforward: int = 448         # multiple of 32 for GGML Q8_0 packing
    kernel: int = 7
    blocks: tuple[str, ...] = ("convnext:1", "attn", "convnext:2", "attn")
    upsample: int = 3              # x3 gives slack for 4-5 letter initialisms (SNCF, HTTPS) and x -> /ks/
    dropout: float = 0.1
    norm_type: str = "layernorm"
    rope_layout: str = "half"
    max_chars: int = 512

    def to_dict(self) -> dict:
        d = asdict(self)
        d["blocks"] = list(self.blocks)
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "G2PConfig":
        data = dict(data)
        if "blocks" in data:
            data["blocks"] = tuple(data["blocks"])
        return cls(**data)


class FrenchG2P(nn.Module):
    """Non-autoregressive character-to-phoneme(+stress) CTC model.

    Reuses ``tiny_voca.model.Stack`` so the exact same ONNX ops and plain-JS
    GGUF Q8_0 kernels execute both the G2P front end and the V2-F acoustic model.
    """

    def __init__(self, config: G2PConfig = G2PConfig()):
        super().__init__()
        self.config = c = config
        self.embedding = nn.Embedding(c.char_vocab_size, c.channels, padding_idx=0)
        self.encoder = Stack(
            c.channels,
            c.heads,
            c.feedforward,
            c.kernel,
            c.dropout,
            c.blocks,
            c.norm_type,
            c.rope_layout,
        )
        self.upsample = nn.Linear(c.channels, c.channels * c.upsample)
        self.head = nn.Linear(c.channels, c.ctc_vocab_size)

    def forward(self, char_ids: torch.Tensor, lengths: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if not torch.jit.is_tracing() and (char_ids.ndim != 2 or char_ids.shape[1] < 1):
            raise ValueError(f"expected non-empty char_ids [B, N], got shape {tuple(char_ids.shape)}")
        bsz, n_chars = char_ids.shape
        if lengths is None:
            lengths = torch.full((bsz,), n_chars, dtype=torch.long, device=char_ids.device)
            mask = None
        else:
            mask = length_mask(lengths, n_chars)
        x = self.embedding(char_ids)
        if mask is not None:
            x = x * mask[..., None]
        h = self.encoder(x, mask)
        up = F.gelu(self.upsample(h)).view(bsz, n_chars * self.config.upsample, self.config.channels)
        logits = self.head(up)
        return logits, lengths * self.config.upsample

    def loss(
        self,
        char_ids: torch.Tensor,
        char_lengths: torch.Tensor,
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        logits, out_lengths = self.forward(char_ids, char_lengths)
        log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)  # [T, B, V]
        return F.ctc_loss(log_probs, targets, out_lengths, target_lengths, blank=CTC_BLANK, zero_infinity=True)

    @torch.inference_mode()
    def predict(self, text: str, use_tn: bool = True) -> Phonemized:
        """Convert French text into ``Phonemized`` ready for ``TinyVoca.synthesize``.

        Matches ``tiny_voca.text.phonemize`` error semantics:
          - empty / whitespace string -> ``ValueError``
          - punctuation-only, emoji, or non-Latin script -> ``NothingToPronounce``
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must not be empty")
        norm = normalize_french_for_g2p(text) if use_tn else text.strip()
        if not norm or not any(ch in _PRONOUNCEABLE_CHARS for ch in norm):
            raise NothingToPronounce("the text has nothing to pronounce")
        unknown_chars = tuple(dict.fromkeys(ch for ch in norm if ch not in CHAR_TO_ID))
        device = self.embedding.weight.device
        char_ids = torch.tensor([encode_chars(norm)], dtype=torch.long, device=device)
        logits, _ = self.forward(char_ids, None)
        pred = logits[0].argmax(dim=-1)
        return decode_ctc_greedy(pred, unknown_chars=unknown_chars)

    def phonemize(self, text: str, use_tn: bool = True) -> Phonemized:
        """Alias for ``predict`` matching ``tiny_voca.text.phonemize`` naming."""
        return self.predict(text, use_tn=use_tn)

    def export_onnx(self, path: str | Path) -> None:
        """Export single-sentence inference graph: char_ids [1, N] -> ctc_ids [1, upsample*N]."""
        class _Wrapper(nn.Module):
            def __init__(self, g2p: FrenchG2P):
                super().__init__()
                self.g2p = g2p

            def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
                logits, _ = self.g2p(char_ids, None)
                return logits.argmax(dim=-1)

        self.eval()
        wrapper = _Wrapper(self).eval()
        dummy = torch.tensor([[CHAR_TO_ID["B"], CHAR_TO_ID["o"], CHAR_TO_ID["n"], CHAR_TO_ID["j"]]], dtype=torch.long)
        export_kwargs = dict(
            input_names=["char_ids"],
            output_names=["ctc_ids"],
            dynamic_axes={"char_ids": {1: "chars"}, "ctc_ids": {1: "steps"}},
            opset_version=17,
        )
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            export_kwargs["dynamo"] = False
        torch.onnx.export(wrapper, (dummy,), str(path), **export_kwargs)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def g2p_model_id(model_or_path) -> str:
    """Return a canonical, path-independent identifier for a neural FrenchG2P model."""
    if model_or_path is None:
        return DEFAULT_G2P_ID
    if isinstance(model_or_path, (str, Path)):
        p = Path(model_or_path)
        if not p.exists():
            return p.stem
        digest = _file_sha256(p)
        if digest == DEFAULT_G2P_SHA256:
            return DEFAULT_G2P_ID
        if p.suffix.lower() == ".pt":
            try:
                ckpt = torch.load(p, map_location="cpu", weights_only=True)
                if isinstance(ckpt, dict) and ckpt.get("g2p_id"):
                    return str(ckpt["g2p_id"])
            except Exception:
                pass
        return f"sha256:{digest[:16]}"
    explicit = getattr(model_or_path, "g2p_id", None)
    if explicit:
        return str(explicit)
    src_path = getattr(model_or_path, "path", None)
    if src_path:
        return g2p_model_id(src_path)
    return "in-memory"


def default_g2p_path() -> Path:
    """Resolve (and download/cache if needed) the pinned default neural FrenchG2P weights from HF."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "Default neural FrenchG2P requires 'huggingface-hub' to download weights, or pass "
            "--g2p <path> / TINY_VOCA_G2P=<path> (or --frontend espeak)."
        ) from exc
    try:
        cached = Path(
            hf_hub_download(
                repo_id=DEFAULT_G2P_REPO,
                filename=DEFAULT_G2P_FILENAME,
                revision=DEFAULT_G2P_REVISION,
            )
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not download or find cached default FrenchG2P ({DEFAULT_G2P_REPO}/{DEFAULT_G2P_FILENAME} "
            f"@ {DEFAULT_G2P_REVISION[:8]}). Pass --g2p <path>, set TINY_VOCA_G2P=<path>, or use --frontend espeak."
        ) from exc
    got_sha = _file_sha256(cached)
    if got_sha != DEFAULT_G2P_SHA256:
        raise RuntimeError(
            f"SHA-256 mismatch for cached FrenchG2P weights {cached}: "
            f"expected {DEFAULT_G2P_SHA256}, got {got_sha}"
        )
    return cached


def load_g2p_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> FrenchG2P:
    """Load a ``FrenchG2P`` checkpoint saved by ``scripts/train_g2p_fr.py``."""
    p = Path(path)
    ckpt = torch.load(p, map_location="cpu", weights_only=True)
    state = ckpt.get("state_dict") or ckpt.get("model")
    if state is None:
        raise ValueError(f"checkpoint {p} missing 'state_dict'")
    model = FrenchG2P(G2PConfig.from_dict(ckpt["config"]))
    model.load_state_dict(state, strict=True)
    model.path = p
    model.g2p_id = str(ckpt["g2p_id"]) if ckpt.get("g2p_id") else g2p_model_id(p)
    return model.to(device).eval()


class OnnxFrenchG2P:
    """Zero-PyTorch runtime wrapper around an exported ``FrenchG2P`` ONNX model (FP32 or INT8)."""

    def __init__(self, path: str | Path, providers: list[str] | None = None):
        import numpy as np
        import onnxruntime as ort

        self._np = np
        self.path = Path(path)
        self.g2p_id = g2p_model_id(self.path)
        self.session = ort.InferenceSession(str(self.path), providers=providers or ["CPUExecutionProvider"])

    def predict(self, text: str, use_tn: bool = True) -> Phonemized:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must not be empty")
        norm = normalize_french_for_g2p(text) if use_tn else text.strip()
        if not norm or not any(ch in _PRONOUNCEABLE_CHARS for ch in norm):
            raise NothingToPronounce("the text has nothing to pronounce")
        unknown_chars = tuple(dict.fromkeys(ch for ch in norm if ch not in CHAR_TO_ID))
        char_ids = self._np.array([encode_chars(norm)], dtype=self._np.int64)
        ctc_ids = self.session.run(None, {"char_ids": char_ids})[0][0]
        return decode_ctc_greedy(ctc_ids, unknown_chars=unknown_chars)

    def phonemize(self, text: str, use_tn: bool = True) -> Phonemized:
        return self.predict(text, use_tn=use_tn)


def load_g2p(path: str | Path, device: str | torch.device = "cpu") -> FrenchG2P | OnnxFrenchG2P:
    """Load either a PyTorch ``.pt`` checkpoint or an exported ``.onnx`` FrenchG2P model."""
    p = Path(path)
    if p.suffix.lower() == ".onnx":
        return OnnxFrenchG2P(p)
    return load_g2p_checkpoint(p, device=device)


def export_g2p_onnx(
    model: FrenchG2P,
    fp32_path: str | Path,
    quantize_int8_path: str | Path | None = None,
) -> dict[str, int]:
    """Export ``FrenchG2P`` to FP32 ONNX and optionally dynamic per-channel INT8 ONNX
    (keeping the final CTC classification ``head`` in FP32)."""
    fp32 = Path(fp32_path)
    fp32.parent.mkdir(parents=True, exist_ok=True)
    model.export_onnx(fp32)
    sizes = {"fp32_bytes": fp32.stat().st_size}
    if quantize_int8_path is not None:
        import onnx
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8 = Path(quantize_int8_path)
        int8.parent.mkdir(parents=True, exist_ok=True)
        graph = onnx.load(str(fp32)).graph
        exclude = [
            node.name
            for node in graph.node
            if node.op_type in ("MatMul", "Gemm")
            and ("head" in node.name or any("head" in inp for inp in node.input))
        ]
        quantize_dynamic(
            str(fp32),
            str(int8),
            weight_type=QuantType.QInt8,
            per_channel=True,
            reduce_range=True,
            op_types_to_quantize=["MatMul", "Gemm"],
            nodes_to_exclude=exclude,
        )
        sizes["int8_bytes"] = int8.stat().st_size
    return sizes
