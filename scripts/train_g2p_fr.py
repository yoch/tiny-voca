"""Teacher dataset builder + CTC trainer + full/E01 evaluator for ``FrenchG2P``.

Usage (inside the tiny-voca repo):
  0. Measure the offline teacher ceiling on E01 + golden + simple (requires espeak-ng):
       PYTHONPATH=src python scripts/train_g2p_fr.py check-teacher --use-spacy-pos

  1. Build distilled train + held-out dev datasets (strict anti-leakage):
       PYTHONPATH=src python scripts/train_g2p_fr.py build-data \
         --texts data/fr_corpus.txt \
         --output data/g2p_fr_train.jsonl \
         --val-output data/g2p_fr_val.jsonl \
         --val-count 5000 \
         --use-spacy-pos

  2. Train neural G2P on Kaggle T4 (fp16) or Colab L4 (bf16):
       PYTHONPATH=src python scripts/train_g2p_fr.py train \
         --train data/g2p_fr_train.jsonl \
         --val data/g2p_fr_val.jsonl \
         --benchmark tests/french_phoneme_benchmark.json \
         --output runs/g2p_fr_v1 \
         --steps 60000 --batch-size 256 --amp auto

  3. Evaluate on E01 272-case French benchmark and/or held-out corpus dev set:
       PYTHONPATH=src python scripts/train_g2p_fr.py eval \
         --checkpoint runs/g2p_fr_v1/g2p_best.pt \
         --benchmark tests/french_phoneme_benchmark.json \
         --val data/g2p_fr_val.jsonl
"""

from __future__ import annotations

import argparse
from array import array
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import re
import sys
import time

import torch
from torch.utils.data import DataLoader, Dataset, Sampler

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from fr_liaison_grammar import (
    LIAISON_BARRIER as _GRAMMAR_LIAISON_BARRIER,
    OnsetLexicon,
    WordTokenInfo,
    apply_plan_barriers,
    extract_word_infos_from_spacy,
    plan_sentence_liaisons,
)
from g2p_fr_v4_data import (
    ACRONYM_PHONES,
    ENGLISH_TH_ALLOWLIST,
    V4TeacherResources,
    _NORM_WORDS_RE,
    apply_v4_teacher_patches,
)

from tiny_voca.g2p_fr import (
    CHAR_TO_ID,
    CTC_BLANK,
    CTC_ID_TO_PAIR,
    MICRO_TN_VERSION,
    FrenchG2P,
    G2PConfig,
    decode_ctc_greedy,
    encode_chars,
    encode_ctc_targets,
    load_g2p_checkpoint,
    normalize_french_for_g2p,
)
from tiny_voca.prosody_fr import _EMAIL_LOCAL_INITIALISMS, _FR_ACRONYM_OVERRIDES, _FR_LEXICON_OVERRIDES
from tiny_voca.text import (
    NothingToPronounce,
    PHONE_SET,
    PUNCTUATION,
    SP,
    SYMBOL_TO_ID,
    SYMBOLS,
    UNK,
    VOWEL_SET,
    frontend,
    phonemize,
    set_frontend,
)

ROOT = Path(__file__).resolve().parents[1]
_V4_RESOURCES: V4TeacherResources | None = None
_ONSET_LEXICON: OnsetLexicon | None = None
LIAISON_GRAMMAR_VERSION = "v5.3-allowlist"


_TH_WORD_RE = re.compile(r"\b[A-Za-zÀ-ÖØ-öø-ÿŒœ]*th[A-Za-zÀ-ÖØ-öø-ÿŒœ]*\b", re.IGNORECASE)
_TH_FINAL_V_MAP = {"a": "ate", "e": "ète", "i": "ite", "o": "ote", "u": "ute", "y": "yte"}
_JE_TU_KEEP_LIAISON = frozenset({
    "suis", "es", "nous", "vous", "les", "mes", "tes", "ses", "nos", "vos", "leurs", "des", "ces",
    "pas", "plus", "jamais", "toujours", "tous", "très", "moins", "sans", "dans", "sous",
    "deux", "trois", "six", "dix", "quelques", "plusieurs", "certains", "certaines", "autres",
    "bons", "grands", "gros", "petits", "beaux", "vieux", "nouveaux", "mauvais",
})
_EUX_NO_LIAISON_RIGHT = frozenset({
    "a", "est", "ont", "avait", "était", "avaient", "étaient", "aura", "aurait", "auront", "iraient", "iront",
    "à", "au", "aux", "avec", "après", "avant", "entre", "envers", "en", "ici", "ainsi", "aussi", "encore",
    "ou", "un", "une",
    "arrivent", "aiment", "attendent", "écoutent", "entrent", "essaient", "ouvrent", "utilisent",
})


def _respell_french_th_word(word: str) -> str:
    """Convert a French word containing 'th' that triggered eSpeak NG's (en) fallback
    into its phonetic French 't' spelling so eSpeak reads it cleanly in (fr)."""
    m = re.match(r"^(.*)([aeiouy])th(s?)$", word, re.IGNORECASE)
    if m:
        stem, v = m.group(1), m.group(2).lower()
        word = stem + _TH_FINAL_V_MAP[v]
    else:
        # Consonant + final -th(s) (Barth, Perth, Werth, synth): keep audible final /t/
        word = re.sub(r"(?<=[bcdfgjklmnpqrsvwxz])ths?$", "te", word, flags=re.IGNORECASE)
    return re.sub(r"th", lambda mm: "T" if mm.group(0)[0].isupper() else "t", word, flags=re.IGNORECASE)


def _init_v4_teacher(
    cache_dir: Path | None = None,
    download: bool = False,
    authoritative_liaison: bool = False,
) -> V4TeacherResources:
    """Load V4/V5 selective consensus + h-aspiré resources and install teacher-only guards:
      1. Authoritative v5.3 liaison mode (`authoritative_liaison=True`): replaces legacy
         `text.py:_no_liaison_pieces` secondary heuristics with a pure U+2060 splitter so
         `fr_liaison_grammar` is the single boundary authority from normalized text to phones.
      2. General (en) 'th -> t' French rescue hook (fixes unseen French 'th' proper names & derivatives).
    """
    global _V4_RESOURCES, _ONSET_LEXICON
    res = V4TeacherResources.load(cache_dir=cache_dir, download=download)
    _V4_RESOURCES = res
    lex_dir = Path(cache_dir) if cache_dir is not None else (ROOT / "data/raw_g2p_fr")
    _ONSET_LEXICON = OnsetLexicon.load(lex_dir / "fr_FR.txt")
    import tiny_voca.text as tv_text

    if not hasattr(tv_text, "_orig_no_liaison_pieces"):
        tv_text._orig_no_liaison_pieces = tv_text._no_liaison_pieces
    if authoritative_liaison:
        tv_text._NO_LIAISON_SPLIT_RE = re.compile(r"\s*\u2060\s*")
        tv_text._no_liaison_pieces = lambda piece: [
            tv_text._phonetic_respell(sub) for sub in tv_text._NO_LIAISON_SPLIT_RE.split(piece)
        ]
    else:
        tv_text._no_liaison_pieces = tv_text._orig_no_liaison_pieces
        tv_text._NO_LIAISON_SPLIT_RE = re.compile(
            r"(?i)(?:\s*\u2060\s*|(?<!\bvingt)\s+(?=\bet\b)|\s+(?=(?:hameaux?|hérauts|hype)\b))"
        )

    if not getattr(tv_text, "_v5_teacher_hooks_installed", False):
        _orig_espeak_subpiece = tv_text._espeak_subpiece
        _orig_no_liaison_verb_v4 = tv_text._no_liaison_after_verb_v4

        def _v5_espeak_subpiece(sub: str):
            raw = tv_text._raw_espeak(sub)
            if "(en)" in raw and _TH_WORD_RE.search(sub):
                rewritten = sub
                changed = False
                for m in _TH_WORD_RE.finditer(sub):
                    w = m.group(0)
                    wl = w.lower()
                    if wl in ENGLISH_TH_ALLOWLIST:
                        continue
                    if "(en)" in tv_text._raw_espeak(w):
                        rep = _respell_french_th_word(w)
                        if rep != w:
                            rewritten = re.sub(rf"\b{re.escape(w)}\b", lambda _, r=rep: r, rewritten, count=1)
                            changed = True
                if changed:
                    return _orig_espeak_subpiece(rewritten)
            return _orig_espeak_subpiece(sub)

        def _v5_no_liaison_after_verb(prev_tok: str, left: str, right: str) -> bool:
            if _orig_no_liaison_verb_v4(prev_tok, left, right):
                return True
            if right[:1] not in tv_text._NO_LIAISON_START:
                return False
            # Block archaic /z/ liaison after je/tu + lexical verb in -s (keeps je suis / tu es untouched)
            if prev_tok in ("je", "tu") and len(left) >= 3 and left.endswith("s") and left.isalpha() and left not in _JE_TU_KEEP_LIAISON:
                return True
            # Block forbidden liaison after d'eux / eux before verb or preposition ("Chacun d'eux a répondu.")
            if left in ("eux", "d'eux") and (right in _EUX_NO_LIAISON_RIGHT or tv_text._is_verb_ent(right)):
                return True
            # Block spurious liaison after Pays-Bas ("Les Pays-Bas ici")
            if left == "pays-bas":
                return True
            return False

        tv_text._espeak_subpiece = _v5_espeak_subpiece
        tv_text._no_liaison_after_verb_v4 = _v5_no_liaison_after_verb
        tv_text._v5_teacher_hooks_installed = True
    return res

# ---------------------------------------------------------------------------
# 1. Offline Teacher Pipeline (preserves all v4 rules + fixes remaining E01/V5 limits)
# ---------------------------------------------------------------------------

_ALL_CAPS_WORD_RE = re.compile(r"(?<![A-Za-zÀ-ÖØ-öø-ÿŒœ])(?<![cjnmtsCJNMTS]')\b[A-Z]{2,6}\b(?![A-Za-zÀ-ÖØ-öø-ÿŒœ])")
_HAS_PROTECTED_UPPER_RE = re.compile(r"\b(?:[A-ZÀ-ÖØ-ÞŒ]{2,}|[B-XZ]|Docker|React)\b")
# Every acronym respelling is strictly ONE word (ZERO spaces!) and phonetically self-accurate
# even in the rare sentences where len(spans) != len(norm_words) (e.g. alongside a spaced ccTLD).
_TEACHER_ACRONYMS: dict[str, str] = {
    **_FR_ACRONYM_OVERRIDES,
    **{k.upper(): v for k, v in _EMAIL_LOCAL_INITIALISMS.items()},
    "IA": "iha",
    "UI": "uhi",
    "UX": "uikse",
    "AI": "aï",
    "AR": "aère",
    "VR": "véère",
    "XR": "iksère",
    "UK": "uka",
    "IP": "ipé",
    "IO": "iho",
    "IT": "ité",
    "IOS": "ihoèsse",
    "IDE": "idéheu",
    "JO": "jiho",
    "IRM": "ièrème",
    "ONG": "oènjé",
    "ONU": "onu",
    "OPEP": "opèpe",
    "OTAN": "otan",
    "CEO": "séheuo",
    "CFO": "séèfo",
    "OK": "oké",
    "PIN": "pine",
    "DJ": "didjé",
    "ARN": "aèrène",
    "URL": "uèrèle",
    "USA": "uèssa",
    "EURL": "euuèrèle",
    "ENS": "euènèsse",
    "ESA": "euèssa",
    "AFNOR": "afnore",
    "IFOP": "ifope",
    "IGN": "igéène",
    "IUT": "iuté",
    "AWS": "adoublevéèsse",
    "AMD": "aèmdé",
    "ARM": "aèrème",
    "OGM": "ogéème",
    "HEC": "acheussé",
    "LED": "lède",
    "SDK": "èsdéka",
    "SARL": "èssaèrèle",
    "SASU": "sazu",
    "SCI": "èsséi",
    "VIH": "véiache",
    "CLI": "séèli",
    "CSE": "séèsseu",
    "DPE": "dépéeu",
    "GCP": "gésépé",
    "GES": "géeuèsse",
    "GIE": "géieu",
    "ZAC": "zake",
    "ZFE": "zèdèfeu",
    "NATO": "nato",
    "BD": "bédé",
    "CV": "sévé",
    "PC": "pésé",
    "PNB": "péènbé",
    "QR": "kuère",
    "JT": "jité",
    "TV": "tévé",
    "KO": "kao",
    "XL": "iksèle",
    "XS": "iksèsse",
    "CD": "sédé",
    "GGUF": "gégéuèfe",
    "ONNX": "oènènikse",
}
assert all(" " not in v for v in _TEACHER_ACRONYMS.values()), "Teacher acronym respellings must be single words"
# ccTLD 2-letter codes ONLY after "point " (from emails/URLs), never in ALL-CAPS prose like "HAUT DE GAMME"!
# Strictly single-word (zero spaces!) so len(spans) == len(norm_words) stays intact for every other patch in the sentence.
_POINT_CCTLD_MAP: dict[str, str] = {
    "FR": "èfère", "UK": "uka", "CH": "céache", "BE": "béheu", "DE": "déheu",
    "CA": "séa", "IO": "iho", "EU": "euhu", "AI": "aï", "TV": "tévé",
    "IT": "ité", "ES": "euèsse", "NL": "ènèle", "JP": "jipé",
}
assert all(" " not in v for v in _POINT_CCTLD_MAP.values()), "ccTLD respellings must be single words"
_POINT_CCTLD_RE = re.compile(r"(\bpoint[\s\u2060]+)(" + "|".join(_POINT_CCTLD_MAP) + r")\b")
_USB_VARIANT_RE = re.compile(r"\bUSB-([AC])\b")
_CHEF_DOEUVRE_RE = re.compile(r"\bchefs?-d'(?:œ|oe)uvres?\b", re.IGNORECASE)
_ROCK_N_ROLL_RE = re.compile(r"\brock-?'n-?'?roll\b", re.IGNORECASE)
_CHTI_RE = re.compile(r"\bch'ti(mi)?s?\b", re.IGNORECASE)
_SAINT_VOWEL_RE = re.compile(
    r"\bSaint-([AÀÂEÉÈÊËIÎÏOÔÖUÙÛÜYŒ][a-zà-öø-ÿœ]+|Honoré|Hilaire|Hélier|Hippolyte|Hubert|Herblain|Hyacinthe|Hilarion|Honorat)\b"
)

# Post-eSpeak word-level fixes for the remaining lexical defects in eSpeak NG 1.51.
_ROSE_RE = re.compile(r"\brose(s)?\b", re.IGNORECASE)
_MONSEIGNEUR_RE = re.compile(r"\bMonseigneur\b", re.IGNORECASE)

# Explicit spelling maps so -gent words keep soft /ʒ/ ("négligeant", NEVER "négligant" /ɡ/!).
_ENT_ADJ_MAP: dict[str, str] = {
    "négligent": "négligeant",
    "président": "présidant",
    "résident": "résidant",
    "précédent": "précédant",
    "excellent": "excellant",
    "violent": "violant",
    "différent": "différant",
    "affluent": "affluant",
    "convergent": "convergeant",
    "divergent": "divergeant",
    "exigent": "exigeant",
    "influent": "influant",
    "équivalent": "équivalant",
    "couvent": "couvant",
}
_ENT_VERB_MAP: dict[str, str] = {
    "négligent": "néglige",
    "président": "préside",
    "résident": "réside",
    "précédent": "précède",
    "excellent": "excelle",
    "violent": "viole",
    "affluent": "afflue",
    "convergent": "converge",
    "divergent": "diverge",
    "exigent": "exige",
    "influent": "influe",
    "équivalent": "équivale",
    "couvent": "couve",
    "parent": "pare",
}
# eSpeak NG 1.51 mispronounces spelled "quatre-vingts" (/katʁvɛ̃/, drops /ə/) and "quatre-vingt-X"
# (/katʁvɛ̃t.../, bogus /t/), and reads "et cetera" as /esətʁa/ instead of /ɛtseteʁa/.
# Passing digits 80..99 and "etc." ONLY to the offline teacher yields exact standard French targets
# while the neural student trains on normal orthographic French.
_QUATRE_VINGT_MAP: dict[str, str] = {
    "quatre-vingts": "80",
    "quatre-vingt-un": "81",
    "quatre-vingt-une": "80 une",
    "quatre-vingt-deux": "82",
    "quatre-vingt-trois": "83",
    "quatre-vingt-quatre": "84",
    "quatre-vingt-cinq": "85",
    "quatre-vingt-six": "86",
    "quatre-vingt-sept": "87",
    "quatre-vingt-huit": "88",
    "quatre-vingt-neuf": "89",
    "quatre-vingt-dix": "90",
    "quatre-vingt-onze": "91",
    "quatre-vingt-douze": "92",
    "quatre-vingt-treize": "93",
    "quatre-vingt-quatorze": "94",
    "quatre-vingt-quinze": "95",
    "quatre-vingt-seize": "96",
    "quatre-vingt-dix-sept": "97",
    "quatre-vingt-dix-huit": "98",
    "quatre-vingt-dix-neuf": "99",
}
_QUATRE_VINGT_RE = re.compile(
    r"\b(" + "|".join(sorted(_QUATRE_VINGT_MAP.keys(), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_ET_CETERA_RE = re.compile(r"\bet\s+cetera\b\.?", re.IGNORECASE)

_PLUS_NEG_MARKERS = frozenset({"ne", "n'", "n’", "jamais", "rien", "personne", "aucun", "aucune", "guère", "ni"})
_PLUS_PREV_BLOCK = frozenset({"non", "pas", "jamais", "rien", "ni", "sans", "guère", "qui"})
_PLUS_POS_PREV = frozenset({
    "de", "en", "un", "le", "au", "peu", "beaucoup", "bien", "encore",
    "fois", "jours", "heures", "minutes", "secondes", "euros", "dollars", "points", "ans", "mois", "mètres", "kilomètres",
})
_PLUS_EN_VERBS = frozenset({
    "veux", "veut", "voudrais", "voudrait", "voulons", "voulez", "veulent",
    "demande", "demandent", "faut", "donne", "donnent", "prends", "prend", "prenez", "prennent",
    "offre", "offrent", "ajoute", "rajoute", "mérite", "méritent", "espérait", "racontais", "faire",
})
_PLUS_CLAUSE_END_PUNCT = frozenset({",", ".", "!", "?", ";", ":", "—", "…", ")"})
_SENS_VERB_PREV1 = frozenset({"je", "tu", "me", "te", "vous", "nous", "m'", "m’", "t'", "t’", "ne", "n'", "n’", "y"})
_SENS_VERB_OBJ = frozenset({"le", "la", "les", "l'", "l’", "en"})
_SENS_VERB_SUBJ = frozenset({"je", "tu", "ne", "n'", "n’"})
_SING_DETS = frozenset({"un", "une", "le", "la", "l'", "l’", "du", "au", "ce", "cet", "cette", "mon", "ton", "son", "notre", "votre", "leur", "quel", "quelle"})
_ADJ_BEFORE = _SING_DETS | frozenset({"très", "trop", "plus", "moins", "assez", "si", "fort", "bien", "peu", "est", "était", "fut", "sera", "semble", "paraît", "reste", "devient"})
_BUT_VERB_SUBJ = frozenset({"il", "elle", "on", "qui"})
_BUT_NOUN_BEFORE = _SING_DETS | frozenset({"sans", "pour", "dans", "par", "beau", "grand", "seul", "unique", "premier", "dernier", "bon", "autre", "meilleur", "superbe"})
_PLURAL_VERB_SUBJ = frozenset({"ils", "elles", "qui"})
_CHUT_VERB_SUBJ = frozenset({"il", "elle", "on", "qui"})
_SPACY_TRIGGER_WORDS = sorted({"but", "chut", "plus", "sens", *_ENT_ADJ_MAP.keys(), *_ENT_VERB_MAP.keys()}, key=len, reverse=True)
_SPACY_TRIGGER_RE = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in _SPACY_TRIGGER_WORDS) + r")\b", re.IGNORECASE)


def _preserve_case(orig: str, repl: str) -> str:
    if orig[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


def apply_spacy_disambiguation(
    doc,
    *,
    add_liaison_barriers: bool = False,
    onset_lexicon: OnsetLexicon | None = None,
    return_plan: bool = False,
):
    """Apply deterministic French syntax cues + spaCy POS-guided homograph respellings,
    and optionally insert invisible ``LIAISON_BARRIER`` markers (``\\u2060``) using the
    single authoritative v5.3 positive syntactic liaison grammar."""
    all_tokens = [tok for sent in doc.sents for tok in sent]
    if not all_tokens:
        return ("", (), ()) if return_plan else ""
    all_low = [t.text.lower() for t in all_tokens]
    tokens: list[str] = []
    verb_override_idxs: set[int] = set()
    pos_cursor = 0
    for sent in doc.sents:
        sent_tokens = list(sent)
        sent_low = {t.text.lower() for t in sent_tokens}
        prev_was_ent_noun: str | None = None
        for idx_in_sent, tok in enumerate(sent_tokens):
            g_idx = pos_cursor + idx_in_sent
            low = all_low[g_idx]
            prev1 = all_low[g_idx - 1] if g_idx >= 1 else ""
            prev2 = all_low[g_idx - 2] if g_idx >= 2 else ""
            prev_tok = all_tokens[g_idx - 1] if g_idx >= 1 else None
            next_tok = all_tokens[g_idx + 1] if g_idx + 1 < len(all_tokens) else None
            next1 = all_low[g_idx + 1] if g_idx + 1 < len(all_tokens) else ""
            rep = tok.text

            if low == "but":
                if prev1 in _BUT_VERB_SUBJ:
                    rep = _preserve_case(tok.text, "bu")
                elif prev1 in _BUT_NOUN_BEFORE:
                    rep = tok.text
                elif tok.pos_ == "VERB":
                    rep = _preserve_case(tok.text, "bu")
                prev_was_ent_noun = None
            elif low in _ENT_ADJ_MAP or low in _ENT_VERB_MAP:
                decided: str | None = None
                if prev_was_ent_noun == low and low in _ENT_VERB_MAP:
                    decided = "VERB"
                elif prev1 in _PLURAL_VERB_SUBJ and low in _ENT_VERB_MAP:
                    decided = "VERB"
                elif (
                    low in _ENT_VERB_MAP
                    and prev_tok is not None
                    and prev_tok.pos_ == "NOUN"
                    and prev1 not in _ENT_VERB_PREV_BLOCK
                    and (
                        ("Plur" in prev_tok.morph.get("Number"))
                        if getattr(prev_tok, "morph", None) is not None
                        else prev_tok.text.lower().endswith(("s", "x"))
                    )
                    and next1 not in _ENT_VERB_NEXT_BLOCK
                    and (
                        next_tok is None
                        or next_tok.pos_ in ("DET", "ADP", "ADV", "PRON", "PUNCT")
                        or next1 in _ENT_VERB_OBJECT_NEXT
                    )
                ):
                    # Plural noun subject + -ent homograph + object/prep/end ("les membres président la séance",
                    # never "deux fois président du Conseil")
                    decided = "VERB"
                elif prev1 in _ADJ_BEFORE and low in _ENT_ADJ_MAP:
                    decided = "ADJ"
                elif (
                    prev2 in _SING_DETS
                    and prev1
                    and not prev1.endswith(("s", "x"))
                    and low in _ENT_ADJ_MAP
                ):
                    # Singular det + singular noun ("un homme négligent") cannot take a 3p-plural -ent verb.
                    decided = "ADJ"
                else:
                    decided = "VERB" if tok.pos_ == "VERB" else ("ADJ" if tok.pos_ in ("ADJ", "NOUN") else None)

                if decided == "ADJ" and low in _ENT_ADJ_MAP:
                    rep = _preserve_case(tok.text, _ENT_ADJ_MAP[low])
                    prev_was_ent_noun = low
                elif decided == "VERB" and low in _ENT_VERB_MAP:
                    rep = _preserve_case(tok.text, _ENT_VERB_MAP[low])
                    verb_override_idxs.add(g_idx)
                    prev_was_ent_noun = None
                else:
                    prev_was_ent_noun = None
            elif low == "chut":
                # Interjection "Chut !" -> /ʃ y t/ ("chute"); passé simple verb "il chut" -> /ʃ y/
                is_excl_or_bos = idx_in_sent == 0 or (next_tok is not None and next_tok.text in ("!", ",", "…", "."))
                if prev1 not in _CHUT_VERB_SUBJ and (is_excl_or_bos or tok.pos_ != "VERB"):
                    rep = _preserve_case(tok.text, "chute")
                prev_was_ent_noun = None
            elif low == "sens":
                if prev1 in _SENS_VERB_PREV1 or (prev1 in _SENS_VERB_OBJ and prev2 in _SENS_VERB_SUBJ):
                    rep = _preserve_case(tok.text, "sang")
                prev_was_ent_noun = None
            elif low == "plus" and tok.pos_ == "ADV" and g_idx > 0:
                at_clause_end = next_tok is None or next_tok.text in _PLUS_CLAUSE_END_PUNCT
                if at_clause_end and prev1 not in _PLUS_PREV_BLOCK and not (sent_low & _PLUS_NEG_MARKERS):
                    has_en = "en" in sent_low or "j'en" in sent_low or "d'en" in sent_low
                    is_inf_verb = prev_tok is not None and prev_tok.pos_ == "VERB" and prev1.endswith(("er", "ir", "re", "oir"))
                    if prev1 in _PLUS_POS_PREV or (has_en and prev1 in _PLUS_EN_VERBS) or is_inf_verb:
                        rep = _preserve_case(tok.text, "plusse")
                prev_was_ent_noun = None
            else:
                prev_was_ent_noun = None
            tokens.append(rep + tok.whitespace_)
        pos_cursor += len(sent_tokens)
    rendered = "".join(tokens)
    if not add_liaison_barriers:
        return (rendered, (), ()) if return_plan else rendered
    lex = onset_lexicon or _ONSET_LEXICON or OnsetLexicon.load(ROOT / "data/raw_g2p_fr/fr_FR.txt")
    # Plan authoritative boundaries on the clean normalized doc, then inject barriers into rendered tokens!
    norm_text = doc.text if hasattr(doc, "text") else "".join(t.text + getattr(t, "whitespace_", "") for t in all_tokens)
    words = extract_word_infos_from_spacy(doc, norm_text)
    plan = plan_sentence_liaisons(words, lex)
    block_after_word = {d.word_idx for d in plan if not d.allow_liaison}
    if block_after_word:
        # Map each blocked word's end char offset back to its token index in `tokens`
        if len(all_tokens) == len(tokens):
            end_to_tok: dict[int, int] = {}
            cur_pos = 0
            for tidx, tok in enumerate(all_tokens):
                t_idx = getattr(tok, "idx", cur_pos)
                t_end = t_idx + len(tok.text)
                end_to_tok[t_end] = tidx
                cur_pos = t_end + len(getattr(tok, "whitespace_", ""))
            barrier_toks: set[int] = set()
            for wi in block_after_word:
                tidx = end_to_tok.get(words[wi].end)
                if tidx is not None:
                    barrier_toks.add(tidx)
            out_pieces: list[str] = []
            for tidx, piece in enumerate(tokens):
                if tidx in barrier_toks:
                    out_pieces.append(piece.rstrip() + f" {LIAISON_BARRIER} ")
                else:
                    out_pieces.append(piece)
            rendered = "".join(out_pieces)
        else:
            rendered = apply_plan_barriers(rendered, words, plan)
    if return_plan:
        return rendered, tuple(words), tuple(plan)
    return rendered


LIAISON_BARRIER = "\u2060"
_ENT_VERB_PREV_BLOCK = frozenset({
    "fois", "ans", "mois", "années", "jours", "heures", "minutes", "semaines", "siècles", "mètres", "euros",
})
_ENT_VERB_NEXT_BLOCK = frozenset({"de", "du", "d'", "d’"})
_ENT_VERB_OBJECT_NEXT = _SING_DETS | frozenset({
    "les", "des", "ces", "mes", "tes", "ses", "nos", "vos", "leurs",
    "à", "au", "aux", "en", "dans", "sur", "avec", "pour", "par", "ici", "là",
})
_BARRIER_VOWEL_START = frozenset("aeiouyàâäéèêëîïôöùûüœæh")
_BARRIER_FINAL_CHARS = frozenset("sxztdnrpfcg")
_BARRIER_STOP_PUNCT = frozenset(",.;:!?—…()[]«»\"/")
_FR_NUMERAL_WORD_RE = re.compile(
    r"^(?:deux|trois|six|dix|vingts?|cents?"
    r"|(?:vingt|trente|quarante|cinquante|soixante|quatre-vingt)-(?:deux|trois|six|dix)"
    r"|quatre-vingts)$"
)
_NUMERAL_BARRIER_NEXT = frozenset({
    "au", "aux", "à", "en", "et", "ou", "où", "avril", "août", "octobre",
    "avec", "après", "avant", "entre", "envers", "ici", "ainsi", "aussi", "encore",
    "est", "a", "ont", "était", "étaient", "auront", "iront",
})
_PROPN_KEEP_LIAISON = frozenset({
    "les", "des", "aux", "ces", "mes", "tes", "ses", "nos", "vos", "leurs",
    "un", "mon", "ton", "son", "aucun", "en", "dans", "sans", "sous", "chez",
    "grand", "grands", "petit", "petits", "bon", "bons", "beau", "beaux",
    "mauvais", "gros", "vieux", "saint", "saints", "moyen", "haut", "hauts",
    "bas", "premier", "premiers", "second", "seconds", "ancien", "anciens",
    "nouveau", "nouveaux", "tout", "tous", "nations", "états", "champs",
})
_LIAISON_KEEP_VERBS = frozenset({
    "suis", "es", "est", "sommes", "sont",
    "était", "étaient", "avais", "avait", "avaient",
    "avons", "avez", "ont",
    "serait", "seraient", "aurait", "auraient",
    "vais", "vas", "allons", "allez", "vont",
    "faut", "peut", "doit", "veut", "vaut",
})
_FAIT_KEEP_NEXT = frozenset({"attention", "appel", "obstacle", "état", "erreur", "honneur", "office", "allusion"})
_SING_NOUN_ALWAYS_BARRIER = frozenset({
    "rendez-vous", "course-relais", "procès-verbal", "sous-sol", "hors-d'œuvre", "hors-d'oeuvre",
})
_ALWAYS_BARRIER_ADV_PREP = frozenset({"après", "depuis", "toujours"})
_CLITIC_STRIP_RE = re.compile(r"^(?:[cdjlmnst]|qu)['’](.+)$")


def _insert_spacy_liaison_barriers(
    doc,
    rendered_tokens: list[str],
    verb_override_idxs: set[int] | None = None,
) -> str:
    """Group spaCy tokens into orthographic words and insert `` \\u2060 `` between
    space-separated words where v5.2 French POS syntax forbids or avoids liaison."""
    all_tokens = [tok for sent in doc.sents for tok in sent]
    if len(all_tokens) != len(rendered_tokens):
        return "".join(rendered_tokens)
    verb_ov = verb_override_idxs or set()

    # Group tokens into whitespace-delimited orthographic chunks (splitting standalone punct).
    groups: list[list[int]] = []
    cur: list[int] = []
    for idx, tok in enumerate(all_tokens):
        is_sep_punct = bool(tok.text) and all(c in _BARRIER_STOP_PUNCT for c in tok.text)
        if is_sep_punct:
            if cur:
                groups.append(cur)
                cur = []
            groups.append([idx])
            continue
        cur.append(idx)
        if tok.whitespace_:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)

    def _word_info(g: list[int]) -> dict:
        raw = "".join(all_tokens[i].text for i in g)
        low = raw.lower()
        alpha_idxs = [i for i in g if any(c.isalpha() for c in all_tokens[i].text)]
        alpha_toks = [all_tokens[i] for i in alpha_idxs]
        first_idx = alpha_idxs[0] if alpha_idxs else g[0]
        last_idx = alpha_idxs[-1] if alpha_idxs else g[-1]
        is_punct = bool(raw) and all(c in _BARRIER_STOP_PUNCT for c in raw)
        has_ws_after = bool(all_tokens[g[-1]].whitespace_)
        return {
            "raw": raw, "low": low, "alpha": alpha_toks,
            "first": all_tokens[first_idx], "last": all_tokens[last_idx],
            "first_idx": first_idx, "last_idx": last_idx,
            "is_punct": is_punct, "ws_after": has_ws_after, "end_idx": g[-1],
        }

    infos = [_word_info(g) for g in groups]
    barrier_after_tok: set[int] = set()

    for wi in range(len(infos) - 1):
        w = infos[wi]
        nxt = infos[wi + 1]
        if w["is_punct"] or nxt["is_punct"] or not w["ws_after"]:
            continue
        nlow = nxt["low"]
        if not nlow or nlow[0] not in _BARRIER_VOWEL_START:
            continue

        low = w["low"]
        if not low or low[-1] not in _BARRIER_FINAL_CHARS:
            continue
        prev_low = infos[wi - 1]["low"] if wi >= 1 and not infos[wi - 1]["is_punct"] else ""
        next2_low = infos[wi + 2]["low"] if wi + 2 < len(infos) and not infos[wi + 2]["is_punct"] else ""
        npos = "VERB" if nxt["first_idx"] in verb_ov else nxt["first"].pos_
        lpos = "VERB" if w["last_idx"] in verb_ov else w["last"].pos_
        lmorph = getattr(w["last"], "morph", None)
        lnum = lmorph.get("Number") if lmorph is not None else ()
        m_clit = _CLITIC_STRIP_RE.match(low)
        stem = m_clit.group(1) if m_clit else low

        block = False
        # Class 6: over-liaised adverbs/prepositions ("après avoir", "depuis une", "toujours associé")
        if low in _ALWAYS_BARRIER_ADV_PREP:
            block = True
        # Class 1: simple & compound numerals before prep/conj/verb/date ("14h42 au 25", "18h20 et", "80 au")
        elif _FR_NUMERAL_WORD_RE.match(low):
            if low == "vingt" and nlow == "et":
                if next2_low not in ("un", "une", "unième", "unièmes"):
                    block = True
            elif low == "deux" and ((nlow == "ou" and next2_low == "trois") or (nlow == "à" and next2_low == "deux")):
                block = False
            elif nlow in ("autre", "autres"):
                block = False
            elif npos in ("ADP", "CCONJ", "SCONJ", "VERB", "AUX", "PRON", "ADV") or nlow in _NUMERAL_BARRIER_NEXT:
                block = True
        # Inverted subject clitics ending in -vous/-nous/-ils/-elles ("Avez-vous un", "Gardent-ils un")
        elif low.endswith(("-vous", "-nous", "-ils", "-elles")) and low not in _SING_NOUN_ALWAYS_BARRIER:
            block = True
        # Keep natural inverted -on ("Est-on allé ?") and fixed adverb "tout" ("tout à fait", "tout autre")
        elif low.endswith(("-on", "-t-on")) or (low == "tout" and nlow in ("à", "autre", "autres", "en", "au", "heureux", "entier", "entière")):
            block = False
        # Class 4: Proper nouns PROPN (protecting det/prep/prenominal adjectives mistagged PROPN in titles:
        # "Les Échos", "Grand Est", "Moyen Âge", "Saint Antoine", "Nations unies")
        elif any(t.pos_ == "PROPN" for t in w["alpha"]) and low not in _PROPN_KEEP_LIAISON and lpos not in ("DET", "ADP"):
            block = True
        # Class 2: Ordinary lexical VERBs & non-keep AUX imperfects ("travaillait à", "devrait être", "devient un"),
        # NEVER touching adjectives like "un parfait exemple" / "en parfait état"
        elif (lpos == "VERB" or (lpos == "AUX" and stem.endswith(("ait", "aient")))) and stem not in _LIAISON_KEEP_VERBS:
            if stem == "fait" and nlow in _FAIT_KEEP_NEXT:
                block = False
            else:
                block = True
        # Class 5: Singular NOUNs & invariable singular compounds ("rendez-vous est", "nez en l'air", "taux est")
        elif low in _SING_NOUN_ALWAYS_BARRIER or (lpos == "NOUN" and "Sing" in lnum and low not in _PROPN_KEEP_LIAISON):
            is_idiom = (
                (low == "temps" and nlow == "en" and (prev_low == "de" or next2_low == "temps"))
                or (low == "temps" and nlow == "à" and next2_low == "autre")
                or (low == "mot" and nlow == "à" and next2_low == "mot")
                or (low == "bout" and nlow == "en" and next2_low == "bout")
                or (low == "fond" and nlow == "en" and next2_low == "comble")
                or (low == "pied" and nlow == "en" and next2_low == "cap")
                or (low == "pas" and nlow == "à" and next2_low == "pas")
                or (low == "accent" and nlow == "aigu")
            )
            if not is_idiom:
                block = True
        # Class 3: Plural NOUNs before VERB / AUX / ADP / CCONJ / SCONJ / ADV / PRON ("archives est", "taxes imposées")
        elif lpos == "NOUN" and "Plur" in lnum and low not in _PROPN_KEEP_LIAISON:
            if npos in ("VERB", "AUX", "ADP", "CCONJ", "SCONJ", "ADV", "PRON") or nlow in _NUMERAL_BARRIER_NEXT:
                block = True

        if block:
            barrier_after_tok.add(w["end_idx"])

    out: list[str] = []
    for idx, piece in enumerate(rendered_tokens):
        if idx in barrier_after_tok:
            out.append(piece.rstrip() + f" {LIAISON_BARRIER} ")
        else:
            out.append(piece)
    return "".join(out)


# Audited eSpeak NG 1.51 lexical pronunciation defects caught by dual-oracle
# CNRS Lexique383 + Wiktionary ipa-dict consensus (and ear-verified on v2f_fr5v_115k).
# Applied ONLY in the offline teacher so the neural student surpasses eSpeak NG 1.51!
_TEACHER_AUDITED_LEXICON: tuple[tuple[re.Pattern[str], str], ...] = (
    # Silent final -ct (eSpeak says /kt/ on respect/aspect/suspect/instinct/distinct and Italian /sutʃin/ on succinct)
    (re.compile(r"\brespects?\b", re.IGNORECASE), "respè"),
    (re.compile(r"\baspects?\b", re.IGNORECASE), "aspè"),
    (re.compile(r"\bsuspects?\b", re.IGNORECASE), "suspè"),
    (re.compile(r"\bcirconspects?\b", re.IGNORECASE), "circonspè"),
    (re.compile(r"\binstincts?\b", re.IGNORECASE), "instin"),
    (re.compile(r"\bdistincts?\b", re.IGNORECASE), "distin"),
    (re.compile(r"\bsuccincts?\b", re.IGNORECASE), "sucsain"),
    # Silent final consonants & French dictionary traps verified against Lexique383 + ipa-dict
    (re.compile(r"\blaids?\b", re.IGNORECASE), "lai"),
    (re.compile(r"\bporcs?\b(?!-)", re.IGNORECASE), "por"),
    (re.compile(r"\bsourcils?\b", re.IGNORECASE), "sourci"),
    (re.compile(r"\bpersils?\b", re.IGNORECASE), "persi"),
    (re.compile(r"\bfournils?\b", re.IGNORECASE), "fourni"),
    (re.compile(r"\btachycardies?\b", re.IGNORECASE), "takicardie"),
    (re.compile(r"\bcholéras?\b", re.IGNORECASE), "koléra"),
    (re.compile(r"\bcholestérols?\b", re.IGNORECASE), "kolestérol"),
    (re.compile(r"\bécholalies?\b", re.IGNORECASE), "ékolalie"),
    (re.compile(r"\bbacilles?\b", re.IGNORECASE), "bacile"),
    (re.compile(r"\bcodicilles?\b", re.IGNORECASE), "codicile"),
    (re.compile(r"\bquartz\b", re.IGNORECASE), "kouartse"),
    (re.compile(r"\bubiquités?\b", re.IGNORECASE), "ubikuité"),
    (re.compile(r"\bcalvities?\b", re.IGNORECASE), "calvicie"),
    (re.compile(r"\bsatiétés?\b", re.IGNORECASE), "saciété"),
    (re.compile(r"\bprognathes?\b", re.IGNORECASE), "prognate"),
    # Interjection "ben" (/bɛ̃/) — case-sensitive to protect proper names ("Big Ben", "Ben est parti")
    (re.compile(r"\bben\b"), "bain"),
    (re.compile(r"\bBen\b(?=[\s\u2060]+(?:oui|non|voyons|alors|si|ça|quoi|tiens)\b|,)"), "Bain"),
    # Loanwords & modern tech terms (rhotic French pronunciation, zero UK r-dropping / CamelCase split)
    (re.compile(r"\bbarmans?\b", re.IGNORECASE), "barmane"),
    (re.compile(r"\byes\b", re.IGNORECASE), "yèsse"),
    (re.compile(r"\bpizzas?\b", re.IGNORECASE), "pidza"),
    (re.compile(r"\bfjords?\b", re.IGNORECASE), "fiorde"),
    (re.compile(r"\bhoodies?\b", re.IGNORECASE), "houdi"),
    (re.compile(r"\bReact\b"), "riakte"),
    (re.compile(r"\bKubernetes\b", re.IGNORECASE), "koubèrnétèsse"),
    (re.compile(r"\bdatasets?\b", re.IGNORECASE), "datassète"),
    (re.compile(r"\bpipelines?\b", re.IGNORECASE), "païplaïne"),
    (re.compile(r"\biPhones?\b", re.IGNORECASE), "aïfone"),
    (re.compile(r"\biPads?\b", re.IGNORECASE), "aïpade"),
    (re.compile(r"\bMacBooks?\b", re.IGNORECASE), "makbouque"),
    (re.compile(r"\bYouTube\b", re.IGNORECASE), "youtoube"),
    (re.compile(r"\bJavaScript\b", re.IGNORECASE), "javaskripte"),
    (re.compile(r"\bTypeScript\b", re.IGNORECASE), "taïpeskripte"),
    (re.compile(r"\bframeworks?\b", re.IGNORECASE), "frémoueurque"),
    (re.compile(r"\bworkflows?\b", re.IGNORECASE), "oueurkflo"),
    (re.compile(r"\bbrainstormings?\b", re.IGNORECASE), "bréïnestorminng"),
    (re.compile(r"\bnewsletters?\b", re.IGNORECASE), "niouzlèteur"),
    (re.compile(r"\b(?:tee|t)-shirts?\b", re.IGNORECASE), "ticheurte"),
    (re.compile(r"\bsweaters?\b", re.IGNORECASE), "souiteur"),
    (re.compile(r"\bpull-?overs?\b", re.IGNORECASE), "pulovère"),
    (re.compile(r"\bblazers?\b", re.IGNORECASE), "blazère"),
    (re.compile(r"\bburgers?\b", re.IGNORECASE), "beurgueur"),
    (re.compile(r"\bleaders?\b", re.IGNORECASE), "lideur"),
)
_MANAGER_NOUN_RE = re.compile(
    r"\b(le|la|un|une|les|des|du|au|aux|ce|cet|ces|mon|ton|son|notre|votre|leur|bon|grand|nouveau|nouvelle|vrai|ancien|jeune)(\s+)managers?\b",
    re.IGNORECASE,
)
_GN_NI_VOWEL_RE = re.compile(r"ni(?:[aeiouyàâäéèêëîïôöùûüœ](?!s?\b)|e[a-zà-öø-ÿ])", re.IGNORECASE)
# Anchored hard-/ɡn/ stems (handles elided clitics like "d'ignition", never touches dignité/indignité/ignominie!).
_GN_HARD_RE = re.compile(r"^(?:(?:[cdjlmnst]|qu)')?(?:cognit|ignit|ignifug|magnat|gneiss|gnos|inexpugnabl|prognath)", re.IGNORECASE)
_AI_DIPHTHONG_TECH_RE = re.compile(r"^(?:(?:[cdjlmnst]|qu)')?(?:pipelines?|iphones?|ipads?|typescript)$", re.IGNORECASE)
_ABS_OBS_WORD_RE = re.compile(r"^(?:ab|ob|sub)(?:s|t)", re.IGNORECASE)
_CAP_ACCENT_STRIP = str.maketrans("ÀÂÄÇÉÈÊËÎÏÔÖÙÛÜ", "AAACEEEEIIOOUUU")


_RHYTHMIC_DE_A = frozenset({"de", "du", "des", "d'", "d’", "à", "au", "aux"})
_RHYTHMIC_STOP_POS = frozenset({"PUNCT", "CCONJ", "SCONJ"})
_RHYTHMIC_CONTENT_POS = frozenset({"NOUN", "PROPN", "ADJ", "VERB", "AUX", "NUM"})


def compute_rhythmic_stress_downgrades(doc, norm_text: str) -> frozenset[int]:
    """Identify orthographic word indices (matching ``_NORM_WORDS_RE``) that are strictly
    internal to a French rhythmic group and should carry secondary stress ``2`` instead of
    group-final primary stress ``1``.

    Calibrated empirically against 5,597 real studio utterances (F1/M1/GF2/NM):
      - Group-FINAL (STAY stress=1, 123-151 ms): before punct, before CCONJ/SCONJ, NP end before VERB/AUX, utterance end.
      - Group-INTERNAL (downgrade 1->2, 85-103 ms):
          1. PROPN -> PROPN (flat:name, 85 ms)
          2. AUX/VERB -> VERB (compound/modal, 85 ms)
          3. VERB -> obj/obl/xcomp/arg (85 ms)
          4. ADJ -> NOUN (pre-nominal, 85 ms)
          5. NOUN -> PROPN (apposition, 85 ms)
          6. NOUN -> de/du/des/d'/à/au/aux + NMOD (96 ms)
          7. NOUN -> ADJ (amod, e.g. 'haricots verts', 96 ms)
          8. NUM -> NOUN (96 ms)
    """
    word_matches = list(_NORM_WORDS_RE.finditer(norm_text))
    n_w = len(word_matches)
    if n_w < 2:
        return frozenset()

    # Map each orthographic word span [start, end) -> (first_nonpunct_tok_idx, last_nonpunct_tok_idx).
    # Using LAST token for current word (e.g. "l'équipe" -> "équipe") and FIRST token for next word
    # (e.g. "qu'il" -> "qu'" SCONJ, "l'équipe" -> "l'" DET) prevents clitic bypass of SCONJ/NP boundaries!
    toks = list(doc)
    if not toks:
        return frozenset()
    word_first_tok: list[int | None] = []
    word_last_tok: list[int | None] = []
    t_cursor = 0
    n_t = len(toks)
    for m in word_matches:
        ws, we = m.start(), m.end()
        while t_cursor < n_t and (toks[t_cursor].idx + len(toks[t_cursor].text)) <= ws:
            t_cursor += 1
        covered: list[int] = []
        k = t_cursor
        while k < n_t and toks[k].idx < we:
            if toks[k].pos_ != "PUNCT":
                covered.append(k)
            k += 1
        word_first_tok.append(covered[0] if covered else None)
        word_last_tok.append(covered[-1] if covered else None)

    downgrades: set[int] = set()
    for w_idx in range(n_w - 1):
        # Never downgrade across punctuation sitting between word w_idx and w_idx+1.
        between = norm_text[word_matches[w_idx].end() : word_matches[w_idx + 1].start()]
        if between.strip():
            continue
        ti = word_last_tok[w_idx]
        tj_first = word_first_tok[w_idx + 1]
        tj_last = word_last_tok[w_idx + 1]
        if ti is None or tj_first is None or tj_last is None:
            continue
        t_cur = toks[ti]
        t_nxt = toks[tj_first]
        pos_c, pos_n = t_cur.pos_, t_nxt.pos_
        if pos_c not in _RHYTHMIC_CONTENT_POS or pos_n in _RHYTHMIC_STOP_POS:
            continue
        # Never downgrade across a sentence boundary detected by spaCy.
        if t_cur.sent != t_nxt.sent:
            continue
        # Protect NP-final subject/noun before conjugated verb/aux ("Le héros arrive.", "Les haricots verts attendent.").
        if pos_c in ("NOUN", "PROPN", "ADJ") and pos_n in ("VERB", "AUX"):
            continue

        same_group_dep = (t_cur.head == t_nxt) or (t_nxt.head == t_cur)

        # Rule 1: PROPN -> PROPN (Anaïs Moreau: flat:name / appos, 85 ms)
        if pos_c == "PROPN" and pos_n == "PROPN" and same_group_dep:
            downgrades.add(w_idx)
        # Rule 2: AUX/VERB -> non-finite VERB (Inf/Part: "a obtenu", "veut partir", NEVER "qui jouent courent"),
        #         or AUX -> DET/ADV ("est un", "est très": 85-96 ms)
        elif (
            (pos_c in ("AUX", "VERB") and pos_n == "VERB" and bool(set(t_nxt.morph.get("VerbForm")) & {"Inf", "Part"}))
            or (pos_c == "AUX" and pos_n in ("DET", "ADV"))
        ):
            downgrades.add(w_idx)
        # Rule 3: VERB -> direct object / complement inside VP (85-96 ms; exclude VERB->NUM and SCONJ/clauses!)
        elif pos_c == "VERB" and (
            pos_n in ("DET", "NOUN", "PROPN", "PRON", "ADP", "ADV")
            or (pos_n == "ADJ" and t_nxt.dep_ == "xcomp")
        ):
            downgrades.add(w_idx)
        # Rule 4: ADJ -> NOUN pre-nominal (petite ville, grand projet: 85 ms)
        elif pos_c == "ADJ" and pos_n == "NOUN" and t_cur.head == t_nxt:
            downgrades.add(w_idx)
        # Rule 5: NOUN -> PROPN / NOUN apposition ONLY within same constituent ("docteur Martin", "rue Pasteur", NEVER "Ce matin Paul part")
        elif pos_c == "NOUN" and pos_n in ("PROPN", "NOUN") and (
            same_group_dep or t_nxt.dep_ in ("flat:name", "appos", "nmod")
        ):
            downgrades.add(w_idx)
        # Rule 6: NOUN -> de/du/des(ADP)/d'/à/au/aux + NMOD attached to THIS noun ("pommes de terre",
        #         NEVER "Il donne le livre à Marie" or "Il donne aux enfants des livres"!)
        elif pos_c == "NOUN" and (
            (
                t_nxt.pos_ == "ADP"
                and t_nxt.text.lower() in _RHYTHMIC_DE_A
                and (t_nxt.head.head == t_cur)
                and (t_nxt.head.pos_ != "PRON")
            )
            or (
                word_matches[w_idx + 1].group(0).lower().startswith(("d'", "d’"))
                and toks[tj_last].head == t_cur
            )
        ):
            downgrades.add(w_idx)
        # Rule 7: NOUN -> ADJ amod attached to THIS noun ("haricots verts", "président français": 96 ms)
        elif pos_c == "NOUN" and pos_n == "ADJ" and t_nxt.dep_ == "amod" and t_nxt.head == t_cur:
            downgrades.add(w_idx)
        # Rule 8: NUM -> NOUN nummod attached to THIS noun ("trois minutes", "vingt euros": 96 ms)
        elif pos_c == "NUM" and pos_n == "NOUN" and t_cur.head == t_nxt:
            downgrades.add(w_idx)
    return frozenset(downgrades)


def _prepare_teacher_pre_spacy(norm_text: str) -> str:
    """Apply acronym, compound, lexicon, audited eSpeak fixes, quatre-vingt, etc., and rose/rôse teacher overrides."""
    out = _USB_VARIANT_RE.sub(lambda m: "uèssebécé" if m[1] == "C" else "uèssebéa", norm_text)
    out = _POINT_CCTLD_RE.sub(lambda m: m[1] + _POINT_CCTLD_MAP[m[2]], out)
    out = _ALL_CAPS_WORD_RE.sub(lambda m: _TEACHER_ACRONYMS.get(m[0], m[0]), out)
    out = _CHEF_DOEUVRE_RE.sub(lambda m: _preserve_case(m[0], "chèdoeuvre"), out)
    out = _ROCK_N_ROLL_RE.sub(lambda m: _preserve_case(m[0], "rokènrole"), out)
    out = _CHTI_RE.sub(lambda m: _preserve_case(m[0], "chtimi" if m[1] else "chti"), out)
    out = _SAINT_VOWEL_RE.sub(
        lambda m: "Sain-t" + (m[1][1:] if m[1][:1].lower() == "h" else m[1][0].lower() + m[1][1:]),
        out,
    )
    for pat, repl in _FR_LEXICON_OVERRIDES:
        out = pat.sub(repl, out)
    out = _MANAGER_NOUN_RE.sub(lambda m: f"{m[1]}{m[2]}{_preserve_case(m[0].split()[-1], 'manadjeur')}", out)
    for pat, repl in _TEACHER_AUDITED_LEXICON:
        out = pat.sub(lambda m, r=repl: _preserve_case(m[0], r), out)
    out = _QUATRE_VINGT_RE.sub(lambda m: _QUATRE_VINGT_MAP[m[1].lower()], out)
    out = _ET_CETERA_RE.sub("etc.", out)
    out = _ROSE_RE.sub(lambda m: _preserve_case(m[0], "rôse" + (m[1] or "")), out)
    return out


def prepare_teacher_input(raw_text: str, spacy_nlp=None) -> str:
    """Prepare teacher input so eSpeak NG v4 emits clean gold phonemes while
    keeping true punctuation marks intact (validated against v2f_fr5v_115k).
    """
    norm = normalize_french_for_g2p(raw_text)
    if spacy_nlp is not None:
        out = apply_spacy_disambiguation(spacy_nlp(norm), add_liaison_barriers=True)
        return _prepare_teacher_pre_spacy(out)
    return _prepare_teacher_pre_spacy(norm)


def _word_spans(symbols: list[str]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    i, n = 0, len(symbols)
    while i < n:
        if symbols[i] in PHONE_SET or symbols[i] == UNK:
            j = i + 1
            while j < n and (symbols[j] in PHONE_SET or symbols[j] == UNK):
                j += 1
            spans.append((i, j))
            i = j
        else:
            i += 1
    return spans


def _post_fix_teacher_phonemes(
    raw_norm: str,
    symbols: list[str],
    stress: list[int],
    downgrade_word_indices: frozenset[int] | None = None,
    liaison_plan: tuple | list | None = None,
    liaison_words: tuple | list | None = None,
    liaison_stats: dict[str, int] | None = None,
) -> tuple[list[str], list[int]]:
    """Targeted phoneme-level corrections where French orthography cannot force eSpeak NG 1.51:
    - ``jeune`` / ``jeunes`` -> /ʒ œ n/ (eSpeak neutralizes ``jeune`` to /ʒ ø n/, merging with ``jeûne``),
    - French ``gn`` -> /ɲ/ (eSpeak splits ``gn`` into ``n j`` in ``Monseigneur``, ``montagnes``, ``gagner``,
      ``compagnons``, ``lignes``, ``signes``, ``seigneur``, ``poignée`` and drops it to ``n`` in ``compagnie``),
    - Voicing assimilation ``ab/ob/sub + s/t`` -> /p s, p t/ (``absence``, ``absolument``, ``obscur``, ``obtenir``),
    - ``bungalow(s)`` -> /b œ̃ ɡ a l o/, ``souhait*`` -> /s w ɛ t .../.
    """
    norm_words = _NORM_WORDS_RE.findall(raw_norm)
    low_words = [w.lower().replace("’", "'").replace("‘", "'") for w in norm_words]
    # Re-merge `"quatre-vingt-une"` (sent to eSpeak as `"80 une"`) into a single span so len(spans) == len(norm_words)!
    if "quatre-vingt-une" in low_words:
        spans_qv = _word_spans(symbols)
        if len(spans_qv) > len(low_words):
            for idx_qv in range(len(spans_qv) - 2, -1, -1):
                a1, b1 = spans_qv[idx_qv]
                a2, b2 = spans_qv[idx_qv + 1]
                if symbols[a1:b1] in (["k", "a", "t", "ʁ", "ə", "v", "ɛ̃"], ["k", "a", "t", "ʁ", "v", "ɛ̃"]) and symbols[a2:b2] == ["y", "n"] and symbols[b1:a2] == [SP]:
                    symbols = symbols[:b1] + symbols[a2:]
                    stress = stress[:b1] + stress[a2:]
                    break
    # Re-split eSpeak's merged 3-word idiom `"temps en temps"` (`t ɑ̃ z ɑ̃ t ɑ̃`) into 3 `<sp>`-separated spans
    # so `len(spans) == len(norm_words)` holds for the entire sentence!
    if "temps" in low_words and "en" in low_words:
        spans_tt = _word_spans(symbols)
        if len(spans_tt) < len(low_words):
            for a_t, b_t in reversed(spans_tt):
                if symbols[a_t:b_t] == ["t", "ɑ̃", "z", "ɑ̃", "t", "ɑ̃"]:
                    st_seg = stress[a_t:b_t]
                    symbols = symbols[:a_t] + ["t", "ɑ̃", "z", SP, "ɑ̃", SP, "t", "ɑ̃"] + symbols[b_t:]
                    stress = stress[:a_t] + [st_seg[0], st_seg[1], st_seg[2], 0, st_seg[3], 0, st_seg[4], st_seg[5]] + stress[b_t:]
    has_jeune = any(w in ("jeune", "jeunes") for w in low_words)
    has_jeune_circ = any(w in ("jeûne", "jeûnes") for w in low_words)
    has_gn = any("gn" in w for w in low_words)
    has_compagnie = any(w in ("compagnie", "compagnies") for w in low_words)
    has_abs_obs = any(_ABS_OBS_WORD_RE.match(w) for w in low_words)
    has_bungalow = any(w in ("bungalow", "bungalows") for w in low_words)
    has_souhait = any(w.startswith("souhait") for w in low_words)
    has_ai_tech = any(_AI_DIPHTHONG_TECH_RE.match(w) for w in low_words)
    _VINGT_HMUET_NOUNS = ("heures", "hommes", "habitants", "hôtels", "hôpitaux", "hectares", "hivers", "histoires", "hélicoptères")
    has_vingt_hmuet = any(low_words[i] == "vingt" and low_words[i + 1] in _VINGT_HMUET_NOUNS for i in range(len(low_words) - 1))
    if has_jeune or has_gn or has_compagnie or has_abs_obs or has_bungalow or has_souhait or has_ai_tech or has_vingt_hmuet:
        # 1. Patch compagnie(s): [k, ɔ̃, p, a, n, i] -> [k, ɔ̃, p, a, ɲ, i]
        if has_compagnie:
            for a, b in _word_spans(symbols):
                if symbols[a:b] == ["k", "ɔ̃", "p", "a", "n", "i"]:
                    symbols[a + 4] = "ɲ"

        # 2. Patch French gn words:
        #    - Soft gn -> [ɲ] (never touching ni+V words like panier/manière OR anchored hard-gn words like cognitif/ignition!)
        #    - Hard gn (cognitif, cognition, ignition, ignifuge, magnat, gneiss, gnose, inexpugnable) -> [ɡ, n]
        if has_gn:
            has_hard_gn = any(_GN_HARD_RE.match(w) for w in low_words)
            has_ni_vowel = any(_GN_NI_VOWEL_RE.search(w) for w in low_words)
            spans = _word_spans(symbols)
            if has_hard_gn:
                if len(spans) == len(low_words):
                    for (a, b), w in reversed(list(zip(spans, low_words))):
                        seg = symbols[a:b]
                        if _GN_HARD_RE.match(w):
                            for k in range(len(seg) - 1, -1, -1):
                                idx = a + k
                                if seg[k] == "ɲ":
                                    st_g = stress[idx]
                                    symbols = symbols[:idx] + ["ɡ", "n"] + symbols[idx + 1 :]
                                    stress = stress[:idx] + [0, st_g] + stress[idx + 1 :]
                                elif k >= 1 and seg[k - 1] == "n" and seg[k] == "j" and (k < 2 or seg[k - 2] != "ɡ"):
                                    st_g = max(stress[idx - 1], stress[idx])
                                    symbols = symbols[: idx - 1] + ["ɡ", "n"] + symbols[idx + 1 :]
                                    stress = stress[: idx - 1] + [0, st_g] + stress[idx + 1 :]
                        elif "gn" in w and not _GN_NI_VOWEL_RE.search(w):
                            for k in range(len(seg) - 2, -1, -1):
                                if seg[k] == "n" and seg[k + 1] == "j":
                                    idx = a + k
                                    st_nj = max(stress[idx], stress[idx + 1])
                                    symbols = symbols[:idx] + ["ɲ"] + symbols[idx + 2 :]
                                    stress = stress[:idx] + [st_nj] + stress[idx + 2 :]
                elif all(_GN_HARD_RE.match(w) for w in low_words if "gn" in w):
                    for a, b in reversed(spans):
                        seg = symbols[a:b]
                        for k in range(len(seg) - 1, -1, -1):
                            idx = a + k
                            if seg[k] == "ɲ":
                                st_g = stress[idx]
                                symbols = symbols[:idx] + ["ɡ", "n"] + symbols[idx + 1 :]
                                stress = stress[:idx] + [0, st_g] + stress[idx + 1 :]
                            elif k >= 1 and seg[k - 1] == "n" and seg[k] == "j" and (k < 2 or seg[k - 2] != "ɡ"):
                                st_g = max(stress[idx - 1], stress[idx])
                                symbols = symbols[: idx - 1] + ["ɡ", "n"] + symbols[idx + 1 :]
                                stress = stress[: idx - 1] + [0, st_g] + stress[idx + 1 :]
            elif not has_ni_vowel:
                # Safe to collapse [n, j] -> [ɲ] across spans (work backwards so slice indices stay valid).
                for a, b in reversed(spans):
                    seg = symbols[a:b]
                    for k in range(len(seg) - 2, -1, -1):
                        if seg[k] == "n" and seg[k + 1] == "j":
                            idx = a + k
                            st_nj = max(stress[idx], stress[idx + 1])
                            symbols = symbols[:idx] + ["ɲ"] + symbols[idx + 2 :]
                            stress = stress[:idx] + [st_nj] + stress[idx + 2 :]
            elif len(spans) == len(low_words):
                for (a, b), w in reversed(list(zip(spans, low_words))):
                    if "gn" not in w or _GN_NI_VOWEL_RE.search(w):
                        continue
                    seg = symbols[a:b]
                    for k in range(len(seg) - 2, -1, -1):
                        if seg[k] == "n" and seg[k + 1] == "j":
                            idx = a + k
                            st_nj = max(stress[idx], stress[idx + 1])
                            symbols = symbols[:idx] + ["ɲ"] + symbols[idx + 2 :]
                            stress = stress[:idx] + [st_nj] + stress[idx + 2 :]

        # 3. Patch voicing assimilation ab/ob/sub + s/t -> [p, s] / [p, t]
        if has_abs_obs:
            for a, b in _word_spans(symbols):
                seg = symbols[a:b]
                if len(seg) >= 3 and seg[0] in ("a", "ɔ", "o", "s") and "b" in seg[:4]:
                    for k in range(min(4, len(seg) - 1)):
                        if seg[k] == "b" and seg[k + 1] in ("s", "t"):
                            symbols[a + k] = "p"
                            break

        # 4. Patch bungalow(s): [b, œ, ŋ, ɡ, a, l, o] -> [b, œ̃, ɡ, a, l, o]
        if has_bungalow:
            for a, b in reversed(_word_spans(symbols)):
                if symbols[a:b] == ["b", "œ", "ŋ", "ɡ", "a", "l", "o"]:
                    st_v = max(stress[a + 1], stress[a + 2])
                    symbols = symbols[: a + 1] + ["œ̃"] + symbols[a + 3 :]
                    stress = stress[: a + 1] + [st_v] + stress[a + 3 :]

        # 5. Patch souhait*: [s, u, ɛ|e, t, ...] -> [s, w, ɛ|e, t, ...]
        if has_souhait:
            for a, b in _word_spans(symbols):
                seg = symbols[a:b]
                if len(seg) >= 4 and seg[0] == "s" and seg[1] == "u" and seg[2] in ("ɛ", "e") and seg[3] == "t":
                    symbols[a + 1] = "w"

        # 6. Patch jeune(s) [ʒ, ø, n] (and liaison form [ʒ, ø, n, z] before vowel) -> /œ/.
        if has_jeune:
            spans = _word_spans(symbols)
            if not has_jeune_circ:
                for a, b in spans:
                    seg = symbols[a:b]
                    if seg == ["ʒ", "ø", "n"] or seg == ["ʒ", "ø", "n", "z"]:
                        symbols[a + 1] = "œ"
            elif len(spans) == len(low_words):
                for (a, b), w in zip(spans, low_words):
                    seg = symbols[a:b]
                    if w in ("jeune", "jeunes") and (seg == ["ʒ", "ø", "n"] or seg == ["ʒ", "ø", "n", "z"]):
                        symbols[a + 1] = "œ"

        # 7. Patch English /aj/ diphthongs on pipeline / iPhone / iPad / TypeScript where eSpeak reads "aï" as [a, i]
        if has_ai_tech:
            spans = _word_spans(symbols)
            if len(spans) == len(low_words):
                for (a, b), w in zip(spans, low_words):
                    if not _AI_DIPHTHONG_TECH_RE.match(w):
                        continue
                    for k in range(a, b - 1):
                        if symbols[k] == "a" and symbols[k + 1] == "i":
                            symbols[k + 1] = "j"

        # 7b. Legacy /t/ liaison in "vingt heures / hommes..." ONLY when no authoritative v5.3 liaison_plan is supplied
        if has_vingt_hmuet and liaison_plan is None:
            spans = _word_spans(symbols)
            if len(spans) == len(low_words):
                for idx_w in range(len(low_words) - 2, -1, -1):
                    if low_words[idx_w] == "vingt" and low_words[idx_w + 1] in _VINGT_HMUET_NOUNS:
                        a, b = spans[idx_w]
                        if symbols[a:b] == ["v", "ɛ̃"]:
                            symbols = symbols[:b] + ["t"] + symbols[b:]
                            stress = stress[:b] + [0] + stress[b:]
            else:
                for idx_s in range(len(spans) - 2, -1, -1):
                    a1, b1 = spans[idx_s]
                    a2, b2 = spans[idx_s + 1]
                    if symbols[a1:b1] == ["v", "ɛ̃"] and symbols[a2:b2] == ["œ", "ʁ"]:
                        symbols = symbols[:b1] + ["t"] + symbols[b1:]
                        stress = stress[:b1] + [0] + stress[b1:]

    # 8. V4/V5 audited patches + single authoritative v5.3 liaison enforcement + optional rhythmic stress.
    symbols, stress = apply_v4_teacher_patches(
        raw_norm,
        symbols,
        stress,
        _V4_RESOURCES,
        downgrade_word_indices=downgrade_word_indices,
        liaison_plan=liaison_plan,
        liaison_words=liaison_words,
        liaison_stats=liaison_stats,
    )
    return symbols, stress


def _ctc_required_steps(targets: list[int]) -> int:
    if not targets:
        return 0
    repeats = sum(1 for a, b in zip(targets[:-1], targets[1:]) if a == b)
    return len(targets) + repeats


def _load_spacy(model_name: str):
    import spacy

    candidates = [model_name]
    for fb in ("fr_core_news_lg", "fr_core_news_md", "fr_core_news_sm"):
        if fb not in candidates:
            candidates.append(fb)
    for cand in candidates:
        try:
            return spacy.load(cand, disable=["ner", "lemmatizer"])
        except OSError:
            continue
    raise RuntimeError(f"None of the spaCy French models {candidates} are installed")


_CANON_STRIP_RE = re.compile(r"[^\w\s'-]", re.UNICODE)


def _canonical_key(text: str) -> str:
    """Case-, apostrophe-, and punctuation-insensitive key for dedup & anti-leakage."""
    s = text.lower().replace("’", "'").replace("‘", "'").replace("`", "'").replace("´", "'")
    s = _CANON_STRIP_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def _load_protected_exclusions(extra_paths: list[Path] | None = None) -> tuple[set[str], set[str]]:
    """Collect protected benchmark/test texts (exact, normalized & canonical keys) and SHA-256 hashes
    to guarantee zero train/test leakage during dataset distillation."""
    protected_texts: set[str] = set()
    protected_hashes: set[str] = set()

    def _add_text(t: str) -> None:
        raw = t.strip()
        if not raw:
            return
        protected_texts.add(raw.lower())
        protected_hashes.add(hashlib.sha256(raw.encode("utf-8")).hexdigest())
        canon_raw = _canonical_key(raw)
        if canon_raw:
            protected_texts.add(canon_raw)
        norm = normalize_french_for_g2p(raw)
        if norm:
            protected_texts.add(norm.lower())
            protected_hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
            canon_norm = _canonical_key(norm)
            if canon_norm:
                protected_texts.add(canon_norm)

    default_json_files = [
        ROOT / "tests/french_phoneme_benchmark.json",
        ROOT / "tests/french_golden_cases.json",
        ROOT / "tests/french_simple_cases.json",
        ROOT / "tests/french_e02_prosody_sentences.json",
        ROOT / "tests/french_g2p_v3_probe.json",
        ROOT / "tests/french_g2p_v4_probe.json",
        ROOT / "tests/french_g2p_v41_probe.json",
        ROOT / "tests/french_g2p_v5_probe.json",
        ROOT / "tests/french_g2p_v5_rhythmic_probe.json",
        ROOT / "tests/french_g2p_v52_probe.json",
        ROOT / "tests/french_liaison_exhaustive.json",
    ]
    for path in default_json_files + list(extra_paths or []):
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        items = data["cases"] if isinstance(data, dict) and "cases" in data else data
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and "text" in item:
                    _add_text(item["text"])
                elif isinstance(item, str):
                    _add_text(item)

    reserve_path = ROOT / "docs/experiments/v1_fr5v_test_reserve.json"
    if reserve_path.exists():
        reserve = json.loads(reserve_path.read_text(encoding="utf-8"))
        for h in reserve.get("reserve_text_hashes", []):
            protected_hashes.add(str(h))
    return protected_texts, protected_hashes


def _is_protected(raw: str, norm: str, protected_texts: set[str], protected_hashes: set[str]) -> bool:
    if raw.lower() in protected_texts or norm.lower() in protected_texts:
        return True
    if _canonical_key(raw) in protected_texts or _canonical_key(norm) in protected_texts:
        return True
    if protected_hashes:
        base_variants = {
            raw,
            norm,
            raw.rstrip(".!?… "),
            norm.rstrip(".!?… "),
            raw.replace("'", "’"),
            raw.replace("’", "'"),
            norm.replace("'", "’"),
        }
        variants = set(base_variants)
        for v in base_variants:
            if v and v[-1] not in ".!?…":
                variants.add(v + ".")
                variants.add(v + " !")
                variants.add(v + " ?")
        for v in variants:
            if v and hashlib.sha256(v.encode("utf-8")).hexdigest() in protected_hashes:
                return True
    return False


def _teacher_phonemize_norm(
    norm: str,
    teacher_in: str,
    downgrade_word_indices: frozenset[int] | None = None,
    liaison_plan: tuple | list | None = None,
    liaison_words: tuple | list | None = None,
    liaison_stats: dict[str, int] | None = None,
) -> tuple[list[str], list[int], list[int]]:
    ph = phonemize(teacher_in)
    syms, st = _post_fix_teacher_phonemes(
        norm,
        list(ph.symbols),
        list(ph.stress),
        downgrade_word_indices=downgrade_word_indices,
        liaison_plan=liaison_plan,
        liaison_words=liaison_words,
        liaison_stats=liaison_stats,
    )
    if UNK in syms:
        raise ValueError(f"unknown_phone:{ph.unknown}")
    ids = [SYMBOL_TO_ID[s] for s in syms]
    return syms, ids, st


def check_teacher(
    use_spacy_pos: bool = False,
    spacy_model: str = "fr_core_news_lg",
    v4_cache_dir: Path | None = None,
    rhythmic_stress: bool = False,
) -> dict:
    """Measure the exact offline teacher ceiling on E01 (272 cases) before distillation."""
    set_frontend("espeak")
    assert frontend() == "espeak", f"teacher must run on espeak, got {frontend()!r}"
    _init_v4_teacher(cache_dir=v4_cache_dir, download=v4_cache_dir is not None, authoritative_liaison=use_spacy_pos)
    # Fail fast if eSpeak NG is missing.
    phonemize("Bonjour.")
    nlp = _load_spacy(spacy_model) if (use_spacy_pos or rhythmic_stress) else None
    bench = json.loads((ROOT / "tests/french_phoneme_benchmark.json").read_text(encoding="utf-8"))
    by_cat = defaultdict(lambda: {"total": 0, "exact": 0, "edits": 0, "ref_phones": 0})
    l_stats: dict[str, int] = {}
    failures = []
    for case in bench:
        norm = normalize_french_for_g2p(case["text"])
        downgrades: frozenset[int] | None = None
        l_words, l_plan = None, None
        if nlp is not None:
            doc_norm = nlp(norm)
            if rhythmic_stress:
                downgrades = compute_rhythmic_stress_downgrades(doc_norm, norm)
            if use_spacy_pos:
                dis, l_words, l_plan = apply_spacy_disambiguation(doc_norm, add_liaison_barriers=True, onset_lexicon=_ONSET_LEXICON, return_plan=True)
                teacher_in = _prepare_teacher_pre_spacy(dis)
            else:
                teacher_in = _prepare_teacher_pre_spacy(norm)
        else:
            teacher_in = _prepare_teacher_pre_spacy(norm)
        syms, _, _ = _teacher_phonemize_norm(norm, teacher_in, downgrade_word_indices=downgrades, liaison_plan=l_plan, liaison_words=l_words, liaison_stats=l_stats)
        got_phones = [s for s in syms if s in PHONE_SET or s == UNK]
        variants = [v.split() for v in case["variants"]]
        exact = got_phones in variants
        best_dist, best_ref = min(((_edit_distance(got_phones, ref), ref) for ref in variants), key=lambda x: x[0])
        b = by_cat[case["category"]]
        b["total"] += 1
        b["exact"] += int(exact)
        b["edits"] += best_dist
        b["ref_phones"] += len(best_ref)
        if not exact:
            failures.append({"id": case["id"], "text": case["text"], "norm": norm, "teacher_in": teacher_in, "got": " ".join(got_phones), "expected": case["variants"]})
    total = sum(b["total"] for b in by_cat.values())
    exact_t = sum(b["exact"] for b in by_cat.values())
    edits_t = sum(b["edits"] for b in by_cat.values())
    ref_t = sum(b["ref_phones"] for b in by_cat.values())
    return {
        "exact": exact_t,
        "total": total,
        "acc": round(100.0 * exact_t / max(total, 1), 2),
        "per": round(100.0 * edits_t / max(ref_t, 1), 2),
        "liaison_stats": l_stats,
        "failures": failures,
    }


def _worker_init_fast_espeak(use_libespeak: bool, v4_cache_dir: str | None = None, authoritative_liaison: bool = False) -> None:
    set_frontend("espeak")
    assert frontend() == "espeak", f"worker must run on espeak, got {frontend()!r}"
    _init_v4_teacher(cache_dir=Path(v4_cache_dir) if v4_cache_dir else None, download=False, authoritative_liaison=authoritative_liaison)
    if use_libespeak:
        import tiny_voca.text as tv_text
        tv_text.espeak_executable = lambda: None
        tv_text._load_libespeak()


def _worker_phonemize_chunk(
    items: list[tuple],
    upsample: int,
) -> tuple[list[tuple[str, list[int]]], dict[str, int]]:
    rows: list[tuple[str, list[int]]] = []
    counts: Counter[str] = Counter()
    for item in items:
        if len(item) == 5:
            norm, teacher_in, dg, l_words, l_plan = item
        else:
            norm, teacher_in, dg = item
            l_words, l_plan = None, None
        try:
            ph = phonemize(teacher_in)
        except NothingToPronounce:
            counts["nothing_to_pronounce"] += 1
            continue
        except Exception:
            counts["espeak_error"] += 1
            continue
        downgrades = frozenset(dg) if dg else None
        l_stats: dict[str, int] = {}
        syms, st = _post_fix_teacher_phonemes(
            norm,
            list(ph.symbols),
            list(ph.stress),
            downgrade_word_indices=downgrades,
            liaison_plan=l_plan,
            liaison_words=l_words,
            liaison_stats=l_stats,
        )
        for lk, lv in l_stats.items():
            if lv:
                counts[f"liaison_{lk}"] += lv
        if UNK in syms:
            counts["unknown_phone"] += 1
            continue
        ids = [SYMBOL_TO_ID[s] for s in syms]
        targets = encode_ctc_targets(ids, st)
        if not targets or _ctc_required_steps(targets) > upsample * len(norm):
            counts["dropped_len"] += 1
            continue
        rows.append((norm, targets))
        counts["kept"] += 1
    return rows, dict(counts)


def _probe_libespeak_parity() -> bool:
    """Return True if in-process libespeak-ng via ctypes is available and matches CLI output bit-for-bit."""
    import tiny_voca.text as tv_text

    set_frontend("espeak")
    assert frontend() == "espeak", f"libespeak probe must run on espeak, got {frontend()!r}"

    probes = ["Bonjour !", "Voir fig. 2.", "etc.", "Les enfants jouent à 14h30."]
    cli_outs = [phonemize(p) for p in probes]
    orig_exec = tv_text.espeak_executable
    try:
        tv_text.espeak_executable = lambda: None
        tv_text._load_libespeak()
        lib_outs = [phonemize(p) for p in probes]
        return all(a.ids == b.ids and a.stress == b.stress for a, b in zip(cli_outs, lib_outs))
    except Exception:
        return False
    finally:
        tv_text.espeak_executable = orig_exec


def build_dataset(
    texts_path: Path,
    output_path: Path,
    use_spacy_pos: bool = False,
    spacy_model: str = "fr_core_news_lg",
    limit: int = 0,
    upsample: int = 3,
    max_chars: int = 480,
    val_texts: Path | None = None,
    val_output: Path | None = None,
    val_count: int = 0,
    seed: int = 42,
    exclude_files: list[Path] | None = None,
    workers: int = 0,
    json_out: Path | None = None,
    v4_cache_dir: Path | None = None,
    rhythmic_stress: bool = False,
) -> dict:
    # Fail fast if eSpeak NG is unavailable so we never exit 0 with 0 rows.
    set_frontend("espeak")
    assert frontend() == "espeak", f"build_dataset teacher must run on espeak, got {frontend()!r}"
    _init_v4_teacher(cache_dir=v4_cache_dir, download=v4_cache_dir is not None, authoritative_liaison=use_spacy_pos)
    phonemize("Bonjour.")
    use_libespeak = _probe_libespeak_parity()

    nlp = _load_spacy(spacy_model) if (use_spacy_pos or rhythmic_stress) else None
    spacy_meta_str = f"{nlp.meta.get('lang', '')}_{nlp.meta.get('name', '')}=={nlp.meta.get('version', '')}" if nlp is not None else "none"
    protected_texts, protected_hashes = _load_protected_exclusions(exclude_files)
    seen_canon: set[str] = set()
    counts: Counter[str] = Counter()

    def _stage_file(path: Path, row_limit: int, prefix: str = "") -> list[tuple[str, str]]:
        staged_local: list[tuple[str, str]] = []
        with path.open(encoding="utf-8") as src:
            for line in src:
                raw = line.strip()
                if not raw:
                    counts[f"{prefix}empty"] += 1
                    continue
                norm = normalize_french_for_g2p(raw)
                if not norm:
                    counts[f"{prefix}empty"] += 1
                    continue
                if len(norm) > max_chars:
                    counts[f"{prefix}too_long"] += 1
                    continue
                if any(ch not in CHAR_TO_ID for ch in norm):
                    counts[f"{prefix}unknown_char"] += 1
                    continue
                if _is_protected(raw, norm, protected_texts, protected_hashes):
                    counts[f"{prefix}excluded_leak"] += 1
                    continue
                canon = _canonical_key(norm)
                if not canon or canon in seen_canon:
                    counts[f"{prefix}duplicate"] += 1
                    continue
                seen_canon.add(canon)
                staged_local.append((norm, _prepare_teacher_pre_spacy(norm)))
                if row_limit and len(staged_local) >= row_limit:
                    break
        return staged_local

    # Pass 1: stage val_texts first (if provided) so natural held-out val is strictly disjoint from train.
    staged_val: list[tuple[str, str]] = _stage_file(val_texts, val_count, prefix="val_") if val_texts else []
    staged_train: list[tuple[str, str]] = _stage_file(texts_path, limit, prefix="")
    if not staged_train:
        raise RuntimeError(f"No usable sentences after filtering {texts_path} ({dict(counts)})")

    # Pass 2: single batched spaCy pass on clean norm (POS homographs + authoritative v5.3 liaison plan + rhythmic stress).
    def _apply_spacy_batch(items: list[tuple[str, str]], counter_key: str) -> list[tuple]:
        if nlp is None or not items:
            return [(n, t, (), None, None) for n, t in items]
        prepared_t = [t for _, t in items]
        downgrades_list: list[tuple[int, ...]] = [() for _ in items]
        words_list: list[tuple | None] = [None for _ in items]
        plans_list: list[tuple | None] = [None for _ in items]
        n_barriers = 0
        n_allowed = 0
        n_dg_words = 0
        docs_norm = nlp.pipe((n for n, _ in items), batch_size=512)
        for i, ((n, _), doc) in enumerate(zip(items, docs_norm)):
            if use_spacy_pos:
                dis, l_words, l_plan = apply_spacy_disambiguation(doc, add_liaison_barriers=True, onset_lexicon=_ONSET_LEXICON, return_plan=True)
                n_barriers += dis.count(LIAISON_BARRIER)
                n_allowed += sum(1 for d in l_plan if d.allow_liaison)
                prepared_t[i] = _prepare_teacher_pre_spacy(dis)
                words_list[i] = l_words
                plans_list[i] = l_plan
            if rhythmic_stress:
                dg = compute_rhythmic_stress_downgrades(doc, n)
                if dg:
                    downgrades_list[i] = tuple(sorted(dg))
                    n_dg_words += len(dg)
        counts[counter_key] = len(items) if use_spacy_pos else 0
        counts[f"{counter_key}_liaison_barriers"] = n_barriers
        counts[f"{counter_key}_liaison_allowed"] = n_allowed
        if rhythmic_stress:
            counts[f"{counter_key}_rhythmic_words"] = n_dg_words
        return [(items[i][0], prepared_t[i], downgrades_list[i], words_list[i], plans_list[i]) for i in range(len(items))]

    prepared_val = _apply_spacy_batch(staged_val, "val_spacy_triggered")
    prepared_train = _apply_spacy_batch(staged_train, "spacy_triggered")
    del nlp  # free spaCy memory before spawning worker processes

    # Pass 3: eSpeak teacher phonemization using spawn context (avoids Linux fork mutex deadlock with libespeak-ng).
    n_workers = workers if workers > 0 else min(os.cpu_count() or 1, 4)

    def _distill(items: list[tuple]) -> list[tuple[str, list[int]]]:
        if not items:
            return []
        out_rows: list[tuple[str, list[int]]] = []
        if n_workers > 1 and len(items) >= 200:
            chunk_size = max(100, (len(items) + n_workers * 8 - 1) // (n_workers * 8))
            chunks = [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]
            v4_cache_arg = str(v4_cache_dir) if v4_cache_dir is not None else None
            with ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_worker_init_fast_espeak,
                initargs=(use_libespeak, v4_cache_arg, use_spacy_pos),
            ) as pool:
                futs = [pool.submit(_worker_phonemize_chunk, ch, upsample) for ch in chunks]
                for fut in futs:
                    ch_rows, ch_counts = fut.result()
                    out_rows.extend(ch_rows)
                    counts.update(ch_counts)
        else:
            _worker_init_fast_espeak(use_libespeak, str(v4_cache_dir) if v4_cache_dir is not None else None, authoritative_liaison=use_spacy_pos)
            ch_rows, ch_counts = _worker_phonemize_chunk(items, upsample)
            out_rows.extend(ch_rows)
            counts.update(ch_counts)
        return out_rows

    val_rows = _distill(prepared_val)
    train_rows = _distill(prepared_train)

    if not train_rows:
        raise RuntimeError(f"Teacher produced 0 valid train rows ({dict(counts)})")

    rng = random.Random(seed)
    rng.shuffle(train_rows)
    if val_texts is None and val_output is not None and val_count > 0:
        n_val = min(val_count, max(1, len(train_rows) // 10))
        val_rows = train_rows[:n_val]
        train_rows = train_rows[n_val:]

    if val_output is not None and val_rows:
        rng.shuffle(val_rows)
        val_output.parent.mkdir(parents=True, exist_ok=True)
        with val_output.open("w", encoding="utf-8") as vf:
            for norm, targets in val_rows:
                vf.write(json.dumps({"text": norm, "targets": targets}, ensure_ascii=False) + "\n")
        counts["val_written"] = len(val_rows)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as dst:
        for norm, targets in train_rows:
            dst.write(json.dumps({"text": norm, "targets": targets}, ensure_ascii=False) + "\n")
    counts["train_written"] = len(train_rows)

    summary = dict(counts)
    dropped_len_pct = 100.0 * counts["dropped_len"] / max(counts["kept"] + counts["dropped_len"], 1)
    summary["dropped_len_pct"] = round(dropped_len_pct, 3)
    summary["micro_tn_version"] = MICRO_TN_VERSION
    summary["use_libespeak"] = use_libespeak
    summary["rhythmic_stress"] = rhythmic_stress
    summary["spacy_model_loaded"] = spacy_meta_str
    summary["liaison_grammar_version"] = LIAISON_GRAMMAR_VERSION if use_spacy_pos else "legacy"
    if _ONSET_LEXICON is not None:
        summary["onset_verified_aspire"] = len(_ONSET_LEXICON.verified_aspire)
        summary["onset_verified_mute"] = len(_ONSET_LEXICON.verified_mute)
    payload = json.dumps(summary, indent=2, ensure_ascii=False)
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(payload, encoding="utf-8")
    print(payload)
    return summary


# ---------------------------------------------------------------------------
# 2. Compact Dataset & Length-Bucketed Batch Sampler for CTC Training
# ---------------------------------------------------------------------------

class G2PDataset(Dataset):
    """Memory-compact dataset storing targets in a single flat uint8 array."""

    def __init__(
        self,
        jsonl_path: Path,
        lowercase_prob: float = 0.07,
        strip_cap_accent_prob: float = 0.0,
        all_caps_prob: float = 0.0,
    ):
        self.texts: list[str] = []
        self.targets = array("B")
        self.offsets = array("Q", [0])
        self.lengths: list[int] = []
        with jsonl_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                txt = row["text"]
                tgts = row["targets"]
                self.texts.append(txt)
                self.lengths.append(len(txt))
                self.targets.extend(tgts)
                self.offsets.append(len(self.targets))
        self.lowercase_prob = lowercase_prob
        self.strip_cap_accent_prob = strip_cap_accent_prob
        self.all_caps_prob = all_caps_prob

    def __len__(self) -> int:
        return len(self.texts)

    def get_raw(self, idx: int) -> tuple[str, list[int]]:
        a, b = self.offsets[idx], self.offsets[idx + 1]
        return self.texts[idx], list(self.targets[a:b])

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        text = self.texts[idx]
        # Never alter casing on sentences containing ALL-CAPS acronyms or standalone uppercase letters.
        if self.lowercase_prob > 0.0 and random.random() < self.lowercase_prob and not _HAS_PROTECTED_UPPER_RE.search(text):
            text = text.lower()
        elif (
            self.all_caps_prob > 0.0
            and " " in text
            and random.random() < self.all_caps_prob
            and not _HAS_PROTECTED_UPPER_RE.search(text)
        ):
            # Teach robustness to multi-word ALL-CAPS prose (half accented, half unaccented French capitals).
            # Guard `" " in text` ensures short isolated Lexique words ("os", "ai", "eu") never turn into fake acronyms.
            text = text.upper()
            if random.random() < 0.5:
                text = text.translate(_CAP_ACCENT_STRIP)
        elif self.strip_cap_accent_prob > 0.0 and random.random() < self.strip_cap_accent_prob:
            # Teach robustness to French unaccented uppercase initials ("État" -> "Etat", "À" -> "A").
            text = text.translate(_CAP_ACCENT_STRIP)
        a, b = self.offsets[idx], self.offsets[idx + 1]
        return encode_chars(text), list(self.targets[a:b])


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Groups similar-length sentences inside shuffled megabatches to cut padding ~3x."""

    def __init__(self, lengths: list[int], batch_size: int, pool_mult: int = 32, seed: int = 42):
        self.lengths = lengths
        self.batch_size = batch_size
        self.pool_size = batch_size * pool_mult
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)
        batches: list[list[int]] = []
        for start in range(0, len(indices), self.pool_size):
            pool = indices[start : start + self.pool_size]
            pool.sort(key=self.lengths.__getitem__)
            for b_start in range(0, len(pool), self.batch_size):
                batch = pool[b_start : b_start + self.batch_size]
                if len(batch) == self.batch_size or len(indices) <= self.batch_size:
                    batches.append(batch)
        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        if len(self.lengths) <= self.batch_size:
            return 1 if self.lengths else 0
        return len(self.lengths) // self.batch_size


def collate_g2p(batch: list[tuple[list[int], list[int]]]):
    char_lens = torch.tensor([len(c) for c, _ in batch], dtype=torch.long)
    tgt_lens = torch.tensor([len(t) for _, t in batch], dtype=torch.long)
    max_c = int(char_lens.max())
    char_ids = torch.zeros((len(batch), max_c), dtype=torch.long)
    flat_targets: list[int] = []
    for i, (c, t) in enumerate(batch):
        char_ids[i, : len(c)] = torch.tensor(c, dtype=torch.long)
        flat_targets.extend(t)
    targets = torch.tensor(flat_targets, dtype=torch.long)
    return char_ids, char_lens, targets, tgt_lens


# ---------------------------------------------------------------------------
# 3. Full Validation (phones + stress + <sp> + punct) & E01 Evaluation
# ---------------------------------------------------------------------------

def _edit_distance(a: list, b: list) -> int:
    dp = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, dp[0] = dp[0], i
        for j, y in enumerate(b, 1):
            prev, dp[j] = dp[j], prev if x == y else 1 + min(prev, dp[j], dp[j - 1])
    return dp[-1]


def _align_pairs(a: list, b: list) -> list[tuple[int | None, int | None]]:
    rows, cols = len(a), len(b)
    cost = [[0] * (cols + 1) for _ in range(rows + 1)]
    for i in range(1, rows + 1):
        cost[i][0] = i
    for j in range(1, cols + 1):
        cost[0][j] = j
    for i in range(1, rows + 1):
        ai = a[i - 1]
        ci, cp = cost[i], cost[i - 1]
        for j in range(1, cols + 1):
            ci[j] = min(cp[j] + 1, ci[j - 1] + 1, cp[j - 1] + (ai != b[j - 1]))
    pairs: list[tuple[int | None, int | None]] = []
    i, j = rows, cols
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    pairs.reverse()
    return pairs


@torch.inference_mode()
def evaluate_val(model: FrenchG2P, val_ds: G2PDataset, batch_size: int = 128, max_rows: int = 0) -> dict:
    """Evaluate full sequence fidelity on a held-out corpus split:
    CTC loss, PER, TER (all tokens), stress accuracy (all matched phones & vowels),
    <sp> boundary F1, punctuation exact rate, and exact (ids, stress) sentence match.
    """
    model.eval()
    device = next(model.parameters()).device
    n_eval = len(val_ds) if not max_rows else min(len(val_ds), max_rows)

    total_loss = 0.0
    n_batches = 0
    phone_edits = ref_phones_tot = 0
    token_edits = ref_tokens_tot = 0
    exact_full = exact_tokens = exact_phones = exact_punct = 0
    matched_phones = matched_stress = matched_vowels = matched_vowel_stress = 0
    sp_tp = sp_fp = sp_fn = 0
    punct_set = frozenset(PUNCTUATION)

    for start in range(0, n_eval, batch_size):
        batch = []
        raw_refs = []
        for idx in range(start, min(start + batch_size, n_eval)):
            txt, tgts = val_ds.get_raw(idx)
            batch.append((encode_chars(txt), tgts))
            raw_refs.append((txt, tgts))
        char_ids, char_lens, targets, tgt_lens = collate_g2p(batch)
        char_ids, char_lens = char_ids.to(device), char_lens.to(device)
        targets, tgt_lens = targets.to(device), tgt_lens.to(device)

        logits, out_lens = model(char_ids, char_lens)
        log_probs = torch.nn.functional.log_softmax(logits.float(), dim=-1).transpose(0, 1)
        loss = torch.nn.functional.ctc_loss(log_probs, targets, out_lens, tgt_lens, blank=CTC_BLANK, zero_infinity=True)
        total_loss += float(loss.item())
        n_batches += 1

        preds = logits.argmax(dim=-1).cpu()
        out_lens_cpu = out_lens.cpu().tolist()
        for row_i, (_, ref_tgts) in enumerate(raw_refs):
            ref_pairs = [CTC_ID_TO_PAIR[t] for t in ref_tgts]
            ref_syms = [SYMBOLS[sid] for sid, _ in ref_pairs]
            ref_st = [st for _, st in ref_pairs]
            pred_ids = preds[row_i, : out_lens_cpu[row_i]].tolist()
            try:
                dec = decode_ctc_greedy(pred_ids)
                got_syms = list(dec.symbols[1:-1])
                got_st = list(dec.stress[1:-1])
            except NothingToPronounce:
                got_syms, got_st = [], []

            if got_syms == ref_syms and got_st == ref_st:
                exact_full += 1
            if got_syms == ref_syms:
                exact_tokens += 1
            ref_p = [(s, st) for s, st in zip(ref_syms, ref_st) if s in PHONE_SET]
            got_p = [(s, st) for s, st in zip(got_syms, got_st) if s in PHONE_SET]
            ref_p_only = [s for s, _ in ref_p]
            got_p_only = [s for s, _ in got_p]
            if got_p_only == ref_p_only:
                exact_phones += 1

            ref_punct = [s for s in ref_syms if s in punct_set]
            got_punct = [s for s in got_syms if s in punct_set]
            if got_punct == ref_punct:
                exact_punct += 1

            token_edits += _edit_distance(got_syms, ref_syms)
            ref_tokens_tot += len(ref_syms)

            aligned = _align_pairs(got_p_only, ref_p_only)
            p_ed = 0
            for gi, ri in aligned:
                if gi is None or ri is None or got_p_only[gi] != ref_p_only[ri]:
                    p_ed += 1
                else:
                    matched_phones += 1
                    if got_p[gi][1] == ref_p[ri][1]:
                        matched_stress += 1
                    if ref_p_only[ri] in VOWEL_SET:
                        matched_vowels += 1
                        if got_p[gi][1] == ref_p[ri][1]:
                            matched_vowel_stress += 1
            phone_edits += p_ed
            ref_phones_tot += len(ref_p_only)

            # <sp> boundary positions measured as phone-index offsets between phones.
            def _sp_positions(syms_seq: list[str]) -> set[int]:
                pos, p_idx = set(), 0
                for s in syms_seq:
                    if s in PHONE_SET:
                        p_idx += 1
                    elif s == SP:
                        pos.add(p_idx)
                return pos

            g_sp, r_sp = _sp_positions(got_syms), _sp_positions(ref_syms)
            sp_tp += len(g_sp & r_sp)
            sp_fp += len(g_sp - r_sp)
            sp_fn += len(r_sp - g_sp)

    sp_f1 = (2.0 * sp_tp) / max(2 * sp_tp + sp_fp + sp_fn, 1)
    return {
        "n": n_eval,
        "loss": round(total_loss / max(n_batches, 1), 4),
        "per": round(100.0 * phone_edits / max(ref_phones_tot, 1), 3),
        "ter": round(100.0 * token_edits / max(ref_tokens_tot, 1), 3),
        "stress_acc": round(100.0 * matched_stress / max(matched_phones, 1), 2),
        "vowel_stress_acc": round(100.0 * matched_vowel_stress / max(matched_vowels, 1), 2),
        "sp_f1": round(100.0 * sp_f1, 2),
        "punct_exact": round(100.0 * exact_punct / max(n_eval, 1), 2),
        "exact_phones": round(100.0 * exact_phones / max(n_eval, 1), 2),
        "exact_tokens": round(100.0 * exact_tokens / max(n_eval, 1), 2),
        "exact_full": round(100.0 * exact_full / max(n_eval, 1), 2),
    }


@torch.inference_mode()
def evaluate_e01(model: FrenchG2P, benchmark_path: Path) -> dict:
    model.eval()
    cases = json.loads(benchmark_path.read_text(encoding="utf-8"))
    by_cat = defaultdict(lambda: {"total": 0, "exact": 0, "edits": 0, "ref_phones": 0})
    failures = []
    for case in cases:
        cat = case["category"]
        try:
            pred = model.predict(case["text"], use_tn=True)
            got_phones = [s for s in pred.symbols if s in PHONE_SET or s == UNK]
        except NothingToPronounce:
            got_phones = []
        variants = [v.split() for v in case["variants"]]
        exact = got_phones in variants
        best_dist, best_ref = min(((_edit_distance(got_phones, ref), ref) for ref in variants), key=lambda x: x[0])

        bucket = by_cat[cat]
        bucket["total"] += 1
        bucket["exact"] += int(exact)
        bucket["edits"] += best_dist
        bucket["ref_phones"] += len(best_ref)
        if not exact:
            failures.append({
                "id": case["id"],
                "category": cat,
                "text": case["text"],
                "got": " ".join(got_phones),
                "expected": case["variants"],
                "edits": best_dist,
            })

    total = sum(b["total"] for b in by_cat.values())
    exact_total = sum(b["exact"] for b in by_cat.values())
    edits_total = sum(b["edits"] for b in by_cat.values())
    ref_total = sum(b["ref_phones"] for b in by_cat.values())
    return {
        "exact": exact_total,
        "total": total,
        "acc": round(100.0 * exact_total / max(total, 1), 2),
        "per": round(100.0 * edits_total / max(ref_total, 1), 2),
        "by_category": {
            k: {
                "exact": v["exact"],
                "total": v["total"],
                "acc": round(100.0 * v["exact"] / max(v["total"], 1), 2),
                "per": round(100.0 * v["edits"] / max(v["ref_phones"], 1), 2),
            }
            for k, v in by_cat.items()
        },
        "failures": failures,
    }


def _resolve_amp(amp_arg: str, device: torch.device) -> tuple[str, torch.dtype | None]:
    if device.type != "cuda" or amp_arg == "none":
        return "none", None
    if amp_arg == "auto":
        # Require native hardware BF16 (SM >= 8: Ampere/Ada/Hopper) so T4 (SM 7.5) uses FP16 Tensor Cores,
        # not slow emulated BF16 (torch.cuda.is_bf16_supported() defaults to including_emulation=True).
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 8:
            return "bf16", torch.bfloat16
        return "fp16", torch.float16
    if amp_arg == "bf16":
        return "bf16", torch.bfloat16
    return "fp16", torch.float16


def train(args: argparse.Namespace) -> None:
    if not args.train.exists():
        raise FileNotFoundError(f"training file not found: {args.train}")
    if args.val and not args.val.exists():
        raise FileNotFoundError(f"validation file not found: {args.val}")
    if args.benchmark and not args.benchmark.exists():
        raise FileNotFoundError(f"benchmark file not found: {args.benchmark}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_mode, amp_dtype = _resolve_amp(args.amp, device)

    blocks = tuple(b.strip() for b in args.blocks.split(",") if b.strip())
    cfg = G2PConfig(
        channels=args.channels,
        heads=args.heads,
        feedforward=args.feedforward,
        blocks=blocks,
        upsample=args.upsample,
        dropout=args.dropout,
    )
    model = FrenchG2P(cfg).to(device)
    ds = G2PDataset(
        args.train,
        lowercase_prob=args.lowercase_prob,
        strip_cap_accent_prob=args.strip_cap_accent_prob,
        all_caps_prob=args.all_caps_prob,
    )
    if len(ds) == 0:
        raise ValueError(f"training dataset {args.train} is empty")
    val_ds = G2PDataset(args.val, lowercase_prob=0.0) if args.val else None

    batch_size = min(args.batch_size, len(ds))
    batch_sampler = LengthBucketBatchSampler(ds.lengths, batch_size=batch_size, seed=args.seed)
    loader = DataLoader(
        ds,
        batch_sampler=batch_sampler,
        num_workers=args.num_workers,
        collate_fn=collate_g2p,
        pin_memory=(device.type == "cuda"),
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_mode == "fp16"))
    args.output.mkdir(parents=True, exist_ok=True)

    step = 0
    best_score = float("inf")  # lower val PER is better (or -e01 acc if no val)
    if args.init_from and args.resume:
        raise ValueError("Use either --init-from (fresh fine-tune) or --resume, not both")
    if args.init_from:
        ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        print(f"Initialized weights from {args.init_from} (fresh step=0, best_score=inf)", flush=True)
    elif args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        if "optimizer" in ckpt:
            opt.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scaler") is not None and amp_mode == "fp16":
            scaler.load_state_dict(ckpt["scaler"])
        step = int(ckpt.get("step", 0))
        best_score = float("inf") if args.reset_best else float(ckpt.get("best_score", best_score))
        print(f"Resumed from {args.resume} at step={step}, best_score={best_score:.4f}", flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Training FrenchG2P: params={n_params:,} blocks={blocks} device={device} amp={amp_mode} "
        f"train_rows={len(ds):,} val_rows={len(val_ds) if val_ds else 0:,} batch={batch_size} steps={args.steps}",
        flush=True,
    )

    t0 = time.time()
    data_iter = iter(loader)
    while step < args.steps:
        try:
            char_ids, char_lens, targets, tgt_lens = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            char_ids, char_lens, targets, tgt_lens = next(data_iter)

        step += 1
        warmup = max(1, args.steps // 20)
        lr_scale = step / warmup if step < warmup else 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup)))
        for pg in opt.param_groups:
            pg["lr"] = args.lr * max(lr_scale, 0.02)

        char_ids, char_lens = char_ids.to(device, non_blocking=True), char_lens.to(device, non_blocking=True)
        targets, tgt_lens = targets.to(device, non_blocking=True), tgt_lens.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
            loss = model.loss(char_ids, char_lens, targets, tgt_lens)
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if step % args.log_every == 0:
            elapsed = time.time() - t0
            print(
                f"step={step:6d}/{args.steps} loss={loss.item():.4f} "
                f"lr={opt.param_groups[0]['lr']:.2e} elapsed={elapsed:.0f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            val_res = evaluate_val(model, val_ds, batch_size=max(batch_size, 128), max_rows=args.val_max_rows) if val_ds else None
            e01_res = evaluate_e01(model, args.benchmark) if args.benchmark else None
            if val_res is not None:
                print(
                    f"[VAL @ {step}] loss={val_res['loss']:.4f} PER={val_res['per']:.3f}% "
                    f"TER={val_res['ter']:.3f}% stress={val_res['stress_acc']:.2f}% "
                    f"v_stress={val_res['vowel_stress_acc']:.2f}% "
                    f"spF1={val_res['sp_f1']:.2f}% punct={val_res['punct_exact']:.2f}% "
                    f"exact_full={val_res['exact_full']:.2f}%",
                    flush=True,
                )
            if e01_res is not None:
                print(f"[E01 @ {step}] exact={e01_res['exact']}/{e01_res['total']} ({e01_res['acc']}%) PER={e01_res['per']}%", flush=True)

            # Model selection uses held-out VAL split when provided (never E01).
            # For --rhythmic-stress, jointly reward phone/boundary TER AND vowel stress accuracy
            # (0.05 weight balances ~0.05% TER scale against ~1.0% rhythmic stress error scale).
            if val_res is not None:
                if getattr(args, "rhythmic_stress", False):
                    score = val_res["ter"] + 0.05 * (100.0 - val_res["vowel_stress_acc"]) - 1e-4 * val_res["exact_full"]
                else:
                    score = val_res["per"] - 1e-4 * val_res["exact_full"]
            elif e01_res is not None:
                score = e01_res["per"] - 1e-3 * e01_res["acc"]
            else:
                score = float(loss.item())

            if score < best_score:
                best_score = score
                torch.save(
                    {
                        "config": cfg.to_dict(),
                        "micro_tn_version": MICRO_TN_VERSION,
                        "rhythmic_stress": bool(getattr(args, "rhythmic_stress", False)),
                        "state_dict": model.state_dict(),
                        "step": step,
                        "best_score": best_score,
                        "val": val_res,
                        "e01": e01_res,
                    },
                    args.output / "g2p_best.pt",
                )
            torch.save(
                {
                    "config": cfg.to_dict(),
                    "micro_tn_version": MICRO_TN_VERSION,
                    "rhythmic_stress": bool(getattr(args, "rhythmic_stress", False)),
                    "state_dict": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                    "step": step,
                    "best_score": best_score,
                },
                args.output / "g2p_last.pt",
            )
            model.train()


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check-teacher")
    c.add_argument("--use-spacy-pos", action="store_true")
    c.add_argument("--rhythmic-stress", action="store_true", help="Enable calibrated rhythmic-group stress downgrades (1->2 on tight internal words)")
    c.add_argument("--spacy-model", default="fr_core_news_md")
    c.add_argument("--v4-cache-dir", type=Path, default=None)
    c.add_argument("--json-out", type=Path, default=None)

    b = sub.add_parser("build-data")
    b.add_argument("--texts", type=Path, required=True)
    b.add_argument("--output", type=Path, required=True)
    b.add_argument("--val-texts", type=Path, default=None, help="Dedicated natural held-out texts file for val split")
    b.add_argument("--val-output", type=Path, default=None)
    b.add_argument("--val-count", type=int, default=0)
    b.add_argument("--use-spacy-pos", action="store_true")
    b.add_argument("--rhythmic-stress", action="store_true", help="Enable calibrated rhythmic-group stress downgrades (1->2 on tight internal words)")
    b.add_argument("--spacy-model", default="fr_core_news_md")
    b.add_argument("--limit", type=int, default=0)
    b.add_argument("--upsample", type=int, default=3)
    b.add_argument("--max-chars", type=int, default=480)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--exclude", type=Path, nargs="*", default=[])
    b.add_argument("--workers", type=int, default=0, help="Worker processes for eSpeak distillation (0=auto up to 4)")
    b.add_argument("--v4-cache-dir", type=Path, default=None)
    b.add_argument("--json-out", type=Path, default=None)

    t = sub.add_parser("train")
    t.add_argument("--train", type=Path, required=True)
    t.add_argument("--val", type=Path, default=None, help="Held-out corpus dev JSONL for model selection")
    t.add_argument("--val-max-rows", type=int, default=2000)
    t.add_argument("--output", type=Path, required=True, help="Output directory for g2p_best.pt & g2p_last.pt")
    t.add_argument("--benchmark", type=Path, default=Path("tests/french_phoneme_benchmark.json"))
    t.add_argument("--steps", type=int, default=60000)
    t.add_argument("--batch-size", type=int, default=256)
    t.add_argument("--lr", type=float, default=1.0e-3)
    t.add_argument("--weight-decay", type=float, default=1e-2)
    t.add_argument("--channels", type=int, default=160)
    t.add_argument("--heads", type=int, default=4)
    t.add_argument("--feedforward", type=int, default=448)
    t.add_argument("--blocks", default="convnext:1,attn,convnext:2,attn")
    t.add_argument("--upsample", type=int, default=3)
    t.add_argument("--dropout", type=float, default=0.05)
    t.add_argument("--lowercase-prob", type=float, default=0.07)
    t.add_argument("--strip-cap-accent-prob", type=float, default=0.08, help="Probability of stripping accents on uppercase letters (État -> Etat)")
    t.add_argument("--all-caps-prob", type=float, default=0.02, help="Probability of uppercasing prose (half accented, half unaccented) for ALL-CAPS robustness")
    t.add_argument("--amp", choices=("auto", "none", "fp16", "bf16"), default="auto")
    t.add_argument("--device", default="")
    t.add_argument("--num-workers", type=int, default=2)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--init-from", type=Path, default=None, help="Initialize weights for a fresh fine-tune (step=0, best_score=inf)")
    t.add_argument("--resume", type=Path, default=None)
    t.add_argument("--reset-best", action="store_true", help="With --resume, reset best_score=inf so a new val split can save g2p_best.pt")
    t.add_argument("--log-every", type=int, default=200)
    t.add_argument("--eval-every", type=int, default=2000)
    t.add_argument("--rhythmic-stress", action="store_true", help="Record rhythmic_stress=True metadata in saved checkpoints")

    e = sub.add_parser("eval")
    e.add_argument("--checkpoint", type=Path, required=True)
    e.add_argument("--benchmark", type=Path, default=Path("tests/french_phoneme_benchmark.json"))
    e.add_argument("--val", type=Path, default=None)
    e.add_argument("--device", default="")
    e.add_argument("--json-out", type=Path, default=None)

    args = p.parse_args()
    if args.cmd == "check-teacher":
        report = check_teacher(
            args.use_spacy_pos,
            args.spacy_model,
            v4_cache_dir=args.v4_cache_dir,
            rhythmic_stress=args.rhythmic_stress,
        )
        payload = json.dumps(report, indent=2, ensure_ascii=False)
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(payload, encoding="utf-8")
        print(payload)
    elif args.cmd == "build-data":
        build_dataset(
            args.texts,
            args.output,
            use_spacy_pos=args.use_spacy_pos,
            spacy_model=args.spacy_model,
            limit=args.limit,
            upsample=args.upsample,
            max_chars=args.max_chars,
            val_texts=args.val_texts,
            val_output=args.val_output,
            val_count=args.val_count,
            seed=args.seed,
            exclude_files=args.exclude,
            workers=args.workers,
            json_out=args.json_out,
            v4_cache_dir=args.v4_cache_dir,
            rhythmic_stress=args.rhythmic_stress,
        )
    elif args.cmd == "train":
        train(args)
    else:
        dev = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
        model = load_g2p_checkpoint(args.checkpoint, device=dev)
        report = {}
        if args.benchmark and args.benchmark.exists():
            report["e01"] = evaluate_e01(model, args.benchmark)
        if args.val and args.val.exists():
            report["val"] = evaluate_val(model, G2PDataset(args.val, lowercase_prob=0.0))
        payload = json.dumps(report, indent=2, ensure_ascii=False)
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(payload, encoding="utf-8")
        print(payload)


if __name__ == "__main__":
    main()
