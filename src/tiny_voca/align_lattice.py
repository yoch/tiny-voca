"""Restricted pronunciation-lattice CTC decoder and unexplained-divergence QC (v1.1).

Annotation time only. Never imported by ``tiny_voca.infer`` or runtime G2P.

Design principles (Claude Opus + Codex consensus, hardened against Codex P1/P2 audit):
  1. Prescriptive inference G2P (FrenchG2P v5.4, DEFAULT=FORBID) stays untouched.
  2. Training alignment labels MUST reflect what the source recording actually pronounced.
  3. Variants are complete, mutually exclusive whole-word realizations validated against
     the model symbol inventory at import time (zero runtime KeyError, zero denasalization
     corruption like ``mwajɛn -> mwajɛ``).
  4. Every variant (including baseline ``g2p``) carries explicit ``has_liaison`` metadata.
     Presence vs absence is decided on pooled voicing emissions; within-group lexical
     voicing contrasts (``tus`` vs ``tuz``, ``nœf`` vs ``nœv``) are resolved on raw
     unpooled emissions.
  5. Three-way fail-closed outcome per contested site: accept winner when margin >= tau
     and posterior >= min_insert_prob; reject as ``liaison_ambiguous`` when below tau;
     or reject as ``missing_obligatory_liaison`` when an obligatory liaison lacks support
     (regardless of what G2P originally emitted).
  6. A generic 1-pass Forward-Backward CTC detector scans EVERY clip (including leading
     k=0, trailing k=L, and arbitrary-length >=1-frame consonant runs) for unexplained
     consonants, G2P glitches, unsupported obstruents/nasals, and consecutive consonant
     hits inside pause/BOS/EOS spans. Schwa (/ə/) is ignored in v1.1.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import re
import unicodedata
import numpy as np

from .text import PHONE_SET, SP, SYMBOL_TO_ID, UNK, VOWEL_SET, Phonemized

LATTICE_RULES_VERSION = "v1.2-lattice-3"

VOWEL_OR_GLIDE = (VOWEL_SET | frozenset(("j", "w", "ɥ"))) & frozenset(SYMBOL_TO_ID)
_NASAL_VOWELS = frozenset(("ɑ̃", "ɛ̃", "ɔ̃", "œ̃"))
_STOP_PHONES = frozenset(("p", "t", "k", "b", "d", "ɡ", "tʃ", "dʒ"))
_TRUE_OBSTRUENTS_AND_NASALS = frozenset(("p", "t", "k", "b", "d", "ɡ", "f", "v", "s", "z", "ʃ", "ʒ", "m", "n", "ɲ"))
_ORTH_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿŒœ]+(?:['’-][A-Za-zÀ-ÖØ-öø-ÿŒœ]+)*")

# Canonical consonant pooling classes: acoustic PRESENCE ignores voicing confusions
# (t<->d, s<->z, p<->b, k<->ɡ, f<->v, ʃ<->ʒ) so clean clips are never false-rejected.
CANONICAL_CONSONANT_CLASSES: dict[str, tuple[str, ...]] = {
    "T": ("t", "d"),
    "S": ("s", "z"),
    "P": ("p", "b"),
    "K": ("k", "ɡ"),
    "F": ("f", "v"),
    "SH": ("ʃ", "ʒ"),
    "N": ("n", "ɲ", "ŋ"),
    "M": ("m",),
    "R": ("ʁ",),
    "L": ("l",),
}
PHONE_TO_CLASS: dict[str, str] = {
    ph: cls for cls, members in CANONICAL_CONSONANT_CLASSES.items() for ph in members
}

# Calibrated per-consonant margin thresholds (nats) from Step 0 real-corpus ROC:
DEFAULT_TAU_BY_CONSONANT: dict[str, float] = {
    "z": 3.0,
    "t": 3.0,
    "n": 3.5,
    "p": 3.0,
    "ʁ": 4.0,
    "k": 3.5,
    "ɡ": 3.5,
    "s": 3.0,
    "v": 3.0,
    "f": 3.0,
}

# Default detector & lattice thresholds (all hashed into rules_fingerprint()).
DEFAULT_TAU_FALLBACK = 3.5
DEFAULT_TAU_ABSENT = 2.0
DEFAULT_MIN_INSERT_PROB = 0.25
DEFAULT_TAU_VOICING = 2.0
DEFAULT_TAU_INSERT_HIGH = 6.5
DEFAULT_TAU_INSERT_BOUNDARY = 4.0
DEFAULT_MIN_PEAK_PROB_HIGH = 0.55
DEFAULT_MIN_PEAK_PROB_BOUNDARY = 0.40
DEFAULT_TAU_DELETE_OBSTRUENT = 6.5
DEFAULT_MAX_OBSTRUENT_PROB = 0.005
DEFAULT_MIN_SPEECH_IN_PAUSE_PROB = 0.70
DEFAULT_MIN_SPEECH_IN_PAUSE_FRAMES = 2

# Obligatory French liaison triggers mapped to their REQUIRED liaison consonant.
# Ensures e.g. "six amis" pronounced /sis ami/ (coda /s/, not liaison /z/) is NOT
# accepted as a valid obligatory liaison.
OBLIGATORY_LIAISON_CONSONANT: dict[str, str] = {
    "les": "z", "des": "z", "ces": "z", "mes": "z", "tes": "z", "ses": "z",
    "nos": "z", "vos": "z", "leurs": "z", "aux": "z", "nous": "z", "vous": "z",
    "ils": "z", "elles": "z", "dans": "z", "chez": "z", "sans": "z", "sous": "z",
    "deux": "z", "trois": "z", "six": "z", "dix": "z", "très": "z",
    "quelques": "z", "plusieurs": "z",
    "un": "n", "aucun": "n", "mon": "n", "ton": "n", "son": "n", "en": "n", "on": "n", "bon": "n",
    "quand": "t", "petit": "t", "grand": "t", "tout": "t",
}
OBLIGATORY_LIAISON_WORDS = frozenset(OBLIGATORY_LIAISON_CONSONANT)

# Vowel-initial French month names where "six"/"dix" preserve /s/ ("le six avril" -> /sis avʁil/).
_VOWEL_MONTHS_FR = frozenset({"avril", "août", "octobre"})

# Vowel-initial prepositions/conjunctions after which numerals ("deux", "trois", "six", "dix",
# and hyphenated compounds like "vingt-six à", "quatre-vingt-dix en") stand standalone/pronominally
# and NEVER have obligatory liaison (e.g. "14/07/2026 à 18h25", "19,90 € en seconde classe").
_NON_OBLIG_RIGHT_NUM = frozenset({"à", "en", "au", "aux", "avec", "entre", "avant", "après", "et", "ou"})

# Coordinating conjunctions that block obligatory liaison / absent->present insertions,
# while STILL allowing lexical coda voicing checks (e.g. "plus ou moins" /plys/ vs /plyz/).
_COORD_RIGHT = frozenset({"ou", "et"})

# Explicit h-aspiré and disjunctive right words/stems where French liaison is strictly
# FORBIDDEN (e.g. "les héros", "six héros", "son hobby", "un haut-lieu", "des hurlements",
# "les oueds", "les onze"). Lookup also strips hyphen suffixes ("haut-lieu" -> "haut") and
# regular plural -s/-x ("hurlements" -> "hurlement", "hobbies" -> "hobby"), and
# _classify_right_disjunction() additionally treats y+vowel (except "yeux") and w- loanwords
# as disjunctive. NEVER guessed from G2P omission!
_FORBIDDEN_LIAISON_RIGHT = frozenset({
    "onze", "onzième", "huit", "huitième", "huitaine", "oued", "oui", "ouistiti",
    "hache", "hacher", "haché", "hachis", "hachure", "hacker", "haddock", "hafside",
    "haie", "haillon", "haine", "haineux", "haineuse", "haïku", "haleter", "hall", "halle",
    "halte", "hamac", "hamburger", "hameau", "hammam", "hamoun", "hamster", "hanche",
    "handball", "handicap", "handicapé", "handicapée", "hangar", "hansel", "hanter",
    "hanwha", "harangue", "harasser", "harceler", "harcèlement", "hardi", "hardie",
    "harem", "hareng", "hargneux", "haricot", "harnais", "harpe", "harpon", "harponneur",
    "hasard", "hashtag", "hâte", "hâter", "hâtif", "hâtive", "hausse", "hausser",
    "haut", "haute", "hautbois", "hauteur", "havre", "hayon", "heaume", "hein", "héler",
    "henné", "hennir", "héraut", "hérisson", "hérisser", "hérissé", "hernie", "héron",
    "héros", "hêtre", "heurter", "hibou", "hideux", "hiérarchie", "hiérarchique", "hip",
    "hisser", "hobbes", "hobby", "hobbies", "hockey", "hollande", "hollandais",
    "hollandaise", "homard", "hongrie", "hongrois", "hongroise", "honte", "honteux",
    "honteuse", "hoodie", "hoquet", "horde", "hors", "hot", "hotte", "houblon", "houille",
    "houle", "houmous", "hourra", "hourrah", "hourrite", "housse", "houx", "hublot",
    "huche", "huer", "huée", "huguenot", "humer", "huppe", "hure", "hurler", "hurlement",
    "huron", "hurricane", "huskie", "husky", "huskies", "hussard", "hutte", "hutu",
    "hyène", "hype",
})
_Y_VOWEL_ALLOW_LIAISON = frozenset({"yeux"})
DISJUNCTIVE_RIGHT_WORDS = _COORD_RIGHT | _FORBIDDEN_LIAISON_RIGHT

# Exact whole-word atomic nasal/oral pairs for n-liaison words.
# French determiners/pronouns (un, mon, ton, son, on, en, bien, rien) NEVER denasalize
# to oral vowel + n; only prenominal adjectives (bon, moyen, ancien, certain, plein,
# prochain, divin, vain, sain) have oral+n vs nasal pairs.
ATOMIC_N_LIAISON_PAIRS: dict[str, tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]] = {
    # word: (absent_phones, (present_phones_1, ...))
    "bon": (("b", "ɔ̃"), (("b", "ɔ", "n"), ("b", "ɔ̃", "n"))),
    "moyen": (("m", "w", "a", "j", "ɛ̃"), (("m", "w", "a", "j", "ɛ", "n"), ("m", "w", "a", "j", "ɛ̃", "n"))),
    "ancien": (("ɑ̃", "s", "j", "ɛ̃"), (("ɑ̃", "s", "j", "ɛ", "n"), ("ɑ̃", "s", "j", "ɛ̃", "n"))),
    "certain": (("s", "ɛ", "ʁ", "t", "ɛ̃"), (("s", "ɛ", "ʁ", "t", "ɛ", "n"), ("s", "ɛ", "ʁ", "t", "ɛ̃", "n"))),
    "plein": (("p", "l", "ɛ̃"), (("p", "l", "ɛ", "n"), ("p", "l", "ɛ̃", "n"))),
    "prochain": (("p", "ʁ", "ɔ", "ʃ", "ɛ̃"), (("p", "ʁ", "ɔ", "ʃ", "ɛ", "n"), ("p", "ʁ", "ɔ", "ʃ", "ɛ̃", "n"))),
    "divin": (("d", "i", "v", "ɛ̃"), (("d", "i", "v", "i", "n"),)),
    "vain": (("v", "ɛ̃"), (("v", "ɛ", "n"),)),
    "sain": (("s", "ɛ̃"), (("s", "ɛ", "n"),)),
    "aucun": (("o", "k", "œ̃"), (("o", "k", "œ̃", "n"), ("o", "k", "œ", "n"))),
    "un": (("œ̃",), (("œ̃", "n"),)),
    "mon": (("m", "ɔ̃"), (("m", "ɔ̃", "n"),)),
    "ton": (("t", "ɔ̃"), (("t", "ɔ̃", "n"),)),
    "son": (("s", "ɔ̃"), (("s", "ɔ̃", "n"),)),
    "on": (("ɔ̃",), (("ɔ̃", "n"),)),
    "en": (("ɑ̃",), (("ɑ̃", "n"),)),
    "bien": (("b", "j", "ɛ̃"), (("b", "j", "ɛ̃", "n"),)),
    "rien": (("ʁ", "j", "ɛ̃"), (("ʁ", "j", "ɛ̃", "n"),)),
    "non": (("n", "ɔ̃"), (("n", "ɔ̃", "n"),)),
    "commun": (("k", "ɔ", "m", "œ̃"), (("k", "ɔ", "m", "œ̃", "n"), ("k", "ɔ", "m", "œ", "n"))),
}

# Explicit variable-coda / liaison lexemes (all phones canonicalized to SYMBOL_TO_ID!).
# Note: French inventory maps /ɥ/ -> /y/ (see text.py), so "huit" uses ("y", "i").
EXPLICIT_LEXICAL_VARIANTS: dict[str, tuple[tuple[str, ...], ...]] = {
    "tous": (("t", "u"), ("t", "u", "s"), ("t", "u", "z")),
    "plus": (("p", "l", "y"), ("p", "l", "y", "s"), ("p", "l", "y", "z")),
    "six": (("s", "i"), ("s", "i", "s"), ("s", "i", "z")),
    "dix": (("d", "i"), ("d", "i", "s"), ("d", "i", "z")),
    "huit": (("y", "i"), ("y", "i", "t")),
    "neuf": (("n", "œ", "f"), ("n", "œ", "v")),
    "fait": (("f", "ɛ"), ("f", "ɛ", "t")),
    "vingt": (("v", "ɛ̃"), ("v", "ɛ̃", "t")),
    "premier": (("p", "ʁ", "ə", "m", "j", "e"), ("p", "ʁ", "ə", "m", "j", "ɛ", "ʁ"), ("p", "ʁ", "ə", "m", "j", "e", "ʁ")),
    "dernier": (("d", "ɛ", "ʁ", "n", "j", "e"), ("d", "ɛ", "ʁ", "n", "j", "ɛ", "ʁ"), ("d", "ɛ", "ʁ", "n", "j", "e", "ʁ")),
    "léger": (("l", "e", "ʒ", "e"), ("l", "e", "ʒ", "ɛ", "ʁ"), ("l", "e", "ʒ", "e", "ʁ")),
    "entier": (("ɑ̃", "t", "j", "e"), ("ɑ̃", "t", "j", "ɛ", "ʁ"), ("ɑ̃", "t", "j", "e", "ʁ")),
    "sang": (("s", "ɑ̃"), ("s", "ɑ̃", "k")),
    "long": (("l", "ɔ̃"), ("l", "ɔ̃", "ɡ"), ("l", "ɔ̃", "k")),
    "rang": (("ʁ", "ɑ̃"), ("ʁ", "ɑ̃", "k")),
}

# Closed lexical coda variants allowed BEFORE consonants (non-obligatory, requires full tau
# + posterior to depart from G2P). Covers e.g. "sur les six qui", "28,6 km", "plateaux distincts".
PRE_CONSONANT_CODA_VARIANTS: dict[str, tuple[tuple[str, ...], ...]] = {
    "six": (("s", "i"), ("s", "i", "s")),
    "dix": (("d", "i"), ("d", "i", "s")),
    "plus": (("p", "l", "y"), ("p", "l", "y", "s")),
    "tous": (("t", "u"), ("t", "u", "s")),
    "distinct": (("d", "i", "s", "t", "ɛ̃"), ("d", "i", "s", "t", "ɛ̃", "k"), ("d", "i", "s", "t", "ɛ̃", "k", "t")),
    "distincts": (("d", "i", "s", "t", "ɛ̃"), ("d", "i", "s", "t", "ɛ̃", "k"), ("d", "i", "s", "t", "ɛ̃", "k", "t")),
}

# Exact multi-word phrases that FrenchG2P may fuse into a single phone-word (many-to-one mapping).
_PHRASE_MERGES: dict[tuple[str, ...], str] = {
    ("tout", "le", "monde"): "tout-le-monde",
}

# Prepositions/determiners before which "nous"/"vous"/"leurs"/"deux"/"trois"/"six"/"dix" act as
# non-obligatory pronominal forms (e.g. "chacun de nous a", "comme nous à", "les leurs ont",
# "tous les trois ont", "toutes les deux ont").
_PRONOMINAL_PREV_NOUS_VOUS = frozenset({
    "de", "comme", "chez", "pour", "avec", "sans", "entre", "vers",
    "devant", "après", "avant", "contre", "sur", "sous", "par",
})
_PRONOMINAL_PREV_LEURS = frozenset({"les", "des", "aux"})
_PRONOMINAL_PREV_NUM = frozenset({"les", "tous", "toutes", "ces", "mes", "tes", "ses", "nos", "vos", "leurs"})

NEVER_LIAISON_WORDS = frozenset({"et"})


def _validate_rule_inventories() -> None:
    """Assert at import time that every hardcoded rule phone exists in SYMBOL_TO_ID."""
    for w, (abs_ph, pres_list) in ATOMIC_N_LIAISON_PAIRS.items():
        for seq in (abs_ph, *pres_list):
            for p in seq:
                if p not in SYMBOL_TO_ID:
                    raise ValueError(f"ATOMIC_N_LIAISON_PAIRS[{w!r}] contains unsupported phone {p!r}")
    for w, seqs in (*EXPLICIT_LEXICAL_VARIANTS.items(), *PRE_CONSONANT_CODA_VARIANTS.items()):
        for seq in seqs:
            for p in seq:
                if p not in SYMBOL_TO_ID:
                    raise ValueError(f"EXPLICIT/PRE_CONSONANT[{w!r}] contains unsupported phone {p!r}")


_validate_rule_inventories()


def rules_fingerprint() -> str:
    payload = {
        "version": LATTICE_RULES_VERSION,
        "pools": CANONICAL_CONSONANT_CLASSES,
        "tau": DEFAULT_TAU_BY_CONSONANT,
        "thresholds": {
            "tau_fallback": DEFAULT_TAU_FALLBACK,
            "tau_absent": DEFAULT_TAU_ABSENT,
            "min_insert_prob": DEFAULT_MIN_INSERT_PROB,
            "tau_voicing": DEFAULT_TAU_VOICING,
            "tau_insert_high": DEFAULT_TAU_INSERT_HIGH,
            "tau_insert_boundary": DEFAULT_TAU_INSERT_BOUNDARY,
            "min_peak_prob_high": DEFAULT_MIN_PEAK_PROB_HIGH,
            "min_peak_prob_boundary": DEFAULT_MIN_PEAK_PROB_BOUNDARY,
            "tau_delete_obstruent": DEFAULT_TAU_DELETE_OBSTRUENT,
            "max_obstruent_prob": DEFAULT_MAX_OBSTRUENT_PROB,
            "min_speech_in_pause_prob": DEFAULT_MIN_SPEECH_IN_PAUSE_PROB,
            "min_speech_in_pause_frames": DEFAULT_MIN_SPEECH_IN_PAUSE_FRAMES,
        },
        "obligatory": dict(sorted(OBLIGATORY_LIAISON_CONSONANT.items())),
        "never_liaison": sorted(NEVER_LIAISON_WORDS),
        "vowel_months": sorted(_VOWEL_MONTHS_FR),
        "non_oblig_right_num": sorted(_NON_OBLIG_RIGHT_NUM),
        "coord_right": sorted(_COORD_RIGHT),
        "forbidden_right": sorted(_FORBIDDEN_LIAISON_RIGHT),
        "y_vowel_allow": sorted(_Y_VOWEL_ALLOW_LIAISON),
        "onset_hints": {k: sorted(v) for k, v in sorted(_LETTER_PHONE_HINTS.items())},
        "spelled_onset": {k: sorted(v) for k, v in sorted(_SPELLED_LETTER_ONSET.items())},
        "atomic_n": {k: [list(v[0]), [list(x) for x in v[1]]] for k, v in sorted(ATOMIC_N_LIAISON_PAIRS.items())},
        "explicit": {k: [list(x) for x in v] for k, v in sorted(EXPLICIT_LEXICAL_VARIANTS.items())},
        "pre_consonant": {k: [list(x) for x in v] for k, v in sorted(PRE_CONSONANT_CODA_VARIANTS.items())},
        "phrase_merges": {",".join(k): v for k, v in sorted(_PHRASE_MERGES.items())},
        "pronominal_prev": {
            "nous_vous": sorted(_PRONOMINAL_PREV_NOUS_VOUS),
            "leurs": sorted(_PRONOMINAL_PREV_LEURS),
            "num": sorted(_PRONOMINAL_PREV_NUM),
        },
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class Variant:
    phones: tuple[str, ...]
    stress: tuple[int, ...]
    kind: str  # "g2p" | "liaison_present" | "liaison_absent" | "coda"
    has_liaison: bool = False  # True if this realization ends with the boundary consonant
    consonant: str = ""  # affected consonant for tau lookup


@dataclass(frozen=True)
class Slot:
    word_index: int
    orth: str
    sym_start: int  # [sym_start, sym_end) in original symbols
    sym_end: int
    variants: tuple[Variant, ...]
    g2p_index: int = 0
    is_obligatory: bool = False
    forbids_liaison: bool = False


def _is_single_base_variant(token: str, member_set: set[str]) -> bool:
    """True iff ``token`` is a single base phone from ``member_set`` plus optional length/diacritics."""
    if not token:
        return False
    if token in member_set:
        return True
    base_chars = [ch for ch in token if unicodedata.category(ch)[0] not in ("M", "C") and ch not in ("ː", "ˑ", "ʰ", "ʲ", "ʷ", "̚")]
    return len(base_chars) == 1 and base_chars[0] in member_set


def build_pooled_emissions(log_probs: np.ndarray, recognizer) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return ``(lp_pooled, class_log_probs)`` from one wav2vec2 ``log_probs`` matrix.

    Uses ``np.logaddexp.reduce`` so all-``-inf`` rows stay ``-inf`` (never producing ``NaN``),
    and rejects ``NaN`` or ``+inf`` inputs explicitly.
    """
    arr = np.asarray(log_probs, dtype=np.float64)
    if np.isnan(arr).any() or np.isposinf(arr).any():
        raise ValueError("log_probs contains NaN or +inf")
    lp_pooled = arr.copy()
    vocab = getattr(recognizer, "vocabulary", None)
    class_lp: dict[str, np.ndarray] = {}

    for cls, members in CANONICAL_CONSONANT_CLASSES.items():
        idxs = set()
        for m in members:
            try:
                idxs.add(int(recognizer.label(m)))
            except (KeyError, ValueError):
                pass
        if isinstance(vocab, dict):
            member_set = set(members)
            for tok, tid in vocab.items():
                if _is_single_base_variant(tok, member_set):
                    idxs.add(int(tid))
        if not idxs:
            continue
        idx_list = sorted(idxs)
        sub = arr[:, idx_list]
        pooled = np.logaddexp.reduce(sub, axis=1)
        class_lp[cls] = pooled
        for m in members:
            try:
                lp_pooled[:, int(recognizer.label(m))] = pooled
            except (KeyError, ValueError):
                pass

    return lp_pooled, class_lp


def _transfer_stress(old_phones: tuple[str, ...], old_stress: tuple[int, ...],
                     new_phones: tuple[str, ...]) -> tuple[int, ...]:
    """Map vowel stresses cleanly onto a variant phone-word; consonants ALWAYS get 0."""
    old_vowel_stresses = [st for ph, st in zip(old_phones, old_stress) if ph in VOWEL_SET]
    new_vowel_idxs = [i for i, ph in enumerate(new_phones) if ph in VOWEL_SET]
    out = [0] * len(new_phones)
    if len(old_vowel_stresses) == len(new_vowel_idxs):
        for idx, st in zip(new_vowel_idxs, old_vowel_stresses):
            out[idx] = int(st)
    else:
        for idx, st in zip(reversed(new_vowel_idxs), reversed(old_vowel_stresses)):
            out[idx] = int(st)
    for i, ph in enumerate(new_phones):
        if ph not in VOWEL_SET:
            out[i] = 0
    return tuple(out)


def _extract_phone_words(symbols: tuple[str, ...]) -> list[tuple[int, int]]:
    pwords, start = [], None
    for idx, sym in enumerate(symbols):
        if sym in PHONE_SET or sym == UNK:
            if start is None:
                start = idx
        elif start is not None:
            pwords.append((start, idx))
            start = None
    if start is not None:
        pwords.append((start, len(symbols)))
    return pwords


_LETTER_PHONE_HINTS: dict[str, frozenset[str]] = {
    "a": frozenset(("a", "ɑ̃", "o", "ɔ", "e", "ɛ", "ɛ̃", "œ", "u")),
    "æ": frozenset(("e", "ɛ", "a")),
    "b": frozenset(("b", "p")),
    "c": frozenset(("k", "s", "ʃ", "ɡ", "t", "tʃ")), "ç": frozenset(("s",)),
    "d": frozenset(("d", "t", "dʒ")),
    "e": frozenset(("e", "ɛ", "ə", "ɑ̃", "ɛ̃", "ø", "œ", "o", "ɔ", "a", "y", "i", "j")),
    "f": frozenset(("f", "v")),
    "g": frozenset(("ɡ", "ʒ", "k", "ɲ", "dʒ")),
    "h": VOWEL_OR_GLIDE,
    "i": frozenset(("i", "j", "ɛ̃", "y", "a")),
    "j": frozenset(("ʒ", "j", "d", "dʒ")),
    "k": frozenset(("k", "ɡ")),
    "l": frozenset(("l", "j")),
    "m": frozenset(("m",)),
    "n": frozenset(("n", "ɲ")),
    "o": frozenset(("o", "ɔ", "ɔ̃", "u", "w", "œ", "ø", "y", "a")),
    "œ": frozenset(("œ", "ø", "e", "ɛ")),
    "p": frozenset(("p", "f", "b", "s")),
    "q": frozenset(("k",)),
    "r": frozenset(("ʁ",)),
    "s": frozenset(("s", "z", "ʃ", "ʒ")),
    "t": frozenset(("t", "d", "s", "z", "ʃ", "tʃ")),
    "u": frozenset(("y", "œ̃", "ɛ̃", "u", "w", "o", "ɔ", "ø", "œ", "j")),
    "v": frozenset(("v", "f")),
    "w": frozenset(("w", "v", "u", "ʁ")),
    "x": frozenset(("k", "ɡ", "s", "z", "ʃ", "i")),
    "y": frozenset(("i", "j", "y", "ɛ̃")),
    "z": frozenset(("z", "s", "t")),
}
_ORTH_VOWELS = frozenset("aeiouyàâäéèêëîïôöùûüœæ")
_SPELLED_LETTER_ONSET: dict[str, frozenset[str]] = {
    "a": frozenset(("a",)), "b": frozenset(("b",)), "c": frozenset(("s",)), "d": frozenset(("d",)),
    "e": frozenset(("ø", "ə", "ɛ", "e")), "f": frozenset(("ɛ",)), "g": frozenset(("ʒ",)),
    "h": frozenset(("a",)), "i": frozenset(("i",)), "j": frozenset(("ʒ",)), "k": frozenset(("k",)),
    "l": frozenset(("ɛ",)), "m": frozenset(("ɛ",)), "n": frozenset(("ɛ",)), "o": frozenset(("o",)),
    "p": frozenset(("p",)), "q": frozenset(("k",)), "r": frozenset(("ɛ",)), "s": frozenset(("ɛ",)),
    "t": frozenset(("t",)), "u": frozenset(("y",)), "v": frozenset(("v",)), "w": frozenset(("d",)),
    "x": frozenset(("i",)), "y": frozenset(("i",)), "z": frozenset(("z",)),
}


def _onset_plausible(orth: str, phones: tuple[str, ...]) -> bool:
    """Coarse phonetic-onset check guarding against shifted word-count mappings.

    Accepts original-case tokens so ALL-CAPS spelled acronyms containing vowels
    (e.g. ``RER``, ``RATP``, ``EDF``, ``IBM``) as well as all-consonant acronyms
    (``SSD``, ``SNCF``) match their French letter-name onset without loosening
    normal lowercase words.
    """
    if not orth or not phones:
        return False
    low = orth.lower()
    ch = low[0]
    if ch not in ("ç", "œ", "æ"):
        decomp = unicodedata.normalize("NFKD", ch)
        ch = decomp[0] if decomp else ch
    allowed = _LETTER_PHONE_HINTS.get(ch)
    if allowed is None:
        return True
    if phones[0] in allowed:
        return True
    is_all_caps = len(orth) >= 2 and orth.isupper() and any(c.isalpha() for c in orth)
    no_orth_vowels = not any(c in _ORTH_VOWELS for c in low)
    if ch in _SPELLED_LETTER_ONSET and (is_all_caps or no_orth_vowels):
        return phones[0] in _SPELLED_LETTER_ONSET[ch]
    return False


def _word_decompositions(word: str) -> list[list[str]]:
    """Distinct ordered splits of one orthographic word (raw, hyphen, apostrophe, both)."""
    raw = [word]
    hyph = [p for p in word.split("-") if p]
    apos = [p for p in re.split(r"['’]", word) if p]
    both = [p for part in hyph for p in re.split(r"['’]", part) if p]
    out: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()
    for cand in (raw, hyph, apos, both):
        key = tuple(cand)
        if cand and key not in seen:
            seen.add(key)
            out.append(cand)
    return out


def _map_orth_to_pwords_cased(norm_text: str, symbols: tuple[str, ...],
                              pwords: list[tuple[int, int]]) -> tuple[list[str | None], bool]:
    """Monotonic per-word DP preserving original token case (for acronyms & proper names).

    Also supports curated multi-word G2P fusions in ``_PHRASE_MERGES`` (e.g. ``tout le monde``
    -> ``/tulmɔ̃d/``) while keeping strict zero onset mismatches and failing closed on ties.
    """
    raw_orth = _ORTH_WORD_RE.findall(norm_text or "")
    pword_phones = [symbols[a:b] for a, b in pwords]
    W, P = len(raw_orth), len(pwords)
    if W == 0 or P == 0:
        return [None] * P, (W == 0 and P == 0)

    low_orth = [w.lower() for w in raw_orth]
    # dp[i][j] = (best_len_err, is_tied, prev_i, prev_j, chosen_pieces)
    INF = 10**9
    dp_cost = [[INF] * (P + 1) for _ in range(W + 1)]
    dp_tied = [[False] * (P + 1) for _ in range(W + 1)]
    dp_back: list[list[tuple[int, int, list[str]] | None]] = [[None] * (P + 1) for _ in range(W + 1)]
    dp_cost[0][0] = 0

    for i in range(W):
        decomps = _word_decompositions(raw_orth[i])
        # Check curated many-to-one phrase merges starting at i (e.g. "tout le monde" -> 1 pword)
        phrase_steps: list[tuple[int, list[str]]] = []
        for phrase_key, merged_label in _PHRASE_MERGES.items():
            plen = len(phrase_key)
            if i + plen <= W and tuple(low_orth[i:i + plen]) == phrase_key:
                phrase_steps.append((plen, [merged_label]))

        for j in range(P + 1):
            base_cost = dp_cost[i][j]
            if base_cost >= INF:
                continue
            for pieces in decomps:
                k = len(pieces)
                if j + k > P:
                    continue
                if not all(_onset_plausible(pc, pword_phones[j + off]) for off, pc in enumerate(pieces)):
                    continue
                step_err = sum(
                    abs(len(pword_phones[j + off]) - max(1, round(0.75 * len(re.sub(r"['’-]", "", pc)))))
                    for off, pc in enumerate(pieces)
                )
                cand_cost = base_cost + step_err
                nj = j + k
                if cand_cost < dp_cost[i + 1][nj]:
                    dp_cost[i + 1][nj] = cand_cost
                    dp_tied[i + 1][nj] = dp_tied[i][j]
                    dp_back[i + 1][nj] = (i, j, pieces)
                elif cand_cost == dp_cost[i + 1][nj]:
                    dp_tied[i + 1][nj] = True
            for plen, m_pieces in phrase_steps:
                if j + 1 > P:
                    continue
                if not _onset_plausible(raw_orth[i], pword_phones[j]):
                    continue
                step_err = abs(len(pword_phones[j]) - max(1, round(0.65 * sum(len(x) for x in raw_orth[i:i + plen]))))
                cand_cost = base_cost + step_err
                ni, nj = i + plen, j + 1
                if cand_cost < dp_cost[ni][nj]:
                    dp_cost[ni][nj] = cand_cost
                    dp_tied[ni][nj] = dp_tied[i][j]
                    dp_back[ni][nj] = (i, j, m_pieces)
                elif cand_cost == dp_cost[ni][nj]:
                    dp_tied[ni][nj] = True

    if dp_cost[W][P] >= INF or dp_tied[W][P]:
        return [None] * P, False

    mapped: list[str] = []
    cur_i, cur_j = W, P
    while cur_i > 0:
        prev = dp_back[cur_i][cur_j]
        if prev is None:
            return [None] * P, False
        prev_i, prev_j, pieces = prev
        mapped.extend(reversed(pieces))
        cur_i, cur_j = prev_i, prev_j
    mapped.reverse()
    if len(mapped) != P:
        return [None] * P, False
    return mapped, True


def _map_orth_to_pwords(norm_text: str, symbols: tuple[str, ...],
                        pwords: list[tuple[int, int]]) -> tuple[list[str | None], bool]:
    """Lowercased wrapper around ``_map_orth_to_pwords_cased``."""
    raw_mapped, ok = _map_orth_to_pwords_cased(norm_text, symbols, pwords)
    if not ok:
        return [None] * len(pwords), False
    return [w.lower() if w is not None else None for w in raw_mapped], True


def _strip_elision_prefix(orth: str) -> str:
    m = re.match(r"^(?:[cdjlmnst]|qu|jusqu|lorsqu|puisqu)['’](.+)$", orth)
    return m.group(1) if m else orth


def _classify_right_disjunction(right_orth: str | None, right_raw: str | None = None) -> tuple[bool, bool]:
    """Return ``(is_disjunctive, forbids_liaison)`` purely from explicit French rules/lexicons.

    Handles hyphenated compounds (``haut-lieu`` -> ``haut``), regular plurals (``hurlements``
    -> ``hurlement``, ``hobbies`` -> ``hobby``), ``y+vowel`` semi-vowel onsets (``Yankees``,
    ``yaourt``, ``yacht``, ``yoga``, excluding ``yeux``), ``w-`` loanwords (``wagons``,
    ``weekend``, while ``ouest`` starts with ``o`` and keeps liaison), and consonant-initial
    ALL-CAPS spelled acronyms (``un SMS``, ``un RER``, ``un HLM``, ``un SSD`` -> non-obligatory
    ``(True, False)`` while vowel-initial acronyms like ``un OGM`` stay obligatory).
    NEVER guesses h-aspiré from whether G2P happened to omit a liaison!
    """
    if not right_orth:
        return False, False
    rw = _strip_elision_prefix(right_orth.lower())
    if rw in _COORD_RIGHT:
        return True, False
    head = rw.split("-")[0]
    candidates = {rw, head}
    for cand in (rw, head):
        if len(cand) >= 4 and cand[-1] in ("s", "x"):
            candidates.add(cand[:-1])
        if len(cand) >= 5 and cand.endswith("ies"):
            candidates.add(cand[:-3] + "y")
    if candidates & _FORBIDDEN_LIAISON_RIGHT:
        return True, True
    if head.startswith("y") and len(head) >= 2 and head[1] in _ORTH_VOWELS and head not in _Y_VOWEL_ALLOW_LIAISON:
        return True, True
    if head.startswith("w"):
        return True, True
    # Consonant-initial ALL-CAPS spelled acronyms (SMS, SNCF, RER, HLM, SSD, LLM, RGPD...):
    # French does NOT require liaison ("un SMS" -> /œ̃ ɛsɛmɛs/ is standard!).
    if right_raw and len(right_raw) >= 2 and right_raw.isupper() and right_raw[0].isalpha():
        if right_raw[0].lower() not in _ORTH_VOWELS:
            return True, False
    return False, False


def build_pronunciation_slots(
    phonemized: Phonemized,
    norm_text: str | None,
    isolated_phones_fn=None,
) -> tuple[list[Slot], bool, list[dict]]:
    """Build restricted whole-word pronunciation slots from ``phonemized`` + ``norm_text``."""
    symbols = phonemized.symbols
    stress = phonemized.stress
    pwords = _extract_phone_words(symbols)
    raw_orth_map, mapping_ok = _map_orth_to_pwords_cased(norm_text or "", symbols, pwords)
    orth_map = [w.lower() if w is not None else None for w in raw_orth_map]
    mapping_issues: list[dict] = []

    slots: list[Slot] = []
    for wi, (w_start, w_end) in enumerate(pwords):
        base_phones = symbols[w_start:w_end]
        base_stress = stress[w_start:w_end]
        orth_full = orth_map[wi]
        raw_full = raw_orth_map[wi]

        at_liaison_boundary = (
            w_end + 1 < len(symbols)
            and symbols[w_end] == SP
            and symbols[w_end + 1] in VOWEL_OR_GLIDE
        )

        # Pre-consonant / utterance-final closed variable-coda table (v1.2):
        # e.g. "sur les six qui" (/si/ vs /sis/), "28,6 km", "plateaux distincts".
        if not at_liaison_boundary:
            if orth_full is not None:
                pre_orth = _strip_elision_prefix(orth_full)
                if pre_orth in PRE_CONSONANT_CODA_VARIANTS and base_phones in PRE_CONSONANT_CODA_VARIANTS[pre_orth]:
                    all_seqs = PRE_CONSONANT_CODA_VARIANTS[pre_orth]
                    min_len = min(len(s) for s in all_seqs)
                    cands: list[Variant] = []
                    seen_p: set[tuple[str, ...]] = set()
                    g2p_has = len(base_phones) > min_len
                    g2p_c = base_phones[-1] if g2p_has else all_seqs[-1][-1]
                    cands.append(Variant(base_phones, base_stress, "g2p", g2p_has, g2p_c))
                    seen_p.add(base_phones)
                    for alt_ph in all_seqs:
                        if alt_ph in seen_p:
                            continue
                        seen_p.add(alt_ph)
                        hl = len(alt_ph) > min_len
                        cands.append(Variant(
                            alt_ph, _transfer_stress(base_phones, base_stress, alt_ph),
                            "liaison_present" if hl else "liaison_absent", hl,
                            alt_ph[-1] if hl else g2p_c,
                        ))
                    slots.append(Slot(wi, orth_full, w_start, w_end, tuple(cands), g2p_index=0, is_obligatory=False))
                    continue
            g2p_var = Variant(phones=base_phones, stress=base_stress, kind="g2p", has_liaison=False)
            slots.append(Slot(wi, orth_full or "", w_start, w_end, (g2p_var,), g2p_index=0))
            continue

        if orth_full is None:
            g2p_var = Variant(phones=base_phones, stress=base_stress, kind="g2p", has_liaison=False)
            mapping_issues.append({"word_index": wi, "phones": list(base_phones), "reason": "word_alignment_ambiguous"})
            slots.append(Slot(wi, "", w_start, w_end, (g2p_var,), g2p_index=0))
            continue

        orth = _strip_elision_prefix(orth_full)
        prev_orth = orth_map[wi - 1] if wi > 0 else None
        right_orth = orth_map[wi + 1] if wi + 1 < len(orth_map) else None
        right_raw = raw_orth_map[wi + 1] if wi + 1 < len(raw_orth_map) else None
        is_sentence_start = (wi == 0) or any(sym in (".", "!", "?", "…") for sym in symbols[pwords[wi - 1][1]:w_start])
        # Mid-sentence capitalized proper name or ALL-CAPS token (e.g. "Eidos", "EIDOS", "Niklas",
        # "Bigras", "Bacchus", "Senlis", "Long Island"): NEVER run productive French liaison
        # insertion on proper names (5/5 audited -s names were voiceless /s/, not /z/!).
        raw_stem = _strip_elision_prefix(raw_full) if raw_full else ""
        is_mid_proper_name = (
            not is_sentence_start
            and bool(raw_stem)
            and raw_stem[0].isupper()
        )

        if orth in NEVER_LIAISON_WORDS or len(base_phones) == 0:
            g2p_var = Variant(phones=base_phones, stress=base_stress, kind="g2p", has_liaison=False)
            slots.append(Slot(wi, orth_full, w_start, w_end, (g2p_var,), g2p_index=0))
            continue

        # Compute right-context disjunction, date exemption, pronominal exemption, compound number
        # tail, and obligation BEFORE any lexical lookup!
        right_stem = _strip_elision_prefix(right_orth.lower()) if right_orth else ""
        disj, forbids_l = _classify_right_disjunction(right_orth, right_raw=right_raw)
        # Support compound numbers ("trente-deux euros", "vingt-six ans", "quatre-vingt-un ans")!
        hyph_tail = orth.split("-")[-1] if "-" in orth else ""
        oblig_key = orth
        if orth not in OBLIGATORY_LIAISON_CONSONANT and hyph_tail in ("un", "deux", "trois", "six", "dix"):
            oblig_key = hyph_tail
        is_date_six_dix = (oblig_key in ("six", "dix") and right_stem in _VOWEL_MONTHS_FR)
        is_standalone_num_before_prep = (oblig_key in ("deux", "trois", "six", "dix") and right_stem in _NON_OBLIG_RIGHT_NUM)
        is_pronominal_optional = (
            (orth == "un" and orth_full in ("l'un", "l’un"))
            or (orth == "leurs" and prev_orth in _PRONOMINAL_PREV_LEURS)
            or (orth in ("nous", "vous") and prev_orth in _PRONOMINAL_PREV_NOUS_VOUS)
            or (oblig_key in ("deux", "trois", "six", "dix") and prev_orth in _PRONOMINAL_PREV_NUM)
            or is_standalone_num_before_prep
        )
        req_oblig_c = OBLIGATORY_LIAISON_CONSONANT.get(oblig_key, "")
        is_oblig = bool(req_oblig_c) and not disj and not is_date_six_dix and not is_pronominal_optional and not is_mid_proper_name
        slot_forbids_liaison = forbids_l and (bool(req_oblig_c) or orth in ("huit",))

        # Determine candidate realizations & baseline has_liaison metadata.
        candidates: list[Variant] = []
        seen_phones: set[tuple[str, ...]] = set()
        g2p_has_liaison = False
        g2p_cons = ""

        def _add_var(phones: tuple[str, ...], kind: str, has_l: bool, cons: str) -> None:
            if not phones or phones in seen_phones:
                return
            seen_phones.add(phones)
            st = base_stress if phones == base_phones else _transfer_stress(base_phones, base_stress, phones)
            candidates.append(Variant(phones=phones, stress=st, kind=kind, has_liaison=has_l, consonant=cons))

        # 1. Explicit variable-coda / liaison lexemes (skip mid-sentence capitalized proper names like "Long Island"!)
        if orth in EXPLICIT_LEXICAL_VARIANTS and not is_mid_proper_name:
            all_seqs = EXPLICIT_LEXICAL_VARIANTS[orth]
            min_len = min(len(s) for s in all_seqs)
            g2p_has_liaison = len(base_phones) > min_len
            g2p_cons = base_phones[-1] if g2p_has_liaison else (all_seqs[-1][-1] if len(all_seqs[-1]) > min_len else "")
            _add_var(base_phones, "g2p", g2p_has_liaison, g2p_cons)
            if base_phones in all_seqs:
                for alt_ph in all_seqs:
                    if alt_ph == base_phones:
                        continue
                    has_l = len(alt_ph) > min_len
                    if disj and has_l and not g2p_has_liaison:
                        continue
                    cons = alt_ph[-1] if has_l else g2p_cons
                    kind = "liaison_present" if has_l else "liaison_absent"
                    _add_var(alt_ph, kind, has_l, cons)

        # 1b. Hyphenated compound numerals ending in -six / -dix (e.g. "vingt-six ans",
        # "quatre-vingt-dix euros", "le vingt-six avril"): ALWAYS build the exact same
        # 3-variant set {stem, stem+s, stem+z} at constant stem regardless of whether G2P
        # emitted Ø, /s/, or /z/, preserving G2P as g2p_index=0 and its stress.
        elif "-" in orth and hyph_tail in ("six", "dix") and not is_mid_proper_name and len(base_phones) >= 2:
            stem = base_phones[:-1] if base_phones[-1] in ("s", "z") else base_phones
            all_seqs = (stem, stem + ("s",), stem + ("z",))
            g2p_has_liaison = len(base_phones) > len(stem)
            g2p_cons = base_phones[-1] if g2p_has_liaison else "z"
            _add_var(base_phones, "g2p", g2p_has_liaison, g2p_cons)
            for alt_ph in all_seqs:
                if alt_ph == base_phones:
                    continue
                has_l = len(alt_ph) > len(stem)
                if disj and has_l and not g2p_has_liaison:
                    continue
                cons = alt_ph[-1] if has_l else "z"
                kind = "liaison_present" if has_l else "liaison_absent"
                _add_var(alt_ph, kind, has_l, cons)

        # 2. Exact whole-word atomic n-liaison pairs (bon, moyen, ancien, un, mon, ton, son, on, en, bien, ...)
        elif (orth in ATOMIC_N_LIAISON_PAIRS or hyph_tail == "un") and not is_mid_proper_name:
            n_key = orth if orth in ATOMIC_N_LIAISON_PAIRS else "un"
            abs_ph, pres_list = ATOMIC_N_LIAISON_PAIRS[n_key]
            # Support Parisian œ̃ <-> ɛ̃ merger on un/aucun/commun so e.g. /okɛ̃/ never bypasses obligation!
            abs_variants = [abs_ph]
            pres_variants = list(pres_list)
            if "œ̃" in abs_ph:
                abs_variants.append(tuple("ɛ̃" if x == "œ̃" else x for x in abs_ph))
                for p in pres_list:
                    if "œ̃" in p:
                        pres_variants.append(tuple("ɛ̃" if x == "œ̃" else x for x in p))
                    if "œ" in p:
                        pres_variants.append(tuple("ɛ" if x == "œ" else x for x in p))
            prefix = ()
            matched_abs = abs_ph
            matched_pres = tuple(pres_variants)
            matched = False
            for av in abs_variants:
                if base_phones == av or (len(base_phones) > len(av) and base_phones[-len(av):] == av):
                    prefix = base_phones[:-len(av)]
                    matched_abs = av
                    has_e_merger = ("ɛ̃" in av and "œ̃" in abs_ph)
                    matched_pres = tuple(
                        p for p in pres_variants
                        if (("ɛ̃" in p or "ɛ" in p) if has_e_merger else ("œ̃" in p or "œ" in p or ("œ̃" not in abs_ph)))
                    ) or pres_list
                    matched = True
                    break
            if not matched:
                for pv in pres_variants:
                    if base_phones == pv or (len(base_phones) > len(pv) and base_phones[-len(pv):] == pv):
                        prefix = base_phones[:-len(pv)]
                        has_e_merger = (("ɛ̃" in pv or "ɛ" in pv) and "œ̃" in abs_ph)
                        matched_abs = abs_variants[-1] if (has_e_merger and len(abs_variants) > 1) else abs_ph
                        matched_pres = tuple(
                            p for p in pres_variants
                            if (("ɛ̃" in p or "ɛ" in p) if has_e_merger else ("œ̃" in p or "œ" in p or ("œ̃" not in abs_ph)))
                        ) or pres_list
                        matched = True
                        break
            g2p_has_liaison = (base_phones != prefix + matched_abs) if matched else (base_phones[-1] == "n")
            g2p_cons = "n"
            _add_var(base_phones, "g2p", g2p_has_liaison, g2p_cons)
            if matched:
                if base_phones != prefix + matched_abs:
                    _add_var(prefix + matched_abs, "liaison_absent", False, "n")
                if not disj:
                    for p in matched_pres:
                        full_p = prefix + p
                        if full_p != base_phones:
                            _add_var(full_p, "liaison_present", True, "n")
            else:
                # Fallback for ANY unexpected regional/oral stem (e.g. /okœ/ on "aucun"):
                # ALWAYS offer the opposite presence variant when obligatory or nasal so obligation is NEVER bypassed!
                if base_phones[-1] == "n" and len(base_phones) >= 2:
                    _add_var(base_phones[:-1], "liaison_absent", False, "n")
                elif not disj and (is_oblig or base_phones[-1] in _NASAL_VOWELS):
                    _add_var(base_phones + ("n",), "liaison_present", True, "n")

        # 3. General productive orthographic latent liaison endings.
        else:
            latent_c = None
            allow_productive_insert = True
            if orth.endswith(("s", "x", "z")) and (is_oblig or not orth.endswith("us") or orth in ("nous", "vous", "sous")):
                latent_c = "z"
            elif orth.endswith(("t", "d")):
                latent_c = "t"
            elif orth.endswith("p"):
                latent_c = "p"
            elif orth.endswith("er") and len(orth) >= 4 and base_phones[-1] == "ʁ":
                latent_c = "ʁ"
                allow_productive_insert = False
            elif orth.endswith("n") and base_phones[-1] == "n":
                latent_c = "n"
                allow_productive_insert = False

            if latent_c is None:
                _add_var(base_phones, "g2p", False, "")
            else:
                iso = isolated_phones_fn(orth) if isolated_phones_fn is not None else None
                if isinstance(iso, str):
                    iso = (iso,)
                # Check if G2P already emitted the liaison consonant.
                if base_phones[-1] == latent_c and len(base_phones) >= 2:
                    stem = base_phones[:-1]
                    if (is_oblig or slot_forbids_liaison) and latent_c == req_oblig_c:
                        # Obligatory/forbidden trigger ending in its liaison consonant (e.g. "les amis",
                        # "qu'ils ont", or bogus G2P "les héros" /lez/) is NEVER a lexical coda:
                        # ALWAYS contest against its absent form even if isolated G2P returns None,
                        # vowel varies (/lɛz/), or an elided prefix is attached!
                        g2p_has_liaison = True
                        _add_var(base_phones, "g2p", True, latent_c)
                        absent_ph = stem
                        if latent_c == "n" and iso is not None and len(iso) > 0 and iso[-1] in _NASAL_VOWELS:
                            if len(stem) >= len(iso) and stem[-len(iso):-1] == tuple(iso[:-1]):
                                absent_ph = stem[:-1] + (iso[-1],)
                        _add_var(absent_ph, "liaison_absent", False, latent_c)
                    else:
                        is_lexical = (iso is None) or (len(iso) > 0 and iso[-1] == latent_c)
                        # Support elided prefix on stem (e.g. "qu'ils" -> stem /kil/ ends with iso /il/)
                        stem_matches = False
                        if iso is not None and len(iso) > 0:
                            if stem == tuple(iso) or (orth != orth_full and len(stem) > len(iso) and stem[-len(iso):] == tuple(iso)):
                                stem_matches = True
                            elif (latent_c == "n" and len(stem) >= len(iso)
                                  and stem[-len(iso):-1] == tuple(iso[:-1]) and iso[-1] in _NASAL_VOWELS):
                                stem_matches = True
                        if not is_lexical and stem_matches:
                            g2p_has_liaison = True
                            _add_var(base_phones, "g2p", True, latent_c)
                            absent_ph = (stem[:-1] + (iso[-1],)) if (latent_c == "n" and iso[-1] in _NASAL_VOWELS) else stem
                            _add_var(absent_ph, "liaison_absent", False, latent_c)
                        else:
                            _add_var(base_phones, "g2p", False, "")
                elif (allow_productive_insert and not is_mid_proper_name) or is_oblig:
                    if is_oblig and not disj and base_phones[-1] == "s" and latent_c == "z" and len(base_phones) >= 2:
                        # Compound -six / -dix (e.g. "vingt-six ans", "quatre-vingt-dix euros")
                        # where G2P emitted coda /s/: baseline already has a coda (has_liaison=True),
                        # so Stage 1 tests {s, z} vs absent stem on pooled S and Stage 2 resolves /s/ vs /z/!
                        _add_var(base_phones, "g2p", True, "s")
                        _add_var(base_phones[:-1], "liaison_absent", False, "z")
                        _add_var(base_phones[:-1] + ("z",), "liaison_present", True, "z")
                    else:
                        _add_var(base_phones, "g2p", False, latent_c)
                        if not disj and PHONE_TO_CLASS.get(base_phones[-1]) != PHONE_TO_CLASS.get(latent_c):
                            _add_var(base_phones + (latent_c,), "liaison_present", True, latent_c)
                else:
                    _add_var(base_phones, "g2p", False, "")

        slots.append(Slot(wi, orth_full, w_start, w_end, tuple(candidates), g2p_index=0,
                          is_obligatory=is_oblig, forbids_liaison=slot_forbids_liaison))

    return slots, mapping_ok, mapping_issues


def lattice_viterbi(
    log_probs: np.ndarray,
    slots: list[Slot],
    recognizer,
    forbidden: dict[int, set[int] | int] | None = None,
) -> tuple[float, list[int]]:
    """Exact CTC Viterbi over a slot-level pronunciation DAG.

    ``forbidden`` maps ``slot_idx -> int`` or ``set[int]`` of disallowed variant indices.
    """
    T = log_probs.shape[0]
    blank = int(recognizer.blank)
    forbidden = forbidden or {}

    node_labels: list[int] = []
    node_preds: list[list[int]] = []
    node_slot_var: list[tuple[int, int]] = []
    prev_exits: list[int] = [-1]

    for s_idx, slot in enumerate(slots):
        forb = forbidden.get(s_idx)
        forb_set = {forb} if isinstance(forb, int) else (forb or set())
        cur_exits: list[int] = []
        for v_idx, var in enumerate(slot.variants):
            if v_idx in forb_set:
                continue
            labels = [int(recognizer.label(p)) for p in var.phones]
            if not labels:
                continue
            for j, lbl in enumerate(labels):
                nid = len(node_labels)
                node_labels.append(lbl)
                node_slot_var.append((s_idx, v_idx))
                node_preds.append(list(prev_exits) if j == 0 else [nid - 1])
            cur_exits.append(len(node_labels) - 1)
        if not cur_exits:
            return -math.inf, []
        prev_exits = cur_exits

    N = len(node_labels)
    if N == 0 or T < 1:
        return -math.inf, []

    final_nodes = prev_exits
    n_states = 2 * N + 1
    state_labels = np.full(n_states, blank, dtype=np.int64)
    for i, lbl in enumerate(node_labels):
        state_labels[2 * i + 1] = lbl

    preds_of_state: list[tuple[int, ...]] = [(0,)]
    for i in range(N):
        lbl = node_labels[i]
        p_state = 2 * i + 1
        b_state = 2 * i + 2
        p_preds = [p_state]
        for u in node_preds[i]:
            if u == -1:
                p_preds.append(0)
            else:
                p_preds.append(2 * u + 2)
                if node_labels[u] != lbl:
                    p_preds.append(2 * u + 1)
        preds_of_state.append(tuple(p_preds))
        preds_of_state.append((b_state, p_state))

    max_deg = max(len(p) for p in preds_of_state)
    pred_idx = np.zeros((n_states, max_deg), dtype=np.int64)
    pred_mask = np.zeros((n_states, max_deg), dtype=bool)
    for st, ps in enumerate(preds_of_state):
        pred_idx[st, :len(ps)] = ps
        pred_mask[st, :len(ps)] = True

    score = np.full(n_states, -np.inf, dtype=np.float64)
    score[0] = float(log_probs[0, blank])
    for i in range(N):
        if -1 in node_preds[i]:
            score[2 * i + 1] = float(log_probs[0, node_labels[i]])

    back = np.zeros((T, n_states), dtype=np.int64)
    neg_inf = -np.inf

    for t in range(1, T):
        cand = np.where(pred_mask, score[pred_idx], neg_inf)
        best_col = cand.argmax(axis=1)
        best_prev_score = cand[np.arange(n_states), best_col]
        back[t] = pred_idx[np.arange(n_states), best_col]
        score = best_prev_score + log_probs[t, state_labels]

    final_states = [st for fn in final_nodes for st in (2 * fn + 1, 2 * fn + 2)]
    best_final = max(final_states, key=lambda st: score[st])
    best_score = float(score[best_final])
    if not math.isfinite(best_score):
        return -math.inf, []

    chosen = [-1] * len(slots)
    st = int(best_final)
    for t in range(T - 1, -1, -1):
        if st > 0:
            node_i = (st - 1) // 2
            s_idx, v_idx = node_slot_var[node_i]
            chosen[s_idx] = v_idx
        st = int(back[t, st])

    if any(v < 0 for v in chosen):
        return -math.inf, []
    return best_score, chosen


def resolve_pronunciation_lattice(
    phonemized: Phonemized,
    norm_text: str | None,
    log_probs: np.ndarray,
    recognizer,
    isolated_phones_fn=None,
    tau_by_consonant: dict[str, float] | None = None,
    tau_absent: float = DEFAULT_TAU_ABSENT,
    min_insert_prob: float = DEFAULT_MIN_INSERT_PROB,
    tau_voicing: float = DEFAULT_TAU_VOICING,
) -> tuple[Phonemized, dict]:
    """Run bidirectional whole-word pronunciation-lattice alignment.

    Two-stage decision per contested slot (fixes both same-presence vowel self-competition
    and baseline-/tu/ pooled voicing ties):
      1. Compare winning ``has_liaison`` group vs opposite ``has_liaison`` group on
         pooled emissions (margin >= ``tau(consonant)``, plus posterior >= ``min_insert_prob``
         when inserting a consonant).
      2. If the winning ``has_liaison=True`` group contains >1 distinct final consonants
         (e.g. ``tous``: ``tus`` vs ``tuz``, ``neuf``: ``nœf`` vs ``nœv``), resolve that
         exact consonant contrast on raw unpooled emissions (margin >= ``tau_voicing``).
         Pure vowel-tint variants within the winning group (e.g. ``bɔn`` vs ``bɔ̃n``) pick
         the higher unpooled score without ambiguity rejection.
    """
    tau_map = {**DEFAULT_TAU_BY_CONSONANT, **(tau_by_consonant or {})}
    slots, mapping_ok, mapping_issues = build_pronunciation_slots(
        phonemized, norm_text, isolated_phones_fn=isolated_phones_fn,
    )
    info: dict = {
        "acoustic_edits": [],
        "reject_reasons": [],
        "sites": [],
        "mapping_ok": mapping_ok,
    }
    if mapping_issues:
        info["reject_reasons"].append("word_alignment_ambiguous")
        info["sites"].extend(mapping_issues)
        return phonemized, info

    # Belt-and-suspenders fail-closed guard: NEVER let a single-variant obligatory or
    # forbidden-liaison slot bypass validation silently!
    unverifiable_oblig = [s for s in slots if s.is_obligatory and len(s.variants) <= 1]
    if unverifiable_oblig:
        info["reject_reasons"].append("unverifiable_obligatory_liaison")
        return phonemized, info
    singleton_forbidden = [s for s in slots if s.forbids_liaison and len(s.variants) <= 1 and s.variants[0].has_liaison]
    if singleton_forbidden:
        info["reject_reasons"].append("forbidden_liaison_spoken")
        return phonemized, info

    contested = [i for i, s in enumerate(slots) if len(s.variants) > 1]
    if not contested:
        return phonemized, info

    lp_pool, _ = build_pooled_emissions(log_probs, recognizer)
    lp_raw = np.asarray(log_probs, dtype=np.float64)
    best_score, chosen = lattice_viterbi(lp_pool, slots, recognizer)
    if not math.isfinite(best_score) or not chosen:
        info["reject_reasons"].append("lattice_no_path")
        return phonemized, info

    final_chosen = list(chosen)
    reject_set: set[str] = set()
    edits: list[dict] = []

    for s_idx in contested:
        slot = slots[s_idx]
        win_v = chosen[s_idx]
        winner = slot.variants[win_v]
        g2p_var = slot.variants[slot.g2p_index]

        same_presence = {i for i, v in enumerate(slot.variants) if v.has_liaison == winner.has_liaison}
        opp_presence = {i for i, v in enumerate(slot.variants) if v.has_liaison != winner.has_liaison}

        # Stage 1: presence vs absence margin on pooled emissions (forbid ALL same-presence variants).
        if opp_presence:
            alt_score, _ = lattice_viterbi(lp_pool, slots, recognizer, forbidden={s_idx: same_presence})
            margin = float(best_score - alt_score) if math.isfinite(alt_score) else math.inf
        else:
            margin = math.inf  # All variants share presence (e.g. neuf: nœf vs nœv)

        cons = winner.consonant or (g2p_var.consonant if g2p_var.consonant else (g2p_var.phones[-1] if g2p_var.phones else ""))
        tau_present = float(tau_map.get(cons, DEFAULT_TAU_FALLBACK))
        # Asymmetric fail-closed band: require full tau_present (3.0-4.0 nats) to accept
        # presence (0% FPR) or to reject an obligatory/forbidden liaison, and tau_absent
        # (2.0 nats, ~7.4x odds against presence) to confirm optional absence cleanly.
        tau = tau_present if (winner.has_liaison or slot.is_obligatory or slot.forbids_liaison) else float(tau_absent)

        site_rec = {
            "word_index": slot.word_index,
            "word": slot.orth,
            "variants": [list(v.phones) for v in slot.variants],
            "g2p": list(g2p_var.phones),
            "winner": list(winner.phones),
            "has_liaison": winner.has_liaison,
            "consonant": cons,
            "presence_margin": round(margin, 2) if math.isfinite(margin) else 999.0,
            "margin": round(margin, 2) if math.isfinite(margin) else 999.0,
            "tau": tau,
            "voicing_margin": None,
            "vowel_margin": None,
            "p_insert": None,
            "obligatory": slot.is_obligatory,
            "forbids_liaison": slot.forbids_liaison,
            "outcome": "pending",
            "proposed_edit": None,
            "applied_edit": None,
            "abandoned_due_to_reject": False,
        }

        if margin < tau:
            site_rec["outcome"] = "ambiguous"
            reject_set.add("liaison_ambiguous")
            final_chosen[s_idx] = slot.g2p_index
            info["sites"].append(site_rec)
            continue

        # Check obligatory liaison rule (regardless of what G2P originally emitted!).
        if slot.is_obligatory and not winner.has_liaison:
            site_rec["outcome"] = "missing_obligatory"
            reject_set.add("missing_obligatory_liaison")
            final_chosen[s_idx] = slot.g2p_index
            info["sites"].append(site_rec)
            continue

        # Stage 2: If >1 variants exist inside the winning presence group, resolve on raw unpooled emissions.
        if len(same_presence) > 1:
            group_variants = sorted(same_presence)
            distinct_codas = {slot.variants[i].phones[-1] for i in group_variants}
            # Isolate this slot (fixing all other slots to chosen) to compare variants cleanly on raw emissions.
            single_slots = [
                Slot(sl.word_index, sl.orth, sl.sym_start, sl.sym_end,
                     tuple(sl.variants[i] for i in group_variants) if i == s_idx else (sl.variants[chosen[i]],),
                     g2p_index=0, is_obligatory=sl.is_obligatory)
                for i, sl in enumerate(slots)
            ]
            u_best, u_ch = lattice_viterbi(lp_raw, single_slots, recognizer)
            if not math.isfinite(u_best):
                site_rec["outcome"] = "ambiguous_unpooled"
                reject_set.add("liaison_ambiguous")
                final_chosen[s_idx] = slot.g2p_index
                info["sites"].append(site_rec)
                continue
            local_win = u_ch[s_idx]
            win_v = group_variants[local_win]
            winner = slot.variants[win_v]
            final_chosen[s_idx] = win_v
            site_rec["winner"] = list(winner.phones)
            site_rec["consonant"] = winner.consonant or winner.phones[-1]
            # If the group has distinct consonant codas (e.g. tus vs tuz, nœf vs nœv), require voicing margin!
            if len(distinct_codas) > 1:
                win_coda = winner.phones[-1]
                same_coda_local = {k for k, orig_i in enumerate(group_variants) if slot.variants[orig_i].phones[-1] == win_coda}
                u_alt, _ = lattice_viterbi(lp_raw, single_slots, recognizer, forbidden={s_idx: same_coda_local})
                v_margin = float(u_best - u_alt) if math.isfinite(u_alt) else math.inf
                site_rec["voicing_margin"] = round(v_margin, 2) if math.isfinite(v_margin) else 999.0
                if v_margin < tau_voicing:
                    site_rec["outcome"] = "ambiguous_voicing"
                    reject_set.add("liaison_ambiguous")
                    final_chosen[s_idx] = slot.g2p_index
                    info["sites"].append(site_rec)
                    continue
            elif win_v != slot.g2p_index and slot.g2p_index in same_presence:
                # Pure vowel-tint edit (e.g. premier/dernier ɛʁ -> eʁ): require >= tau_voicing
                # unpooled margin over g2p_var before modifying the vowel (otherwise keep g2p_var!).
                g2p_local = group_variants.index(slot.g2p_index)
                u_g2p, _ = lattice_viterbi(lp_raw, single_slots, recognizer,
                                           forbidden={s_idx: {k for k in range(len(group_variants)) if k != g2p_local}})
                vowel_margin = float(u_best - u_g2p) if math.isfinite(u_g2p) else math.inf
                site_rec["vowel_margin"] = round(vowel_margin, 2) if math.isfinite(vowel_margin) else 999.0
                if vowel_margin < tau_voicing:
                    win_v = slot.g2p_index
                    winner = slot.variants[win_v]
                    final_chosen[s_idx] = win_v
                    site_rec["winner"] = list(winner.phones)

        # Stage 2b: One-sided anti-lexical-coda hijack guard on non-obligatory productive
        # Ø -> z (for -s/-x/-z) and Ø -> t (for -d) insertions not already resolved by a
        # multi-coda Stage 2 voicing check. Blocks bogus voiceless /s/ -> /z/ (e.g. "Eidos arrive",
        # "Johannes est", "Salinas est", "L'épipactis à") and voiced /d/ -> /t/ ("Goddard est")
        # ONLY when raw unpooled emissions favor the opposite lexical coda by >= tau_voicing (2.0 nats).
        # Never touches obligatory liaisons ("les amis", "nous avons") or true French optional liaisons.
        if (
            win_v != slot.g2p_index
            and winner.kind == "liaison_present"
            and not slot.is_obligatory
            and site_rec["voicing_margin"] is None
            and len(winner.phones) >= 2
        ):
            s_orth_low = _strip_elision_prefix(slot.orth.lower())
            opp_coda = None
            if winner.phones[-1] == "z" and s_orth_low.endswith(("s", "x", "z")):
                opp_coda = "s"
            elif winner.phones[-1] == "t" and s_orth_low.endswith("d"):
                opp_coda = "d"
            if opp_coda is not None:
                alt_phones = winner.phones[:-1] + (opp_coda,)
                alt_var = Variant(phones=alt_phones, stress=winner.stress, kind="lexical_alt",
                                  has_liaison=True, consonant=opp_coda)
                cmp_slots = [
                    Slot(sl.word_index, sl.orth, sl.sym_start, sl.sym_end,
                         (winner, alt_var) if i == s_idx else (sl.variants[chosen[i]],),
                         g2p_index=0, is_obligatory=sl.is_obligatory)
                    for i, sl in enumerate(slots)
                ]
                u_lia, _ = lattice_viterbi(lp_raw, cmp_slots, recognizer, forbidden={s_idx: {1}})
                u_alt, _ = lattice_viterbi(lp_raw, cmp_slots, recognizer, forbidden={s_idx: {0}})
                if math.isfinite(u_lia) and math.isfinite(u_alt):
                    vm = float(u_lia - u_alt)
                    site_rec["voicing_margin"] = round(vm, 2)
                    if vm <= -tau_voicing:
                        site_rec["outcome"] = "rejected_opposite_voicing_coda"
                        reject_set.add("lexical_coda_voicing_mismatch")
                        final_chosen[s_idx] = slot.g2p_index
                        info["sites"].append(site_rec)
                        continue

        # Reject a forbidden liaison before h-aspiré / disjunctive noun if audio actually spoke it
        # (e.g. "six héros" with G2P /siz/ AND spoken /siz eʁo/).
        if slot.forbids_liaison and winner.has_liaison:
            site_rec["outcome"] = "forbidden_liaison_spoken"
            reject_set.add("forbidden_liaison_spoken")
            final_chosen[s_idx] = slot.g2p_index
            info["sites"].append(site_rec)
            continue

        # Verify obligatory liaison carries the REQUIRED French liaison consonant
        # (e.g. "six amis" pronounced /sis ami/ with coda /s/ is NOT a valid /z/ liaison!).
        if slot.is_obligatory and winner.has_liaison:
            s_orth = _strip_elision_prefix(slot.orth.lower())
            s_tail = s_orth.split("-")[-1] if "-" in s_orth else ""
            req_c = OBLIGATORY_LIAISON_CONSONANT.get(s_orth) or OBLIGATORY_LIAISON_CONSONANT.get(s_tail, "")
            if req_c and winner.phones and winner.phones[-1] != req_c:
                site_rec["outcome"] = "wrong_obligatory_consonant"
                reject_set.add("missing_obligatory_liaison")
                final_chosen[s_idx] = slot.g2p_index
                info["sites"].append(site_rec)
                continue

        # Symmetric positive posterior guard for EVERY winning liaison-present realization
        # (invariant to whether G2P originally supplied or omitted the liaison consonant!).
        post_ok = True
        if winner.has_liaison:
            from .align import token_spans
            cand_labels: list[int] = []
            target_pos = -1
            for ii, sl in enumerate(slots):
                vv = sl.variants[final_chosen[ii]]
                for pj, ph in enumerate(vv.phones):
                    if ii == s_idx and pj == len(vv.phones) - 1:
                        target_pos = len(cand_labels)
                    cand_labels.append(int(recognizer.label(ph)))
            if target_pos >= 0:
                try:
                    sp_c = token_spans(lp_pool, cand_labels, int(recognizer.blank))
                    a_c, b_c = sp_c[target_pos]
                    p_ins = float(np.exp(lp_pool[a_c:b_c + 1, cand_labels[target_pos]]).mean())
                    site_rec["p_insert"] = round(p_ins, 3)
                    if p_ins < min_insert_prob:
                        post_ok = False
                except ValueError:
                    post_ok = False

        if not post_ok:
            site_rec["outcome"] = "ambiguous_low_posterior"
            reject_set.add("liaison_ambiguous")
            final_chosen[s_idx] = slot.g2p_index
        else:
            site_rec["outcome"] = "accepted"
            if win_v != slot.g2p_index:
                edit_obj = {
                    "word_index": slot.word_index,
                    "word": slot.orth,
                    "g2p": list(g2p_var.phones),
                    "spoken": list(winner.phones),
                    "kind": winner.kind,
                    "consonant": site_rec["consonant"],
                    "margin": site_rec["margin"],
                    "voicing_margin": site_rec["voicing_margin"],
                    "vowel_margin": site_rec["vowel_margin"],
                }
                site_rec["proposed_edit"] = edit_obj
                edits.append(edit_obj)
        info["sites"].append(site_rec)

    info["reject_reasons"] = sorted(reject_set)
    info["acoustic_edits"] = edits

    if reject_set or not edits:
        if reject_set:
            for srec in info["sites"]:
                if isinstance(srec, dict) and srec.get("proposed_edit") is not None:
                    srec["applied_edit"] = None
                    srec["abandoned_due_to_reject"] = True
        return phonemized, info

    new_symbols: list[str] = []
    new_stress: list[int] = []
    cursor = 0
    for s_idx, slot in enumerate(slots):
        if slot.sym_start > cursor:
            new_symbols.extend(phonemized.symbols[cursor:slot.sym_start])
            new_stress.extend(phonemized.stress[cursor:slot.sym_start])
        chosen_var = slot.variants[final_chosen[s_idx]]
        new_symbols.extend(chosen_var.phones)
        new_stress.extend(chosen_var.stress)
        cursor = slot.sym_end
    if cursor < len(phonemized.symbols):
        new_symbols.extend(phonemized.symbols[cursor:])
        new_stress.extend(phonemized.stress[cursor:])

    for s, st in zip(new_symbols, new_stress):
        if st != 0 and s not in VOWEL_SET:
            info["reject_reasons"] = sorted(set(info["reject_reasons"]) | {"invalid_edit_stress"})
            for srec in info["sites"]:
                if isinstance(srec, dict) and srec.get("proposed_edit") is not None:
                    srec["applied_edit"] = None
                    srec["abandoned_due_to_reject"] = True
            return phonemized, info

    for srec in info["sites"]:
        if isinstance(srec, dict) and srec.get("proposed_edit") is not None:
            srec["applied_edit"] = srec["proposed_edit"]
            srec["abandoned_due_to_reject"] = False

    updated = Phonemized(
        tuple(new_symbols),
        tuple(SYMBOL_TO_ID[s] for s in new_symbols),
        tuple(new_stress),
        phonemized.unknown,
    )
    return updated, info


def _ctc_forward_backward_max(log_probs: np.ndarray, labels: list[int], blank: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact max-product (Viterbi) forward ``F`` and backward ``B`` tables for CTC."""
    T, L = log_probs.shape[0], len(labels)
    S = 2 * L + 1
    ext = np.full(S, blank, dtype=np.int64)
    ext[1::2] = labels
    skip = np.zeros(S, dtype=bool)
    skip[3::2] = ext[3::2] != ext[1:-2:2]

    neg_inf = -np.inf
    F = np.full((T, S), neg_inf, dtype=np.float64)
    F[0, 0] = log_probs[0, blank]
    if L >= 1:
        F[0, 1] = log_probs[0, ext[1]]
    for t in range(1, T):
        prev = F[t - 1]
        best = prev.copy()
        one = np.empty(S, dtype=np.float64)
        one[0] = neg_inf
        one[1:] = prev[:-1]
        best = np.maximum(best, one)
        two = np.full(S, neg_inf, dtype=np.float64)
        two[2:] = prev[:-2]
        two[~skip] = neg_inf
        best = np.maximum(best, two)
        F[t] = best + log_probs[t, ext]

    s_star = float(max(F[T - 1, S - 1], F[T - 1, S - 2]))

    B = np.full((T, S), neg_inf, dtype=np.float64)
    B[T - 1, S - 1] = 0.0
    if S >= 2:
        B[T - 1, S - 2] = 0.0
    fwd_skip = np.zeros(S, dtype=bool)
    fwd_skip[1:-2:2] = ext[3::2] != ext[1:-2:2]
    for t in range(T - 2, -1, -1):
        nxt = B[t + 1] + log_probs[t + 1, ext]
        best = nxt.copy()
        one = np.empty(S, dtype=np.float64)
        one[:-1] = nxt[1:]
        one[-1] = neg_inf
        best = np.maximum(best, one)
        two = np.full(S, neg_inf, dtype=np.float64)
        two[:-2] = nxt[2:]
        two[~fwd_skip] = neg_inf
        best = np.maximum(best, two)
        B[t] = best

    return F, B, s_star


def _has_impossible_intra_word_sequence(symbols: tuple[str, ...]) -> list[dict]:
    glitches = []
    for i in range(len(symbols) - 1):
        a, b = symbols[i], symbols[i + 1]
        if a in _NASAL_VOWELS and b == a:
            glitches.append({"pos": i, "pair": f"{a}{b}", "kind": "duplicate_nasal_vowel"})
        elif a == "n" and b == "n" and (i == 0 or symbols[i - 1] not in PHONE_SET):
            glitches.append({"pos": i, "pair": "nn", "kind": "word_initial_double_n"})
    return glitches


def _best_arbitrary_length_insertion(
    enter: np.ndarray,
    exit_after: np.ndarray,
    e_cls: np.ndarray,
    s_star: float,
    allow_start_at_zero: bool,
    allow_end_at_last: bool,
    min_peak_lp: float,
) -> tuple[float, int, float]:
    """Exact O(T) DP for inserting an arbitrary-length (>=1 frame) consonant run of ``e_cls``.

    Tracks both the unconstrained best run AND enforces ``max(e_cls[t1..t2]) >= min_peak_lp``
    directly inside the DP (using a 2-state DP: ``not_yet_peaked`` vs ``peaked``!) so a
    qualifying path can never be shadowed by a higher-scoring sub-peak path.
    """
    T = len(e_cls)
    neg_inf = -math.inf
    # 2-state DP along time:
    #   dp_lo = best score ending at t on c with NO frame >= min_peak_lp yet
    #   dp_hi = best score ending at t on c with AT LEAST ONE frame >= min_peak_lp
    dp_lo = neg_inf
    dp_hi = neg_inf
    peak_hi = neg_inf

    best_gain = neg_inf
    best_t = 0
    best_peak = 0.0

    for t in range(T):
        ec = float(e_cls[t])
        is_peak = ec >= min_peak_lp
        # Entry into c at frame t:
        if t == 0:
            ent = 0.0 if allow_start_at_zero else neg_inf
        else:
            ent = float(enter[t - 1])

        # Transition from either fresh entry or self-loop on c
        prev_lo = ent if ent >= dp_lo else dp_lo
        if is_peak:
            # Either enter/continue from lo -> becomes hi, or continue hi -> stays hi
            cand_from_lo = prev_lo + ec
            cand_from_hi = dp_hi + ec
            if cand_from_hi >= cand_from_lo:
                new_hi = cand_from_hi
                peak_hi = ec if ec > peak_hi else peak_hi
            else:
                new_hi = cand_from_lo
                peak_hi = ec
            new_lo = neg_inf
        else:
            new_lo = prev_lo + ec
            new_hi = dp_hi + ec

        dp_lo, dp_hi = new_lo, new_hi

        if dp_hi > neg_inf:
            if t < T - 1:
                sc = dp_hi + float(exit_after[t + 1]) - s_star
            elif allow_end_at_last:
                sc = dp_hi - s_star
            else:
                sc = neg_inf
            if sc > best_gain:
                best_gain = sc
                best_t = t
                best_peak = math.exp(peak_hi) if peak_hi > -700.0 else 0.0

    return best_gain, best_t, best_peak


def detect_unexplained_divergences(
    symbols: tuple[str, ...],
    log_probs: np.ndarray,
    recognizer,
    spans: list[tuple[int, int]] | None = None,
    durations: np.ndarray | list[int] | None = None,
    hop: int = 256,
    sample_rate: int = 24000,
    tau_insert_high: float = DEFAULT_TAU_INSERT_HIGH,
    tau_insert_boundary: float = DEFAULT_TAU_INSERT_BOUNDARY,
    min_peak_prob_high: float = DEFAULT_MIN_PEAK_PROB_HIGH,
    min_peak_prob_boundary: float = DEFAULT_MIN_PEAK_PROB_BOUNDARY,
    tau_delete_obstruent: float = DEFAULT_TAU_DELETE_OBSTRUENT,
    max_obstruent_prob: float = DEFAULT_MAX_OBSTRUENT_PROB,
    min_speech_in_pause_prob: float = DEFAULT_MIN_SPEECH_IN_PAUSE_PROB,
    min_speech_in_pause_frames: int = DEFAULT_MIN_SPEECH_IN_PAUSE_FRAMES,
) -> dict:
    """Generic 1-pass Forward-Backward CTC acoustic divergence QC gate.

    Covers ALL gaps ``k in 0..L`` (including leading k=0, trailing k=L, and single-phone
    utterances) and arbitrary consonant run lengths ``d >= 1`` via 2-state exact DP.
    Restricts ``unsupported_phone`` strictly to true obstruents/nasals (zero false rejects
    on French vowel/glide/rhotic symbol variation). Uses exact recognizer frame-center
    geometry (``t * 20ms + 12.5ms``) and consecutive hits for ``speech_in_pause``.
    """
    out: dict = {
        "reject_reasons": [],
        "insertions": [],
        "unsupported_phones": [],
        "speech_in_pause": [],
        "text_glitches": [],
    }
    reasons: set[str] = set()

    glitches = _has_impossible_intra_word_sequence(symbols)
    if glitches:
        out["text_glitches"] = glitches
        reasons.add("g2p_impossible_sequence")

    phone_pos = [i for i, s in enumerate(symbols) if s in PHONE_SET or s == UNK]
    phones = [symbols[i] for i in phone_pos]
    L = len(phones)
    T = log_probs.shape[0]
    if L < 1 or T < 2:
        out["reject_reasons"] = sorted(reasons)
        return out

    lp_pool, class_lp = build_pooled_emissions(log_probs, recognizer)
    labels = [int(recognizer.label(p)) for p in phones]
    blank = int(recognizer.blank)

    F, B, s_star = _ctc_forward_backward_max(lp_pool, labels, blank)
    if not math.isfinite(s_star):
        out["reject_reasons"] = sorted(reasons)
        return out

    vv_boundary = set()
    for k in range(1, L):
        left_sym_i, right_sym_i = phone_pos[k - 1], phone_pos[k]
        if right_sym_i > left_sym_i + 1 and SP in symbols[left_sym_i + 1:right_sym_i]:
            if phones[k - 1] in VOWEL_SET and phones[k] in VOWEL_OR_GLIDE:
                vv_boundary.add(k)

    min_lp_high = math.log(max(min_peak_prob_high, 1e-12))
    min_lp_bnd = math.log(max(min_peak_prob_boundary, 1e-12))

    # 1. Exact arbitrary-length insertion scan across ALL gaps k in 0..L (leading, interior, trailing),
    # including distinct same-class repeats separated by a CTC blank (e.g. "t <blank> t a" vs "/t a/").
    for k in range(0, L + 1):
        left_p = phones[k - 1] if k > 0 else None
        right_p = phones[k] if k < L else None
        left_cls = PHONE_TO_CLASS.get(left_p) if left_p else None
        right_cls = PHONE_TO_CLASS.get(right_p) if right_p else None
        is_vv = k in vv_boundary

        if k == 0:
            enter_free = F[:, 0]
            enter_blank = F[:, 0]
            exit_free = np.maximum(lp_pool[:, blank] + B[:, 0], lp_pool[:, labels[0]] + B[:, 1])
            exit_blank = lp_pool[:, blank] + B[:, 0]
            allow_start, allow_end = True, False
        elif k == L:
            enter_free = np.maximum(F[:, 2 * L - 1], F[:, 2 * L])
            enter_blank = F[:, 2 * L]
            exit_free = lp_pool[:, blank] + B[:, 2 * L]
            exit_blank = lp_pool[:, blank] + B[:, 2 * L]
            allow_start, allow_end = False, True
        else:
            enter_free = np.maximum(F[:, 2 * k - 1], F[:, 2 * k])
            enter_blank = F[:, 2 * k]
            exit_free = np.maximum(lp_pool[:, blank] + B[:, 2 * k], lp_pool[:, labels[k]] + B[:, 2 * k + 1])
            exit_blank = lp_pool[:, blank] + B[:, 2 * k]
            allow_start, allow_end = False, False

        for cls, e_cls in class_lp.items():
            if cls == "N" and left_p in _NASAL_VOWELS and right_p in _STOP_PHONES:
                continue

            # Exact CTC repeat-blank transitions: if cls matches left/right neighbor, the
            # inserted consonant MUST be separated from that neighbor by at least one blank!
            enter = enter_blank if cls == left_cls else enter_free
            exit_after = exit_blank if cls == right_cls else exit_free

            # Pick the applicable threshold & peak floor for this (gap, class)
            check_bnd = is_vv and cls != "R"
            req_gain = tau_insert_boundary if check_bnd else tau_insert_high
            req_min_lp = min_lp_bnd if check_bnd else min_lp_high

            # Quick upper-bound pre-filter: if max(e_cls) < req_min_lp, no run can qualify!
            if float(e_cls.max()) < req_min_lp:
                continue

            gain, t_hit, peak_p = _best_arbitrary_length_insertion(
                enter, exit_after, e_cls, s_star, allow_start, allow_end, req_min_lp,
            )
            if gain >= req_gain:
                out["insertions"].append({
                    "gap": k, "left": left_p or "<bos>", "right": right_p or "<eos>", "class": cls,
                    "gain": round(gain, 2), "p": round(peak_p, 3), "frame": t_hit, "vv_boundary": is_vv,
                })
                reasons.add("unexplained_consonant")

    # 2. Local deletion check strictly for true obstruents/nasals with near-zero posterior.
    # Vowels, glides (j/w), liquids (l/ʁ), and schwa (ə) are exempt (wav2vec2 symbol noise).
    # v1.2: Credit unified wav2vec2 affricate tokens ("tʃ", "dʒ") when our 2-token French
    # inventory encodes the exact affricate pair ("t","ʃ") or ("d","ʒ") — rescues ~100 clean
    # clips ("tchèque", "John", "jazz", "adjoint", "match").
    if spans is not None and len(spans) == L:
        from .align import ctc_alignment_score
        vocab = getattr(recognizer, "vocabulary", None) or {}
        lp_raw_arr = np.asarray(log_probs, dtype=np.float64)
        affr_tsh = [int(tid) for tok, tid in vocab.items() if tok.startswith("tʃ")]
        affr_dzh = [int(tid) for tok, tid in vocab.items() if tok.startswith("dʒ")]
        for k, ((a, b), ph) in enumerate(zip(spans, phones)):
            if ph not in _TRUE_OBSTRUENTS_AND_NASALS:
                continue
            p_tok = float(np.exp(lp_pool[a:b + 1, labels[k]]).mean())
            if p_tok < max_obstruent_prob and L >= 3:
                # Check unified affricate token evidence right around [a-1..b+1]
                affr_ids = None
                if (ph == "ʃ" and k > 0 and phones[k - 1] == "t") or (ph == "t" and k + 1 < L and phones[k + 1] == "ʃ"):
                    affr_ids = affr_tsh
                elif (ph == "ʒ" and k > 0 and phones[k - 1] == "d") or (ph == "d" and k + 1 < L and phones[k + 1] == "ʒ"):
                    affr_ids = affr_dzh
                if affr_ids:
                    w0, w1 = max(0, a - 2), min(T, b + 3)
                    affr_p = float(np.exp(np.logaddexp.reduce(lp_raw_arr[w0:w1, affr_ids], axis=1)).max())
                    if affr_p >= 0.10:
                        continue
                try:
                    s_del = ctc_alignment_score(lp_pool, labels[:k] + labels[k + 1:], blank)
                except ValueError:
                    continue
                gain_del = float(s_del - s_star)
                if gain_del >= tau_delete_obstruent:
                    out["unsupported_phones"].append({
                        "k": k, "phone": ph, "p": round(p_tok, 4), "delete_gain": round(gain_del, 2),
                    })
                    reasons.add("unsupported_phone")

    # 3. Speech-in-pause check using exact recognizer frame-center geometry (t*20ms + 12.5ms)
    # and requiring CONSECUTIVE consonant hits (not scattered noise).
    if class_lp:
        max_cons_lp = np.max(np.stack(list(class_lp.values()), axis=0), axis=0)
        max_cons_p = np.exp(max_cons_lp)
        hit_frames = np.flatnonzero(max_cons_p >= min_speech_in_pause_prob)
        out["cons_hit_frames"] = [int(t) for t in hit_frames]
        if durations is not None and len(durations) == len(symbols):
            sip = speech_in_pause_from_hits(
                symbols, durations, out["cons_hit_frames"], hop, sample_rate,
                min_frames=min_speech_in_pause_frames, max_cons_p=max_cons_p,
            )
            if sip:
                out["speech_in_pause"] = sip
                reasons.add("speech_in_pause")

    out["reject_reasons"] = sorted(reasons)
    return out


def speech_in_pause_from_hits(
    symbols: tuple[str, ...] | list[str],
    durations: list[int] | np.ndarray,
    cons_hit_frames: list[int],
    hop: int = 256,
    sample_rate: int = 24000,
    min_frames: int = DEFAULT_MIN_SPEECH_IN_PAUSE_FRAMES,
    max_cons_p: np.ndarray | None = None,
) -> list[dict]:
    """Recompute speech-in-pause hits for arbitrary (e.g. refined) durations from CTC consonant-hit frames."""
    if not cons_hit_frames or len(durations) != len(symbols):
        return []
    from .align import ALIGNER_CENTER, ALIGNER_RATE, ALIGNER_STRIDE
    hit_arr = np.asarray(sorted(cons_hit_frames), dtype=np.int64)
    hit_centers_s = (hit_arr.astype(np.float64) * ALIGNER_STRIDE + ALIGNER_CENTER) / ALIGNER_RATE
    dur_arr = np.asarray(durations, dtype=np.int64)
    ends = np.cumsum(dur_arr)
    starts = ends - dur_arr
    sec_per_acoustic = hop / float(sample_rate)
    found: list[dict] = []
    for idx, (sym, st_f, en_f) in enumerate(zip(symbols, starts, ends)):
        if sym in PHONE_SET or sym == UNK or (en_f - st_f) < 6:
            continue
        t0_s = st_f * sec_per_acoustic + 0.015
        t1_s = en_f * sec_per_acoustic - 0.015
        if t1_s <= t0_s:
            continue
        mask = (hit_centers_s >= t0_s) & (hit_centers_s <= t1_s)
        in_frames = hit_arr[mask]
        if len(in_frames) < min_frames:
            continue
        # Longest consecutive run of adjacent CTC frames (t, t+1, ...)
        max_run = cur = 1
        for a, b in zip(in_frames[:-1], in_frames[1:]):
            if b == a + 1:
                cur += 1
                if cur > max_run:
                    max_run = cur
            else:
                cur = 1
        if max_run >= min_frames:
            rec = {"token_index": idx, "symbol": sym, "frames": int(en_f - st_f), "consec_hits": int(max_run)}
            if max_cons_p is not None:
                rec["max_p"] = round(float(max_cons_p[in_frames].max()), 3)
            found.append(rec)
    return found
