"""Validated V4 French G2P teacher resources & selective consensus/loanword/locution patcher.

Built and empirically audited against ``ann5v.tar.gz`` (58,557 fr5v train utterances),
CNRS Lexique383, Wiktionary ``ipa-dict`` (``fr_FR.txt``), ``E01`` (272 cases), and
``french_g2p_v3_probe.json`` (99 cases).

Design principles ("simple, mais efficace"):
  1. Zero runtime dependency: lives purely in ``scripts/`` to supervise the offline teacher.
  2. Strict 37-phone ``tiny_voca.text.PHONES`` inventory (54-symbol fingerprint unchanged),
     canonicalizing split affricates ``t ʃ`` and ``d ʒ`` everywhere.
  3. Selective ``Lexique383 == Wiktionary`` consensus patching ONLY on the 6 categories
     empirically shown to improve ``wav2vec2`` acoustic alignment on ``fr5v``:
       - ``ɔ -> o`` (chose/pose/dossier/fossé; excluding ``hall``)
       - ``o -> ɔ`` (notre/votre/époque/paroles/poche/robe/école; protecting ``nôtre/vôtre``)
       - ``ø -> œ`` (peuvent/jeunesse/preuve/meuble/fleuve/déjeuner) & ``œ -> ø`` (euh)
       - ``e -> ɛ`` on non-verb nouns/adjectives (laid/délai/quai/gai; blocking verbs ``-ai/-rai``)
       - ``schwa-3c`` (CCC 3-consonant law: justement/tristement/restera/obtenir/obtenu, plus médecin)
       - true non-timbre lexical errors (e.g. ``rien`` /ʁjɛ̃/), while NOT forcing optional
         ``schwa-2c``, ``ɛ -> e`` harmonization, or ``i -> i j`` glides.
  4. Curated & audited Latin/foreign multiword locutions (98 entries, explicit ``<sp>``),
     modern rhotic loanwords (~225 forms with case-sensitive ``Docker``/``React`` and POS-guarded
     ``-er`` noun/verb pairs), and Wiktionary-confirmed *h* aspiré words (~220 words) with
     teacher-side liaison blocking.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import urllib.request

from tiny_voca.text import PHONE_SET, SP, UNK, VOWEL_SET

try:
    from fr_liaison_grammar import NORM_WORD_RE as _NORM_WORDS_RE, enforce_plan_on_phones
except ModuleNotFoundError:
    from scripts.fr_liaison_grammar import NORM_WORD_RE as _NORM_WORDS_RE, enforce_plan_on_phones

IPADICT_FR_URL = "https://raw.githubusercontent.com/open-dict-data/ipa-dict/master/data/fr_FR.txt"
LEXIQUE_URL = "http://www.lexique.org/databases/Lexique383/Lexique383.tsv"

_CONSONANT_SET = PHONE_SET - VOWEL_SET

_LEXIQUE_TO_IPA: dict[str, str] = {
    "p": "p", "b": "b", "t": "t", "d": "d", "k": "k", "g": "ɡ",
    "f": "f", "v": "v", "s": "s", "z": "z", "S": "ʃ", "Z": "ʒ",
    "m": "m", "n": "n", "N": "ɲ", "G": "ŋ", "l": "l", "R": "ʁ",
    "j": "j", "w": "w", "8": "y",
    "i": "i", "y": "y", "u": "u", "e": "e", "2": "ø", "o": "o",
    "°": "ə", "E": "ɛ", "9": "œ", "O": "ɔ", "a": "a",
    "5": "ɛ̃", "1": "œ̃", "§": "ɔ̃", "@": "ɑ̃",
    "x": "k",
}

_ARCHI_FOLD: dict[str, str] = {
    "ɛ": "E", "e": "E", "ɔ": "O", "o": "O",
    "œ": "EU", "ø": "EU", "œ̃": "IN", "ɛ̃": "IN",
}

# Function words, homographs, liaison-variable adjectives/verbs/pronouns, and audited false positives
# that must NEVER be unconditionally overwritten by dictionary consensus.
CONSENSUS_BLOCKLIST: frozenset[str] = frozenset({
    # Core function words & determiners / pronouns / prepositions
    "a", "à", "y", "où", "ou", "et", "ni", "ne", "se", "ce", "le", "la", "de", "du", "au",
    "est", "sont", "les", "des", "ces", "mes", "tes", "ses", "nos", "vos", "leurs",
    "un", "une", "aux", "dans", "sans", "chez", "sous", "très", "plus", "moins",
    "tous", "tout", "toute", "toutes", "bien", "quand", "dont", "comment",
    "en", "on", "ils", "elles", "nous", "vous", "mon", "ton", "son", "cet", "cette",
    "aucun", "certains", "quelques", "plusieurs", "autres", "quels", "quelles",
    # Liaison-sensitive adjectives & numerals
    "grand", "petit", "bon", "gros", "vieux", "faux", "haut", "long", "premier", "dernier",
    "deux", "trois", "cinq", "six", "sept", "huit", "neuf", "dix", "vingt", "cent",
    # Homographs & teacher-handled traps
    "fils", "but", "sens", "vis", "fier", "couvent", "président", "résident", "négligent",
    "précédent", "excellent", "violent", "différent", "affluent", "convergent", "divergent",
    "exigent", "influent", "équivalent", "parent", "portions", "notions", "ferment",
    "jeune", "jeunes", "jeûne", "jeûnes", "rose", "roses", "rosse", "ben", "mail", "mails",
    "soit", "fait", "faits", "os", "as", "mars", "mois", "fois", "pas", "cas", "bas",
    "dos", "clos", "propos", "héros", "repos", "chaos", "taux", "vaux",
    "manager", "managers", "tennis", "bus", "ours", "lis", "fil",
    # Audited false positives from Helium audit
    "presque", "quoique", "lorsque", "puisque", "jusque", "quelque", "parce",
    "devriez",
    "hall", "halls",
    "nôtre", "vôtre", "nôtres", "vôtres",
    "docker", "dockers",
    "booster", "spoiler", "teaser", "streamer", "tracker", "designer", "hacker", "starter",
    "serai", "dirai", "pourrai", "verrai", "demandai", "allai", "trouvai",
    "pensai", "regardai", "restai", "retrouvai", "décidai", "passai",
    # -ent / -ient words & short verbs with variable liaison
    "content", "contents", "moment", "souvent", "accent", "absent", "présent",
    "patient", "client", "urgent", "prudent", "récent", "dément", "adhérent", "expédient",
    "fient", "lient", "marient", "tient", "vient", "tiens", "viens",
    "es", "ai", "ait", "ont", "eu", "eus", "eut", "suis", "vais", "vas", "fais", "dit", "dits",
    "met", "mets", "peut", "peux", "veut", "veux", "doit", "dois", "sait", "sais", "voit", "vois",
    "rend", "prend", "vend", "attend", "entend", "répond", "sort", "part", "dort", "sert", "perd",
    "court", "meurt", "faut", "vaut",
})

# False / non-nominal h-aspiré entries to drop from Wiktionary `ʼ` auto-extraction
H_ASPIRE_DROP: frozenset[str] = frozenset({
    "hiéroglyphe", "hiéroglyphes",  # h muet normatif (Académie/TLFi)
})

# High-value modern / missing h-aspiré words to always block liaison on in the teacher
EXTRA_H_ASPIRE_WORDS: tuple[str, ...] = (
    "haricot", "haricots", "héros", "hêtre", "hêtres", "hall", "halls", "halle", "halles",
    "hibou", "hiboux", "hasard", "hasards", "hameau", "hameaux", "hache", "haches",
    "handicap", "handicaps", "handicapé", "handicapés", "handicapée", "handicapées",
    "hangar", "hangars", "hauteur", "hauteurs", "haie", "haies", "honte", "hontes",
    "homard", "homards", "hamster", "hamsters", "yaourt", "yaourts",
    "hiérarchie", "hiérarchies", "hiérarchique", "hiérarchiques",
    "hamburger", "hamburgers", "hashtag", "hashtags", "hacker", "hackers",
    "hoodie", "hoodies", "haïku", "haïkus", "houmous", "hype",
    "hot-dog", "hot-dogs", "hockey", "hip-hop", "harem", "harems",
    "hammam", "hammams", "haddock", "hernie", "hernies", "henné",
    "hérisson", "hérissons", "héron", "hérons", "hutte", "huttes",
    "hublot", "hublots", "horde", "hordes", "housse", "housses", "houx",
    "huit", "huitième", "huitièmes", "huitaine", "huitaines",
    "hors-d'œuvre", "hors-d'oeuvre",
)

# ---------------------------------------------------------------------------
# Curated & Helium-audited Latin / foreign multiword locutions (split t ʃ / d ʒ)
# ---------------------------------------------------------------------------

LATIN_AND_FOREIGN_LOCUTIONS: tuple[tuple[str, tuple[tuple[str, ...], ...]], ...] = (
    ("a priori", (("a",), ("p", "ʁ", "i", "j", "ɔ", "ʁ", "i"))),
    ("a posteriori", (("a",), ("p", "ɔ", "s", "t", "e", "ʁ", "j", "ɔ", "ʁ", "i"))),
    ("a contrario", (("a",), ("k", "ɔ̃", "t", "ʁ", "a", "ʁ", "j", "o"))),
    ("a fortiori", (("a",), ("f", "ɔ", "ʁ", "s", "j", "ɔ", "ʁ", "i"))),
    ("a capella", (("a",), ("k", "a", "p", "ɛ", "l", "a"))),
    ("a cappella", (("a",), ("k", "a", "p", "ɛ", "l", "a"))),
    ("ad hoc", (("a", "d"), ("ɔ", "k"))),
    ("ad infinitum", (("a", "d"), ("ɛ̃", "f", "i", "n", "i", "t", "ɔ", "m"))),
    ("ad libitum", (("a", "d"), ("l", "i", "b", "i", "t", "ɔ", "m"))),
    ("ad nauseam", (("a", "d"), ("n", "o", "z", "e", "a", "m"))),
    ("ad patres", (("a", "d"), ("p", "a", "t", "ʁ", "ɛ", "s"))),
    ("ad valorem", (("a", "d"), ("v", "a", "l", "ɔ", "ʁ", "ɛ", "m"))),
    ("ad vitam aeternam", (("a", "d"), ("v", "i", "t", "a", "m"), ("e", "t", "ɛ", "ʁ", "n", "a", "m"))),
    ("ad vitam æternam", (("a", "d"), ("v", "i", "t", "a", "m"), ("e", "t", "ɛ", "ʁ", "n", "a", "m"))),
    ("alea jacta est", (("a", "l", "e", "a"), ("ʒ", "a", "k", "t", "a"), ("ɛ", "s", "t"))),
    ("alma mater", (("a", "l", "m", "a"), ("m", "a", "t", "ɛ", "ʁ"))),
    ("alter ego", (("a", "l", "t", "ɛ", "ʁ"), ("e", "ɡ", "o"))),
    ("annus horribilis", (("a", "n", "y", "s"), ("ɔ", "ʁ", "i", "b", "i", "l", "i", "s"))),
    ("bel canto", (("b", "ɛ", "l"), ("k", "ɑ̃", "t", "o"))),
    ("bona fide", (("b", "ɔ", "n", "a"), ("f", "i", "d", "e"))),
    ("carpe diem", (("k", "a", "ʁ", "p", "e"), ("d", "j", "ɛ", "m"))),
    ("casus belli", (("k", "a", "z", "y", "s"), ("b", "ɛ", "l", "i"))),
    ("ceteris paribus", (("s", "e", "t", "e", "ʁ", "i", "s"), ("p", "a", "ʁ", "i", "b", "y", "s"))),
    ("curriculum vitae", (("k", "y", "ʁ", "i", "k", "y", "l", "ɔ", "m"), ("v", "i", "t", "e"))),
    ("curriculum vitæ", (("k", "y", "ʁ", "i", "k", "y", "l", "ɔ", "m"), ("v", "i", "t", "e"))),
    ("de facto", (("d", "ə"), ("f", "a", "k", "t", "o"))),
    ("de jure", (("d", "ə"), ("ʒ", "y", "ʁ", "e"))),
    ("de visu", (("d", "e"), ("v", "i", "z", "y"))),
    ("deus ex machina", (("d", "e", "y", "s"), ("ɛ", "k", "s"), ("m", "a", "k", "i", "n", "a"))),
    ("dolce vita", (("d", "ɔ", "l", "t", "ʃ", "e"), ("v", "i", "t", "a"))),
    ("ex abrupto", (("ɛ", "k", "s"), ("a", "b", "ʁ", "y", "p", "t", "o"))),
    ("ex aequo", (("ɛ", "ɡ", "z"), ("e", "k", "w", "o"))),
    ("ex æquo", (("ɛ", "ɡ", "z"), ("e", "k", "w", "o"))),
    ("ex cathedra", (("ɛ", "k", "s"), ("k", "a", "t", "e", "d", "ʁ", "a"))),
    ("ex nihilo", (("ɛ", "k", "s"), ("n", "i", "i", "l", "o"))),
    ("habeas corpus", (("a", "b", "e", "a", "s"), ("k", "ɔ", "ʁ", "p", "y", "s"))),
    ("in absentia", (("i", "n"), ("a", "p", "s", "ɑ̃", "s", "j", "a"))),
    ("in abstracto", (("i", "n"), ("a", "p", "s", "t", "ʁ", "a", "k", "t", "o"))),
    ("in concreto", (("i", "n"), ("k", "ɔ̃", "k", "ʁ", "e", "t", "o"))),
    ("in extenso", (("i", "n"), ("ɛ", "k", "s", "t", "ɛ̃", "s", "o"))),
    ("in extremis", (("i", "n"), ("ɛ", "k", "s", "t", "ʁ", "e", "m", "i", "s"))),
    ("in fine", (("i", "n"), ("f", "i", "n", "e"))),
    ("in memoriam", (("i", "n"), ("m", "e", "m", "ɔ", "ʁ", "j", "a", "m"))),
    ("in petto", (("i", "n"), ("p", "ɛ", "t", "o"))),
    ("in situ", (("i", "n"), ("s", "i", "t", "y"))),
    ("in utero", (("i", "n"), ("y", "t", "e", "ʁ", "o"))),
    ("in vitro", (("i", "n"), ("v", "i", "t", "ʁ", "o"))),
    ("in vivo", (("i", "n"), ("v", "i", "v", "o"))),
    ("ipso facto", (("i", "p", "s", "o"), ("f", "a", "k", "t", "o"))),
    ("lapsus linguae", (("l", "a", "p", "s", "y", "s"), ("l", "ɛ̃", "ɡ", "w", "e"))),
    ("lapsus linguæ", (("l", "a", "p", "s", "y", "s"), ("l", "ɛ̃", "ɡ", "w", "e"))),
    ("lato sensu", (("l", "a", "t", "o"), ("s", "ɛ̃", "s", "y"))),
    ("mea culpa", (("m", "e", "a"), ("k", "y", "l", "p", "a"))),
    ("mens sana", (("m", "ɛ", "n", "s"), ("s", "a", "n", "a"))),
    ("modus operandi", (("m", "ɔ", "d", "y", "s"), ("ɔ", "p", "e", "ʁ", "ɑ̃", "d", "i"))),
    ("modus vivendi", (("m", "ɔ", "d", "y", "s"), ("v", "i", "v", "ɛ̃", "d", "i"))),
    ("mutatis mutandis", (("m", "y", "t", "a", "t", "i", "s"), ("m", "y", "t", "ɑ̃", "d", "i", "s"))),
    ("non bis in idem", (("n", "ɔ", "n"), ("b", "i", "s"), ("i", "n"), ("i", "d", "ɛ", "m"))),
    ("nota bene", (("n", "ɔ", "t", "a"), ("b", "e", "n", "e"))),
    ("pax romana", (("p", "a", "k", "s"), ("ʁ", "o", "m", "a", "n", "a"))),
    ("persona grata", (("p", "ɛ", "ʁ", "s", "ɔ", "n", "a"), ("ɡ", "ʁ", "a", "t", "a"))),
    ("persona non grata", (("p", "ɛ", "ʁ", "s", "ɔ", "n", "a"), ("n", "ɔ", "n"), ("ɡ", "ʁ", "a", "t", "a"))),
    ("post mortem", (("p", "ɔ", "s", "t"), ("m", "ɔ", "ʁ", "t", "ɛ", "m"))),
    ("post-mortem", (("p", "ɔ", "s", "t", "m", "ɔ", "ʁ", "t", "ɛ", "m"),)),
    ("prima donna", (("p", "ʁ", "i", "m", "a"), ("d", "ɔ", "n", "a"))),
    ("prima facie", (("p", "ʁ", "i", "m", "a"), ("f", "a", "s", "j", "e"))),
    ("pro bono", (("p", "ʁ", "o"), ("b", "ɔ", "n", "o"))),
    ("pro rata", (("p", "ʁ", "o"), ("ʁ", "a", "t", "a"))),
    ("sine die", (("s", "i", "n", "e"), ("d", "j", "e"))),
    ("sine qua non", (("s", "i", "n", "e"), ("k", "w", "a"), ("n", "ɔ", "n"))),
    ("sotto voce", (("s", "ɔ", "t", "o"), ("v", "o", "t", "ʃ", "e"))),
    ("statu quo", (("s", "t", "a", "t", "y"), ("k", "w", "o"))),
    ("stricto sensu", (("s", "t", "ʁ", "i", "k", "t", "o"), ("s", "ɛ̃", "s", "y"))),
    ("sui generis", (("s", "y", "i"), ("ʒ", "e", "n", "e", "ʁ", "i", "s"))),
    ("tabula rasa", (("t", "a", "b", "y", "l", "a"), ("ʁ", "a", "z", "a"))),
    ("terra firma", (("t", "ɛ", "ʁ", "a"), ("f", "i", "ʁ", "m", "a"))),
    ("terra incognita", (("t", "ɛ", "ʁ", "a"), ("ɛ̃", "k", "ɔ", "ɲ", "i", "t", "a"))),
    ("urbi et orbi", (("y", "ʁ", "b", "i"), ("ɛ", "t"), ("ɔ", "ʁ", "b", "i"))),
    ("veni vidi vici", (("v", "e", "n", "i"), ("v", "i", "d", "i"), ("v", "i", "s", "i"))),
    ("vice versa", (("v", "i", "s"), ("v", "ɛ", "ʁ", "s", "a"))),
    ("vice-versa", (("v", "i", "s", "v", "ɛ", "ʁ", "s", "a"),)),
    ("vox populi", (("v", "ɔ", "k", "s"), ("p", "ɔ", "p", "y", "l", "i"))),
    # Foreign multiword idioms common in French
    ("feng shui", (("f", "ɛ", "ŋ"), ("ʃ", "w", "i"))),
    ("bossa nova", (("b", "ɔ", "s", "a"), ("n", "ɔ", "v", "a"))),
    ("open space", (("o", "p", "œ", "n"), ("s", "p", "ɛ", "j", "s"))),
    ("open source", (("o", "p", "œ", "n"), ("s", "u", "ʁ", "s"))),
    ("machine learning", (("m", "a", "ʃ", "i", "n"), ("l", "œ", "ʁ", "n", "i", "ŋ"))),
    ("deep learning", (("d", "i", "p"), ("l", "œ", "ʁ", "n", "i", "ŋ"))),
    ("fast food", (("f", "a", "s", "t"), ("f", "u", "d"))),
    ("street food", (("s", "t", "ʁ", "i", "t"), ("f", "u", "d"))),
    ("big data", (("b", "i", "ɡ"), ("d", "a", "t", "a"))),
    ("dark web", (("d", "a", "ʁ", "k"), ("w", "ɛ", "b"))),
    ("fake news", (("f", "ɛ", "j", "k"), ("n", "j", "u", "z"))),
    ("supply chain", (("s", "œ", "p", "l", "a", "j"), ("t", "ʃ", "ɛ", "j", "n"))),
    ("happy hour", (("a", "p", "i"), ("a", "w", "œ", "ʁ"))),
    ("prime time", (("p", "ʁ", "a", "j", "m"), ("t", "a", "j", "m"))),
    ("burn out", (("b", "œ", "ʁ", "n"), ("a", "w", "t"))),
    ("stand up", (("s", "t", "ɑ̃", "d"), ("œ", "p"))),
    ("black jack", (("b", "l", "a", "k"), ("d", "ʒ", "a", "k"))),
    ("baby boom", (("b", "e", "j", "b", "i"), ("b", "u", "m"))),
    ("road trip", (("ʁ", "o", "d"), ("t", "ʁ", "i", "p"))),
    ("talk show", (("t", "ɔ", "k"), ("ʃ", "o"))),
)

# Map tuple_of_lowercase_words -> tuple_of_phone_tuples (multiword >= 2 words)
_LOCUTION_MULTI_MAP: dict[tuple[str, ...], tuple[tuple[str, ...], ...]] = {
    tuple(txt.lower().split()): wphones
    for txt, wphones in LATIN_AND_FOREIGN_LOCUTIONS
    if len(txt.split()) >= 2
}
_LOCUTION_SINGLE_MAP: dict[str, tuple[str, ...]] = {
    txt.lower(): wphones[0]
    for txt, wphones in LATIN_AND_FOREIGN_LOCUTIONS
    if len(txt.split()) == 1
}

# ---------------------------------------------------------------------------
# Curated & Helium-audited single-word rhotic loanwords (split t ʃ / d ʒ)
# ---------------------------------------------------------------------------

# 1. Unconditional lowercase loanwords & explicit non-consensus lexical fixes (safe in any syntactic slot)
LOANWORDS_EXACT: dict[str, tuple[str, ...]] = {
    **_LOCUTION_SINGLE_MAP,
    # Explicit high-frequency lexical fixes where Lexique383 (mɛdsɛ̃) and Wiktionary (medsɛ̃) differ only on e/ɛ
    "médecin": ("m", "ɛ", "d", "s", "ɛ̃"),
    "médecins": ("m", "ɛ", "d", "s", "ɛ̃"),
    "médecine": ("m", "ɛ", "d", "s", "i", "n"),
    "médecines": ("m", "ɛ", "d", "s", "i", "n"),
    "bit": ("b", "i", "t"),
    "bits": ("b", "i", "t"),
    "vœu": ("v", "ø"),
    "startup": ("s", "t", "a", "ʁ", "t", "œ", "p"),
    "startups": ("s", "t", "a", "ʁ", "t", "œ", "p"),
    "start-up": ("s", "t", "a", "ʁ", "t", "œ", "p"),
    "start-ups": ("s", "t", "a", "ʁ", "t", "œ", "p"),
    "benchmark": ("b", "ɛ", "n", "t", "ʃ", "m", "a", "ʁ", "k"),
    "benchmarks": ("b", "ɛ", "n", "t", "ʃ", "m", "a", "ʁ", "k"),
    "benchmarking": ("b", "ɛ", "n", "t", "ʃ", "m", "a", "ʁ", "k", "i", "ŋ"),
    "onboarding": ("ɔ", "n", "b", "ɔ", "ʁ", "d", "i", "ŋ"),
    "coworking": ("k", "o", "w", "œ", "ʁ", "k", "i", "ŋ"),
    "framework": ("f", "ʁ", "e", "m", "w", "œ", "ʁ", "k"),
    "frameworks": ("f", "ʁ", "e", "m", "w", "œ", "ʁ", "k"),
    "workflow": ("w", "œ", "ʁ", "k", "f", "l", "o"),
    "workflows": ("w", "œ", "ʁ", "k", "f", "l", "o"),
    "workshop": ("w", "œ", "ʁ", "k", "ʃ", "ɔ", "p"),
    "workshops": ("w", "œ", "ʁ", "k", "ʃ", "ɔ", "p"),
    "workout": ("w", "œ", "ʁ", "k", "a", "w", "t"),
    "networking": ("n", "ɛ", "t", "w", "œ", "ʁ", "k", "i", "ŋ"),
    "patchwork": ("p", "a", "t", "ʃ", "w", "œ", "ʁ", "k"),
    "patchworks": ("p", "a", "t", "ʃ", "w", "œ", "ʁ", "k"),
    "brainstorming": ("b", "ʁ", "ɛ", "n", "s", "t", "ɔ", "ʁ", "m", "i", "ŋ"),
    "brainstormings": ("b", "ʁ", "ɛ", "n", "s", "t", "ɔ", "ʁ", "m", "i", "ŋ"),
    "newsletter": ("n", "j", "u", "z", "l", "ɛ", "t", "œ", "ʁ"),
    "newsletters": ("n", "j", "u", "z", "l", "ɛ", "t", "œ", "ʁ"),
    "leadership": ("l", "i", "d", "œ", "ʁ", "ʃ", "i", "p"),
    "leader": ("l", "i", "d", "œ", "ʁ"),
    "leaders": ("l", "i", "d", "œ", "ʁ"),
    "thriller": ("s", "ʁ", "i", "l", "œ", "ʁ"),
    "thrillers": ("s", "ʁ", "i", "l", "œ", "ʁ"),
    "spoilers": ("s", "p", "ɔ", "j", "l", "œ", "ʁ"),
    "trailer": ("t", "ʁ", "ɛ", "j", "l", "œ", "ʁ"),
    "trailers": ("t", "ʁ", "ɛ", "j", "l", "œ", "ʁ"),
    "teasers": ("t", "i", "z", "œ", "ʁ"),
    "cluster": ("k", "l", "œ", "s", "t", "œ", "ʁ"),
    "clusters": ("k", "l", "œ", "s", "t", "œ", "ʁ"),
    "trackers": ("t", "ʁ", "a", "k", "œ", "ʁ"),
    "hackers": ("a", "k", "œ", "ʁ"),
    "browser": ("b", "ʁ", "a", "w", "z", "œ", "ʁ"),
    "browsers": ("b", "ʁ", "a", "w", "z", "œ", "ʁ"),
    "developer": ("d", "e", "v", "l", "ɔ", "p", "œ", "ʁ"),
    "designers": ("d", "i", "z", "a", "j", "n", "œ", "ʁ"),
    "design": ("d", "i", "z", "a", "j", "n"),
    "speaker": ("s", "p", "i", "k", "œ", "ʁ"),
    "speakers": ("s", "p", "i", "k", "œ", "ʁ"),
    "streamers": ("s", "t", "ʁ", "i", "m", "œ", "ʁ"),
    "gamer": ("ɡ", "e", "m", "œ", "ʁ"),
    "gamers": ("ɡ", "e", "m", "œ", "ʁ"),
    "youtuber": ("j", "u", "t", "u", "b", "œ", "ʁ"),
    "youtubers": ("j", "u", "t", "u", "b", "œ", "ʁ"),
    "boosters": ("b", "u", "s", "t", "œ", "ʁ"),
    "scooter": ("s", "k", "u", "t", "œ", "ʁ"),
    "scooters": ("s", "k", "u", "t", "œ", "ʁ"),
    "roller": ("ʁ", "ɔ", "l", "œ", "ʁ"),
    "rollers": ("ʁ", "ɔ", "l", "œ", "ʁ"),
    "sneakers": ("s", "n", "i", "k", "œ", "ʁ", "s"),
    "burger": ("b", "œ", "ʁ", "ɡ", "œ", "ʁ"),
    "burgers": ("b", "œ", "ʁ", "ɡ", "œ", "ʁ"),
    "sweater": ("s", "w", "i", "t", "œ", "ʁ"),
    "sweaters": ("s", "w", "i", "t", "œ", "ʁ"),
    "blazer": ("b", "l", "a", "z", "ɛ", "ʁ"),
    "blazers": ("b", "l", "a", "z", "ɛ", "ʁ"),
    "pull-over": ("p", "y", "l", "ɔ", "v", "ɛ", "ʁ"),
    "pullover": ("p", "y", "l", "ɔ", "v", "ɛ", "ʁ"),
    "tee-shirt": ("t", "i", "ʃ", "œ", "ʁ", "t"),
    "tee-shirts": ("t", "i", "ʃ", "œ", "ʁ", "t"),
    "t-shirt": ("t", "i", "ʃ", "œ", "ʁ", "t"),
    "t-shirts": ("t", "i", "ʃ", "œ", "ʁ", "t"),
    "hoodie": ("u", "d", "i"),
    "hoodies": ("u", "d", "i"),
    "rooftop": ("ʁ", "u", "f", "t", "ɔ", "p"),
    "rooftops": ("ʁ", "u", "f", "t", "ɔ", "p"),
    "deadline": ("d", "ɛ", "d", "l", "a", "j", "n"),
    "deadlines": ("d", "ɛ", "d", "l", "a", "j", "n"),
    "pipeline": ("p", "a", "j", "p", "l", "a", "j", "n"),
    "pipelines": ("p", "a", "j", "p", "l", "a", "j", "n"),
    "dataset": ("d", "a", "t", "a", "s", "ɛ", "t"),
    "datasets": ("d", "a", "t", "a", "s", "ɛ", "t"),
    "kubernetes": ("k", "u", "b", "ɛ", "ʁ", "n", "e", "t", "ɛ", "s"),
    "iphone": ("a", "j", "f", "ɔ", "n"),
    "iphones": ("a", "j", "f", "ɔ", "n"),
    "ipad": ("a", "j", "p", "a", "d"),
    "ipads": ("a", "j", "p", "a", "d"),
    "macbook": ("m", "a", "k", "b", "u", "k"),
    "macbooks": ("m", "a", "k", "b", "u", "k"),
    "youtube": ("j", "u", "t", "u", "b"),
    "javascript": ("ʒ", "a", "v", "a", "s", "k", "ʁ", "i", "p", "t"),
    "typescript": ("t", "a", "j", "p", "s", "k", "ʁ", "i", "p", "t"),
    "freelance": ("f", "ʁ", "i", "l", "ɑ̃", "s"),
    "storytelling": ("s", "t", "ɔ", "ʁ", "i", "t", "ɛ", "l", "i", "ŋ"),
    "crowdfunding": ("k", "ʁ", "a", "w", "d", "f", "œ", "n", "d", "i", "ŋ"),
    "outsourcing": ("a", "w", "t", "s", "u", "ʁ", "s", "i", "ŋ"),
    "reporting": ("ʁ", "i", "p", "ɔ", "ʁ", "t", "i", "ŋ"),
    "phishing": ("f", "i", "ʃ", "i", "ŋ"),
    "gaming": ("ɡ", "e", "m", "i", "ŋ"),
    "selfie": ("s", "ɛ", "l", "f", "i"),
    "selfies": ("s", "ɛ", "l", "f", "i"),
    "hashtag": ("a", "ʃ", "t", "a", "ɡ"),
    "hashtags": ("a", "ʃ", "t", "a", "ɡ"),
    "playlist": ("p", "l", "ɛ", "j", "l", "i", "s", "t"),
    "playlists": ("p", "l", "ɛ", "j", "l", "i", "s", "t"),
    "replay": ("ʁ", "i", "p", "l", "ɛ", "j"),
    "reboot": ("ʁ", "i", "b", "u", "t"),
    "remake": ("ʁ", "i", "m", "ɛ", "k"),
    "remakes": ("ʁ", "i", "m", "ɛ", "k"),
    "blockbuster": ("b", "l", "ɔ", "k", "b", "œ", "s", "t", "œ", "ʁ"),
    "blockbusters": ("b", "l", "ɔ", "k", "b", "œ", "s", "t", "œ", "ʁ"),
    "bestseller": ("b", "ɛ", "s", "t", "s", "ɛ", "l", "œ", "ʁ"),
    "best-seller": ("b", "ɛ", "s", "t", "s", "ɛ", "l", "œ", "ʁ"),
    "cliffhanger": ("k", "l", "i", "f", "a", "ŋ", "ɡ", "œ", "ʁ"),
    "masterclass": ("m", "a", "s", "t", "œ", "ʁ", "k", "l", "a", "s"),
    "hackathon": ("a", "k", "a", "t", "ɔ̃"),
    "burnout": ("b", "œ", "ʁ", "n", "a", "w", "t"),
    "burn-out": ("b", "œ", "ʁ", "n", "a", "w", "t"),
    "check-up": ("t", "ʃ", "ɛ", "k", "œ", "p"),
    "check-in": ("t", "ʃ", "ɛ", "k", "i", "n"),
    "stand-up": ("s", "t", "ɑ̃", "d", "œ", "p"),
    "pop-up": ("p", "ɔ", "p", "œ", "p"),
    "back-up": ("b", "a", "k", "œ", "p"),
    "backup": ("b", "a", "k", "œ", "p"),
    "blackout": ("b", "l", "a", "k", "a", "w", "t"),
    "black-out": ("b", "l", "a", "k", "a", "w", "t"),
    "lockdown": ("l", "ɔ", "k", "d", "a", "w", "n"),
    "overbooking": ("o", "v", "œ", "ʁ", "b", "u", "k", "i", "ŋ"),
    "showroom": ("ʃ", "o", "ʁ", "u", "m"),
    "mainstream": ("m", "ɛ", "j", "n", "s", "t", "ʁ", "i", "m"),
    "paywall": ("p", "ɛ", "j", "w", "ɔ", "l"),
    "notebook": ("n", "o", "t", "b", "u", "k"),
    "offshore": ("ɔ", "f", "ʃ", "ɔ", "ʁ"),
    "update": ("œ", "p", "d", "ɛ", "j", "t"),
    "upgrade": ("œ", "p", "ɡ", "ʁ", "ɛ", "j", "d"),
    "prompt": ("p", "ʁ", "ɔ", "m", "p", "t"),
    "prompts": ("p", "ʁ", "ɔ", "m", "p", "t"),
    "prompting": ("p", "ʁ", "ɔ", "m", "p", "t", "i", "ŋ"),
    "fine-tuning": ("f", "a", "j", "n", "t", "j", "u", "n", "i", "ŋ"),
    "skateboard": ("s", "k", "ɛ", "j", "t", "b", "ɔ", "ʁ", "d"),
    "snowboard": ("s", "n", "o", "b", "ɔ", "ʁ", "d"),
    "smoothie": ("s", "m", "u", "s", "i"),
    "smoothies": ("s", "m", "u", "s", "i"),
    "cookie": ("k", "u", "k", "i"),
    "cookies": ("k", "u", "k", "i"),
    "brownie": ("b", "ʁ", "o", "n", "i"),
    "brownies": ("b", "ʁ", "o", "n", "i"),
    "cupcake": ("k", "œ", "p", "k", "ɛ", "j", "k"),
    "cupcakes": ("k", "œ", "p", "k", "ɛ", "j", "k"),
    "cheesecake": ("t", "ʃ", "i", "z", "k", "ɛ", "j", "k"),
    "muffin": ("m", "œ", "f", "i", "n"),
    "muffins": ("m", "œ", "f", "i", "n"),
    "bagel": ("b", "e", "ɡ", "œ", "l"),
    "bagels": ("b", "e", "ɡ", "œ", "l"),
    "brunch": ("b", "ʁ", "œ", "n", "t", "ʃ"),
    "wrap": ("w", "ʁ", "a", "p"),
    "wraps": ("w", "ʁ", "a", "p"),
    # Tech / AI / Web 2026 additions (Helium-audited)
    "chatbot": ("t", "ʃ", "a", "t", "b", "ɔ", "t"),
    "chatbots": ("t", "ʃ", "a", "t", "b", "ɔ", "t"),
    "dashboard": ("d", "a", "ʃ", "b", "ɔ", "ʁ", "d"),
    "dashboards": ("d", "a", "ʃ", "b", "ɔ", "ʁ", "d"),
    "roadmap": ("ʁ", "o", "d", "m", "a", "p"),
    "deepfake": ("d", "i", "p", "f", "ɛ", "j", "k"),
    "deepfakes": ("d", "i", "p", "f", "ɛ", "j", "k"),
    "clickbait": ("k", "l", "i", "k", "b", "ɛ", "j", "t"),
    "doomscrolling": ("d", "u", "m", "s", "k", "ʁ", "o", "l", "i", "ŋ"),
    "ransomware": ("ʁ", "ɑ̃", "s", "ɔ", "m", "w", "ɛ", "ʁ"),
    "malware": ("m", "a", "l", "w", "ɛ", "ʁ"),
    "firewall": ("f", "a", "j", "œ", "ʁ", "w", "ɔ", "l"),
    "token": ("t", "o", "k", "œ", "n"),
    "tokens": ("t", "o", "k", "œ", "n"),
    "backend": ("b", "a", "k", "ɛ", "n", "d"),
    "frontend": ("f", "ʁ", "ɔ", "n", "t", "ɛ", "n", "d"),
    "devops": ("d", "ɛ", "v", "ɔ", "p", "s"),
    "widget": ("w", "i", "d", "ʒ", "ɛ", "t"),
    "widgets": ("w", "i", "d", "ʒ", "ɛ", "t"),
    "podcast": ("p", "ɔ", "d", "k", "a", "s", "t"),
    "podcasts": ("p", "ɔ", "d", "k", "a", "s", "t"),
    "feedback": ("f", "i", "d", "b", "a", "k"),
    # Italian / German / Nordic / Japanese / global loanwords
    "pizza": ("p", "i", "d", "z", "a"),
    "pizzas": ("p", "i", "d", "z", "a"),
    "gnocchi": ("ɲ", "ɔ", "k", "i"),
    "gnocchis": ("ɲ", "ɔ", "k", "i"),
    "focaccia": ("f", "o", "k", "a", "t", "ʃ", "a"),
    "carpaccio": ("k", "a", "ʁ", "p", "a", "t", "ʃ", "o"),
    "macchiato": ("m", "a", "k", "j", "a", "t", "o"),
    "espresso": ("ɛ", "s", "p", "ʁ", "ɛ", "s", "o"),
    "panettone": ("p", "a", "n", "e", "t", "ɔ", "n"),
    "mozzarella": ("m", "ɔ", "d", "z", "a", "ʁ", "ɛ", "l", "a"),
    "burrata": ("b", "y", "ʁ", "a", "t", "a"),
    "prosecco": ("p", "ʁ", "o", "s", "ɛ", "k", "o"),
    "bruschetta": ("b", "ʁ", "y", "s", "k", "ɛ", "t", "a"),
    "tiramisu": ("t", "i", "ʁ", "a", "m", "i", "s", "u"),
    "cappuccino": ("k", "a", "p", "u", "t", "ʃ", "i", "n", "o"),
    "tzatziki": ("t", "s", "a", "t", "s", "i", "k", "i"),
    "kombucha": ("k", "ɔ", "m", "b", "u", "t", "ʃ", "a"),
    "houmous": ("u", "m", "u", "s"),
    "pancake": ("p", "a", "n", "k", "ɛ", "j", "k"),
    "pancakes": ("p", "a", "n", "k", "ɛ", "j", "k"),
    "donut": ("d", "o", "n", "œ", "t"),
    "donuts": ("d", "o", "n", "œ", "t"),
    "badge": ("b", "a", "d", "ʒ"),
    "badges": ("b", "a", "d", "ʒ"),
    "gadget": ("ɡ", "a", "d", "ʒ", "ɛ", "t"),
    "gadgets": ("ɡ", "a", "d", "ʒ", "ɛ", "t"),
    "coach": ("k", "o", "t", "ʃ"),
    "coaching": ("k", "o", "t", "ʃ", "i", "ŋ"),
    "jazz": ("d", "ʒ", "a", "z"),
    "jogging": ("d", "ʒ", "ɔ", "ɡ", "i", "ŋ"),
    "cringe": ("k", "ʁ", "i", "n", "d", "ʒ"),
    "ghosting": ("ɡ", "o", "s", "t", "i", "ŋ"),
    "vibe": ("v", "a", "j", "b"),
    "hype": ("a", "j", "p"),
    "doppelganger": ("d", "ɔ", "p", "œ", "l", "ɡ", "ɛ", "ŋ", "ɡ", "œ", "ʁ"),
    "fjord": ("f", "j", "ɔ", "ʁ", "d"),
    "fjords": ("f", "j", "ɔ", "ʁ", "d"),
    "zeitgeist": ("z", "a", "j", "t", "ɡ", "a", "j", "s", "t"),
    "kindergarten": ("k", "i", "n", "d", "ɛ", "ʁ", "ɡ", "a", "ʁ", "t", "ɛ", "n"),
    "schnitzel": ("ʃ", "n", "i", "t", "s", "ɛ", "l"),
    "strudel": ("ʃ", "t", "ʁ", "u", "d", "ɛ", "l"),
    "bretzel": ("b", "ʁ", "ɛ", "t", "s", "ɛ", "l"),
    "bretzels": ("b", "ʁ", "ɛ", "t", "s", "ɛ", "l"),
    "paella": ("p", "a", "e", "l", "a"),
    "guacamole": ("ɡ", "w", "a", "k", "a", "m", "ɔ", "l"),
    "gyoza": ("ɡ", "j", "o", "z", "a"),
    "gyozas": ("ɡ", "j", "o", "z", "a"),
    "ramen": ("ʁ", "a", "m", "ɛ", "n"),
    "matcha": ("m", "a", "t", "ʃ", "a"),
    "mochi": ("m", "ɔ", "t", "ʃ", "i"),
    "mochis": ("m", "ɔ", "t", "ʃ", "i"),
    "kimchi": ("k", "i", "m", "t", "ʃ", "i"),
    "cosplay": ("k", "ɔ", "s", "p", "l", "ɛ", "j"),
    "sensei": ("s", "ɛ", "n", "s", "e", "j"),
    "bento": ("b", "ɛ", "n", "t", "o"),
    "haïku": ("a", "i", "k", "u"),
    "haïkus": ("a", "i", "k", "u"),
    # V5 surgical lexical, loanword, compound & interjection fixes (100% Lexique383/Wiktionary audited)
    "chef-d'œuvre": ("ʃ", "ɛ", "d", "œ", "v", "ʁ"),
    "chef-d'oeuvre": ("ʃ", "ɛ", "d", "œ", "v", "ʁ"),
    "chefs-d'œuvre": ("ʃ", "ɛ", "d", "œ", "v", "ʁ"),
    "chefs-d'oeuvre": ("ʃ", "ɛ", "d", "œ", "v", "ʁ"),
    "hors-d'œuvre": ("ɔ", "ʁ", "d", "œ", "v", "ʁ"),
    "hors-d'oeuvre": ("ɔ", "ʁ", "d", "œ", "v", "ʁ"),
    "rock'n'roll": ("ʁ", "ɔ", "k", "ɛ", "n", "ʁ", "ɔ", "l"),
    "rock-'n-roll": ("ʁ", "ɔ", "k", "ɛ", "n", "ʁ", "ɔ", "l"),
    "ch'ti": ("ʃ", "t", "i"),
    "ch'tis": ("ʃ", "t", "i"),
    "ch'timi": ("ʃ", "t", "i", "m", "i"),
    "ch'timis": ("ʃ", "t", "i", "m", "i"),
    "pitchoun": ("p", "i", "t", "ʃ", "u", "n"),
    "pitchouns": ("p", "i", "t", "ʃ", "u", "n"),
    "ouïe": ("w", "i"),
    "ouïes": ("w", "i"),
    "ouï-dire": ("w", "i", "d", "i", "ʁ"),
    "steak": ("s", "t", "ɛ", "k"),
    "steaks": ("s", "t", "ɛ", "k"),
    "break": ("b", "ʁ", "ɛ", "k"),
    "breaks": ("b", "ʁ", "ɛ", "k"),
    "cake": ("k", "ɛ", "k"),
    "cakes": ("k", "ɛ", "k"),
    "email": ("i", "m", "ɛ", "l"),
    "emails": ("i", "m", "ɛ", "l"),
    "e-mail": ("i", "m", "ɛ", "l"),
    "e-mails": ("i", "m", "ɛ", "l"),
    "mail": ("m", "ɛ", "l"),
    "mails": ("m", "ɛ", "l"),
    "jacuzzi": ("ʒ", "a", "k", "u", "z", "i"),
    "jacuzzis": ("ʒ", "a", "k", "u", "z", "i"),
    "barbecue": ("b", "a", "ʁ", "b", "ə", "k", "j", "u"),
    "barbecues": ("b", "a", "ʁ", "b", "ə", "k", "j", "u"),
    "dandy": ("d", "ɑ̃", "d", "i"),
    "dandys": ("d", "ɑ̃", "d", "i"),
    "handball": ("ɑ̃", "d", "b", "a", "l"),
    "standing": ("s", "t", "ɑ̃", "d", "i", "ŋ"),
    "rumba": ("ʁ", "u", "m", "b", "a"),
    "rumbas": ("ʁ", "u", "m", "b", "a"),
    "hacienda": ("a", "s", "j", "ɛ", "n", "d", "a"),
    "haciendas": ("a", "s", "j", "ɛ", "n", "d", "a"),
    "chaman": ("ʃ", "a", "m", "a", "n"),
    "chamans": ("ʃ", "a", "m", "a", "n"),
    "tempo": ("t", "ɛ", "m", "p", "o"),
    "tempos": ("t", "ɛ", "m", "p", "o"),
    "kendo": ("k", "ɛ", "n", "d", "o"),
    "charleston": ("ʃ", "a", "ʁ", "l", "ɛ", "s", "t", "ɔ", "n"),
    "chatterton": ("ʃ", "a", "t", "ɛ", "ʁ", "t", "ɔ", "n"),
    "jerrican": ("ʒ", "e", "ʁ", "i", "k", "a", "n"),
    "jerricans": ("ʒ", "e", "ʁ", "i", "k", "a", "n"),
    "grunge": ("ɡ", "ʁ", "œ", "n", "ʒ"),
    "skipper": ("s", "k", "i", "p", "œ", "ʁ"),
    "skippers": ("s", "k", "i", "p", "œ", "ʁ"),
    "bitter": ("b", "i", "t", "ɛ", "ʁ"),
    "montgolfière": ("m", "ɔ̃", "ɡ", "ɔ", "l", "f", "j", "ɛ", "ʁ"),
    "montgolfières": ("m", "ɔ̃", "ɡ", "ɔ", "l", "f", "j", "ɛ", "ʁ"),
    "exempter": ("ɛ", "ɡ", "z", "ɑ̃", "t", "e"),
    "exempté": ("ɛ", "ɡ", "z", "ɑ̃", "t", "e"),
    "exemptée": ("ɛ", "ɡ", "z", "ɑ̃", "t", "e"),
    "exemptés": ("ɛ", "ɡ", "z", "ɑ̃", "t", "e"),
    "exemptées": ("ɛ", "ɡ", "z", "ɑ̃", "t", "e"),
    "prompte": ("p", "ʁ", "ɔ̃", "t"),
    "promptes": ("p", "ʁ", "ɔ̃", "t"),
    "promptement": ("p", "ʁ", "ɔ̃", "t", "ə", "m", "ɑ̃"),
    "promptitude": ("p", "ʁ", "ɔ̃", "t", "i", "t", "y", "d"),
    "ostrogoth": ("ɔ", "s", "t", "ʁ", "o", "ɡ", "o"),
    "ostrogoths": ("ɔ", "s", "t", "ʁ", "o", "ɡ", "o"),
    "wisigoth": ("v", "i", "z", "i", "ɡ", "o"),
    "wisigoths": ("v", "i", "z", "i", "ɡ", "o"),
    "ethernet": ("e", "t", "ɛ", "ʁ", "n", "ɛ", "t"),
    "mens": ("m", "ɑ̃"),
    "démens": ("d", "e", "m", "ɑ̃"),
    "déficient": ("d", "e", "f", "i", "s", "j", "ɑ̃"),
    "déficients": ("d", "e", "f", "i", "s", "j", "ɑ̃"),
    "authentiquement": ("o", "t", "ɑ̃", "t", "i", "k", "m", "ɑ̃"),
    "anthropomorphes": ("ɑ̃", "t", "ʁ", "ɔ", "p", "ɔ", "m", "ɔ", "ʁ", "f"),
    "pff": ("p", "f"),
    "pfff": ("p", "f"),
    "brrr": ("b", "ʁ"),
    "hmm": ("m",),
    "hmmm": ("m",),
    "psst": ("p", "s", "t"),
    "barman": ("b", "a", "ʁ", "m", "a", "n"),
    "barmans": ("b", "a", "ʁ", "m", "a", "n"),
    "yes": ("j", "ɛ", "s"),
}

# 2. Case-sensitive tech names, acronyms & famous proper names butchered by eSpeak NG 1.51.
#    Protects French common nouns ("docker" port worker = /dɔkɛʁ/, "pin" pine tree = /pɛ̃/).
ACRONYM_PHONES: dict[str, tuple[str, ...]] = {
    # Vowel-onset acronyms (elidable/liaisable: l'IA, d'EDF, des ONG, un OS)
    "IA": ("i", "a"),
    "UE": ("y", "ø"),
    "UI": ("y", "i"),
    "UX": ("y", "i", "k", "s"),
    "AI": ("a", "i"),
    "AR": ("a", "ɛ", "ʁ"),
    "UK": ("y", "k", "a"),
    "IP": ("i", "p", "e"),
    "IO": ("i", "o"),
    "IT": ("i", "t", "e"),
    "IOS": ("i", "o", "ɛ", "s"),
    "IDE": ("i", "d", "e", "ø"),
    "OK": ("o", "k", "e"),
    "OS": ("o", "ɛ", "s"),
    "ONG": ("o", "ɛ", "n", "ʒ", "e"),
    "ONU": ("o", "n", "y"),
    "OMS": ("o", "ɛ", "m", "ɛ", "s"),
    "OPEP": ("o", "p", "ɛ", "p"),
    "OTAN": ("o", "t", "ɑ̃"),
    "ONNX": ("o", "ɛ", "n", "ɛ", "n", "i", "k", "s"),
    "GGUF": ("ʒ", "e", "ʒ", "e", "y", "ɛ", "f"),
    "UNESCO": ("y", "n", "ɛ", "s", "k", "o"),
    "URSSAF": ("y", "ʁ", "s", "a", "f"),
    "INSEE": ("i", "n", "s", "e"),
    "INRIA": ("i", "n", "ʁ", "j", "a"),
    "INSERM": ("i", "n", "s", "ɛ", "ʁ", "m"),
    "EDF": ("e", "d", "e", "ɛ", "f"),
    "EHPAD": ("e", "p", "a", "d"),
    "ENA": ("e", "n", "a"),
    "ENS": ("ø", "ɛ", "n", "ɛ", "s"),
    "ESA": ("ø", "ɛ", "s", "a"),
    "AFNOR": ("a", "f", "n", "ɔ", "ʁ"),
    "IFOP": ("i", "f", "ɔ", "p"),
    "IGN": ("i", "ʒ", "e", "ɛ", "n"),
    "IUT": ("i", "y", "t", "e"),
    "IRM": ("i", "ɛ", "ʁ", "ɛ", "m"),
    "IVG": ("i", "v", "e", "ʒ", "e"),
    "AVC": ("a", "v", "e", "s", "e"),
    "API": ("a", "p", "e", "i"),
    "ADN": ("a", "d", "e", "ɛ", "n"),
    "ARN": ("a", "ɛ", "ʁ", "ɛ", "n"),
    "AFP": ("a", "ɛ", "f", "p", "e"),
    "ARS": ("a", "ɛ", "ʁ", "ɛ", "s"),
    "ANPE": ("a", "ɛ", "n", "p", "e", "ø"),
    "ASR": ("a", "ɛ", "s", "ɛ", "ʁ"),
    "AWS": ("a", "d", "u", "b", "l", "v", "e", "ɛ", "s"),  # 9 phones: fits bare "AWS" CTC upsample=3 (3x3=9)
    "AMD": ("a", "ɛ", "m", "d", "e"),
    "ARM": ("a", "ɛ", "ʁ", "ɛ", "m"),
    "IBM": ("i", "b", "e", "ɛ", "m"),
    "OCDE": ("o", "s", "e", "d", "e", "ø"),
    "OGM": ("o", "ʒ", "e", "ɛ", "m"),
    "OVH": ("o", "v", "e", "a", "ʃ"),
    "URL": ("y", "ɛ", "ʁ", "ɛ", "l"),
    "USA": ("y", "ɛ", "s", "a"),
    "USB": ("y", "ɛ", "s", "b", "e"),
    "USB-C": ("y", "ɛ", "s", "b", "e", "s", "e"),
    "USB-A": ("y", "ɛ", "s", "b", "e", "a"),
    "EURL": ("ø", "y", "ɛ", "ʁ", "ɛ", "l"),
    # Consonant-letter acronyms whose French letter names start with a vowel sound (non-elided: le RER, la SNCF)
    "SNCF": ("ɛ", "s", "ɛ", "n", "s", "e", "ɛ", "f"),
    "RATP": ("ɛ", "ʁ", "a", "t", "e", "p", "e"),
    "RGPD": ("ɛ", "ʁ", "ʒ", "e", "p", "e", "d", "e"),
    "RER": ("ɛ", "ʁ", "ø", "ɛ", "ʁ"),
    "RSA": ("ɛ", "ʁ", "ɛ", "s", "a"),
    "RH": ("ɛ", "ʁ", "a", "ʃ"),
    "HR": ("a", "ʃ", "ɛ", "ʁ"),
    "HLM": ("a", "ʃ", "ɛ", "l", "ɛ", "m"),
    "HTML": ("a", "ʃ", "t", "e", "ɛ", "m", "ɛ", "l"),
    "HTTP": ("a", "ʃ", "t", "e", "t", "e", "p", "e"),
    "HTTPS": ("a", "ʃ", "t", "e", "t", "e", "p", "e", "ɛ", "s"),
    "HEC": ("a", "ʃ", "ø", "s", "e"),
    "FBI": ("ɛ", "f", "b", "e", "i"),
    "FMI": ("ɛ", "f", "ɛ", "m", "i"),
    "FAQ": ("ɛ", "f", "a", "k", "y"),
    "LLM": ("ɛ", "l", "ɛ", "l", "ɛ", "m"),
    "LED": ("l", "ɛ", "d"),
    "MEDEF": ("m", "e", "d", "ɛ", "f"),
    "NSA": ("ɛ", "n", "ɛ", "s", "a"),
    "NASA": ("n", "a", "z", "a"),
    "NATO": ("n", "a", "t", "o"),
    "SAV": ("ɛ", "s", "a", "v", "e"),
    "SDK": ("ɛ", "s", "d", "e", "k", "a"),
    "SMS": ("ɛ", "s", "ɛ", "m", "ɛ", "s"),
    "SPA": ("ɛ", "s", "p", "e", "a"),
    "SQL": ("ɛ", "s", "k", "y", "ɛ", "l"),
    "SSD": ("ɛ", "s", "ɛ", "s", "d", "e"),
    "SSH": ("ɛ", "s", "ɛ", "s", "a", "ʃ"),
    "SSL": ("ɛ", "s", "ɛ", "s", "ɛ", "l"),
    "SMIC": ("s", "m", "i", "k"),
    "SARL": ("ɛ", "s", "a", "ɛ", "ʁ", "ɛ", "l"),
    "SASU": ("s", "a", "z", "y"),
    "SCI": ("ɛ", "s", "s", "e", "i"),
    "XML": ("i", "k", "s", "ɛ", "m", "ɛ", "l"),
    "XR": ("i", "k", "s", "ɛ", "ʁ"),
    "XL": ("i", "k", "s", "ɛ", "l"),
    "XS": ("i", "k", "s", "ɛ", "s"),
    # Consonant-onset acronyms
    "VIP": ("v", "e", "i", "p", "e"),
    "VR": ("v", "e", "ɛ", "ʁ"),
    "VTC": ("v", "e", "t", "e", "s", "e"),
    "VIH": ("v", "e", "i", "a", "ʃ"),
    "CEO": ("s", "e", "ø", "o"),
    "CTO": ("s", "e", "t", "e", "o"),
    "CFO": ("s", "e", "ɛ", "f", "o"),
    "CIA": ("s", "e", "i", "a"),
    "CNI": ("s", "e", "ɛ", "n", "i"),
    "CNIL": ("k", "n", "i", "l"),
    "CNRS": ("s", "e", "ɛ", "n", "ɛ", "ʁ", "ɛ", "s"),
    "CPAM": ("s", "e", "p", "e", "a", "ɛ", "m"),
    "CROUS": ("k", "ʁ", "u", "s"),
    "CAF": ("k", "a", "f"),
    "CDI": ("s", "e", "d", "e", "i"),
    "CDD": ("s", "e", "d", "e", "d", "e"),
    "CDG": ("s", "e", "d", "e", "ʒ", "e"),
    "CGU": ("s", "e", "ʒ", "e", "y"),
    "CGV": ("s", "e", "ʒ", "e", "v", "e"),
    "CGT": ("s", "e", "ʒ", "e", "t", "e"),
    "CFDT": ("s", "e", "ɛ", "f", "d", "e", "t", "e"),
    "CHU": ("s", "e", "a", "ʃ", "y"),
    "CLI": ("s", "e", "ɛ", "l", "i"),
    "CPU": ("s", "e", "p", "e", "y"),
    "CSE": ("s", "e", "ɛ", "s", "ø"),
    "CSS": ("s", "e", "ɛ", "s", "ɛ", "s"),
    "CSV": ("s", "e", "ɛ", "s", "v", "e"),
    "CV": ("s", "e", "v", "e"),
    "BD": ("b", "e", "d", "e"),
    "BCE": ("b", "e", "s", "e", "ø"),
    "BNP": ("b", "e", "ɛ", "n", "p", "e"),
    "BTP": ("b", "e", "t", "e", "p", "e"),
    "DJ": ("d", "i", "d", "ʒ", "e"),
    "DPE": ("d", "e", "p", "e", "ø"),
    "DPO": ("d", "e", "p", "e", "o"),
    "DRH": ("d", "e", "ɛ", "ʁ", "a", "ʃ"),
    "DVD": ("d", "e", "v", "e", "d", "e"),
    "GDF": ("ʒ", "e", "d", "e", "ɛ", "f"),
    "GCP": ("ʒ", "e", "s", "e", "p", "e"),
    "GES": ("ʒ", "e", "ø", "ɛ", "s"),
    "GIE": ("ʒ", "e", "i", "ø"),
    "GPS": ("ʒ", "e", "p", "e", "ɛ", "s"),
    "GPU": ("ʒ", "e", "p", "e", "y"),
    "JO": ("ʒ", "i", "o"),
    "JSON": ("d", "ʒ", "e", "z", "ɔ", "n"),
    "JT": ("ʒ", "i", "t", "e"),
    "KGB": ("k", "a", "ʒ", "e", "b", "e"),
    "KO": ("k", "a", "o"),
    "PC": ("p", "e", "s", "e"),
    "PDF": ("p", "e", "d", "e", "ɛ", "f"),
    "PDG": ("p", "e", "d", "e", "ʒ", "e"),
    "PIB": ("p", "e", "i", "b", "e"),
    "PIN": ("p", "i", "n"),
    "PNB": ("p", "e", "ɛ", "n", "b", "e"),
    "PME": ("p", "e", "ɛ", "m", "ø"),
    "PMI": ("p", "e", "ɛ", "m", "i"),
    "QCM": ("k", "y", "s", "e", "ɛ", "m"),
    "QG": ("k", "y", "ʒ", "e"),
    "QR": ("k", "y", "ɛ", "ʁ"),
    "RAM": ("ʁ", "a", "m"),
    "TER": ("t", "e", "ø", "ɛ", "ʁ"),
    "TGV": ("t", "e", "ʒ", "e", "v", "e"),
    "TI": ("t", "e", "i"),
    "TNT": ("t", "e", "ɛ", "n", "t", "e"),
    "TTS": ("t", "e", "t", "e", "ɛ", "s"),
    "TV": ("t", "e", "v", "e"),
    "TVA": ("t", "e", "v", "e", "a"),
    "ZAC": ("z", "a", "k"),
    "ZFE": ("z", "ɛ", "d", "ɛ", "f", "ø"),
    "ZUP": ("z", "y", "p"),
}

PROPER_NAME_OVERRIDES: dict[str, tuple[str, ...]] = {
    # French 'th' proper names & places mangled by eSpeak NG's (en) fallback
    "Agathe": ("a", "ɡ", "a", "t"),
    "Arthur": ("a", "ʁ", "t", "y", "ʁ"),
    "Mathilde": ("m", "a", "t", "i", "l", "d"),
    "Nathan": ("n", "a", "t", "ɑ̃"),
    "Jonathan": ("ʒ", "ɔ", "n", "a", "t", "ɑ̃"),
    "Élisabeth": ("e", "l", "i", "z", "a", "b", "ɛ", "t"),
    "Elisabeth": ("e", "l", "i", "z", "a", "b", "ɛ", "t"),
    "Édith": ("e", "d", "i", "t"),
    "Edith": ("e", "d", "i", "t"),
    "Judith": ("ʒ", "y", "d", "i", "t"),
    "Marthe": ("m", "a", "ʁ", "t"),
    "Berthe": ("b", "ɛ", "ʁ", "t"),
    "Ruth": ("ʁ", "y", "t"),
    "Thaddée": ("t", "a", "d", "e"),
    "Barthélemy": ("b", "a", "ʁ", "t", "e", "l", "m", "i"),
    "Clothilde": ("k", "l", "ɔ", "t", "i", "l", "d"),
    "Berthelot": ("b", "ɛ", "ʁ", "t", "ə", "l", "o"),
    "Béthanie": ("b", "e", "t", "a", "n", "i"),
    "Mathias": ("m", "a", "t", "j", "a", "s"),
    "Mathis": ("m", "a", "t", "i", "s"),
    "Nathaniel": ("n", "a", "t", "a", "n", "j", "ɛ", "l"),
    "Anthony": ("ɑ̃", "t", "ɔ", "n", "i"),
    "Carthage": ("k", "a", "ʁ", "t", "a", "ʒ"),
    "Corinthe": ("k", "ɔ", "ʁ", "ɛ̃", "t"),
    "Éthiopie": ("e", "t", "j", "ɔ", "p", "i"),
    "Goliath": ("ɡ", "ɔ", "l", "j", "a", "t"),
    "Léviathan": ("l", "e", "v", "j", "a", "t", "ɑ̃"),
    "Belzébuth": ("b", "ɛ", "l", "z", "e", "b", "y", "t"),
    "Mithra": ("m", "i", "t", "ʁ", "a"),
    "Ethan": ("e", "t", "a", "n"),
    "Ethernet": ("e", "t", "ɛ", "ʁ", "n", "ɛ", "t"),
    "Goethe": ("ɡ", "ø", "t"),
    "Beethoven": ("b", "e", "t", "ɔ", "v", "ɛ", "n"),
    # French Saint-<vowel> places whose eSpeak pronunciation needs explicit /t/ liaison & exact phones
    "Saint-Exupéry": ("s", "ɛ̃", "t", "ɛ", "ɡ", "z", "y", "p", "e", "ʁ", "i"),
    "Saint-Omer": ("s", "ɛ̃", "t", "ɔ", "m", "ɛ", "ʁ"),
    "Saint-Ouen": ("s", "ɛ̃", "t", "w", "ɛ̃"),
    # Countries & famous historical/scientific/international names mangled as French -er /e/ or UK /ə/
    "Danemark": ("d", "a", "n", "m", "a", "ʁ", "k"),
    "Jupiter": ("ʒ", "y", "p", "i", "t", "ɛ", "ʁ"),
    "Lucifer": ("l", "y", "s", "i", "f", "ɛ", "ʁ"),
    "Hitler": ("i", "t", "l", "ɛ", "ʁ"),
    "Luther": ("l", "y", "t", "ɛ", "ʁ"),
    "Euler": ("ø", "l", "ɛ", "ʁ"),
    "Kepler": ("k", "e", "p", "l", "ɛ", "ʁ"),
    "Schiller": ("ʃ", "i", "l", "ɛ", "ʁ"),
    "Mahler": ("m", "a", "l", "ɛ", "ʁ"),
    "Weber": ("v", "e", "b", "ɛ", "ʁ"),
    "Faber": ("f", "a", "b", "ɛ", "ʁ"),
    "Federer": ("f", "e", "d", "e", "ʁ", "ɛ", "ʁ"),
    "Schumacher": ("ʃ", "u", "m", "a", "k", "ɛ", "ʁ"),
    "Müller": ("m", "y", "l", "ɛ", "ʁ"),
    "Meyer": ("m", "ɛ", "j", "ɛ", "ʁ"),
    "Keller": ("k", "ɛ", "l", "ɛ", "ʁ"),
    "Schneider": ("ʃ", "n", "a", "j", "d", "ɛ", "ʁ"),
    "Fischer": ("f", "i", "ʃ", "ɛ", "ʁ"),
    "Richter": ("ʁ", "i", "ʃ", "t", "ɛ", "ʁ"),
    "Bauer": ("b", "a", "w", "ɛ", "ʁ"),
    "Nasser": ("n", "a", "s", "ɛ", "ʁ"),
    "Shakespeare": ("ʃ", "ɛ", "k", "s", "p", "i", "ʁ"),
    "Walter": ("v", "a", "l", "t", "ɛ", "ʁ"),
    "Peter": ("p", "i", "t", "œ", "ʁ"),
    "Christopher": ("k", "ʁ", "i", "s", "t", "ɔ", "f", "œ", "ʁ"),
    "Alexander": ("a", "l", "ɛ", "k", "s", "ɑ̃", "d", "ɛ", "ʁ"),
    "Oliver": ("ɔ", "l", "i", "v", "œ", "ʁ"),
    "Miller": ("m", "i", "l", "œ", "ʁ"),
    "Turner": ("t", "œ", "ʁ", "n", "œ", "ʁ"),
    "Parker": ("p", "a", "ʁ", "k", "œ", "ʁ"),
    "Baker": ("b", "ɛ", "k", "œ", "ʁ"),
    "Walker": ("w", "ɔ", "l", "k", "œ", "ʁ"),
    "Cooper": ("k", "u", "p", "œ", "ʁ"),
    "Foster": ("f", "ɔ", "s", "t", "œ", "ʁ"),
    "Butler": ("b", "œ", "t", "l", "œ", "ʁ"),
    "Hunter": ("œ", "n", "t", "œ", "ʁ"),
    "Fisher": ("f", "i", "ʃ", "œ", "ʁ"),
    "Kramer": ("k", "ʁ", "a", "m", "ɛ", "ʁ"),
    "Spencer": ("s", "p", "ɛ", "n", "s", "œ", "ʁ"),
}

LOANWORDS_CASED: dict[str, tuple[str, ...]] = {
    **ACRONYM_PHONES,
    **PROPER_NAME_OVERRIDES,
    "Docker": ("d", "ɔ", "k", "œ", "ʁ"),
    "React": ("ʁ", "i", "a", "k", "t"),
}

# Genuine English 'th' words (or silent-th French 'asthme'/'isthme') that must NEVER be
# rewritten by the teacher's general (en) 'th -> t' French rescue hook.
ENGLISH_TH_ALLOWLIST: frozenset[str] = frozenset({
    "asthme", "asthmes", "asthmatique", "asthmatiques", "isthme", "isthmes",
    "goth", "goths", "ostrogoth", "ostrogoths", "wisigoth", "wisigoths",
    "thriller", "thrillers", "bluetooth", "smoothie", "smoothies", "github",
    "penthouse", "penthouses", "guesthouse", "lighthouse", "sweetheart",
    "smith", "keith", "commonwealth", "death", "plymouth", "portsmouth", "bournemouth",
    "southwark", "southampton", "heathrow", "goldsmith", "sutherland", "rutherford", "dartmouth",
    "thompson", "thomson", "thames", "thatcher", "heath", "heather", "mathew", "matthew", "timothy",
    "thread", "threads", "three", "through", "length", "width", "depth", "strength", "bandwidth",
    "birthday", "healthy", "thanksgiving",
    "gothic", "stealth", "wealth", "wrath", "health", "breath", "earth", "north", "south",
    "think", "thing", "things", "with", "this", "that", "the", "there", "they", "them",
    "then", "than", "both", "month", "months", "mouth", "youth", "truth", "faith", "path",
    "bath", "worth", "growth", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
    "tenth", "nothing", "something", "everything", "anything", "other", "another",
    "mother", "father", "brother", "together", "weather", "whether", "rather", "either",
    "neither", "further", "gather", "feather", "leather", "bother", "author", "authority",
})

# French adjective contexts where "prompt" is pronounced /p ʁ ɔ̃/ (never AI loanword /p ʁ ɔ m p t/).
# NOTE: "à" is deliberately excluded from _PROMPT_FR_ADJ_NEXT so "Un prompt à tester" stays /pʁɔmpt/,
# while "il est prompt à réagir" is caught by _PROMPT_FR_ADJ_PREV!
_PROMPT_FR_ADJ_NEXT: frozenset[str] = frozenset({
    "rétablissement", "retour", "secours", "succès", "règlement", "départ", "jugement", "geste", "réflexe", "mouvement",
})
_PROMPT_FR_ADJ_PREV: frozenset[str] = frozenset({
    "est", "était", "fut", "sera", "être", "sois", "sont", "semble", "paraît",
    "très", "trop", "si", "fort", "plus", "moins", "peu", "aussi", "toujours",
})
_CCTLD_POINT_PHONES: dict[str, tuple[str, ...]] = {
    "FR": ("ɛ", "f", "ɛ", "ʁ"),
    "UK": ("y", "k", "a"),
    "CH": ("s", "e", "a", "ʃ"),
    "BE": ("b", "e", "ø"),
    "DE": ("d", "e", "ø"),
    "CA": ("s", "e", "a"),
    "IO": ("i", "o"),
    "EU": ("ø", "y"),
    "AI": ("a", "i"),
    "TV": ("t", "e", "v", "e"),
    "IT": ("i", "t", "e"),
    "ES": ("ø", "ɛ", "s"),
    "NL": ("ɛ", "n", "ɛ", "l"),
    "JP": ("ʒ", "i", "p", "e"),
}
_NO_ACRONYM_CLITIC_PREFIXES: tuple[str, ...] = ("j'", "n'", "m'", "t'", "s'", "c'")
_HYPHEN_PREFIX_PHONES: dict[str, tuple[str, ...]] = {
    "anti": ("ɑ̃", "t", "i"),
    "auto": ("o", "t", "o"),
    "bio": ("b", "j", "o"),
    "co": ("k", "o"),
    "crypto": ("k", "ʁ", "i", "p", "t", "o"),
    "cyber": ("s", "i", "b", "ɛ", "ʁ"),
    "éco": ("e", "k", "o"),
    "ex": ("ɛ", "k", "s"),
    "géo": ("ʒ", "e", "o"),
    "hyper": ("i", "p", "ɛ", "ʁ"),
    "inter": ("ɛ̃", "t", "ɛ", "ʁ"),
    "intra": ("ɛ̃", "t", "ʁ", "a"),
    "macro": ("m", "a", "k", "ʁ", "o"),
    "méta": ("m", "e", "t", "a"),
    "micro": ("m", "i", "k", "ʁ", "o"),
    "mini": ("m", "i", "n", "i"),
    "multi": ("m", "y", "l", "t", "i"),
    "néo": ("n", "e", "o"),
    "non": ("n", "ɔ̃"),
    "post": ("p", "ɔ", "s", "t"),
    "pré": ("p", "ʁ", "e"),
    "pro": ("p", "ʁ", "o"),
    "proto": ("p", "ʁ", "o", "t", "o"),
    "pseudo": ("p", "s", "ø", "d", "o"),
    "semi": ("s", "ə", "m", "i"),
    "sous": ("s", "u"),
    "super": ("s", "y", "p", "ɛ", "ʁ"),
    "sur": ("s", "y", "ʁ"),
    "télé": ("t", "e", "l", "e"),
    "trans": ("t", "ʁ", "ɑ̃", "s"),
}

# 3. Noun-vs-Verb -er anglicisms:
#    - After a nominal determiner/adjective -> noun /œ ʁ/
#    - After a verbal auxiliary/preposition -> infinitive French verb /e/ (avoids eSpeak UK /ə/!)
LOANWORDS_NOUN_VERB: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "booster":  (("b", "u", "s", "t", "œ", "ʁ"), ("b", "u", "s", "t", "e")),
    "spoiler":  (("s", "p", "ɔ", "j", "l", "œ", "ʁ"), ("s", "p", "ɔ", "j", "l", "e")),
    "teaser":   (("t", "i", "z", "œ", "ʁ"), ("t", "i", "z", "e")),
    "streamer": (("s", "t", "ʁ", "i", "m", "œ", "ʁ"), ("s", "t", "ʁ", "i", "m", "e")),
    "tracker":  (("t", "ʁ", "a", "k", "œ", "ʁ"), ("t", "ʁ", "a", "k", "e")),
    "designer": (("d", "i", "z", "a", "j", "n", "œ", "ʁ"), ("d", "i", "z", "a", "j", "n", "e")),
    "hacker":   (("a", "k", "œ", "ʁ"), ("a", "k", "e")),
    "squatter": (("s", "k", "w", "a", "t", "œ", "ʁ"), ("s", "k", "w", "a", "t", "e")),
}
_VERBAL_PREV_WORDS: frozenset[str] = frozenset({
    "va", "vais", "vas", "allons", "allez", "vont", "allait", "allaient",
    "peut", "peux", "pouvons", "pouvez", "peuvent", "pourrait", "pourraient",
    "veut", "veux", "voulons", "voulez", "veulent", "voudrait",
    "doit", "dois", "devons", "devez", "doivent", "devrait",
    "faut", "sait", "sais", "aime", "adore", "préfère", "commence", "continue",
    "pour", "sans", "de", "à", "pas", "jamais", "plus", "mieux", "bien", "vite", "toujours",
    "te", "me", "le", "la", "les", "vous", "nous", "se",
})

_NOMINAL_PREV_WORDS: frozenset[str] = frozenset({
    "le", "la", "l'", "un", "une", "les", "des", "du", "au", "aux",
    "ce", "cet", "cette", "ces", "mon", "ton", "son", "notre", "votre", "leur",
    "bon", "bonne", "grand", "grande", "petit", "petite", "nouveau", "nouvelle",
    "vrai", "vraie", "ancien", "ancienne", "jeune", "meilleur", "meilleure", "gros", "grosse",
    "premier", "dernier", "super", "mini", "aucun", "chaque",
})

# Elided French clitic prefixes -> phone prefix attached by eSpeak to the following word span
_ELIDED_CLITICS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("jusqu'", ("ʒ", "y", "s", "k")),
    ("lorsqu'", ("l", "ɔ", "ʁ", "s", "k")),
    ("puisqu'", ("p", "y", "i", "s", "k")),
    ("quoiqu'", ("k", "w", "a", "k")),
    ("qu'", ("k",)),
    ("d'", ("d",)),
    ("l'", ("l",)),
    ("n'", ("n",)),
    ("s'", ("s",)),
    ("m'", ("m",)),
    ("t'", ("t",)),
    ("j'", ("ʒ",)),
    ("c'", ("s",)),
)

# ---------------------------------------------------------------------------
# Helpers: Wiktionary / Lexique383 parsing + selective consensus policy
# ---------------------------------------------------------------------------


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    if part.exists():
        part.unlink()
    req = urllib.request.Request(url, headers={"User-Agent": "tiny-voca/0.2"})
    with urllib.request.urlopen(req, timeout=180) as resp, part.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    os.replace(part, dest)
    return dest


def _lexique_phon_to_phones(code: str) -> tuple[str, ...] | None:
    out: list[str] = []
    for ch in code.strip():
        m = _LEXIQUE_TO_IPA.get(ch)
        if m is None:
            return None
        out.append(m)
    return tuple(out) if out else None


def wikt_ipa_to_tv_split(ipa_str: str) -> tuple[str, ...] | None:
    """Parse Wiktionary ``fr_FR.txt`` IPA string into 37-phone inventory with split ``t ʃ`` / ``d ʒ``."""
    s = (
        ipa_str.strip()
        .strip("/")
        .replace("ˈ", "")
        .replace("ˌ", "")
        .replace("ː", "")
        .replace("‿", "")
        .replace(".", "")
        .replace("ʼ", "")
    )
    s = s.replace("g", "ɡ").replace("ɑ", "a").replace("ɥ", "y")
    out: list[str] = []
    i = 0
    while i < len(s):
        if i + 1 < len(s) and s[i + 1] == "\u0303":
            tok = s[i : i + 2]
            if tok == "a\u0303":
                tok = "ɑ̃"
            if tok not in PHONE_SET:
                return None
            out.append(tok)
            i += 2
            continue
        ch = s[i]
        if ch in PHONE_SET:
            out.append(ch)
        elif ch == "r":
            out.append("ʁ")
        elif ch == " ":
            pass
        else:
            return None
        i += 1
    return tuple(out) if out else None


def _archi(phones: list[str] | tuple[str, ...]) -> list[str]:
    return [_ARCHI_FOLD.get(p, p) for p in phones]


def _has_3c_cluster(phones: list[str] | tuple[str, ...]) -> bool:
    run = 0
    for p in phones:
        if p in _CONSONANT_SET:
            run += 1
            if run >= 3:
                return True
        else:
            run = 0
    return False


def should_accept_consensus_patch(
    word: str,
    orig: list[str],
    cons: tuple[str, ...],
    cgrams: frozenset[str],
) -> bool:
    """Return True iff replacing ``orig`` with Lexique383==Wiktionary ``cons`` belongs to
    one of the 6 empirically validated winning categories on ``fr5v`` (Helium audit):
      1. ``ɔ -> o``, ``o -> ɔ``, ``ø -> œ``, ``œ -> ø``
      2. ``e -> ɛ`` on non-verb nouns/adjectives (NEVER verbs ending in ``-ai``)
      3. ``schwa-3c`` (inserts ``ə`` ONLY to break a CCC cluster, or drops spurious internal ``ə`` like ``médecin``)
      4. True non-timbre lexical error (e.g. ``rien`` /ʁjɛ̃/), EXCLUDING optional ``schwa-2c``,
         ``ɛ -> e`` harmonization, and ``i -> i j`` glides.
    """
    cons_l = list(cons)
    if orig == cons_l:
        return False

    # Case A: Same-length substitutions -> inspect every differing position
    if len(orig) == len(cons_l):
        diffs = [(a, b) for a, b in zip(orig, cons_l) if a != b]
        # Reject pure ɛ -> e harmonization (wav2vec2 prefers eSpeak ɛ on fr5v)
        if all(a == "ɛ" and b == "e" for a, b in diffs):
            return False
        # Reject e -> ɛ on verbs ending in -ai (standard FR -ai/-rai is /e/)
        if any(a == "e" and b == "ɛ" for a, b in diffs) and word.endswith("ai") and (cgrams <= {"VER", "AUX"}):
            return False
        # Accept approved mid-vowel timbre corrections & true lexical fixes
        approved_pairs = {("ɔ", "o"), ("o", "ɔ"), ("ø", "œ"), ("œ", "ø"), ("e", "ɛ")}
        if all(pair in approved_pairs for pair in diffs):
            return True
        # Non-timbre same-length fix (e.g. rien: i -> j, or consonant fixes)
        if _archi(orig) != _archi(cons_l):
            return True
        return False

    # Case B: Length differs by ±1 -> check schwa-3c vs schwa-2c vs i -> i j glide
    if abs(len(orig) - len(cons_l)) == 1:
        # Reject i -> i j glide insertion (eSpeak/wav2vec2 align better on i+V in fr5v)
        if len(cons_l) == len(orig) + 1:
            for k in range(len(cons_l)):
                if cons_l[k] == "j" and k > 0 and cons_l[k - 1] == "i":
                    if cons_l[:k] + cons_l[k + 1 :] == orig:
                        return False
            # Schwa insertion: ONLY accept when orig has a CCC consonant cluster (loi des 3 consonnes)!
            for k in range(len(cons_l)):
                if cons_l[k] == "ə" and cons_l[:k] + cons_l[k + 1 :] == orig:
                    return _has_3c_cluster(orig)
        else:
            # Schwa deletion (e.g. médecin /m e d ə s ɛ̃/ -> /m ɛ d s ɛ̃/ or /m e d s ɛ̃/)
            for k in range(len(orig)):
                if orig[k] == "ə" and orig[:k] + orig[k + 1 :] == cons_l:
                    # Only accept genuine silent medial schwa (not word-final schwa on short words)
                    return 0 < k < len(orig) - 1
    # Check multi-diff cases like médecin (e->ɛ + drop ə)
    orig_no_schwa = [p for p in orig if p != "ə"]
    if len(orig_no_schwa) < len(orig) and _archi(orig_no_schwa) == _archi(cons_l):
        return word in ("médecin", "médecins", "médecine", "médecines")
    return False


V41_OVERRIDES_PATH = Path(__file__).resolve().parent / "g2p_fr_v41_overrides.tsv"
_FR_VOWEL_START_RE = re.compile(r"^[aeiouyàâäæéèêëîïôöœùûüÿh]", re.IGNORECASE)
_LIAISON_PREV_N = frozenset({"un", "mon", "ton", "son", "aucun", "en", "on"})
_LIAISON_PREV_Z = frozenset({
    "les", "des", "ces", "mes", "tes", "ses", "nos", "vos", "leurs", "aux",
    "très", "dans", "sans", "sous", "chez", "deux", "trois", "quelques",
    "grands", "petits", "bons", "beaux", "nouveaux", "vieux", "mauvais", "gros",
})
_NO_PREV_LIAISON_WORDS = frozenset({
    *EXTRA_H_ASPIRE_WORDS,
    "un", "une", "onze", "onzième", "onzièmes", "oui", "ouais", "uhlan", "uhlans",
    "yaourt", "yaourts", "yacht", "yachts", "yoga", "yogas", "yéti", "yétis", "yeti", "yole",
    "high-tech", "home", "homeland", "hotdog", "hotdogs", "hotspot", "hotspots", "hoodie", "hoodies",
    "hardware", "hashtag", "hashtags", "hacker", "hackers", "hacking", "handball", "holding", "holdings",
})


def _restore_prev_liaison(
    symbols: list[str],
    stress: list[int],
    spans: list[tuple[int, int]],
    low_words: list[str],
    w_idx: int,
    stem_low: str,
    target_ph: tuple[str, ...] | list[str],
    pre_len: int,
    h_aspire_re: re.Pattern[str] | None,
) -> tuple[list[str], list[int]]:
    """Restore mandatory French /n/ or /z/ liaison dropped by eSpeak when it switched to (en) on w_idx."""
    if w_idx <= 0 or pre_len > 0 or not target_ph or target_ph[0] not in VOWEL_SET:
        return symbols, stress
    if stem_low in _NO_PREV_LIAISON_WORDS or (h_aspire_re and h_aspire_re.match(stem_low)):
        return symbols, stress
    pa, pb = spans[w_idx - 1]
    a, _ = spans[w_idx]
    if pb >= a or not all(s == SP for s in symbols[pb:a]):
        return symbols, stress
    prev_low = low_words[w_idx - 1]
    prev_seg = symbols[pa:pb]
    if not prev_seg:
        return symbols, stress
    add_phone: str | None = None
    if prev_low in _LIAISON_PREV_N and prev_seg[-1] in ("œ̃", "ɔ̃", "ɑ̃", "ɛ̃"):
        add_phone = "n"
    elif prev_low in _LIAISON_PREV_Z and prev_seg[-1] not in ("z", "s"):
        add_phone = "z"
    if add_phone is not None:
        symbols = symbols[:pb] + [add_phone] + symbols[pb:]
        stress = stress[:pb] + [0] + stress[pb:]
        spans[w_idx - 1] = (pa, pb + 1)
    return symbols, stress


def load_v41_overrides(path: Path | None = None) -> dict[str, tuple[str, ...]]:
    """Load the surgically curated V4.1 word-level teacher override table (TSV)."""
    src = V41_OVERRIDES_PATH if path is None else Path(path)
    if not src.exists():
        return {}
    import csv

    overrides: dict[str, tuple[str, ...]] = {}
    with src.open(encoding="utf-8") as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        for row in rd:
            w = (row.get("word") or "").strip().lower()
            ph_s = (row.get("phones") or "").strip()
            if not w or not ph_s or w in CONSENSUS_BLOCKLIST:
                continue
            phs = tuple(ph_s.split())
            if not all(p in PHONE_SET for p in phs):
                raise ValueError(f"Invalid phone in V4.1 override {w!r}: {phs}")
            overrides[w] = phs
    return overrides


class V4TeacherResources:
    """Loaded once per worker process from cached Lexique383.tsv + Wiktionary fr_FR.txt."""

    def __init__(
        self,
        consensus: dict[str, tuple[tuple[str, ...], frozenset[str]]],
        h_aspire_words: list[tuple[str, str, str, str]],
        h_aspire_re: re.Pattern[str],
        v41_overrides: dict[str, tuple[str, ...]] | None = None,
    ) -> None:
        self.consensus = consensus
        self.h_aspire_words = h_aspire_words  # (word, cgram, genre, nombre)
        self.h_aspire_re = h_aspire_re
        self.v41_overrides = {} if v41_overrides is None else v41_overrides

    @classmethod
    def load(cls, cache_dir: Path | None = None, download: bool = False) -> "V4TeacherResources":
        if cache_dir is None:
            cache_dir = Path(__file__).resolve().parents[1] / "data/raw_g2p_fr"
        lex_path = cache_dir / "Lexique383.tsv"
        ipa_path = cache_dir / "fr_FR.txt"
        if download:
            _download(LEXIQUE_URL, lex_path)
            _download(IPADICT_FR_URL, ipa_path)
        if not lex_path.exists() or not ipa_path.exists():
            raise FileNotFoundError(
                f"V4 teacher lexicons missing in {cache_dir}: lex={lex_path.exists()}, ipa={ipa_path.exists()}"
            )

        ipa_primary: dict[str, tuple[str, ...]] = {}
        wikt_h_aspire: set[str] = set()
        if ipa_path.exists():
            with ipa_path.open(encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if "\t" not in line:
                        continue
                    w, p = line.rstrip("\n").split("\t", 1)
                    p0 = p.split(",")[0].strip().strip("/")
                    wl = w.lower()
                    if p0.startswith("ʼ") and " " not in wl and "-" not in wl and wl.startswith("h"):
                        wikt_h_aspire.add(wl)
                    tv = wikt_ipa_to_tv_split(p0)
                    if tv:
                        ipa_primary[wl] = tv

        lex: dict[str, list] = {}
        if lex_path.exists():
            with lex_path.open(encoding="utf-8", errors="ignore") as f:
                hdr = f.readline().rstrip("\n").split("\t")
                io, ip = hdr.index("ortho"), hdr.index("phon")
                ifreq = hdr.index("freqlivres") if "freqlivres" in hdr else hdr.index("freqfilms2")
                icg, ig, inb = hdr.index("cgram"), hdr.index("genre"), hdr.index("nombre")
                for line in f:
                    c = line.rstrip("\n").split("\t")
                    if len(c) <= max(io, ip, ifreq, icg, ig, inb):
                        continue
                    w = c[io].strip().lower()
                    if not re.fullmatch(r"[a-zà-öø-ÿœ]{3,26}", w):
                        continue
                    ph = _lexique_phon_to_phones(c[ip])
                    if not ph:
                        continue
                    try:
                        fr = float(c[ifreq] or 0.0)
                    except ValueError:
                        fr = 0.0
                    rec = lex.setdefault(w, [0.0, set(), set(), "", ""])
                    if fr >= rec[0]:
                        rec[0] = fr
                        if c[icg] in ("NOM", "ADJ") and c[ig] in ("m", "f") and c[inb] in ("s", "p"):
                            rec[3], rec[4] = c[ig], c[inb]
                    rec[1].add(ph)
                    rec[2].add(c[icg])

        consensus: dict[str, tuple[tuple[str, ...], frozenset[str]]] = {}
        for w, (fr, phs, cgs, _g, _nb) in lex.items():
            if len(phs) == 1 and w not in CONSENSUS_BLOCKLIST and w in ipa_primary:
                lph = next(iter(phs))
                if lph == ipa_primary[w]:
                    consensus[w] = (lph, frozenset(cgs))
        if len(consensus) < 50_000:
            raise RuntimeError(f"V4 consensus lexicon unexpectedly small ({len(consensus)} < 50,000)")

        # Curated h-aspiré words with explicit genre/nombre for clean template generation
        h_aspire_words: list[tuple[str, str, str, str]] = []
        h_aspire_all: set[str] = set(EXTRA_H_ASPIRE_WORDS)
        for w in sorted(wikt_h_aspire):
            if w in H_ASPIRE_DROP:
                continue
            rec = lex.get(w)
            if rec is None:
                continue
            fr, _phs, cgs, g, nb = rec
            if fr >= 0.5 and ({"NOM", "ADJ"} & cgs):
                h_aspire_all.add(w)
                if "NOM" in cgs and g in ("m", "f") and nb in ("s", "p"):
                    h_aspire_words.append((w, "NOM", g, nb))
                elif "ADJ" in cgs and g in ("m", "f") and nb in ("s", "p"):
                    h_aspire_words.append((w, "ADJ", g, nb))

        # Regex matching any curated h-aspiré word (excluding compound dix-huitième / vingt-huit!)
        sorted_h = sorted(h_aspire_all - H_ASPIRE_DROP, key=len, reverse=True)
        h_re = re.compile(r"(?<!-)\b(?:" + "|".join(re.escape(w) for w in sorted_h) + r")\b", re.IGNORECASE)
        v41_overrides = load_v41_overrides()
        return cls(consensus=consensus, h_aspire_words=h_aspire_words, h_aspire_re=h_re, v41_overrides=v41_overrides)


def _place_stress(phones: tuple[str, ...] | list[str], st_max: int) -> list[int]:
    """Place primary stress ``st_max`` on the last vowel (oxytonic French stress rule)."""
    out = [0] * len(phones)
    if st_max <= 0:
        return out
    for idx in range(len(phones) - 1, -1, -1):
        if phones[idx] in VOWEL_SET and phones[idx] != "ə":
            out[idx] = st_max
            return out
    for idx in range(len(phones) - 1, -1, -1):
        if phones[idx] in VOWEL_SET:
            out[idx] = st_max
            return out
    return out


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


def _strip_elided_clitic(word: str, span_phones: list[str]) -> tuple[str, int]:
    """Detach an elided French clitic (l'époque -> ('époque', 1)) if its phone prefix matches."""
    wl = word.lower().replace("’", "'").replace("‘", "'")
    for clitic, cphones in _ELIDED_CLITICS:
        if wl.startswith(clitic) and len(wl) > len(clitic) + 1:
            n_pre = len(cphones)
            if len(span_phones) > n_pre and tuple(span_phones[:n_pre]) == cphones:
                return word[len(clitic) :], n_pre
    return word, 0


def canonicalize_affricates(symbols: list[str], stress: list[int]) -> tuple[list[str], list[int]]:
    """Split residual ``tʃ`` / ``dʒ`` tokens into standard two-phone ``t ʃ`` / ``d ʒ``."""
    if "tʃ" not in symbols and "dʒ" not in symbols:
        return symbols, stress
    out_s: list[str] = []
    out_st: list[int] = []
    for sym, st in zip(symbols, stress):
        if sym == "tʃ":
            out_s.extend(("t", "ʃ"))
            out_st.extend((0, st))
        elif sym == "dʒ":
            out_s.extend(("d", "ʒ"))
            out_st.extend((0, st))
        else:
            out_s.append(sym)
            out_st.append(st)
    return out_s, out_st


_KEEP_DOUBLE_J_RE = re.compile(r"(?:y|ill)i(?:ons|ez)$")


def _clean_impossible_word_clusters(
    symbols: list[str],
    stress: list[int],
    norm_words: list[str] | None = None,
) -> tuple[list[str], list[int]]:
    """Eliminate phonologically impossible French clusters emitted by eSpeak NG 1.51:
      - word-final ``s z -> s`` (plural ``-ses/-ces`` liaison bug: ``russes émotionnelles`` -> /ʁ y s z/)
      - impossible post-consonantal ``w ʁ -> u ʁ`` (``jouerai`` /ʒ w ʁ e/ -> /ʒ u ʁ e/, never ``wrap`` or ``showroom``)
      - spurious double ``j j -> j``, ``z z -> z``, ``k k -> k``, ``k s s -> k s`` inside non-hyphenated words
        (preserves legitimate French geminates ``t t``, ``l l``, ``ʁ ʁ``, ``m m``, ``stock-car``, ``ex-soldat``, ``transsibérien``).
    """
    spans = _word_spans(symbols)
    has_aligned_words = norm_words is not None and len(spans) == len(norm_words)
    for w_idx in range(len(spans) - 1, -1, -1):
        a, b = spans[w_idx]
        seg = symbols[a:b]
        st_seg = stress[a:b]
        if len(seg) < 2:
            continue
        stem_low = norm_words[w_idx].lower() if has_aligned_words else ""
        is_hyphen = "-" in stem_low
        changed = False
        new_s = list(seg)
        new_st = list(st_seg)

        # 1. Word-final s z -> s (impossible final cluster in French)
        if len(new_s) >= 2 and new_s[-2] == "s" and new_s[-1] == "z":
            new_st[-2] = max(new_st[-2], new_st[-1])
            new_s.pop()
            new_st.pop()
            changed = True

        # 2. Impossible post-consonantal w ʁ -> u ʁ (future/conditional -ouerai verbs; never 'wrap' or 'showroom')
        if (not has_aligned_words) or ("ouer" in stem_low):
            for k in range(1, len(new_s) - 1):
                if new_s[k] == "w" and new_s[k + 1] == "ʁ" and new_s[k - 1] not in VOWEL_SET:
                    new_s[k] = "u"
                    changed = True

        # 3. Spurious double j j / z z / k k / k s s inside a simple non-hyphenated word
        if has_aligned_words and not is_hyphen:
            out_s: list[str] = []
            out_st: list[int] = []
            for p, s_val in zip(new_s, new_st):
                if out_s and (
                    (p == "j" and out_s[-1] == "j" and not _KEEP_DOUBLE_J_RE.search(stem_low))
                    or (p == "z" and out_s[-1] == "z")
                    or (p == "k" and out_s[-1] == "k")
                    or (p == "s" and out_s[-1] == "s" and len(out_s) >= 2 and out_s[-2] == "k")
                ):
                    out_st[-1] = max(out_st[-1], s_val)
                    changed = True
                    continue
                out_s.append(p)
                out_st.append(s_val)
            new_s, new_st = out_s, out_st

        if changed:
            symbols = symbols[:a] + new_s + symbols[b:]
            stress = stress[:a] + new_st + stress[b:]
    return symbols, stress


def apply_v4_teacher_patches(
    raw_norm: str,
    symbols: list[str],
    stress: list[int],
    resources: V4TeacherResources | None,
    downgrade_word_indices: frozenset[int] | None = None,
    liaison_plan: tuple | list | None = None,
    liaison_words: tuple | list | None = None,
    liaison_stats: dict[str, int] | None = None,
) -> tuple[list[str], list[int]]:
    """Apply V4/V5 audited teacher phoneme patches (preserving elisions, liaisons, stress):
      1. Canonicalize affricates (``tʃ -> t ʃ``, ``dʒ -> d ʒ``) & impossible eSpeak clusters
      2. Multiword Latin/foreign locutions (exact word-aligned replacement with ``<sp>``)
      3. Acronyms, proper names, modern rhotic loanwords, POS-guarded ``-er`` & ``prompt``
      4. Curated V4.1 overrides & selective ``Lexique383 == Wiktionary`` consensus fixes
      5. Single authoritative ``fr_liaison_grammar`` boundary enforcement (when ``liaison_plan`` is provided,
         retiring legacy ad-hoc restoration/guessing so there is exactly ONE boundary authority!)
      6. Optional calibrated rhythmic-group stress downgrades (``1 -> 2`` on tight group-internal words).
    """
    has_auth_plan = liaison_plan is not None and liaison_words is not None
    symbols, stress = canonicalize_affricates(symbols, stress)
    norm_words = _NORM_WORDS_RE.findall(raw_norm)
    symbols, stress = _clean_impossible_word_clusters(symbols, stress, norm_words)
    if not norm_words:
        return symbols, stress
    low_words = [w.lower().replace("’", "'").replace("‘", "'") for w in norm_words]
    spans = _word_spans(symbols)
    if len(spans) != len(norm_words):
        if has_auth_plan and liaison_stats is not None:
            liaison_stats["unaligned"] = liaison_stats.get("unaligned", 0) + 1
        return symbols, stress

    # 1. Multiword Latin / foreign locutions (work right-to-left so indices stay valid;
    #    supports elided clitic on the first word, e.g. "l'habeas corpus", "d'open space")
    patched_word_indices: set[int] = set()
    n_w = len(norm_words)
    i = n_w - 1
    while i >= 0:
        matched = False
        for k in (4, 3, 2):
            start_w = i - k + 1
            if start_w < 0:
                continue
            sa0, sb0 = spans[start_w]
            stem0, pre0 = _strip_elided_clitic(norm_words[start_w], symbols[sa0:sb0])
            key = (stem0.lower(), *low_words[start_w + 1 : i + 1])
            target_wphones = _LOCUTION_MULTI_MAP.get(key)
            if target_wphones is None:
                continue
            # Ensure no punctuation sits between the words of the locution
            a0 = sa0 + pre0
            b1 = spans[i][1]
            inter = symbols[a0:b1]
            if any(s not in PHONE_SET and s != SP for s in inter):
                continue
            # Build replacement phones + <sp> + per-word stress (preserving original word stress peaks)
            rep_s: list[str] = []
            rep_st: list[int] = []
            for w_off, wph in enumerate(target_wphones):
                sa, sb = spans[start_w + w_off]
                eff_a = sa + pre0 if w_off == 0 else sa
                st_max = max(stress[eff_a:sb]) if sb > eff_a else 0
                if w_off > 0:
                    rep_s.append(SP)
                    rep_st.append(0)
                rep_s.extend(wph)
                rep_st.extend(_place_stress(wph, st_max))
            symbols = symbols[:a0] + rep_s + symbols[b1:]
            stress = stress[:a0] + rep_st + stress[b1:]
            patched_word_indices.update(range(start_w, i + 1))
            spans = _word_spans(symbols)
            i = start_w - 1
            matched = True
            break
        if not matched:
            i -= 1

    if len(spans) != len(norm_words):
        if has_auth_plan and liaison_stats is not None:
            liaison_stats["unaligned"] = liaison_stats.get("unaligned", 0) + 1
        return symbols, stress

    # 2. Single-word loanwords, curated V4.1 overrides & selective consensus (right-to-left)
    consensus = resources.consensus if resources is not None else {}
    v41_overrides = resources.v41_overrides if resources is not None else {}
    h_aspire_re = resources.h_aspire_re if resources is not None else None
    for w_idx in range(len(norm_words) - 1, -1, -1):
        if w_idx in patched_word_indices:
            continue
        raw_w = norm_words[w_idx]
        a, b = spans[w_idx]
        seg = symbols[a:b]
        stem_w, pre_len = _strip_elided_clitic(raw_w, seg)
        stem_low = stem_w.lower()
        body = seg[pre_len:]
        if not body:
            continue

        target_ph: tuple[str, ...] | None = None
        is_loanword = False
        prev_low_w = low_words[w_idx - 1] if w_idx > 0 else ""
        next_low_w = low_words[w_idx + 1] if w_idx + 1 < len(norm_words) else ""
        is_blocked_acronym_clitic = stem_w in ACRONYM_PHONES and raw_w.lower().startswith(_NO_ACRONYM_CLITIC_PREFIXES)
        if prev_low_w == "point" and stem_w in _CCTLD_POINT_PHONES:
            target_ph = _CCTLD_POINT_PHONES[stem_w]
            is_loanword = True
        elif stem_w in LOANWORDS_CASED and not is_blocked_acronym_clitic:
            target_ph = LOANWORDS_CASED[stem_w]
            is_loanword = True
        elif "-" in stem_w and all(part in ACRONYM_PHONES for part in stem_w.split("-")):
            target_ph = tuple(p for part in stem_w.split("-") for p in ACRONYM_PHONES[part])
            is_loanword = True
        elif "-" in stem_w and len(stem_w.split("-")) == 2 and stem_w.split("-")[0].lower() in _HYPHEN_PREFIX_PHONES and stem_w.split("-")[1] in ACRONYM_PHONES:
            p0, p1 = stem_w.split("-")
            target_ph = _HYPHEN_PREFIX_PHONES[p0.lower()] + ACRONYM_PHONES[p1]
            is_loanword = True
        elif stem_low in ("prompt", "prompts"):
            # Guard French adjective "il est prompt à réagir" / "un prompt rétablissement" / "de prompts secours" (/pʁɔ̃/)
            # while keeping "Un prompt à tester" / "Des prompts techniques" (/pʁɔmpt/).
            if next_low_w in _PROMPT_FR_ADJ_NEXT or prev_low_w in _PROMPT_FR_ADJ_PREV:
                target_ph = ("p", "ʁ", "ɔ̃")
            else:
                target_ph = LOANWORDS_EXACT["prompt"]
            is_loanword = True
        elif stem_low in LOANWORDS_EXACT:
            target_ph = LOANWORDS_EXACT[stem_low]
            is_loanword = True
        elif stem_low in LOANWORDS_NOUN_VERB:
            noun_ph, verb_ph = LOANWORDS_NOUN_VERB[stem_low]
            prev_low = prev_low_w
            prev2_low = low_words[w_idx - 2] if w_idx > 1 else ""
            if pre_len > 0 and raw_w.lower().startswith(("l'", "d'")):
                target_ph = noun_ph
                is_loanword = True
            elif prev_low in ("le", "la", "les") and prev2_low in _VERBAL_PREV_WORDS:
                # Object clitic before infinitive verb: "je vais le tracker", "pour la booster"
                target_ph = verb_ph
                is_loanword = True
            elif prev_low in _NOMINAL_PREV_WORDS:
                target_ph = noun_ph
                is_loanword = True
            elif prev_low in _VERBAL_PREV_WORDS:
                target_ph = verb_ph
                is_loanword = True

        if is_loanword and target_ph is not None:
            if list(target_ph) != body:
                st_max = max(stress[a + pre_len : b]) if b > a + pre_len else 0
                rep_st = _place_stress(target_ph, st_max)
                symbols = symbols[: a + pre_len] + list(target_ph) + symbols[b:]
                stress = stress[: a + pre_len] + rep_st + stress[b:]
            # Legacy ad-hoc boundary edits ONLY when no authoritative v5.3 liaison_plan is supplied
            if not has_auth_plan:
                if stem_w in ACRONYM_PHONES and stem_w[:1] not in "AEIOUY":
                    if w_idx > 0 and pre_len == 0:
                        pa, pb = spans[w_idx - 1]
                        prev_low = low_words[w_idx - 1]
                        prev_seg = symbols[pa:pb]
                        if prev_low in _LIAISON_PREV_N and len(prev_seg) >= 2 and prev_seg[-1] == "n" and prev_seg[-2] in ("œ̃", "ɔ̃", "ɑ̃", "ɛ̃"):
                            symbols = symbols[: pb - 1] + symbols[pb:]
                            stress = stress[: pb - 1] + stress[pb:]
                            spans[w_idx - 1] = (pa, pb - 1)
                        elif prev_low in _LIAISON_PREV_Z and len(prev_seg) >= 2 and prev_seg[-1] == "z":
                            symbols = symbols[: pb - 1] + symbols[pb:]
                            stress = stress[: pb - 1] + stress[pb:]
                            spans[w_idx - 1] = (pa, pb - 1)
                else:
                    symbols, stress = _restore_prev_liaison(symbols, stress, spans, low_words, w_idx, stem_low, target_ph, pre_len, h_aspire_re)
            continue

        # Fix hyphenated compound ordinals ending in -huitième(s) (eSpeak emits /yisjɛm/ instead of /yitjɛm/)
        if stem_low.endswith(("-huitième", "-huitièmes")) and len(body) >= 6 and body[-6:] == ["y", "i", "s", "j", "ɛ", "m"]:
            symbols[b - 4] = "t"
            continue

        # Never apply lowercase dictionary consensus / V4.1 overrides to ALL-CAPS acronyms (e.g. PIN, SPA, TER)
        if stem_w.isupper() and len(stem_w) >= 2:
            continue

        # Curated V4.1 overrides (eSpeak English/th hallucinations, -ent verbs/nouns, final consonants, prefix+s, etc.)
        v41_ph = v41_overrides.get(stem_low)
        if v41_ph is not None:
            liaison_tail: list[str] = []
            if (
                not has_auth_plan
                and w_idx + 1 < len(norm_words)
                and body[-1] == "z"
                and stem_low.endswith(("s", "x", "z"))
                and v41_ph[-1] not in ("s", "z")
            ):
                next_a = spans[w_idx + 1][0]
                between = symbols[b:next_a]
                next_w = low_words[w_idx + 1]
                prev_w = low_words[w_idx - 1] if w_idx > 0 else ""
                is_h_asp = bool(h_aspire_re and h_aspire_re.match(next_w))
                verb_subj = prev_w in ("je", "tu", "me", "te", "se", "ne", "nous", "vous")
                if (
                    all(s == SP for s in between)
                    and _FR_VOWEL_START_RE.match(next_w)
                    and not is_h_asp
                    and not verb_subj
                    and next_w not in ("un", "une", "au", "aux", "à", "en")
                ):
                    liaison_tail = ["z"]
            rep_s = list(v41_ph) + liaison_tail
            if rep_s != body:
                st_max = max(stress[a + pre_len : b]) if b > a + pre_len else 0
                rep_st = _place_stress(v41_ph, st_max) + ([0] * len(liaison_tail))
                symbols = symbols[: a + pre_len] + rep_s + symbols[b:]
                stress = stress[: a + pre_len] + rep_st + stress[b:]
            if not has_auth_plan:
                symbols, stress = _restore_prev_liaison(symbols, stress, spans, low_words, w_idx, stem_low, v41_ph, pre_len, h_aspire_re)
            continue

        # Selective Lexique383 == Wiktionary consensus patch
        rec = consensus.get(stem_low)
        if rec is None:
            continue
        cons_ph, cgrams = rec
        liaison_tail: list[str] = []
        core = body
        if (
            len(body) >= 3
            and body[-1] in ("z", "t", "n", "ʁ")
            and stem_low.endswith(("s", "x", "z", "t", "d", "n", "r"))
            and cons_ph[-1] != body[-1]
            and not (body[-1] == "z" and cons_ph[-1] == "s")
        ):
            if not has_auth_plan:
                liaison_tail = [body[-1]]
            core = body[:-1]
        if should_accept_consensus_patch(stem_low, core, cons_ph, cgrams):
            st_max = max(stress[a + pre_len : b]) if b > a + pre_len else 0
            rep_s = list(cons_ph) + liaison_tail
            rep_st = _place_stress(cons_ph, st_max) + ([0] * len(liaison_tail))
            symbols = symbols[: a + pre_len] + rep_s + symbols[b:]
            stress = stress[: a + pre_len] + rep_st + stress[b:]
            if not has_auth_plan:
                symbols, stress = _restore_prev_liaison(symbols, stress, spans, low_words, w_idx, stem_low, cons_ph, pre_len, h_aspire_re)

    # 2b. Single authoritative v5.3 liaison boundary enforcement & verification!
    if has_auth_plan:
        symbols, stress, l_st = enforce_plan_on_phones(symbols, stress, liaison_words, liaison_plan)
        if liaison_stats is not None:
            for k, v in l_st.items():
                liaison_stats[k] = liaison_stats.get(k, 0) + v

    # 3. Optional calibrated rhythmic-group accentuation (V5): downgrade primary stress 1 -> 2
    #    ONLY on tight group-internal content words (never touches stress 0 on clitics!).
    if downgrade_word_indices:
        final_spans = _word_spans(symbols)
        if len(final_spans) == len(norm_words):
            for w_idx in downgrade_word_indices:
                if 0 <= w_idx < len(final_spans):
                    sa, sb = final_spans[w_idx]
                    for k in range(sa, sb):
                        if stress[k] == 1:
                            stress[k] = 2

    return symbols, stress
