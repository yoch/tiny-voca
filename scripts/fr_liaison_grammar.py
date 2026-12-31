"""Authoritative, Positive Syntactic Modern French Liaison Grammar (Offline G2P Teacher v5.3).

Design paradigm: **POSITIVE SYNTACTIC ALLOWLIST (DEFAULT = FORBID)** with **single-source
boundary ownership** from normalized text -> pre-eSpeak barrier planning -> post-eSpeak
phone-level verification & enforcement.

Hardened by independent tri-panel adversarial audit (Codex + Claude Opus 4.6 + Gemini Carbon):
  - Single unified `_NORM_WORD_RE` (including `Ÿÿ` and curly apostrophes) across all scripts.
  - Strict 37-phone inventory matching `tiny_voca.text.SYMBOLS` (zero `KeyError` risk).
  - General elision decomposition (`lorsqu'on`, `puisqu'ils`, `jusqu'aux`, `jusqu'en`,
    `l'ancien`, `l'excellent`, `qu'aucun`, `d'un`, ...) with explicit prefix-phone propagation.
  - Three-state `OnsetLexicon` (`VOWEL_ONSET` / `DISJUNCTIVE` / `CONSONANT` / `UNKNOWN_H`)
    covering `h aspiré`, `h muet` (with plural/feminine inflection rescue), `y+vowel` glides,
    ALL-CAPS casing/acronyms (`ONZE`, `ÉLÈVES`, `LES HOMMES`, `PME`, `HLM`, `ONG`, `NATO`),
    and single-letter names.
  - Proclitic `stress = 0` protection across `\u2060` splits + zero barriers on fixed-consonant
    words (`cet, pour, par, sur, leur, avec, ...`) + pre-disjunctive reduction (`six/dix/huit`).
  - Whole-word liaison alternants (oral denasalization `bon -> b ɔ n`, `divin -> d i v i n`,
    open-syllable `premier -> p ʁ ə m j ɛ ʁ`, voicing `neuf -> n œ v`, `gentil -> ʒ ɑ̃ t i j`)
    and right-attached + left-attached stray liaison stripping on `FORBID`/`OMIT`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Sequence

# Pure stdlib phone constants matching tiny_voca.text.SYMBOLS (37 phones — zero torch import!)
VOWEL_SET: frozenset[str] = frozenset({
    "a", "e", "i", "o", "u", "y", "ø", "œ", "ə", "ɛ", "ɔ", "ɑ̃", "ɛ̃", "ɔ̃", "œ̃",
})
PHONE_SET: frozenset[str] = VOWEL_SET | frozenset({
    "p", "b", "t", "d", "k", "ɡ", "f", "v", "s", "z", "ʃ", "ʒ", "m", "n", "ɲ", "ŋ",
    "l", "ʁ", "j", "w", "tʃ", "dʒ",
})
SP = "<sp>"
UNK = "<unk>"

LIAISON_BARRIER = "\u2060"

# Single unified orthographic word regex shared across fr_liaison_grammar / g2p_fr_v4_data / train_g2p_fr
NORM_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿŒœŸÿ]+(?:(?:-'|'-|['’-])[A-Za-zÀ-ÖØ-öø-ÿŒœŸÿ]+)*")
_NORM_WORD_RE = NORM_WORD_RE

_CLITIC_PREFIX_RE = re.compile(r"^(lorsqu|puisqu|quoiqu|jusqu|presqu|qu|[cdjlmnst])['’](.+)$", re.IGNORECASE)
_ELIDED_PREFIX_PHONES: dict[str, tuple[str, ...]] = {
    "d": ("d",),
    "l": ("l",),
    "n": ("n",),
    "s": ("s",),
    "m": ("m",),
    "t": ("t",),
    "j": ("ʒ",),
    "c": ("s",),
    "qu": ("k",),
    "jusqu": ("ʒ", "y", "s", "k"),
    "lorsqu": ("l", "ɔ", "ʁ", "s", "k"),
    "puisqu": ("p", "y", "i", "s", "k"),
    "quoiqu": ("k", "w", "a", "k"),
    "presqu": ("p", "ʁ", "ɛ", "s", "k"),
}

_STOP_PUNCT_BETWEEN = frozenset(",.;:!?—…()[]«»\"/'‘’\n\r")
_VOWEL_OR_H_START = frozenset("aeiouyàâäéèêëîïôöùûüœæh")
_LATENT_FINAL_CHARS = frozenset("sxztdnrpfcg")

# Words with invariable pronounced final consonants that NEVER carry a latent French liaison.
# Skipping barrier insertion on them preserves rhythmic phrasing and avoids proclitic stress=1!
_FIXED_FINAL_CONS_NO_BARRIER: frozenset[str] = frozenset({
    "cet", "pour", "par", "sur", "leur", "car", "or", "cher", "avec", "sept", "bref", "chef", "vif",
})

# ---------------------------------------------------------------------------
# 1. Three-State Right-Word Onset Lexicon
# ---------------------------------------------------------------------------

# ONLY genuine h-muet words whose Wiktionary `ʼ` tag is overly conservative (NEVER put `hall` here!)
H_ASPIRE_DROP: frozenset[str] = frozenset({
    "hiéroglyphe", "hiéroglyphes",
})

# High-value modern, compound, or missing h-aspiré / disjunctive h-words
EXTRA_H_ASPIRE_WORDS: frozenset[str] = frozenset({
    "haricot", "haricots", "héros", "hêtre", "hêtres", "hall", "halls", "halle", "halles",
    "hibou", "hiboux", "hasard", "hasards", "hameau", "hameaux", "hache", "haches",
    "handicap", "handicaps", "handicapé", "handicapés", "handicapée", "handicapées",
    "hangar", "hangars", "hauteur", "hauteurs", "haie", "haies", "honte", "hontes",
    "homard", "homards", "hamster", "hamsters", "haut", "haute", "hauts", "hautes",
    "hâte", "haine", "hanche", "hanches", "hamac", "hamacs", "hors", "houle", "houles",
    "han", "holà", "hard", "house",
    "hollywood", "hollywoodien", "hollywoodiens", "hollywoodienne", "hollywoodiennes",
    "hawaï", "hawai", "hawaïen", "hawaïens", "hawaïenne", "hawaïennes",
    "hawaiien", "hawaiiens", "hawaiienne", "hawaiiennes",
    "hiérarchie", "hiérarchies", "hiérarchique", "hiérarchiques",
    "hamburger", "hamburgers", "hashtag", "hashtags", "hacker", "hackers", "hacking",
    "hardware", "handball", "holding", "holdings", "home", "hotspot", "hotspots",
    "hoodie", "hoodies", "haïku", "haïkus", "houmous", "hype", "high-tech",
    "hot-dog", "hot-dogs", "hotdog", "hotdogs", "hockey", "hip-hop", "harem", "harems",
    "hammam", "hammams", "haddock", "hernie", "hernies", "henné",
    "hérisson", "hérissons", "héron", "hérons", "hutte", "huttes",
    "hublot", "hublots", "horde", "hordes", "housse", "housses", "houx",
    "huit", "huitième", "huitièmes", "huitaine", "huitaines",
    "hutu", "hutus", "hors-d'œuvre", "hors-d'oeuvre", "hors-la-loi", "hors-jeu", "hors-série",
    "haut-lieu", "hauts-lieux", "haut-fait", "hauts-faits", "haut-parleur", "haut-parleurs",
    "hauts-de-france", "haute-savoie", "hautes-pyrénées", "haute-autriche", "haute-garonne",
    "haute-loire", "haute-marne", "haute-saône", "haute-vienne", "hautes-alpes", "haut-rhin",
    # Foreign proper names with aspirated / non-liaised H
    "hitler", "harry", "hokkaido", "hamilton", "harkonnen", "hafsides",
    "hourrites", "hanwha", "hardy", "hobson", "hunter", "hesse", "hayes", "helena",
})

# Explicitly verified h-muet words (including classic traps eSpeak treats as h-aspiré + Lexique383 inflections!)
EXTRA_H_MUET_WORDS: frozenset[str] = frozenset({
    "homme", "hommes", "heure", "heures", "histoire", "histoires", "historique", "historiques",
    "historien", "historiens", "historienne", "historiennes", "hôpital", "hôpitaux",
    "hôtel", "hôtels", "hiver", "hivers", "honneur", "honneurs", "honorable", "honorables",
    "honoraire", "honoraires", "humain", "humains", "humaine", "humaines", "humanité",
    "humour", "huile", "huiles", "huissier", "huissiers", "habitant", "habitants",
    "habitude", "habitudes", "habitué", "habitués", "hypothèse", "hypothèses",
    "héritier", "héritiers", "héritage", "héroïne", "héroïnes", "héroïsme", "héroïsmes",
    "héroïque", "héroïques", "hiéroglyphe", "hiéroglyphes", "homologue", "homologues",
    "homonyme", "homonymes", "homosexuel", "homosexuels", "homosexuelle", "homosexuelles",
    "hominidé", "hominidés", "hallucination", "hallucinations", "harmonieux", "harmonie",
    "horaire", "horaires", "horloge", "horloges", "horizon", "horizons", "hôte", "hôtes",
    "hôtesse", "hôtesses", "humeur", "humide", "humides", "humble", "humbles",
    "hélicoptère", "hélicoptères", "hôtelier", "hôtelière", "hygiène", "hymne", "hymnes",
    "hospice", "hospices", "hostile", "hostiles", "hétérogène", "hétérogènes",
    "hébergement", "hébergements", "heureux", "heureuse", "heureuses", "habile", "habiles",
    "habillé", "habillée", "habillés", "honnête", "honnêtes", "horrible", "horribles",
    "hésiter", "hésite", "hésitant", "hésitation", "habiter", "habite", "habitent", "habitait",
    "hériter", "hérite", "honorer", "honore",
    # Audited Lexique383 h-muet inflections & 1990-rectified spellings
    "hebdo", "hebdos", "hébreu", "hébreux", "hindou", "hindous", "hindoue", "hindoues",
    "hellène", "hellènes", "huître", "huîtres", "huitre", "huitres",
    "herbu", "herbus", "herbue", "herbues", "hispano", "hypnose", "hypnotique", "hypnotiques",
    # Traditional French H-muet proper names
    "hugo", "henri", "henriette", "hélène", "honoré", "hervé", "hector", "hubert",
    "hippolyte", "horace", "hilaire", "héloïse", "hermione",
})

# Productive Greek scientific prefixes in French that are 100% h-muet
_GREEK_H_MUET_PREFIXES: tuple[str, ...] = (
    "hydr", "hydrox", "hyper", "hétéro", "hypo", "hypn", "hémo", "hémat", "héli",
    "hologr", "homéo", "histo", "hippo", "hémis", "hégém", "hagiogr", "hapl",
    "hépat", "herpét", "hexag", "hexa", "homog", "homot", "homop", "hispano",
)

# Words starting with y+vowel that DO allow liaison (all other y+vowel words are /j/-glide DISJUNCTIVE!)
_Y_VOWEL_ONSET_WORDS: frozenset[str] = frozenset({
    "yeux", "yeuse", "yeuses", "yonne", "yèvre", "yères", "yvetot", "yvelines",
    "yves", "yvette", "yvon", "yvonne", "yverdon",
})

# Non-h, non-y-glide words that block liaison (disjunctive onsets)
NON_H_DISJUNCTIVE_WORDS: frozenset[str] = frozenset({
    "onze", "onzième", "onzièmes",
    "oui", "ouais",
    "uhlan", "uhlans",
    "ouate", "ouates", "ouistiti", "ouistitis",
    "one", "one-man-show", "one-woman-show",
    "watt", "watts", "web", "wifi", "wi-fi", "week-end", "week-ends", "weekend", "weekends",
    "whisky", "whiskys", "whiskies", "western", "westerns", "wagon", "wagons",
})

# Vowel-initial acronyms pronounced with vowel onset that CAN take liaison ("des ONG", "aux USA", "un ADN")
# Note: NATO (/nato/) and NASA (/naza/) are consonant-onset and intentionally excluded!
VOWEL_ONSET_ACRONYMS: frozenset[str] = frozenset({
    "ADN", "AFNOR", "AI", "AMD", "API", "ARM", "ARN", "AWS", "EDF", "ENA", "ENS",
    "ERP", "ESA", "ETF", "EURL", "IA", "ID", "IDE", "IFOP", "IGN", "IM", "INSEE",
    "IO", "IOS", "IP", "IRM", "ISO", "IT", "IUT", "OGM", "ONG", "ONNX",
    "ONU", "OPEP", "OS", "OTAN", "UE", "UK", "UN", "UNESCO", "URL", "USA", "USB",
})

# Consonant-letter spelled initialisms whose letter name starts with a vowel sound (/ɛf, aʃ, ɛl, ɛm, ɛn, ɛʁ, ɛs, iks/)
# yet behave disjunctively in modern French ("un RER", "un SMS", "des HLM", "les SNCF", "un LLM")
DISJUNCTIVE_CONSONANT_ACRONYMS: frozenset[str] = frozenset({
    "FBI", "FM", "HLM", "HTML", "HTTP", "HTTPS", "LCD", "LLM", "MP3", "MRI",
    "NFC", "NFT", "NLP", "RATP", "RER", "RGB", "RH", "RSA", "RSS", "SARL", "SAS",
    "SASU", "SCI", "SDK", "SMS", "SNCF", "SQL", "SSH", "SSL", "SUV", "SVG", "XL", "XS",
})

# Acronyms pronounced as consonant-onset words ("les NATO", "la NASA", "des LED")
CONSONANT_ACRONYMS: frozenset[str] = frozenset({
    "NATO", "NASA", "LED", "PIN", "RAM", "ROM", "SIDA", "SIM", "SPA", "TER", "ZAC", "ZFE",
})

_UPPER_VOWEL_START = frozenset("AEIOUÀÂÄÉÈÊËÎÏÔÖÙÛÜŒÆ")
_VOWEL_SOUND_LETTER_NAMES = frozenset("FHLMNRSX")


class OnsetLexicon:
    """Three-state onset classifier for French liaison right-hand words."""

    def __init__(self, verified_aspire: frozenset[str], verified_mute: frozenset[str]) -> None:
        self.verified_aspire = verified_aspire
        self.verified_mute = verified_mute

    @classmethod
    def load(cls, fr_fr_path: Path | None = None) -> "OnsetLexicon":
        wikt_asp: set[str] = set()
        wikt_mute: set[str] = set()
        if fr_fr_path is not None and fr_fr_path.is_file():
            with fr_fr_path.open(encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if "\t" not in line:
                        continue
                    w, p = line.rstrip("\n").split("\t", 1)
                    wl = w.lower()
                    if not wl.startswith("h") or " " in wl:
                        continue
                    p0 = p.split(",")[0].strip().strip("/")
                    if p0.startswith("ʼ") or p0.startswith("h"):
                        wikt_asp.add(wl)
                    else:
                        wikt_mute.add(wl)
        asp = (wikt_asp - H_ASPIRE_DROP) | EXTRA_H_ASPIRE_WORDS
        mute = (wikt_mute | EXTRA_H_MUET_WORDS) - asp
        return cls(verified_aspire=frozenset(asp), verified_mute=frozenset(mute))

    def _classify_h_lower(self, low: str, raw_word: str) -> str:
        if low in self.verified_aspire:
            return "DISJUNCTIVE"
        if low in self.verified_mute:
            return "VOWEL_ONSET"
        head = low.split("-")[0]
        if "-" in low:
            if head in self.verified_aspire:
                return "DISJUNCTIVE"
            if head in self.verified_mute:
                return "VOWEL_ONSET"
        # Inflection rescue (e.g. `hebdos` -> `hebdo`, `hindoues` -> `hindou`, `hominidés` -> `hominidé`)
        for suf in ("es", "s", "x", "e"):
            if len(low) > len(suf) + 2 and low.endswith(suf):
                stem = low[: -len(suf)]
                if stem in self.verified_aspire:
                    return "DISJUNCTIVE"
                if stem in self.verified_mute:
                    return "VOWEL_ONSET"
        if any(low.startswith(pref) for pref in _GREEK_H_MUET_PREFIXES):
            return "VOWEL_ONSET"
        return "UNKNOWN_H"

    def classify(self, raw_word: str) -> str:
        """Return 'VOWEL_ONSET', 'DISJUNCTIVE', 'CONSONANT', or 'UNKNOWN_H'."""
        if not raw_word:
            return "CONSONANT"
        # Elided word like `l'homme` / `d'un` starts with consonant (`l`/`d`) -> CONSONANT!
        if _CLITIC_PREFIX_RE.match(raw_word):
            return "CONSONANT"

        low = raw_word.lower().replace("’", "'").replace("‘", "'")
        head_l = low.split("-")[0]

        # 1. Isolated single-letter names ("les i", "des H", "des L") — keep French words "a", "à", "y"
        if len(low) == 1:
            return "VOWEL_ONSET" if low in ("a", "à", "y") else "DISJUNCTIVE"

        # 2. ALL-CAPS acronyms, initialisms, AND ALL-CAPS ordinary French words ("LES ÉTATS", "LES ONZE", "LES HOMMES")!
        if raw_word.isupper() and len(raw_word) >= 2:
            head_u = raw_word.split("-")[0]
            if head_u in CONSONANT_ACRONYMS:
                return "CONSONANT"
            if head_u in DISJUNCTIVE_CONSONANT_ACRONYMS:
                return "DISJUNCTIVE"
            if head_u in VOWEL_ONSET_ACRONYMS:
                return "VOWEL_ONSET"
            # Lexical disjunction & h-classification take precedence over generic sigle heuristic!
            if low in NON_H_DISJUNCTIVE_WORDS or head_l in NON_H_DISJUNCTIVE_WORDS:
                return "DISJUNCTIVE"
            if low[0] == "h":
                if len(head_u) <= 4 and not any(c in "AEIOUYÀÂÄÉÈÊËÎÏÔÖÙÛÜ" for c in head_u[1:]):
                    return "DISJUNCTIVE"  # vowel-named H-initialism like HLM, HTTP, HTML, HGV
                return self._classify_h_lower(low, raw_word)
            if low[0] == "y":
                if len(low) >= 2 and low[1] in "aeiouyàâäéèêëîïôöùûüœæ":
                    return "VOWEL_ONSET" if low in _Y_VOWEL_ONSET_WORDS else "DISJUNCTIVE"
                return "VOWEL_ONSET"
            if head_u[0] in _UPPER_VOWEL_START:
                return "VOWEL_ONSET"
            # Consonant-initial ALL-CAPS: only spelled initialisms starting with F/H/L/M/N/R/S/X
            # (with no pronounceable internal vowel) are DISJUNCTIVE; B/C/D/G/J/K/P/Q/T/V/W/Z
            # acronyms (PME, TGV, CPU, GPU, PDF) and ALL-CAPS prose words (FRANCE, MONDE) are CONSONANT!
            if head_u[0] in _VOWEL_SOUND_LETTER_NAMES and len(head_u) <= 5 and not any(c in "AEIOUYÀÂÄÉÈÊËÎÏÔÖÙÛÜ" for c in head_u[1:]):
                return "DISJUNCTIVE"
            return "CONSONANT"

        # 3. Non-h disjunctives ("onze", "oui", "one-man-show", "watt", "web", ...)
        if low in NON_H_DISJUNCTIVE_WORDS or head_l in NON_H_DISJUNCTIVE_WORDS:
            return "DISJUNCTIVE"

        # 4. Non-vowel, non-h initial letter -> ordinary consonant
        if low[0] not in _VOWEL_OR_H_START:
            return "CONSONANT"

        # 5. y+vowel glide words ("youtubeur", "yourte", "yard", "yaourt", "yoga", "Yougoslavie", ...) -> DISJUNCTIVE,
        #    except French vowel-initial y-words (`yeux`, `yeuse`, `Yonne`, `Yves`, ...)
        if low[0] == "y":
            if len(low) >= 2 and low[1] in "aeiouyàâäéèêëîïôöùûüœæ":
                return "VOWEL_ONSET" if (low in _Y_VOWEL_ONSET_WORDS or head_l in _Y_VOWEL_ONSET_WORDS) else "DISJUNCTIVE"
            return "VOWEL_ONSET"

        # 6. Ordinary vowel (not h, not y-glide)
        if low[0] != "h":
            return "VOWEL_ONSET"

        # 7. Initial 'h': three-state check with hyphenated head & inflection rescue
        return self._classify_h_lower(low, raw_word)


# ---------------------------------------------------------------------------
# 2. Explicit Left-Word Alternants & Complete Base Forms
# ---------------------------------------------------------------------------

EXACT_LEFT_LIAISON_PHONES: dict[str, tuple[str, ...]] = {
    # Class A: Determiners (note: `toutes` / `diverses` removed — enchaînement only, never /tutz/ or /sz/!)
    "les": ("l", "e", "z"), "des": ("d", "e", "z"), "ces": ("s", "e", "z"),
    "mes": ("m", "e", "z"), "tes": ("t", "e", "z"), "ses": ("s", "e", "z"),
    "nos": ("n", "o", "z"), "vos": ("v", "o", "z"), "leurs": ("l", "œ", "ʁ", "z"),
    "aux": ("o", "z"),
    "un": ("œ̃", "n"), "mon": ("m", "ɔ̃", "n"), "ton": ("t", "ɔ̃", "n"), "son": ("s", "ɔ̃", "n"),
    "aucun": ("o", "k", "œ̃", "n"),
    "quelques": ("k", "ɛ", "l", "k", "ə", "z"), "plusieurs": ("p", "l", "y", "z", "j", "œ", "ʁ", "z"),
    "certains": ("s", "ɛ", "ʁ", "t", "ɛ̃", "z"), "certaines": ("s", "ɛ", "ʁ", "t", "ɛ", "n", "z"),
    "quels": ("k", "ɛ", "l", "z"), "quelles": ("k", "ɛ", "l", "z"),
    "autres": ("o", "t", "ʁ", "z"), "tous": ("t", "u", "z"),
    # Class B: Proclitics (elided prefixes like `lorsqu'on`, `puisqu'ils`, `jusqu'en` are synthesized automatically!)
    "nous": ("n", "u", "z"), "vous": ("v", "u", "z"),
    "ils": ("i", "l", "z"), "elles": ("ɛ", "l", "z"),
    "on": ("ɔ̃", "n"), "en": ("ɑ̃", "n"),
    # Class C: Numerals
    "deux": ("d", "ø", "z"), "trois": ("t", "ʁ", "w", "a", "z"),
    "six": ("s", "i", "z"), "dix": ("d", "i", "z"), "huit": ("y", "i", "t"),
    "neuf": ("n", "œ", "v"), "vingt": ("v", "ɛ̃", "t"), "cent": ("s", "ɑ̃", "t"),
    "cents": ("s", "ɑ̃", "z"),
    # Class D: Monosyllabic prepositions
    "dans": ("d", "ɑ̃", "z"), "chez": ("ʃ", "e", "z"), "sans": ("s", "ɑ̃", "z"),
    "sous": ("s", "u", "z"), "dès": ("d", "ɛ", "z"),
    # Class E: Irregular, oral-denasalized & open-syllable singular prenominal adjectives!
    "bon": ("b", "ɔ", "n"), "ancien": ("ɑ̃", "s", "j", "ɛ", "n"), "moyen": ("m", "w", "a", "j", "ɛ", "n"),
    "plein": ("p", "l", "ɛ", "n"), "certain": ("s", "ɛ", "ʁ", "t", "ɛ", "n"),
    "prochain": ("p", "ʁ", "ɔ", "ʃ", "ɛ", "n"), "vain": ("v", "ɛ", "n"), "soudain": ("s", "u", "d", "ɛ", "n"),
    "sain": ("s", "ɛ", "n"), "divin": ("d", "i", "v", "i", "n"), "fin": ("f", "ɛ", "n"),
    "commun": ("k", "ɔ", "m", "œ̃", "n"), "gentil": ("ʒ", "ɑ̃", "t", "i", "j"),
    "petit": ("p", "ə", "t", "i", "t"), "grand": ("ɡ", "ʁ", "ɑ̃", "t"),
    "second": ("s", "ə", "ɡ", "ɔ̃", "t"), "court": ("k", "u", "ʁ", "t"),
    "premier": ("p", "ʁ", "ə", "m", "j", "ɛ", "ʁ"),
    "dernier": ("d", "ɛ", "ʁ", "n", "j", "ɛ", "ʁ"),
    "léger": ("l", "e", "ʒ", "ɛ", "ʁ"),
    "parfait": ("p", "a", "ʁ", "f", "ɛ", "t"), "excellent": ("ɛ", "k", "s", "ɛ", "l", "ɑ̃", "t"),
    "saint": ("s", "ɛ̃", "t"), "gros": ("ɡ", "ʁ", "o", "z"), "mauvais": ("m", "o", "v", "ɛ", "z"),
    "doux": ("d", "u", "z"), "faux": ("f", "o", "z"), "bas": ("b", "a", "z"),
    "vieux": ("v", "j", "ø", "z"), "joyeux": ("ʒ", "w", "a", "j", "ø", "z"),
    "heureux": ("œ", "ʁ", "ø", "z"), "fameux": ("f", "a", "m", "ø", "z"),
    "curieux": ("k", "y", "ʁ", "j", "ø", "z"), "sérieux": ("s", "e", "ʁ", "j", "ø", "z"),
    "précieux": ("p", "ʁ", "e", "s", "j", "ø", "z"), "merveilleux": ("m", "ɛ", "ʁ", "v", "ɛ", "j", "ø", "z"),
    # Class F: Monosyllabic degree adverbs & tight forms
    "très": ("t", "ʁ", "ɛ", "z"), "plus": ("p", "l", "y", "z"), "moins": ("m", "w", "ɛ̃", "z"),
    "mieux": ("m", "j", "ø", "z"), "bien": ("b", "j", "ɛ̃", "n"), "tout": ("t", "u", "t"),
    "rien": ("ʁ", "j", "ɛ̃", "n"),
    # Class G/H: High-frequency copula/aux & idioms
    "est": ("ɛ", "t"), "sont": ("s", "ɔ̃", "t"), "ont": ("ɔ̃", "t"), "suis": ("s", "y", "i", "z"),
    "était": ("e", "t", "ɛ", "t"), "peut": ("p", "ø", "t"), "fait": ("f", "ɛ", "t"),
    "quand": ("k", "ɑ̃", "t"), "quant": ("k", "ɑ̃", "t"),
    "pas": ("p", "a", "z"), "mot": ("m", "o", "t"), "bout": ("b", "u", "t"),
    "fond": ("f", "ɔ̃", "t"), "pied": ("p", "j", "e", "t"), "temps": ("t", "ɑ̃", "z"),
    "dos": ("d", "o", "z"), "point": ("p", "w", "ɛ̃", "t"), "comment": ("k", "ɔ", "m", "ɑ̃", "t"),
    "accent": ("a", "k", "s", "ɑ̃", "t"), "d'ores": ("d", "ɔ", "ʁ", "z"),
    "nuit": ("n", "y", "i", "t"),
}

# Exact base (non-liaison) phones for key words when stripping a stray eSpeak liaison!
# Note: `tous`, `six`, `dix`, `huit` are intentionally excluded so pronominal / date lexical consonants
# (`/tus/`, `/sis/`, `/dis/`, `/yit/`) are strictly protected; pre-disjunctive noun reduction is handled explicitly.
EXACT_LEFT_BASE_PHONES: dict[str, tuple[str, ...]] = {
    # Determiners & proclitics
    "les": ("l", "e"), "des": ("d", "e"), "ces": ("s", "e"),
    "mes": ("m", "e"), "tes": ("t", "e"), "ses": ("s", "e"),
    "nos": ("n", "o"), "vos": ("v", "o"), "leurs": ("l", "œ", "ʁ"),
    "aux": ("o",), "un": ("œ̃",), "mon": ("m", "ɔ̃"), "ton": ("t", "ɔ̃"), "son": ("s", "ɔ̃"),
    "aucun": ("o", "k", "œ̃"), "chacun": ("ʃ", "a", "k", "œ̃"),
    "quelques": ("k", "ɛ", "l", "k", "ə"), "plusieurs": ("p", "l", "y", "z", "j", "œ", "ʁ"),
    "certains": ("s", "ɛ", "ʁ", "t", "ɛ̃"), "autres": ("o", "t", "ʁ"),
    "nous": ("n", "u"), "vous": ("v", "u"), "ils": ("i", "l"), "elles": ("ɛ", "l"),
    "on": ("ɔ̃",), "en": ("ɑ̃",),
    # Prepositions & adverbs
    "dans": ("d", "ɑ̃"), "chez": ("ʃ", "e"), "sans": ("s", "ɑ̃"), "sous": ("s", "u"), "dès": ("d", "ɛ"),
    "très": ("t", "ʁ", "ɛ"), "plus": ("p", "l", "y"), "moins": ("m", "w", "ɛ̃"), "mieux": ("m", "j", "ø"),
    "bien": ("b", "j", "ɛ̃"), "trop": ("t", "ʁ", "o"), "pas": ("p", "a"),
    "dont": ("d", "ɔ̃"), "quand": ("k", "ɑ̃"), "quant": ("k", "ɑ̃"), "comment": ("k", "ɔ", "m", "ɑ̃"),
    "rien": ("ʁ", "j", "ɛ̃"), "tout": ("t", "u"), "toutes": ("t", "u", "t"),
    "jamais": ("ʒ", "a", "m", "ɛ"), "parfois": ("p", "a", "ʁ", "f", "w", "a"),
    "toujours": ("t", "u", "ʒ", "u", "ʁ"), "assez": ("a", "s", "e"),
    "beaucoup": ("b", "o", "k", "u"), "désormais": ("d", "e", "z", "ɔ", "ʁ", "m", "ɛ"),
    "toutefois": ("t", "u", "t", "f", "w", "a"), "autrefois": ("o", "t", "ʁ", "ə", "f", "w", "a"),
    "ailleurs": ("a", "j", "œ", "ʁ"), "néanmoins": ("n", "e", "ɑ̃", "m", "w", "ɛ̃"), "tant": ("t", "ɑ̃"),
    "après": ("a", "p", "ʁ", "ɛ"), "depuis": ("d", "ə", "p", "y", "i"),
    "travers": ("t", "ʁ", "a", "v", "ɛ", "ʁ"), "lors": ("l", "ɔ", "ʁ"),
    "fois": ("f", "w", "a"), "bas": ("b", "a"), "dehors": ("d", "ə", "ɔ", "ʁ"), "près": ("p", "ʁ", "ɛ"),
    "lesquels": ("l", "e", "k", "ɛ", "l"), "desquels": ("d", "e", "k", "ɛ", "l"), "auxquels": ("o", "k", "ɛ", "l"),
    # Adjectives & numerals
    "premier": ("p", "ʁ", "ə", "m", "j", "e"), "dernier": ("d", "ɛ", "ʁ", "n", "j", "e"),
    "léger": ("l", "e", "ʒ", "e"), "second": ("s", "ə", "ɡ", "ɔ̃"),
    "grand": ("ɡ", "ʁ", "ɑ̃"), "petit": ("p", "ə", "t", "i"), "court": ("k", "u", "ʁ"),
    "bon": ("b", "ɔ̃"), "ancien": ("ɑ̃", "s", "j", "ɛ̃"), "moyen": ("m", "w", "a", "j", "ɛ̃"),
    "plein": ("p", "l", "ɛ̃"), "certain": ("s", "ɛ", "ʁ", "t", "ɛ̃"), "prochain": ("p", "ʁ", "ɔ", "ʃ", "ɛ̃"),
    "vain": ("v", "ɛ̃"), "soudain": ("s", "u", "d", "ɛ̃"), "sain": ("s", "ɛ̃"), "divin": ("d", "i", "v", "ɛ̃"),
    "fin": ("f", "ɛ̃"), "commun": ("k", "ɔ", "m", "œ̃"), "gentil": ("ʒ", "ɑ̃", "t", "i"),
    "parfait": ("p", "a", "ʁ", "f", "ɛ"), "excellent": ("ɛ", "k", "s", "ɛ", "l", "ɑ̃"),
    "saint": ("s", "ɛ̃"), "gros": ("ɡ", "ʁ", "o"), "mauvais": ("m", "o", "v", "ɛ"),
    "doux": ("d", "u"), "faux": ("f", "o"), "vieux": ("v", "j", "ø"),
    "deux": ("d", "ø"), "trois": ("t", "ʁ", "w", "a"),
    "vingt": ("v", "ɛ̃"), "cent": ("s", "ɑ̃"), "cents": ("s", "ɑ̃"), "neuf": ("n", "œ", "f"),
    # Verbs & nouns
    "est": ("ɛ",), "sont": ("s", "ɔ̃"), "ont": ("ɔ̃",),
    "fait": ("f", "ɛ"), "peut": ("p", "ø"), "doit": ("d", "w", "a"), "faut": ("f", "o"),
    "veut": ("v", "ø"), "vaut": ("v", "o"), "avait": ("a", "v", "ɛ"),
    "était": ("e", "t", "ɛ"), "étaient": ("e", "t", "ɛ"),
    "serait": ("s", "ə", "ʁ", "ɛ"), "aurait": ("o", "ʁ", "ɛ"), "fut": ("f", "y"),
    "seront": ("s", "ə", "ʁ", "ɔ̃"), "vont": ("v", "ɔ̃"), "avons": ("a", "v", "ɔ̃"),
    "avez": ("a", "v", "e"), "suis": ("s", "y", "i"), "es": ("ɛ",), "as": ("a",),
    "allons": ("a", "l", "ɔ̃"), "allez": ("a", "l", "e"),
    "mot": ("m", "o"), "bout": ("b", "u"), "fond": ("f", "ɔ̃"), "pied": ("p", "j", "e"),
    "temps": ("t", "ɑ̃"), "dos": ("d", "o"), "point": ("p", "w", "ɛ̃"), "accent": ("a", "k", "s", "ɑ̃"),
    "rendez-vous": ("ʁ", "ɑ̃", "d", "e", "v", "u"),
}

# Unstressed proclitic stems whose primary stress must stay 0 even before a `\u2060` split!
_UNSTRESSED_PROCLITIC_STEMS: frozenset[str] = frozenset({
    "le", "la", "les", "un", "une", "des", "du", "au", "aux", "ce", "cet", "cette", "ces",
    "mon", "ton", "son", "ma", "ta", "sa", "mes", "tes", "ses", "notre", "votre", "leur",
    "nos", "vos", "leurs", "de", "à", "en", "dans", "sans", "sous", "chez", "dès",
    "et", "ou", "ni", "mais", "que", "qui", "dont", "je", "tu", "il", "elle", "on",
    "nous", "vous", "ils", "elles", "me", "te", "se", "ne", "y",
})

# ---------------------------------------------------------------------------
# 3. Syntactic Word Sets & Surface-Span Patterns (spaCy-resilient!)
# ---------------------------------------------------------------------------

_OCCUPIED_DET_BEFORE_NOUN = frozenset({
    "le", "un", "du", "au", "ce", "cet", "quel", "aucun", "chaque",
    "mon", "ton", "son", "notre", "votre", "leur",
    "bon", "mauvais", "gros", "petit", "grand", "vrai", "beau", "haut", "bas",
    "fort", "faible", "doux", "pur", "clair", "chaud", "grave", "aigu", "faux",
    "premier", "dernier", "nouveau", "ancien", "seul", "long", "double",
})
_NOMINAL_DE_SON_TON_PREV2 = frozenset({
    "prise", "prises", "changement", "changements", "qualité", "niveau", "manque",
    "absence", "coupure", "perte", "volume", "effet", "effets", "mur", "vitesse",
    "onde", "ondes", "carte", "cartes", "piste", "pistes", "bande", "bandes",
    "signal", "vidéo", "fichier", "clip", "film", "baisse", "hausse", "chute",
    "écart", "différence", "variation", "variations", "nuance", "nuances", "jeu", "jeux",
    "ingénieur", "ingénieurs", "montage", "mixage", "enregistrement",
})
_COPULA_AFTER_SING_NOUN = frozenset({"est", "était", "sera", "serait", "fut", "a", "avait", "aura", "aurait"})
_ADV_MISTAGGED_NOUN = frozenset({
    "ensemble", "autour", "ailleurs", "alentour", "alentours", "avant", "après",
    "alors", "encore", "aussi", "aujourd'hui", "hier", "ici", "ensuite", "enfin",
    "également", "uniquement", "seulement", "vraiment", "notamment",
})
# Strictly unambiguous verbal endings (NEVER match `-e`, `-es`, `-ent` which catch `elle`, `impossible`, `également`!)
_VERB_ENDING_FALLBACK_RE = re.compile(r"(?:ez|ons|ait|aient|era|erait|erez|erons|erai|eras|irai|iras|ira|irait|irez|irons|ions|iez)$")
_SPACY_MISTAGGED_VERBS = frozenset({
    "inquiète", "inquiètes", "inquiètent", "oppose", "opposes", "opposent", "opposerez",
    "entre", "entres", "entrent", "ouvre", "ouvres", "ouvrent", "offre", "offres", "offrent",
    "aime", "aimes", "aiment", "aide", "aides", "aident", "arrive", "arrives", "arrivent",
    "écoute", "écoutes", "écoutent", "étudie", "étudies", "étudient", "habite", "habites", "habitent",
    "ignore", "ignores", "ignorent", "insiste", "insistes", "insistent", "utilise", "utilises", "utilisent",
    "accepte", "acceptes", "acceptent", "appelle", "appelles", "appellent", "attend", "attends", "attendent",
    "entend", "entends", "entendent", "invitent", "invite", "invites",
})
_PARTICIPLE_FALLBACK_RE = re.compile(r"(?:é|ée|és|ées|i|ie|is|ies|u|ue|us|ues)$")
_PREPS_CONJS_BEFORE_POSS = frozenset({
    "de", "à", "en", "dans", "par", "pour", "avec", "sans", "sur", "sous", "vers",
    "chez", "entre", "contre", "malgré", "selon", "devant", "derrière", "avant",
    "après", "pendant", "durant", "comme", "et", "ou", "ni", "que", "qui", "dont",
    "mais", "car", "donc", "or", "puis", "alors",
})
_PREP_BEFORE_TONIC_PRON = frozenset({
    "de", "d'entre", "entre", "pour", "sans", "avec", "chez", "contre", "parmi",
    "selon", "malgré", "après", "avant", "devant", "derrière", "vers", "envers",
    "sur", "sous", "par", "à", "quant",
})

# Class A determiners (`toutes` & `diverses` removed — enchaînement only!)
_DET_PLUR_ALWAYS = frozenset({
    "les", "des", "ces", "mes", "tes", "ses", "nos", "vos", "leurs",
    "aux", "quelques", "quels", "quelles", "maints", "maintes",
})
_DET_PLUR_MOD_ONLY = frozenset({
    "plusieurs", "certains", "certaines", "différents", "différentes",
    "divers", "autres", "tous",
})
_DET_SING_N = frozenset({"un", "mon", "ton", "son", "aucun"})

# Class B proclitics
_PROCLITIC_Z = frozenset({"nous", "vous", "ils", "elles", "les"})
_PROCLITIC_N = frozenset({"on", "en"})
_CLITIC_RIGHT_HOSTS = frozenset({"y", "en"})

# Surface regex for verb-subject inversions & imperative enclitics (checked BEFORE spaCy tags!)
_INVERSION_RE = re.compile(
    r"^(?:[cdjlmnst]['’]|qu['’])?(?:est|sont|était|étaient|avait|avaient|a|ont|fait|font|vaut|veut|veulent|"
    r"peut|peuvent|doit|doivent|faut|va|vont|vient|viennent|prend|prennent|dit|disent|"
    r"sait|savent|voit|voient|croit|croient|suit|suivent|met|mettent|tient|tiennent|"
    r"serait|seraient|aurait|auraient|pourrait|pourraient|devrait|devraient|fut|furent|"
    r"avons|avez|sommes|êtes|allons|allez|eût|fût|eut|fit|vit|put|dut|sut|vint|tint|"
    r"[a-zà-öø-ÿœ]{2,}(?:ent|ait|aient|ons|ez|t))-(?:t-)?(?:on|il|elle|ils|elles|nous|vous)$",
    re.IGNORECASE,
)
_IMPERATIVE_ENCLITIC_RE = re.compile(
    r"^[a-zà-öø-ÿœ]+(?:-(?:vous|nous|les|le|la|lui|leur|moi|toi))?(?:-(?:en|y)|-[mt]['’](?:en|y)|-(?:les|nous|vous))$",
    re.IGNORECASE,
)
_NOT_INVERSION_NOUNS = frozenset({"rendez-vous", "cache-cache", "garde-vous", "chez-nous", "chez-vous"})

# Class C numerals (covers 2..99 cleanly!)
_NUM_Z_BASE = frozenset({"deux", "trois", "six", "dix", "quatre-vingts", "cents"})
_NUM_Z_COMPOUND_RE = re.compile(r"^(?:vingt|trente|quarante|cinquante|soixante|quatre-vingt)-(?:deux|trois|six|dix)$")
_NUM_UN_COMPOUND_RE = re.compile(r"^(?:quatre-vingt|(?:vingt|trente|quarante|cinquante|soixante)-et)-un$")
_NUM_NEUF_RE = re.compile(r"^(?:(?:dix|vingt|trente|quarante|cinquante|soixante|quatre-vingt|soixante-dix|quatre-vingt-dix)-)?neuf$")
_NUM_HUIT_RE = re.compile(r"^(?:(?:dix|vingt|trente|quarante|cinquante|soixante|quatre-vingt|soixante-dix|quatre-vingt-dix)-)?huit$")
_MONTHS_VOWEL = frozenset({"avril", "août", "octobre"})
_ALL_MONTHS = frozenset({
    "janvier", "février", "mars", "avril", "mai", "juin",
    "juillet", "août", "septembre", "octobre", "novembre", "décembre",
})
# Singular French nouns ending in -s/-x/-z (to distinguish "18h20 et un bus" from
# "vingt et un candidats/clients/voyageurs" where fr_core_news_lg mistags plural nouns as Sing after "un"!)
_INVARIANT_SING_S_NOUNS = frozenset({
    "bus", "autobus", "minibus", "temps", "mois", "pays", "fils", "cours", "corps", "cas", "pas",
    "repas", "choix", "prix", "nez", "gaz", "avis", "tapis", "colis", "succès", "progrès", "accès",
    "procès", "décès", "relais", "palais", "bois", "poids", "fois", "voix", "paix", "taux", "flux",
    "virus", "campus", "bonus", "focus", "processus", "ours", "discours", "secours", "concours",
    "parcours", "univers", "travers", "sens",
})
_NUM_BLOCK_NEXT = frozenset({
    "au", "aux", "à", "en", "et", "ou", "où", "un", "une", "onze", "avril", "août", "octobre",
    "avec", "après", "avant", "entre", "envers", "ici", "ainsi", "aussi", "encore",
    "est", "a", "ont", "était", "étaient", "auront", "iront", "accèdent", "eurent",
})

# Class D monosyllabic prepositions
_PREP_MONO_Z = frozenset({"dans", "chez", "sans", "sous"})
_DES_ALLOWED_NEXT = frozenset({
    "aujourd'hui", "à", "avril", "août", "octobre", "hier", "un", "une", "elle", "eux",
    "alors", "ici", "automne", "hiver", "été", "origine", "ouverture", "entrée",
})

# Class E prenominal adjectives
_PRENOM_SING_ADJ_CONS: dict[str, str] = {
    "petit": "t", "grand": "t", "second": "t", "parfait": "t", "excellent": "t", "saint": "t", "court": "t",
    "premier": "ʁ", "dernier": "ʁ", "léger": "ʁ",
    "bon": "n", "ancien": "n", "moyen": "n", "plein": "n", "certain": "n", "prochain": "n",
    "vain": "n", "soudain": "n", "sain": "n", "divin": "n", "fin": "n", "commun": "n",
    "gentil": "j",
    "gros": "z", "mauvais": "z", "doux": "z", "faux": "z", "vieux": "z",
    "joyeux": "z", "heureux": "z", "fameux": "z", "curieux": "z", "sérieux": "z",
    "précieux": "z", "merveilleux": "z",
}
_PRENOM_ADJ_INTRO = (
    _DET_PLUR_ALWAYS | _DET_PLUR_MOD_ONLY | _DET_SING_N
    | frozenset({
        "le", "la", "ce", "cet", "cette", "un", "une", "notre", "votre", "leur",
        "quel", "quelle", "chaque",
        "de", "d'", "d’", "l'", "l’", "très", "plus", "moins", "si", "aussi", "bien",
        "trop", "assez", "tellement", "fort", "extrêmement", "et", "ou",
        "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix",
    })
)
# Nouns that spaCy 3.8.0 occasionally mis-tags as ADJ after `gentil`/`aimables` ("un gentil enfant")
_SPACY_MISTAGGED_HEAD_NOUNS = frozenset({
    "enfant", "enfants", "ami", "amis", "homme", "hommes", "être", "êtres",
    "animal", "animaux", "oiseau", "oiseaux", "élève", "élèves", "étudiant", "étudiants",
    "invité", "invités", "acteur", "acteurs", "auteur", "auteurs", "artiste", "artistes",
    "officier", "officiers", "ouvrier", "ouvriers", "ange", "anges",
})
# Scoped exclusively to `gentil + <vowel/h-muet singular noun>` because fr_core_news_lg tags `gentil`
# as NOUN 100% of the time after determiners and mis-tags following head nouns as ADJ/PROPN/VERB/ADV.
_GENTIL_HEAD_NOUNS = _SPACY_MISTAGGED_HEAD_NOUNS | frozenset({
    "accueil", "ours", "espoir", "artisan", "oncle", "âne", "habitant", "hôte",
    "architecte", "avocat", "assistant", "aide", "employé", "interlocuteur", "inconnu",
    "observateur", "opérateur", "organisateur", "éducateur", "écrivain", "éditeur",
    "ingénieur", "infirmier", "inspecteur", "instituteur", "explorateur", "amateur",
    "adversaire", "allié", "associé", "auditeur", "éléphant", "écureuil", "agneau",
})
_PRENOM_PLUR_ADJ_MISTAG_SUFFIXES = ("ables", "ibles")

# Class F degree adverbs
_BIEN_FIXED_NEXT = frozenset({"entendu", "élevé", "élevée", "élevés", "élevées", "aimé", "aimée", "aimés", "aimées", "heureux", "heureuse", "heureuses", "à", "au"})
_TOUT_FIXED_NEXT = frozenset({
    "à", "au", "en", "autre", "autres", "un", "une", "entier", "entière", "entiers", "entières",
    "heureux", "heureuse", "heureuses", "étonné", "étonnée", "étonnés", "aussi", "autant",
    "ensemble", "habillé", "habillée", "illuminé", "illuminée", "ouvert", "ouverte", "interdit",
    "est", "était", "a", "avait", "aura", "aurait", "y", "arrive", "indique", "annonce",
    "explique", "évolue", "augmente", "avance",
})
_COMPLETED_VERB_BEFORE_TOUT = frozenset({
    "a", "ai", "as", "ont", "avait", "avaient", "fait", "dit", "vu", "pris", "lu", "su", "eu",
    "mangé", "perdu", "donné", "compris", "oublié", "vérifié", "préparé", "fini", "appris", "acheté", "vendu",
})
_TOUT_OBJ_BLOCK_NEXT = frozenset({"avant", "après", "avec", "en", "à", "au", "aux", "ici", "aussi", "encore", "alors", "ensuite"})
_CLAUSE_BREAK_WORDS = frozenset({"que", "qui", "mais", "car", "et", "ou", "où", "si", "quand", "comme", "donc", "or", "puis"})

# Class G narrow natural copula & 3pl auxiliary
_EST_FORMS = frozenset({"est"})
_SONT_FORMS = frozenset({"sont"})
_ONT_FORMS = frozenset({"ont"})

# Class H idioms
_QUAND_ALLOWED_NEXT = frozenset({"il", "elle", "ils", "elles", "on", "en", "est-ce", "un", "une"})
_FAIT_IDIOM_NEXT = frozenset({"appel", "attention", "état", "honneur", "office", "allusion", "obstacle"})
_FAIT_AUX_OR_DET_PREV = frozenset({
    "de", "du", "un", "le", "ce", "a", "ai", "as", "ont", "avait", "avaient", "avoir",
    "aura", "aurait", "auront", "est", "sont", "était", "étaient", "pas", "plus",
    "jamais", "déjà", "bien", "mal", "trop", "tout", "été",
})
_RIEN_IDIOM_INF = frozenset({"voir", "faire", "dire", "ajouter", "attendre"})

# Audited lexicalized NOUN_Plur + ADJ compounds (strictly per-edge!)
_LEXICALIZED_PLUR_NOUN_ADJ: frozenset[tuple[str, str]] = frozenset({
    ("jeux", "olympiques"),
    ("nations", "unies"),
    ("affaires", "étrangères"),
    ("arabes", "unis"),
    ("émirats", "arabes"),
    ("huiles", "essentielles"),
    ("champs", "élysées"),
    ("états", "unis"),
})


# ---------------------------------------------------------------------------
# 4. Data Structures & Single-Source Boundary Planner
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WordTokenInfo:
    """Normalized word span + spaCy annotations (compatible with live spaCy Doc OR cached JSONL)."""
    idx: int
    start: int
    end: int
    raw: str
    low: str
    pos_first: str
    pos_last: str
    number: str  # "Sing", "Plur", ""
    verbform: str  # "Fin", "Inf", "Part", ""
    dep: str
    head_idx: int  # char offset of head token (or -1)
    ws_after: str  # exact substring between this word and the next word


@dataclass(frozen=True)
class BoundaryDecision:
    word_idx: int
    left_word: str
    right_word: str
    status: str  # "REQUIRE", "PREFER", "OMIT", "FORBID"
    cons: str  # "", "z", "t", "n", "ʁ", "p", "v", "k", "j"
    rule: str
    left_alternant: tuple[str, ...] | None = None

    @property
    def allow_liaison(self) -> bool:
        return self.status in ("REQUIRE", "PREFER")


def _split_elided(low: str) -> tuple[str, str]:
    m = _CLITIC_PREFIX_RE.match(low)
    if m:
        return m.group(1), m.group(2)
    return "", low


def _alt_for(low: str, cons: str) -> tuple[str, ...] | None:
    if low in EXACT_LEFT_LIAISON_PHONES:
        ph = EXACT_LEFT_LIAISON_PHONES[low]
        if ph and ph[-1] == cons:
            return ph
    pref, stem = _split_elided(low)
    if pref and pref in _ELIDED_PREFIX_PHONES and stem in EXACT_LEFT_LIAISON_PHONES:
        ph = EXACT_LEFT_LIAISON_PHONES[stem]
        if ph and ph[-1] == cons:
            return _ELIDED_PREFIX_PHONES[pref] + ph
    return None


def _base_for(low: str) -> tuple[str, ...] | None:
    if low in EXACT_LEFT_BASE_PHONES:
        return EXACT_LEFT_BASE_PHONES[low]
    pref, stem = _split_elided(low)
    if pref and pref in _ELIDED_PREFIX_PHONES and stem in EXACT_LEFT_BASE_PHONES:
        return _ELIDED_PREFIX_PHONES[pref] + EXACT_LEFT_BASE_PHONES[stem]
    return None


def extract_word_infos_from_spacy(doc, norm_text: str | None = None) -> list[WordTokenInfo]:
    """Build WordTokenInfo list aligned 1-to-1 with `NORM_WORD_RE.finditer(norm_text)`.
    Supports both live spaCy Docs and lightweight `SimpleNamespace(sents=...)` test mocks."""
    all_toks = [tok for sent in doc.sents for tok in sent] if hasattr(doc, "sents") else list(doc)
    if norm_text is None:
        norm_text = doc.text if hasattr(doc, "text") else "".join(t.text + getattr(t, "whitespace_", "") for t in all_toks)
    matches = list(NORM_WORD_RE.finditer(norm_text))
    if not matches:
        return []
    tok_by_start: dict[int, tuple[object, int]] = {}
    tok_by_end: dict[int, tuple[object, int]] = {}
    tok_spans: list[tuple[int, int, object]] = []
    cur_pos = 0
    for tok in all_toks:
        t_idx = getattr(tok, "idx", cur_pos)
        t_end = t_idx + len(tok.text)
        tok_by_start[t_idx] = (tok, t_idx)
        tok_by_end[t_end] = (tok, t_idx)
        tok_spans.append((t_idx, t_end, tok))
        cur_pos = t_end + len(getattr(tok, "whitespace_", ""))

    out: list[WordTokenInfo] = []
    for i, m in enumerate(matches):
        s, e, raw = m.start(), m.end(), m.group(0)
        t_first = tok_by_start[s][0] if s in tok_by_start else None
        t_last = tok_by_end[e][0] if e in tok_by_end else t_first
        if t_first is None:
            t_first = t_last
        if t_first is None or t_last is None:
            cov = [t for ts, te, t in tok_spans if ts < e and te > s]
            if cov:
                t_first = t_first or cov[0]
                t_last = t_last or cov[-1]
        p_first = getattr(t_first, "pos_", "?") if t_first is not None else "?"
        p_last = getattr(t_last, "pos_", "?") if t_last is not None else "?"
        morph = getattr(t_last, "morph", None)
        num = "".join(morph.get("Number")) if morph is not None else ""
        vf = "".join(morph.get("VerbForm")) if morph is not None else ""
        dep = getattr(t_last, "dep_", "?") if t_last is not None else "?"
        head = getattr(t_last, "head", None) if t_last is not None else None
        h_idx = getattr(head, "idx", -1) if head is not None else -1
        ws_after = norm_text[e : matches[i + 1].start()] if i + 1 < len(matches) else ""
        out.append(WordTokenInfo(
            idx=i, start=s, end=e, raw=raw, low=raw.lower().replace("’", "'").replace("‘", "'"),
            pos_first=p_first, pos_last=p_last, number=num, verbform=vf,
            dep=dep, head_idx=h_idx, ws_after=ws_after,
        ))
    return out


def _is_same_head(w1: WordTokenInfo, w2: WordTokenInfo) -> bool:
    return (w1.head_idx >= w2.start and w1.head_idx < w2.end) or (w2.head_idx >= w1.start and w2.head_idx < w1.end)


def _has_clause_negation(words: Sequence[WordTokenInfo], i: int) -> bool:
    """Return True if a French negation particle (`ne` / `n'`) precedes word `i` in the same clause."""
    for j in range(i - 1, max(-1, i - 7), -1):
        if any(c in _STOP_PUNCT_BETWEEN for c in words[j].ws_after):
            break
        wj_low = words[j].low
        if wj_low == "ne" or wj_low.startswith("n'"):
            return True
        if wj_low in _CLAUSE_BREAK_WORDS:
            break
    return False


def _looks_infinitive(w: WordTokenInfo) -> bool:
    return w.pos_first in ("VERB", "AUX") and ("Inf" in w.verbform or w.low.endswith(("er", "ir", "re", "oir")))


def plan_sentence_liaisons(
    words: Sequence[WordTokenInfo],
    onset_lexicon: OnsetLexicon,
) -> list[BoundaryDecision]:
    """Compute the single authoritative liaison plan for every adjacent vowel-onset pair."""
    decisions: list[BoundaryDecision] = []
    n = len(words)
    for i in range(n - 1):
        w1 = words[i]
        w2 = words[i + 1]
        # Only space-separated boundaries with NO intervening punctuation/quotes
        if not w1.ws_after or any(c in _STOP_PUNCT_BETWEEN for c in w1.ws_after):
            continue
        if not w2.raw:
            continue
        onset = onset_lexicon.classify(w2.raw)
        if onset == "CONSONANT":
            continue

        low1, low2 = w1.low, w2.low
        if not low1 or (low1[-1] not in _LATENT_FINAL_CHARS and low1 != "gentil"):
            continue
        # Never emit needless FORBID barriers on invariable fixed-consonant words (`pour`, `cet`, `avec`, `leur`, ...)
        if low1 in _FIXED_FINAL_CONS_NO_BARRIER:
            continue

        pref1, stem1 = _split_elided(low1)
        prev_w = words[i - 1] if (i >= 1 and not any(c in _STOP_PUNCT_BETWEEN for c in words[i - 1].ws_after)) else None
        prev2_w = words[i - 2] if (prev_w is not None and i >= 2 and not any(c in _STOP_PUNCT_BETWEEN for c in words[i - 2].ws_after)) else None
        next2_w = words[i + 2] if (i + 2 < n and not any(c in _STOP_PUNCT_BETWEEN for c in w2.ws_after)) else None
        next3_w = words[i + 3] if (next2_w is not None and i + 3 < n and not any(c in _STOP_PUNCT_BETWEEN for c in next2_w.ws_after)) else None
        prev_low = prev_w.low if prev_w else ""
        prev2_low = prev2_w.low if prev2_w else ""
        next2_low = next2_w.low if next2_w else ""

        def _make(status: str, cons: str, rule: str, alt: tuple[str, ...] | None = None) -> BoundaryDecision:
            if alt is None and cons:
                alt = _alt_for(low1, cons)
            return BoundaryDecision(i, w1.raw, w2.raw, status, cons, rule, alt)

        # ---- GATE 1: ABSOLUTE RIGHT-WORD BLOCKERS ----
        if onset in ("DISJUNCTIVE", "UNKNOWN_H"):
            decisions.append(_make("FORBID", "", f"G1_{onset}"))
            continue

        if low1 == "et":
            decisions.append(_make("FORBID", "", "G1_AFTER_ET"))
            continue

        # ---- SURFACE-SPAN PRECEDENCE GUARDS (before trusting spaCy!) ----

        # Guard A: Post-verbal inverted subject clitic & imperative enclitics -> ALWAYS FORBID!
        if "-" in low1 and low1 not in _NOT_INVERSION_NOUNS:
            if _INVERSION_RE.match(low1):
                decisions.append(_make("FORBID", "", "B2_INVERSION_EXT_FORBID"))
                continue
            if _IMPERATIVE_ENCLITIC_RE.match(low1):
                decisions.append(_make("FORBID", "", "B3_IMPERATIVE_ENCLITIC_EXT_FORBID"))
                continue

        # Guard A2: Indefinite pronoun "l'un" / "l'une" -> ALWAYS FORBID!
        if low1 in ("l'un", "l'une"):
            decisions.append(_make("FORBID", "", "A2_LUN_PRON_FORBID"))
            continue

        # Guard B: Exact "son" / "ton" DET vs NOUN disambiguation
        # Fixes BOTH "de son histoire / son offre / son avoir" AND
        # "Ce son étrange / Un ton agréable / le ton est / prise de son exceptionnelle / changement de ton inattendu"!
        if low1 in ("son", "ton"):
            is_nominal_de_son = prev_low in ("de", "sans") and (
                prev2_low in _NOMINAL_DE_SON_TON_PREV2
                or (prev_low == "sans" and w1.pos_last == "NOUN" and w2.pos_first == "ADJ")
            )
            if (
                prev_low in _OCCUPIED_DET_BEFORE_NOUN
                or is_nominal_de_son
                or low2 in _COPULA_AFTER_SING_NOUN
                or (w1.pos_last == "NOUN" and prev_low not in _PREPS_CONJS_BEFORE_POSS and i > 0)
            ):
                decisions.append(_make("FORBID", "", "A2_SON_TON_NOUN_FORBID"))
                continue
            if low2 not in ("et", "ou", "en", "à", "au", "aux", "avec", "of"):
                decisions.append(_make("REQUIRE", "n", "A2_SON_TON_DET_REQUIRE"))
                continue
            decisions.append(_make("FORBID", "", "A2_SON_TON_OTHER_FORBID"))
            continue

        # Guard C: Nominal "pas" ("Le pas hésitant du cheval")
        if low1 == "pas" and prev_low in _OCCUPIED_DET_BEFORE_NOUN:
            decisions.append(_make("FORBID", "", "A3_PAS_NOUN_FORBID"))
            continue

        # Guard D: Exact fixed idioms & lexicalized compounds (Class H — evaluated BEFORE productive rules!)
        if low1 == "quand":
            if low2 in _QUAND_ALLOWED_NEXT:
                decisions.append(_make("PREFER", "t", "H_QUAND_PRON"))
            else:
                decisions.append(_make("FORBID", "", "H_QUAND_OTHER_FORBID"))
            continue
        if low1 == "quant":
            if low2 in ("à", "au", "aux"):
                decisions.append(_make("REQUIRE", "t", "H_QUANT_A"))
            else:
                decisions.append(_make("FORBID", "", "H_QUANT_OTHER_FORBID"))
            continue
        if low1 == "comment":
            if low2 == "allez-vous":
                decisions.append(_make("REQUIRE", "t", "H_COMMENT_ALLEZ"))
            else:
                decisions.append(_make("FORBID", "", "H_COMMENT_FORBID"))
            continue
        if (low1 == "temps" and low2 == "en" and (prev_low == "de" or next2_low == "temps")) or (low1 == "temps" and low2 == "à" and next2_low == "autre"):
            decisions.append(_make("REQUIRE", "z", "H_IDIOM_TEMPS"))
            continue
        if (low1 == "mieux" and prev_low == "de" and low2 == "en" and next2_low == "mieux"):
            decisions.append(_make("REQUIRE", "z", "H_IDIOM_MIEUX_EN_MIEUX"))
            continue
        if (low1 == "bout" and low2 == "en" and next2_low == "bout") or (low1 == "fond" and low2 == "en" and next2_low == "comble") or (low1 == "pied" and low2 == "en" and next2_low == "cap") or (low1 == "mot" and low2 == "à" and next2_low == "mot") or (low1 == "point" and low2 == "à" and next2_low == "point") or (low1 == "nuit" and low2 == "et" and next2_low == "jour"):
            decisions.append(_make("REQUIRE", "t", "H_IDIOM_T"))
            continue
        if (low1 == "pas" and low2 == "à" and next2_low == "pas") or (low1 == "dos" and low2 == "à" and next2_low == "dos") or (low1 == "d'ores" and low2 == "et" and next2_low == "déjà"):
            decisions.append(_make("REQUIRE", "z", "H_IDIOM_Z"))
            continue
        if low1 == "petit" and low2 == "à" and next2_low == "petit":
            decisions.append(_make("REQUIRE", "t", "H_IDIOM_PETIT_A_PETIT"))
            continue
        if low1 == "accent" and low2 == "aigu":
            decisions.append(_make("REQUIRE", "t", "H_IDIOM_ACCENT_AIGU"))
            continue
        if low1 == "arts" and low2 == "et" and next2_low == "métiers":
            decisions.append(_make("REQUIRE", "z", "H_IDIOM_ARTS_ET_METIERS"))
            continue
        if low1 == "uns" and low2 == "aux" and next2_low == "autres":
            decisions.append(_make("PREFER", "z", "H_IDIOM_UNS_AUX_AUTRES"))
            continue
        if low1 == "grand" and w2.raw == "Est":
            decisions.append(_make("REQUIRE", "t", "H_ENTITY_GRAND_EST"))
            continue
        if low1 == "moyen" and low2 in ("âge", "orient"):
            decisions.append(_make("REQUIRE", "n", "H_ENTITY_MOYEN_AGE"))
            continue
        if low1 == "bon" and low2 == "appétit":
            decisions.append(_make("REQUIRE", "n", "H_IDIOM_BON_APPETIT"))
            continue
        if low1 == "bas" and low2 == "âge":
            decisions.append(_make("REQUIRE", "z", "H_IDIOM_BAS_AGE"))
            continue
        if low1 == "plein" and low2 in ("air", "hiver", "été", "essor"):
            decisions.append(_make("REQUIRE", "n", "H_IDIOM_PLEIN_AIR"))
            continue
        if low1 == "commun" and low2 == "accord":
            decisions.append(_make("REQUIRE", "n", "H_IDIOM_COMMUN_ACCORD"))
            continue
        if low1 == "sain" and low2 == "et" and next2_low == "sauf":
            decisions.append(_make("OMIT", "", "H_SAIN_ET_SAUF_OMIT"))
            continue
        if low1 == "rien":
            if low2 == "à" and next2_low in _RIEN_IDIOM_INF:
                decisions.append(_make("PREFER", "n", "H_RIEN_A_VOIR"))
            else:
                decisions.append(_make("OMIT", "", "H_RIEN_OTHER_OMIT"))
            continue
        if low1 == "fait":
            # Strictly finite present "il fait appel/attention" — NEVER past participle "il a fait attention"!
            if (
                low2 in _FAIT_IDIOM_NEXT
                and "Part" not in w1.verbform
                and prev_low not in _FAIT_AUX_OR_DET_PREV
            ):
                decisions.append(_make("PREFER", "t", "H_FAIT_IDIOM"))
            else:
                decisions.append(_make("OMIT", "", "H_FAIT_OTHER_OMIT"))
            continue
        if low1 == "était" and prev_low == "il" and low2 == "une" and next2_low == "fois":
            decisions.append(_make("PREFER", "t", "H_IL_ETAIT_UNE_FOIS"))
            continue
        if low1 == "c'était" and low2 in ("un", "une"):
            decisions.append(_make("PREFER", "t", "H_CETAIT_UN"))
            continue
        if low1 == "peut" and low2 == "être":
            decisions.append(_make("PREFER", "t", "H_PEUT_ETRE"))
            continue
        if (low1, low2) in _LEXICALIZED_PLUR_NOUN_ADJ:
            if low1 == "états" and (next2_low in ("par", "pour", "contre", "dans", "en") or w2.raw[0].islower()):
                decisions.append(_make("FORBID", "", "H_ETATS_UNIS_PART_FORBID"))
            elif low1 == "affaires" and next2_low in ("au", "à", "aux", "de", "du"):
                decisions.append(_make("FORBID", "", "H_AFFAIRES_NON_ENTITY_FORBID"))
            else:
                decisions.append(_make("PREFER", "z", "H_LEXICALIZED_NOUN_ADJ"))
            continue

        # ---- CLASS A: DETERMINERS & CONTRACTED ARTICLES (including elided `jusqu'aux`, `qu'aux`, `lorsqu'un`, `qu'aucun`) ----
        if stem1 in _DET_PLUR_ALWAYS and (not pref1 or stem1 in ("aux",)):
            # Guard possessive pronoun "les leurs / des leurs / aux leurs ont gagné"!
            if low1 == "leurs" and prev_low in ("les", "des", "aux"):
                decisions.append(_make("FORBID", "", "A1_LES_LEURS_PRON_FORBID"))
                continue
            if low1 == "les" and (w2.pos_first in ("VERB", "AUX") or low2 in _CLITIC_RIGHT_HOSTS):
                decisions.append(_make("REQUIRE", "z", "B1_PROCLITIC_LES"))
            else:
                decisions.append(_make("REQUIRE", "z", "A1_DET_PLUR_ALWAYS"))
            continue

        if low1 in ("toutes", "diverses"):
            decisions.append(_make("FORBID", "", "A1_FEM_ENCHAINEMENT_ONLY"))
            continue

        if stem1 in _DET_PLUR_MOD_ONLY and (not pref1 or pref1 in ("d", "qu", "lorsqu", "jusqu")):
            if w2.pos_first in ("NOUN", "ADJ", "PROPN") or low2 in ("autres", "uns", "unes"):
                if w1.pos_last in ("DET", "ADJ") or (stem1 in ("autres", "plusieurs", "certains", "certaines", "différents", "différentes", "divers") and w2.pos_first in ("NOUN", "ADJ")):
                    decisions.append(_make("REQUIRE", "z", "A1_DET_PLUR_MOD"))
                    continue
            decisions.append(_make("FORBID", "", "A1_PRON_PLUR_FORBID"))
            continue

        if stem1 in _DET_SING_N and (not pref1 or pref1 in ("d", "qu", "lorsqu", "puisqu", "quoiqu", "presqu", "jusqu")):
            if w2.pos_first in ("NOUN", "ADJ", "PROPN", "NUM") or low2 in ("autre", "autres", "être", "avoir"):
                decisions.append(_make("REQUIRE", "n", "A2_DET_SING_N"))
            else:
                decisions.append(_make("FORBID", "", "A2_DET_SING_NON_NP_FORBID"))
            continue

        # ---- CLASS B: PRE-VERBAL CLITIC PRONOUNS (INCLUDING ELISIONS & INFINITIVAL GROUPS!) ----
        if stem1 in _PROCLITIC_Z and (not pref1 or stem1 in ("ils", "elles")):
            # Post-prepositional tonic pronoun guard:
            #   "Chacun de nous a", "l'un de vous est", "d'entre elles ont", "pour vous en particulier",
            #   "pour nous impossible", "pour elles uniquement", "de nous en bien", "chez nous elle dort" -> FORBID!
            #   "pour nous aider", "pour vous aider", "sans vous en parler", "pour nous autres" -> REQUIRE!
            if prev_low in _PREP_BEFORE_TONIC_PRON or prev_low.endswith("'"):
                if stem1 in ("nous", "vous") and (
                    _looks_infinitive(w2)
                    or (low2 in _CLITIC_RIGHT_HOSTS and next2_w is not None and _looks_infinitive(next2_w))
                    or low2 == "autres"
                ):
                    decisions.append(_make("REQUIRE", "z", "B1_PROCLITIC_INF_Z"))
                else:
                    decisions.append(_make("FORBID", "", "B1_TONIC_POST_PREP_FORBID"))
                continue

            is_clitic_en_y = (
                low2 == "y"
                or (
                    low2 == "en"
                    and (
                        w2.pos_first == "PRON"
                        or (next2_w is not None and (next2_w.pos_first in ("VERB", "AUX") or next2_low in _SPACY_MISTAGGED_VERBS))
                    )
                )
            )
            if (
                w2.pos_first in ("VERB", "AUX")
                or is_clitic_en_y
                or (stem1 in ("nous", "vous") and low2 == "autres")
                or (
                    stem1 in ("nous", "vous", "ils", "elles")
                    and low2 not in _ADV_MISTAGGED_NOUN
                    and (low2 in _SPACY_MISTAGGED_VERBS or bool(_VERB_ENDING_FALLBACK_RE.search(low2)))
                )
            ):
                decisions.append(_make("REQUIRE", "z", "B1_PROCLITIC_Z"))
            else:
                decisions.append(_make("FORBID", "", "B1_TONIC_PRON_FORBID"))
            continue

        if stem1 in _PROCLITIC_N:
            if low1 == "en" or (stem1 == "en" and pref1 in ("jusqu", "qu")):
                if low2 not in ("et", "ou"):
                    decisions.append(_make("REQUIRE", "n", "B1_D1_EN"))
                    continue
                decisions.append(_make("FORBID", "", "B1_D1_EN_FORBID"))
                continue
            # All other -n proclitics (`on`, `l'on`, `qu'on`, `lorsqu'on`, `puisqu'on`, `j'en`, `s'en`, `d'en`, ...)
            is_clitic_en_y = (
                low2 == "y"
                or (
                    low2 == "en"
                    and (
                        w2.pos_first == "PRON"
                        or (next2_w is not None and (next2_w.pos_first in ("VERB", "AUX") or next2_low in _SPACY_MISTAGGED_VERBS))
                    )
                )
            )
            if (
                w2.pos_first in ("VERB", "AUX")
                or is_clitic_en_y
                or low2 in _SPACY_MISTAGGED_VERBS
                or bool(_VERB_ENDING_FALLBACK_RE.search(low2))
            ):
                decisions.append(_make("REQUIRE", "n", "B1_PROCLITIC_N"))
            else:
                decisions.append(_make("FORBID", "", "B1_PROCLITIC_N_FORBID"))
            continue

        # ---- CLASS C: NUMERALS MODIFYING NOUN / ADJ / PROPN (NEVER DATES/PREPS/VERBS/CLOCK-TIMES) ----
        if low1 == "vingt":
            if low2 == "et" and next2_low in ("un", "une", "unième", "unièmes"):
                # Calendar date span ("le vingt et un août", "le vingt et un septembre") is ALWAYS numeral 21 (/t/)!
                is_date_month = (
                    next2_low == "un"
                    and next3_w is not None
                    and next3_w.low in _ALL_MONTHS
                )
                # Guard clock time / non-date conjunction: "dix-huit heures vingt et un taxi" (`taxi` is singular NOUN!),
                # "j'en ai vingt et un ami arrive". Real numeral `21` takes plural nouns (`21 chapitres`, `21 candidats`),
                # calendar months (`le 21 août`), scales (`21 mille`), or end-of-phrase (`18h21.`)!
                # NOTE: spaCy often mistags plural nouns after "un" as Sing ("vingt et un candidats" -> Sing),
                # so rely on orthographic plural (-s/-x/-z) minus `_INVARIANT_SING_S_NOUNS` ("un bus")!
                is_truly_singular = (
                    next3_w is not None
                    and (not next3_w.low.endswith(("s", "x", "z")) or next3_w.low in _INVARIANT_SING_S_NOUNS)
                )
                is_conj_sing_np = (
                    not is_date_month
                    and next2_low in ("un", "une")
                    and next3_w is not None
                    and next3_w.pos_first in ("NOUN", "ADJ")
                    and is_truly_singular
                    and next3_w.low not in ("mille", "million", "milliard", "cent", "pour")
                )
                if is_conj_sing_np:
                    decisions.append(_make("FORBID", "", "C1_VINGT_CLOCK_CONJ_FORBID"))
                else:
                    decisions.append(_make("REQUIRE", "t", "C1_VINGT_ET_UN"))
            elif low2 not in _NUM_BLOCK_NEXT and (w2.pos_first in ("NOUN", "ADJ", "PROPN") or low2 in ("autre", "autres")):
                decisions.append(_make("PREFER", "t", "C1_VINGT_NOUN"))
            else:
                decisions.append(_make("FORBID", "", "C1_VINGT_FORBID"))
            continue

        if low1 == "cent":
            # General cardinal rule ("cent euros", "cent ans", "cent amis", "cent arbres", "cent Américains")
            # Guarding "pour cent" and "cent un / cent onze / cent au total"!
            if prev_low != "pour" and low2 not in _NUM_BLOCK_NEXT and (w2.pos_first in ("NOUN", "ADJ", "PROPN") or low2 in ("autre", "autres")):
                decisions.append(_make("REQUIRE", "t", "C1_CENT_NOUN"))
            else:
                decisions.append(_make("FORBID", "", "C1_CENT_FORBID"))
            continue

        if _NUM_UN_COMPOUND_RE.match(low1):
            if low2 not in _NUM_BLOCK_NEXT and (w2.pos_first in ("NOUN", "ADJ", "PROPN") or low2 in ("autre", "autres")):
                decisions.append(_make("REQUIRE", "n", "C1_NUM_UN_COMPOUND"))
            else:
                decisions.append(_make("FORBID", "", "C1_NUM_UN_FORBID"))
            continue

        if low1 in _NUM_Z_BASE or _NUM_Z_COMPOUND_RE.match(low1):
            if low1 == "deux" and ((low2 == "ou" and next2_low == "trois") or (low2 == "à" and next2_low == "deux")):
                decisions.append(_make("PREFER", "z", "C1_DEUX_IDIOM"))
            elif low1 == "trois" and low2 == "à" and next2_low == "trois":
                decisions.append(_make("PREFER", "z", "C1_TROIS_IDIOM"))
            elif low2 not in _NUM_BLOCK_NEXT and (w2.pos_first in ("NOUN", "ADJ", "PROPN") or low2 in ("autre", "autres")):
                decisions.append(_make("REQUIRE", "z", "C1_NUM_Z_NOUN"))
            else:
                decisions.append(_make("FORBID", "", "C1_NUM_Z_FORBID"))
            continue

        if _NUM_NEUF_RE.match(low1):
            if low2 in ("heures", "ans"):
                decisions.append(_make("REQUIRE", "v", "C1_NEUF_HEURES_ANS"))
            else:
                decisions.append(_make("FORBID", "", "C1_NEUF_KEEP_F"))
            continue

        if _NUM_HUIT_RE.match(low1):
            if low2 not in ("et", "ou"):
                decisions.append(_make("REQUIRE", "t", "C1_HUIT_VOWEL"))
            else:
                decisions.append(_make("FORBID", "", "C1_HUIT_CONJ"))
            continue

        # ---- CLASS D: MONOSYLLABIC PREPOSITIONS ----
        if low1 in _PREP_MONO_Z:
            if low1 in ("chez", "sans") and w2.pos_first == "PROPN":
                decisions.append(_make("OMIT", "", "D1_PREP_PROPN_OMIT"))
            else:
                decisions.append(_make("REQUIRE", "z", "D1_PREP_MONO_Z"))
            continue

        if low1 == "dès":
            if low2 in _DES_ALLOWED_NEXT or w2.pos_first in ("NOUN", "DET", "ADV"):
                decisions.append(_make("PREFER", "z", "D1_DES_TEMPORAL"))
            else:
                decisions.append(_make("OMIT", "", "D1_DES_OMIT"))
            continue

        # ---- CLASS F: MONOSYLLABIC DEGREE ADVERBS (CHECKED BEFORE ADJ!) ----
        if low1 == "très":
            if low2 not in ("et", "ou"):
                decisions.append(_make("REQUIRE", "z", "F1_TRES"))
            else:
                decisions.append(_make("FORBID", "", "F1_TRES_FORBID"))
            continue

        if low1 == "plus":
            if (prev_low == "qui" and low2 == "est") or (prev_low == "de" and low2 == "en" and next2_low == "plus") or (low2 == "ou" and next2_low == "moins"):
                decisions.append(_make("REQUIRE", "z", "F1_PLUS_IDIOM"))
            elif _has_clause_negation(words, i):
                decisions.append(_make("OMIT", "", "F1_PLUS_CLAUSE_NEG_OMIT"))
            elif low2 == "à" and next2_low == "l'aise":
                decisions.append(_make("PREFER", "z", "F1_PLUS_A_LAISE"))
            elif w2.pos_first in ("ADJ", "ADV") and low2 not in ("aujourd'hui", "avant", "après", "ici", "alors", "ainsi", "aussi"):
                decisions.append(_make("PREFER", "z", "F1_PLUS_DEG"))
            elif w2.pos_first == "VERB" and ("Part" in w2.verbform or (not w2.verbform and _PARTICIPLE_FALLBACK_RE.search(low2))):
                decisions.append(_make("PREFER", "z", "F1_PLUS_PART"))
            else:
                decisions.append(_make("OMIT", "", "F1_PLUS_NEG_OR_OTHER_OMIT"))
            continue

        if low1 == "moins":
            if prev_low == "de" and low2 == "en" and next2_low == "moins":
                decisions.append(_make("REQUIRE", "z", "F1_MOINS_IDIOM"))
            elif w2.pos_first in ("ADJ", "ADV") and low2 not in ("aujourd'hui", "avant", "après", "ici", "alors", "aussi"):
                decisions.append(_make("PREFER", "z", "F1_MOINS_DEG"))
            elif w2.pos_first == "VERB" and ("Part" in w2.verbform or (not w2.verbform and _PARTICIPLE_FALLBACK_RE.search(low2))):
                decisions.append(_make("PREFER", "z", "F1_MOINS_PART"))
            else:
                decisions.append(_make("OMIT", "", "F1_MOINS_OMIT"))
            continue

        if low1 == "bien":
            if low2 in _BIEN_FIXED_NEXT:
                if low2 == "à" and next2_low != "vous":
                    decisions.append(_make("OMIT", "", "F1_BIEN_A_OMIT"))
                elif low2 == "au" and next2_low != "contraire":
                    decisions.append(_make("OMIT", "", "F1_BIEN_AU_OMIT"))
                else:
                    decisions.append(_make("PREFER", "n", "F1_BIEN_FIXED"))
            elif w2.pos_first == "ADJ" and _is_same_head(w1, w2) and low2 not in ("anglais", "français", "espagnol", "allemand", "italien"):
                decisions.append(_make("PREFER", "n", "F1_BIEN_ADJ"))
            else:
                decisions.append(_make("OMIT", "", "F1_BIEN_OMIT"))
            continue

        if low1 == "tout":
            # Fixed multi-word `tout` idioms ALWAYS override completed-verb guard!
            # ("Il a tout à fait raison", "Il a tout à coup compris", "Il a mangé tout en parlant",
            #  "Elle a tout aussi bien compris", "Tout ou rien")
            is_tout_fixed_idiom = (
                (low2 == "à" and next2_low in ("fait", "coup", "l'heure"))
                or (low2 == "au" and next2_low in ("plus", "long", "moins"))
                or (low2 == "en" and next2_low.endswith("ant"))
                or (low2 == "aussi" and next2_w is not None and next2_w.pos_first in ("ADJ", "ADV"))
                or (low2 == "ou" and next2_low == "rien")
            )
            if is_tout_fixed_idiom:
                decisions.append(_make("REQUIRE", "t", "F1_TOUT_IDIOM"))
            elif prev_low in _COMPLETED_VERB_BEFORE_TOUT and low2 in _TOUT_OBJ_BLOCK_NEXT:
                decisions.append(_make("FORBID", "", "F1_TOUT_OBJ_FORBID"))
            elif low2 in _TOUT_FIXED_NEXT or low2 in ("autour", "essoufflé", "essoufflée"):
                decisions.append(_make("REQUIRE", "t", "F1_TOUT_FIXED"))
            elif (w1.pos_last == "DET" and w2.pos_first == "NOUN") or (w1.pos_last == "ADV" and (w2.pos_first in ("ADJ", "ADV") or (w2.pos_first == "VERB" and ("Part" in w2.verbform or (not w2.verbform and _PARTICIPLE_FALLBACK_RE.search(low2)))))):
                decisions.append(_make("REQUIRE" if w1.pos_last == "DET" else "PREFER", "t", "F1_TOUT_DET_OR_ADV"))
            else:
                decisions.append(_make("OMIT", "", "F1_TOUT_OMIT"))
            continue

        # ---- CLASS G: HIGH-FREQUENCY COPULA & 3PL AUXILIARY (`est`, `sont`, `ont`) ----
        if stem1 in _EST_FORMS and (not pref1 or pref1 in ("c", "n", "s", "l", "qu")):
            if w1.raw.replace("’", "'") in ("Est", "l'Est", "L'Est") and w1.pos_last in ("NOUN", "PROPN"):
                decisions.append(_make("FORBID", "", "G_CARDINAL_EST"))
            elif low2 in ("et", "ou", "ni"):
                decisions.append(_make("FORBID", "", "G_EST_CONJ_FORBID"))
            else:
                decisions.append(_make("PREFER", "t", "G_EST"))
            continue

        if low1 in _SONT_FORMS:
            if low2 in ("et", "ou", "ni"):
                decisions.append(_make("FORBID", "", "G_SONT_CONJ_FORBID"))
            else:
                decisions.append(_make("PREFER", "t", "G_SONT"))
            continue

        if stem1 in _ONT_FORMS and (not pref1 or pref1 == "n"):
            if low2 in ("et", "ou", "ni"):
                decisions.append(_make("FORBID", "", "G_ONT_CONJ_FORBID"))
            else:
                decisions.append(_make("PREFER", "t", "G_ONT"))
            continue

        if low1 == "suis":
            # Finite 1sg `être` (`je suis aux ordres`, `je suis arrivé`, `je suis un ami`) -> PREFER "z";
            # strictly guard transitive `suivre` (`je suis une avenue/affaire/étude/...`, `VERB + DET`) and `et/ou/ni`!
            _SUIVRE_OBJS = (
                "avenue", "allée", "route", "piste", "voie", "rue", "étape", "adresse", "idée",
                "enquête", "affaire", "histoire", "opération", "émission", "évolution", "étude",
                "analyse", "formation", "instruction", "orientation", "aventure", "étoile", "ombre",
                "itinéraire", "indication", "impulsion", "approche", "activité", "action", "ordre",
            )
            is_suivre = (w1.pos_last == "VERB" and w2.pos_first == "DET" and low2 in ("un", "une")) or (
                low2 in ("un", "une") and next2_low in _SUIVRE_OBJS
            )
            is_etre_suis = (
                low2 not in ("et", "ou", "ni")
                and not is_suivre
                and (w1.pos_last == "AUX" or (prev_low in ("je", "ne", "n'", "j'y", "en") and w2.pos_first in ("ADP", "ADJ", "ADV", "VERB")))
            )
            if is_etre_suis:
                decisions.append(_make("PREFER", "z", "G_SUIS"))
            else:
                decisions.append(_make("FORBID", "", "G_SUIS_SUIVRE_OR_CONJ_FORBID"))
            continue

        # ---- CLASS E: PRENOMINAL ADJECTIVES MODIFYING IMMEDIATELY FOLLOWING NOUN ----
        if stem1 in _PRENOM_SING_ADJ_CONS and (not pref1 or pref1 in ("l", "d", "qu")):
            has_intro = bool(pref1 in ("l", "d")) or prev_low in _PRENOM_ADJ_INTRO
            is_adj_before_noun = (
                w2.pos_first in ("NOUN", "PROPN")
                and (
                    w1.pos_last == "ADJ"
                    or (stem1 == "saint" and w2.pos_first == "PROPN")
                    or (has_intro and w1.pos_last != "NOUN" and stem1 != "moyen")
                    or (has_intro and stem1 in ("ancien", "excellent", "petit", "grand", "bon", "gentil", "divin", "premier", "dernier", "second", "parfait", "gros", "mauvais", "vieux", "joyeux", "heureux") and w2.pos_first == "NOUN")
                )
            )
            # Narrow spaCy 3.8.0 mistag rescue for "un gentil enfant" (gentil=NOUN, enfant=ADJ)
            # and "l'ancien élève" (ancien=ADJ dep=amod -> élève=VERB/nsubj)
            is_spacy_noun_swapped = has_intro and low2 in _SPACY_MISTAGGED_HEAD_NOUNS and (
                w2.pos_first == "ADJ" or (w1.pos_last == "ADJ" and w1.dep == "amod" and w1.head_idx >= w2.start and w1.head_idx < w2.end)
            )
            # Scoped `gentil`-only rescue: fr_core_news_lg tags `gentil` as NOUN and mis-tags following
            # vowel-initial nouns (`artisan`, `oncle`, `hôte`, `élève`, `invité`, `ours`, `habitant`)
            # as ADJ/PROPN/VERB/ADV. Guard participial `habitant à/en/dans/près/chez`.
            is_gentil_head_noun = (
                stem1 == "gentil"
                and has_intro
                and low2 in _GENTIL_HEAD_NOUNS
                and not (low2 == "habitant" and next2_low in ("à", "en", "dans", "près", "chez"))
            )
            # Double prenominal adj ONLY when a NOUN follows `w2` ("un bon ancien ami"), NEVER "un moyen efficace."!
            is_double_prenom_adj = (
                w1.pos_last == "ADJ"
                and w2.pos_first == "ADJ"
                and next2_w is not None
                and next2_w.pos_first in ("NOUN", "PROPN")
            )
            if is_adj_before_noun or is_spacy_noun_swapped or is_gentil_head_noun or is_double_prenom_adj:
                c = _PRENOM_SING_ADJ_CONS[stem1]
                decisions.append(_make("PREFER", c, "E1_PRENOM_SING_ADJ"))
                continue
            decisions.append(_make("FORBID", "", "E1_SING_ADJ_NON_NOUN_FORBID"))
            continue

        # Plural prenominal adjectives (`de beaux yeux`, `ses aimables enfants`, `de grands arbres`)
        # Strictly requires rightward attachment (`w1.head_idx >= w2.start` or `w2.head_idx == w1.start`)
        # so postnominal `amod` ("des tarifs spéciaux été comme hiver") NEVER falsely liaises,
        # and excludes feminine `-ses`/`-ces` adjectives (no `/s z/` cluster!).
        if low1.endswith(("s", "x")) and not low1.endswith(("ses", "ces")) and w2.pos_first == "NOUN" and low2 not in _ADV_MISTAGGED_NOUN:
            is_rightward_plur_adj = (
                w1.pos_last == "ADJ"
                and ("Plur" in w1.number or low1.endswith("x"))
                and (
                    (w1.dep == "amod" and w1.head_idx >= w2.start)
                    or (w1.head_idx >= w2.start and w1.head_idx < w2.end)
                    or (w2.head_idx >= w1.start and w2.head_idx < w1.end)
                    or (prev_low in _PRENOM_ADJ_INTRO and w1.head_idx >= w1.start)
                )
            )
            # Narrow spaCy 3.8.0 mistag rescue for "ses aimables enfants" (`aimables=NOUN`, `enfants=NOUN dep=nmod`)
            is_spacy_aimables_rescue = (
                prev_low in _PRENOM_ADJ_INTRO
                and low1.endswith(_PRENOM_PLUR_ADJ_MISTAG_SUFFIXES)
                and w2.dep == "nmod"
                and w2.head_idx == w1.start
            )
            if is_rightward_plur_adj or is_spacy_aimables_rescue:
                decisions.append(_make("REQUIRE", "z", "E2_PRENOM_PLUR_ADJ"))
                continue

        # ---- DEFAULT = FORBID! (Zero eSpeak-NG weird liaison can ever leak!) ----
        decisions.append(_make("FORBID", "", "DEFAULT_FORBID"))

    return decisions


def apply_plan_barriers(norm_text: str, words: Sequence[WordTokenInfo], plan: Sequence[BoundaryDecision]) -> str:
    """Insert invisible `LIAISON_BARRIER` (U+2060) at every FORBID/OMIT boundary before eSpeak-NG."""
    block_after = {d.word_idx for d in plan if not d.allow_liaison}
    if not block_after:
        return norm_text
    parts: list[str] = []
    cursor = 0
    for w in words:
        parts.append(norm_text[cursor : w.end])
        cursor = w.end
        if w.idx in block_after:
            parts.append(f" {LIAISON_BARRIER} ")
            cursor = w.end + len(w.ws_after)
    parts.append(norm_text[cursor:])
    return "".join(parts)


def _word_phone_spans(symbols: list[str]) -> list[tuple[int, int]]:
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


def _place_stress_simple(phones: Sequence[str], st_max: int) -> list[int]:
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


def _is_unstressed_proclitic_at(words: Sequence[WordTokenInfo], wi: int) -> bool:
    """True when `words[wi]` is an unstressed proclitic (DET/ADP/CCONJ/SCONJ/proclitic PRON)
    that must NEVER keep utterance-final `stress=1` induced by a `\u2060` subpiece split!"""
    w = words[wi]
    pref, stem = _split_elided(w.low)
    if stem not in _UNSTRESSED_PROCLITIC_STEMS:
        return False
    if w.low in ("l'un", "l'une"):
        return False
    prev_low = words[wi - 1].low if wi >= 1 else ""
    if stem in ("son", "ton", "pas") and (prev_low in _OCCUPIED_DET_BEFORE_NOUN or w.pos_last == "NOUN"):
        return False
    if stem == "leurs" and prev_low in ("les", "des", "aux"):
        return False
    if stem in ("nous", "vous", "ils", "elles") and (prev_low in _PREP_BEFORE_TONIC_PRON or prev_low.endswith("'")):
        return False
    return True


def _expected_stray_cons(low1: str) -> tuple[str, ...]:
    if not low1:
        return ()
    c = low1[-1]
    if c in ("s", "x", "z"):
        return ("z",)
    if c in ("t", "d"):
        return ("t",)
    if c == "n":
        return ("n",)
    if c == "r":
        return ("ʁ",)
    if c == "p":
        return ("p",)
    return ()


def enforce_plan_on_phones(
    symbols: list[str],
    stress: list[int],
    words: Sequence[WordTokenInfo],
    plan: Sequence[BoundaryDecision],
) -> tuple[list[str], list[int], dict[str, int]]:
    """Single post-eSpeak boundary verifier & enforcer!

    - On every `REQUIRE` / `PREFER` boundary: verifies `cons` is present and matches oral/voicing
      alternants (`bon -> b ɔ n`, `divin -> d i v i n`, `neuf -> n œ v`, `son -> s ɔ̃ n`,
      `dix-huit -> ... t`, `quatre-vingt-un -> ... n`).
    - On every `FORBID` / `OMIT` boundary: strips stray left-attached AND right-attached liaison
      consonants (including `est-on` `/n/` and `des HLM` `/z/`), reduces `six/dix/huit` before
      disjunctive nouns (`six héros -> s i`), protects lexical consonants (`tous ont`, `le six avril`,
      `neuf euros`, `le fils arrive`), and zeroes out subpiece-induced `stress=1` on proclitics!
    """
    stats = {"enforced": 0, "stripped": 0, "unaligned": 0, "proclitic_stress_fixed": 0}
    if not plan:
        return symbols, stress, stats
    spans = _word_phone_spans(symbols)
    if len(spans) != len(words):
        stats["unaligned"] += 1
        return symbols, stress, stats

    # Work right-to-left so earlier span indices stay valid!
    for d in sorted(plan, key=lambda x: x.word_idx, reverse=True):
        wi = d.word_idx
        a, b = spans[wi]
        seg = symbols[a:b]
        if not seg:
            continue
        low1 = words[wi].low
        st_max = max(stress[a:b]) if b > a else 0

        if d.allow_liaison:
            if d.left_alternant is not None:
                if tuple(seg) != d.left_alternant:
                    base = _base_for(low1)
                    # Plausibility check: apply alternant if seg is base, nasal+cons (`b ɔ̃ n` -> `b ɔ n`),
                    # or same onset / compatible length (never overwrite an unrelated misaligned word!)
                    is_known_var = base is not None and (
                        tuple(seg) == base
                        or tuple(seg) == base + (d.cons,)
                        or (len(seg) == len(d.left_alternant) and seg[0] == d.left_alternant[0])
                    )
                    is_missing_cons_plausible = (
                        seg[-1] != d.cons
                        and abs(len(seg) - len(d.left_alternant)) <= 2
                        and (not seg or not d.left_alternant or seg[0] == d.left_alternant[0] or (seg[0] in VOWEL_SET and d.left_alternant[0] in VOWEL_SET))
                    )
                    if is_known_var or is_missing_cons_plausible:
                        rep = list(d.left_alternant)
                        rep_st = _place_stress_simple(rep[:-1], st_max) + [0]
                        symbols = symbols[:a] + rep + symbols[b:]
                        stress = stress[:a] + rep_st + stress[b:]
                        stats["enforced"] += 1
            elif d.cons:
                if seg[-1] != d.cons:
                    if d.cons == "z" and seg[-1] == "s" and low1.endswith(("six", "dix")):
                        symbols[b - 1] = "z"
                        stats["enforced"] += 1
                    elif d.cons == "v" and seg[-1] == "f" and low1.endswith("neuf"):
                        symbols[b - 1] = "v"
                        stats["enforced"] += 1
                    elif d.cons == "z" and low1.endswith(("s", "x")) and seg[-1] not in ("s", "z"):
                        symbols = symbols[:b] + ["z"] + symbols[b:]
                        stress = stress[:b] + [0] + stress[b:]
                        stats["enforced"] += 1
                    elif d.cons == "t" and low1.endswith(("huit", "t", "d")) and seg[-1] != "t":
                        symbols = symbols[:b] + ["t"] + symbols[b:]
                        stress = stress[:b] + [0] + stress[b:]
                        stats["enforced"] += 1
                    elif d.cons == "n" and low1.endswith("un") and seg[-1] != "n":
                        symbols = symbols[:b] + ["n"] + symbols[b:]
                        stress = stress[:b] + [0] + stress[b:]
                        stats["enforced"] += 1
                    elif d.cons == "ʁ" and low1.endswith("er") and seg[-1] != "ʁ":
                        symbols = symbols[:b] + ["ʁ"] + symbols[b:]
                        stress = stress[:b] + [0] + stress[b:]
                        stats["enforced"] += 1
        else:
            # 1. Strip stray right-attached liaison consonant on w2 if eSpeak shifted it across `<sp>`
            if wi + 1 < len(spans):
                na, nb = spans[wi + 1]
                w2_low = words[wi + 1].low
                stray_cs = _expected_stray_cons(low1)
                if (
                    nb - na >= 2
                    and w2_low
                    and w2_low[0] in _VOWEL_OR_H_START
                    and symbols[na] in stray_cs
                    and symbols[na + 1] in VOWEL_SET
                ):
                    symbols = symbols[:na] + symbols[na + 1 :]
                    stress = stress[:na] + stress[na + 1 :]
                    stats["stripped"] += 1

            # 2. Pre-disjunctive noun reduction for `six` / `dix` / `huit` ("six héros -> s i", "dix haricots -> d i", "huit héros -> y i")
            #    Strictly guarded against dates ("le six avril") and non-nouns ("les six ont")!
            if (
                d.rule in ("G1_DISJUNCTIVE", "G1_UNKNOWN_H")
                and wi + 1 < len(words)
                and words[wi + 1].pos_first in ("NOUN", "ADJ", "PROPN")
                and words[wi + 1].low not in _MONTHS_VOWEL
            ):
                if low1 == "six" and seg == ["s", "i", "s"]:
                    symbols = symbols[:a] + ["s", "i"] + symbols[b:]
                    stress = stress[:a] + _place_stress_simple(["s", "i"], st_max) + stress[b:]
                    stats["stripped"] += 1
                    b = a + 2
                    seg = symbols[a:b]
                elif low1 == "dix" and seg == ["d", "i", "s"]:
                    symbols = symbols[:a] + ["d", "i"] + symbols[b:]
                    stress = stress[:a] + _place_stress_simple(["d", "i"], st_max) + stress[b:]
                    stats["stripped"] += 1
                    b = a + 2
                    seg = symbols[a:b]
                elif low1 == "huit" and seg == ["y", "i", "t"]:
                    symbols = symbols[:a] + ["y", "i"] + symbols[b:]
                    stress = stress[:a] + _place_stress_simple(["y", "i"], st_max) + stress[b:]
                    stats["stripped"] += 1
                    b = a + 2
                    seg = symbols[a:b]

            # 3. Strip stray left-attached liaison consonant on w1 (known base OR inverted `-on`)
            base = _base_for(low1)
            if base is not None and tuple(seg) != base:
                alt_l = _alt_for(low1, seg[-1]) if seg else None
                if (alt_l is not None and tuple(seg) == alt_l) or (
                    len(seg) == len(base) + 1
                    and tuple(seg[:-1]) == base
                    and seg[-1] in ("z", "t", "n", "ʁ", "p", "j")
                ):
                    rep = list(base)
                    rep_st = _place_stress_simple(rep, st_max)
                    symbols = symbols[:a] + rep + symbols[b:]
                    stress = stress[:a] + rep_st + stress[b:]
                    b = a + len(rep)
                    stats["stripped"] += 1
            elif low1.endswith("-on") and len(seg) >= 2 and seg[-1] == "n" and seg[-2] == "ɔ̃":
                # Strip stray /n/ on inverted `-on` ("Est-on allé" -> `ɛ t ɔ̃`)
                symbols = symbols[: b - 1] + symbols[b:]
                stress = stress[: b - 1] + stress[b:]
                b -= 1
                stats["stripped"] += 1

            # 4. Proclitic stress=0 protection across `\u2060` splits (`les héros`, `un hangar`, `en haut`, ...)
            if _is_unstressed_proclitic_at(words, wi) and any(x > 0 for x in stress[a:b]):
                stress[a:b] = [0] * (b - a)
                stats["proclitic_stress_fixed"] += 1

    return symbols, stress, stats
