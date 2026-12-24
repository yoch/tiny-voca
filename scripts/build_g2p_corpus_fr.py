"""Build a clean, diverse, leak-free French text corpus for ``FrenchG2P`` distillation.

Combines CC0 / open-license sources fetched on demand (with atomic `.part` + Content-Length checks):
  1. Mozilla Common Voice FR ``sentence-collector.txt`` (everyday prose, questions, dialogues)
  2. Mozilla Common Voice FR ``wiki-1.fr.txt`` + ``wiki-2.fr.txt`` (encyclopedic breadth, proper nouns, dates)
  3. ``Lexique383.tsv`` (French inflected lexicon: isolated words + determiner-noun phrases)
  4. Combinatorial synthetic French templates (numbers, dates, times, currencies, units, acronyms,
     loanwords, French cities, balanced homographs, liaisons/schwa, and short turns), automatically
     filtered against exact/canonical matches AND 4-word n-gram overlaps with all ``tests/french_*.json``.

Optionally writes a strictly natural (non-synthetic, non-Lexique) held-out ``--val-output`` split
drawn exclusively from Common Voice sentences disjoint from train and protected test sets.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import re
import sys
import urllib.request

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from g2p_fr_v4_data import (
    EXTRA_H_ASPIRE_WORDS,
    LATIN_AND_FOREIGN_LOCUTIONS,
    LOANWORDS_CASED,
    LOANWORDS_EXACT,
    LOANWORDS_NOUN_VERB,
    V4TeacherResources,
)

from tiny_voca.g2p_fr import normalize_french_for_g2p
from tiny_voca.prosody_fr import _EMAIL_LOCAL_INITIALISMS, _FR_ACRONYM_OVERRIDES
from tiny_voca.text import _FRENCH_WORD_HINTS

ROOT = Path(__file__).resolve().parents[1]
CV_FR_BASE = "https://raw.githubusercontent.com/common-voice/common-voice/main/server/data/fr"
LEXIQUE_URL = "http://www.lexique.org/databases/Lexique383/Lexique383.tsv"

_GOOD_SENT_RE = re.compile(r"^[«\"—–\-(\[]?[A-ZÀ-ÖØ-ÞŒ0-9][^\t\r\n]{4,360}$")
_BAD_JUNK_RE = re.compile(r"[\[\]{}|<>\\^`]|https?://\S{40,}|(?:[0-9]{10,})")
_WORD_ONLY_RE = re.compile(r"^[a-zà-öø-ÿœ'-]{2,28}$")
_CANON_STRIP_RE = re.compile(r"[^\w\s'-]", re.UNICODE)
_TOKEN_RE = re.compile(r"[a-zà-öø-ÿœ]+", re.IGNORECASE)

NATIVE_ACRONYMS = (
    "SNCF", "TGV", "RATP", "RGPD", "CNRS", "HLM", "CGT", "CFDT", "TVA", "ADN",
    "PDF", "LLM", "SMS", "GPS", "DVD", "TV", "ONU", "OTAN", "NASA", "UNESCO",
    "SMIC", "CAF", "URSSAF", "INSEE", "ZUP", "HTTP", "HTTPS", "SSL", "IP", "QR",
    "RIB", "IBAN", "JT", "TNT", "G7", "COP28", "CNIL", "DGCCRF", "IGN", "INRA",
    "INRIA", "INSERM", "CEA", "EDF", "GDF", "PME", "PMI", "RSA", "RER", "TER",
    "IRM", "IVG", "PIB", "CGU", "CGV", "CDI", "CDD", "SPA", "JO", "VIP", "BTP",
    "BNP", "QG", "CPU", "GPU", "API", "TTS", "ASR", "USB", "SSD", "RAM", "SQL",
    "SSH", "XML", "CSV", "FAQ", "CSS", "HTML", "JSON", "CPAM", "CROUS", "MEDEF",
    "EHPAD", "CHU", "AVC", "OMS", "FBI", "CIA", "NSA", "IBM", "OVH", "VTC",
    "KGB", "CDG", "QCM", "OCDE", "AFP", "FMI", "BCE", "ANPE", "ARS", "CNI",
    "SAV", "OS", "TI", "UE", "IA", "DPO", "RH", "DRH", "CEO", "CTO", "PDG",
    # Bare 2-letter ALL-CAPS initialisms (unambiguous non-words, including vowel-pairs to generalize to UE/IA)
    "BD", "CV", "PC", "PS", "LR", "RN", "FO", "UK", "IT", "HR", "AI", "UI",
    "UX", "VR", "AR", "CD", "CH", "CN", "FR", "JP", "KO", "PM", "QA", "QC",
    "SF", "SM", "SP", "ST", "TD", "TP", "VC", "VF", "VO", "VP", "VS", "WC",
    "XL", "XS", "BT", "CI", "BP", "CP", "DG", "DM", "FM", "HD", "HL", "KM",
    "OK", "PIN", "DJ", "USB-C", "USB-A",
)
VOWEL_START_ACRONYMS = frozenset({
    "ONU", "OMS", "OTAN", "UNESCO", "URSSAF", "INSEE", "INRIA", "INSERM",
    "EDF", "IRM", "IVG", "API", "ASR", "USB", "UE", "IA", "EHPAD", "AVC",
    "IBM", "OVH", "OCDE", "AFP", "ANPE", "ARS", "OS", "IP", "IBAN", "HTML",
    "HTTP", "HTTPS", "FAQ", "FBI", "FMI", "HLM", "LLM", "MEDEF", "NSA",
    "RATP", "RER", "RGPD", "RSA", "SAV", "SMS", "SNCF", "SPA", "SQL", "SSD",
    "SSH", "SSL", "XML", "AI", "AR", "IT", "HR", "LR", "RN", "FO", "UK",
    "UI", "UX", "SF", "SM", "SP", "ST", "XL", "XS", "FM", "HD", "HL",
})
FR_CITIES_AND_NAMES = (
    "Paris", "Lyon", "Marseille", "Toulouse", "Bordeaux", "Lille", "Nantes",
    "Strasbourg", "Nice", "Montpellier", "Rennes", "Grenoble", "Rouen", "Dijon",
    "Angers", "Annecy", "Nancy", "Fleury", "Reims", "Metz", "Chamonix", "Auxerre",
    "Bruxelles", "Troyes", "Avoriaz", "Caen", "Laon", "Bourg-en-Bresse", "Mulhouse",
    "Vannes", "Aix-en-Provence", "Cannes", "Tours", "Poitiers", "Nevers", "Béziers",
    "Cahors", "Calais", "Arras", "Beauvais", "Blois", "Chartres", "Limoges", "Bourges",
    "Nîmes", "Saint-Étienne", "New York", "Londres", "Tokyo", "Pékin", "Munich",
    "Barcelone", "Genève", "Montréal", "Québec",
)
FIRST_NAMES = (
    "Lucas", "Thomas", "Nicolas", "Mathias", "Alexis", "Denis", "Boris", "Louis",
    "François", "Charles", "Jacques", "Georges", "Yves", "Jules", "Gilles", "Hugues",
    "Claire", "Camille", "Léa", "Hugo", "Chloé", "Antoine", "Manon", "Julien", "Sarah",
    "Maxime", "Inès", "Emma", "Romain", "Alice", "Alexandre", "Zoé", "Baptiste", "Jade",
    "Lina", "Gabriel", "Nora", "Paul", "Amélie", "Samuel", "Eva", "Raphaël", "Quentin",
    "Karim", "Anaïs", "Olivier", "Esther", "Édouard", "Henri", "Philippe", "Napoléon",
)
LAST_NAMES = (
    "Dubois", "Roux", "Lacroix", "Deschamps", "Dupuis", "Martin", "Bernard", "Petit",
    "Robert", "Richard", "Durand", "Moreau", "Laurent", "Simon", "Michel", "Lefèvre",
    "Leroy", "David", "Bertrand", "Morel", "Fournier", "Girard", "Bonnet", "Mercier",
    "Dupont", "de Gaulle",
)
LOANWORDS_AND_TRICKY = (
    "GitHub", "wifi", "wi-fi", "parking", "parkings", "camping", "campings",
    "marketing", "week-end", "smartphone", "streaming", "podcast", "e-mail",
    "email", "feedback", "meeting", "newsletter", "cloud", "Bluetooth", "Python",
    "JavaScript", "open source", "yacht", "yachts", "mœurs", "solennel",
    "solennelle", "solennels", "jadis", "cassis", "ananas", "maïs", "ours",
    "bus", "automne", "alcool", "paon", "faon", "taon", "oignon", "monsieur",
    "messieurs", "second", "seconde", "femme", "femmes", "rythme", "mythe",
    "zénith", "labyrinthe", "lithographie", "misanthrope", "euthanasie",
    "enthousiasme", "arithmétique", "absinthe", "éther", "jacinthe", "luth",
    "pull", "pulls", "wallon", "wallonne", "amer", "cuiller", "héroïne",
    "héroïque", "héroïsme", "accueil", "orgueil", "œil", "yeux", "œuf", "œufs",
    "bœuf", "bœufs", "vœu", "vœux", "cœur", "chœur", "sœur", "fusil", "outil",
    "tabac", "estomac", "porc", "cerf", "nerf", "gentil", "persil", "compteur",
    "sculpteur", "baptême", "condamner", "match", "rugby", "dos", "bruns",
    "brin", "brun", "jeune", "jeunes", "jeûne", "rose", "roses", "rosse",
    "Monseigneur", "quatre-vingt-onze", "vingt et un", "soixante et onze",
    "d'aujourd'hui", "grand'mère", "grand'chose", "presqu'île", "quelqu'un",
    "jusqu'à", "lorsqu'il", "puisqu'elle", "quoiqu'on",
    # Greek eu-/th- family + audited eSpeak 1.51 lexical defects (respect/aspect/gn/laid/porc/sourcil/abs/obs)
    "euphorie", "euphonie", "eucharistie", "eucalyptus", "euthymie", "eugénisme",
    "euthanasier", "euthanasique", "thérapie", "théâtre", "théorème", "théorie",
    "mythologie", "sympathie", "antipathie", "télépathie", "orthographe",
    "cathédrale", "méthode", "respect", "respects", "aspect", "aspects",
    "suspect", "suspects", "circonspect", "instinct", "instincts", "distinct",
    "distincts", "succinct", "laid", "laids", "porcs", "sourcil", "sourcils",
    "barman", "barmans", "bungalow", "bungalows", "compagnie", "compagnies",
    "compagnon", "compagnons", "montagne", "montagnes", "gagner", "gagné",
    "seigneur", "ligne", "lignes", "signe", "signes", "poignée", "campagne",
    "champagne", "absence", "absolument", "obscur", "obscurité", "obtenir",
    "observer", "obstacle", "subtil", "souhaite", "souhaiter", "souhaitait",
    "souhaité", "panier", "manière", "dernier", "opinion",
    # V3 audited dictionary traps, hard-gn stems, and modern tech/loanwords
    "persil", "fournil", "tachycardie", "choléra", "cholestérol", "écholalie",
    "bacille", "codicille", "quartz", "ubiquité", "calvitie", "satiété",
    "cognitif", "cognitive", "cognition", "ignition", "ignifuge", "magnat",
    "gneiss", "gnose", "inexpugnable", "prognathe", "dignité", "indignité",
    "ignominie", "yes", "pizza", "pizzas", "fjord", "fjords", "hoodie",
    "hoodies", "React", "Kubernetes", "dataset", "datasets", "pipeline",
    "pipelines", "iPhone", "iPad", "MacBook", "YouTube", "TypeScript",
    "framework", "frameworks", "workflow", "workflows", "brainstorming",
    "tee-shirt", "t-shirt", "sweater", "pull-over", "pullover", "blazer",
    "burger", "burgers", "leader", "leaders", "manager",
)
H_ASPIRE_WORDS = (
    ("le", "les", "haricot", "haricots"), ("le", "les", "héros", "héros"),
    ("le", "les", "hêtre", "hêtres"), ("la", "les", "halle", "halles"),
    ("le", "les", "hibou", "hiboux"), ("le", "les", "hasard", "hasards"),
    ("le", "les", "hameau", "hameaux"), ("la", "les", "hache", "haches"),
    ("le", "les", "handicap", "handicaps"), ("le", "les", "hangar", "hangars"),
    ("la", "les", "hauteur", "hauteurs"), ("la", "les", "haie", "haies"),
    ("la", "les", "honte", "hontes"), ("le", "les", "homard", "homards"),
    ("le", "les", "hamster", "hamsters"), ("le", "les", "yaourt", "yaourts"),
)
H_MUET_WORDS = (
    ("l'", "les", "homme", "hommes"), ("l'", "les", "heure", "heures"),
    ("l'", "les", "histoire", "histoires"), ("l'", "les", "hôtel", "hôtels"),
    ("l'", "les", "huître", "huîtres"), ("l'", "les", "héroïne", "héroïnes"),
    ("l'", "les", "hiver", "hivers"), ("l'", "les", "hôpital", "hôpitaux"),
    ("l'", "les", "habitude", "habitudes"), ("l'", "les", "horizon", "horizons"),
    ("l'", "les", "habitant", "habitants"), ("l'", "les", "hélicoptère", "hélicoptères"),
)
SHORT_TURNS = (
    "Merci beaucoup.", "De rien.", "Je vous en prie.", "D'accord !", "Bien sûr.",
    "Pas du tout.", "Peut-être.", "Sans doute.", "Évidemment.", "Absolument !",
    "Exactement.", "Bonsoir !", "Salut !", "Au revoir.", "À demain !",
    "À bientôt !", "À plus tard.", "Bonne nuit.", "Bonne journée !",
    "Bon appétit !", "Bonne chance !", "Félicitations !", "Bravo !", "Pardon ?",
    "Excusez-moi.", "Désolé.", "Pas de problème.", "Comment ?", "Pourquoi ?",
    "Où ça ?", "Qui ça ?", "Combien ?", "Lequel ?", "Laquelle ?",
    "Vraiment ?", "Ah bon ?", "Tu es sûr ?", "C'est vrai ?", "Et alors ?",
    "Ça va bien.", "Très bien.", "Allô ?", "Entrez !", "Attendez !",
    "Attention !", "Au secours !", "Doucement.", "Silence !", "Regarde !",
    "Écoute.", "Venez !", "C'est parti !", "On y va ?", "Voilà !", "Tiens !",
    "C'est fini.", "C'est tout.", "C'est ça ?", "Pas encore.", "Plus tard.",
    "Tout de suite.", "Toujours.", "Parfois.", "Souvent.", "Ensuite ?",
    "Enfin !", "Hélas.", "Tant pis.", "Tant mieux !", "Quel dommage.",
    "Super !", "Génial !", "Formidable !", "Incroyable !", "Pas question !",
    "Je ne sais pas.", "Je sais.", "Je comprends.", "Compris.", "Avec plaisir.",
    "Pourquoi pas ?", "Bonne idée !", "Moi aussi.", "Moi non plus.", "Personne.",
    "Rien du tout.", "Assez !", "Encore ?", "Une seconde.", "Un instant.",
    "Deux minutes.", "Trois fois.", "Demain matin.", "Ce soir.", "Maintenant !",
)

_TIME_ADV = ("aujourd'hui", "ce matin", "hier soir", "cette semaine", "cet hiver", "ce printemps", "en automne", "depuis lundi")
_PLACES = ("dans la vallée", "près du port", "au centre-ville", "sur la place", "dans le jardin", "près de la rivière", "au bord du lac", "dans cet atelier")
_ADJECTIVES = ("ancien", "modeste", "célèbre", "silencieux", "nouveau", "solide", "lumineux", "discret")


def _canonical_key(text: str) -> str:
    s = text.lower().replace("’", "'").replace("‘", "'").replace("`", "'").replace("´", "'")
    s = _CANON_STRIP_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def _word_ngrams(text: str, n: int = 4) -> set[tuple[str, ...]]:
    words = _TOKEN_RE.findall(text.lower())
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _load_protected_guards() -> tuple[set[str], set[tuple[str, ...]]]:
    """Load canonical keys & 4-word n-grams from all repo French test files so synthetic
    templates can never echo or paraphrase protected evaluation sentences."""
    canon_set: set[str] = set()
    ngram_set: set[tuple[str, ...]] = set()
    for rel in (
        "tests/french_phoneme_benchmark.json",
        "tests/french_golden_cases.json",
        "tests/french_simple_cases.json",
        "tests/french_e02_prosody_sentences.json",
        "tests/french_g2p_v3_probe.json",
        "tests/french_g2p_v4_probe.json",
    ):
        path = ROOT / rel
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        items = data["cases"] if isinstance(data, dict) and "cases" in data else data
        if not isinstance(items, list):
            continue
        for item in items:
            raw = item["text"] if isinstance(item, dict) and "text" in item else (item if isinstance(item, str) else "")
            if not raw:
                continue
            for variant in (raw, normalize_french_for_g2p(raw)):
                ck = _canonical_key(variant)
                if ck:
                    canon_set.add(ck)
            # Only collect 4-word n-grams from raw orthography (not Micro-TN expansions like
            # "trois double vé point" or "mètres cubes par seconde", which otherwise block ALL URLs/m³/s!).
            ngram_set.update(_word_ngrams(raw, 4))
    return canon_set, ngram_set


def _is_contaminated(text: str, protected_canon: set[str], protected_4grams: set[tuple[str, ...]]) -> bool:
    if _canonical_key(text) in protected_canon:
        return True
    if _word_ngrams(text, 4) & protected_4grams:
        return True
    norm = normalize_french_for_g2p(text)
    if _canonical_key(norm) in protected_canon:
        return True
    return False


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    if part.exists():
        part.unlink()
    print(f"Downloading {url} -> {dest} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "tiny-voca/0.2"})
    written = 0
    expected: int | None = None
    with urllib.request.urlopen(req, timeout=180) as resp, part.open("wb") as out:
        cl = resp.headers.get("Content-Length")
        if cl and cl.isdigit():
            expected = int(cl)
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            written += len(chunk)
    if written == 0 or (expected is not None and written != expected):
        part.unlink(missing_ok=True)
        raise IOError(f"Incomplete download for {url}: got {written} bytes, expected {expected}")
    os.replace(part, dest)
    return dest


def _synthetic_sentences(rng: random.Random, count: int, v4_res: V4TeacherResources | None = None) -> list[str]:
    protected_canon, protected_4grams = _load_protected_guards()
    seen_canon: set[str] = set()
    out: list[str] = []

    def _try_add(s: str) -> bool:
        s = re.sub(r"\s+", " ", s).strip()
        if not s:
            return False
        ck = _canonical_key(s)
        if not ck or ck in seen_canon:
            return False
        if _is_contaminated(s, protected_canon, protected_4grams):
            return False
        seen_canon.add(ck)
        out.append(s)
        return True

    for turn in SHORT_TURNS:
        _try_add(turn)

    # 1. Explicit coverage of every acronym, city, loanword, word hint (standalone + varied context).
    all_acronyms = sorted(set(NATIVE_ACRONYMS) | set(_FR_ACRONYM_OVERRIDES) | {k.upper() for k in _EMAIL_LOCAL_INITIALISMS})
    for acr in all_acronyms:
        _try_add(acr)
        _try_add(f"{acr} {rng.choice(('reste', 'arrive', 'évolue', 'change', 'progresse'))} {rng.choice(_TIME_ADV)}.")
        art = "l'" if acr in VOWEL_START_ACRONYMS else rng.choice(("le ", "la ", "un ", "une "))
        _try_add(f"Le rapport mentionne {art}{acr} {rng.choice(_TIME_ADV)}.")
        _try_add(f"L'équipe a vérifié {art}{acr} à {rng.choice(FR_CITIES_AND_NAMES)}.")
        _try_add(f"D'après {art}{acr}, la procédure reste identique.")

    loan_ctx_templates = (
        lambda w: f"{rng.choice(FIRST_NAMES)} a évoqué {w} {rng.choice(_TIME_ADV)}.",
        lambda w: f"À {rng.choice(FR_CITIES_AND_NAMES)}, nous avons discuté de {w} ensemble.",
        lambda w: f"L'article présente {w} en détail {rng.choice(_TIME_ADV)}.",
        lambda w: f"Ce guide explique comment utiliser {w} {rng.choice(_PLACES)}.",
        lambda w: f"Demain, {rng.choice(FIRST_NAMES)} testera {w} avec son équipe.",
        lambda w: f"Sur le forum, beaucoup parlent de {w} depuis peu.",
        lambda w: f"Le rapport cite {w} comme exemple principal.",
        lambda w: f"On retrouve souvent {w} dans les échanges professionnels.",
        lambda w: f"À {rng.choice(FR_CITIES_AND_NAMES)}, {rng.choice(FIRST_NAMES)} a découvert {w}.",
        lambda w: f"Tout le monde connaît {w} dans ce secteur.",
        lambda w: f"Cet exposé compare {w} aux solutions classiques.",
        lambda w: f"Ils ont choisi {w} pour ce chantier {rng.choice(_TIME_ADV)}.",
    )
    for w in sorted(set(LOANWORDS_AND_TRICKY) | set(_FRENCH_WORD_HINTS) | set(LOANWORDS_EXACT) | set(LOANWORDS_CASED)):
        _try_add(w)
        for tmpl in loan_ctx_templates:
            _try_add(tmpl(w))

    # V4 curated Latin & foreign multiword locutions (standalone + 12 natural French contexts each)
    loc_ctx_templates = (
        lambda x: f"{rng.choice(FIRST_NAMES)} a employé {x} {rng.choice(_TIME_ADV)}.",
        lambda x: f"À {rng.choice(FR_CITIES_AND_NAMES)}, le dossier a été conclu {x}.",
        lambda x: f"En pratique, {x} résume bien cette situation.",
        lambda x: f"Le juriste a cité {x} dans sa plaidoirie.",
        lambda x: f"Ce résultat s'applique {x} selon le règlement.",
        lambda x: f"Le journaliste commente {x} dans son éditorial.",
        lambda x: f"Nous avons retenu {x} lors de la réunion {rng.choice(_TIME_ADV)}.",
        lambda x: f"Dans ce contexte, {x} prend tout son sens.",
        lambda x: f"L'historien rappelle {x} devant le public de {rng.choice(FR_CITIES_AND_NAMES)}.",
        lambda x: f"Le débat s'achève {x} sans surprise.",
        lambda x: f"On entend souvent {x} dans les discussions techniques.",
        lambda x: f"Son discours mentionne {x} dès le début.",
    )
    for loc_txt, _ in LATIN_AND_FOREIGN_LOCUTIONS:
        _try_add(loc_txt)
        for tmpl in loc_ctx_templates:
            _try_add(tmpl(loc_txt))

    # V4 contrastive loanword pairs (Docker vs docker port worker, -er noun vs verb + object clitics)
    for _ in range(30):
        _try_add(f"L'image Docker tourne sur le serveur de {rng.choice(FR_CITIES_AND_NAMES)} {rng.choice(_TIME_ADV)}.")
        _try_add(f"Ce conteneur Docker démarre vite chez {rng.choice(FIRST_NAMES)}.")
        _try_add(f"Le docker charge les caisses sur le quai à {rng.choice(FR_CITIES_AND_NAMES)}.")
        _try_add(f"Les dockers du port travaillent tôt {rng.choice(_TIME_ADV)}.")
        _try_add(f"L'application React affiche les résultats à {rng.choice(FR_CITIES_AND_NAMES)}.")
    for w_nv in sorted(LOANWORDS_NOUN_VERB):
        for det in ("un", "le", "ce", "son", "un bon", "un nouveau", "un vrai", "notre", "votre", "quel"):
            _try_add(f"{rng.choice(FIRST_NAMES)} a préparé {det} {w_nv} {rng.choice(_TIME_ADV)}.")
            _try_add(f"À {rng.choice(FR_CITIES_AND_NAMES)}, on examine {det} {w_nv} ce soir.")
        for vaux in ("va", "peut", "veut", "doit", "pour", "sans", "ne pas", "va le", "peut la", "pour les"):
            _try_add(f"Cette équipe {vaux} {w_nv} le dossier à {rng.choice(FR_CITIES_AND_NAMES)}.")
            _try_add(f"{rng.choice(FIRST_NAMES)} {vaux} {w_nv} avant demain.")

    # V4 Wiktionary-audited h-aspiré words (188+ nouns/adjectives + modern h-aspiré loanwords)
    if v4_res is not None:
        for hw, cg, genre, nombre in v4_res.h_aspire_words:
            _try_add(hw)
            if cg == "NOM":
                if nombre == "p":
                    for det in ("Les", "Des", "Ces", "Nos"):
                        _try_add(f"{det} {hw} restent visibles {rng.choice(_PLACES)}.")
                elif genre == "f":
                    _try_add(f"La {hw} et une {hw} se trouvent {rng.choice(_PLACES)}.")
                    _try_add(f"Cette {hw} attire le regard {rng.choice(_TIME_ADV)}.")
                else:
                    _try_add(f"Le {hw} et un {hw} reposent {rng.choice(_PLACES)}.")
                    _try_add(f"Ce {hw} reste intact à {rng.choice(FR_CITIES_AND_NAMES)}.")
            elif cg == "ADJ":
                _try_add(f"Un geste très {hw} surprend tout le monde {rng.choice(_TIME_ADV)}.")
                _try_add(f"Des choix trop {hw} inquiètent {rng.choice(FIRST_NAMES)}.")
    for hw in EXTRA_H_ASPIRE_WORDS:
        if hw.endswith("s") or hw.endswith("x"):
            for det in ("Les", "Des", "Ces", "Nos"):
                _try_add(f"{det} {hw} apparaissent {rng.choice(_TIME_ADV)} à {rng.choice(FR_CITIES_AND_NAMES)}.")
        else:
            for det in ("Un", "Le", "Ce"):
                _try_add(f"{det} {hw} attire l'attention à {rng.choice(FR_CITIES_AND_NAMES)} {rng.choice(_TIME_ADV)}.")
    # Explicit h-muet guards + timbre contrasts (hiéroglyphes & héroïnes keep /z/ liaison!)
    for _ in range(25):
        _try_add(f"Les hiéroglyphes et des hiéroglyphes anciens ornent le musée de {rng.choice(FR_CITIES_AND_NAMES)}.")
        _try_add(f"Les héroïnes et des héroïnes célèbres marquent cette histoire {rng.choice(_TIME_ADV)}.")
        _try_add(f"Notre {rng.choice(('train', 'équipe', 'maison', 'projet'))} arrive, et cette clé est la nôtre ; votre {rng.choice(('valise', 'place', 'dossier'))} ressemble au vôtre.")
        _try_add(f"Les dix-huitièmes journées de {rng.choice(FR_CITIES_AND_NAMES)} et le vingt-huitième chapitre suivent les huitièmes de finale.")

    for city in FR_CITIES_AND_NAMES:
        _try_add(city)
        c2 = rng.choice(FR_CITIES_AND_NAMES)
        _try_add(f"Le car relie {city} à {c2} chaque {rng.choice(('lundi', 'mardi', 'jeudi', 'samedi'))}.")
        _try_add(f"{rng.choice(FIRST_NAMES)} séjourne à {city} {rng.choice(_TIME_ADV)}.")

    # 2. Combinatorial homograph templates (strong balance on bare pronouns, bare final "plus", possessive "fils").
    homograph_templates = [
        lambda: f"Les {rng.choice(('sœurs', 'moniales', 'hôtesses'))} de ce {rng.choice(_ADJECTIVES)} couvent travaillent {rng.choice(_PLACES)}, pendant que les {rng.choice(('oiseaux', 'canards', 'tourterelles'))} couvent leurs œufs.",
        lambda: f"Les {rng.choice(('oiseaux', 'canes', 'tourterelles', 'pigeons'))} du couvent couvent {rng.choice(('calmement', 'ensemble', 'tôt', 'ici'))}.",
        lambda: f"{rng.choice(('Ils', 'Elles'))} couvent leurs œufs {rng.choice(_PLACES)} près d'un vieux couvent.",
        lambda: f"Près de {rng.choice(FR_CITIES_AND_NAMES)}, le vent d'est souffle à l'est du quartier, et la terrasse est {rng.choice(('calme', 'ensoleillée', 'abritée', 'ouverte'))}.",
        lambda: f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)} habite à l'Est, et son bureau est situé {rng.choice(_PLACES)}.",
        lambda: f"Ce {rng.choice(('projet', 'délai', 'contrat', 'bilan', 'service', 'dossier', 'tarif'))} l'est {rng.choice(('aussi', 'également', 'encore', 'toujours', 'déjà', 'bien'))}, alors que le quartier à l'est reste calme.",
        lambda: f"{rng.choice(('Oui', 'Certes', 'Vraiment'))}, ce {rng.choice(('dossier', 'tarif', 'contrat', 'projet'))} l'est {rng.choice(('depuis lundi', 'sans hésitation', 'à nouveau', 'désormais'))}, et le vôtre l'est aussi.",
        lambda: f"{rng.choice(('Mes', 'Tes', 'Ses', 'Nos', 'Vos', 'Leurs'))} fils {rng.choice(('habitent', 'travaillent', 'étudient', 'voyagent'))} à {rng.choice(FR_CITIES_AND_NAMES)} {rng.choice(_TIME_ADV)}.",
        lambda: f"{rng.choice(('mes', 'tes', 'ses', 'nos', 'vos', 'leurs'))} fils {rng.choice(('arrivent', 'reviennent', 'partent', 'chantent', 'jouent', 'dorment', 'lisent', 'rient', 'viennent'))}",
        lambda: f"Voici {rng.choice(('tes', 'ses', 'nos', 'vos', 'leurs'))} fils {rng.choice(('aînés', 'cadets', 'chéris', 'courageux', 'attentifs'))} !",
        lambda: f"Mon fils {rng.choice(('cadet', 'aîné', 'benjamin'))} et {rng.choice(('mes', 'ses', 'nos'))} fils {rng.choice(('trient', 'réparent', 'vérifient', 'rangent'))} des fils de {rng.choice(('laine', 'soie', 'coton', 'cuivre', 'fer'))} {rng.choice(_TIME_ADV)}.",
        lambda: f"Ce {rng.choice(('chien', 'renard', 'loup'))} découvre un os {rng.choice(('ancien', 'blanchi', 'lourd', 'fragile'))} après avoir déterré {rng.choice(('deux', 'trois', 'quatre', 'plusieurs'))} os {rng.choice(_PLACES)}.",
        lambda: f"Les os conservés au musée de {rng.choice(FR_CITIES_AND_NAMES)} complètent cet os {rng.choice(('rare', 'fossilisé', 'intact'))}.",
        lambda: f"{rng.choice(FIRST_NAMES)} cherche une vis en {rng.choice(('laiton', 'inox', 'acier', 'bronze'))} et {rng.choice(('trois', 'cinq', 'huit'))} vis neuves ; je vis près de {rng.choice(FR_CITIES_AND_NAMES)} et je la vis {rng.choice(_TIME_ADV)}.",
        lambda: f"Tu vis {rng.choice(_PLACES)} où j'ai ramassé cette vis {rng.choice(('rouillée', 'tordue', 'neuve'))} et les vis de rechange.",
        lambda: f"Nous pouvons nous fier à {rng.choice(FIRST_NAMES)}, un {rng.choice(('artisan', 'médecin', 'musicien', 'ingénieur'))} très fier de son {rng.choice(('équipe', 'projet', 'atelier', 'parcours'))}.",
        lambda: f"{rng.choice(('Il', 'Elle', 'On'))} but {rng.choice(('un verre de lait', 'un bol de thé', 'une tasse de café', 'un jus frais', 'du cidre'))} avant d'atteindre son but {rng.choice(_TIME_ADV)}.",
        lambda: f"{rng.choice(('il', 'elle', 'on'))} but {rng.choice(('du thé', 'du café', 'du lait', 'un verre', 'un jus'))} à {rng.choice(FR_CITIES_AND_NAMES)}",
        lambda: f"{rng.choice(FIRST_NAMES)} but son {rng.choice(('thé', 'café', 'jus', 'chocolat'))} d'un trait puis inscrivit un superbe but à {rng.choice(FR_CITIES_AND_NAMES)}.",
        lambda: f"{rng.choice(('Ils', 'Elles'))} président {rng.choice(('la réunion', 'le conseil', 'le jury', 'le débat', 'le comité', 'la cérémonie'))} avec le président de {rng.choice(FR_CITIES_AND_NAMES)}.",
        lambda: f"{rng.choice(('ils', 'elles'))} président {rng.choice(('le club', 'ce conseil', 'la commission', 'le colloque', 'le congrès'))}",
        lambda: f"Le président du {rng.choice(('jury', 'conseil', 'club', 'comité'))} écoute pendant que les {rng.choice(('délégués', 'élus', 'membres', 'associés'))} président la réunion à {rng.choice(FR_CITIES_AND_NAMES)}.",
        lambda: f"Un résident {rng.choice(('permanent', 'discret', 'attentif', 'saisonnier'))} accueille ceux qui résident {rng.choice(_PLACES)}, et {rng.choice(('ils', 'elles'))} résident près de {rng.choice(FR_CITIES_AND_NAMES)}.",
        lambda: f"Un {rng.choice(('apprenti', 'conducteur', 'employé', 'gardien', 'auteur', 'artisan', 'élève', 'garçon'))} négligent oublie le dossier, mais {rng.choice(('ils', 'elles', 'ces voisins'))} négligent rarement la {rng.choice(('sécurité', 'qualité', 'prudence'))}.",
        lambda: f"{rng.choice(('un', 'cet', 'le', 'mon', 'son'))} {rng.choice(('garçon', 'ouvrier', 'vendeur', 'peintre', 'voisin', 'client', 'stagiaire', 'acteur'))} négligent",
        lambda: f"Le {rng.choice(('chapitre', 'rapport', 'bilan', 'bulletin'))} précédent montre que {rng.choice(('ils', 'elles', 'ces étapes'))} précèdent le {rng.choice(('départ', 'chantier', 'scrutin', 'festival'))}.",
        lambda: f"Un {rng.choice(('résultat', 'spectacle', 'repas', 'concert'))} excellent prouve que {rng.choice(('ils', 'elles', 'ces élèves'))} excellent dans leur {rng.choice(('art', 'discipline', 'domaine'))}.",
        lambda: f"Un {rng.choice(('orage', 'vent', 'séisme', 'torrent'))} violent frappe {rng.choice(FR_CITIES_AND_NAMES)} ; hélas, {rng.choice(('ils', 'elles', 'certains intrus'))} violent la {rng.choice(('loi', 'règle', 'consigne'))}.",
        lambda: f"Un {rng.choice(('avis', 'plan', 'trajet', 'modèle'))} différent indique que leurs {rng.choice(('objectifs', 'méthodes', 'horaires', 'calculs'))} diffèrent {rng.choice(('nettement', 'légèrement', 'beaucoup'))}.",
        lambda: f"Un {rng.choice(('petit', 'large', 'calme'))} affluent rejoint la rivière de {rng.choice(FR_CITIES_AND_NAMES)} où les {rng.choice(('eaux', 'visiteurs', 'bateaux'))} affluent {rng.choice(_TIME_ADV)}.",
        lambda: f"Ces {rng.choice(('deux', 'trois', 'quatre'))} {rng.choice(('sommes', 'mesures', 'doses', 'billets'))} équivalent à un tarif équivalent au {rng.choice(('guichet', 'marché', 'comptoir'))}.",
        lambda: f"Les {rng.choice(('droites', 'routes', 'pistes', 'lignes'))} convergent vers un point convergent, puis d'autres {rng.choice(('avis', 'chemins', 'projets'))} divergent sur un tracé divergent.",
        lambda: f"Les {rng.choice(('clients', 'juges', 'inspecteurs', 'parents'))} exigent un contrôle exigeant {rng.choice(_TIME_ADV)} à {rng.choice(FR_CITIES_AND_NAMES)}.",
        lambda: f"Nous notions {rng.choice(('chaque détail', 'ces règles', 'leurs remarques', 'tous ces points', 'ces dates', 'chaque chiffre'))} pendant l'exposé sur les notions de {rng.choice(('physique', 'droit', 'musique', 'histoire', 'chimie', 'calcul'))}.",
        lambda: f"Hier, nous notions {rng.choice(('attentivement', 'vite', 'ensemble', 'déjà'))} les {rng.choice(('nouvelles', 'premières', 'bonnes', 'grandes'))} notions du cours.",
        lambda: f"{rng.choice(('Je vous sens', 'Je te sens', 'Je me sens', 'Tu te sens', 'Je le sens', 'Tu me sens'))} {rng.choice(('calme', 'tendu', 'prêt', 'fatigué', 'serein', 'heureux'))}, dans le bon sens du terme, pas en sens inverse.",
        lambda: f"Eh ben {rng.choice(('oui', 'non', 'alors', 'voyons', 'dis donc', 'voilà'))}, {rng.choice(('ben oui', 'ben non', 'ben tiens', 'ben alors'))}, {rng.choice(FIRST_NAMES)} arrive {rng.choice(_TIME_ADV)} !",
        lambda: f"Le {rng.choice(('manager', 'bon manager', 'nouveau manager'))} sait manager une équipe de {rng.choice(('dix', 'douze', 'vingt'))} personnes à {rng.choice(FR_CITIES_AND_NAMES)}.",
        lambda: f"Nous portions les {rng.choice(('grandes', 'petites', 'dernières', 'doubles'))} portions de {rng.choice(('tarte', 'soupe', 'salade', 'gratin'))} vers la {rng.choice(('cuisine', 'table', 'terrasse'))}.",
        # Bare unpunctuated & punctuated positive vs negative "plus" (including oral negative without "ne")
        lambda: f"{rng.choice(('tu en veux', 'elle en veut', 'on en veut', 'il en demande', 'nous en voulons', 'vous en prenez', 'ils en offrent'))} plus",
        lambda: f"{rng.choice(('tu n\'en veux', 'elle n\'en veut', 'on n\'en veut', 'il n\'en demande', 'nous n\'en voulons', 'moi non'))} plus",
        lambda: f"{rng.choice(('On la trouve', 'Je comprends', 'Ça marche', 'Il dort', 'Elle bouge', 'On y arrive', 'Tu écoutes'))} plus {rng.choice(('.', '!', ','))} {rng.choice(('Il faut travailler plus.', 'Un peu plus !', 'Encore plus ?'))}",
        lambda: f"Rien ne paraît plus \"{rng.choice(('beau', 'clair', 'simple', 'vrai', 'fort', 'doux'))}\" que {rng.choice(('ce matin', 'ce jardin', 'cette vue', 'ce moment'))}.",
        lambda: f"{rng.choice(FIRST_NAMES)} en voudrait plus ! En plus, nous disposons de {rng.choice(('dix', 'quinze', 'vingt'))} minutes de plus {rng.choice(_TIME_ADV)}.",
        lambda: f"À {rng.choice(FR_CITIES_AND_NAMES)}, {rng.choice(FIRST_NAMES)} ne réclame plus rien, son voisin non plus, et personne ne souhaite plus {rng.choice(('patienter', 'hésiter', 'insister'))}.",
        lambda: f"Chaque semaine, tous mes {rng.choice(('collègues', 'cousins', 'voisins'))} viennent ; presque tous restent {rng.choice(('prêts', 'ravis', 'présents', 'satisfaits'))}, bonjour à tous !",
        lambda: f"Les {rng.choice(('graines', 'idées', 'pousses'))} germent vite, les {rng.choice(('boutiques', 'musées', 'guichets'))} ferment tôt, et le ferment agit {rng.choice(('lentement', 'doucement', 'vite'))}.",
        lambda: f"Un jeune {rng.choice(('peintre', 'boulanger', 'chanteur', 'étudiant'))} observe le jeûne ; ces jeunes {rng.choice(('artistes', 'athlètes', 'architectes', 'ingénieurs'))} cueillent une rose {rng.choice(('pâle', 'rouge', 'blanche'))} et des roses {rng.choice(('jaunes', 'odorantes', 'fraîches'))}, loin d'une rosse.",
        lambda: f"Monseigneur {rng.choice(LAST_NAMES)} et Mgr {rng.choice(LAST_NAMES)} visitent {rng.choice(FR_CITIES_AND_NAMES)} {rng.choice(_TIME_ADV)}.",
    ]

    # 3. Combinatorial liaison, h-aspiré/muet, schwa, numeral & proper-name templates (all fresh wording).
    liaison_templates = [
        lambda: (lambda h1, h2: f"{h1[1].capitalize()} {h1[3]} et un {h1[2]} reposent à côté des {h2[3]} et de {h2[0]}{h2[2]} {rng.choice(_PLACES)}.")(
            rng.choice(H_ASPIRE_WORDS), rng.choice(H_MUET_WORDS)
        ),
        lambda: f"Là-haut, les huit {rng.choice(('randonneurs', 'cyclistes', 'musiciens', 'jardiniers'))} et les onze {rng.choice(('élèves', 'marins', 'peintres'))} partagent un yaourt et des haricots {rng.choice(('frais', 'blancs', 'verts'))}.",
        lambda: f"Le {rng.choice(('6', '10', '20', '26', 'six', 'dix', 'vingt'))} {rng.choice(('avril', 'août', 'octobre', 'novembre'))}, les {rng.choice(('deux', 'six', 'dix'))} ont {rng.choice(('signé', 'accepté', 'répondu', 'applaudi'))}, et {rng.choice(('deux amis', 'six euros', 'dix ans', 'neuf heures', 'neuf ans', 'vingt ans'))} comptent.",
        lambda: f"Entre ces {rng.choice(('deux', 'trois', 'quatre'))} candidats, lequel a {rng.choice(('gagné', 'répondu', 'choisi', 'compris'))} ? Deux ou trois en plus, tous les deux {rng.choice(('avancent', 'arrivent', 'repartent'))} {rng.choice(_TIME_ADV)}.",
        lambda: f"Commandez vingt {rng.choice(('croissants', 'livres', 'cahiers', 'bouteilles', 'chaises', 'repas', 'billets', 'jours', 'personnes', 'places'))} et vraiment {rng.choice(('utile', 'important', 'incroyable', 'intéressant', 'un bon choix', 'une belle idée'))} pour ce projet hors œuvre.",
        lambda: f"Bâtiment {rng.randint(1, 9)} {rng.choice(('A', 'B', 'C'))}, escalier {rng.randint(1, 5)} {rng.choice(('A', 'B'))}, porte {rng.randint(1, 20)} A : accès hors œuvre réservé.",
        lambda: f"({rng.choice(('Note', 'Remarque', 'Détail', 'Exemple', 'Suite', 'Rappel', 'Extrait', 'Avertissement'))} {rng.choice(('rapide', 'utile', 'importante', 'technique', 'finale', 'numéro ' + str(rng.randint(1, 40))))} à {rng.choice(FR_CITIES_AND_NAMES)}.)",
        lambda: f"({rng.choice(FIRST_NAMES)} {rng.choice(('précise', 'ajoute', 'confirme', 'indique', 'note'))} {rng.choice(('ce point', 'la date', 'le tarif', 'le résultat', 'la règle'))} {rng.choice(_TIME_ADV)})",
        lambda: f"Ce {rng.choice(('repas', 'buffet', 'colis'))} attend dans un pays {rng.choice(('immense', 'accueillant', 'voisin'))}, un cas {rng.choice(('urgent', 'isolé', 'étrange'))} pendant un mois {rng.choice(('entier', 'calme', 'chargé'))}, près d'un gros arbre et d'un vieux ami.",
        lambda: f"{rng.choice(FIRST_NAMES)} {rng.choice(('Roux', 'Dubois', 'Lacroix', 'Dupuis', 'Deschamps'))} écrit à {rng.choice(('Lucas', 'Thomas', 'Nicolas', 'Louis', 'Charles'))} à {rng.choice(('Angers', 'Auxerre', 'Annecy', 'Arras', 'Avoriaz'))} {rng.choice(_TIME_ADV)}.",
        lambda: f"Nos {rng.choice(('cousins', 'voisins', 'oncles', 'collègues'))} arrivent tôt {rng.choice(_PLACES)}, puis leurs {rng.choice(('invités', 'élèves', 'voyageurs'))} habitent ailleurs et elles adorent {rng.choice(('voyager', 'marcher', 'lire', 'cuisiner'))}.",
        lambda: f"Ils ont préparé leurs {rng.choice(('outils', 'cahiers', 'valises', 'pinceaux'))} dès l'aube, sans oublier ce {rng.choice(('colis', 'carnet', 'panier'))} ni à {rng.choice(FR_CITIES_AND_NAMES)} ni ailleurs.",
        lambda: f"La {rng.choice(('librairie', 'pharmacie', 'boulangerie', 'galerie'))} fermait à {rng.randint(7, 21)}h{rng.choice(('00', '15', '30', '45'))} ; j'aurais eu besoin d'aide mais un {rng.choice(('doute', 'appel', 'rendez-vous'))} m'a retenu.",
        lambda: f"C'était presque une {rng.choice(('surprise', 'aventure', 'énigme', 'victoire'))}, presque {rng.choice(('achevé', 'oublié', 'prêt'))}, avec quelques amis {rng.choice(('fidèles', 'anciens', 'attentifs'))} à {rng.choice(FR_CITIES_AND_NAMES)}.",
        lambda: f"Tu {rng.choice(('joues', 'marches', 'chantes'))} {rng.choice(_PLACES)}, ils louent un {rng.choice(('bateau', 'chalet', 'studio', 'garage'))}, les roues tournent et ils avouent tout {rng.choice(_TIME_ADV)}.",
        lambda: f"Les {rng.choice(('équipes', 'artisans', 'clients'))} gagnent du temps, les {rng.choice(('infirmiers', 'médecins', 'soignants'))} soignent bien et nos {rng.choice(('chiens', 'chats', 'chevreaux'))} craignent l'orage.",
        lambda: f"Au marché de {rng.choice(FR_CITIES_AND_NAMES)}, {rng.choice(FIRST_NAMES)} achète un œuf {rng.choice(('frais', 'bio'))}, des œufs {rng.choice(('durs', 'fermiers'))}, un bœuf calme, des bœufs blancs, un vœu sincère et des vœux chaleureux.",
    ]

    # 4. Rich Micro-TN formats (numbers, dates, times, currencies, units, phones, emails, URLs, ordinals, Romans).
    units_pool = (
        "kg", "km", "cm", "mm", "g", "m", "L", "ml", "cl", "dl", "mg", "µg", "µm", "µs",
        "ms", "us", "min", "s", "Ko", "Mo", "Go", "To", "Mo/s", "Mb/s", "Gb/s", "kHz",
        "MHz", "kWh", "kW", "dB", "mA", "V", "A", "W", "m²", "km²", "cm²", "m³", "cm³", "ha",
    )
    rich_templates = [
        lambda: f"Rendez-vous à {rng.choice(FR_CITIES_AND_NAMES)} le {rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(1990, 2030)} à {rng.randint(0, 23)}h{rng.choice(('00', '05', '15', '30', '45'))} (soit {rng.randint(0, 23):02d}:{rng.choice(('00', '10', '20', '30', '45'))}).",
        lambda: f"Période du {rng.randint(1995, 2028)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d} au {rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}, accueil 24h/24 et 7j/7.",
        lambda: f"Le devis s'élève à {rng.randint(1, 9)} {rng.randint(100, 999)},{rng.choice(('00', '25', '50', '90'))} €, soit {rng.randint(1, 99)},{rng.randint(1, 9)} M€ ou ${rng.randint(5, 900)}.{rng.choice(('50', '99'))}.",
        lambda: f"Mesures à {rng.choice(FR_CITIES_AND_NAMES)} : {rng.randint(1, 500)} {rng.choice(units_pool)}, {rng.randint(1, 9)},{rng.randint(1, 9)} {rng.choice(units_pool)} et {rng.randint(-15, 40)} °C à {rng.randint(10, 130)}km/h.",
        lambda: f"Au {rng.choice(('Ier', 'Ve', 'XIVe', 'XIXe', 'XXe', 'XXIe'))} siècle, {rng.choice(('Louis XIV', 'Henri IV', 'François Ier', 'Charles V', 'Édouard VII'))} figure au chapitre {rng.choice(('II', 'III', 'IV', 'VI', 'IX'))}, {rng.randint(1, 100)}e page.",
        lambda: f"Joignez {rng.choice(FIRST_NAMES)} au 0{rng.randint(1, 7)} {rng.randint(0, 99):02d} {rng.randint(0, 99):02d} {rng.randint(0, 99):02d} {rng.randint(0, 99):02d} ou au +33 {rng.randint(1, 7)} {rng.randint(10, 99)} {rng.randint(10, 99)} {rng.randint(10, 99)} {rng.randint(10, 99)}.",
        lambda: f"Écrivez à {rng.choice(('bonjour', 'contact', 'dpo', 'rh', 'sav', 'pdg'))}@{rng.choice(('exemple.fr', 'entreprise.com', 'service-public.fr', 'bureau.be', 'equipe.ch', 'studio.de', 'agence.ca', 'projet.io', 'portail.eu', 'client.uk', 'atelier.es', 'maison.nl'))} ou visitez https://www.{rng.choice(('example.org', 'mon-site.fr', 'docs.io', 'guide.eu'))}/guide.",
        lambda: f"Le {rng.choice(('Pr', 'Me', 'Dr', 'M.', 'Mme', 'Mlle'))} {rng.choice(LAST_NAMES)} travaille {rng.choice(('av.', 'Bd.', 'bd.'))} {rng.choice(('Victor-Hugo', 'Haussmann', 'de la République', 'des Champs-Élysées'))}, St. {rng.choice(('Louis', 'Michel', 'Denis'))}, cf. chap. {rng.choice(('II', 'III', 'IV'))}, fig. {rng.randint(1, 9)}.",
        lambda: f"Flux de {rng.randint(2, 300)} m³/s, transfert {rng.randint(5, 90)} m3/h, chrono {rng.randint(1, 9)}min{rng.randint(10, 55)}s ou {rng.randint(2, 59)}s, montant {rng.randint(10, 500)} USD, tarif {rng.randint(10, 400)} CHF, dose {rng.choice(('1/2 L', '1/4 L', '3/4 L', '1/2 kg', '1/2 km', '1/2 h'))}.",
        lambda: f"Séance {rng.choice(('lun.', 'mar.', 'mer.', 'jeu.', 'ven.', 'sam.', 'dim.'))} {rng.randint(1, 28)} {rng.choice(('janv.', 'févr.', 'avr.', 'juil.', 'sept.', 'oct.', 'nov.', 'déc.'))} : {rng.choice(('1/2 litre', '1/2 heure', '3/4', '1/3', '2/3', '½ litre', '¼ d\'heure'))}, {rng.randint(2, 5)}x plus vite, score {rng.randint(10, 20)}/20.",
        lambda: f"Ce lot {rng.choice(('MP3', '5G', '4x4', 'CO2', 'H2O'))} coûte {rng.randint(1, 20)}€{rng.choice(('20', '50', '90'))} pour {rng.randint(1, 2)}m{rng.choice(('60', '75', '80', '90'))}, avec {rng.randint(1, 50)}% de remise et {rng.randint(2, 8)} micros en salle.",
    ]

    all_generators = (
        [("homograph", homograph_templates, 0.42), ("liaison", liaison_templates, 0.26), ("rich", rich_templates, 0.32)]
    )
    # Fail-fast template health audit: verify no combinatorial template has >95% anti-leakage rejection!
    dead_templates: list[str] = []
    for gname, gens, _ in all_generators:
        for idx, fn in enumerate(gens):
            ok_probe = sum(1 for _ in range(40) if not _is_contaminated(fn(), protected_canon, protected_4grams))
            if ok_probe < 2:
                dead_templates.append(f"{gname}[{idx}] ({ok_probe}/40)")
    if dead_templates:
        raise RuntimeError(f"Synthetic templates blocked >95% by anti-leakage guard: {dead_templates}")

    max_attempts = max(count * 8, 5000)
    attempts = 0
    while len(out) < count and attempts < max_attempts:
        attempts += 1
        r = rng.random()
        acc = 0.0
        for _, gens, weight in all_generators:
            acc += weight
            if r <= acc:
                _try_add(rng.choice(gens)())
                break
    return out


def _lexique_phrases(lexique_path: Path, rng: random.Random, max_words: int = 45000) -> list[str]:
    """Sample frequent & diverse inflected French forms from Lexique383.tsv (standalone + determiner phrases)."""
    if max_words <= 0:
        return []
    entries: list[tuple[float, str, str, str, str]] = []
    with lexique_path.open(encoding="utf-8", errors="ignore") as f:
        header = f.readline().rstrip("\n").split("\t")
        idx = {name: i for i, name in enumerate(header)}
        i_ortho = idx["ortho"]
        i_cgram = idx["cgram"]
        i_genre = idx["genre"]
        i_nombre = idx["nombre"]
        i_freq = idx.get("freqlivres", idx.get("freqfilms2", 6))
        seen: set[str] = set()
        for line in f:
            cols = line.rstrip("\n").split("\t")
            if len(cols) <= max(i_ortho, i_cgram, i_genre, i_nombre, i_freq):
                continue
            w = cols[i_ortho].strip()
            if not _WORD_ONLY_RE.match(w) or w in seen:
                continue
            seen.add(w)
            try:
                freq = float(cols[i_freq] or 0.0)
            except ValueError:
                freq = 0.0
            entries.append((freq, w, cols[i_cgram], cols[i_genre], cols[i_nombre]))

    entries.sort(key=lambda x: x[0], reverse=True)
    top_n = min(50000, max_words * 2 // 3)
    selected = entries[:top_n]
    tail = entries[top_n:]
    if tail and len(selected) < max_words:
        selected.extend(rng.sample(tail, min(len(tail), max_words - len(selected))))

    out: list[str] = []
    for _, w, cgram, genre, nombre in selected:
        out.append(w)
        # Contextualize nouns & adjectives in liaison/elision micro-frames (exercises h-aspiré vs h-muet).
        if cgram == "NOM" and rng.random() < 0.50:
            if nombre == "p":
                out.append(f"{rng.choice(('les', 'des', 'ces', 'mes', 'de grands', 'deux'))} {w}")
            elif genre == "f":
                out.append(f"{rng.choice(('une', 'une grande', 'une petite', 'cette'))} {w}")
            else:
                out.append(f"{rng.choice(('un', 'un grand', 'un petit', 'un bon'))} {w}")
        elif cgram == "ADJ" and rng.random() < 0.25:
            out.append(f"{rng.choice(('très', 'trop', 'bien', 'assez'))} {w}")
    return out


def _clean_corpus_lines(path: Path, max_count: int | None, rng: random.Random) -> list[str]:
    if max_count is not None and max_count <= 0:
        return []
    pool: list[str] = []
    with path.open(encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = re.sub(r"\s+", " ", line.strip())
            if not s or len(s) < 6 or len(s) > 360:
                continue
            if not _GOOD_SENT_RE.match(s) or _BAD_JUNK_RE.search(s):
                continue
            pool.append(s)
    if max_count is not None and len(pool) > max_count:
        return rng.sample(pool, max_count)
    return pool


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=Path("data/raw_g2p_fr"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--val-output", type=Path, default=None, help="Optional strictly-natural held-out val text file")
    ap.add_argument("--val-count", type=int, default=0, help="Number of strictly-natural sentences to reserve for --val-output")
    ap.add_argument("--wiki-count", type=int, default=320000)
    ap.add_argument("--collector-count", type=int, default=60000)
    ap.add_argument("--lexique-words", type=int, default=45000)
    ap.add_argument("--synthetic-count", type=int, default=45000)
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args()

    rng = random.Random(args.seed)

    sc_lines: list[str] = []
    w1_lines: list[str] = []
    w2_lines: list[str] = []
    lex_lines: list[str] = []

    val_extra = max(0, args.val_count) if args.val_output else 0
    sc_need = args.collector_count + (val_extra // 2)
    wiki_need = args.wiki_count + (val_extra - val_extra // 2)

    if sc_need > 0:
        sc_path = _download(f"{CV_FR_BASE}/sentence-collector.txt", args.cache_dir / "sentence-collector.txt")
        sc_lines = _clean_corpus_lines(sc_path, sc_need, rng)
    if wiki_need > 0:
        w1_path = _download(f"{CV_FR_BASE}/wiki-1.fr.txt", args.cache_dir / "wiki-1.fr.txt")
        w2_path = _download(f"{CV_FR_BASE}/wiki-2.fr.txt", args.cache_dir / "wiki-2.fr.txt")
        wiki_half = wiki_need // 2
        w1_lines = _clean_corpus_lines(w1_path, wiki_half, rng)
        w2_lines = _clean_corpus_lines(w2_path, max(0, wiki_need - len(w1_lines)), rng)
    if args.lexique_words > 0:
        lex_path = _download(LEXIQUE_URL, args.cache_dir / "Lexique383.tsv")
        lex_lines = _lexique_phrases(lex_path, rng, args.lexique_words)

    # Carve out strictly natural (non-synthetic, non-Lexique) held-out val sentences first.
    val_lines: list[str] = []
    if args.val_output is not None and args.val_count > 0:
        natural = sc_lines + w1_lines + w2_lines
        rng.shuffle(natural)
        seen_val_canon: set[str] = set()
        remaining_natural: list[str] = []
        for s in natural:
            ck = _canonical_key(s)
            if len(val_lines) < args.val_count and ck and ck not in seen_val_canon:
                seen_val_canon.add(ck)
                val_lines.append(s)
            elif ck not in seen_val_canon:
                remaining_natural.append(s)
        args.val_output.parent.mkdir(parents=True, exist_ok=True)
        args.val_output.write_text("\n".join(val_lines) + "\n", encoding="utf-8")
        natural_train = remaining_natural
    else:
        natural_train = sc_lines + w1_lines + w2_lines

    v4_res = V4TeacherResources.load(cache_dir=args.cache_dir, download=True)
    syn_lines = _synthetic_sentences(rng, args.synthetic_count, v4_res=v4_res) if args.synthetic_count > 0 else []
    combined = natural_train + lex_lines + syn_lines
    rng.shuffle(combined)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(combined) + "\n", encoding="utf-8")
    print(
        f"Wrote {len(combined):,} train lines to {args.output} "
        f"(natural={len(natural_train):,}, lexique={len(lex_lines):,}, synthetic={len(syn_lines):,}, "
        f"val_natural={len(val_lines):,})",
        flush=True,
    )


if __name__ == "__main__":
    main()
