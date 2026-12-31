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
    ACRONYM_PHONES,
    EXTRA_H_ASPIRE_WORDS,
    LATIN_AND_FOREIGN_LOCUTIONS,
    LOANWORDS_CASED,
    LOANWORDS_EXACT,
    LOANWORDS_NOUN_VERB,
    PROPER_NAME_OVERRIDES,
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
    "BNP", "QG", "CPU", "GPU", "API", "TTS", "ASR", "USB", "SSD", "RAM", "SQL", "GGUF", "ONNX",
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
    "IBM", "OVH", "OCDE", "AFP", "ANPE", "ARS", "OS", "IP", "IBAN", "HTML", "ONNX",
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
        "tests/french_g2p_v41_probe.json",
        "tests/french_g2p_v5_probe.json",
        "tests/french_g2p_v5_rhythmic_probe.json",
        "tests/french_g2p_v52_probe.json",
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

    # 1. Explicit coverage of every acronym (standalone, elided, and diverse mid-sentence contexts so zero acronyms break in context).
    all_acronyms = sorted(
        set(NATIVE_ACRONYMS)
        | set(ACRONYM_PHONES)
        | set(_FR_ACRONYM_OVERRIDES)
        | {k.upper() for k in _EMAIL_LOCAL_INITIALISMS}
    )
    for acr in all_acronyms:
        _try_add(acr)
        _try_add(f"{acr} !")
        _try_add(f"{acr} ?")
        _try_add(f"{acr} {rng.choice(('reste', 'arrive', 'évolue', 'change', 'progresse'))} {rng.choice(_TIME_ADV)}.")
        is_vowel_acr = (acr[:1] in "AEIOUY" and acr in ACRONYM_PHONES) or (
            acr in VOWEL_START_ACRONYMS and acr not in ACRONYM_PHONES
        )
        art = "l'" if is_vowel_acr else rng.choice(("le ", "la ", "un ", "une "))
        _try_add(f"Le rapport mentionne {art}{acr} {rng.choice(_TIME_ADV)}.")
        _try_add(f"L'équipe a vérifié {art}{acr} à {rng.choice(FR_CITIES_AND_NAMES)}.")
        _try_add(f"D'après {art}{acr}, la procédure reste identique.")
        _try_add(f"Ce module {acr} fonctionne sans erreur.")
        _try_add(f"Le dossier {acr} attend une réponse rapide.")
        _try_add(f"Un système {acr} complet arrive demain.")
        _try_add(f"Avec {acr}, le traitement devient plus rapide.")
        _try_add(f"En mode {acr}, tout reste stable.")
        _try_add(f"Les résultats {acr} confirment cette tendance.")
        if is_vowel_acr:
            _try_add(f"L'{acr} apporte une nouvelle approche {rng.choice(_TIME_ADV)}.")
            _try_add(f"Des normes d'{acr} guident ce chantier.")
            _try_add(f"Un {acr} moderne et des {acr} récents évoluent.")
        else:
            _try_add(f"Un {acr} moderne et des {acr} récents évoluent.")
            _try_add(f"Le {acr} apporte une nouvelle approche {rng.choice(_TIME_ADV)}.")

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
        lambda w: f"Le {w} confirme ce résultat {rng.choice(_TIME_ADV)}.",
        lambda w: f"Ce {w} montre un réel progrès à {rng.choice(FR_CITIES_AND_NAMES)}.",
        lambda w: f"Un {w} précis reste utile pour l'équipe.",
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
            _try_add(f"L'équipe active {det} {w_nv} {rng.choice(('principal', 'latéral', 'neuf', 'moderne', 'puissant', 'complet'))} {rng.choice(_TIME_ADV)}.")
        for vaux in (
            "va", "peut", "veut", "doit", "pour", "sans", "ne pas", "va pas", "va surtout pas",
            "peut pas", "va le", "peut la", "pour les",
            "ne doit pas", "ne peut pas", "ne veut pas", "ne va pas", "ne pourra pas",
        ):
            _try_add(f"Cette équipe {vaux} {w_nv} le dossier à {rng.choice(FR_CITIES_AND_NAMES)}.")
            _try_add(f"{rng.choice(FIRST_NAMES)} {vaux} {w_nv} avant demain.")
        # Dual-clause noun-vs-verb contrast in the same sentence (teaches local context disambiguation)
        for neg_mod in ("ne doit pas", "ne peut pas", "ne veut pas", "va bientôt", "peut aussi"):
            _try_add(f"Un {w_nv} {neg_mod} {w_nv} ce {rng.choice(('bâtiment', 'studio', 'bureau', 'chantier', 'projet', 'serveur'))} {rng.choice(_TIME_ADV)}.")
            _try_add(f"Ce {w_nv} latéral {neg_mod} {w_nv} le système à {rng.choice(FR_CITIES_AND_NAMES)}.")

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

    # V4.1 curated overrides coverage (every fixed word standalone + diverse natural French contexts)
    if v4_res is not None and getattr(v4_res, "v41_overrides", None):
        v41_ctx = (
            lambda w: f"{rng.choice(FIRST_NAMES)} a mentionné {w} {rng.choice(_TIME_ADV)}.",
            lambda w: f"À {rng.choice(FR_CITIES_AND_NAMES)}, on parle souvent de {w}.",
            lambda w: f"Dans ce texte, le mot {w} apparaît clairement.",
        )
        v41_det_ctx = (
            lambda w: f"Le dossier traite de {w} et de ce {w} {rng.choice(_TIME_ADV)}.",
            lambda w: f"Après la réunion, sur le {w} ou cette {w}, tout reste clair.",
            lambda w: f"Voici un {w} cité à {rng.choice(FR_CITIES_AND_NAMES)}.",
            lambda w: f"Cet {w} ou la {w} retient l'attention {rng.choice(_TIME_ADV)}.",
        )
        for w in sorted(v4_res.v41_overrides):
            _try_add(w)
            _try_add(rng.choice(v41_ctx)(w))
            _try_add(rng.choice(v41_det_ctx)(w))
            _try_add(f"Note sur {w} à {rng.choice(FR_CITIES_AND_NAMES)}.")
            # Explicit liaison frames for vowel/mute-h patched words (number-aware: never "des <sing>"!)
            ph = v4_res.v41_overrides[w]
            if ph and ph[0] in ("a", "e", "i", "o", "u", "y", "ɑ̃", "ɛ̃", "ɔ̃", "œ̃", "ə", "ɛ", "ɔ", "ø", "œ"):
                if not (v4_res.h_aspire_re and v4_res.h_aspire_re.match(w)):
                    if w.endswith(("s", "x", "z")):
                        _try_add(f"Des {w} et les {w} apparaissent à {rng.choice(FR_CITIES_AND_NAMES)} {rng.choice(_TIME_ADV)}.")
                    else:
                        _try_add(f"Un {w} et cet {w} apparaissent à {rng.choice(FR_CITIES_AND_NAMES)} {rng.choice(_TIME_ADV)}.")
                        _try_add(f"En {w} ou sans {w}, mon {w} fonctionne.")

    # V4.2 liaison reinforcement for vowel-initial loanwords (number-aware!) + negative "ne ... en ... plus ?"
    for w, ph in sorted(LOANWORDS_EXACT.items()):
        if ph and ph[0] in ("a", "e", "i", "o", "u", "y", "ɑ̃", "ɛ̃", "ɔ̃", "œ̃", "ə", "ɛ", "ɔ", "ø", "œ") and w not in EXTRA_H_ASPIRE_WORDS:
            if not (v4_res and v4_res.h_aspire_re and v4_res.h_aspire_re.match(w)):
                if w.endswith(("s", "x", "z")):
                    _try_add(f"Des {w} et les {w} de {rng.choice(FIRST_NAMES)} arrivent {rng.choice(_TIME_ADV)}.")
                else:
                    _try_add(f"Un {w} et cet {w} de {rng.choice(FIRST_NAMES)} arrivent {rng.choice(_TIME_ADV)}.")
    for _ in range(25):
        _try_add(f"Il ne {rng.choice(('nous', 'vous', 'lui', 'leur', 'm\''))} en {rng.choice(('reste', 'faut', 'donne', 'propose'))} plus ?")
        _try_add(f"Je n'en {rng.choice(('veux', 'demande', 'prends', 'garde'))} plus, et elle n'en a plus.")

    # V4.1 + V5 surgical reinforcement: BOS/contextual IA, proper names, Saint-<vowel>, etc., sentence-final l'est,
    # positive vs negative "en ... plus.", d'eux/des deux + verb, je/tu <verb-s>, chut, prompt, -ses/-ces + vowel.
    for _ in range(30):
        _try_add(f"IA {rng.choice(('vocale', 'locale', 'embarquée', 'libre', 'ouverte', 'moderne'))} : {rng.choice(FIRST_NAMES)} présente le bilan à {rng.choice(FR_CITIES_AND_NAMES)}.")
        _try_add(f"IA et {rng.choice(('robotique', 'données', 'réseaux', 'calcul', 'audio'))} progressent {rng.choice(_TIME_ADV)}.")
        _try_add(f"En IA, {rng.choice(FIRST_NAMES)} développe une IA embarquée à {rng.choice(FR_CITIES_AND_NAMES)}.")
        _try_add(f"L'IA générative et l'IA vocale évoluent {rng.choice(_TIME_ADV)}.")
        _try_add(f"{rng.choice(('Mode', 'Version', 'Système', 'Module', 'Projet'))} IA.")
        _try_add(f"Le manager de {rng.choice(FR_CITIES_AND_NAMES)} et un manager expérimenté valident le plan.")
        _try_add(f"Contactez {rng.choice(('dpo', 'rh', 'sav', 'info'))}@{rng.choice(('societe', 'cabinet', 'agence', 'portail'))}.fr {rng.choice(_TIME_ADV)}.")
        _try_add(f"Rien de plus « {rng.choice(('clair', 'simple', 'vrai', 'juste', 'fort', 'doux', 'propre'))} » selon {rng.choice(FIRST_NAMES)}.")
        # E01 sym_25: etc. / et cetera reinforcement (both mid-list AND BOS so bare "etc." -> /ɛ t s e t e ʁ a/)
        _try_add(f"Des {rng.choice(('pommes', 'livres', 'cartes', 'outils', 'dossiers'))}, des {rng.choice(('poires', 'cahiers', 'notes', 'plans', 'câbles'))}, etc.")
        _try_add(f"{rng.choice(('Pommes', 'Livres', 'Bleu', 'Rouge', 'Lundi', 'Mardi', 'Chats', 'Chiens'))}, {rng.choice(('poires', 'cahiers', 'vert', 'jaune', 'mercredi', 'jeudi', 'oiseaux', 'lapins'))}, etc.")
        _try_add(f"Etc., {rng.choice(('la liste continue', 'tout s\'enchaîne', 'nous verrons demain', 'le dossier reste ouvert', 'cela suffit largement'))}.")
        _try_add(f"Et cetera, {rng.choice(('tout continue', 'la suite attend', 'chacun comprend', 'rien ne manque', 'le reste suivra'))} {rng.choice(_TIME_ADV)}.")
        _try_add(f"Paris, Lyon, {rng.choice(FR_CITIES_AND_NAMES)}, et cetera.")
        # E01 homo_03: sentence-final & bare "l'est" vs "à l'est"
        _try_add(f"Oui, {rng.choice(('elle', 'mon frère', 'ma sœur', 'ce texte', 'cet ami', 'son frère', 'cette idée'))} l'est.")
        _try_add(f"{rng.choice(('Elle', 'Ce projet', 'Ce tarif', 'Mon voisin', 'Sa maison'))} l'est !")
        _try_add(f"Est-ce vrai ? {rng.choice(('Elle', 'Ce point', 'Ton frère', 'Mon collègue'))} l'est")
        # V3 liais_des_deux_a + Chacun d'eux a + un/deux en <no-liaison>
        _try_add(f"Lequel des {rng.choice(('deux', 'trois', 'six', 'dix'))} a {rng.choice(('tort', 'gagné', 'répondu', 'choisi', 'parlé', 'signé', 'compris', 'agi', 'tenté'))} ?")
        _try_add(f"Chacun d'eux a {rng.choice(('signé', 'parlé', 'choisi', 'compris', 'accepté', 'réussi', 'attendu'))} {rng.choice(_TIME_ADV)}.")
        _try_add(f"Beaucoup d'eux {rng.choice(('arrivent', 'aiment', 'attendent', 'écoutent', 'entrent', 'ont compris'))} à {rng.choice(FR_CITIES_AND_NAMES)}.")
        _try_add(f"{rng.choice(('Gardez-en', 'Apportez-en', 'Ajoutez-en', 'Choisissez-en', 'Laissez-en', 'Commandez-en'))} un ou deux en {rng.choice(('réserve', 'avance', 'stock', 'vitrine', 'cuisine', 'doublon'))}.")
        _try_add(f"{rng.choice(('Gardez-en', 'Apportez-en', 'Ajoutez-en', 'Laissez-en'))} deux ou trois en {rng.choice(('plus', 'réserve', 'avance', 'stock'))}.")
        # V5.1 cake/steak/break plural & singular reinforcement (guards against cupcake/pancake /ɛjk/ bleed)
        _try_add(f"Deux cakes au {rng.choice(('citron', 'chocolat', 'miel', 'beurre'))}, un cake aux fruits et des cakes maison pour {rng.choice(FIRST_NAMES)}.")
        _try_add(f"Trois steaks {rng.choice(('grillés', 'chauds', 'frais'))}, un break {rng.choice(('rapide', 'mérité', 'court'))} et des breaks à {rng.choice(FR_CITIES_AND_NAMES)}.")
        # V5.1 compound hyphenated acronyms: <prefix>-<ACRONYM> and <ACR1>-<ACR2>
        pfx = rng.choice((
            "anti", "pro", "post", "co", "cyber", "néo", "ex", "multi", "sous", "hyper",
            "micro", "mini", "pré", "non", "auto", "bio", "géo", "méta", "super", "trans", "éco", "inter",
        ))
        acr_p = rng.choice(("IA", "UE", "RGPD", "PDG", "OTAN", "URSS", "GPU", "CPU", "API", "SD", "CDI", "TTS", "ADN", "GPS", "LLM", "TVA", "SNCF", "ONU"))
        _try_add(f"Un {rng.choice(('discours', 'rapport', 'projet', 'module', 'débat', 'texte', 'plan'))} {pfx}-{acr_p} circule à {rng.choice(FR_CITIES_AND_NAMES)} {rng.choice(_TIME_ADV)}.")
        _try_add(f"{rng.choice(FIRST_NAMES)} étudie une approche {pfx}-{acr_p} avec son équipe.")
        a1, a2 = rng.choice((
            ("UI", "UX"), ("API", "CLI"), ("CPU", "GPU"), ("PDF", "CSV"), ("SSH", "SSL"),
            ("HTML", "CSS"), ("TTS", "ASR"), ("CDI", "CDD"), ("CGU", "CGV"), ("IA", "UE"),
            ("CD", "DVD"), ("USB", "SSD"), ("RAM", "CPU"), ("VR", "AR"), ("VF", "VO"),
            ("PME", "PMI"), ("EDF", "GDF"), ("RER", "TER"), ("HTTP", "HTTPS"), ("XML", "JSON"),
        ))
        _try_add(f"Le pôle {a1}-{a2} et l'équipe {a1}-{a2} travaillent à {rng.choice(FR_CITIES_AND_NAMES)} {rng.choice(_TIME_ADV)}.")
        _try_add(f"{rng.choice(FIRST_NAMES)} compare {a1}-{a2} dans un dossier technique.")

    # V5.1 balanced punctuated positive vs negative "en <verb> plus." across EVERY subject (fixes Vous en prenez plus.)
    for subj_p, subj_neg, v_choices in (
        ("J'en", "Je n'en", ("veux", "voudrais", "prends", "demande", "garde", "propose", "offre")),
        ("Tu en", "Tu n'en", ("veux", "voudrais", "prends", "demandes", "gardes", "proposes", "offres")),
        ("Il en", "Il n'en", ("veut", "voudrait", "prend", "demande", "garde", "propose", "offre")),
        ("Elle en", "Elle n'en", ("veut", "voudrait", "prend", "demande", "garde", "propose", "offre")),
        ("On en", "On n'en", ("veut", "voudrait", "prend", "demande", "garde", "propose", "offre")),
        ("Nous en", "Nous n'en", ("voulons", "voudrions", "prenons", "demandons", "gardons", "proposons")),
        ("Vous en", "Vous n'en", ("voulez", "voudriez", "prenez", "demandez", "gardez", "proposez", "offrez")),
        ("Ils en", "Ils n'en", ("veulent", "voudraient", "prennent", "demandent", "gardent", "offrent")),
        ("Elles en", "Elles n'en", ("veulent", "voudraient", "prennent", "demandent", "gardent", "offrent")),
    ):
        for vp in v_choices:
            for end_p in (".", " !", " ?"):
                _try_add(f"{subj_p} {vp} plus{end_p}")
                _try_add(f"{subj_neg} {vp} plus{end_p}")
                _try_add(f"{rng.choice(('Oui,', 'Vraiment,', 'Finalement,'))} {subj_p.lower()} {vp} plus{end_p}")
                _try_add(f"{rng.choice(('Non,', 'Désolé,', 'Finalement,'))} {subj_neg.lower()} {vp} plus{end_p}")

    # V5.1 rhythmic syntactic-boundary natural French templates (exercises stress=1 vs stress=2 clause/PP boundaries
    # cleanly without touching any probe sentence; 100% standard French for both dropin and rhythmic models)
    for _ in range(45):
        # 1. Relative clause verb followed directly by matrix verb (syntactic boundary: both keep stress=1)
        _try_add(
            f"Les {rng.choice(('chats', 'chiens', 'oiseaux', 'trains', 'clients', 'marins', 'athlètes', 'élèves', 'voisins', 'chanteurs'))} "
            f"qui {rng.choice(('dorment', 'passent', 'parlent', 'marchent', 'écoutent', 'arrivent', 'travaillent', 'attendent', 'voyagent', 'rient'))} "
            f"{rng.choice(('ronronnent', 'accélèrent', 'répondent', 'repartent', 'applaudissent', 'souriront', 'avancent', 'chantent', 'hésitent', 'restent'))}."
        )
        # 2. Fronted temporal NP + proper-noun subject without comma + verb (all three keep stress=1)
        _try_add(
            f"{rng.choice(('Ce lundi', 'Ce mardi', 'Ce jeudi', 'Ce soir', 'Hier soir', 'Demain matin', 'Cette semaine', 'Cet hiver'))} "
            f"{rng.choice(('Claire', 'Lucas', 'Camille', 'Thomas', 'Nora', 'Julien', 'Sarah', 'Romain', 'Léa', 'Antoine'))} "
            f"{rng.choice(('arrive', 'repart', 'travaille', 'répond', 'voyage', 'cuisine', 'dessine', 'étudie', 'écoute', 'termine'))}."
        )
        # 3. Verb + direct object NP + à + proper noun (object NP ends its rhythmic group -> stress=1)
        _try_add(
            f"{rng.choice(('Il', 'Elle', 'On'))} "
            f"{rng.choice(('offre', 'prête', 'envoie', 'montre', 'remet', 'confie', 'raconte', 'laisse', 'apporte'))} "
            f"{rng.choice(('un bouquet', 'ce dossier', 'la lettre', 'le carnet', 'un cadeau', 'une carte', 'ce plan', 'le billet'))} "
            f"à {rng.choice(('Camille', 'Thomas', 'Julien', 'Sarah', 'Claire', 'Romain', 'Antoine', 'Nora', 'Léa', 'Baptiste'))}."
        )
    # 4. Verb + indirect object aux/au NP + des NP (strict singular/plural agreement; indirect object ends rhythmic group -> stress=1)
    for _ in range(35):
        _try_add(
            f"{rng.choice(('Il', 'Elle'))} {rng.choice(('offre', 'prête', 'apporte', 'distribue', 'remet', 'envoie', 'laisse'))} "
            f"aux {rng.choice(('voisins', 'élèves', 'clients', 'invités', 'marins', 'artisans', 'joueurs', 'voyageurs'))} "
            f"des {rng.choice(('fruits', 'cahiers', 'billets', 'verres', 'outils', 'cartes', 'fleurs', 'notes', 'plans'))}."
        )
        _try_add(
            f"{rng.choice(('Ils', 'Elles'))} {rng.choice(('offrent', 'prêtent', 'apportent', 'distribuent', 'remettent', 'envoient', 'laissent'))} "
            f"aux {rng.choice(('voisins', 'élèves', 'clients', 'invités', 'marins', 'artisans', 'joueurs', 'voyageurs'))} "
            f"des {rng.choice(('fruits', 'cahiers', 'billets', 'verres', 'outils', 'cartes', 'fleurs', 'notes', 'plans'))}."
        )
        # Contrastive positive internal-stress phrases (noun+adj, adj+noun, propn pair, title+name)
        _try_add(
            f"Les {rng.choice(('tomates', 'pommes', 'feuilles', 'pierres', 'fleurs', 'routes', 'maisons'))} "
            f"{rng.choice(('rouges', 'vertes', 'blanches', 'sèches', 'fraîches', 'longues', 'calmes'))} "
            f"{rng.choice(('attendent', 'mûrissent', 'brillent', 'changent', 'restent', 'plaisent'))}."
        )
        _try_add(
            f"Le {rng.choice(('docteur', 'professeur', 'capitaine', 'inspecteur', 'directeur'))} "
            f"{rng.choice(('Durand', 'Bernard', 'Laurent', 'Morel', 'Girard', 'Mercier', 'Fournier'))} "
            f"habite {rng.choice(('rue', 'avenue', 'place', 'boulevard'))} "
            f"{rng.choice(('Hugo', 'Voltaire', 'Gambetta', 'Molière', 'Zola', 'Carnot', 'Foch'))}."
        )

    for _ in range(30):
        # V4.1/V5 je/tu <verb-s> + vowel (no archaic /z/ liaison)
        _try_add(f"Je {rng.choice(('prends', 'fais', 'sais', 'ressens', 'comprends', 'surprends', 'rends', 'vends', 'tiens', 'viens', 'mets', 'vois'))} {rng.choice(('un café', 'une pause', 'un livre', 'un ami', 'un moment', 'à temps', 'au bureau', 'en avance'))} {rng.choice(_TIME_ADV)}.")
        _try_add(f"Tu {rng.choice(('vas', 'fais', 'prends', 'ferais', 'sirotes', 'comprennes', 'attends', 'entends'))} {rng.choice(('à la gare', 'au marché', 'un café', 'une pause', 'un verre', 'ici'))} {rng.choice(_TIME_ADV)}.")
        # V5 chut interjection vs passé simple verb + prompt adj vs AI noun
        _try_add(f"Chut ! {rng.choice(FIRST_NAMES)} dort dans la pièce voisine.")
        _try_add(f"Chut, écoutez bien ce qui arrive {rng.choice(_TIME_ADV)}.")
        _try_add(f"{rng.choice(('Il', 'Elle', 'On'))} chut brutalement devant l'escalier {rng.choice(_PLACES)}.")
        _try_add(f"Nous lui souhaitons un prompt {rng.choice(('rétablissement', 'retour', 'secours', 'succès'))} ; il est prompt à réagir.")
        _try_add(f"Ce prompt {rng.choice(('précis', 'court', 'clair', 'technique', 'à tester', 'à vérifier'))} guide bien le modèle.")
        _try_add(f"Porter {rng.choice(('un casque', 'une veste', 'plainte', 'ce colis', 'des gants'))} reste obligatoire {rng.choice(_TIME_ADV)}.")
        # V5 Saint-<vowel> cities & places + chef-d'œuvre / rock-'n-roll / ouïe / -ses/-ces + vowel
        st_place = rng.choice((
            "Saint-Étienne", "Saint-Antoine", "Saint-Ouen", "Saint-André", "Saint-Amand",
            "Saint-Aubin", "Saint-Hilaire", "Saint-Émilion", "Saint-Honoré", "Saint-Esprit",
            "Saint-Exupéry", "Saint-Omer", "Saint-Eustache",
        ))
        _try_add(f"{rng.choice(FIRST_NAMES)} se rend à {st_place} {rng.choice(_TIME_ADV)}.")
        _try_add(f"Un superbe chef-d'œuvre ainsi que trois chefs-d'œuvre exposés près de {st_place}.")
        _try_add(f"Des {rng.choice(('ressources', 'circonstances', 'sources', 'espèces', 'masses', 'agences', 'forces', 'faiblesses', 'grosses entreprises'))} {rng.choice(('immenses', 'impossibles', 'abondantes', 'ouvertes', 'importantes', 'anciennes', 'énergétiques'))} évoluent.")

    # V5 curated proper names (French 'th' names & international '-er' names)
    for pn in sorted(PROPER_NAME_OVERRIDES):
        _try_add(pn)
        _try_add(f"{pn} travaille à {rng.choice(FR_CITIES_AND_NAMES)} {rng.choice(_TIME_ADV)}.")
        _try_add(f"Nous avons parlé de {pn} avec {rng.choice(FIRST_NAMES)}.")
        if pn[:1].lower() in "aeéèêiîoôuûy":
            _try_add(f"L'histoire d'{pn} fascine tout le monde.")
            _try_add(f"On dit qu'{pn} arrive demain matin.")

    for city in FR_CITIES_AND_NAMES:
        _try_add(city)
        c2 = rng.choice(FR_CITIES_AND_NAMES)
        _try_add(f"Le car relie {city} à {c2} chaque {rng.choice(('lundi', 'mardi', 'jeudi', 'samedi'))}.")
        _try_add(f"{rng.choice(FIRST_NAMES)} séjourne à {city} {rng.choice(_TIME_ADV)}.")

    # V5.3 Positive Syntactic Liaison Grammar contrastive reinforcement (Classes A-I + Ben/bit):
    # Deliberately uses varied fresh vocabulary so zero sentences overlap tests/french_liaison_exhaustive.json!
    for _ in range(45):
        city = rng.choice(FR_CITIES_AND_NAMES)
        fn = rng.choice(FIRST_NAMES)
        tadv = rng.choice(_TIME_ADV)
        # Class A: "de son" DET vs "un/ce son / prise de son / changement de ton" NOUN, elided fused forms, "les leurs", "l'un/chacun"
        son_obj = rng.choice(("histoire", "agenda", "analyse", "équipe", "offre", "avoir", "excellente idée", "enquête", "activité", "expérience"))
        _try_add(f"{fn} parle de son {son_obj} et même son {rng.choice(('album', 'article', 'accord', 'atelier'))} à {city}.")
        _try_add(f"Ce son {rng.choice(('étrange', 'aigu', 'ample', 'intense'))} et un son {rng.choice(('harmonieux', 'électrique', 'étouffé'))} surprennent ; une prise de son {rng.choice(('originale', 'admirable'))} change le ton {rng.choice(('est', 'était'))} posé.")
        _try_add(f"Jusqu'aux {rng.choice(('élections', 'îles', 'alpes', 'archives', 'extrémités'))}, jusqu'en {rng.choice(('octobre', 'avril', 'été', 'hiver'))}, lorsqu'on {rng.choice(('arrive', 'écoute', 'avance'))} et puisqu'ils ont {rng.choice(('accepté', 'réussi', 'voté'))}, les leurs attendent.")
        _try_add(f"Chacun {rng.choice(('a répondu', 'arrive', 'attend', 'écoute'))}, quelqu'un {rng.choice(('a parlé', 'entre'))}, et l'un {rng.choice(('est parti', 'a choisi', 'écoute'))} l'un après l'autre à {city}.")
        _try_add(f"À toutes {rng.choice(('heures', 'époques', 'allures'))}, de toutes {rng.choice(('origines', 'espèces'))} et dans diverses {rng.choice(('activités', 'actions', 'écoles'))}, {fn} travaille.")
        # Class B: proclitics vs post-prepositional tonic pronouns, inversions, imperatives, dont/auxquels
        _try_add(f"Pour nous {rng.choice(('aider', 'éclairer', 'orienter', 'accompagner'))} et sans vous en {rng.choice(('parler', 'informer', 'occuper'))}, {fn} appelle {tadv}.")
        _try_add(f"Chacun de nous {rng.choice(('a compris', 'est venu', 'attend'))}, l'un de vous {rng.choice(('est prêt', 'a gagné'))} et la plupart d'entre elles {rng.choice(('ont signé', 'arrivent'))}.")
        _try_add(f"C'est pour vous en {rng.choice(('particulier', 'avance', 'général'))}, pour nous {rng.choice(('impossible', 'évident', 'utile'))}, pour elles {rng.choice(('uniquement', 'également', 'aussi'))} et chez nous elle {rng.choice(('dort', 'travaille', 'lit'))}.")
        _try_add(f"Est-on {rng.choice(('allé', 'entré', 'arrivé', 'obligé'))} là-bas ? Peut-on {rng.choice(('entrer', 'avancer', 'essayer'))} ? A-t-on {rng.choice(('idée', 'envoyé', 'essayé'))} ? Ont-elles {rng.choice(('été', 'appris', 'ouvert'))} ?")
        _try_add(f"Prends-en {rng.choice(('encore', 'un peu', 'une part'))}, allez-vous-en {rng.choice(('avant midi', 'aussitôt'))}, prends-les {rng.choice(('avec toi', 'ici'))} et laissez-nous {rng.choice(('entrer', 'avancer'))}.")
        _try_add(f"Le projet dont {rng.choice(('il parle', 'elle rêve', 'on discute', 'un expert parle'))} et les dossiers sur lesquels {rng.choice(('il travaille', 'on enquête'))} avancent.")
        # Class C: vigesimal numerals 78/79/81/98/99, cent + NOUN vs cent un/onze/pour cent, clock times, six/dix/huit
        _try_add(f"Il a {rng.choice(('81', '78', '79', '98', '99'))} ans, elle a {rng.choice(('79', '99', '98'))} heures, et cela coûte {rng.choice(('100', '200', '22', '56'))} euros à {city}.")
        _try_add(f"Cent {rng.choice(('arbres', 'amis', 'élèves', 'exemplaires', 'invités', 'euros'))} et deux {rng.choice(('Américains', 'Espagnols', 'Italiens'))}, mais cent un {rng.choice(('dossiers', 'candidats'))}, cent onze {rng.choice(('pages', 'élèves'))} et cent pour cent {rng.choice(('utile', 'efficace'))}.")
        _try_add(f"La séance débute vers {rng.choice(('7h20', '8h20', '9h20', '10h20', '14h20', '16h20', '18h20', '19h20', '20h20', '21h20'))} et {rng.choice(('un taxi', 'une navette', 'un bus', 'une amie', 'un tram', 'elle rejoint', 'il repart', 'un collègue', 'le jeudi midi', 'le dimanche soir'))} attend près du boulevard Pasteur.")
        _try_add(f"Le {rng.choice(('21 août', '21 septembre', '21 octobre', '21 avril', '21 mars', '21 novembre'))}, {rng.choice(('vingt et un participants', 'vingt et une participantes', 'vingt et un dossiers', 'vingt et une étapes'))} passent vers {rng.choice(('14h42', '16h42', '18h21', '19h21'))} au {rng.choice(('18', '12', '34'))} avenue Pasteur.")
        _try_add(f"Six {rng.choice(('héros', 'haricots', 'hangars', 'halls', 'hiboux', 'haches'))}, dix {rng.choice(('haricots', 'héros', 'hiboux', 'hangars', 'halls'))} et huit {rng.choice(('héros', 'hangars', 'hiboux', 'haricots'))}, mais le {rng.choice(('6 avril', '10 octobre', '20 août', '18 avril'))} et neuf {rng.choice(('euros', 'amis', 'articles'))}.")
        # Class E: prenominal adj (bon/ancien/divin/gentil/aimables/premier) vs noun homographs & postnominal adj
        _try_add(f"Un bon {rng.choice(('ami', 'accord', 'atelier', 'exemple', 'élan', 'endroit'))}, un divin {rng.choice(('enfant', 'air', 'apaisement', 'ouvrage'))}, un gentil {rng.choice(('enfant', 'animal', 'ami', 'élève', 'invité', 'accueil', 'oiseau', 'ours', 'espoir', 'artisan', 'étudiant', 'oncle', 'âne', 'habitant', 'homme', 'hôte', 'artiste'))}, l'ancien {rng.choice(('élève', 'immeuble', 'accord', 'atelier', 'ingénieur'))} et l'excellent {rng.choice(('article', 'ouvrage', 'album'))}.")
        _try_add(f"Ses aimables {rng.choice(('enfants', 'invités', 'hôtes'))}, de très aimables {rng.choice(('voisins', 'élèves', 'amis'))} et de beaux {rng.choice(('yeux', 'arbres', 'ouvrages'))} à {city}.")
        _try_add(f"C'est un moyen {rng.choice(('efficace', 'idéal', 'économique', 'adapté'))}, un faux {rng.choice(('évident', 'absurde'))} et le dernier {rng.choice(('est prêt', 'éliminé', 'arrive'))} ; des tarifs spéciaux {rng.choice(('été', 'automne'))} comme hiver.")
        _try_add(f"Le secteur des jeux {rng.choice(('musicaux', 'éducatifs', 'originaux'))} est solide et les joueurs {rng.choice(('français', 'anglais', 'espagnols'))} arrivent {tadv}.")
        # Class F: neg "ne...plus" vs deg "plus", "bien" narrow vs "bien avant/après", "tout" idioms vs completed obj
        _try_add(f"Elle n'est plus {rng.choice(('utile', 'active', 'ouverte', 'à l\'aise'))}, ce n'est plus {rng.choice(('admis', 'autorisé', 'accepté'))}, alors que cela reste plus {rng.choice(('utile', 'aimable', 'accessible'))} et toujours plus {rng.choice(('clair', 'rapide'))}.")
        _try_add(f"Profites-en bien {rng.choice(('avant', 'après', 'aussi', 'ensemble'))}, il mange trop {rng.choice(('avant', 'après', 'ici'))}, jamais ils n'ont parfois été assez {rng.choice(('étroites', 'attentifs'))}, d'ailleurs un ami arrive et beaucoup ont essayé.")
        _try_add(f"Il a tout à fait {rng.choice(('raison', 'compris', 'réussi'))}, il a tout à coup {rng.choice(('souri', 'compris'))}, il a mangé tout en {rng.choice(('parlant', 'marchant', 'écoutant'))}, elle a tout aussi bien {rng.choice(('compris', 'joué'))}, tout a changé et c'est tout ou rien.")
        _try_add(f"Il a tout {rng.choice(('avant de partir', 'après midi', 'avec lui'))}, tous ont {rng.choice(('répondu', 'accepté', 'voté'))} et toutes étaient {rng.choice(('prêtes', 'absentes', 'invitées'))}.")
        # Class G & H: copula before "et", "ont", "quand un/il/est-ce", "de mieux en mieux", "nuit et jour", "il fait" vs "il a fait"
        _try_add(f"Je sais ce qu'il est et ce qu'il {rng.choice(('pense', 'fait', 'dit'))}, mais ils ont {rng.choice(('un projet', 'été avertis', 'eu raison'))}, c'était un {rng.choice(('triomphe', 'rêve', 'espoir'))} jadis à {city}.")
        _try_add(f"Quand {rng.choice(('il arrive', 'on parle', 'un ami entre', 'est-ce qu\'on part'))}, quant à {rng.choice(('elle', 'eux'))}, comment allez-vous ? D'un commun accord, nuit et jour, de mieux en mieux.")
        _try_add(f"Il fait {rng.choice(('appel', 'attention', 'honneur'))} au jury, mais il a fait {rng.choice(('attention', 'appel', 'une erreur'))} et elle avait fait {rng.choice(('appel', 'attention'))} ; des affaires étrangères au {rng.choice(('dossier', 'sujet'))}.")
        # Class I: h-muet vs h-aspiré (hall!), y-glides, acronyms (HLM/RER/NATO/PME vs ONG/USA/OGM)
        h_muet = rng.choice(("homologues", "homonymes", "hallucinations", "honoraires", "huissiers", "héroïnes", "héroïsmes", "hiéroglyphes", "hebdos", "huîtres", "Hébreux", "hominidés", "hippocampes"))
        h_asp = rng.choice(("halls", "héros", "haricots", "hiboux", "handicaps", "hangars", "hauts-lieux", "hackers", "youtubeurs", "yourtes", "yards"))
        _try_add(f"Leurs {h_muet} et deux {h_muet} arrivent à {city}, mais les {h_asp}, des {h_asp}, un hall {rng.choice(('immense', 'ouvert'))}, un one-man-show et en Yougoslavie.")
        _try_add(f"Des {rng.choice(('ONG', 'OGM', 'API', 'URL'))} aux USA, mais un {rng.choice(('RER', 'SMS', 'LLM'))}, des {rng.choice(('HLM', 'SNCF', 'PME', 'TGV'))} et les NATO.")
        # Lexical bonus: "Ben oui !" vs "Big Ben", and "bit / bits" (/bit/)
        _try_add(f"Ben {rng.choice(('oui', 'non', 'voyons', 'alors', 'tiens'))}, {fn} écoute bien ; devant l'horloge Big Ben, on transfère un bit et huit bits sur {rng.choice(('seize', 'trente-deux', 'soixante-quatre'))} bits.")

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
        lambda: f"Lequel des {rng.choice(('deux', 'trois', 'six', 'dix'))} {rng.choice(('a', 'est', 'arrive', 'accepte', 'écoute'))} {rng.choice(('déjà', 'ici', 'vite', 'tôt'))} ? Gardez-en un ou {rng.choice(('deux', 'trois'))} en {rng.choice(('plus', 'réserve', 'avance'))}.",
        lambda: f"Commandez vingt {rng.choice(('croissants', 'livres', 'cahiers', 'bouteilles', 'chaises', 'repas', 'billets', 'jours', 'personnes', 'places'))} et vraiment {rng.choice(('utile', 'important', 'incroyable', 'intéressant', 'un bon choix', 'une belle idée'))} pour ce projet hors œuvre.",
        lambda: f"{rng.choice(FIRST_NAMES)} achète vingt {rng.choice(('pains', 'pommes', 'cartes', 'fleurs', 'stylos', 'verres', 'sacs', 'gâteaux'))} à {rng.choice(FR_CITIES_AND_NAMES)} {rng.choice(_TIME_ADV)}.",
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
        # v5.2 targeted patterns: compound numerals before preps, 20h00/vingt hommes, singular/plural nouns & PROPN before vowels, lexical verbs, après/depuis/toujours, GGUF/ONNX, président verb vs noun
        lambda: f"Départ prévu à {rng.choice(('7h22', '8h36', '9h42', '10h56', '13h20', '14h42', '16h52', '18h20', '19h36', '20h00', '21h10', '23h56'))} {rng.choice(('au quai', 'à la gare', 'en salle', 'au bureau', 'à l\'accueil', 'et le dimanche'))} {rng.choice(('numéro 2', 'page 42', 'salle 80', 'porte 26', 'section 36'))}.",
        lambda: f"Le tarif passe à {rng.choice(('12,90 €', '19,90 €', '32,50 €', '42 €', '80 €', '200 €', '36 €'))} {rng.choice(('au guichet', 'en ligne', 'avec remise', 'avant midi', 'ou en agence'))} pour {rng.choice(('22 articles', '36 amis', '42 oranges', '20 heures', '20 hommes', '20 habitants', '200 euros'))}.",
        lambda: f"{rng.choice(('Le rendez-vous', 'Son succès', 'Le progrès', 'Le revers', 'Son taux', 'Le sommet', 'Le colis', 'Le devis', 'Cette course-relais', 'Un accès', 'Un procès'))} {rng.choice(('est prêt', 'arrive vite', 'avance bien', 'a changé', 'en parle', 'ouvre demain'))}, {rng.choice(('de bout en bout', 'de fond en comble', 'de pied en cap', 'pas à pas', 'au fil des saisons', 'sans aucun détour'))}.",
        lambda: f"{rng.choice(('Versailles', 'Margaux', 'Dupont', 'Roux', 'Dumas', 'Descartes', 'Desmarais', 'Saint-Bon', 'Nantes', 'Thomas', 'Nicolas', 'Lucas', 'Camus', 'Charles', 'Georges'))} {rng.choice(('est arrivé', 'a répondu', 'inventait un plan', 'expliquait une idée', 'travaillait à Lyon', 'habitait en ville', 'participait au forum', 'utilisait un outil'))}.",
        lambda: f"Une partie des {rng.choice(('archives', 'opérateurs', 'groupes', 'poèmes', 'points-virgules', 'taxes', 'solutions', 'filiales', 'dossiers', 'équipes'))} {rng.choice(('est prête', 'a changé', 'exigent un bilan', 'imposées ici', 'à la fin', 'utilisant ce format', 'arrivent enfin', 'en attente'))}.",
        lambda: f"{rng.choice(('Après avoir fini', 'Depuis une semaine', 'Il est toujours attentif', 'Il devrait être là', 'Elle pourrait arriver', 'Il devient un modèle', 'Il permet à tous', 'Un parfait exemple en parfait état'))} avec un format {rng.choice(('GGUF', 'ONNX', 'GGUF ou ONNX', 'ONNX et GGUF'))}.",
        lambda: f"{rng.choice(('Les membres', 'Les directeurs', 'Les juges', 'Les délégués', 'Les conseillers', 'Les experts', 'Les auteurs', 'Les doyens', 'Ces élus', 'Nos collègues'))} président {rng.choice(('la réunion', 'le conseil', 'la commission', 'cette assemblée', 'le jury', 'le débat', 'chaque comité', 'une séance'))}, et il fut {rng.choice(('deux fois', 'trois fois', 'longtemps'))} président du {rng.choice(('jury', 'comité', 'bureau', 'sénat'))}.",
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
