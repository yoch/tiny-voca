"""Comprehensive validation & regression test suite for ``tiny_voca.g2p_fr``,
``scripts/export_g2p_gguf.py``, ``scripts/train_g2p_fr.py``, ``js/g2p_fr.js``,
and ``js/worker_fr.js``.
"""

from __future__ import annotations

from contextlib import nullcontext
from itertools import product
import json
import os
from pathlib import Path
import random
import re
import shutil
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter
import types
import unicodedata
import unittest
from unittest.mock import patch

import numpy as np
import torch

from tiny_voca import g2p_fr
from tiny_voca.config import Config
from tiny_voca.g2p_fr import (
    CHAR_TO_ID,
    CTC_BLANK,
    CTC_ID_TO_PAIR,
    CTC_VOCAB_SIZE,
    FrenchG2P,
    G2PConfig,
    MICRO_TN_VERSION,
    PAIR_TO_CTC_ID,
    decode_ctc_greedy,
    encode_chars,
    encode_ctc_targets,
    export_g2p_onnx,
    load_g2p_checkpoint,
    normalize_french_for_g2p,
    prepare_french_structure_for_g2p,
)
from tiny_voca.model import TinyVoca
from tiny_voca.text import (
    BOS, EOS, PHONE_SET, PUNCTUATION, SP, SYMBOL_TO_ID, SYMBOLS, UNK, NothingToPronounce, Phonemized,
)

ROOT = Path(__file__).resolve().parents[1]

EDGE_FUZZ_CASES = [
    # Accented words immediately after digits / units (guards JS ASCII \b regression)
    "3 clés et 5 clémentines.",
    "2 hôtels, 3 héros et 3 hélicoptères.",
    "5 minéraux rares et 10 minéraux.",
    "3 haïkus et 10 haïtiens.",
    "2 Moïse et 1 xérès.",
    "Édouard VII et Chapitre Véronique.",
    "Modèle 05/12 et unité-2.",
    "rené@exemple.fr et café-2.",
    # Thousands, dot-decimals, currencies, feminine agreements
    "1 000, 1 005, 10 000 et 2 500 000.",
    "1.000 euros et 1.000.",
    "1.500 € et 0,1 € et 2,1x.",
    "Cela coûte $12.99, $1.50, £1, 1 £ et 50 £.",
    "2.5 Go de RAM, 500 us, 21 min et 1 ms.",
    "Nous avons installé 3 micros et mesuré 1 µs, 500 µs, 10 µg et 2 µm.",
    "Il roulait à 120km/h avec un vent de 10m/s.",
    "5 M EUROS et 4,56 Md€.",
    # Clocks, heights, inline prices, ranges, glued alphanumerics
    "21h30, 1h30min, 1 h 01 min et 00h15.",
    "5€50, 1€50, 1m80 et 2m05.",
    "MP3, 5G, 4x4, CO2 et H2O.",
    "20-3, 60-10, 2020-2024 et 10-15 minutes.",
    "En 2011/12 et 2013/2014.",
    # Standalone Y vs contextual Y, W
    "Y a-t-il un médecin ? Y compris toi.",
    "L'axe Y, le chromosome Y et la classe W.",
    "Y",
    # Pre-NFKC traps: nº, ´, mixed fractions, powers, cm³
    "nº 5 et Nº 12 et l´ami.",
    "1½ litre, 2¼ heures, 10², 10³, 1 cm³ et cm³.",
    # Compact phones, leading zeros, huge integers, grouped ordinals
    "0612345678, 007 et 05.",
    "1 000e et 2 500e.",
    "12345678901234567890",
    # Math symbols, non-French diacritics, emojis
    "3 × 4 = 12 ÷ 2 § 5.",
    "José, São Paulo et El Niño.",
    "Søren, Łódź, Straße et İstanbul.",
    "Bonjour 😀 !",
    # Structure: lists, dialogues, abbreviations, emails
    "Le Pr Moreau, Me Lefèvre et le Dr Petit se retrouvent av. Victor-Hugo, bât. B, esc. 2, Tél. : 06 12 34 56 78.",
    "mme Dupont et mlle Martin rencontrent MME.",
    "Réunion lun. 5 janv., mar. 14 févr., mer. 3 avr., ven. 12 sept. et dim. 1er déc.",
    "— Tu viens ? — Non !",
    "Étapes :\n1. Ouvrir\n2. Fermer",
    "Ingrédients :\n- 3 œufs\n- 100 g de sucre",
    "Contactez dpo@entreprise.fr, rh@societe.com ou sav@exemple.fr.",
    "Voir p. 12, etc. Il part ensuite.",
]


def _french_fixture_texts() -> list[str]:
    texts = []
    for path in sorted((ROOT / "tests").glob("french_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        texts.extend(row["text"] for row in (data["cases"] if isinstance(data, dict) else data))
    return texts


def _without_prose_fast_path():
    # With the exclusion regex matching every input, the original rules all run.
    return patch.object(g2p_fr, "_MICRO_TN_PROSE_EXCLUSION_RE", re.compile(""))


def _decode_ctc_reference(ctc_ids, unknown_chars: tuple[str, ...] = ()) -> Phonemized:
    """Original frame-by-frame decoder for differential tests."""
    symbols: list[str] = [BOS]
    ids: list[int] = [SYMBOL_TO_ID[BOS]]
    stress: list[int] = [0]
    prev = CTC_BLANK
    for tok in ctc_ids:
        if tok != CTC_BLANK and tok != prev:
            if not (0 < tok < len(CTC_ID_TO_PAIR)):
                raise ValueError(f"CTC class id out of range: {tok}")
            pair = CTC_ID_TO_PAIR[tok]
            if pair is not None:
                sym_id, st = pair
                sym = SYMBOLS[sym_id]
                if sym == SP:
                    if symbols[-1] not in PHONE_SET:
                        prev = tok
                        continue
                    symbols.append(sym)
                    ids.append(sym_id)
                    stress.append(0)
                elif sym in PUNCTUATION:
                    if symbols[-1] == SP:
                        symbols.pop()
                        ids.pop()
                        stress.pop()
                    if symbols[-1] == sym:
                        prev = tok
                        continue
                    symbols.append(sym)
                    ids.append(sym_id)
                    stress.append(0)
                else:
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
    if not any(s in PHONE_SET for s in symbols):
        raise NothingToPronounce("the text has nothing to pronounce")
    return Phonemized(tuple(symbols), tuple(ids), tuple(stress), unknown_chars)


class TestFrenchG2PSpeedups(unittest.TestCase):
    def test_micro_tn_differential(self):
        corpus = _french_fixture_texts() + EDGE_FUZZ_CASES
        abbreviations = (
            "m. dupont", "mm. dupont", "mme dupont", "mlle martin", "mgr dupont",
            "dr dupont", "pr dupont", "me dupont", "st. louis", "ste. marie",
            "bd. de la gare", "bd de la gare", "rte nationale", "rte. forestière",
            "av. de la gare", "bât. b", "esc. b", "tél. ici", "et suiv.",
            "p. douze", "pp. douze", "art. trois", "fig. trois", "vol. trois",
            "chap. iv", "env. cent", "par ex.", "cf.", "etc.", "c.-à-d.",
            "lun. premier janv.", "févr.", "avr.", "juill.", "premier sept.",
            "sept. à oct.", "nov.", "déc.", "hab./km²",
        )
        for abbr, template in product(abbreviations, ("{}", "On lit {} ici.", "« {} » Puis on part.")):
            corpus.extend(template.format(value) for value in (abbr, abbr.capitalize(), abbr.upper()))
        corpus.extend([
            "", " ", "  Bonjour  monde.  ", "Les élèves voient un cœur et un nævus.",
            "axe y", "axe Y", "génération y.", "Y", "y", "W", "axe W", "L'W",
            "Louis XIV", "chapitre IV", "Ire et Ier", "VIIIème", "(Xes)",
            "GRAND TEST SNCF", "Test de l'API et de l'URL.",
            "Grand'mère", "grand'chose", "le grand'chêne", "l'grand'mère",
            "L’enfant d’aujourd’hui parle calmement.",
            "Avant... après", "Avant…. après", "(a--b)", "a - b", " - item", "a -",
            "km/h, m/s, kg et cm³", "x < y, a!=b et C >= D", "\ud800",
        ])
        whitespace = [chr(cp) for cp in range(sys.maxunicode + 1) if chr(cp).isspace()]
        for ws in whitespace:
            corpus.extend((ws, f"{ws}Allez{ws}-{ws}vous ?{ws}", f"axe{ws}y", f"rte{ws}nationale"))
        for cp in range(sys.maxunicode + 1):
            ch = chr(cp)
            if unicodedata.normalize("NFKC", ch) != ch or ch.isdecimal():
                corpus.append(f"Le texte {ch} continue.")
        rng = random.Random(7921)
        alphabet = "abcdefXYZIVW éçœæñς—-….,!?;'\"«»_+=€²µ\u0301\u202f\r\n"
        corpus.extend("".join(rng.choices(alphabet, k=rng.randrange(65))) for _ in range(1500))

        with _without_prose_fast_path():
            expected = [normalize_french_for_g2p(raw) for raw in corpus]
        for raw, reference in zip(corpus, expected):
            self.assertEqual(normalize_french_for_g2p(raw), reference, repr(raw))

    def test_ctc_differential(self):
        unknown = ("😀", "!")
        sp, punct, phone, stressed = (
            PAIR_TO_CTC_ID[(SYMBOL_TO_ID[sym], stress)]
            for sym, stress in ((SP, 0), ("!", 0), ("a", 0), ("a", 2))
        )
        exhaustive = [
            list(seq) for length in range(5)
            for seq in product((0, sp, punct, phone, stressed), repeat=length)
        ]
        spaces_and_repeats = [sp, sp, phone, phone, sp, 0, sp, phone, 0, phone, sp, sp]
        rng = random.Random(917)
        sequences = exhaustive + [
            [0] * 512, spaces_and_repeats, spaces_and_repeats * 12,
            [phone, punct, 0, sp, punct, phone], [-1], [phone, CTC_VOCAB_SIZE],
            [phone] * 100 + [0] * 100 + [phone] * 100 + [-1],
        ]
        for _ in range(350):
            tokens = rng.choices(range(CTC_VOCAB_SIZE), k=rng.randrange(90))
            sequences.append([frame for tok in tokens for frame in [tok] * rng.randint(1, 12)])

        def outcome(decode, frames):
            try:
                return decode(frames, unknown)
            except (NothingToPronounce, ValueError, TypeError, RuntimeError) as exc:
                return type(exc), str(exc)

        def check(frames):
            self.assertEqual(outcome(decode_ctc_greedy, frames), outcome(_decode_ctc_reference, frames))

        for seq in sequences:
            arr = np.asarray(seq, dtype=np.int32)
            tensor = torch.from_numpy(arr)
            for frames in (seq, arr, arr[::-1], tensor, tensor[::2]):
                check(frames)

        for shape in ((0, 2), (2, 0), (2, 2), (4, 1)):
            arr = np.full(shape, phone, dtype=np.int64)
            check(arr)
            check(torch.from_numpy(arr))
        for arr in (
            np.array([0., float(phone)]),
            np.array([0, phone], dtype=object),
            np.array([False, True, False], dtype=np.bool_),
            np.array(phone, dtype=np.int64),
        ):
            check(arr)

        # Exact threshold boundaries (0, 1, 95, 96, 97) + ndarray subclass + CTC_ID_TO_PAIR invariant
        class _ArrSub(np.ndarray):
            pass

        for n in (0, 1, 95, 96, 97):
            seq_n = [0 if i % 3 == 0 else phone for i in range(n)]
            arr_n = np.asarray(seq_n, dtype=np.int64)
            check(arr_n)
            check(arr_n.view(_ArrSub))
            check(torch.from_numpy(arr_n))

        self.assertIsNone(CTC_ID_TO_PAIR[0])
        self.assertEqual(len(CTC_ID_TO_PAIR), CTC_VOCAB_SIZE)
        for cid in range(1, CTC_VOCAB_SIZE):
            sym_id, st = CTC_ID_TO_PAIR[cid]
            sym = SYMBOLS[sym_id]
            self.assertIn(sym, PHONE_SET | {SP} | set(PUNCTUATION))
            if sym not in PHONE_SET:
                self.assertEqual(st, 0)

        devices = [
            dev for dev, available in (("cuda", torch.cuda.is_available()),
                                       ("mps", torch.backends.mps.is_available())) if available
        ]
        device_cases = ([], [0, 0], spaces_and_repeats, spaces_and_repeats * 12, [phone, -1])
        for dev, seq in product(devices, device_cases):
            tensor = torch.tensor(seq, dtype=torch.long, device=dev)
            check(tensor)
            check(tensor[:, None])

    @unittest.skipUnless(os.environ.get("TINY_VOCA_BENCH_G2P"), "set TINY_VOCA_BENCH_G2P=1 to run the benchmark")
    def test_cpu_frontend_throughput(self):
        corpus = [text for text in _french_fixture_texts() if 20 <= len(text) <= 160]
        rng = random.Random(293)
        batch = rng.choices(corpus, k=20_000)
        norm_by_text = {text: normalize_french_for_g2p(text) for text in corpus}
        expected_norms = [norm_by_text[raw] for raw in batch]
        frames_by_text = {}
        for raw, norm in norm_by_text.items():
            # Approximate three CTC frames per character with blank and label runs.
            phones = rng.sample(range(1, CTC_VOCAB_SIZE), 30)
            runs = [
                frame for i in range(len(norm) // 3 + 1)
                for frame in [0] * 5 + [phones[i % len(phones)]] * 4
            ]
            frames_by_text[raw] = torch.tensor(runs[:3 * len(norm)], dtype=torch.long)
        frames = [frames_by_text[text] for text in batch]

        def measure(run):
            start = perf_counter()
            result = run()
            return perf_counter() - start, result

        timings = {stage: ([], []) for stage in ("Micro-TN", "CTC decode", "Combined")}
        for repetition in range(3):
            for optimized in (False, True) if repetition % 2 == 0 else (True, False):
                def decode(pred):
                    if optimized:
                        return decode_ctc_greedy(pred)
                    return _decode_ctc_reference(pred.tolist(), ())

                norm_context = nullcontext() if optimized else _without_prose_fast_path()
                with norm_context:
                    tn, norms = measure(lambda: [normalize_french_for_g2p(raw) for raw in batch])
                    ctc, decoded = measure(lambda: [decode(pred) for pred in frames])
                self.assertEqual(norms, expected_norms)
                if optimized:
                    fast_decoded = decoded
                else:
                    reference_decoded = decoded
                for stage, elapsed in (("Micro-TN", tn), ("CTC decode", ctc), ("Combined", tn + ctc)):
                    timings[stage][int(optimized)].append(elapsed)
            self.assertEqual(fast_decoded, reference_decoded)
        for stage, (before, after) in timings.items():
            old, new = median(before), median(after)
            print(f"{stage}: {len(batch) / old:,.0f} -> {len(batch) / new:,.0f} sentences/sec ({old / new:.2f}x)")


class TestFrenchG2PValidation(unittest.TestCase):
    def _all_repo_texts(self) -> list[str]:
        bench = json.loads((ROOT / "tests/french_phoneme_benchmark.json").read_text(encoding="utf-8"))
        golden = json.loads((ROOT / "tests/french_golden_cases.json").read_text(encoding="utf-8"))["cases"]
        simple = json.loads((ROOT / "tests/french_simple_cases.json").read_text(encoding="utf-8"))["cases"]
        e02 = json.loads((ROOT / "tests/french_e02_prosody_sentences.json").read_text(encoding="utf-8"))
        return [c["text"] for c in bench + golden + simple + e02]

    def test_micro_tn_zero_digits_zero_unks_and_idempotent_across_434_cases(self):
        all_texts = self._all_repo_texts()
        self.assertGreaterEqual(len(all_texts), 430)

        for raw in all_texts:
            norm = normalize_french_for_g2p(raw)
            self.assertIsNone(re.search(r"\d", norm), f"Digits remained in {raw!r} -> {norm!r}")
            unks = [ch for ch in norm if ch not in CHAR_TO_ID]
            self.assertEqual(unks, [], f"Out-of-vocab chars {unks} in {raw!r} -> {norm!r}")
            self.assertEqual(normalize_french_for_g2p(norm), norm, f"Non-idempotent TN on {raw!r}")

    def test_micro_tn_edge_cases_grammar_and_false_positive_guards(self):
        self.assertEqual(
            normalize_french_for_g2p("1 s, 2 s, 1 ms, 1 m, 2 m, 0,5 L."),
            "une seconde, deux secondes, une milliseconde, un mètre, deux mètres, zéro virgule cinq litre.",
        )
        # Feminine numbers > 1 (21h30, 21 min, £1)
        self.assertEqual(normalize_french_for_g2p("21h30"), "vingt et une heures trente")
        self.assertEqual(normalize_french_for_g2p("21 min"), "vingt et une minutes")
        self.assertEqual(normalize_french_for_g2p("1h30min"), "une heure trente minutes")
        self.assertEqual(normalize_french_for_g2p("£1 et 50 £"), "une livre et cinquante livres")
        # Thousands, decimals, comma-1 guards
        self.assertEqual(normalize_french_for_g2p("1 000"), "mille")
        self.assertEqual(normalize_french_for_g2p("1 005"), "mille cinq")
        self.assertEqual(normalize_french_for_g2p("1.000"), "mille")
        self.assertEqual(normalize_french_for_g2p("1.500 €"), "mille cinq cents euros")
        self.assertEqual(normalize_french_for_g2p("$12.99"), "douze virgule quatre-vingt-dix-neuf dollars")
        self.assertEqual(normalize_french_for_g2p("0,1 € et 2,1x"), "zéro virgule un euro et deux virgule un fois")
        self.assertEqual(normalize_french_for_g2p("2.5 Go et 500 us"), "deux virgule cinq gigaoctets et cinq cents microsecondes")
        self.assertEqual(normalize_french_for_g2p("Nous avons installé 3 micros."), "Nous avons installé trois micros.")
        self.assertEqual(normalize_french_for_g2p("1 µs, 500 µs, 10 µg, 2 µm"), "une microseconde, cinq cents microsecondes, dix microgrammes, deux micromètres")
        self.assertEqual(normalize_french_for_g2p("Il roulait à 120km/h et 10m/s."), "Il roulait à cent vingt kilomètres par heure et dix mètres par seconde.")
        self.assertEqual(normalize_french_for_g2p("5 M EUROS"), "cinq M EUROS")
        # Inline compound prices/heights, glued digits, hyphenated ranges, year spans
        self.assertEqual(normalize_french_for_g2p("5€50 et 1m80"), "cinq euros cinquante et un mètre quatre-vingts")
        self.assertEqual(normalize_french_for_g2p("MP3, 5G, 4x4"), "MP trois, cinq G, quatre fois quatre")
        self.assertEqual(normalize_french_for_g2p("20-3, 60-10, 2020-2024"), "vingt trois, soixante dix, deux mille vingt deux mille vingt-quatre")
        self.assertEqual(normalize_french_for_g2p("En 2011/12 et 2013/2014."), "En deux mille onze douze et deux mille treize deux mille quatorze.")
        # Standalone Y preserved at sentence start; contextual Y expanded
        self.assertEqual(normalize_french_for_g2p("Y a-t-il un médecin ? Y compris toi."), "Y a-t-il un médecin ? Y compris toi.")
        self.assertEqual(normalize_french_for_g2p("L'axe Y"), "L'axe i grec")
        # Pre-NFKC fixes: nº, ´, mixed fractions, powers, cm³
        self.assertEqual(normalize_french_for_g2p("nº 5 et l´ami"), "numéro cinq et l'ami")
        self.assertEqual(normalize_french_for_g2p("1½ litre, 10², 1 cm³, cm³"), "un et demi litre, dix au carré, un centimètre cube, centimètres cubes")
        # Phones & leading zeros & grouped ordinals
        self.assertIn("zéro un, vingt-trois", normalize_french_for_g2p("Appelez le 01-23-45-67-89."))
        self.assertIn("zéro six, douze, trente-quatre", normalize_french_for_g2p("0612345678"))
        self.assertEqual(normalize_french_for_g2p("007"), "zéro zéro sept")
        self.assertEqual(normalize_french_for_g2p("1 000e et 2 500e"), "millième et deux mille cinq centième")
        self.assertIn("plusse trente-trois, six", normalize_french_for_g2p("Appelez le +33 6 12 34 56 78."))
        # Identifier guard vs real electrical units
        self.assertEqual(normalize_french_for_g2p("Bâtiment 2 A, salle 3 V."), "Bâtiment deux A, salle trois V.")
        self.assertEqual(normalize_french_for_g2p("12 V, 2,5 A, 30 W."), "douze volts, deux virgule cinq ampères, trente watts.")
        # Non-French diacritics & non-NFD Latin letters fold cleanly without <unk> (French é preserved!)
        self.assertEqual(normalize_french_for_g2p("José, María, São Paulo, El Niño."), "José, Maria, Sao Paulo, El Nino.")
        self.assertEqual(normalize_french_for_g2p("Søren, Łódź, Straße, İstanbul."), "Soren, Lodz, Strasse, Istanbul.")
        self.assertEqual(normalize_french_for_g2p("3 × 4 = 12 § 5."), "trois fois quatre égale douze paragraphe cinq.")
        # Typography invariance
        pairs = [
            ("Bonjour ! Ça va ?", "Bonjour\u00a0!\u202fÇa va\u2009?"),
            ("« Bonjour ! »", "«\u00a0Bonjour\u00a0!\u00a0»"),
            ("« Bonjour ! »", "“Bonjour !”"),
            ("1er mai, 2e étage.", "1ᵉʳ mai, 2ᵉ étage."),
            ("1/2 litre, 1/4 d'heure, 3/4 du temps.", "½ litre, ¼ d'heure, ¾ du temps."),
            ("-5 °C", "−5 °C"),
        ]
        for a, b in pairs:
            self.assertEqual(normalize_french_for_g2p(a), normalize_french_for_g2p(b))

    def test_python_vs_js_micro_tn_and_splitting_parity_on_all_cases_and_fuzz(self):
        if shutil.which("node") is None:
            self.skipTest("node is not installed")
        all_cases = self._all_repo_texts() + EDGE_FUZZ_CASES
        py_norms = [normalize_french_for_g2p(t) for t in all_cases]
        py_structs = [prepare_french_structure_for_g2p(t) for t in all_cases]

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            (td / "package.json").write_text('{"type":"module"}', encoding="utf-8")
            shutil.copy2(ROOT / "js/kernels.js", td / "kernels.js")
            shutil.copy2(ROOT / "js/simd.js", td / "simd.js")
            shutil.copy2(ROOT / "js/tiny-voca.js", td / "tiny-voca.js")
            shutil.copy2(ROOT / "js/g2p_fr.js", td / "g2p_fr.js")
            (td / "cases.json").write_text(json.dumps(all_cases, ensure_ascii=False), encoding="utf-8")

            js_script = """
import { readFileSync } from "node:fs";
import { normalizeFrenchForG2P, prepareFrenchStructure, sentencesFr, finishedFr } from "./g2p_fr.js";
const cases = JSON.parse(readFileSync("cases.json", "utf8"));
console.log(JSON.stringify({
  norms: cases.map(normalizeFrenchForG2P),
  structs: cases.map(prepareFrenchStructure),
  split_a: sentencesFr(finishedFr(prepareFrenchStructure("Il y a. Ensuite il part."))),
  split_guillemet: finishedFr(prepareFrenchStructure("Oui… enfin, je crois : « On verra ! »")),
  split_bullets: sentencesFr(finishedFr(prepareFrenchStructure("Ingrédients :\\n- 3 œufs\\n- 100 g de sucre\\n- 1 pincée de sel"))),
  split_dialogue: sentencesFr(finishedFr(prepareFrenchStructure("— Tu viens demain ? — Non, j'ai rendez-vous ! « Dommage… une prochaine fois ? »"))),
}));
"""
            res = subprocess.run(["node", "--input-type=module", "-e", js_script], cwd=td, capture_output=True, text=True, check=True)
            out = json.loads(res.stdout)

        diffs = [
            (all_cases[i], py_norms[i], out["norms"][i])
            for i in range(len(all_cases))
            if py_norms[i] != out["norms"][i]
        ]
        self.assertEqual(diffs, [], f"Python vs JS Micro-TN diffs ({len(diffs)}): {diffs[:5]}")

        struct_diffs = [
            (all_cases[i], py_structs[i], out["structs"][i])
            for i in range(len(all_cases))
            if py_structs[i] != out["structs"][i]
        ]
        self.assertEqual(struct_diffs, [], f"Python vs JS structure diffs ({len(struct_diffs)}): {struct_diffs[:5]}")

        # Check tricky JS sentence-splitting invariants
        self.assertEqual(len(out["split_a"]), 2)
        self.assertFalse(out["split_guillemet"].endswith("»."))
        self.assertEqual(len(out["split_bullets"]), 3)
        self.assertEqual(len(out["split_dialogue"]), 3)

        # Idempotence on all fuzz cases too
        for raw, norm in zip(EDGE_FUZZ_CASES, py_norms[len(self._all_repo_texts()) :]):
            self.assertEqual(normalize_french_for_g2p(norm), norm, f"Non-idempotent fuzz case: {raw!r} -> {norm!r}")
            self.assertIsNone(re.search(r"\d", norm), f"Digits remained in fuzz case: {raw!r} -> {norm!r}")

    def test_lossless_ctc_bijection_and_tokenize_topology_invariants(self):
        self.assertEqual(CTC_VOCAB_SIZE, 125)
        syms = [BOS, "j", "ɛ", "ʁ", ",", "s", "a", SP, "w", "i", "!", EOS]
        ids = [SYMBOL_TO_ID[s] for s in syms]
        stress = [0, 1, 0, 0, 0, 0, 2, 0, 2, 1, 0, 0]
        targets = encode_ctc_targets(ids, stress)
        noisy = [0, targets[0], targets[0], 0, *targets[1:], 0]
        decoded = decode_ctc_greedy(noisy)
        self.assertEqual(list(decoded.ids), ids)
        self.assertEqual(list(decoded.stress), stress)

        with self.assertRaises(ValueError):
            encode_ctc_targets([SYMBOL_TO_ID[BOS], SYMBOL_TO_ID[UNK], SYMBOL_TO_ID[EOS]], [0, 0, 0])
        with self.assertRaises(ValueError):
            encode_ctc_targets([SYMBOL_TO_ID[BOS], SYMBOL_TO_ID[","], SYMBOL_TO_ID[EOS]], [0, 1, 0])

        sp_ctc = PAIR_TO_CTC_ID[(SYMBOL_TO_ID[SP], 0)]
        excl_ctc = PAIR_TO_CTC_ID[(SYMBOL_TO_ID["!"], 0)]
        b_ctc = PAIR_TO_CTC_ID[(SYMBOL_TO_ID["b"], 0)]
        o_ctc = PAIR_TO_CTC_ID[(SYMBOL_TO_ID["o"], 1)]
        cleaned = decode_ctc_greedy([sp_ctc, 0, b_ctc, o_ctc, sp_ctc, excl_ctc, 0, excl_ctc, sp_ctc])
        self.assertEqual(cleaned.symbols, (BOS, "b", "o", "!", EOS))

        with self.assertRaises(NothingToPronounce):
            decode_ctc_greedy([0, excl_ctc, 0])

    def test_batch_padding_invariance_error_contract_and_onnx_fp32_int8(self):
        torch.manual_seed(7)
        g2p = FrenchG2P(G2PConfig(dropout=0.0)).eval()

        for empty in ("", "   "):
            with self.assertRaises(ValueError):
                g2p.predict(empty)
        for unpronounceable in ("...", "« ... »", "— — —", ":)", "😀 !", "こんにちは.", "你好"):
            with self.assertRaises(NothingToPronounce):
                g2p.predict(unpronounceable)

        s1 = encode_chars("Bonjour !")
        s2 = encode_chars("Une phrase nettement plus longue pour vérifier le masquage d'attention et ConvNeXt.")
        batch = torch.full((2, len(s2)), 19, dtype=torch.long)
        batch[0, : len(s1)] = torch.tensor(s1)
        batch[1, : len(s2)] = torch.tensor(s2)
        lens = torch.tensor([len(s1), len(s2)], dtype=torch.long)
        with torch.inference_mode():
            b_logits, b_lens = g2p(batch, lens)
            s1_logits, _ = g2p(torch.tensor([s1]), None)
        self.assertEqual(int(b_lens[0]), 3 * len(s1))
        self.assertLess(float((b_logits[0, : 3 * len(s1)] - s1_logits[0]).abs().max()), 1e-5)

        # ONNX FP32 + INT8 export with dynamic sequence lengths
        try:
            import onnxruntime as ort
        except ImportError:
            return
        with tempfile.TemporaryDirectory() as tmp:
            fp32_p = Path(tmp) / "g2p_fp32.onnx"
            int8_p = Path(tmp) / "g2p_int8.onnx"
            sizes = export_g2p_onnx(g2p, fp32_p, quantize_int8_path=int8_p)
            self.assertGreater(sizes["fp32_bytes"], 1_000_000)
            self.assertLess(sizes["int8_bytes"], sizes["fp32_bytes"])
            sess32 = ort.InferenceSession(str(fp32_p), providers=["CPUExecutionProvider"])
            sess8 = ort.InferenceSession(str(int8_p), providers=["CPUExecutionProvider"])
            for text in ("A", "Bonjour !", "Une phrase beaucoup plus longue pour vérifier les axes dynamiques."):
                ids = np.array([encode_chars(text)], dtype=np.int64)
                ort_out = sess32.run(None, {"char_ids": ids})[0]
                with torch.inference_mode():
                    pt_out = g2p(torch.from_numpy(ids))[0].argmax(-1).numpy()
                self.assertTrue(np.array_equal(ort_out, pt_out))
                int8_out = sess8.run(None, {"char_ids": ids})[0]
                self.assertEqual(int8_out.shape, pt_out.shape)

    def test_teacher_disambiguation_post_fixes_and_train_helpers(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import train_g2p_fr as tr

        # 1. Explicit -gent -> -geant map (never "négligant" with hard /g/!) and verb forms
        self.assertEqual(tr._ENT_ADJ_MAP["négligent"], "négligeant")
        self.assertEqual(tr._ENT_VERB_MAP["président"], "préside")
        self.assertEqual(tr._ENT_VERB_MAP["équivalent"], "équivale")
        self.assertEqual(tr._ENT_VERB_MAP["violent"], "viole")
        self.assertIn("DPO", tr._TEACHER_ACRONYMS)
        self.assertIn("RH", tr._TEACHER_ACRONYMS)

        # 2. rose(s), quatre-vingt(s), et cetera & audited Lexique383+ipa-dict eSpeak fixes
        self.assertEqual(tr._prepare_teacher_pre_spacy("Des roses rouges et une rose."), "Des rôses rouges et une rôse.")
        self.assertEqual(tr._prepare_teacher_pre_spacy("quatre-vingts et mille sept cent quatre-vingt-neuf"), "80 et mille sept cent 89")
        self.assertEqual(tr._prepare_teacher_pre_spacy("Voir p. douze, et cetera."), "Voir p. douze, etc.")
        self.assertEqual(
            tr._prepare_teacher_pre_spacy("Respect, aspect laid, porc, porc-épic, sourcils et barman."),
            "Respè, aspè lai, por, porc-épic, sourci et barmane.",
        )

        # 3. Mock spaCy Doc (including mis-tagged POS cases!) to verify syntactic + POS disambiguation
        def _mock_doc(spec: list[tuple[str, str, bool, str]], split_at: int | None = None):
            toks = []
            for idx, (text, pos, is_punct, ws) in enumerate(spec):
                toks.append(types.SimpleNamespace(text=text, pos_=pos, is_punct=is_punct, is_space=False, i=idx, whitespace_=ws))
            sents = [toks[:split_at], toks[split_at:]] if split_at is not None else [toks]
            return types.SimpleNamespace(sents=sents)

        d_plus_pos = _mock_doc([("J'", "PRON", False, ""), ("en", "PRON", False, " "), ("veux", "VERB", False, " "), ("plus", "ADV", False, ""), (".", "PUNCT", True, "")])
        self.assertEqual(tr.apply_spacy_disambiguation(d_plus_pos), "J'en veux plusse.")

        # Even if spaCy wrongly splits "qui plus est" across sentences, "plus" followed by "est" stays "plus"
        d_qui_plus_est = _mock_doc([("qui", "PRON", False, " "), ("plus", "ADV", False, " "), ("est", "AUX", False, "")], split_at=2)
        self.assertEqual(tr.apply_spacy_disambiguation(d_qui_plus_est), "qui plus est")

        d_plus_neg = _mock_doc([("Moi", "PRON", False, " "), ("non", "ADV", False, " "), ("plus", "ADV", False, ""), (".", "PUNCT", True, "")])
        self.assertEqual(tr.apply_spacy_disambiguation(d_plus_neg), "Moi non plus.")

        d_plus_ne = _mock_doc([("Je", "PRON", False, " "), ("n'", "ADV", False, ""), ("en", "PRON", False, " "), ("veux", "VERB", False, " "), ("plus", "ADV", False, ""), (".", "PUNCT", True, "")])
        self.assertEqual(tr.apply_spacy_disambiguation(d_plus_ne), "Je n'en veux plus.")

        # Even when spaCy mis-tags "négligent" as VERB after "un homme", singular-det syntax forces ADJ
        d_negl = _mock_doc([("Un", "DET", False, " "), ("homme", "NOUN", False, " "), ("négligent", "VERB", False, ""), (".", "PUNCT", True, "")])
        self.assertEqual(tr.apply_spacy_disambiguation(d_negl), "Un homme négligeant.")

        # Even when spaCy mis-tags "président" as NOUN after "ils", plural-pronoun syntax forces VERB
        d_pres_v = _mock_doc([("Ils", "PRON", False, " "), ("président", "NOUN", False, " "), ("la", "DET", False, " "), ("séance", "NOUN", False, "")])
        self.assertEqual(tr.apply_spacy_disambiguation(d_pres_v), "Ils préside la séance")

        # Even when spaCy mis-tags "but" as NOUN after "il", subject-pronoun syntax forces VERB
        d_but_v = _mock_doc([("Il", "PRON", False, " "), ("but", "NOUN", False, " "), ("de", "ADP", False, " "), ("l'", "DET", False, ""), ("eau", "NOUN", False, ""), (".", "PUNCT", True, "")])
        self.assertEqual(tr.apply_spacy_disambiguation(d_but_v), "Il bu de l'eau.")

        # Even when spaCy mis-tags the second "couvent" as NOUN, repeated "du couvent couvent" forces VERB
        d_couvent = _mock_doc([("les", "DET", False, " "), ("poules", "NOUN", False, " "), ("du", "ADP", False, " "), ("couvent", "NOUN", False, " "), ("couvent", "NOUN", False, "")])
        self.assertEqual(tr.apply_spacy_disambiguation(d_couvent), "les poules du couvant couve")

        # 4. jeune(s) post-fix works for both standalone AND liaison [ʒ, ø, n, z] before vowel!
        syms = [BOS, "i", SP, "a", SP, "ʒ", "ø", "n", EOS]
        st = [0, 0, 0, 1, 0, 0, 1, 0, 0]
        fixed_s, fixed_st = tr._post_fix_teacher_phonemes("IA jeune", list(syms), list(st))
        self.assertEqual(fixed_s, [BOS, "i", SP, "a", SP, "ʒ", "œ", "n", EOS])
        self.assertEqual(fixed_st, st)

        syms_liaison = [BOS, "s", "e", SP, "ʒ", "ø", "n", "z", SP, "a", "ʁ", "t", "i", "s", "t", EOS]
        fixed_liaison, _ = tr._post_fix_teacher_phonemes("ces jeunes artistes", list(syms_liaison), [0] * len(syms_liaison))
        self.assertEqual(fixed_liaison[4:8], ["ʒ", "œ", "n", "z"])

        # When both jeune and jeûne appear, only jeune(s) is patched
        syms_both = [BOS, "ʒ", "ø", "n", "z", SP, "ʒ", "ø", "n", EOS]
        fixed_both, _ = tr._post_fix_teacher_phonemes("jeunes jeûne", list(syms_both), [0] * len(syms_both))
        self.assertEqual(fixed_both, [BOS, "ʒ", "œ", "n", "z", SP, "ʒ", "ø", "n", EOS])

        # 4b. Audited teacher phoneme fixes: compagnie, gn -> ɲ (never breaking panier/manière!), bs/bt, bungalow, souhait
        comp_s, _ = tr._post_fix_teacher_phonemes("compagnie", [BOS, "k", "ɔ̃", "p", "a", "n", "i", EOS], [0] * 8)
        self.assertEqual(comp_s, [BOS, "k", "ɔ̃", "p", "a", "ɲ", "i", EOS])
        gn_s, _ = tr._post_fix_teacher_phonemes("montagnes panier", [BOS, "m", "ɔ̃", "t", "a", "n", "j", SP, "p", "a", "n", "j", "e", EOS], [0] * 14)
        self.assertEqual(gn_s, [BOS, "m", "ɔ̃", "t", "a", "ɲ", SP, "p", "a", "n", "j", "e", EOS])
        obs_s, _ = tr._post_fix_teacher_phonemes("obscur obtenir", [BOS, "ɔ", "b", "s", "k", "y", "ʁ", SP, "ɔ", "b", "t", "n", "i", "ʁ", EOS], [0] * 15)
        self.assertEqual(obs_s, [BOS, "ɔ", "p", "s", "k", "y", "ʁ", SP, "ɔ", "p", "t", "n", "i", "ʁ", EOS])
        bung_s, _ = tr._post_fix_teacher_phonemes("bungalow", [BOS, "b", "œ", "ŋ", "ɡ", "a", "l", "o", EOS], [0] * 9)
        self.assertEqual(bung_s, [BOS, "b", "œ̃", "ɡ", "a", "l", "o", EOS])
        souh_s, _ = tr._post_fix_teacher_phonemes("souhaite", [BOS, "s", "u", "ɛ", "t", EOS], [0] * 6)
        self.assertEqual(souh_s, [BOS, "s", "w", "ɛ", "t", EOS])

        # 5. Canonical anti-leakage blocks E01, golden, simple & punctuation variants ("Allons-y !" vs "allons-y")
        p_texts, p_hashes = tr._load_protected_exclusions()
        self.assertTrue(tr._is_protected("un bon vin blanc", "un bon vin blanc", p_texts, p_hashes))
        self.assertTrue(tr._is_protected("Allons-y !", "Allons-y !", p_texts, p_hashes))
        self.assertTrue(tr._is_protected("Oui.", "Oui.", p_texts, p_hashes))
        self.assertFalse(tr._is_protected("Ceci est une phrase totalement neuve pour test.", "Ceci est une phrase totalement neuve pour test.", p_texts, p_hashes))

        # 6. Synthetic corpus generator produces unique, leak-free, zero-4-gram-overlap sentences
        import build_g2p_corpus_fr as bc
        import random as _random
        syn = bc._synthetic_sentences(_random.Random(123), 3000)
        self.assertGreaterEqual(len(syn), 3000)
        self.assertEqual(len({bc._canonical_key(s) for s in syn}), len(syn))
        prot_c, prot_4 = bc._load_protected_guards()
        for s in syn:
            self.assertFalse(bc._is_contaminated(s, prot_c, prot_4), f"Contaminated synthetic line: {s!r}")
        self.assertEqual(bc._clean_corpus_lines(ROOT / "tests/french_phoneme_benchmark.json", 0, _random.Random(0)), [])

        # 6. Compact G2PDataset + LengthBucketBatchSampler + evaluate_val metrics
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tiny.jsonl"
            t1 = encode_ctc_targets([SYMBOL_TO_ID[s] for s in [BOS, "b", "ɔ̃", "ʒ", "u", "ʁ", "!", EOS]], [0, 0, 0, 0, 1, 0, 0, 0])
            p.write_text(json.dumps({"text": "Bonjour !", "targets": t1}) + "\n", encoding="utf-8")
            ds = tr.G2PDataset(p, lowercase_prob=0.0)
            self.assertEqual(len(ds), 1)
            sampler = tr.LengthBucketBatchSampler(ds.lengths, batch_size=2)
            self.assertEqual(list(sampler), [[0]])
            g2p = FrenchG2P(G2PConfig(dropout=0.0)).eval()
            val_res = tr.evaluate_val(g2p, ds)
            for key in ("loss", "per", "ter", "stress_acc", "vowel_stress_acc", "sp_f1", "punct_exact", "exact_full"):
                self.assertIn(key, val_res)

    def test_model_budget_q8_alignment_merged_gguf_and_worker_in_node(self):
        torch.manual_seed(0)
        g2p = FrenchG2P(G2PConfig(dropout=0.0))
        n_params = sum(p.numel() for p in g2p.parameters())
        self.assertLess(n_params, 950_000)
        for name, param in g2p.named_parameters():
            if param.ndim == 2 and ".blocks." in name:
                self.assertEqual(param.shape[-1] % 32, 0, name)

        # Overfit 1 phrase so predictions are real French phonemes
        opt = torch.optim.AdamW(g2p.parameters(), lr=1e-3)
        raw_phrase = "Le 1er mai !"
        norm = normalize_french_for_g2p(raw_phrase)
        syms = [BOS, "l", "ə", SP, "p", "ʁ", "ə", "m", "j", "e", SP, "m", "ɛ", "!", EOS]
        ids = [SYMBOL_TO_ID[s] for s in syms]
        stress = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0]
        c_t = torch.tensor([encode_chars(norm)], dtype=torch.long)
        c_l = torch.tensor([c_t.shape[1]], dtype=torch.long)
        y_t = torch.tensor(encode_ctc_targets(ids, stress), dtype=torch.long)
        y_l = torch.tensor([len(y_t)], dtype=torch.long)
        for _ in range(90):
            opt.zero_grad()
            g2p.loss(c_t, c_l, y_t, y_l).backward()
            opt.step()

        g2p.eval()
        pred = g2p.predict(raw_phrase)
        self.assertEqual(list(pred.ids), ids)
        self.assertEqual(list(pred.stress), stress)
        self.assertEqual(g2p.phonemize(raw_phrase).ids, pred.ids)

        # Check unknown char reporting on emoji mixed with French
        pred_emoji = g2p.predict("Le 1er mai 😀 !")
        self.assertEqual(pred_emoji.unknown, ("😀",))

        # End-to-end V2-F synthesis in PyTorch
        v2f_cfg = Config.from_dict(json.loads((ROOT / "configs/v2f_fr5v.json").read_text(encoding="utf-8")))
        tts = TinyVoca(v2f_cfg).eval()
        wave_pt, lens_pt, _ = tts.synthesize(
            torch.tensor([pred.ids]), torch.tensor([pred.stress]),
            torch.tensor([len(pred.ids)]), torch.tensor([1]), seed=0,
        )
        self.assertTrue(torch.isfinite(wave_pt).all())

        sys.path.insert(0, str(ROOT / "scripts"))
        sys.path.insert(0, str(ROOT / "tests"))
        from export_g2p_gguf import export_g2p_gguf
        from test_js_tier2 import write_gguf

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Verify load_g2p_checkpoint roundtrip
            ckpt_p = tmp_dir / "g2p.pt"
            torch.save({"config": g2p.config.to_dict(), "state_dict": g2p.state_dict()}, ckpt_p)
            reloaded = load_g2p_checkpoint(ckpt_p)
            self.assertEqual(reloaded.predict(raw_phrase).ids, pred.ids)

            # Verify export_g2p_gguf refuses incompatible acoustic vocab merge
            bad_gguf = tmp_dir / "bad_vocab.gguf"
            bad_cfg_json = json.dumps({"model": v2f_cfg.to_dict(), "vocab": {"<pad>": 0, "<bos>": 1, "<eos>": 2}}).encode("utf-8")
            write_gguf(tts, bad_gguf, extra_files={"config.json": bad_cfg_json})
            with self.assertRaisesRegex(ValueError, "refusing GGUF merge"):
                export_g2p_gguf(g2p, tmp_dir / "bad_out.gguf", quantize_q8=True, merge_gguf=bad_gguf)

            if shutil.which("node") is None:
                self.skipTest("node is not installed")

            base_gguf = tmp_dir / "v2f_base.gguf"
            merged_gguf = tmp_dir / "v2f_merged_q8.gguf"
            write_gguf(tts, base_gguf)
            export_g2p_gguf(g2p, merged_gguf, quantize_q8=True, merge_gguf=base_gguf, checkpoint_sha256="deadbeef")

            (tmp_dir / "package.json").write_text('{"type":"module"}', encoding="utf-8")
            shutil.copy2(ROOT / "js/kernels.js", tmp_dir / "kernels.js")
            shutil.copy2(ROOT / "js/simd.js", tmp_dir / "simd.js")
            shutil.copy2(ROOT / "js/tiny-voca-simd.wasm", tmp_dir / "tiny-voca-simd.wasm")
            shutil.copy2(ROOT / "js/tiny-voca.js", tmp_dir / "tiny-voca.js")
            shutil.copy2(ROOT / "js/g2p_fr.js", tmp_dir / "g2p_fr.js")
            shutil.copy2(ROOT / "js/worker_fr.js", tmp_dir / "worker_fr.js")

            script = f"""
import {{ readFileSync }} from "node:fs";
import {{ readGGUF, TinyVoca }} from "./tiny-voca.js";
import {{ FrenchG2P, NothingToPronounce, normalizeFrenchForG2P }} from "./g2p_fr.js";

const buf = readFileSync({json.dumps(str(merged_gguf))});
const parsed = readGGUF(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
const g2p = new FrenchG2P(parsed);
const tts = new TinyVoca(parsed);

const norm = normalizeFrenchForG2P({json.dumps(raw_phrase)});
const ph = g2p.phonemize({json.dumps(raw_phrase)});
const synth = tts.synthesize(ph.ids, ph.stress, {{ voice: "M1" }});

// Emoji code-point encoding length matches Python (1 code point, not 2 UTF-16 units)
const emojiEncoded = g2p.encodeChars("Bonjour 😀 !");

let caughtUnpronounceable = false;
try {{ g2p.phonemize("😀 ... こんにちは !"); }} catch (e) {{ caughtUnpronounceable = e instanceof NothingToPronounce; }}

// Exercise worker_fr.js load + speak (including speak queued while load is in flight!)
const posted = [];
globalThis.postMessage = (msg) => posted.push(msg);
globalThis.fetch = async () => ({{ ok: true, status: 200, headers: new Headers(), arrayBuffer: async () => buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength) }});
await import("./worker_fr.js");
const pLoad = globalThis.onmessage({{ data: {{ type: "load", url: "mock.gguf" }} }});
const pSpeak = globalThis.onmessage({{ data: {{ type: "speak", id: 1, text: {json.dumps(raw_phrase)}, voice: 1, speed: 1.0 }} }});
await Promise.all([pLoad, pSpeak]);
await globalThis.onmessage({{ data: {{ type: "speak", id: 2, text: "😀 ...", voice: 1, speed: 1.0 }} }});

const readyMsg = posted.find((m) => m.type === "ready");
const doneMsg = posted.find((m) => m.type === "done" && m.id === 1);
const errMsg = posted.find((m) => m.type === "error" && m.id === 2);

console.log(JSON.stringify({{
  norm,
  ids: ph.ids,
  stress: ph.stress,
  samples: synth.audio.length,
  finite: synth.audio.every(Number.isFinite),
  caughtUnpronounceable,
  emojiLen: emojiEncoded.length,
  metaTnVer: parsed.meta["g2p.micro_tn_version"],
  metaFeVer: parsed.meta["g2p.frontend_version"],
  readyVoices: readyMsg ? readyMsg.voices : null,
  readyRate: readyMsg ? readyMsg.sampleRate : null,
  doneSamples: doneMsg ? doneMsg.audio.length : 0,
  errPlain: errMsg ? errMsg.plain : false,
}}));
"""
            res = subprocess.run(["node", "--input-type=module", "-e", script], cwd=tmp_dir, capture_output=True, text=True, check=True)
            out = json.loads(res.stdout.strip())
            self.assertEqual(out["norm"], norm)
            self.assertEqual(out["ids"], ids)
            self.assertEqual(out["stress"], stress)
            self.assertEqual(out["samples"], int(lens_pt[0]))
            self.assertTrue(out["finite"])
            self.assertTrue(out["caughtUnpronounceable"])
            self.assertEqual(out["emojiLen"], len("Bonjour 😀 !"))
            self.assertEqual(out["metaTnVer"], MICRO_TN_VERSION)
            self.assertEqual(out["metaFeVer"], 4)
            self.assertEqual(out["readyVoices"], ["F1", "M1", "GF2", "NM", "SW"])
            self.assertEqual(out["readyRate"], 24000)
            self.assertEqual(out["doneSamples"], int(lens_pt[0]))
            self.assertTrue(out["errPlain"])

    def test_neural_frontend_integration_pt_and_onnx_without_espeak(self):
        from unittest.mock import patch
        from tiny_voca import infer, text as tv_text

        fp_before = tv_text.frontend_fingerprint()
        rules_before = tv_text.frontend_rules_fingerprint()

        torch.manual_seed(11)
        g2p = FrenchG2P(G2PConfig(dropout=0.0))
        opt = torch.optim.AdamW(g2p.parameters(), lr=1e-3)
        raw_phrase = "Bonjour !"
        norm = normalize_french_for_g2p(raw_phrase)
        syms = [BOS, "b", "ɔ̃", "ʒ", "u", "ʁ", "!", EOS]
        ids = [SYMBOL_TO_ID[s] for s in syms]
        stress = [0, 0, 0, 0, 1, 0, 0, 0]
        c_t = torch.tensor([encode_chars(norm)], dtype=torch.long)
        c_l = torch.tensor([c_t.shape[1]], dtype=torch.long)
        y_t = torch.tensor(encode_ctc_targets(ids, stress), dtype=torch.long)
        y_l = torch.tensor([len(y_t)], dtype=torch.long)
        for _ in range(80):
            opt.zero_grad()
            g2p.loss(c_t, c_l, y_t, y_l).backward()
            opt.step()
        g2p.eval()

        v2f_cfg = Config.from_dict(json.loads((ROOT / "configs/v2f_fr5v.json").read_text(encoding="utf-8")))
        tts = TinyVoca(v2f_cfg).eval()

        def _forbid_espeak(*_args, **_kwargs):
            raise AssertionError("eSpeak NG must never be called when neural frontend is active")

        prev_frontend = tv_text.frontend()
        tv_text.set_frontend("espeak")
        fp_before = tv_text.frontend_fingerprint()
        rules_espeak = tv_text.frontend_rules_fingerprint()

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            pt_path = td / "g2p.pt"
            onnx_path = td / "g2p.onnx"
            torch.save({"config": g2p.config.to_dict(), "state_dict": g2p.state_dict(), "g2p_id": "test_g2p_v1"}, pt_path)
            export_g2p_onnx(g2p, onnx_path)

            try:
                with patch.object(tv_text, "espeak_executable", _forbid_espeak), patch.object(tv_text, "_load_libespeak", _forbid_espeak):
                    for model_path in (pt_path, onnx_path):
                        tv_text.set_neural_g2p(model_path)
                        self.assertEqual(tv_text.frontend(), "neural")
                        self.assertEqual(tv_text.frontend_fingerprint(), fp_before)
                        self.assertNotEqual(tv_text.frontend_rules_fingerprint(), rules_espeak)
                        self.assertEqual(tv_text.frontend_runtime()["frontend"], "neural")
                        ph = tv_text.phonemize(raw_phrase)
                        self.assertEqual(list(ph.ids), ids)
                        self.assertEqual(list(ph.stress), stress)
                        wave, spoken = infer.speak_text(tts, raw_phrase, "F1", seed=0)
                        self.assertGreater(wave.numel(), 0)
                        self.assertTrue(torch.isfinite(wave).all())
                        self.assertEqual(len(spoken), 1)
                        self.assertEqual(list(spoken[0].ids), ids)
            finally:
                tv_text.reset_neural_g2p()
                tv_text.set_frontend(prev_frontend)

    def test_default_neural_lazy_download_sha_lock_match_and_export_metadata(self):
        import concurrent.futures
        import hashlib
        import os
        from unittest.mock import patch
        import tiny_voca.export as tv_export
        import tiny_voca.g2p_fr as g2p_mod
        import tiny_voca.infer as infer
        import tiny_voca.text as tv_text
        from tiny_voca.model import TinyVoca
        from tiny_voca.train import export_model
        from helpers import small_config

        prev_frontend = tv_text.frontend()
        torch.manual_seed(11)
        g2p = FrenchG2P(G2PConfig(channels=32, heads=2, feedforward=64, blocks=("convnext:1", "attn"), upsample=3)).eval()

        try:
            with tempfile.TemporaryDirectory() as tmp:
                td = Path(tmp)
                ckpt_path = td / "default_g2p.pt"
                torch.save({"config": g2p.config.to_dict(), "state_dict": g2p.state_dict()}, ckpt_path)
                good_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

                # 1. Lazy download via mocked hf_hub_download, SHA-256 check, and thread-safe single load.
                tv_text.reset_neural_g2p()
                tv_text.set_frontend("neural")
                calls = []

                def fake_download(repo_id, filename, revision):
                    calls.append((repo_id, filename, revision))
                    return str(ckpt_path)

                with patch.dict("os.environ", {}, clear=False), \
                     patch("huggingface_hub.hf_hub_download", side_effect=fake_download), \
                     patch.object(g2p_mod, "DEFAULT_G2P_SHA256", good_sha):
                    os.environ.pop(tv_text.G2P_PATH_VARIABLE, None)
                    with concurrent.futures.ThreadPoolExecutor(8) as pool:
                        futs = [pool.submit(tv_text._get_neural_g2p) for _ in range(8)]
                        loaded = [f.result() for f in futs]
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(calls[0], (g2p_mod.DEFAULT_G2P_REPO, g2p_mod.DEFAULT_G2P_FILENAME, g2p_mod.DEFAULT_G2P_REVISION))
                    self.assertTrue(all(m is loaded[0] for m in loaded))

                # 2. SHA-256 mismatch is rejected explicitly.
                tv_text.reset_neural_g2p()
                with patch("huggingface_hub.hf_hub_download", return_value=str(ckpt_path)), \
                     patch.object(g2p_mod, "DEFAULT_G2P_SHA256", "0" * 64):
                    with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                        g2p_mod.default_g2p_path()

                # 3. Offline download failure raises clear error without falling back to eSpeak.
                tv_text.reset_neural_g2p()
                with patch("huggingface_hub.hf_hub_download", side_effect=OSError("offline")):
                    with self.assertRaisesRegex(RuntimeError, "Could not download or find cached default FrenchG2P"):
                        tv_text.phonemize("Bonjour.")
                self.assertEqual(tv_text.frontend(), "neural")

                # 4. match_frontend() keeps neural on format-4 checkpoints, and export.metadata() records 'neural'.
                tv_text.set_neural_g2p(ckpt_path)
                tts = TinyVoca(small_config()).eval()
                tts_ckpt = td / "tts.pt"
                export_model(tts, tts_ckpt, 1, "ann-test")
                saved = torch.load(tts_ckpt, map_location="cpu", weights_only=True)
                self.assertEqual(saved["frontend"]["backend"], "neural")
                self.assertEqual(infer.match_frontend(tts_ckpt), "neural")
                self.assertEqual(tv_text.frontend(), "neural")
                meta = tv_export.metadata(tts, tts_ckpt)
                self.assertEqual(meta["frontend"], "neural")
        finally:
            tv_text.reset_neural_g2p()
            tv_text.set_frontend(prev_frontend)

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_micro_tn_v5_python_js_parity(self):
        cases = [
            ("Un débit de 200 m³/s et 40 m3/h.", "Un débit de deux cents mètres cubes par seconde et quarante mètres cubes par heure."),
            ("Attendez 10s, 1,5s ou 1min30s.", "Attendez dix secondes, un virgule cinq seconde ou une minute trente secondes."),
            ("Deux F-16s et B-52s des années 1980s.", "Deux F-seize s et B-cinquante-deux s des années mille neuf cent quatre-vingts s."),
            ("Versez 1/2 L, 1/4 L, 3/4 L, 1/2 kg, 1/2 km, 1/2 h.", "Versez un demi-litre, un quart de litre, trois quarts de litre, un demi-kilogramme, un demi-kilomètre, une demi-heure."),
            ("Relisez chap. III, cf. fig. 3, Valencia CF.", "Relisez chapitre trois, confère figure trois, Valencia CF."),
            ("Près de St. Louis, Ste. Marie et Bd. Haussmann.", "Près de Saint Louis, Sainte Marie et Boulevard Haussmann."),
            ("Prix : 20 USD, USD 5,50 et CHF 30 ou 10 CHF.", "Prix : vingt dollars, cinq virgule cinquante dollars et trente francs suisses ou dix francs suisses."),
            ("Écrivez à dpo@entreprise.fr ou https://docs.projet.io/guide.", "Écrivez à DPO arobase entreprise point FR ou docs point projet point IO slash guide."),
        ]
        py_outs = [normalize_french_for_g2p(raw) for raw, _ in cases]
        for (raw, expected), got in zip(cases, py_outs):
            self.assertEqual(got, expected, raw)
        js_code = (
            'import { normalizeFrenchForG2P } from "./js/g2p_fr.js";\n'
            f'const inputs = {json.dumps([raw for raw, _ in cases], ensure_ascii=False)};\n'
            'console.log(JSON.stringify(inputs.map(normalizeFrenchForG2P)));\n'
        )
        res = subprocess.run(["node", "--input-type=module", "-e", js_code], cwd=ROOT, capture_output=True, text=True, check=True)
        js_outs = json.loads(res.stdout)
        for (raw, _), py_s, js_s in zip(cases, py_outs, js_outs):
            self.assertEqual(js_s, py_s, f"JS/Python Micro-TN v5 mismatch for {raw!r}")

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_micro_tn_v6_all_caps_python_js_parity(self):
        cases = [
            ("UN PRODUIT HAUT DE GAMME.", "Un produit haut de gamme."),
            ("URGENT : ACCÈS INTERDIT !", "Urgent : accès interdit !"),
            ("L'IA LOCALE EN FRANCE ET AUX USA.", "L'IA locale en france et aux USA."),
            ("LA SNCF ET LE TGV ROULENT À 300 KM/H.", "La SNCF et le TGV roulent à trois cents kilomètres par heure."),
            ("PRIX : 50 EUR POUR 2 L À -5 °C.", "Prix : cinquante euros pour deux litres à moins cinq degrés Celsius."),
            ("CHAPITRE IV : LE BILAN EST OK.", "Chapitre quatre : le bilan est OK."),
            ("J'AI UN PROBLÈME AVEC LE CODE.", "J'ai un problème avec le code."),
            ("SNCF", "SNCF"),
            ("IA", "IA"),
            ("API HTTPS", "API HTTPS"),
            ("2 L", "deux litres"),
            ("-5 °C", "moins cinq degrés Celsius"),
            ("ÉCRIVEZ À M. DUPONT OU MME MARTIN.", "Écrivez à Monsieur dupont ou madame martin."),
        ]
        py_outs = [normalize_french_for_g2p(raw) for raw, _ in cases]
        for (raw, expected), got in zip(cases, py_outs):
            self.assertEqual(got, expected, raw)
        js_code = (
            'import { normalizeFrenchForG2P } from "./js/g2p_fr.js";\n'
            f'const inputs = {json.dumps([raw for raw, _ in cases], ensure_ascii=False)};\n'
            'console.log(JSON.stringify(inputs.map(normalizeFrenchForG2P)));\n'
        )
        res = subprocess.run(["node", "--input-type=module", "-e", js_code], cwd=ROOT, capture_output=True, text=True, check=True)
        js_outs = json.loads(res.stdout)
        for (raw, _), py_s, js_s in zip(cases, py_outs, js_outs):
            self.assertEqual(js_s, py_s, f"JS/Python Micro-TN v6 mismatch for {raw!r}")

    def test_v41_overrides_and_smart_liaison(self):
        scripts_dir = str(ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from g2p_fr_v4_data import (
            CONSENSUS_BLOCKLIST,
            V4TeacherResources,
            apply_v4_teacher_patches,
            load_v41_overrides,
        )

        ov = load_v41_overrides()
        self.assertGreaterEqual(len(ov), 1000)
        self.assertEqual(ov["authentique"], ("o", "t", "ɑ̃", "t", "i", "k"))
        self.assertEqual(ov["testament"], ("t", "ɛ", "s", "t", "a", "m", "ɑ̃"))
        self.assertEqual(ov["survolent"], ("s", "y", "ʁ", "v", "ɔ", "l"))
        self.assertEqual(ov["ressens"], ("ʁ", "ə", "s", "ɑ̃"))
        self.assertEqual(ov["pizza"], ("p", "i", "d", "z", "a"))
        self.assertFalse(set(ov) & CONSENSUS_BLOCKLIST)

        res = V4TeacherResources(consensus={}, h_aspire_words=[], h_aspire_re=re.compile(r"(?!x)x"), v41_overrides=ov)
        # Bogus trailing /z/ before consonant/end-of-sentence MUST NOT be kept as liaison!
        s1, _ = apply_v4_teacher_patches(
            "Nous versons le lait.",
            ["<bos>", "n", "u", "<sp>", "v", "ɛ", "ʁ", "s", "ɔ̃", "z", "<sp>", "l", "ə", "<sp>", "l", "ɛ", ".", "<eos>"],
            [0] * 18,
            res,
        )
        self.assertEqual(" ".join(s1[1:-1]), "n u <sp> v ɛ ʁ s ɔ̃ <sp> l ə <sp> l ɛ .")
        # Genuine /z/ liaison before vowel-initial word IS preserved!
        s2, _ = apply_v4_teacher_patches(
            "Des tests authentiques arrivent.",
            ["<bos>", "d", "e", "<sp>", "t", "ɛ", "s", "t", "<sp>", "ɔ", "s", "ə", "n", "t", "i", "k", "z", "<sp>", "a", "ʁ", "i", "v", ".", "<eos>"],
            [0] * 24,
            res,
        )
        self.assertEqual(" ".join(s2[1:-1]), "d e <sp> t ɛ s t <sp> o t ɑ̃ t i k z <sp> a ʁ i v .")

    def test_v3_annotate_gate_and_safe_phonemize(self):
        from tiny_voca import annotate
        from unittest.mock import patch

        limits = {
            "max_weak_phone_fraction": 0.25, "min_token_probability": 0.5, "max_phone_frames": 70,
            "min_vowel_voiced": 0.5, "min_phones_per_second": 4.0, "max_phones_per_second": 30.0,
            "max_tokens": 5,
        }
        good_qc = {"weak_phone_fraction": 0.0, "token_probability_mean": 0.9, "max_phone_frames": 10,
                   "vowel_voiced": 0.9, "phones_per_second": 12.0}
        # Accepts valid 3-level rhythmic stress (0, 1, 2) within max_tokens
        self.assertEqual(annotate.gate({"unknown": [], "tokens": [1, 2, 3, 4], "stress": [0, 2, 1, 0], "qc": good_qc}, limits), [])
        # Rejects > max_tokens and out-of-range stress
        reasons = annotate.gate({"unknown": [], "tokens": [1, 2, 3, 4, 5, 6], "stress": [0, 3, 1, 0, 0, 0], "qc": good_qc}, limits)
        self.assertIn("too_many_tokens", reasons)
        self.assertIn("invalid_stress", reasons)

        # phonemize_texts records per-utterance errors cleanly instead of aborting batch
        with tempfile.TemporaryDirectory() as td:
            cache = Path(td) / "phonemes.jsonl"
            rows = [
                {"id": "ok", "text": "Bonjour.", "text_hash": annotate.text_key("Bonjour.")},
                {"id": "bad", "text": "😀", "text_hash": annotate.text_key("😀")},
            ]
            fake_ph = annotate.Phonemized(("<bos>", "b", "<eos>"), (SYMBOL_TO_ID["<bos>"], SYMBOL_TO_ID["b"], SYMBOL_TO_ID["<eos>"]), (0, 1, 0), ())

            def _mock_ph(t):
                if t == "😀":
                    raise NothingToPronounce()
                return fake_ph

            with patch.object(annotate, "phonemize", side_effect=_mock_ph), patch.object(annotate, "frontend", return_value="espeak"):
                res = annotate.phonemize_texts(rows, cache, workers=2, log=lambda *_: None)
            self.assertIsInstance(res[rows[0]["text_hash"]], annotate.Phonemized)
            self.assertIsInstance(res[rows[1]["text_hash"]], str)
            self.assertIn("NothingToPronounce", res[rows[1]["text_hash"]])
            # Recovery preserves both valid and error records
            with patch.object(annotate, "phonemize", side_effect=AssertionError("should come from cache")), \
                 patch.object(annotate, "frontend", return_value="espeak"):
                res2 = annotate.phonemize_texts(rows, cache, workers=2, log=lambda *_: None)
            self.assertEqual(res2[rows[0]["text_hash"]].ids, fake_ph.ids)
            self.assertIsInstance(res2[rows[1]["text_hash"]], str)

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_v3_js_voice_integer_fit_and_inter_sentence_pauses(self):
        script = r"""
import { TinyVoca } from "./js/tiny-voca.js";
import { fitSentenceFr, interSentencePauseSamples, interSentencePauseSeconds } from "./js/g2p_fr.js";

// 1. Inter-sentence pause ordering & speed scaling
const pq = interSentencePauseSeconds("Vous venez ?", 1.0);
const pe = interSentencePauseSeconds("C'est prêt !", 1.0);
const pd = interSentencePauseSeconds("Bonjour.", 1.0);
const pc = interSentencePauseSeconds("Bonjour,", 1.0);
const pFast = interSentencePauseSamples("Vous venez ?", 24000, 2.0);
const pNorm = interSentencePauseSamples("Vous venez ?", 24000, 1.0);

// 2. Indivisible >maxChars word fallback in fitSentenceFr
const seenLens = [];
const mockPhonemizer = {
  config: { max_chars: 32 },
  phonemizeNormalized(norm) {
    seenLens.push(Array.from(norm).length);
    return { symbols: ["<bos>", "a", "<eos>"], ids: [1, 10, 2], stress: [0, 1, 0], unknown: [] };
  },
};
const chunks = fitSentenceFr("a".repeat(80), mockPhonemizer, 64);

// 3. TinyVoca.synthesize rejects fractional voice index
const fakeVoca = Object.create(TinyVoca.prototype);
fakeVoca.config = { channels: 4, heads: 1, vocab_size: 54, max_tokens: 32, rope_layout: "half" };
fakeVoca.voices = ["claire", "camille", "sophie", "thomas", "david", "bruno"];
let rejectedFloatVoice = false;
try { fakeVoca.synthesize([1, 2], [0, 0], { voice: 1.5 }); } catch (e) { rejectedFloatVoice = /known voice/.test(e.message); }

console.log(JSON.stringify({ pq, pe, pd, pc, pFast, pNorm, chunks: chunks.length, maxSeen: Math.max(...seenLens), rejectedFloatVoice }));
"""
        res = subprocess.run(["node", "--input-type=module", "-e", script], cwd=ROOT, capture_output=True, text=True, check=True)
        out = json.loads(res.stdout)
        self.assertGreater(out["pq"], out["pe"])
        self.assertGreater(out["pe"], out["pd"])
        self.assertGreater(out["pd"], out["pc"])
        self.assertEqual(out["pFast"], out["pNorm"] // 2)
        self.assertEqual(out["chunks"], 3)
        self.assertLessEqual(out["maxSeen"], 32)
        self.assertTrue(out["rejectedFloatVoice"])

    def test_v52_teacher_liaison_barriers_and_fixes(self):
        import types
        import train_g2p_fr as tr
        import g2p_fr_v4_data as v4d

        class _Morph:
            def __init__(self, num=()):
                self._n = tuple(num)
            def get(self, k):
                return self._n if k == "Number" else ()

        def _doc(specs):
            toks = [
                types.SimpleNamespace(text=t, pos_=p, whitespace_=ws, morph=_Morph(num))
                for t, p, ws, num in specs
            ]
            return types.SimpleNamespace(sents=[toks])

        # Class 1: compound numerals before prep ("quarante-deux au") vs noun ("quarante-deux oranges") + "vingt et un"
        d_num = _doc([
            ("quarante", "NUM", "", ()), ("-", "NUM", "", ()), ("deux", "NOUN", " ", ()),
            ("au", "ADP", " ", ("Sing",)), ("guichet", "NOUN", "", ("Sing",)),
        ])
        self.assertIn(tr.LIAISON_BARRIER, tr.apply_spacy_disambiguation(d_num, add_liaison_barriers=True))

        d_num_noun = _doc([
            ("quarante", "NUM", "", ()), ("-", "NUM", "", ()), ("deux", "NUM", " ", ()),
            ("oranges", "NOUN", "", ("Plur",)),
        ])
        self.assertNotIn(tr.LIAISON_BARRIER, tr.apply_spacy_disambiguation(d_num_noun, add_liaison_barriers=True))

        d_21 = _doc([("vingt", "NUM", " ", ()), ("et", "CCONJ", " ", ()), ("un", "NUM", "", ())])
        out_21 = tr.apply_spacy_disambiguation(d_21, add_liaison_barriers=True)
        self.assertIn("vingt et", out_21)
        self.assertIn(f"et {tr.LIAISON_BARRIER} un", out_21)

        d_18h20_et = _doc([("vingt", "NUM", " ", ()), ("et", "CCONJ", " ", ()), ("le", "DET", "", ("Sing",))])
        self.assertIn(tr.LIAISON_BARRIER, tr.apply_spacy_disambiguation(d_18h20_et, add_liaison_barriers=True))

        # Class 2-6: lexical verbs, plural nouns before aux, PROPN, singular nouns, après/depuis/toujours
        d_verb = _doc([("Il", "PRON", " ", ("Sing",)), ("devrait", "VERB", " ", ("Sing",)), ("être", "AUX", "", ())])
        self.assertIn(tr.LIAISON_BARRIER, tr.apply_spacy_disambiguation(d_verb, add_liaison_barriers=True))

        d_aux = _doc([("Il", "PRON", " ", ("Sing",)), ("est", "AUX", " ", ("Sing",)), ("arrivé", "VERB", "", ("Sing",))])
        self.assertNotIn(tr.LIAISON_BARRIER, tr.apply_spacy_disambiguation(d_aux, add_liaison_barriers=True))

        d_propn = _doc([("Versailles", "PROPN", " ", ("Sing",)), ("est", "AUX", "", ("Sing",))])
        self.assertIn(tr.LIAISON_BARRIER, tr.apply_spacy_disambiguation(d_propn, add_liaison_barriers=True))

        d_sing = _doc([("Le", "DET", " ", ("Sing",)), ("rendez-vous", "NOUN", " ", ("Sing",)), ("est", "AUX", "", ("Sing",))])
        self.assertIn(tr.LIAISON_BARRIER, tr.apply_spacy_disambiguation(d_sing, add_liaison_barriers=True))

        d_idiom = _doc([("De", "ADP", " ", ()), ("temps", "NOUN", " ", ("Sing",)), ("en", "ADP", " ", ()), ("temps", "NOUN", "", ("Sing",))])
        self.assertNotIn(tr.LIAISON_BARRIER, tr.apply_spacy_disambiguation(d_idiom, add_liaison_barriers=True))

        d_plur = _doc([("des", "DET", " ", ("Plur",)), ("archives", "NOUN", " ", ("Plur",)), ("est", "AUX", "", ("Sing",))])
        self.assertIn(tr.LIAISON_BARRIER, tr.apply_spacy_disambiguation(d_plur, add_liaison_barriers=True))

        d_apres = _doc([("Après", "ADP", " ", ()), ("avoir", "AUX", "", ())])
        self.assertIn(tr.LIAISON_BARRIER, tr.apply_spacy_disambiguation(d_apres, add_liaison_barriers=True))

        # Class 7: président verb after plural noun, GGUF/ONNX acronyms, and vingt heures /t/ post-fix
        d_pres = _doc([
            ("les", "DET", " ", ("Plur",)), ("membres", "NOUN", " ", ("Plur",)),
            ("président", "NOUN", " ", ("Sing",)), ("la", "DET", " ", ("Sing",)), ("séance", "NOUN", "", ("Sing",)),
        ])
        self.assertEqual(tr.apply_spacy_disambiguation(d_pres), "les membres préside la séance")
        self.assertEqual(v4d.ACRONYM_PHONES["GGUF"], ("ʒ", "e", "ʒ", "e", "y", "ɛ", "f"))
        self.assertEqual(v4d.ACRONYM_PHONES["ONNX"], ("o", "ɛ", "n", "ɛ", "n", "i", "k", "s"))
        self.assertEqual(tr._TEACHER_ACRONYMS["GGUF"], "gégéuèfe")
        self.assertEqual(tr._TEACHER_ACRONYMS["ONNX"], "oènènikse")

        syms, st = tr._post_fix_teacher_phonemes(
            "Il est vingt heures.",
            ["<bos>", "i", "l", "<sp>", "ɛ", "<sp>", "v", "ɛ̃", "<sp>", "œ", "ʁ", ".", "<eos>"],
            [0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0],
        )
        self.assertIn("v ɛ̃ t <sp> œ ʁ", " ".join(syms))

        # Claude P1 regressions: parfait exemple, Grand Est, deux fois président du Conseil, de temps à autre, poèmes exigent (ADJ->VERB)
        d_parfait = _doc([("un", "DET", " ", ("Sing",)), ("parfait", "ADJ", " ", ("Sing",)), ("exemple", "NOUN", "", ("Sing",))])
        self.assertNotIn(tr.LIAISON_BARRIER, tr.apply_spacy_disambiguation(d_parfait, add_liaison_barriers=True))

        d_grand_est = _doc([("du", "ADP", " ", ("Sing",)), ("Grand", "PROPN", " ", ("Sing",)), ("Est", "PROPN", "", ("Sing",))])
        self.assertNotIn(tr.LIAISON_BARRIER, tr.apply_spacy_disambiguation(d_grand_est, add_liaison_barriers=True))

        d_pres_noun = _doc([
            ("deux", "NUM", " ", ()), ("fois", "NOUN", " ", ("Plur",)),
            ("président", "NOUN", " ", ("Sing",)), ("du", "ADP", " ", ("Sing",)), ("Conseil", "PROPN", "", ("Sing",)),
        ])
        self.assertEqual(tr.apply_spacy_disambiguation(d_pres_noun), "deux fois présidant du Conseil")

        d_exigent = _doc([("Ses", "DET", " ", ("Plur",)), ("poèmes", "NOUN", " ", ("Plur",)), ("exigent", "VERB", "", ("Plur",))])
        self.assertIn(tr.LIAISON_BARRIER, tr.apply_spacy_disambiguation(d_exigent, add_liaison_barriers=True))

        d_temps_autre = _doc([("de", "ADP", " ", ()), ("temps", "NOUN", " ", ("Sing",)), ("à", "ADP", " ", ()), ("autre", "PRON", "", ("Sing",))])
        self.assertNotIn(tr.LIAISON_BARRIER, tr.apply_spacy_disambiguation(d_temps_autre, add_liaison_barriers=True))

        d_deux_ou_trois = _doc([("deux", "NUM", " ", ()), ("ou", "CCONJ", " ", ()), ("trois", "NUM", "", ())])
        self.assertNotIn(tr.LIAISON_BARRIER, tr.apply_spacy_disambiguation(d_deux_ou_trois, add_liaison_barriers=True))

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_audit_42bcd04_micro_tn_millions_centimes_leading_zeros_and_web_sync(self):
        cases = [
            # Round millions & milliards + currencies / units
            ("1 000 000 €", "un million d'euros"),
            ("1000000 €", "un million d'euros"),
            ("1.000.000 €", "un million d'euros"),
            ("1 000 000 EUR", "un million d'euros"),
            ("€ 1 000 000", "un million d'euros"),
            ("2 000 000 €", "deux millions d'euros"),
            ("1 000 000 000 €", "un milliard d'euros"),
            ("3 000 000 000 €", "trois milliards d'euros"),
            ("1 000 000 euros", "un million d'euros"),
            ("2 000 000 euros", "deux millions d'euros"),
            ("1 000 000 $", "un million de dollars"),
            ("2 000 000 USD", "deux millions de dollars"),
            ("1 000 000 CHF", "un million de francs suisses"),
            ("1 000 000 £", "un million de livres"),
            ("1 000 000 km", "un million de kilomètres"),
            ("1 000 000 ha", "un million d'hectares"),
            ("1 000 000 A", "un million d'ampères"),
            ("1 500 000 €", "un million cinq cents mille euros"),
            ("1 000 001 €", "un million un euros"),
            # Centimes (disambiguating 01..09 & round millions, preserving idiomatic >=10)
            ("1,05 €", "un euro et cinq centimes"),
            ("1,01 €", "un euro et un centime"),
            ("0,05 €", "zéro euro et cinq centimes"),
            ("0,01 €", "zéro euro et un centime"),
            ("0,50 €", "zéro euro cinquante"),
            ("0,00 €", "zéro euro"),
            ("12,00 €", "douze euros"),
            ("12,50 €", "douze euros cinquante"),
            ("12€05", "douze euros et cinq centimes"),
            ("5€50", "cinq euros cinquante"),
            ("1 000 000,00 €", "un million d'euros"),
            ("1 000 000,50 €", "un million d'euros et cinquante centimes"),
            ("1 000 000,05 €", "un million d'euros et cinq centimes"),
            # Leading-zero protection
            ("007", "zéro zéro sept"),
            ("01 234", "zéro un deux cent trente-quatre"),
            ("00 123", "zéro zéro cent vingt-trois"),
            ("007 000", "zéro zéro sept zéro zéro zéro"),
            ("00 000", "zéro zéro zéro zéro zéro"),
            ("01.02.03", "zéro un point zéro deux point zéro trois"),
            ("1.000.2", "un point zéro zéro zéro point deux"),
            ("01.05", "zéro un virgule zéro cinq"),
            ("01.000", "zéro un virgule zéro zéro zéro"),
            ("00,5", "zéro zéro virgule cinq"),
            # Physical quantities read naturally without bogus leading zeros, while codes/IDs stay protected
            ("05 min", "cinq minutes"),
            ("01 s", "une seconde"),
            ("05 kg", "cinq kilogrammes"),
            ("007 €", "sept euros"),
            ("Bâtiment 02 A, salle 03 V.", "Bâtiment zéro deux A, salle zéro trois V."),
            # Grouped/large/decimal hour durations vs clock times + compound SI units with round millions
            ("10 000 h", "dix mille heures"),
            ("1 000 000 h", "un million d'heures"),
            ("10000 h", "dix mille heures"),
            ("1,5 h", "un virgule cinq heure"),
            ("09h05 et 00h15", "neuf heures cinq et zéro heure quinze"),
            ("1 000 000 km/h", "un million de kilomètres par heure"),
            ("1 000 000 m/s", "un million de mètres par seconde"),
            ("1 000 000 °C", "un million de degrés Celsius"),
            ("1 000 000 °F", "un million de degrés Fahrenheit"),
            ("1 000 000 °", "un million de degrés"),
            ("1 °C et -5 °C", "un degré Celsius et moins cinq degrés Celsius"),
            # Bare "1.000" out of context preserved per existing contract (not flipped)
            ("1.000", "mille"),
            ("1.500 €", "mille cinq cents euros"),
        ]
        self.assertEqual(MICRO_TN_VERSION, 7)
        py_outs = [normalize_french_for_g2p(raw) for raw, _ in cases]
        for (raw, expected), got in zip(cases, py_outs):
            self.assertEqual(got, expected, raw)
            # Zero digits & idempotent
            self.assertIsNone(re.search(r"\d", got), f"Digits remained in {raw!r} -> {got!r}")
            self.assertEqual(normalize_french_for_g2p(got), got, f"Non-idempotent on {raw!r}")

        js_code = (
            'import { normalizeFrenchForG2P } from "./js/g2p_fr.js";\n'
            f'const inputs = {json.dumps([raw for raw, _ in cases], ensure_ascii=False)};\n'
            'console.log(JSON.stringify(inputs.map(normalizeFrenchForG2P)));\n'
        )
        res = subprocess.run(["node", "--input-type=module", "-e", js_code], cwd=ROOT, capture_output=True, text=True, check=True)
        js_outs = json.loads(res.stdout)
        for (raw, _), py_s, js_s in zip(cases, py_outs, js_outs):
            self.assertEqual(js_s, py_s, f"JS/Python Micro-TN mismatch for {raw!r}")

        # Synced web copies must be byte-exact with js/
        for name in ("g2p_fr.js", "kernels.js", "simd.js", "tiny-voca.js"):
            self.assertEqual(
                (ROOT / "js" / name).read_bytes(),
                (ROOT / "web/public/vocafr/lib" / name).read_bytes(),
                f"web/public/vocafr/lib/{name} is out of sync with js/{name}",
            )

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_audit_42bcd04_fit_sentence_over_budget_501_and_recursive_safety(self):
        script = r"""
import { fitSentenceFr, synthesizeSplitFr, utterancesOfFr } from "./js/g2p_fr.js";

// 1. Indivisible word producing 501 symbols for limit=500 -> splits without losing text.
const seen = [];
const mock501 = {
  config: { max_chars: 512 },
  phonemizeNormalized(norm) {
    seen.push(norm);
    const n = norm.length >= 200 ? 499 : Math.max(1, norm.length * 2);
    const ids = [1, ...Array(n).fill(10), 2];
    const symbols = ["<bos>", ...Array(n).fill("a"), "<eos>"];
    const stress = [0, ...Array(n).fill(0), 0];
    return { symbols, ids, stress, unknown: [] };
  },
};
const inputWord = "a".repeat(250);
const out = fitSentenceFr(inputWord, mock501, 500);
const rejoined = out.map((u) => u.text).join("");
const maxIds = Math.max(...out.map((u) => u.ids.length));

// 2. Recursive split must NOT re-run normalizeFrenchForG2P (e.g. a sliced "W" stays "W", not "double vé").
const mockW = {
  config: { max_chars: 512 },
  phonemizeNormalized(norm) {
    const n = norm.length > 1 ? 499 : 2;
    const ids = [1, ...Array(n).fill(10), 2];
    const symbols = ["<bos>", ...Array(n).fill("a"), "<eos>"];
    const stress = [0, ...Array(n).fill(0), 0];
    return { symbols, ids, stress, unknown: [] };
  },
};
const outW = fitSentenceFr("aW", mockW, 500);
const textsW = outW.map((u) => u.text);

// 3. Truly indivisible 1-char token still returning 501 symbols -> throws explicit Error (never []).
const mockAlways501 = {
  config: { max_chars: 512 },
  phonemizeNormalized() {
    return {
      symbols: ["<bos>", ...Array(499).fill("a"), "<eos>"],
      ids: [1, ...Array(499).fill(10), 2],
      stress: [0, ...Array(499).fill(0), 0],
      unknown: [],
    };
  },
};
let errMsg = "";
try {
  fitSentenceFr("a", mockAlways501, 500);
} catch (e) {
  errMsg = e.message;
}

// 4. synthesizeSplitFr splits indivisible multi-char word on max_frames ("too long") and throws on 1-char.
const mockVoca = {
  config: { max_tokens: 512 },
  synthesize(ids) {
    if (ids.length > 20) throw new Error("the utterance is too long or empty: split the text");
    return { audio: new Float32Array(ids.length), durations: new Int32Array(ids.length), f0: new Float32Array(1) };
  },
};
const mockPh = {
  config: { max_chars: 512 },
  phonemizeNormalized(norm) {
    const n = norm.length * 2;
    return {
      symbols: ["<bos>", ...Array(n).fill("a"), "<eos>"],
      ids: [1, ...Array(n).fill(10), 2],
      stress: [0, ...Array(n).fill(0), 0],
      unknown: [],
    };
  },
};
const uttLong = fitSentenceFr("a".repeat(20), mockPh, 500)[0];
const rendered = synthesizeSplitFr(mockVoca, mockPh, uttLong, { voice: "bruno", speed: 1.0, seedRef: { n: 0 }, limit: 500 });
const totalRenderedSamples = rendered.reduce((s, r) => s + r.audio.length, 0);

// 5. Partial silent loss regression: "abcd" exceeds 500 -> bisects to "ab" (ok) + "cd" (NothingToPronounce) -> MUST throw!
const mockPartialLoss = {
  config: { max_chars: 512 },
  phonemizeNormalized(norm) {
    if (norm === "abcd") {
      return { symbols: ["<bos>", ...Array(499).fill("a"), "<eos>"], ids: [1, ...Array(499).fill(10), 2], stress: [0, ...Array(499).fill(0), 0], unknown: [] };
    }
    if (norm === "ab") {
      return { symbols: ["<bos>", "a", "b", "<eos>"], ids: [1, 10, 11, 2], stress: [0, 0, 1, 0], unknown: [] };
    }
    throw new Error("the text has nothing to pronounce");
  },
};
let partialLossErr = "";
try {
  fitSentenceFr("abcd", mockPartialLoss, 500);
} catch (e) {
  partialLossErr = e.message;
}

// 6. Pure non-pronounceable trailing punctuation ("ab..") bisected into "ab" + ".." MUST NOT false-fail!
const mockPunctOk = {
  config: { max_chars: 512 },
  phonemizeNormalized(norm) {
    if (norm === "ab..") {
      return { symbols: ["<bos>", ...Array(499).fill("a"), "<eos>"], ids: [1, ...Array(499).fill(10), 2], stress: [0, ...Array(499).fill(0), 0], unknown: [] };
    }
    if (norm === "ab") {
      return { symbols: ["<bos>", "a", "b", "<eos>"], ids: [1, 10, 11, 2], stress: [0, 0, 1, 0], unknown: [] };
    }
    throw new Error("the text has nothing to pronounce");
  },
};
const punctOut = fitSentenceFr("ab..", mockPunctOk, 500);

// 7. synthesizeSplitFr partial drop regression: "abcd" too long in voca -> splits into "ab" (ok) + "cd" (NothingToPronounce) -> MUST throw!
const mockVocaPartial = {
  config: { max_tokens: 512 },
  synthesize(ids) {
    if (ids.length > 5) throw new Error("the utterance is too long or empty: split the text");
    return { audio: new Float32Array(16), durations: new Int32Array(ids.length).fill(1), f0: new Float32Array(1) };
  },
};
let synthPartialErr = "";
try {
  synthesizeSplitFr(
    mockVocaPartial,
    mockPartialLoss,
    { ids: [1, 10, 11, 12, 13, 14, 2], stress: [0, 0, 0, 0, 0, 0, 0], phonemes: "a b c d", text: "abcd", span: [0, 4] },
    { voice: "bruno", speed: 1.0, seedRef: { n: 0 }, limit: 500 },
  );
} catch (e) {
  synthPartialErr = e.message;
}

// 8. A1 root-level multi-sentence silent drop regression:
// "Bonjour. Salut. Merci." where "Salut." raises NothingToPronounce MUST throw (not return ["Bonjour.", "Merci."]).
const mockDropMiddle = {
  config: { max_chars: 512 },
  phonemizeNormalized(norm) {
    if (norm === "Salut.") throw new Error("the text has nothing to pronounce");
    if (!/[A-Za-zÀ-ÖØ-öø-ÿŒœÆæ]/.test(norm)) throw new Error("the text has nothing to pronounce");
    return { symbols: ["<bos>", "a", "<eos>"], ids: [1, 10, 2], stress: [0, 1, 0], unknown: [] };
  },
};
let rootDropErr = "";
try {
  utterancesOfFr("Bonjour. Salut. Merci.", mockDropMiddle, 500);
} catch (e) {
  rootDropErr = e.message;
}
// Legitimate non-pronounceable sentences (punctuation, emojis, CJK) are still skipped cleanly!
const skippedLegit = utterancesOfFr("こんにちは. Bonjour. Merci.", mockDropMiddle, 500).map((u) => u.text);
const skippedOnlyNoise = utterancesOfFr("😀 !!! ...", mockDropMiddle, 500);

console.log(JSON.stringify({
  outLen: out.length,
  rejoinedEq: rejoined === inputWord,
  spans: out.map((u) => u.span),
  maxIds,
  textsW,
  errMsg,
  renderedParts: rendered.length,
  totalRenderedSamples,
  partialLossErr,
  punctOutLen: punctOut.length,
  synthPartialErr,
  rootDropErr,
  skippedLegit,
  skippedOnlyNoise: skippedOnlyNoise.length,
}));
"""
        res = subprocess.run(["node", "--input-type=module", "-e", script], cwd=ROOT, capture_output=True, text=True, check=True)
        out = json.loads(res.stdout)
        self.assertEqual(out["outLen"], 2)
        self.assertTrue(out["rejoinedEq"])
        self.assertEqual(out["spans"], [[0, 125], [125, 250]])
        self.assertLessEqual(out["maxIds"], 500)
        self.assertEqual(out["textsW"], ["a", "W"])
        self.assertIn("501 > 500", out["errMsg"])
        self.assertGreaterEqual(out["renderedParts"], 2)
        self.assertGreater(out["totalRenderedSamples"], 0)
        self.assertIn("[2..4]", out["partialLossErr"])
        self.assertIn("cd", out["partialLossErr"])
        self.assertEqual(out["punctOutLen"], 1)
        self.assertIn("[2..4]", out["synthPartialErr"])
        self.assertIn("cd", out["synthPartialErr"])
        self.assertIn("Salut.", out["rootDropErr"])
        self.assertEqual(out["skippedLegit"], ["Bonjour.", "Merci."])
        self.assertEqual(out["skippedOnlyNoise"], 0)


if __name__ == "__main__":
    unittest.main()
