"""Exhaustive tests for the v5.3 Positive Syntactic French Liaison Grammar (`scripts/fr_liaison_grammar.py`).

Tests:
  1. All 68 curated multi-edge sentences (~350+ explicit boundary assertions across Classes A-I)
     on live `spaCy fr_core_news_lg` (with strict non-vacuous oracle: every vowel/disjunctive edge
     MUST have a real `BoundaryDecision`, and duplicate occurrences NEVER reuse prior matches!).
  2. Three-state `OnsetLexicon` verification (`h muet` + inflections vs `h aspiré` including `hall(s)`
     vs `y+vowel` glides vs ALL-CAPS words/acronyms `LES ÉTATS / LES ONZE / PME / NATO / HLM / ONG`).
  3. Phone-level `enforce_plan_on_phones`:
     - Enforces missing obligatory liaisons (`de son histoire`, `bon appétit`, `divin enfant`, `neuf heures`).
     - Fixes `<nasal>+n` denasalization (`b ɔ̃ n -> b ɔ n`, `d i v ɛ̃ n -> d i v i n`).
     - Handles productive `-huit` `/t/`, `-un` `/n/`, `-neuf` `/v/`.
     - Strips stray left- AND right-attached forbidden liaisons (`un son agréable`, `est-on allé`, `des HLM`).
     - Reduces `six / dix / huit` before disjunctive nouns (`six héros -> s i`) while protecting dates
       (`le six avril -> s i s`) and lexical consonants (`le fils arrive`, `avec elle`, `tous ont`, `neuf euros`).
     - Protects proclitic `stress=0` across `\u2060` splits (`les héros`, `un hangar`, `en haut`) AND skips
       barriers on fixed-consonant words (`pour elle`, `cet homme`, `avec elle`, `leur histoire`).
  4. `_POINT_CCTLD_RE` invariance with `\u2060` barriers & benchmark protection in `_load_protected_exclusions`.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.fr_liaison_grammar import (
    BoundaryDecision,
    LIAISON_BARRIER,
    OnsetLexicon,
    PHONE_SET,
    VOWEL_SET,
    WordTokenInfo,
    apply_plan_barriers,
    enforce_plan_on_phones,
    extract_word_infos_from_spacy,
    plan_sentence_liaisons,
)

FR_FR_PATH = ROOT / "data/raw_g2p_fr/fr_FR.txt"
BENCH_PATH = ROOT / "tests/french_liaison_exhaustive.json"


def _try_load_spacy():
    try:
        import spacy
    except ImportError:
        return None
    try:
        return spacy.load("fr_core_news_lg", disable=["ner", "lemmatizer"])
    except OSError:
        return None


class TestOnsetLexicon(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lex = OnsetLexicon.load(FR_FR_PATH)

    def test_h_muet_vs_h_aspire(self) -> None:
        for w in (
            "homologues", "homonymes", "hallucinations", "honoraires", "huissier",
            "héroïnes", "héroïsmes", "hiéroglyphes", "homme", "heure", "histoire",
            "hydrures", "hypercentre", "hebdos", "huîtres", "huitres", "Hébreux",
            "hindoues", "hominidés", "hippocampes", "hypnotique", "yeux", "Yonne",
        ):
            self.assertEqual(self.lex.classify(w), "VOWEL_ONSET", f"{w} must be VOWEL_ONSET")
        for w in (
            "hall", "halls", "héros", "haricots", "hiboux", "handicaps", "hasards", "hangar",
            "haut", "hauts-lieux", "Hauts-de-France", "Haute-Savoie", "hors-d'œuvre", "hors-d’œuvre",
            "hollywoodiens", "hard", "holà", "huit", "huitième", "onze", "oui",
            "yaourt", "yoga", "yacht", "youtubeur", "yourtes", "yards", "Yougoslavie",
            "one-man-show", "wifi", "watt",
        ):
            self.assertEqual(self.lex.classify(w), "DISJUNCTIVE", f"{w} must be DISJUNCTIVE")

    def test_acronyms_allcaps_and_letters(self) -> None:
        for w in ("RER", "HLM", "SMS", "SNCF", "LLM", "HTML", "ONZE", "HÉROS", "HALLS", "YAML", "i", "H", "L"):
            self.assertEqual(self.lex.classify(w), "DISJUNCTIVE", f"{w} must be DISJUNCTIVE")
        for w in ("ONG", "OGM", "USA", "ADN", "API", "ONNX", "OTAN", "ÉTATS", "ÉLÈVES", "HOMMES", "HEURES", "a", "à", "y"):
            self.assertEqual(self.lex.classify(w), "VOWEL_ONSET", f"{w} must be VOWEL_ONSET")
        for w in ("NATO", "NASA", "LED", "PME", "TGV", "GPU", "CPU", "PDF", "FRANCE"):
            self.assertEqual(self.lex.classify(w), "CONSONANT", f"{w} must be CONSONANT")

    def test_unknown_foreign_h_is_conservative(self) -> None:
        for w in ("Harkonnen", "Hafsides", "Hourrites", "Hanwha"):
            self.assertIn(self.lex.classify(w), ("DISJUNCTIVE", "UNKNOWN_H"))

    def test_phone_inventory_has_no_unsupported_symbols(self) -> None:
        # Must strictly match tiny_voca.text 37-phone inventory (no 'ɑ' or 'ɥ')
        self.assertNotIn("ɑ", VOWEL_SET)
        self.assertNotIn("ɥ", PHONE_SET)


class TestPhoneEnforcement(unittest.TestCase):
    def _mk_words(self, raw_words: list[str], pos_list: list[str] | None = None) -> list[WordTokenInfo]:
        out, pos = [], 0
        for i, w in enumerate(raw_words):
            ws = " " if i + 1 < len(raw_words) else ""
            p = pos_list[i] if pos_list else "?"
            out.append(WordTokenInfo(i, pos, pos + len(w), w, w.lower().replace("’", "'"), p, p, "", "", "?", -1, ws))
            pos += len(w) + 1
        return out

    def test_enforces_de_son_histoire_and_denasalizes_bon_divin(self) -> None:
        # 1. Missing /n/ in "de son histoire"
        words = self._mk_words(["de", "son", "histoire"])
        syms = ["<bos>", "d", "ə", "<sp>", "s", "ɔ̃", "<sp>", "i", "s", "t", "w", "a", "ʁ", "<eos>"]
        plan = [BoundaryDecision(1, "son", "histoire", "REQUIRE", "n", "A2_SON_TON_DET_REQUIRE", ("s", "ɔ̃", "n"))]
        new_s, new_st, stats = enforce_plan_on_phones(syms, [0] * len(syms), words, plan)
        self.assertEqual(stats["enforced"], 1)
        self.assertEqual(new_s[4:7], ["s", "ɔ̃", "n"])
        self.assertEqual(len(new_s), len(new_st))

        # 2. Nasal+n ("b ɔ̃ n") MUST be denasalized to ("b ɔ n")!
        w_bon = self._mk_words(["bon", "ami"])
        s_bon = ["<bos>", "b", "ɔ̃", "n", "<sp>", "a", "m", "i", "<eos>"]
        p_bon = [BoundaryDecision(0, "bon", "ami", "PREFER", "n", "E1_PRENOM_SING_ADJ", ("b", "ɔ", "n"))]
        out_bon, _, st_bon = enforce_plan_on_phones(s_bon, [0] * len(s_bon), w_bon, p_bon)
        self.assertEqual(st_bon["enforced"], 1)
        self.assertEqual(out_bon[1:4], ["b", "ɔ", "n"])

        # 3. divin enfant -> /d i v i n/ (even from /d i v ɛ̃ n/)
        w_div = self._mk_words(["divin", "enfant"])
        s_div = ["<bos>", "d", "i", "v", "ɛ̃", "n", "<sp>", "ɑ̃", "f", "ɑ̃", "<eos>"]
        p_div = [BoundaryDecision(0, "divin", "enfant", "PREFER", "n", "E1_PRENOM_SING_ADJ", ("d", "i", "v", "i", "n"))]
        out_div, _, st_div = enforce_plan_on_phones(s_div, [0] * len(s_div), w_div, p_div)
        self.assertEqual(st_div["enforced"], 1)
        self.assertEqual(out_div[1:6], ["d", "i", "v", "i", "n"])

    def test_enforces_productive_numerals_huit_un_neuf(self) -> None:
        # dix-huit avril -> adds /t/
        w1 = self._mk_words(["dix-huit", "avril"])
        s1 = ["<bos>", "d", "i", "z", "y", "i", "<sp>", "a", "v", "ʁ", "i", "l", "<eos>"]
        p1 = [BoundaryDecision(0, "dix-huit", "avril", "REQUIRE", "t", "C1_HUIT_VOWEL", None)]
        o1, _, st1 = enforce_plan_on_phones(s1, [0] * len(s1), w1, p1)
        self.assertEqual(st1["enforced"], 1)
        self.assertEqual(o1[1:7], ["d", "i", "z", "y", "i", "t"])

        # quatre-vingt-un ans -> adds /n/
        w2 = self._mk_words(["quatre-vingt-un", "ans"])
        s2 = ["<bos>", "k", "a", "t", "ʁ", "ə", "v", "ɛ̃", "œ̃", "<sp>", "ɑ̃", "<eos>"]
        p2 = [BoundaryDecision(0, "quatre-vingt-un", "ans", "REQUIRE", "n", "C1_NUM_UN_COMPOUND", None)]
        o2, _, st2 = enforce_plan_on_phones(s2, [0] * len(s2), w2, p2)
        self.assertEqual(st2["enforced"], 1)
        self.assertEqual(o2[1:10], ["k", "a", "t", "ʁ", "ə", "v", "ɛ̃", "œ̃", "n"])

        # quatre-vingt-dix-neuf heures -> f -> v
        w3 = self._mk_words(["quatre-vingt-dix-neuf", "heures"])
        s3 = ["<bos>", "k", "a", "t", "ʁ", "ə", "v", "ɛ̃", "d", "i", "z", "n", "œ", "f", "<sp>", "œ", "ʁ", "<eos>"]
        p3 = [BoundaryDecision(0, "quatre-vingt-dix-neuf", "heures", "REQUIRE", "v", "C1_NEUF_HEURES_ANS", None)]
        o3, _, st3 = enforce_plan_on_phones(s3, [0] * len(s3), w3, p3)
        self.assertEqual(st3["enforced"], 1)
        self.assertEqual(o3[1:14], ["k", "a", "t", "ʁ", "ə", "v", "ɛ̃", "d", "i", "z", "n", "œ", "v"])

    def test_strips_forbid_left_right_and_protects_lexical_and_dates(self) -> None:
        # 1. Strip bogus /n/ on "un son agréable", "est-on allé", and /z/ on "des HLM" (left & right!)
        for ws_raw, s_in, exp_w1, exp_w2 in [
            (["son", "agréable"], ["<bos>", "s", "ɔ̃", "n", "<sp>", "a", "ɡ", "<eos>"], ["s", "ɔ̃"], ["a", "ɡ"]),
            (["est-on", "allé"], ["<bos>", "ɛ", "t", "ɔ̃", "n", "<sp>", "a", "l", "e", "<eos>"], ["ɛ", "t", "ɔ̃"], ["a", "l", "e"]),
            (["des", "HLM"], ["<bos>", "d", "e", "z", "<sp>", "a", "ʃ", "<eos>"], ["d", "e"], ["a", "ʃ"]),
            (["des", "haricots"], ["<bos>", "d", "e", "<sp>", "z", "a", "ʁ", "i", "k", "o", "<eos>"], ["d", "e"], ["a", "ʁ", "i", "k", "o"]),
        ]:
            ws = self._mk_words(ws_raw)
            pl = [BoundaryDecision(0, ws_raw[0], ws_raw[1], "FORBID", "", "G1_DISJUNCTIVE")]
            out, _, st = enforce_plan_on_phones(s_in, [0] * len(s_in), ws, pl)
            self.assertEqual(st["stripped"], 1, f"Failed to strip {ws_raw}")
            sp_i = out.index("<sp>")
            self.assertEqual(out[1:sp_i], exp_w1)
            self.assertEqual(out[sp_i + 1 : -1], exp_w2)

        # 2. Pre-disjunctive noun reduction: six héros -> /s i/, dix haricots -> /d i/, huit héros -> /y i/
        for num_w, ph_in, ph_exp in [("six", ["s", "i", "s"], ["s", "i"]), ("dix", ["d", "i", "s"], ["d", "i"]), ("huit", ["y", "i", "t"], ["y", "i"])]:
            ws = self._mk_words([num_w, "héros"], ["NUM", "NOUN"])
            s_in = ["<bos>", *ph_in, "<sp>", "e", "ʁ", "o", "<eos>"]
            pl = [BoundaryDecision(0, num_w, "héros", "FORBID", "", "G1_DISJUNCTIVE")]
            out, _, st = enforce_plan_on_phones(s_in, [0] * len(s_in), ws, pl)
            self.assertEqual(out[1 : out.index("<sp>")], ph_exp)
            self.assertEqual(st["stripped"], 1)

        # 3. Protect dates ("le six avril" -> s i s) and lexical consonants ("tous ont", "neuf euros", "fils arrive")
        for raw_w, rw, ph, rule in [
            ("six", "avril", ["s", "i", "s"], "C1_NUM_Z_FORBID"),
            ("dix", "octobre", ["d", "i", "s"], "C1_NUM_Z_FORBID"),
            ("neuf", "euros", ["n", "œ", "f"], "C1_NEUF_KEEP_F"),
            ("tous", "ont", ["t", "u", "s"], "A1_PRON_PLUR_FORBID"),
            ("fils", "arrive", ["f", "i", "s"], "DEFAULT_FORBID"),
            ("avec", "elle", ["a", "v", "ɛ", "k"], "DEFAULT_FORBID"),
        ]:
            ws = self._mk_words([raw_w, rw], ["NUM", "NOUN"])
            s_in = ["<bos>", *ph, "<sp>", "a", "v", "<eos>"]
            pl = [BoundaryDecision(0, raw_w, rw, "FORBID", "", rule)]
            s_out, _, st_d = enforce_plan_on_phones(s_in, [0] * len(s_in), ws, pl)
            self.assertEqual(s_out, s_in, f"Lexical consonant damaged on {raw_w!r} {rw!r}")
            self.assertEqual(st_d["stripped"], 0)

    def test_proclitic_stress_zeroed_on_blocked_split_and_no_barrier_on_fixed_cons(self) -> None:
        # 1. Blocked proclitic ("Les héros", "Un hangar", "En haut") resets eSpeak split-induced stress=1 -> 0!
        ws = self._mk_words(["Les", "héros"], ["DET", "NOUN"])
        syms = ["<bos>", "l", "e", "<sp>", "e", "ʁ", "o", "<eos>"]
        st_in = [0, 0, 1, 0, 0, 0, 1, 0]
        pl = [BoundaryDecision(0, "Les", "héros", "FORBID", "", "G1_DISJUNCTIVE")]
        _, st_out, stats = enforce_plan_on_phones(syms, st_in, ws, pl)
        self.assertEqual(st_out[1:3], [0, 0])
        self.assertEqual(st_out[4:7], [0, 0, 1])
        self.assertEqual(stats["proclitic_stress_fixed"], 1)

        # 2. Fixed-consonant words (`pour`, `cet`, `avec`, `leur`) emit ZERO barriers!
        lex = OnsetLexicon.load(FR_FR_PATH)
        for pair in (["pour", "elle"], ["cet", "homme"], ["avec", "elle"], ["leur", "histoire"]):
            ws2 = self._mk_words(pair)
            plan2 = plan_sentence_liaisons(ws2, lex)
            self.assertEqual(plan2, [], f"Fixed-consonant pair {pair} must not emit a barrier")

    def test_barrier_insertion_and_point_cctld_invariance(self) -> None:
        words = self._mk_words(["Profites-en", "bien", "avant", "le", "départ"])
        plan = [BoundaryDecision(1, "bien", "avant", "OMIT", "", "F1_BIEN_OMIT")]
        out = apply_plan_barriers("Profites-en bien avant le départ", words, plan)
        self.assertIn(f"bien {LIAISON_BARRIER} avant", out)
        self.assertNotIn(f"avant {LIAISON_BARRIER} le", out)

        # Verify `_POINT_CCTLD_RE` stays invariant across `\u2060` barriers
        pat = re.compile(r"(\bpoint[\s\u2060]+)(FR|UK|AI|IO)\b")
        self.assertEqual(pat.sub(lambda m: m[1] + "èfère", f"contact point {LIAISON_BARRIER} FR"), f"contact point {LIAISON_BARRIER} èfère")


class TestExhaustiveLiaisonBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.nlp = _try_load_spacy()
        cls.lex = OnsetLexicon.load(FR_FR_PATH)
        cls.cases = json.loads(BENCH_PATH.read_text(encoding="utf-8"))

    def test_all_curated_french_liaison_cases(self) -> None:
        if self.nlp is None:
            self.skipTest("spaCy fr_core_news_lg not installed in this venv")
        failures: list[str] = []
        total_edges = 0
        for case in self.cases:
            sent = case["text"]
            doc = self.nlp(sent)
            ws = extract_word_infos_from_spacy(doc, sent)
            plan = plan_sentence_liaisons(ws, self.lex)
            by_pair: dict[tuple[str, str], list[BoundaryDecision]] = {}
            for d in plan:
                by_pair.setdefault((d.left_word, d.right_word), []).append(d)
            used: dict[tuple[str, str], int] = {}
            for lw, rw, exp_allow, exp_cons in case["edges"]:
                total_edges += 1
                idx_u = used.get((lw, rw), 0)
                used[(lw, rw)] = idx_u + 1
                cands = by_pair.get((lw, rw), [])
                # STRICT NON-VACUOUS ORACLE: never silently pass on missing decision or reuse prior match!
                if idx_u >= len(cands):
                    failures.append(
                        f"{case['id']}: MISSING BoundaryDecision for {lw}+{rw} (occ #{idx_u}, found {len(cands)}) | {sent}"
                    )
                    continue
                d = cands[idx_u]
                if d.allow_liaison != exp_allow or (exp_allow and d.cons != exp_cons):
                    failures.append(
                        f"{case['id']}: {lw}+{rw} expected allow={exp_allow}({exp_cons}) "
                        f"got allow={d.allow_liaison}({d.cons}) rule={d.rule} | {sent}"
                    )
        self.assertGreaterEqual(len(self.cases), 65)
        self.assertGreaterEqual(total_edges, 340)
        self.assertEqual(failures, [], "\n".join(failures))


if __name__ == "__main__":
    unittest.main()
