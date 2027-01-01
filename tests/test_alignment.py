import itertools
import unittest
import numpy as np
import torch

from tiny_voca.align import (AlignmentSettings, assemble, ctc_viterbi, detect_numeric_audio_mismatch, frame_energy_db,
                             prune_unpronounced_optional_liaisons, quality, silence_mask, spans_from_states, token_spans)
from tiny_voca.annotate import boundary_offsets, gate, summarize_offsets
from tiny_voca.config import Config
from tiny_voca.data import continuous_pitch
from tiny_voca.prepare import resample_fcpe_to_acoustic_grid
from tiny_voca.refine import banded_viterbi, frame_labels, symbol_class
from tiny_voca.text import SYMBOL_TO_ID, Phonemized

SETTINGS = AlignmentSettings()
HOP, RATE = 256, 24000


def collapse(path, blank=0):
    out, previous = [], blank
    for label in path:
        if label != blank and label != previous:
            out.append(label)
        previous = label
    return out


class AlignmentTests(unittest.TestCase):
    def test_ctc_viterbi_matches_exhaustive_search_and_torchaudio(self):
        rng = np.random.default_rng(3)
        for labels in ([1, 2], [1, 1, 2], [2, 1, 2]):
            log_probs = np.log(rng.dirichlet(np.ones(3), size=7)).astype(np.float32)
            best, best_path = -np.inf, None
            for path in itertools.product(range(3), repeat=7):
                if collapse(path) == labels:
                    score = sum(log_probs[t, s] for t, s in enumerate(path))
                    if score > best:
                        best, best_path = score, path
            states = ctc_viterbi(log_probs, np.array(labels))
            extended = [0 if s % 2 == 0 else labels[s // 2] for s in states]
            self.assertEqual(tuple(extended), best_path)
            # The production path (torchaudio when installed) gives the same emission spans.
            self.assertEqual(token_spans(log_probs, labels), spans_from_states(states, len(labels)))
        with self.assertRaises(ValueError):
            token_spans(np.zeros((2, 3), dtype=np.float32), [1, 1])     # a repeat needs a blank between

    def test_durations_follow_emission_onsets_and_cover_every_frame(self):
        symbols = ("<bos>", "b", "ɔ̃", "<sp>", "ʒ", "u", ",", "<sp>", "t", "u", ".", "<eos>")
        # Emission frames (20 ms each) of the six phones; a long gap before "t" holds a pause.
        spans = [(10, 10), (15, 16), (30, 30), (34, 34), (70, 70), (75, 75)]
        frames = 190
        silent = np.zeros(frames, dtype=bool)
        silent[:16] = True          # leading silence
        silent[90:120] = True       # pause after the comma
        silent[170:] = True         # trailing silence
        durations = assemble(symbols, spans, frames, silent, HOP, RATE, SETTINGS)
        self.assertEqual(int(durations.sum()), frames)
        self.assertEqual(len(durations), len(symbols))
        self.assertTrue(all(durations[i] >= 1 for i in (1, 2, 4, 5, 8, 9)))
        self.assertEqual(durations[0], 16)                       # BOS takes the leading silence
        self.assertEqual(durations[3], 0)                        # word boundary without a pause
        self.assertEqual(durations[6], 30)                       # the comma carries the pause, not the <sp> after it
        self.assertEqual(durations[7], 0)
        self.assertEqual(durations[10], 0)                       # final punctuation: EOS owns trailing silence
        self.assertEqual(durations[11], 20)
        # "ɔ̃" starts 19 ms before its first emission frame (15 * 20 ms) and lasts to the next onset.
        start = int(np.ceil((15 * 0.02 + SETTINGS.onset_offset_seconds) * RATE / HOP))
        self.assertEqual(int(durations[:2].sum()), start)
        self.assertEqual(int(durations[:3].sum()), int(np.ceil((30 * 0.02 + SETTINGS.onset_offset_seconds) * RATE / HOP)))

    def test_short_silences_stay_with_phones_and_bad_input_is_rejected(self):
        symbols = ("<bos>", "a", "t", "<sp>", "e", "t", "<eos>")
        spans = [(5, 5), (12, 12), (22, 22), (30, 30)]
        silent = np.zeros(80, dtype=bool)
        silent[28:32] = True                                     # a 4-frame stop closure is not a pause
        durations = assemble(symbols, spans, 80, silent, HOP, RATE, SETTINGS)
        self.assertEqual(durations[3], 0)
        self.assertEqual(int(durations.sum()), 80)
        with self.assertRaises(ValueError):
            assemble(symbols, spans[:-1], 80, silent, HOP, RATE, SETTINGS)
        with self.assertRaises(ValueError):                      # more phones than frames can hold
            assemble(symbols, [(0, 0), (1, 1), (2, 2), (3, 3)], 3, np.zeros(3, dtype=bool), HOP, RATE, SETTINGS)

    def test_energy_silence_detection(self):
        wave = np.zeros(HOP * 100)
        wave[HOP * 30:HOP * 70] = 0.3 * np.sin(np.arange(HOP * 40) * 0.2)
        wave += 1e-4 * np.random.default_rng(0).standard_normal(len(wave))
        level = frame_energy_db(wave, HOP)
        silent, threshold = silence_mask(level, SETTINGS)
        self.assertEqual(len(level), 100)
        self.assertTrue(silent[:28].all() and silent[72:].all())
        self.assertFalse(silent[31:69].any())
        self.assertLess(threshold, -30)

    def test_banded_refinement_moves_boundaries_only_within_the_band(self):
        truth = [6, 9, 5]
        classes = np.repeat([0, 1, 2], truth)
        scores = np.full((20, 3), -5.0)
        scores[np.arange(20), classes] = 0.0
        coarse_starts, coarse_ends = np.array([0, 8, 13]), np.array([8, 13, 20])      # first boundary 2 late, second 2 early
        self.assertEqual(banded_viterbi(scores, coarse_starts, coarse_ends, band=3).tolist(), truth)
        limited = banded_viterbi(scores, coarse_starts, coarse_ends, band=1)
        self.assertEqual(limited.tolist(), [7, 7, 6])                                # moves by at most one frame
        self.assertEqual(int(limited.sum()), 20)
        self.assertEqual(frame_labels(("<bos>", "t", "<sp>", "a"), [2, 1, 0, 3]).tolist(),
                         [symbol_class("<bos>")] * 2 + [symbol_class("t")] + [symbol_class("a")] * 3)

    def test_voicing_probe_measures_boundary_offsets(self):
        symbols = ("<bos>", "s", "i", "t", "<eos>")
        durations = [2, 6, 10, 5, 2]
        voiced = np.zeros(25, dtype=bool)
        voiced[7:19] = True                      # vowel is voiced one frame early and ends one frame late
        found = boundary_offsets(symbols, durations, voiced)
        self.assertEqual(found, {"vowel_to_voiceless": [1], "fricative_to_vowel": [-1]})
        summary = summarize_offsets({"vowel_to_voiceless": [1, 0, None], "fricative_to_vowel": []})
        self.assertEqual(summary["vowel_to_voiceless"]["boundaries"], 3)
        self.assertAlmostEqual(summary["vowel_to_voiceless"]["flip_found"], 0.6667, places=3)
        self.assertEqual(summary["vowel_to_voiceless"]["within_1_frame"], 1.0)

    def test_quality_gate_names_every_reason(self):
        limits = {"max_weak_phone_fraction": 0.25, "min_token_probability": 0.5, "max_phone_frames": 70,
                  "min_vowel_voiced": 0.5, "min_phones_per_second": 4.0, "max_phones_per_second": 30.0}
        good = {"unknown": [], "qc": {"weak_phone_fraction": 0.02, "token_probability_mean": 0.85, "max_phone_frames": 30,
                                      "vowel_voiced": 0.93, "phones_per_second": 12.5}}
        self.assertEqual(gate(good, limits), [])
        bad = {"unknown": ["ʘ"], "qc": {"weak_phone_fraction": 0.4, "token_probability_mean": 0.3, "max_phone_frames": 90,
                                        "vowel_voiced": 0.2, "phones_per_second": 40.0}}
        self.assertEqual(gate(bad, limits), ["unknown_phoneme", "weak_alignment", "low_confidence", "overlong_phone",
                                             "vowels_not_voiced", "implausible_rate"])

    def test_pitch_is_made_continuous_and_octave_errors_are_distrusted(self):
        pitch = torch.tensor([0.0, 0.0, 0.1, 0.1, 0.8, 0.1, 0.1, 0.0, 0.0, 0.3, 0.3, 0.3, 0.0])
        voiced = torch.tensor([0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0.0])
        curve, trusted = continuous_pitch(pitch, voiced)
        self.assertEqual(trusted.tolist(), [0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0])
        torch.testing.assert_close(curve[:7], torch.full((7,), 0.1))             # outlier replaced, start extended
        torch.testing.assert_close(curve[6:10], torch.tensor([0.1, 0.1 + 0.2 / 3, 0.1 + 0.4 / 3, 0.3]))
        self.assertAlmostEqual(float(curve[-1]), 0.3, places=6)
        flat, none = continuous_pitch(torch.zeros(5), torch.zeros(5), default=-0.5)
        self.assertEqual(flat.tolist(), [-0.5] * 5)
        self.assertEqual(float(none.sum()), 0.0)

    def test_ctc_viterbi_handles_over_64_labels_without_int8_overflow(self):
        labels = [1, 2] * 40  # 80 labels -> 161 states (> 127 int8 max!)
        rng = np.random.default_rng(7)
        log_probs = np.log(rng.dirichlet(np.ones(3), size=200)).astype(np.float32)
        states = ctc_viterbi(log_probs, np.array(labels))
        self.assertEqual(len(states), 200)
        self.assertEqual(len(spans_from_states(states, len(labels))), len(labels))

    def test_prune_optional_liaisons_protects_lexical_and_drops_ghosts(self):
        class DummyRec:
            blank = 0
            vocab = {"f": 1, "ʁ": 2, "a": 3, "z": 4, "ɛ": 5, "p": 6, "w": 7, "e": 8, "t": 9}
            def label(self, s): return self.vocab[s]

        # Sentence: "phrase est parfois été" -> "phrase" z is LEXICAL (must stay!), "parfois" z is optional ghost (must drop!).
        syms = ("<bos>", "f", "ʁ", "a", "z", "<sp>", "ɛ", "<sp>", "p", "a", "ʁ", "f", "w", "a", "z", "<sp>", "e", "t", "e", "<eos>")
        ph = Phonemized(syms, tuple(SYMBOL_TO_ID[s] for s in syms), (0,) * len(syms), ())
        # Build log_probs where BOTH z's are absent in audio (to test that lexical "phrase" is STILL protected!)
        seq = [1, 2, 3, 5, 6, 3, 2, 1, 7, 3, 8, 9, 8]  # f ʁ a ɛ p a ʁ f w a e t e (NO z anywhere!)
        T = len(seq) * 3
        lp = np.full((T, 10), -10.0, dtype=np.float32)
        for i, lbl in enumerate(seq):
            lp[i * 3, lbl] = -0.05
            lp[i * 3 + 1, 0] = -0.05
            lp[i * 3 + 2, 0] = -0.05
        # Normalize rows to valid log-probs
        lp -= np.log(np.exp(lp).sum(axis=1, keepdims=True))

        iso = {
            "phrase": ("f", "ʁ", "a", "z"),
            "est": ("ɛ",),
            "parfois": ("p", "a", "ʁ", "f", "w", "a"),
            "été": ("e", "t", "e"),
        }
        updated, dropped = prune_unpronounced_optional_liaisons(
            ph, "phrase est parfois été", lp, DummyRec(), lambda w: iso.get(w),
            max_prob=0.05, min_delta=1.0,
        )
        self.assertEqual(len(dropped), 1)
        self.assertEqual(dropped[0]["word"], "parfois")
        self.assertEqual(dropped[0]["phone"], "z")
        # Lexical z of "phrase" MUST remain in updated symbols!
        self.assertEqual(updated.symbols[:6], ("<bos>", "f", "ʁ", "a", "z", "<sp>"))
        self.assertNotIn(("w", "a", "z", "<sp>"), [updated.symbols[i:i+4] for i in range(len(updated.symbols)-3)])

        # Fail-closed when isolated G2P returns None AND mandatory liaison ("les amis") never dropped
        _, dropped_none = prune_unpronounced_optional_liaisons(
            ph, "phrase est parfois été", lp, DummyRec(), lambda w: None,
            max_prob=0.05, min_delta=1.0,
        )
        self.assertEqual(dropped_none, [])

        class MandatoryRec:
            blank = 0
            vocab = {"l": 1, "e": 2, "z": 3, "a": 4, "m": 5, "i": 6}
            def label(self, s): return self.vocab[s]
        syms_m = ("<bos>", "l", "e", "z", "<sp>", "a", "m", "i", "<eos>")
        ph_m = Phonemized(syms_m, tuple(SYMBOL_TO_ID[s] for s in syms_m), (0,) * len(syms_m), ())
        seq_m = [1, 2, 4, 5, 6]  # no z in audio
        lp_m = np.full((len(seq_m) * 3, 7), -10.0, dtype=np.float32)
        for i, lbl in enumerate(seq_m):
            lp_m[i * 3, lbl] = -0.05; lp_m[i * 3 + 1, 0] = -0.05; lp_m[i * 3 + 2, 0] = -0.05
        lp_m -= np.log(np.exp(lp_m).sum(axis=1, keepdims=True))
        _, dropped_m = prune_unpronounced_optional_liaisons(
            ph_m, "les amis", lp_m, MandatoryRec(), lambda w: ("l", "e") if w == "les" else ("a", "m", "i"),
        )
        self.assertEqual(dropped_m, [])

    def test_fcpe_grid_no_cross_gap_pitch_leak_and_half_frame_center(self):
        cfg = Config()
        # FCPE frame 6 -> 65 ms = 100 Hz; frame 7 -> 75 ms = unvoiced (0); frame 8 -> 85 ms = 400 Hz
        raw = np.zeros(12, dtype=np.float64)
        raw[5] = 100.0
        raw[6] = 100.0
        raw[7] = 0.0
        raw[8] = 400.0
        raw[9] = 400.0
        rms = np.full(12, 0.1, dtype=np.float64)
        # Acoustic frame 6 is at 6 * 256 / 24000 = 64.0 ms (between FCPE frame 5 @ 55 ms and 6 @ 65 ms -> 100 Hz!)
        # Acoustic frame 7 is at 74.67 ms (nearest FCPE frame 7 @ 75 ms is unvoiced -> must stay unvoiced!)
        f0, voiced = resample_fcpe_to_acoustic_grid(raw, 10, 12, rms, cfg, rms_gate=0.005)
        self.assertTrue(bool(voiced[6]))
        self.assertAlmostEqual(float(f0[6]), 100.0, delta=0.5)  # zero bleed from 400 Hz across gap!
        self.assertFalse(bool(voiced[7]))
        self.assertTrue(bool(voiced[8]))
        self.assertAlmostEqual(float(f0[8]), 400.0, delta=0.5)

    def test_assemble_does_not_swallow_speech_between_two_short_dips(self):
        symbols = ("<bos>", "a", "<sp>", "e", "<eos>")
        spans = [(5, 5), (40, 40)]
        frames = 120
        silent = np.zeros(frames, dtype=bool)
        # Two separate 4-frame dips separated by 16 loud speech frames -> total 8 silent frames,
        # but NO contiguous >=7f silence run, so <sp> MUST NOT swallow the 16 speech frames!
        silent[20:24] = True
        silent[40:44] = True
        # Stray interior dip near edge must NOT swallow leading speech into BOS!
        silent[5:7] = True
        durations = assemble(symbols, spans, frames, silent, HOP, RATE, SETTINGS)
        self.assertEqual(int(durations[0]), 0)
        self.assertEqual(int(durations[2]), 0)

    def test_punct_micro_pause_protects_voiceless_stops_and_captures_non_stops(self):
        # 5-frame silence at comma BEFORE non-stop 'l' -> captured by comma!
        syms_ok = ("<bos>", "a", ",", "l", "a", "<eos>")
        spans = [(5, 5), (20, 20), (26, 26)]
        silent = np.zeros(80, dtype=bool)
        silent[24:29] = True
        d_ok = assemble(syms_ok, spans, 80, silent, HOP, RATE, SETTINGS)
        self.assertEqual(int(d_ok[2]), 5)
        # Same 5-frame silence at comma BEFORE voiceless stop 't' OR voiced stop 'd' -> stays with phone!
        for stop in ("t", "d", "ɡ"):
            syms_stop = ("<bos>", "a", ",", stop, "a", "<eos>")
            d_stop = assemble(syms_stop, spans, 80, silent, HOP, RATE, SETTINGS)
            self.assertEqual(int(d_stop[2]), 0)
        # Two separate 2f dips around 2 LOUD speech frames at comma must NOT merge into 4f comma pause!
        sil_dips = np.zeros(80, dtype=bool)
        sil_dips[22:24] = True
        sil_dips[26:28] = True
        lvl = np.full(80, -15.0)
        lvl[22:24] = -60.0
        lvl[26:28] = -60.0
        d_dips = assemble(syms_ok, spans, 80, sil_dips, HOP, RATE, SETTINGS, level_db=lvl)
        self.assertEqual(int(d_dips[2]), 0)

    def test_detect_numeric_audio_mismatch_catches_h00_zero_and_decimal_point(self):
        class NumRec:
            blank = 0
            vocab = {"œ": 1, "ʁ": 2, "z": 3, "e": 4, "o": 5, "v": 6, "i": 7, "ɡ": 8, "y": 9, "l": 10, "p": 11, "w": 12, "ɛ̃": 13, "k": 14}
            def label(self, s): return self.vocab[s]
        # Audio actually says "œ ʁ z e ʁ o", while transcript has standalone "œ ʁ" for "8h00" / "8:00"
        seq = [1, 2, 3, 4, 2, 5]
        lp = np.full((len(seq) * 3, 15), -10.0, dtype=np.float32)
        for i, lbl in enumerate(seq):
            lp[i * 3, lbl] = -0.05; lp[i * 3 + 1, 0] = -0.05; lp[i * 3 + 2, 0] = -0.05
        lp -= np.log(np.exp(lp).sum(axis=1, keepdims=True))
        self.assertEqual(detect_numeric_audio_mismatch("avant 8h00 ?", ("<bos>", "œ", "ʁ", "?", "<eos>"), lp, NumRec()), "h00_zero")
        self.assertEqual(detect_numeric_audio_mismatch("avant 8:00 ?", ("<bos>", "œ", "ʁ", "?", "<eos>"), lp, NumRec()), "h00_zero")
        # Non-standalone "cœur" (k œ ʁ) must NEVER match even if z e ʁ o follows!
        seq_coeur = [14, 1, 2, 3, 4, 2, 5]
        lp_c = np.full((len(seq_coeur) * 3, 15), -10.0, dtype=np.float32)
        for i, lbl in enumerate(seq_coeur):
            lp_c[i * 3, lbl] = -0.05; lp_c[i * 3 + 1, 0] = -0.05; lp_c[i * 3 + 2, 0] = -0.05
        lp_c -= np.log(np.exp(lp_c).sum(axis=1, keepdims=True))
        self.assertIsNone(detect_numeric_audio_mismatch("8h00 cœur", ("<bos>", "k", "œ", "ʁ", "<eos>"), lp_c, NumRec()))
        # Flat blank-heavy log_probs with NO acoustic evidence for 'p w ɛ̃' must NOT false-trigger decimal_point!
        lp_flat = np.full((30, 15), -3.5, dtype=np.float32)
        lp_flat[:, 0] = -0.2
        lp_flat -= np.log(np.exp(lp_flat).sum(axis=1, keepdims=True))
        self.assertIsNone(detect_numeric_audio_mismatch("12,3", ("<bos>", "v", "i", "ʁ", "ɡ", "y", "l", "<eos>"), lp_flat, NumRec()))
        # Tapered final stop followed by 11ms silence (t20=0.054, t10=0.0) must NOT fail abrupt_truncation!
        limits_b4 = {"max_weak_phone_fraction": 0.25, "min_token_probability": 0.5, "max_phone_frames": 55,
                     "min_vowel_voiced": 0.5, "min_phones_per_second": 4.0, "max_phones_per_second": 30.0,
                     "max_tail_rms_50ms": 0.045, "max_tail_rms_20ms": 0.025, "max_tail_rms_20ms_hard": 0.038,
                     "max_tail_rms_10ms_hard": 0.020}
        clean_stop = {"unknown": [], "qc": {"weak_phone_fraction": 0.01, "token_probability_mean": 0.9,
                                            "max_phone_frames": 25, "vowel_voiced": 0.95, "phones_per_second": 12.0,
                                            "trailing_frames": 0, "tail_rms_50ms": 0.034, "tail_rms_20ms": 0.054,
                                            "tail_rms_10ms": 0.0}}
        self.assertEqual(gate(clean_stop, limits_b4), [])

    def test_gate_rejects_abrupt_truncation_and_overlong_silent(self):
        limits = {"max_weak_phone_fraction": 0.25, "min_token_probability": 0.5, "max_phone_frames": 70,
                  "min_vowel_voiced": 0.5, "min_phones_per_second": 4.0, "max_phones_per_second": 30.0,
                  "max_tail_rms_50ms": 0.045, "max_tail_rms_20ms": 0.025, "max_tail_bunched_phones": 4,
                  "reject_overlong_silent": True}
        trunc = {"unknown": [], "qc": {"weak_phone_fraction": 0.01, "token_probability_mean": 0.9, "max_phone_frames": 30,
                                       "vowel_voiced": 0.95, "phones_per_second": 12.0, "trailing_frames": 1,
                                       "tail_rms_50ms": 0.07, "tail_rms_20ms": 0.04, "tail_bunched_phones": 4,
                                       "overlong_silent_phones": 1}}
        self.assertEqual(gate(trunc, limits), ["abrupt_truncation", "tail_bunched_truncation", "overlong_silent_phone"])
        # Quiet intact ending with 4 short phones must NOT fail tail_bunched_truncation!
        quiet_fast = {"unknown": [], "qc": {**trunc["qc"], "trailing_frames": 0, "tail_rms_50ms": 0.01,
                                            "tail_rms_20ms": 0.005, "overlong_silent_phones": 0}}
        self.assertEqual(gate(quiet_fast, limits), [])
        # 10 ms (240 samples) of recorded digital silence at the end stays 0.0 in tail_rms_10ms!
        wave_sil10 = np.concatenate([np.full(2400, 0.1, dtype=np.float32), np.zeros(240, dtype=np.float32)])
        lp = np.log(np.full((10, 3), 1.0 / 3.0, dtype=np.float32))
        q10 = quality(("<bos>", "a", "<eos>"), [0, 10, 0], [(2, 2)], lp, [1], np.ones(10, dtype=bool),
                      np.full(10, -20.0), HOP, RATE, wave=wave_sil10)
        self.assertAlmostEqual(q10["tail_rms_10ms"], 0.0, delta=1e-6)
        wave_sil20 = np.concatenate([np.full(2400, 0.1, dtype=np.float32), np.zeros(480, dtype=np.float32)])
        q_sil = quality(("<bos>", "a", "<eos>"), [0, 10, 0], [(2, 2)], lp, [1], np.ones(10, dtype=bool),
                        np.full(10, -20.0), HOP, RATE, wave=wave_sil20)
        self.assertAlmostEqual(q_sil["tail_rms_20ms"], 0.0, delta=1e-6)

    def test_v11_pause_fixes_stop_before_comma_loud_edge_and_bounded_bridge(self):
        # Fix 1 (non-vacuous!): 5-frame silence strictly inside keep[1]+1..keep[2] AFTER final stop 't'
        # before comma ("huit, alors") stays with 't' (comma duration == 0), while the SAME 5-frame
        # silence after non-stop 'l' IS captured by the comma (comma duration == 5)!
        # spans: (5,5)->keep=10, (10,10)->keep=20, (24,24)->keep=46, so inter-phone region is 21..45.
        spans_ls = [(5, 5), (10, 10), (24, 24)]
        silent = np.zeros(80, dtype=bool)
        silent[26:31] = True  # 5f silence strictly inside 21..45
        d_ls = assemble(("<bos>", "i", "t", ",", "a", "<eos>"), spans_ls, 80, silent, HOP, RATE, SETTINGS)
        self.assertEqual(int(d_ls[3]), 0)
        d_nonstop = assemble(("<bos>", "i", "l", ",", "a", "<eos>"), spans_ls, 80, silent, HOP, RATE, SETTINGS)
        self.assertEqual(int(d_nonstop[3]), 5)

        # Fix 2: loud final burst (gap=2 frames at -10 dB) near EOS must NOT be bridged into EOS!
        syms_eos = ("<bos>", "a", "t", "<eos>")
        spans_eos = [(5, 5), (15, 15)]
        sil_eos = np.zeros(80, dtype=bool)
        sil_eos[45:55] = True   # quiet closure before burst
        sil_eos[57:80] = True   # trailing silence after 2-frame loud burst at 55..57
        lvl_eos = np.full(80, -15.0)
        lvl_eos[45:55] = -60.0
        lvl_eos[55:57] = -10.0  # LOUD final [t] burst!
        lvl_eos[57:80] = -60.0
        d_eos = assemble(syms_eos, spans_eos, 80, sil_eos, HOP, RATE, SETTINGS, level_db=lvl_eos)
        self.assertEqual(int(d_eos[3]), 23)  # ONLY 57..80, never swallowing the loud burst at 55..57!

        # Fix 2b: 15 quiet non-silent frames (> max_quiet_bridge=8) at clip edge before an 8f silence run
        # MUST NOT be absorbed into BOS (bounded edge entry)!
        syms_edge = ("<bos>", "a", "t", "<eos>")
        spans_edge = [(25, 25), (35, 35)]  # keep[0] ~ 48
        sil_edge = np.zeros(100, dtype=bool)
        sil_edge[15:23] = True  # 8f silence preceded by 15 quiet non-silent frames 0..15!
        lvl_edge = np.full(100, -10.0)
        lvl_edge[0:15] = -32.0  # quiet (< -28 dB ceiling) but 15 frames > max_quiet_bridge=8
        lvl_edge[15:23] = -60.0
        d_edge = assemble(syms_edge, spans_edge, 100, sil_edge, HOP, RATE, SETTINGS, level_db=lvl_edge)
        self.assertEqual(int(d_edge[0]), 0)

        # Fix 3: two 7f silent runs separated by a 12-frame quiet stretch (> max_quiet_bridge=8) must NOT merge!
        syms_br = ("<bos>", "a", "<sp>", "e", "<eos>")
        spans_br = [(5, 5), (50, 50)]
        sil_br = np.zeros(120, dtype=bool)
        sil_br[20:27] = True   # 7f valid silent run
        sil_br[39:46] = True   # 7f silent run 12 frames away
        lvl_br = np.full(120, -10.0)
        lvl_br[20:27] = -60.0
        lvl_br[27:39] = -32.0  # quiet (< -28 dB ceiling) but 12 frames long (> 8 cap)
        lvl_br[39:46] = -60.0
        d_br = assemble(syms_br, spans_br, 120, sil_br, HOP, RATE, SETTINGS, level_db=lvl_br)
        self.assertEqual(int(d_br[2]), 7)  # Picks ONE 7f span instead of merging 26f across 12f gap!

    def test_v11_codex_p1_p2_regression_suite(self):
        from tiny_voca.align_lattice import (
            _map_orth_to_pwords, build_pooled_emissions, detect_unexplained_divergences,
            resolve_pronunciation_lattice, rules_fingerprint,
        )

        class FullRec:
            blank = 0
            vocabulary = {
                "<pad>": 0, "y": 1, "i": 2, "t": 3, "d": 4, "ɑ̃": 5, "l": 6, "e": 7, "z": 8, "s": 9,
                "a": 10, "m": 11, "ʁ": 12, "o": 13, "u": 14, "ɔ̃": 15, "n": 16, "p": 17, "ɔ": 18,
                "ɛ": 19, "v": 20, "k": 21, "td": 22, "tː": 23,
            }
            def label(self, s): return self.vocabulary[s]

        rec = FullRec()

        def make_lp(phone_seq, repeats=1):
            T = len(phone_seq) * (repeats + 2) + 4
            lp = np.full((T, len(rec.vocabulary)), -10.0, dtype=np.float32)
            lp[:, 0] = -0.05
            pos = 2
            for ph in phone_seq:
                for _ in range(repeats):
                    lp[pos, :] = -10.0
                    lp[pos, rec.label(ph)] = -0.05
                    pos += 1
                pos += 2
            lp -= np.log(np.exp(lp).sum(axis=1, keepdims=True))
            return lp

        # P1 #1: "huit ans" uses inventory /y/ (zero KeyError!) and inserts spoken /t/.
        syms_huit = ("<bos>", "y", "i", "<sp>", "ɑ̃", "<eos>")
        ph_huit = Phonemized(syms_huit, tuple(SYMBOL_TO_ID[s] for s in syms_huit), (0, 0, 1, 0, 2, 0), ())
        upd_h, info_h = resolve_pronunciation_lattice(ph_huit, "huit ans", make_lp(["y", "i", "t", "ɑ̃"]), rec)
        self.assertEqual(info_h["reject_reasons"], [])
        self.assertEqual(upd_h.symbols, ("<bos>", "y", "i", "t", "<sp>", "ɑ̃", "<eos>"))

        # P1 #2a: "les amis" where G2P baseline ITSELF omitted /z/ + audio has NO /z/ -> MUST reject missing_obligatory_liaison!
        syms_la_no_z = ("<bos>", "l", "e", "<sp>", "a", "m", "i", "<eos>")
        ph_la_no_z = Phonemized(syms_la_no_z, tuple(SYMBOL_TO_ID[s] for s in syms_la_no_z), (0,) * len(syms_la_no_z), ())
        _, info_la_no_z = resolve_pronunciation_lattice(
            ph_la_no_z, "les amis", make_lp(["l", "e", "a", "m", "i"]), rec,
            isolated_phones_fn=lambda w: {"les": ("l", "e"), "amis": ("a", "m", "i")}.get(w),
        )
        self.assertIn("missing_obligatory_liaison", info_la_no_z["reject_reasons"])

        # P1 #2b: "les héros" (h-aspiré disjunctive right word) -> NOT obligatory and NEVER inserts /z/!
        syms_lh = ("<bos>", "l", "e", "<sp>", "e", "ʁ", "o", "<eos>")
        ph_lh = Phonemized(syms_lh, tuple(SYMBOL_TO_ID[s] for s in syms_lh), (0,) * len(syms_lh), ())
        upd_lh, info_lh = resolve_pronunciation_lattice(
            ph_lh, "les héros", make_lp(["l", "e", "e", "ʁ", "o"]), rec,
            isolated_phones_fn=lambda w: {"les": ("l", "e"), "héros": ("e", "ʁ", "o")}.get(w),
        )
        self.assertEqual(info_lh["reject_reasons"], [])
        self.assertEqual(upd_lh.symbols, syms_lh)

        # P1 #3: "tous amis" starting from baseline /tu/ + audio /tuz/ -> resolves cleanly to /tuz/ via 2-stage!
        syms_tu0 = ("<bos>", "t", "u", "<sp>", "a", "m", "i", "<eos>")
        ph_tu0 = Phonemized(syms_tu0, tuple(SYMBOL_TO_ID[s] for s in syms_tu0), (0, 0, 1, 0, 0, 0, 2, 0), ())
        upd_tu0, info_tu0 = resolve_pronunciation_lattice(ph_tu0, "tous amis", make_lp(["t", "u", "z", "a", "m", "i"]), rec)
        self.assertEqual(info_tu0["reject_reasons"], [])
        self.assertEqual(upd_tu0.symbols, ("<bos>", "t", "u", "z", "<sp>", "a", "m", "i", "<eos>"))

        # Smoke fix: "son ami" (s ɔ̃ n) -> single present variant, zero sɔ̃n-vs-sɔn self-competition!
        syms_son = ("<bos>", "s", "ɔ̃", "n", "<sp>", "a", "m", "i", "<eos>")
        ph_son = Phonemized(syms_son, tuple(SYMBOL_TO_ID[s] for s in syms_son), (0,) * len(syms_son), ())
        upd_son, info_son = resolve_pronunciation_lattice(ph_son, "son ami", make_lp(["s", "ɔ̃", "n", "a", "m", "i"]), rec)
        self.assertEqual(info_son["reject_reasons"], [])
        self.assertEqual(upd_son.symbols, syms_son)

        # P1 #4: mixed hyphen/apostrophe splits ("l'ami porte-monnaie arrive" AND Codex's
        # "l'ami abat-jour arc-en-ciel" where only one compound splits!) -> zero shift!
        syms_pm = ("<bos>", "l", "<sp>", "a", "m", "i", "<sp>", "p", "ɔ", "ʁ", "t", "m", "ɔ", "n", "ɛ", "<sp>", "a", "ʁ", "i", "v", "<eos>")
        pws = [(1, 2), (3, 6), (7, 15), (16, 20)]
        mapped, ok = _map_orth_to_pwords("l'ami porte-monnaie arrive", syms_pm, pws)
        self.assertTrue(ok)
        self.assertEqual(mapped, ["l", "ami", "porte-monnaie", "arrive"])

        syms_mix = ("<bos>", "l", "a", "m", "i", "<sp>", "a", "b", "a", "<sp>", "ʒ", "u", "ʁ", "<sp>", "a", "ʁ", "k", "ɑ̃", "s", "j", "ɛ", "l", "<eos>")
        pws_mix = [(1, 5), (6, 9), (10, 13), (14, 22)]
        mapped_mix, ok_mix = _map_orth_to_pwords("l'ami abat-jour arc-en-ciel", syms_mix, pws_mix)
        self.assertTrue(ok_mix)
        self.assertEqual(mapped_mix, ["l'ami", "abat", "jour", "arc-en-ciel"])

        # P1 (round 2) #1: "six amis" with /sis ami/ (wrong consonant /s/ instead of /z/) -> rejected!
        # And "six héros" (disjunctive h-aspiré) -> NEVER inserts /z/!
        syms_six_a = ("<bos>", "s", "i", "<sp>", "a", "m", "i", "<eos>")
        ph_six_a = Phonemized(syms_six_a, tuple(SYMBOL_TO_ID[s] for s in syms_six_a), (0,) * len(syms_six_a), ())
        _, info_six_s = resolve_pronunciation_lattice(ph_six_a, "six amis", make_lp(["s", "i", "s", "a", "m", "i"]), rec)
        self.assertIn("missing_obligatory_liaison", info_six_s["reject_reasons"])

        syms_six_h = ("<bos>", "s", "i", "<sp>", "e", "ʁ", "o", "<eos>")
        ph_six_h = Phonemized(syms_six_h, tuple(SYMBOL_TO_ID[s] for s in syms_six_h), (0,) * len(syms_six_h), ())
        upd_six_h, info_six_h = resolve_pronunciation_lattice(ph_six_h, "six héros", make_lp(["s", "i", "z", "e", "ʁ", "o"]), rec)
        self.assertEqual(upd_six_h.symbols, syms_six_h)  # NEVER inserts /z/ before h-aspiré!
        res_six_h_div = detect_unexplained_divergences(upd_six_h.symbols, make_lp(["s", "i", "z", "e", "ʁ", "o"]), rec)
        self.assertIn("unexplained_consonant", res_six_h_div["reject_reasons"])

        # P1 (round 2) #2a: Obligatory liaison posterior check is symmetric regardless of G2P baseline!
        # Construct emissions where /z/ has margin > 3.5 across multiple frames but mean posterior ~ 0.10 (< 0.25).
        lp_lowp = np.full((18, len(rec.vocabulary)), -12.0, dtype=np.float64)
        lp_lowp[:, 0] = -0.02
        for pos, ph_ch in [(1, "l"), (3, "e"), (11, "a"), (13, "m"), (15, "i")]:
            lp_lowp[pos, :] = -12.0; lp_lowp[pos, rec.label(ph_ch)] = -0.02
        # 3 frames of weak /z/ (p ~ 0.10) vs blank (p ~ 0.01) vs noise on 'k' (p ~ 0.89): /z/ beats blank by ~2.3/frame -> margin ~6.9, p_z ~0.10!
        for pos in (6, 7, 8):
            lp_lowp[pos, :] = -12.0
            lp_lowp[pos, rec.label("k")] = np.log(0.89)
            lp_lowp[pos, rec.label("z")] = np.log(0.10)
            lp_lowp[pos, 0] = np.log(0.01)
        lp_lowp -= np.logaddexp.reduce(lp_lowp, axis=1, keepdims=True)
        syms_la_with_z = ("<bos>", "l", "e", "z", "<sp>", "a", "m", "i", "<eos>")
        ph_la_with_z = Phonemized(syms_la_with_z, tuple(SYMBOL_TO_ID[s] for s in syms_la_with_z), (0,) * len(syms_la_with_z), ())
        iso_la = lambda w: {"les": ("l", "e"), "amis": ("a", "m", "i")}.get(w)
        _, info_low_with = resolve_pronunciation_lattice(ph_la_with_z, "les amis", lp_lowp, rec, isolated_phones_fn=iso_la)
        _, info_low_without = resolve_pronunciation_lattice(ph_la_no_z, "les amis", lp_lowp, rec, isolated_phones_fn=iso_la)
        self.assertIn("liaison_ambiguous", info_low_with["reject_reasons"])
        self.assertIn("liaison_ambiguous", info_low_without["reject_reasons"])

        # P1 (round 2) #2b: "aucun ami" with Parisian merged /okɛ̃/ baseline & no /n/ -> rejected!
        syms_aucun = ("<bos>", "o", "k", "ɛ̃", "<sp>", "a", "m", "i", "<eos>")
        ph_aucun = Phonemized(syms_aucun, tuple(SYMBOL_TO_ID[s] for s in syms_aucun), (0,) * len(syms_aucun), ())
        # Add ɛ̃ to a tiny extended vocab for this check
        class AucunRec(FullRec):
            vocabulary = {**FullRec.vocabulary, "ɛ̃": 24, "œ̃": 25, "œ": 26}
        rec_a = AucunRec()
        lp_auc = np.full((22, len(rec_a.vocabulary)), -10.0, dtype=np.float32)
        lp_auc[:, 0] = -0.05
        for idx_p, ch in enumerate(["o", "k", "ɛ̃", "a", "m", "i"]):
            lp_auc[idx_p * 3 + 2, :] = -10.0; lp_auc[idx_p * 3 + 2, rec_a.label(ch)] = -0.05
        lp_auc -= np.log(np.exp(lp_auc).sum(axis=1, keepdims=True))
        _, info_auc = resolve_pronunciation_lattice(ph_aucun, "aucun ami", lp_auc, rec_a)
        self.assertIn("missing_obligatory_liaison", info_auc["reject_reasons"])

        # P1 #5 + P1 (round 2) #3 + P2 (non-vacuous d=4 test!):
        # Leading /t a/, trailing /a t/, distinct repeat /t blank t a/ vs /t a/, AND a 4-frame /t/
        # where each frame only gains ~1.74 nats over blank (so d=1/2/3 ALL fail < 6.5, only d>=4 catches!).
        syms_1 = ("<bos>", "a", "<eos>")
        res_lead = detect_unexplained_divergences(syms_1, make_lp(["t", "a"]), rec)
        self.assertIn("unexplained_consonant", res_lead["reject_reasons"])
        self.assertEqual(res_lead["insertions"][0]["gap"], 0)

        res_trail = detect_unexplained_divergences(syms_1, make_lp(["a", "t"]), rec)
        self.assertIn("unexplained_consonant", res_trail["reject_reasons"])
        self.assertEqual(res_trail["insertions"][0]["gap"], 1)

        syms_ta = ("<bos>", "t", "a", "<eos>")
        res_rep = detect_unexplained_divergences(syms_ta, make_lp(["t", "t", "a"]), rec)
        self.assertIn("unexplained_consonant", res_rep["reject_reasons"])

        syms_aa = ("<bos>", "a", "a", "<eos>")
        lp_4t = np.full((20, len(rec.vocabulary)), -12.0, dtype=np.float64)
        lp_4t[:, 0] = -0.02
        lp_4t[2, :] = -12.0; lp_4t[2, rec.label("a")] = -0.02
        for pos in (7, 8, 9, 10):
            lp_4t[pos, :] = -12.0
            lp_4t[pos, rec.label("t")] = np.log(0.85)  # +1.735 nats/frame vs blank!
            lp_4t[pos, 0] = np.log(0.15)              # 1f=1.74, 2f=3.47, 3f=5.20 (<6.5), 4f=6.94 (>=6.5)!
        lp_4t[15, :] = -12.0; lp_4t[15, rec.label("a")] = -0.02
        lp_4t -= np.logaddexp.reduce(lp_4t, axis=1, keepdims=True)
        res_4t = detect_unexplained_divergences(syms_aa, lp_4t, rec)
        self.assertIn("unexplained_consonant", res_4t["reject_reasons"])
        self.assertGreaterEqual(res_4t["insertions"][0]["gain"], 6.5)
        self.assertLess(res_4t["insertions"][0]["gain"], 7.2)

        # P2: Pooling all -inf row produces -inf (no NaN), excludes multi-base 'td', includes 'tː', rejects NaN/+inf!
        lp_inf = np.full((4, len(rec.vocabulary)), -np.inf, dtype=np.float64)
        lp_inf[:, 0] = 0.0
        lp_inf[1, rec.label("td")] = -0.1  # multi-base token must NOT leak into T class!
        lp_inf[2, rec.label("tː")] = -0.2  # single-base diacritic variant MUST pool into T class!
        lp_p, cls_p = build_pooled_emissions(lp_inf, rec)
        self.assertFalse(np.isnan(lp_p).any())
        self.assertEqual(cls_p["T"][0], -np.inf)
        self.assertEqual(cls_p["T"][1], -np.inf)
        self.assertAlmostEqual(float(cls_p["T"][2]), -0.2, places=6)
        lp_nan = lp_inf.copy(); lp_nan[0, 0] = np.nan
        with self.assertRaises(ValueError):
            build_pooled_emissions(lp_nan, rec)

        # P2: speech_in_pause rejects 2 CONSECUTIVE hits at 12.5 ms centers, passes 2 SCATTERED hits!
        syms_sp = ("<bos>", "a", "<sp>", "a", "<eos>")
        lp_scat = np.full((50, len(rec.vocabulary)), -10.0, dtype=np.float32)
        lp_scat[:, 0] = -0.05
        lp_scat[4, :] = -10.0; lp_scat[4, rec.label("a")] = -0.05
        # Pause occupies acoustic frames 20..60 (~213..640 ms -> CTC centers 11..30)
        lp_scat[15, :] = -10.0; lp_scat[15, rec.label("t")] = -0.05
        lp_scat[20, :] = -10.0; lp_scat[20, rec.label("t")] = -0.05  # scattered (gap of 4 frames)
        lp_scat[42, :] = -10.0; lp_scat[42, rec.label("a")] = -0.05
        lp_scat -= np.log(np.exp(lp_scat).sum(axis=1, keepdims=True))
        res_scat = detect_unexplained_divergences(syms_sp, lp_scat, rec, durations=[0, 20, 40, 20, 0])
        self.assertNotIn("speech_in_pause", res_scat["reject_reasons"])

        lp_consec = lp_scat.copy()
        lp_consec[16, :] = -10.0; lp_consec[16, rec.label("t")] = -0.05  # consecutive at 15, 16!
        lp_consec -= np.log(np.exp(lp_consec).sum(axis=1, keepdims=True))
        res_consec = detect_unexplained_divergences(syms_sp, lp_consec, rec, durations=[0, 20, 40, 20, 0])
        self.assertIn("speech_in_pause", res_consec["reject_reasons"])

        # P2: rules_fingerprint changes when any rule, word list, onset table, or threshold changes!
        from unittest import mock
        import tiny_voca.align_lattice as al_mod
        fp = rules_fingerprint()
        self.assertEqual(len(fp), 16)
        self.assertEqual(fp, rules_fingerprint())
        with mock.patch.object(al_mod, "DEFAULT_TAU_ABSENT", 1.5):
            self.assertNotEqual(rules_fingerprint(), fp)
        with mock.patch.object(al_mod, "DEFAULT_TAU_INSERT_HIGH", 7.0):
            self.assertNotEqual(rules_fingerprint(), fp)
        with mock.patch.object(al_mod, "NEVER_LIAISON_WORDS", frozenset({"et", "ou"})):
            self.assertNotEqual(rules_fingerprint(), fp)
        with mock.patch.object(al_mod, "_SPELLED_LETTER_ONSET", {**al_mod._SPELLED_LETTER_ONSET, "r": frozenset(("ʁ",))}):
            self.assertNotEqual(rules_fingerprint(), fp)

        # Round-3 Codex + Claude Opus P1 regressions!
        # 1. Date preservation: "le six avril" with /sis/ is standard French (NOT missing obligatory /z/)!
        syms_6avr = ("<bos>", "l", "ə", "<sp>", "s", "i", "s", "<sp>", "a", "v", "ʁ", "i", "l", "<eos>")
        ph_6avr = Phonemized(syms_6avr, tuple(SYMBOL_TO_ID[s] for s in syms_6avr), (0,) * len(syms_6avr), ())
        class R3Rec(AucunRec):
            vocabulary = {**AucunRec.vocabulary, "ə": 27, "ɔ̃": 15, "w": 28, "ɑ̃": 5}
        rec3 = R3Rec()

        def make_lp3(seq):
            T = len(seq) * 3 + 4
            lp = np.full((T, len(rec3.vocabulary)), -10.0, dtype=np.float32)
            lp[:, 0] = -0.05
            for idx_p, ch in enumerate(seq):
                lp[idx_p * 3 + 2, :] = -10.0; lp[idx_p * 3 + 2, rec3.label(ch)] = -0.05
            lp -= np.log(np.exp(lp).sum(axis=1, keepdims=True))
            return lp

        upd_6a, info_6a = resolve_pronunciation_lattice(ph_6avr, "le six avril", make_lp3(["l", "ə", "s", "i", "s", "a", "v", "ʁ", "i", "l"]), rec3)
        self.assertEqual(info_6a["reject_reasons"], [])
        self.assertEqual(upd_6a.symbols, syms_6avr)

        # 2. "les hommes" without /z/ when G2P omits it -> STILL rejected as missing_obligatory_liaison (NOT h-aspiré)!
        syms_lhom = ("<bos>", "l", "e", "<sp>", "ɔ", "m", "<eos>")
        ph_lhom = Phonemized(syms_lhom, tuple(SYMBOL_TO_ID[s] for s in syms_lhom), (0,) * len(syms_lhom), ())
        _, info_lhom = resolve_pronunciation_lattice(ph_lhom, "les hommes", make_lp3(["l", "e", "ɔ", "m"]), rec3)
        self.assertIn("missing_obligatory_liaison", info_lhom["reject_reasons"])

        # 3. "six héros" with baseline AND audio /siz eʁo/ -> REJECTED as forbidden_liaison_spoken!
        syms_6h_z = ("<bos>", "s", "i", "z", "<sp>", "e", "ʁ", "o", "<eos>")
        ph_6h_z = Phonemized(syms_6h_z, tuple(SYMBOL_TO_ID[s] for s in syms_6h_z), (0,) * len(syms_6h_z), ())
        _, info_6h_z = resolve_pronunciation_lattice(ph_6h_z, "six héros", make_lp3(["s", "i", "z", "e", "ʁ", "o"]), rec3)
        self.assertIn("forbidden_liaison_spoken", info_6h_z["reject_reasons"])

        # 4. "aucun ami" with unmatched oral /okœ/ baseline and audio without /n/ -> STILL rejected!
        syms_auc_oral = ("<bos>", "o", "k", "œ", "<sp>", "a", "m", "i", "<eos>")
        ph_auc_oral = Phonemized(syms_auc_oral, tuple(SYMBOL_TO_ID[s] for s in syms_auc_oral), (0,) * len(syms_auc_oral), ())
        _, info_auc_oral = resolve_pronunciation_lattice(ph_auc_oral, "aucun ami", make_lp3(["o", "k", "œ", "a", "m", "i"]), rec3)
        self.assertIn("missing_obligatory_liaison", info_auc_oral["reject_reasons"])

        # 5. "Le RER arrive" (ALL-CAPS spelled acronym containing vowel E) -> maps cleanly!
        syms_rer = ("<bos>", "l", "ə", "<sp>", "ɛ", "ʁ", "ə", "ɛ", "ʁ", "<sp>", "a", "ʁ", "i", "v", "<eos>")
        mapped_rer, ok_rer = _map_orth_to_pwords("Le RER arrive", syms_rer, [(1, 3), (4, 9), (10, 14)])
        self.assertTrue(ok_rer)
        self.assertEqual(mapped_rer, ["le", "rer", "arrive"])

        # 6. Claude P1 #1a: "les amis" with G2P /z/ AND isolated_phones_fn returning None -> STILL catches missing /z/!
        _, info_la_iso_none = resolve_pronunciation_lattice(
            ph_la_with_z, "les amis", make_lp3(["l", "e", "a", "m", "i"]), rec3,
            isolated_phones_fn=lambda w: None,
        )
        self.assertIn("missing_obligatory_liaison", info_la_iso_none["reject_reasons"])

        # 7. Claude P1 #1b: elided "qu'ils ont" with G2P /kilz/ and audio /kil ɔ̃/ (no /z/) -> STILL catches missing /z/!
        syms_quils = ("<bos>", "k", "i", "l", "z", "<sp>", "ɔ̃", "<eos>")
        ph_quils = Phonemized(syms_quils, tuple(SYMBOL_TO_ID[s] for s in syms_quils), (0,) * len(syms_quils), ())
        _, info_quils = resolve_pronunciation_lattice(
            ph_quils, "qu'ils ont", make_lp3(["k", "i", "l", "ɔ̃"]), rec3,
            isolated_phones_fn=lambda w: {"ils": ("i", "l"), "ont": ("ɔ̃",)}.get(w),
        )
        self.assertIn("missing_obligatory_liaison", info_quils["reject_reasons"])

        # 8. Claude P1 #2: "plus ou moins" with G2P /plyz/ against audio [plys] AND reverse (/plys/ against [plyz])!
        syms_pom_z = ("<bos>", "p", "l", "y", "z", "<sp>", "u", "<sp>", "m", "w", "ɛ̃", "<eos>")
        ph_pom_z = Phonemized(syms_pom_z, tuple(SYMBOL_TO_ID[s] for s in syms_pom_z), (0,) * len(syms_pom_z), ())
        upd_pom_s, info_pom_s = resolve_pronunciation_lattice(
            ph_pom_z, "plus ou moins", make_lp3(["p", "l", "y", "s", "u", "m", "w", "ɛ̃"]), rec3,
        )
        self.assertEqual(info_pom_s["reject_reasons"], [])
        self.assertEqual(upd_pom_s.symbols, ("<bos>", "p", "l", "y", "s", "<sp>", "u", "<sp>", "m", "w", "ɛ̃", "<eos>"))

        syms_pom_s = ("<bos>", "p", "l", "y", "s", "<sp>", "u", "<sp>", "m", "w", "ɛ̃", "<eos>")
        ph_pom_s = Phonemized(syms_pom_s, tuple(SYMBOL_TO_ID[s] for s in syms_pom_s), (0,) * len(syms_pom_s), ())
        upd_pom_z, info_pom_z = resolve_pronunciation_lattice(
            ph_pom_s, "plus ou moins", make_lp3(["p", "l", "y", "z", "u", "m", "w", "ɛ̃"]), rec3,
        )
        self.assertEqual(info_pom_z["reject_reasons"], [])
        self.assertEqual(upd_pom_z.symbols, ("<bos>", "p", "l", "y", "z", "<sp>", "u", "<sp>", "m", "w", "ɛ̃", "<eos>"))

        # Round-4 Codex P1 + Claude Opus P1 regressions!
        # 9. Codex Round-4 P1: "les héros" with G2P+audio /lez eʁo/ AND iso=None -> REJECTED forbidden_liaison_spoken!
        syms_lh_z = ("<bos>", "l", "e", "z", "<sp>", "e", "ʁ", "o", "<eos>")
        ph_lh_z = Phonemized(syms_lh_z, tuple(SYMBOL_TO_ID[s] for s in syms_lh_z), (0,) * len(syms_lh_z), ())
        _, info_lh_z = resolve_pronunciation_lattice(
            ph_lh_z, "les héros", make_lp3(["l", "e", "z", "e", "ʁ", "o"]), rec3,
            isolated_phones_fn=lambda w: None,
        )
        self.assertIn("forbidden_liaison_spoken", info_lh_z["reject_reasons"])

        # 10. Claude Round-4 P1: h-aspiré/hyphen/plural/y+V ("son hobby", "un haut-lieu", "des hurlements", "les Yankees")
        # MUST be accepted without liaison (zero false missing_obligatory_liaison!), while "les yeux" & "les hommes" stay obligatory!
        class R4Rec(R3Rec):
            vocabulary = {**R3Rec.vocabulary, "b": 29, "j": 30, "ø": 31}
        rec4 = R4Rec()

        def make_lp4(seq):
            T = len(seq) * 3 + 4
            lp = np.full((T, len(rec4.vocabulary)), -10.0, dtype=np.float32)
            lp[:, 0] = -0.05
            for idx_p, ch in enumerate(seq):
                lp[idx_p * 3 + 2, :] = -10.0; lp[idx_p * 3 + 2, rec4.label(ch)] = -0.05
            lp -= np.log(np.exp(lp).sum(axis=1, keepdims=True))
            return lp

        for text_ok, syms_ok in [
            ("son hobby", ("<bos>", "s", "ɔ̃", "<sp>", "ɔ", "b", "i", "<eos>")),
            ("un haut-lieu", ("<bos>", "œ̃", "<sp>", "o", "l", "j", "ø", "<eos>")),
            ("des hurlements", ("<bos>", "d", "e", "<sp>", "y", "ʁ", "l", "ə", "m", "ɑ̃", "<eos>")),
            ("les Yankees", ("<bos>", "l", "e", "<sp>", "j", "ɑ̃", "k", "i", "<eos>")),
        ]:
            ph_ok = Phonemized(syms_ok, tuple(SYMBOL_TO_ID[s] for s in syms_ok), (0,) * len(syms_ok), ())
            phones_ok = [s for s in syms_ok if s in rec4.vocabulary]
            upd_ok, info_ok = resolve_pronunciation_lattice(ph_ok, text_ok, make_lp4(phones_ok), rec4)
            self.assertEqual(info_ok["reject_reasons"], [], msg=f"False reject on {text_ok}: {info_ok}")
            self.assertEqual(upd_ok.symbols, syms_ok)

        # Positive edge-silence first-run capture (even when a longer silence sits further inside!)
        syms_fr = ("<bos>", "a", "t", "<eos>")
        spans_fr = [(30, 30), (45, 45)]  # keep[0] ~ 58
        sil_fr = np.zeros(110, dtype=bool)
        sil_fr[3:11] = True    # 8f silence starting at frame 3 (<= max_quiet_bridge=8)
        sil_fr[25:45] = True   # longer 20f silence further inside (must NOT hide the first-run edge silence!)
        lvl_fr = np.full(110, -10.0)
        lvl_fr[0:3] = -32.0    # 3f quiet breath at edge (< -28 dB ceiling)
        lvl_fr[3:11] = -60.0
        lvl_fr[25:45] = -60.0
        d_fr = assemble(syms_fr, spans_fr, 110, sil_fr, HOP, RATE, SETTINGS, level_db=lvl_fr)
        self.assertEqual(int(d_fr[0]), 11)

    def test_v12_audit_driven_fixes_breaths_tails_names_affricates_and_recovery(self):
        from tiny_voca.align_lattice import (
            _map_orth_to_pwords, detect_unexplained_divergences, resolve_pronunciation_lattice,
        )

        # 1. Pause-breath fix in assemble(): 30 frames of -42 dB inhale breath between a silent period
        # pause and the next phone's wav2vec2 onset MUST go to '.', NOT stretch 'l' to 45 frames!
        syms_b = ("<bos>", "a", ".", "l", "a", "<eos>")
        # spans: 'a' @ 5, 'l' @ 50 (onset ~ 92), 'a' @ 58 (onset ~ 107)
        spans_b = [(5, 5), (50, 50), (58, 58)]
        frames_b = 130
        sil_b = np.zeros(frames_b, dtype=bool)
        sil_b[22:55] = True  # -80 dB pause
        lvl_b = np.full(frames_b, -12.0)
        lvl_b[22:55] = -80.0
        lvl_b[55:92] = -42.0  # 37 frames of audible inhale breath (-42 dB < -30 dB breath_ceiling)!
        d_b = assemble(syms_b, spans_b, frames_b, sil_b, HOP, RATE, SETTINGS, level_db=lvl_b)
        self.assertGreaterEqual(int(d_b[2]), 65)   # '.' absorbs BOTH silence (33f) + breath (~37f)!
        self.assertLessEqual(int(d_b[3]), 20)      # 'l' keeps normal ~15f duration (NOT 52f)!

        # 2. Persistent-energy tail gate: rejects Camille's 0.044/0.035/0.036, passes decay control 0.044/0.027/0.001!
        lim_t = {"max_weak_phone_fraction": 0.25, "min_token_probability": 0.5, "max_phone_frames": 55,
                 "min_vowel_voiced": 0.5, "min_phones_per_second": 4.0, "max_phones_per_second": 30.0,
                 "max_tail_rms_50ms": 0.045, "max_tail_rms_20ms": 0.025, "max_tail_rms_20ms_hard": 0.038,
                 "max_tail_rms_10ms_hard": 0.020, "max_tail_rms_50ms_persistent": 0.025}
        base_qc = {"weak_phone_fraction": 0.01, "token_probability_mean": 0.9, "max_phone_frames": 20,
                   "vowel_voiced": 0.95, "phones_per_second": 12.0, "trailing_frames": 0}
        self.assertIn("abrupt_truncation", gate({"unknown": [], "qc": {**base_qc, "tail_rms_50ms": 0.0446, "tail_rms_20ms": 0.0354, "tail_rms_10ms": 0.0364}}, lim_t))
        self.assertEqual(gate({"unknown": [], "qc": {**base_qc, "tail_rms_50ms": 0.0444, "tail_rms_20ms": 0.0273, "tail_rms_10ms": 0.0012}}, lim_t), [])

        class V12Rec:
            blank = 0
            vocabulary = {
                "<pad>": 0, "a": 1, "v": 2, "ɛ": 3, "k": 4, "e": 5, "d": 6, "o": 7, "s": 8, "z": 9,
                "i": 10, "œ̃": 11, "m": 12, "l": 13, "ɔ̃": 14, "n": 15, "t": 16, "u": 17, "ʃ": 18,
                "ʒ": 19, "ɔ": 20, "tʃ": 21, "dʒ": 22, "ʁ": 23, "ø": 24, "y": 25, "p": 26, "ɑ̃": 27,
            }
            def label(self, s): return self.vocabulary[s]

        rec = V12Rec()

        def make_lp(seq):
            T = len(seq) * 3 + 4
            lp = np.full((T, len(rec.vocabulary)), -10.0, dtype=np.float32)
            lp[:, 0] = -0.05
            for idx_p, ch in enumerate(seq):
                lp[idx_p * 3 + 2, :] = -10.0; lp[idx_p * 3 + 2, rec.label(ch)] = -0.05
            lp -= np.log(np.exp(lp).sum(axis=1, keepdims=True))
            return lp

        # 3. Mid-sentence proper name "avec Eidos Interactive" -> NEVER mislabels voiceless /s/ as French /z/ liaison!
        syms_eid = ("<bos>", "a", "v", "ɛ", "k", "<sp>", "ɛ", "d", "o", "<sp>", "i", "n", "<eos>")
        ph_eid = Phonemized(syms_eid, tuple(SYMBOL_TO_ID[s] for s in syms_eid), (0,) * len(syms_eid), ())
        upd_eid, info_eid = resolve_pronunciation_lattice(ph_eid, "avec Eidos In", make_lp(["a", "v", "ɛ", "k", "ɛ", "d", "o", "s", "i", "n"]), rec)
        self.assertEqual(upd_eid.symbols, syms_eid)  # NO bogus /z/ edit on proper name Eidos!
        self.assertEqual(info_eid["acoustic_edits"], [])

        # 3b. Sentence-initial Latin/Greek -us name ("Bacchus arrive") -> NEVER mislabels /s/ as French /z/ liaison!
        syms_bac = ("<bos>", "b", "a", "k", "y", "<sp>", "a", "ʁ", "i", "v", "<eos>")
        ph_bac = Phonemized(syms_bac, tuple(SYMBOL_TO_ID[s] for s in syms_bac), (0,) * len(syms_bac), ())
        class V12BacRec(V12Rec):
            vocabulary = {**V12Rec.vocabulary, "b": 28}
        rec_b = V12BacRec()
        lp_bac = np.full((34, len(rec_b.vocabulary)), -10.0, dtype=np.float32)
        lp_bac[:, 0] = -0.05
        for idx_p, ch in enumerate(["b", "a", "k", "y", "s", "a", "ʁ", "i", "v"]):
            lp_bac[idx_p * 3 + 2, :] = -10.0; lp_bac[idx_p * 3 + 2, rec_b.label(ch)] = -0.05
        lp_bac -= np.log(np.exp(lp_bac).sum(axis=1, keepdims=True))
        upd_bac, info_bac = resolve_pronunciation_lattice(ph_bac, "Bacchus arrive", lp_bac, rec_b)
        self.assertEqual(upd_bac.symbols, syms_bac)
        self.assertEqual(info_bac["acoustic_edits"], [])

        # 3c. Obligatory -us triggers ("nous avons", "vous avez", "sous un") & compound "vingt-six ans"
        # MUST NOT become unverifiable_obligatory_liaison!
        syms_na = ("<bos>", "n", "u", "z", "<sp>", "a", "v", "ɔ̃", "<eos>")
        ph_na = Phonemized(syms_na, tuple(SYMBOL_TO_ID[s] for s in syms_na), (0,) * len(syms_na), ())
        upd_na, info_na = resolve_pronunciation_lattice(ph_na, "nous avons", make_lp(["n", "u", "z", "a", "v", "ɔ̃"]), rec)
        self.assertEqual(info_na["reject_reasons"], [])
        self.assertEqual(upd_na.symbols, syms_na)

        syms_v6 = ("<bos>", "v", "ɛ", "t", "s", "i", "s", "<sp>", "ɑ̃", "<eos>")
        ph_v6 = Phonemized(syms_v6, tuple(SYMBOL_TO_ID[s] for s in syms_v6), (0,) * len(syms_v6), ())
        upd_v6, info_v6 = resolve_pronunciation_lattice(ph_v6, "vingt-six ans", make_lp(["v", "ɛ", "t", "s", "i", "z", "ɑ̃"]), rec)
        self.assertEqual(info_v6["reject_reasons"], [])
        self.assertEqual(upd_v6.symbols, ("<bos>", "v", "ɛ", "t", "s", "i", "z", "<sp>", "ɑ̃", "<eos>"))

        # 4. "un SMS" (consonant-initial ALL-CAPS acronym) -> clean hiatus ACCEPTED without /n/!
        syms_sms = ("<bos>", "œ̃", "<sp>", "ɛ", "s", "ɛ", "m", "ɛ", "s", "<eos>")
        ph_sms = Phonemized(syms_sms, tuple(SYMBOL_TO_ID[s] for s in syms_sms), (0,) * len(syms_sms), ())
        upd_sms, info_sms = resolve_pronunciation_lattice(ph_sms, "un SMS", make_lp(["œ̃", "ɛ", "s", "ɛ", "m", "ɛ", "s"]), rec)
        self.assertEqual(info_sms["reject_reasons"], [])
        self.assertEqual(upd_sms.symbols, syms_sms)

        # 5. Pronominal non-obligatory ("l'un a", "les leurs ont") -> clean hiatus ACCEPTED!
        syms_lun = ("<bos>", "l", "œ̃", "<sp>", "a", "<eos>")
        ph_lun = Phonemized(syms_lun, tuple(SYMBOL_TO_ID[s] for s in syms_lun), (0,) * len(syms_lun), ())
        _, info_lun = resolve_pronunciation_lattice(ph_lun, "l'un a", make_lp(["l", "œ̃", "a"]), rec)
        self.assertEqual(info_lun["reject_reasons"], [])

        syms_ll = ("<bos>", "l", "e", "<sp>", "l", "ø", "ʁ", "<sp>", "ɔ̃", "<eos>")
        ph_ll = Phonemized(syms_ll, tuple(SYMBOL_TO_ID[s] for s in syms_ll), (0,) * len(syms_ll), ())
        _, info_ll = resolve_pronunciation_lattice(ph_ll, "les leurs ont", make_lp(["l", "e", "l", "ø", "ʁ", "ɔ̃"]), rec)
        self.assertEqual(info_ll["reject_reasons"], [])

        # 6. Compound number "trente-deux euros" missing /z/ -> REJECTED as missing_obligatory_liaison!
        syms_32 = ("<bos>", "t", "ʁ", "ɑ̃", "t", "d", "ø", "<sp>", "ø", "ʁ", "o", "<eos>")
        ph_32 = Phonemized(syms_32, tuple(SYMBOL_TO_ID[s] for s in syms_32), (0,) * len(syms_32), ())
        _, info_32 = resolve_pronunciation_lattice(ph_32, "trente-deux euros", make_lp(["t", "ʁ", "ɑ̃", "t", "d", "ø", "ø", "ʁ", "o"]), rec)
        self.assertIn("missing_obligatory_liaison", info_32["reject_reasons"])

        # 7. Fused "tout le monde" (/tulmɔ̃d/) -> maps cleanly via _PHRASE_MERGES!
        syms_tlm = ("<bos>", "t", "u", "l", "m", "ɔ̃", "d", "<sp>", "a", "<eos>")
        mapped_tlm, ok_tlm = _map_orth_to_pwords("tout le monde a", syms_tlm, [(1, 7), (8, 9)])
        self.assertTrue(ok_tlm)
        self.assertEqual(mapped_tlm, ["tout-le-monde", "a"])

        # 8. Affricate "tchèque" (t ʃ ɛ k) when wav2vec2 emits unified "tʃ" token -> ZERO false unsupported_phone!
        syms_tch = ("<bos>", "t", "ʃ", "ɛ", "k", "<eos>")
        lp_tch = make_lp(["tʃ", "ɛ", "k"])
        sp_tch = token_spans(lp_tch, [rec.label(s) for s in ("t", "ʃ", "ɛ", "k")], 0)
        res_tch = detect_unexplained_divergences(syms_tch, lp_tch, rec, spans=sp_tch)
        self.assertNotIn("unsupported_phone", res_tch["reject_reasons"])

        # 9. Pre-consonant variable coda: "les six qui" with spoken /sis/ -> recovers ("s","i","s") cleanly!
        syms_6k = ("<bos>", "l", "e", "<sp>", "s", "i", "<sp>", "k", "i", "<eos>")
        ph_6k = Phonemized(syms_6k, tuple(SYMBOL_TO_ID[s] for s in syms_6k), (0,) * len(syms_6k), ())
        upd_6k, info_6k = resolve_pronunciation_lattice(ph_6k, "les six qui", make_lp(["l", "e", "s", "i", "s", "k", "i"]), rec)
        self.assertEqual(info_6k["reject_reasons"], [])
        self.assertEqual(upd_6k.symbols, ("<bos>", "l", "e", "<sp>", "s", "i", "s", "<sp>", "k", "i", "<eos>"))

    def test_v11_legacy_pruner_restores_nasal_vowel_on_denasalized_n(self):
        class NRec:
            blank = 0
            vocab = {"m": 1, "w": 2, "a": 3, "j": 4, "ɛ": 5, "ɛ̃": 6, "n": 7, "o": 8}
            def label(self, s): return self.vocab[s]
        # G2P emitted denasalized "mwajɛn" before vowel "o", audio actually said nasal "mwajɛ̃ o" (NO /n/!).
        syms = ("<bos>", "m", "w", "a", "j", "ɛ", "n", "<sp>", "o", "<eos>")
        ph = Phonemized(syms, tuple(SYMBOL_TO_ID[s] for s in syms), (0, 0, 0, 0, 0, 1, 0, 0, 1, 0), ())
        seq = [1, 2, 3, 4, 6, 8]  # m w a j ɛ̃ o
        lp = np.full((len(seq) * 3, 9), -10.0, dtype=np.float32)
        for i, lbl in enumerate(seq):
            lp[i * 3, lbl] = -0.05; lp[i * 3 + 1, 0] = -0.05; lp[i * 3 + 2, 0] = -0.05
        lp -= np.log(np.exp(lp).sum(axis=1, keepdims=True))
        updated, dropped = prune_unpronounced_optional_liaisons(
            ph, "moyen âge", lp, NRec(), lambda w: ("m", "w", "a", "j", "ɛ̃") if w == "moyen" else ("o",),
        )
        self.assertEqual(len(dropped), 1)
        # MUST restore nasal ɛ̃ (NOT leave corrupted oral ɛ)!
        self.assertEqual(updated.symbols, ("<bos>", "m", "w", "a", "j", "ɛ̃", "<sp>", "o", "<eos>"))

    def test_v11_lattice_viterbi_matches_exhaustive_search_on_dag(self):
        from tiny_voca.align_lattice import Slot, Variant, lattice_viterbi
        from tiny_voca.align import ctc_alignment_score

        class TinyRec:
            blank = 0
            vocabulary = {"<pad>": 0, "a": 1, "b": 2, "t": 3, "z": 4}
            def label(self, s): return self.vocabulary[s]

        rec = TinyRec()
        rng = np.random.default_rng(19)
        lp = np.log(rng.dirichlet(np.ones(5), size=11)).astype(np.float64)
        slots = [
            Slot(0, "w0", 0, 1, (Variant(("a",), (0,), "g2p"), Variant(("a", "t"), (0, 0), "liaison_present", "t"))),
            Slot(1, "w1", 1, 2, (Variant(("t",), (0,), "g2p"), Variant(("b",), (0,), "coda"))),
            Slot(2, "w2", 2, 3, (Variant(("a",), (0,), "g2p"), Variant(("a", "z"), (0, 0), "liaison_present", "z"))),
        ]
        # Exhaustive check across all 2*2*2 = 8 combinations (including repeated label 't' across slot 0->1!)
        best_ref, best_ch = -np.inf, None
        for v0 in range(2):
            for v1 in range(2):
                for v2 in range(2):
                    seq = [rec.label(p) for p in slots[0].variants[v0].phones + slots[1].variants[v1].phones + slots[2].variants[v2].phones]
                    sc = ctc_alignment_score(lp, seq, 0)
                    if sc > best_ref:
                        best_ref, best_ch = sc, [v0, v1, v2]
        got_sc, got_ch = lattice_viterbi(lp, slots, rec)
        self.assertAlmostEqual(got_sc, best_ref, places=5)
        self.assertEqual(got_ch, best_ch)
        # Forbidden variant check
        alt_sc, alt_ch = lattice_viterbi(lp, slots, rec, forbidden={0: best_ch[0]})
        self.assertNotEqual(alt_ch[0], best_ch[0])
        self.assertLessEqual(alt_sc, got_sc + 1e-6)

    def test_v11_bidirectional_lattice_insert_prune_obligatory_denasal_and_ambiguous(self):
        from tiny_voca.align_lattice import resolve_pronunciation_lattice

        class FrRec:
            blank = 0
            vocabulary = {
                "<pad>": 0, "p": 1, "a": 2, "z": 3, "s": 4, "ɑ̃": 5, "k": 6, "ɔ": 7, "ʁ": 8,
                "d": 9, "ə": 10, "v": 11, "j": 12, "ɛ̃": 13, "t": 14, "l": 15, "e": 16,
                "m": 17, "w": 18, "ɛ": 19, "n": 20, "i": 21, "o": 22, "ø": 23, "u": 24,
            }
            def label(self, s): return self.vocabulary[s]

        rec = FrRec()

        def make_lp(phone_seq, conf=-0.05):
            T = len(phone_seq) * 3 + 2
            lp = np.full((T, len(rec.vocabulary)), -10.0, dtype=np.float32)
            lp[:, 0] = -0.05
            for i, ph in enumerate(phone_seq):
                lp[i * 3 + 1, :] = -10.0
                lp[i * 3 + 1, rec.label(ph)] = conf
            lp -= np.log(np.exp(lp).sum(axis=1, keepdims=True))
            return lp

        # 1. Insert spoken optional liaison: "pas encore" (G2P omits /z/, audio speaks [z] or voiced-confused [s]!)
        syms = ("<bos>", "p", "a", "<sp>", "ɑ̃", "k", "ɔ", "ʁ", "<eos>")
        ph = Phonemized(syms, tuple(SYMBOL_TO_ID[s] for s in syms), (0, 0, 1, 0, 0, 0, 2, 0, 0), ())
        upd_z, info_z = resolve_pronunciation_lattice(ph, "pas encore", make_lp(["p", "a", "z", "ɑ̃", "k", "ɔ", "ʁ"]), rec)
        self.assertEqual(info_z["reject_reasons"], [])
        self.assertEqual(upd_z.symbols, ("<bos>", "p", "a", "z", "<sp>", "ɑ̃", "k", "ɔ", "ʁ", "<eos>"))
        self.assertEqual(upd_z.stress, (0, 0, 1, 0, 0, 0, 0, 2, 0, 0))  # inserted /z/ has stress=0!
        self.assertEqual(len(info_z["acoustic_edits"]), 1)

        # 2. Clean hiatus "pas encore" (NO [z] in audio) -> unchanged & zero rejects!
        upd_clean, info_clean = resolve_pronunciation_lattice(ph, "pas encore", make_lp(["p", "a", "ɑ̃", "k", "ɔ", "ʁ"]), rec)
        self.assertEqual(info_clean["reject_reasons"], [])
        self.assertEqual(upd_clean.symbols, syms)
        self.assertEqual(info_clean["acoustic_edits"], [])

        # 3. Spoken optional verb liaison "devient alors" (G2P omits /t/, audio speaks [t]) -> inserts /t/!
        syms_dv = ("<bos>", "d", "ə", "v", "j", "ɛ̃", "<sp>", "a", "l", "ɔ", "ʁ", "<eos>")
        ph_dv = Phonemized(syms_dv, tuple(SYMBOL_TO_ID[s] for s in syms_dv), (0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0), ())
        upd_dv, info_dv = resolve_pronunciation_lattice(ph_dv, "devient alors", make_lp(["d", "ə", "v", "j", "ɛ̃", "t", "a", "l", "ɔ", "ʁ"]), rec)
        self.assertEqual(info_dv["reject_reasons"], [])
        self.assertEqual(upd_dv.symbols, ("<bos>", "d", "ə", "v", "j", "ɛ̃", "t", "<sp>", "a", "l", "ɔ", "ʁ", "<eos>"))

        # 4. Atomic denasalization: "moyen âge" (G2P has mwajɛn, audio has nasal mwajɛ̃ without /n/) -> restores ɛ̃!
        syms_my = ("<bos>", "m", "w", "a", "j", "ɛ", "n", "<sp>", "a", "<eos>")
        ph_my = Phonemized(syms_my, tuple(SYMBOL_TO_ID[s] for s in syms_my), (0, 0, 0, 0, 0, 1, 0, 0, 2, 0), ())
        upd_my, info_my = resolve_pronunciation_lattice(ph_my, "moyen âge", make_lp(["m", "w", "a", "j", "ɛ̃", "a"]), rec)
        self.assertEqual(info_my["reject_reasons"], [])
        self.assertEqual(upd_my.symbols, ("<bos>", "m", "w", "a", "j", "ɛ̃", "<sp>", "a", "<eos>"))
        self.assertEqual(upd_my.stress, (0, 0, 0, 0, 0, 1, 0, 2, 0))

        # 5. Missing OBLIGATORY liaison ("les amis" & "les yeux" with NO /z/ in audio) -> REJECTED!
        syms_la = ("<bos>", "l", "e", "z", "<sp>", "a", "m", "i", "<eos>")
        ph_la = Phonemized(syms_la, tuple(SYMBOL_TO_ID[s] for s in syms_la), (0,) * len(syms_la), ())
        iso_la = lambda w: {"les": ("l", "e"), "amis": ("a", "m", "i"), "yeux": ("j", "ø")}.get(w)
        _, info_la = resolve_pronunciation_lattice(ph_la, "les amis", make_lp(["l", "e", "a", "m", "i"]), rec, isolated_phones_fn=iso_la)
        self.assertIn("missing_obligatory_liaison", info_la["reject_reasons"])

        syms_ly = ("<bos>", "l", "e", "z", "<sp>", "j", "ø", "<eos>")
        ph_ly = Phonemized(syms_ly, tuple(SYMBOL_TO_ID[s] for s in syms_ly), (0,) * len(syms_ly), ())
        _, info_ly = resolve_pronunciation_lattice(ph_ly, "les yeux", make_lp(["l", "e", "j", "ø"]), rec, isolated_phones_fn=iso_la)
        self.assertIn("missing_obligatory_liaison", info_ly["reject_reasons"])

        # 6. Ambiguous margin (flat/weak z emission) -> REJECTED as liaison_ambiguous!
        lp_amb = make_lp(["p", "a", "ɑ̃", "k", "ɔ", "ʁ"])
        # Put a borderline z peak at frame 6 (between a and ɑ̃) giving margin ~1 nat (< tau=3.0)
        lp_amb[6, :] = -10.0
        lp_amb[6, rec.blank] = -0.7
        lp_amb[6, rec.label("z")] = -0.7
        lp_amb -= np.log(np.exp(lp_amb).sum(axis=1, keepdims=True))
        _, info_amb = resolve_pronunciation_lattice(ph, "pas encore", lp_amb, rec)
        self.assertIn("liaison_ambiguous", info_amb["reject_reasons"])

        # 7. Word-count mismatch at a liaison boundary -> FAIL CLOSED (word_alignment_ambiguous)!
        _, info_mis = resolve_pronunciation_lattice(ph, "un deux trois quatre", make_lp(["p", "a", "ɑ̃", "k", "ɔ", "ʁ"]), rec)
        self.assertIn("word_alignment_ambiguous", info_mis["reject_reasons"])

        # 8. Lexical voicing contrast ("tous amis": G2P says tuz, audio speaks unvoiced tus) -> unpooled detects tus!
        syms_tu = ("<bos>", "t", "u", "z", "<sp>", "a", "m", "i", "<eos>")
        ph_tu = Phonemized(syms_tu, tuple(SYMBOL_TO_ID[s] for s in syms_tu), (0,) * len(syms_tu), ())
        upd_tu, info_tu = resolve_pronunciation_lattice(ph_tu, "tous amis", make_lp(["t", "u", "s", "a", "m", "i"]), rec)
        self.assertEqual(info_tu["reject_reasons"], [])
        self.assertEqual(upd_tu.symbols, ("<bos>", "t", "u", "s", "<sp>", "a", "m", "i", "<eos>"))

    def test_v11_unexplained_divergence_detector_catches_insertions_glitches_and_ignores_voicing(self):
        from tiny_voca.align_lattice import detect_unexplained_divergences

        class DivRec:
            blank = 0
            vocabulary = {
                "<pad>": 0, "b": 1, "j": 2, "ɛ̃": 3, "a": 4, "v": 5, "ɑ̃": 6,
                "t": 7, "d": 8, "s": 9, "z": 10, "n": 11, "ə": 12, "p": 13,
            }
            def label(self, s): return self.vocabulary[s]

        rec = DivRec()

        def make_lp(phone_seq):
            T = len(phone_seq) * 3 + 4
            lp = np.full((T, len(rec.vocabulary)), -10.0, dtype=np.float32)
            lp[:, 0] = -0.05
            for i, ph in enumerate(phone_seq):
                lp[i * 3 + 2, :] = -10.0
                lp[i * 3 + 2, rec.label(ph)] = -0.05
            lp -= np.log(np.exp(lp).sum(axis=1, keepdims=True))
            return lp

        # 1. Unexplained [t] in "bien avant" (b j ɛ̃ <sp> a v ɑ̃) -> REJECTED!
        syms = ("<bos>", "b", "j", "ɛ̃", "<sp>", "a", "v", "ɑ̃", "<eos>")
        res_bad = detect_unexplained_divergences(syms, make_lp(["b", "j", "ɛ̃", "t", "a", "v", "ɑ̃"]), rec)
        self.assertIn("unexplained_consonant", res_bad["reject_reasons"])

        # 2. Clean "bien avant" -> PASS!
        res_ok = detect_unexplained_divergences(syms, make_lp(["b", "j", "ɛ̃", "a", "v", "ɑ̃"]), rec)
        self.assertEqual(res_ok["reject_reasons"], [])

        # 3. Voicing confusion (label has 't', audio emits 'd'; label has 's', audio emits 'z') -> ZERO false reject!
        syms_v = ("<bos>", "t", "a", "s", "a", "<eos>")
        res_v = detect_unexplained_divergences(syms_v, make_lp(["d", "a", "z", "a"]), rec)
        self.assertEqual(res_v["reject_reasons"], [])

        # 4. Epenthetic nasal between nasal vowel and stop (ɑ̃[n]t) -> EXEMPT (zero false reject)!
        syms_nt = ("<bos>", "ɑ̃", "t", "a", "<eos>")
        res_nt = detect_unexplained_divergences(syms_nt, make_lp(["ɑ̃", "n", "t", "a"]), rec)
        self.assertEqual(res_nt["reject_reasons"], [])

        # 5. Impossible G2P glitch sequences ("ʁjɛ̃ɛ̃", "nnasid") -> caught!
        res_g1 = detect_unexplained_divergences(("<bos>", "j", "ɛ̃", "ɛ̃", "<eos>"), make_lp(["j", "ɛ̃"]), rec)
        self.assertIn("g2p_impossible_sequence", res_g1["reject_reasons"])
        res_g2 = detect_unexplained_divergences(("<bos>", "n", "n", "a", "<eos>"), make_lp(["n", "a"]), rec)
        self.assertIn("g2p_impossible_sequence", res_g2["reject_reasons"])

        # 6. Unsupported extra phone (e.g. extra 'p' absent in audio) -> caught; missing schwa /ə/ -> IGNORED!
        syms_extra = ("<bos>", "b", "a", "p", "v", "a", "<eos>")
        lp_no_p = make_lp(["b", "a", "v", "a"])
        sp_extra = token_spans(lp_no_p, [rec.label(s) for s in ("b", "a", "p", "v", "a")], 0)
        res_ex = detect_unexplained_divergences(syms_extra, lp_no_p, rec, spans=sp_extra)
        self.assertIn("unsupported_phone", res_ex["reject_reasons"])

        syms_schwa = ("<bos>", "b", "ə", "v", "a", "<eos>")
        lp_no_schwa = make_lp(["b", "v", "a"])
        sp_schwa = token_spans(lp_no_schwa, [rec.label(s) for s in ("b", "ə", "v", "a")], 0)
        res_sch = detect_unexplained_divergences(syms_schwa, lp_no_schwa, rec, spans=sp_schwa)
        self.assertEqual(res_sch["reject_reasons"], [])

        # 7. Speech in pause -> caught!
        syms_p = ("<bos>", "b", "a", "<sp>", "v", "a", "<eos>")
        lp_sp = np.full((60, len(rec.vocabulary)), -10.0, dtype=np.float32)
        lp_sp[:, 0] = -0.05
        lp_sp[4, rec.label("b")] = -0.05; lp_sp[7, rec.label("a")] = -0.05
        # Strong sustained [t] frames inside the <sp> pause (acoustic frames 25..65 -> CTC ~13..34)
        lp_sp[20:24, :] = -10.0; lp_sp[20:24, rec.label("t")] = -0.05
        lp_sp[45, rec.label("v")] = -0.05; lp_sp[50, rec.label("a")] = -0.05
        lp_sp -= np.log(np.exp(lp_sp).sum(axis=1, keepdims=True))
        res_sp = detect_unexplained_divergences(syms_p, lp_sp, rec, durations=[0, 12, 13, 40, 15, 20, 0])
        self.assertIn("speech_in_pause", res_sp["reject_reasons"])

    def test_v12_lattice3_compound_six_dix_3x3_proper_names_sites_and_refine_isolation(self):
        from tiny_voca.align import align_utterance
        from tiny_voca.align_lattice import resolve_pronunciation_lattice
        from tiny_voca.annotate import gate, recompute_refined_qc
        from tiny_voca.refine import refine
        from tiny_voca.text import PHONES, VOWEL_SET

        class FullRec:
            blank = 0
            vocabulary = {s: i for i, s in enumerate(("<pad>", *PHONES))}
            def label(self, s): return self.vocabulary[s]
            def __init__(self, lp): self._lp = lp
            def log_probs(self, wave, sample_rate): return self._lp

        def make_lp_full(seq, split_idx=None, split_logits=None):
            T = 3 * len(seq) + 4
            lp = np.full((T, len(FullRec.vocabulary)), -10.0, dtype=np.float32)
            lp[:, 0] = -0.05
            for j, p in enumerate(seq):
                t = 3 * j + 2
                lp[t, :] = -10.0
                if split_idx is not None and j == split_idx and split_logits:
                    for sym_k, val_k in split_logits.items():
                        lp[t, FullRec.vocabulary[sym_k]] = val_k
                else:
                    lp[t, FullRec.vocabulary[p]] = -0.05
            lp -= np.log(np.exp(lp).sum(axis=1, keepdims=True))
            return lp

        cfg = Config()
        settings = AlignmentSettings(bidirectional_liaisons=True, detect_divergences=True)
        limits = dict(
            max_weak_phone_fraction=0.25, min_token_probability=0.5, max_phone_frames=70,
            min_vowel_voiced=0.5, min_phones_per_second=4.0, max_phones_per_second=30.0,
            max_pause_onset_gap_frames=12, reject_overlong_silent=True, require_divergences_checked=True,
        )

        def run_case(text, words, ev_seq, stress_override=None, lp_override=None):
            syms = ("<bos>", *(" <sp> ".join(words).split()), "<eos>")
            stress = stress_override if stress_override is not None else tuple(
                1 if s in VOWEL_SET else 0 for s in syms
            )
            ph = Phonemized(syms, tuple(SYMBOL_TO_ID[s] for s in syms), stress, ())
            lp = lp_override if lp_override is not None else make_lp_full(ev_seq)
            rec = FullRec(lp)
            n = round(len(lp) * 0.02 * cfg.sample_rate / cfg.hop)
            durs, qc, upd, _ = align_utterance(
                rec, ph, np.full(n * cfg.hop, 0.03), np.ones(n), cfg, settings,
                norm_text=text, raw_text=text, return_phonemized=True,
            )
            reasons = gate({"unknown": [], "tokens": upd.ids, "stress": upd.stress, "qc": qc}, limits)
            return upd, qc, reasons, durs

        # 1. Two full 3x3 matrices (G2P Ø/s/z x evidence Ø/s/z) for vingt-six ans & quatre-vingt-dix euros!
        for text, stem, suffix in (
            ("vingt-six ans", "v ɛ t s i", "ɑ̃"),
            ("quatre-vingt-dix euros", "k a t ʁ ə v ɛ̃ d i", "ø ʁ o"),
        ):
            for ev in ("", "s", "z"):
                ev_seq = " ".join(p for p in (stem, ev, suffix) if p).split()
                for g2p_c in ("", "s", "z"):
                    w0 = f"{stem} {g2p_c}".strip()
                    upd, qc, reasons, _ = run_case(text, [w0, suffix], ev_seq)
                    self.assertTrue(qc.get("divergences_checked"))
                    self.assertTrue(qc.get("lattice_sites"))
                    if ev == "z":
                        self.assertEqual(reasons, [], msg=f"{text} g2p={g2p_c!r} ev={ev!r}")
                        self.assertEqual(upd.symbols, ("<bos>", *stem.split(), "z", "<sp>", *suffix.split(), "<eos>"))
                        # Verify vowel stress preserved and inserted/kept 'z' has stress=0
                        for sym_u, st_u in zip(upd.symbols, upd.stress):
                            if sym_u not in VOWEL_SET:
                                self.assertEqual(st_u, 0)
                    else:
                        self.assertIn("lattice:missing_obligatory_liaison", reasons,
                                      msg=f"{text} g2p={g2p_c!r} ev={ev!r} got {reasons}")

        # 2. Ambiguous /s/ vs /z/ near tau_voicing = 2.0 nats (~1.2 nats -> liaison_ambiguous; ~2.8 nats -> decided)
        stem = "v ɛ t s i"
        for g2p_c in ("", "s", "z"):
            w0 = f"{stem} {g2p_c}".strip()
            lp_amb = make_lp_full(["v", "ɛ", "t", "s", "i", "z", "ɑ̃"], split_idx=5, split_logits={"z": -0.3, "s": -1.5})
            _, _, r_amb, _ = run_case("vingt-six ans", [w0, "ɑ̃"], [], lp_override=lp_amb)
            self.assertIn("lattice:liaison_ambiguous", r_amb, msg=f"ambiguous g2p={g2p_c!r}")
            lp_z = make_lp_full(["v", "ɛ", "t", "s", "i", "z", "ɑ̃"], split_idx=5, split_logits={"z": -0.1, "s": -2.9})
            upd_z, _, r_z, _ = run_case("vingt-six ans", [w0, "ɑ̃"], [], lp_override=lp_z)
            self.assertEqual(r_z, [], msg=f"borderline z g2p={g2p_c!r}")
            self.assertIn("z", upd_z.symbols)
            lp_s = make_lp_full(["v", "ɛ", "t", "s", "i", "s", "ɑ̃"], split_idx=5, split_logits={"s": -0.1, "z": -2.9})
            _, _, r_s, _ = run_case("vingt-six ans", [w0, "ɑ̃"], [], lp_override=lp_s)
            self.assertIn("lattice:missing_obligatory_liaison", r_s, msg=f"borderline s g2p={g2p_c!r}")

        # 3. Context exceptions: dates, prepositions, pronominals, acronyms, h-aspiré, pre-consonant, obligatory -us
        # Date "le vingt-six avril" accepts spoken /s/ AND spoken /z/
        upd_da_s, _, r_da_s, _ = run_case("le vingt-six avril", ["l ə", "v ɛ t s i s", "a v ʁ i l"],
                                          "l ə v ɛ t s i s a v ʁ i l".split())
        self.assertEqual(r_da_s, [])
        self.assertEqual(upd_da_s.symbols[4:10], ("v", "ɛ", "t", "s", "i", "s"))
        upd_da_z, _, r_da_z, _ = run_case("le vingt-six avril", ["l ə", "v ɛ t s i s", "a v ʁ i l"],
                                          "l ə v ɛ t s i z a v ʁ i l".split())
        self.assertEqual(r_da_z, [])
        self.assertEqual(upd_da_z.symbols[4:10], ("v", "ɛ", "t", "s", "i", "z"))
        # Standalone numeral before preposition ("vingt-six à", "quatre-vingt-dix en") accepts spoken /s/!
        _, _, r_prep_s, _ = run_case("vingt-six à", ["v ɛ t s i s", "a"], "v ɛ t s i s a".split())
        self.assertEqual(r_prep_s, [])
        _, _, r_prep_en, _ = run_case("quatre-vingt-dix en", ["k a t ʁ ə v ɛ̃ d i s", "ɑ̃"],
                                      "k a t ʁ ə v ɛ̃ d i s ɑ̃".split())
        self.assertEqual(r_prep_en, [])
        # Pre-consonant numeral untouched
        upd_pc, _, r_pc, _ = run_case("vingt-six livres", ["v ɛ t s i", "l i v ʁ"], "v ɛ t s i l i v ʁ".split())
        self.assertEqual(r_pc, [])
        self.assertEqual(upd_pc.symbols[1:6], ("v", "ɛ", "t", "s", "i"))
        # Preserved positive/negative controls: nous avons, vous avez, sous un, chacun de nous, un SMS, les héros
        for text, words, ev_ok, ev_bad in (
            ("nous avons", ["n u", "a v ɔ̃"], "n u z a v ɔ̃", "n u a v ɔ̃"),
            ("vous avez", ["v u", "a v e"], "v u z a v e", "v u a v e"),
            ("sous un", ["s u", "œ̃"], "s u z œ̃", "s u œ̃"),
        ):
            _, _, rok, _ = run_case(text, words, ev_ok.split())
            self.assertEqual(rok, [])
            _, _, rbad, _ = run_case(text, words, ev_bad.split())
            self.assertIn("lattice:missing_obligatory_liaison", rbad)
        _, _, r_cdn, _ = run_case("chacun de nous a", ["ʃ a k œ̃", "d ə", "n u", "a"], "ʃ a k œ̃ d ə n u a".split())
        self.assertEqual(r_cdn, [])
        _, _, r_sms, _ = run_case("un SMS", ["œ̃", "ɛ s ɛ m ɛ s"], "œ̃ ɛ s ɛ m ɛ s".split())
        self.assertEqual(r_sms, [])
        _, _, r_her, _ = run_case("les héros", ["l e z", "e ʁ o"], "l e z e ʁ o".split())
        self.assertIn("lattice:forbidden_liaison_spoken", r_her)

        # 4. Proper names at sentence start, ALL-CAPS, lowercase, mid-sentence + Goddard /d/ vs "Les amis" / "Mais il"
        for text in ("Eidos arrive", "EIDOS arrive", "eidos arrive"):
            upd_e, qc_e, r_e, _ = run_case(text, ["ɛ d o", "a ʁ i v"], "ɛ d o s a ʁ i v".split())
            self.assertNotIn("z", upd_e.symbols, msg=text)
            self.assertIn("lattice:lexical_coda_voicing_mismatch", r_e, msg=text)
            self.assertTrue(qc_e.get("lattice_sites"))
            self.assertLess(qc_e["lattice_sites"][0]["voicing_margin"], -2.0)
        upd_mid, _, r_mid, _ = run_case("avec Eidos arrive", ["a v ɛ k", "ɛ d o", "a ʁ i v"],
                                        "a v ɛ k ɛ d o s a ʁ i v".split())
        self.assertNotIn("z", upd_mid.symbols)
        self.assertIn("divergence:unexplained_consonant", r_mid)
        upd_god, _, r_god, _ = run_case("Goddard est", ["ɡ ɔ d a ʁ", "ɛ"], "ɡ ɔ d a ʁ d ɛ".split())
        self.assertNotIn("t", upd_god.symbols)
        self.assertIn("lattice:lexical_coda_voicing_mismatch", r_god)
        # Preserve sentence-initial French words: "Les amis", "Mais il"
        upd_la, _, r_la, _ = run_case("Les amis", ["l e z", "a m i"], "l e z a m i".split())
        self.assertEqual(r_la, [])
        self.assertIn("z", upd_la.symbols)
        upd_mi, _, r_mi, _ = run_case("Mais il", ["m ɛ", "i l"], "m ɛ z i l".split())
        self.assertEqual(r_mi, [])
        self.assertIn("z", upd_mi.symbols)

        # 5. Multi-site abandonment transparency in qc["lattice_sites"]
        # Site 0 ("Mais il"): spoken /z/ -> proposed_edit! Site 1 ("les amis"): missing /z/ -> rejected!
        upd_ab, qc_ab, r_ab, _ = run_case(
            "Mais il voit les amis",
            ["m ɛ", "i l", "v w a", "l e z", "a m i"],
            "m ɛ z i l v w a l e a m i".split(),
        )
        self.assertIn("lattice:missing_obligatory_liaison", r_ab)
        self.assertEqual(upd_ab.symbols[1:3], ("m", "ɛ"))  # abandoned edit not applied!
        sites_ab = qc_ab["lattice_sites"]
        self.assertEqual(len(sites_ab), 2)
        self.assertIsNotNone(sites_ab[0]["proposed_edit"])
        self.assertIsNone(sites_ab[0]["applied_edit"])
        self.assertTrue(sites_ab[0]["abandoned_due_to_reject"])
        self.assertEqual(sites_ab[0]["word_index"], 0)
        self.assertEqual(sites_ab[1]["word_index"], 3)
        self.assertEqual(sites_ab[1]["outcome"], "missing_obligatory")

        # 6. recompute_refined_qc updates gap, pause_voiced, vowel_voiced, phones_per_second, and speech_in_pause!
        syms_r = ("<bos>", "a", ".", "i", "<eos>")
        d_raw = [0, 20, 35, 20, 0]
        d_ref = [4, 16, 31, 24, 0]  # BOS shifted +4, pause end shifted -4 (from 55 to 51)
        wave_r = np.full(75 * cfg.hop, 0.05, dtype=np.float32)
        voiced_r = np.ones(75, dtype=np.float32)
        voiced_r[20:51] = 0.0  # silent pause unvoiced; frames 51..54 voiced!
        qc_raw = {
            "token_probability_mean": 0.99, "weak_phone_fraction": 0.0,
            "max_pause_onset_gap_frames": 2, "leading_frames": 0, "trailing_frames": 0,
            "phones_per_second": 10.0, "vowel_voiced": 0.9, "pause_voiced": 0.0,
            "divergences_checked": True,
            "_phone_onsets": [0, 57],  # raw gap = 57 - 55 = 2; refined gap = 57 - 51 = 6!
            "_ctc_cons_hit_frames": [19, 20],  # inside pause [20..51] -> speech_in_pause!
        }
        qc_eff = recompute_refined_qc(syms_r, d_ref, qc_raw, wave_r, voiced_r, cfg, settings, limits=limits)
        self.assertEqual(qc_eff["leading_frames"], 4)
        self.assertEqual(qc_eff["max_pause_onset_gap_frames"], 6)
        self.assertEqual(qc_raw["max_pause_onset_gap_frames"], 2)  # raw QC untouched!
        self.assertIn("speech_in_pause", qc_eff.get("divergence_reject_reasons", []))
        self.assertNotIn("_phone_onsets", qc_eff)
        self.assertNotIn("_ctc_cons_hit_frames", qc_eff)

        # 6b. Strict refinement metadata guards: missing arrays or truncated onsets MUST raise ValueError
        # (never keep stale raw gap=2, never lose speech_in_pause silently, never return 0 on truncated onsets!)
        qc_no_both = {k: v for k, v in qc_raw.items() if k not in ("_phone_onsets", "_ctc_cons_hit_frames")}
        with self.assertRaises(ValueError):
            recompute_refined_qc(syms_r, d_ref, qc_no_both, wave_r, voiced_r, cfg, settings, limits=limits)
        qc_no_onsets = {k: v for k, v in qc_raw.items() if k != "_phone_onsets"}
        with self.assertRaises(ValueError):
            recompute_refined_qc(syms_r, d_ref, qc_no_onsets, wave_r, voiced_r, cfg, settings, limits=limits)
        qc_no_hits = {k: v for k, v in qc_raw.items() if k != "_ctc_cons_hit_frames"}
        with self.assertRaises(ValueError):
            recompute_refined_qc(syms_r, d_ref, qc_no_hits, wave_r, voiced_r, cfg, settings, limits=limits)
        qc_trunc_onsets = {**qc_raw, "_phone_onsets": [0]}
        with self.assertRaises(ValueError):
            recompute_refined_qc(syms_r, d_ref, qc_trunc_onsets, wave_r, voiced_r, cfg, settings, limits=limits)
        # Empty _ctc_cons_hit_frames=[] is valid and cleanly clears speech_in_pause!
        qc_empty_hits = {**qc_raw, "_ctc_cons_hit_frames": []}
        qc_eff_empty = recompute_refined_qc(syms_r, d_ref, qc_empty_hits, wave_r, voiced_r, cfg, settings, limits=limits)
        self.assertEqual(qc_eff_empty["max_pause_onset_gap_frames"], 6)
        self.assertNotIn("speech_in_pause", qc_eff_empty.get("divergence_reject_reasons", []))

        # 7. refine() eval_only=True strictly isolates validation/test from training train boundaries!
        def make_items(eval_mel_scale):
            rng = np.random.default_rng(7)
            items = []
            for idx in range(12):
                m = torch.from_numpy(rng.normal(size=(80, cfg.n_mels)).astype(np.float32))
                items.append({
                    "symbols": ("<bos>", "a", "s", "i", "<eos>"),
                    "durations": [5, 25, 20, 25, 5],
                    "mel": m, "speaker": 0, "group": f"{idx:08x}", "eval_only": False,
                })
            for idx in range(2):
                m = torch.full((80, cfg.n_mels), float(eval_mel_scale), dtype=torch.float32)
                items.append({
                    "symbols": ("<bos>", "a", "s", "i", "<eos>"),
                    "durations": [5, 25, 20, 25, 5],
                    "mel": m, "speaker": 0, "group": f"eeee{idx:04x}", "eval_only": True,
                })
            return items

        res_a = refine(make_items(0.0), cfg, device="cpu", iterations=1, band=2, steps=15, batch=8, window=32, log=lambda *_: None)[0]
        res_b = refine(make_items(99.0), cfg, device="cpu", iterations=1, band=2, steps=15, batch=8, window=32, log=lambda *_: None)[0]
        # Train refined durations (indices 0..11) MUST be 100% identical regardless of eval_only mel corruption!
        self.assertEqual(res_a[:12], res_b[:12])
        self.assertEqual(len(res_a), 14)

    def test_v12d_breath_bridging_bos_interior_eos_and_leading_gap(self):
        from tiny_voca.annotate import recompute_refined_qc
        from tiny_voca.config import Config

        # 1. BOS progressive while loop: single loud onset frame before first_onset must NOT cancel
        # a 25-frame pre-speech inhale breath extension into <bos>.
        # span0=(28,28): emission=0.56s, first_onset ~ (0.56-0.019)*93.75 = 51, keep[0] ~ 54.
        syms_bos = ("<bos>", "ɑ̃", "n", "<eos>")
        spans_bos = [(28, 28), (36, 36)]
        sil_bos = np.zeros(120, dtype=bool)
        sil_bos[0:20] = True     # 20f leading digital silence
        lvl_bos = np.full(120, -14.0)
        lvl_bos[0:20] = -80.0
        lvl_bos[20:49] = -42.0   # 29f quiet inhale (< p95 - 22 = -36 dB)
        lvl_bos[49:51] = -25.0   # 2f speech attack right before first_onset=51!
        d_bos = assemble(syms_bos, spans_bos, 120, sil_bos, HOP, RATE, SETTINGS, level_db=lvl_bos)
        self.assertEqual(int(d_bos[0]), 49)  # Extended through all 29f inhale, stopped cleanly at frame 49!

        # 2. Interior breath-bridged pause: two short silence dips (3f + 2f, each < min_pause=7)
        # separated by a 25f inhale breath (-43 dB < -36 dB) -> MUST capture the pause (no more ,(0)/.(0)!).
        syms_int = ("<bos>", "a", "t", ".", "l", "e", "<eos>")
        spans_int = [(5, 5), (10, 10), (35, 35), (42, 42)]  # keep[1]=20, keep[2]=67 -> gap 21..66
        sil_int = np.zeros(120, dtype=bool)
        sil_int[26:29] = True    # Dip #1: 3f silence
        sil_int[54:56] = True    # Dip #2: 2f silence
        lvl_int = np.full(120, -14.0)
        lvl_int[26:29] = -60.0
        lvl_int[29:54] = -43.0   # 25f inhale breath (< p95 - 22 = -36 dB)
        lvl_int[54:56] = -58.0
        d_int = assemble(syms_int, spans_int, 120, sil_int, HOP, RATE, SETTINGS, level_db=lvl_int)
        self.assertGreaterEqual(int(d_int[3]), 30)  # '.' captures the full 30f breath+silence pause!

        # 2b. Continuous quiet voiceless fricative (25f at -42 dB with ZERO silence dips) must NOT trigger pause!
        sil_fric = np.zeros(120, dtype=bool)
        lvl_fric = np.full(120, -14.0)
        lvl_fric[26:56] = -42.0
        d_fric = assemble(syms_int, spans_int, 120, sil_fric, HOP, RATE, SETTINGS, level_db=lvl_fric)
        self.assertEqual(int(d_fric[3]), 0)

        # 3. Interior leftward extension stops strictly at the left silent edge (protects trailing fricative!).
        syms_left = ("<bos>", "a", "f", ",", "b", "a", "<eos>")
        spans_left = [(5, 5), (10, 10), (38, 38), (45, 45)]  # keep[1]=20, keep[2]=72
        sil_left = np.zeros(120, dtype=bool)
        sil_left[35:38] = True   # 3f silence AFTER 14f quiet 'f' (21..35)
        sil_left[56:66] = True   # 10f main silence after 18f breath (38..56)
        lvl_left = np.full(120, -14.0)
        lvl_left[21:35] = -41.0  # quiet voiceless 'f' (non-silent!)
        lvl_left[35:38] = -60.0  # silence dip #1
        lvl_left[38:56] = -43.0  # 18f inhale breath
        lvl_left[56:66] = -65.0  # silence dip #2
        d_left = assemble(syms_left, spans_left, 120, sil_left, HOP, RATE, SETTINGS, level_db=lvl_left)
        # ',' starts at frame 35 (exact left silent edge), keeping ALL 14f of quiet 'f' (frames 21..35)!
        self.assertEqual(int(d_left[0] + d_left[1] + d_left[2]), 35)
        self.assertGreaterEqual(int(d_left[3]), 31)

        # 4. EOS breath bridging with isolated 1-frame silence inside exhale -> bridges back to Dip #1,
        # stops strictly at Dip #1's left silent edge so final phone burst/decay is preserved!
        syms_eos = ("<bos>", "a", "k", ".", "<eos>")
        spans_eos = [(5, 5), (12, 12)]  # keep[1] = 24
        sil_eos = np.zeros(100, dtype=bool)
        sil_eos[35:55] = True    # 20f silence after 'k' burst (24..35)
        sil_eos[65] = True       # 1f isolated silent frame inside exhale (must NOT break bridging!)
        sil_eos[92:100] = True   # 8f final silence
        lvl_eos = np.full(100, -14.0)
        lvl_eos[25:35] = -39.0   # quiet 'k' burst (< -36 dB, non-silent!)
        lvl_eos[35:55] = -65.0   # 20f silence
        lvl_eos[55:92] = -44.0   # exhale breath
        lvl_eos[65] = -52.0
        lvl_eos[92:100] = -80.0
        d_eos = assemble(syms_eos, spans_eos, 100, sil_eos, HOP, RATE, SETTINGS, level_db=lvl_eos)
        self.assertEqual(int(d_eos[-1]), 65)  # Frames 35..100 -> <eos>; frames 24..35 stay with 'k'!

        # 5. recompute_refined_qc recomputes leading_onset_gap_frames cleanly when _first_phone_onset is present
        cfg = Config()
        wave_r = np.full(60 * cfg.hop, 0.05, dtype=np.float32)
        voiced_r = np.ones(60, dtype=np.float32)
        qc_raw = {
            "token_probability_mean": 0.99, "weak_phone_fraction": 0.0,
            "max_pause_onset_gap_frames": 0, "leading_onset_gap_frames": 10,
            "divergences_checked": True, "_phone_onsets": [0], "_first_phone_onset": 25,
            "_ctc_cons_hit_frames": [],
        }
        qc_eff = recompute_refined_qc(("<bos>", "a", "<eos>"), [19, 41, 0], qc_raw, wave_r, voiced_r, cfg, SETTINGS)
        self.assertEqual(qc_eff["leading_onset_gap_frames"], 6)
        self.assertNotIn("_first_phone_onset", qc_eff)

    def test_v11_infer_never_imports_align_or_lattice(self):
        import subprocess, sys
        code = (
            "import sys, tiny_voca.infer; "
            "bad = [m for m in sys.modules if 'tiny_voca.align' in m]; "
            "assert not bad, f'infer imported align modules: {bad}'"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, msg=res.stderr)


if __name__ == "__main__":
    unittest.main()
