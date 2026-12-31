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


if __name__ == "__main__":
    unittest.main()
