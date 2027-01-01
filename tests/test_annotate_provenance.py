"""Integration tests for annotate.py provenance, gap QC validation, journal hygiene, and migration."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from tiny_voca.annotate import (
    gate,
    load_validated_raw_journal,
    migrate_raw_journal,
    verify_completion_invariants,
)
from tiny_voca.text import SYMBOL_TO_ID


def _ok_qc(**overrides):
    base = {
        "token_probability_mean": 0.95,
        "weak_phone_fraction": 0.0,
        "max_phone_frames": 20,
        "vowel_voiced": 0.9,
        "phones_per_second": 12.0,
        "max_pause_onset_gap_frames": 0,
        "divergences_checked": True,
    }
    base.update(overrides)
    return base


def _active_limits(**overrides):
    base = {
        "max_weak_phone_fraction": 0.25,
        "min_token_probability": 0.5,
        "max_phone_frames": 55,
        "min_vowel_voiced": 0.5,
        "min_phones_per_second": 4.0,
        "max_phones_per_second": 30.0,
        "max_pause_onset_gap_frames": 12,
        "reject_overlong_silent": True,
        "require_divergences_checked": True,
    }
    base.update(overrides)
    return base


def _make_row(rid, text="Bonjour.", frames=40):
    th = hashlib.sha256(text.strip().encode()).hexdigest()
    return {"id": rid, "speaker": "claire", "text": text, "text_hash": th, "frames": frames, "path": f"{rid}.pt"}


class AnnotateProvenanceTests(unittest.TestCase):
    def test_gate_rejects_missing_or_invalid_required_gap_and_divergence_flag(self):
        lim = _active_limits()
        # Valid gap 0..12 passes, 13 rejects acoustically
        self.assertEqual(gate({"unknown": [], "tokens": [1], "stress": [0], "qc": _ok_qc(max_pause_onset_gap_frames=0)}, lim), [])
        self.assertEqual(gate({"unknown": [], "tokens": [1], "stress": [0], "qc": _ok_qc(max_pause_onset_gap_frames=12)}, lim), [])
        self.assertEqual(
            gate({"unknown": [], "tokens": [1], "stress": [0], "qc": _ok_qc(max_pause_onset_gap_frames=13)}, lim),
            ["overlong_pause_onset_gap"],
        )
        # Missing, None, bool, NaN, negative MUST raise ValueError (never treated as 0!)
        qc_missing = _ok_qc()
        del qc_missing["max_pause_onset_gap_frames"]
        with self.assertRaises(ValueError):
            gate({"unknown": [], "tokens": [1], "stress": [0], "qc": qc_missing}, lim)
        for bad_val in (None, False, True, -1, float("nan"), float("inf"), "0"):
            with self.assertRaises(ValueError, msg=f"bad_val={bad_val!r}"):
                gate({"unknown": [], "tokens": [1], "stress": [0], "qc": _ok_qc(max_pause_onset_gap_frames=bad_val)}, lim)
        # Missing divergences_checked while active MUST raise ValueError
        qc_no_div = _ok_qc()
        del qc_no_div["divergences_checked"]
        with self.assertRaises(ValueError):
            gate({"unknown": [], "tokens": [1], "stress": [0], "qc": qc_no_div}, lim)

    def test_load_validated_raw_journal_rejects_duplicates_foreign_exclusions_missing_gap_and_untracked(self):
        rows = [_make_row("id1", "Bonjour."), _make_row("id2", "Texte cassé.")]
        excl = {rows[1]["text_hash"]: "broken_source"}
        lim = _active_limits()
        prov = {"source_fingerprint": "abc", "reason": "unit_test"}

        with tempfile.TemporaryDirectory() as tmp:
            j = Path(tmp) / "train.jsonl"

            # 1. Valid prefilled journal (id1 ok with provenance, id2 ok=False pre-alignment exclusion without qc)
            j.write_text("\n".join([
                json.dumps({"id": "id1", "ok": True, "durations": [40], "qc": _ok_qc(), "reused_from": prov}),
                json.dumps({"id": "id2", "ok": False, "reason": "curated_exclusion:broken_source", "reused_from": prov}),
            ]) + "\n", encoding="utf-8")
            done = load_validated_raw_journal(j, rows, excl, lim, require_provenance=True)
            self.assertEqual(set(done), {"id1", "id2"})

            # 2. Missing reused_from provenance when require_provenance=True -> ValueError
            j.write_text(json.dumps({"id": "id1", "ok": True, "durations": [40], "qc": _ok_qc()}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_validated_raw_journal(j, rows, excl, lim, require_provenance=True)

            # 3. Duplicate ID -> ValueError
            rec1 = json.dumps({"id": "id1", "ok": True, "durations": [40], "qc": _ok_qc(), "reused_from": prov})
            j.write_text(rec1 + "\n" + rec1 + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_validated_raw_journal(j, rows, excl, lim)

            # 4. Foreign ID -> ValueError
            j.write_text(json.dumps({"id": "foreign_999", "ok": True, "durations": [40], "qc": _ok_qc()}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_validated_raw_journal(j, rows, excl, lim)

            # 5. Excluded text_hash already ok=True in prefilled journal -> ValueError
            j.write_text(json.dumps({"id": "id2", "ok": True, "durations": [40], "qc": _ok_qc()}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_validated_raw_journal(j, rows, excl, lim)

            # 6. ok=True record missing max_pause_onset_gap_frames while active -> ValueError
            qc_nogap = _ok_qc()
            del qc_nogap["max_pause_onset_gap_frames"]
            j.write_text(json.dumps({"id": "id1", "ok": True, "durations": [40], "qc": qc_nogap}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_validated_raw_journal(j, rows, excl, lim)

            # 7. require_refinement_meta=True rejects missing/truncated _phone_onsets or missing _ctc_cons_hit_frames
            j.write_text(json.dumps({"id": "id1", "ok": True, "symbols": ["<bos>", "a", "<eos>"], "durations": [0, 40, 0],
                                     "qc": _ok_qc()}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_validated_raw_journal(j, rows, excl, lim, require_refinement_meta=True)
            j.write_text(json.dumps({"id": "id1", "ok": True, "symbols": ["<bos>", "a", "i", "<eos>"], "durations": [0, 20, 20, 0],
                                     "qc": _ok_qc(_phone_onsets=[0], _ctc_cons_hit_frames=[])}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_validated_raw_journal(j, rows, excl, lim, require_refinement_meta=True)
            j.write_text(json.dumps({"id": "id1", "ok": True, "symbols": ["<bos>", "a", "i", "<eos>"], "durations": [0, 20, 20, 0],
                                     "qc": _ok_qc(_phone_onsets=[0, 20], _ctc_cons_hit_frames=[])}) + "\n", encoding="utf-8")
            ok_ref = load_validated_raw_journal(j, rows, excl, lim, require_refinement_meta=True)
            self.assertEqual(set(ok_ref), {"id1"})

    def test_migrate_raw_journal_tracks_provenance_and_refuses_incomplete_or_untracked_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            feat = root / "feat"
            src = root / "v12"
            dst = root / "v12c"
            feat.mkdir()
            (src / "raw").mkdir(parents=True)
            rows = [_make_row("id1", "Bonjour."), _make_row("id2", "Nous avons.")]
            (feat / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            (src / "raw" / "train.jsonl").write_text("\n".join([
                json.dumps({"id": "id1", "ok": True, "durations": [40], "qc": _ok_qc()}),
                json.dumps({"id": "id2", "ok": True, "durations": [40], "qc": _ok_qc()}),
            ]) + "\n", encoding="utf-8")

            # Untracked source (no annotations.json) -> ValueError
            with self.assertRaises(ValueError):
                migrate_raw_journal(src, dst, feat, lambda r, rec: False, reason="test", splits=("train",))

            # Incomplete source -> ValueError
            (src / "annotations.json").write_text(json.dumps({"complete": False, "fingerprint": "fp0", "identity": {"alignment": {}}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                migrate_raw_journal(src, dst, feat, lambda r, rec: False, reason="test", splits=("train",))

            # Complete source -> selective migration stamps reused_from + writes migration_manifest.json
            (src / "annotations.json").write_text(json.dumps({
                "complete": True, "fingerprint": "fp_src_123",
                "identity": {"alignment": {"alignment_version": 7, "lattice_rules_version": "v1.2-lattice-3", "lattice_rules_fingerprint": "deadbeef"}},
            }), encoding="utf-8")
            manifest = migrate_raw_journal(
                src, dst, feat,
                selector_fn=lambda r, rec: "nous" in r["text"].lower(),
                reason="realign_nous_only",
                splits=("train",),
            )
            self.assertEqual(manifest["splits"]["train"], {"reused": 1, "to_realign": 1})
            self.assertTrue((dst / "migration_manifest.json").exists())
            migrated = load_validated_raw_journal(dst / "raw" / "train.jsonl", rows, {}, _active_limits(), require_provenance=True)
            self.assertEqual(set(migrated), {"id1"})
            self.assertEqual(migrated["id1"]["reused_from"]["source_fingerprint"], "fp_src_123")
            self.assertEqual(migrated["id1"]["reused_from"]["reason"], "realign_nous_only")

    def test_verify_completion_invariants_catches_leakage_overlap_and_frame_mismatch(self):
        rows = [_make_row("id1", "Bonjour.", frames=40), _make_row("id2", "Cassé.", frames=40)]
        excl = {rows[1]["text_hash"]: "broken_source"}
        lim = _active_limits()
        toks = [SYMBOL_TO_ID["<bos>"], SYMBOL_TO_ID["a"], SYMBOL_TO_ID["<eos>"]]
        good_acc = [{"id": "id1", "text_hash": rows[0]["text_hash"], "tokens": toks, "stress": [0, 1, 0],
                     "durations": [0, 40, 0], "unknown": [], "qc": _ok_qc()}]
        good_rej = [{"id": "id2", "reasons": ["curated_exclusion:broken_source"]}]
        verify_completion_invariants("train", rows, good_acc, good_rej, excl, lim)

        # Overlap between accepted & rejected -> RuntimeError
        with self.assertRaises(RuntimeError):
            verify_completion_invariants("train", rows, good_acc, good_rej + [{"id": "id1", "reasons": ["x"]}], excl, lim)
        # Missing ID -> RuntimeError
        with self.assertRaises(RuntimeError):
            verify_completion_invariants("train", rows, good_acc, [], excl, lim)
        # Leaked excluded text_hash in accepted -> RuntimeError
        bad_leak = [{**good_acc[0], "id": "id2", "text_hash": rows[1]["text_hash"]}]
        with self.assertRaises(RuntimeError):
            verify_completion_invariants("train", rows, good_acc + bad_leak, [], excl, lim)
        # Frame sum mismatch -> RuntimeError
        bad_frames = [{**good_acc[0], "durations": [0, 39, 0]}]
        with self.assertRaises(RuntimeError):
            verify_completion_invariants("train", rows, bad_frames, good_rej, excl, lim)
        # Single-clip excluded_ids quarantines ONLY the targeted recording while sibling voice stays valid
        rows_sib = [_make_row("id1_claire", "Même texte.", frames=40), _make_row("id1_david", "Même texte.", frames=40)]
        acc_sib = [{"id": "id1_claire", "text_hash": rows_sib[0]["text_hash"], "tokens": toks, "stress": [0, 1, 0],
                    "durations": [0, 40, 0], "unknown": [], "qc": _ok_qc()}]
        rej_sib = [{"id": "id1_david", "reasons": ["curated_id_exclusion:misread"]}]
        verify_completion_invariants("train", rows_sib, acc_sib, rej_sib, {}, lim, excluded_ids={"id1_david": "misread"})
        with self.assertRaises(RuntimeError):
            verify_completion_invariants("train", rows_sib, acc_sib + [{**acc_sib[0], "id": "id1_david"}], [], {}, lim,
                                         excluded_ids={"id1_david": "misread"})
        # load_validated_raw_journal also rejects ok=True for an excluded single recording id
        with tempfile.TemporaryDirectory() as tmp:
            j = Path(tmp) / "train.jsonl"
            j.write_text(json.dumps({"id": "id1_david", "ok": True, "durations": [40], "qc": _ok_qc()}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_validated_raw_journal(j, rows_sib, {}, lim, excluded_ids={"id1_david": "misread"})

    def test_annotate_cli_refuses_orphaned_raw_journal_and_modified_identity_on_resume(self):
        import sys
        from unittest import mock
        from tiny_voca import annotate as ann_mod
        from tiny_voca.config import Config

        cfg = Config()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            feat = root / "feat"
            out = root / "out"
            feat.mkdir()
            row = _make_row("id1", "Bonjour.", frames=40)
            row["acoustic"] = cfg.acoustic_fingerprint
            row["speaker"] = cfg.speakers[0]
            (feat / "train.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            (feat / "train.preparation.json").write_text(json.dumps({"complete": True}), encoding="utf-8")

            class FakeRec:
                revision = "rev-test"
                def __init__(self, device="cpu"): pass

            # 1. Orphaned raw/train.jsonl without annotations.json or migration_manifest.json -> ValueError
            (out / "raw").mkdir(parents=True)
            (out / "raw" / "train.jsonl").write_text(json.dumps({"id": "id1", "ok": True, "qc": _ok_qc()}) + "\n", encoding="utf-8")
            argv = ["annotate", "--features", str(feat), "--output", str(out), "--dataset-revision", "rev1",
                    "--splits", "train", "--device", "cpu", "--max-pause-onset-gap-frames", "12"]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(ann_mod, "PhoneRecognizer", FakeRec), \
                 mock.patch.object(ann_mod, "frontend_fingerprint", return_value="fp"), \
                 mock.patch.object(ann_mod, "frontend_rules_fingerprint", return_value="rfp"), \
                 mock.patch.object(ann_mod, "frontend_runtime", return_value={"g2p_id": "test"}):
                with self.assertRaises(ValueError) as ctx:
                    ann_mod.main()
                self.assertIn("orphaned raw journal", str(ctx.exception))

            # 2. --resume with modified identity in annotations.json -> ValueError
            (out / "annotations.json").write_text(json.dumps({
                "identity": {"annotation_version": 4, "dataset_revision": "OLD_REV"},
                "fingerprint": "stale", "complete": False,
            }), encoding="utf-8")
            argv_res = argv + ["--resume"]
            with mock.patch.object(sys, "argv", argv_res), \
                 mock.patch.object(ann_mod, "PhoneRecognizer", FakeRec), \
                 mock.patch.object(ann_mod, "frontend_fingerprint", return_value="fp"), \
                 mock.patch.object(ann_mod, "frontend_rules_fingerprint", return_value="rfp"), \
                 mock.patch.object(ann_mod, "frontend_runtime", return_value={"g2p_id": "test"}):
                with self.assertRaises(ValueError) as ctx2:
                    ann_mod.main()
                self.assertIn("stale", str(ctx2.exception))

    def test_annotated_dataset_historical_frontend_rules_opt_in_only(self):
        from tiny_voca.config import Config
        from tiny_voca.data import AnnotatedDataset
        from tiny_voca.text import frontend_fingerprint

        cfg = Config()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            feat = root / "feat"
            ann = root / "ann"
            feat.mkdir(); ann.mkdir()
            old_rules = "452c75ac789c85926a2fa25d2993613486d5be34f991e0d29459b4ebd32a46d6"
            toks = [SYMBOL_TO_ID["<bos>"], SYMBOL_TO_ID["a"], SYMBOL_TO_ID["<eos>"]]
            meta = {
                "identity": {"annotation_version": 4, "frontend_rules": old_rules},
                "fingerprint": "ann_fp_1", "complete": True, "acoustic_root": "/nonexistent/relocated",
            }
            (ann / "annotations.json").write_text(json.dumps(meta), encoding="utf-8")
            row = {
                "id": "id1", "split": "train", "speaker": cfg.speakers[0], "text": "a",
                "text_hash": hashlib.sha256(b"a").hexdigest(), "path": "id1.pt", "frames": 20,
                "tokens": toks, "stress": [0, 1, 0], "durations": [0, 20, 0],
                "acoustic": cfg.acoustic_fingerprint, "frontend": frontend_fingerprint(),
                "frontend_rules": old_rules, "annotation": "ann_fp_1",
            }
            (ann / "train.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            # Default MUST reject mismatched frontend_rules
            with self.assertRaises(ValueError):
                AnnotatedDataset(ann / "train.jsonl", cfg, acoustic_root=feat)
            # Explicit opt-in MUST succeed and expose the manifest's historical frontend_rules
            ds = AnnotatedDataset(ann / "train.jsonl", cfg, acoustic_root=feat, allow_historical_frontend_rules=True)
            self.assertEqual(ds.frontend_rules, old_rules)
            self.assertEqual(ds.root, feat)
            # Mixed row frontend_rules inside manifest MUST still fail even with opt-in!
            row_bad = {**row, "id": "id2", "frontend_rules": "different_rules"}
            (ann / "train.jsonl").write_text(json.dumps(row) + "\n" + json.dumps(row_bad) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                AnnotatedDataset(ann / "train.jsonl", cfg, acoustic_root=feat, allow_historical_frontend_rules=True)

    def test_align_utterance_ctc_cache_reuses_log_probs_and_persists_spans(self):
        import numpy as np
        from tiny_voca.align import AlignmentSettings, align_utterance
        from tiny_voca.config import Config
        from tiny_voca.text import Phonemized

        cfg = Config()
        settings = AlignmentSettings()
        syms = ("<bos>", "a", "t", "<eos>")
        ph = Phonemized(syms, tuple(SYMBOL_TO_ID[s] for s in syms), (0, 1, 0, 0), ())
        wave = np.full(40 * cfg.hop, 0.05, dtype=np.float32)
        voiced = np.ones(40, dtype=np.float32)

        class CountingRec:
            blank = 0
            revision = "rev-cache-test"
            vocab = {"<pad>": 0, "a": 1, "t": 2}
            calls = 0
            def label(self, s): return self.vocab[s]
            def log_probs(self, w, sr):
                self.calls += 1
                lp = np.full((20, 3), -8.0, dtype=np.float32)
                lp[:, 0] = -0.05
                lp[4, :] = -8.0; lp[4, 1] = -0.05
                lp[12, :] = -8.0; lp[12, 2] = -0.05
                lp -= np.log(np.exp(lp).sum(axis=1, keepdims=True))
                return lp

        rec = CountingRec()
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "ctc_cache"
            d1, qc1 = align_utterance(rec, ph, wave, voiced, cfg, settings, ctc_cache_dir=cache_dir, cache_key="clip_001")
            self.assertEqual(rec.calls, 1)
            self.assertEqual(qc1["_ctc_spans"], [[4, 4], [12, 12]])
            # Second call with same key & wave length MUST reuse cache (rec.calls stays 1!) and match durations
            d2, qc2 = align_utterance(rec, ph, wave, voiced, cfg, settings, ctc_cache_dir=cache_dir, cache_key="clip_001")
            self.assertEqual(rec.calls, 1)
            self.assertEqual(d1, d2)
            self.assertEqual(qc1["_ctc_spans"], qc2["_ctc_spans"])
            # Wave-length change invalidates cache safely
            wave2 = np.full(44 * cfg.hop, 0.05, dtype=np.float32)
            voiced2 = np.ones(44, dtype=np.float32)
            align_utterance(rec, ph, wave2, voiced2, cfg, settings, ctc_cache_dir=cache_dir, cache_key="clip_001")
            self.assertEqual(rec.calls, 2)


if __name__ == "__main__":
    unittest.main()
