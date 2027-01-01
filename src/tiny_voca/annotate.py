"""Versioned annotation layer: phoneme tokens and validated durations.

Cloud only. Reads the existing acoustic feature files (wave, mel, pitch); their
byte tokens are stale and ignored. Writes a NEW directory and never modifies the
feature files or the source dataset:

    <output>/annotations.json           identity, completion flag, QC summary
    <output>/phonemes.jsonl             front-end output per distinct text
    <output>/raw/<split>.jsonl          resumable journal of CTC alignments
    <output>/refined-<n>/<split>.jsonl  optional boundary refinement passes
    <output>/<split>.jsonl              accepted rows used by training
    <output>/<split>.rejected.jsonl     rejected rows with reasons

Re-running with ``--resume`` skips finished work. Any change of front end,
aligner, settings or source manifests changes the identity and requires a new
output directory, which is how stale tokens/durations are invalidated.
"""

import argparse
from collections import Counter, defaultdict
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import torch

from .align import (ALIGNER_MODEL, AlignmentSettings, PhoneRecognizer, align_utterance, frame_energy_db,
                    max_pause_onset_gap, silence_mask)
from .align_lattice import speech_in_pause_from_hits
from .config import ANNOTATION_VERSION, Config
from .g2p_fr import normalize_french_for_g2p
from .journal import append, atomic_json, file_hash, recover
from .text import (FRONTEND_RULES_VERSION, FRONTENDS, G2P_PATH_VARIABLE, PHONE_SET, SP, SYMBOL_TO_ID, UNK, VOICELESS,
                   VOWEL_SET, Phonemized, _get_neural_g2p, frontend, frontend_fingerprint, frontend_identity,
                   frontend_rules_fingerprint, frontend_runtime, phonemize, set_frontend, set_neural_g2p)

SPLITS = ("train", "validation", "test")
FRICATIVES = frozenset(("f", "s", "ʃ"))


def load_acoustic_rows(features, split, config):
    metadata = features / (split + ".preparation.json")
    if not metadata.exists() or not json.loads(metadata.read_text()).get("complete"):
        raise ValueError(f"acoustic preparation for {split} is missing or incomplete")
    rows = [json.loads(line) for line in (features / (split + ".jsonl")).read_text(encoding="utf-8").split("\n") if line.strip()]
    for row in rows:
        # Current acoustic-only files, or files from the byte-token preparation:
        # same audio/DSP settings, stale tokens that are ignored here.
        if row.get("acoustic") != config.acoustic_fingerprint and row.get("features") != config.legacy_feature_fingerprint:
            raise ValueError("feature files were not produced with compatible audio/DSP settings; rerun acoustic preparation")
        if row["speaker"] not in config.speakers:
            raise ValueError(f"unknown speaker {row['speaker']!r}")
    return rows


def text_key(text):
    return hashlib.sha256(text.strip().encode()).hexdigest()


def _safe_phonemize(text):
    try:
        return phonemize(text), None
    except Exception as error:
        return None, f"{type(error).__name__}: {error}"


def phonemize_texts(rows, cache, workers=16, log=print):
    known = {}
    for record in recover(cache):
        if "error" in record:
            known[record["text_hash"]] = record["error"]
        else:
            known[record["text_hash"]] = Phonemized(tuple(record["symbols"]), tuple(SYMBOL_TO_ID[s] for s in record["symbols"]),
                                                    tuple(record["stress"]), tuple(record["unknown"]))
    todo = {}
    for row in rows:
        if row["text_hash"] != text_key(row["text"]):
            raise ValueError(f"text hash mismatch for {row['id']}")
        if row["text_hash"] not in known:
            todo[row["text_hash"]] = row["text"]
    if todo:
        log(f"phonemizing {len(todo)} distinct texts")
        if frontend() == "neural":
            _get_neural_g2p()  # ensure single thread-safe load before ThreadPoolExecutor
        failed = 0
        with cache.open("a", encoding="utf-8") as stream, concurrent.futures.ThreadPoolExecutor(workers) as pool:
            for key, (result, err) in zip(todo, pool.map(_safe_phonemize, todo.values())):
                if err is not None:
                    known[key] = err
                    failed += 1
                    append(stream, {"text_hash": key, "error": err}, sync=False)
                else:
                    known[key] = result
                    append(stream, {"text_hash": key, "symbols": list(result.symbols), "stress": list(result.stress),
                                    "unknown": list(result.unknown)}, sync=False)
        if failed:
            log(f"phonemize failed on {failed}/{len(todo)} distinct texts (recorded as rejects)")
    return known


def boundary_offsets(symbols, durations, voiced, reach=6):
    """Label-free timing probe. At vowel -> voiceless-consonant and voiceless
    fricative -> vowel boundaries the pitch tracker's voicing must flip; return
    the signed distance (frames) from the aligned boundary to the nearest flip."""
    found = {"vowel_to_voiceless": [], "fricative_to_vowel": []}
    ends = np.cumsum(durations)
    active = [i for i, d in enumerate(durations) if d > 0]
    for a, b in zip(active[:-1], active[1:]):
        if symbols[a] in VOWEL_SET and symbols[b] in VOICELESS:
            kind, before = "vowel_to_voiceless", True
        elif symbols[a] in FRICATIVES and symbols[b] in VOWEL_SET:
            kind, before = "fricative_to_vowel", False
        else:
            continue
        boundary = int(ends[a])
        best = None
        for shift in range(-reach, reach + 1):
            f = boundary + shift
            if 0 < f < len(voiced) and bool(voiced[f - 1]) == before and bool(voiced[f]) != before:
                if best is None or abs(shift) < abs(best):
                    best = shift
        found[kind].append(best)
    return found


def summarize_offsets(collected):
    summary = {}
    for kind, values in collected.items():
        hits = np.array([v for v in values if v is not None], dtype=np.float64)
        summary[kind] = {"boundaries": len(values), "flip_found": round(len(hits) / max(len(values), 1), 4)}
        if len(hits):
            summary[kind].update(mean_offset_frames=round(float(hits.mean()), 3), mean_abs_frames=round(float(np.abs(hits).mean()), 3),
                                 within_1_frame=round(float((np.abs(hits) <= 1).mean()), 4),
                                 within_2_frames=round(float((np.abs(hits) <= 2).mean()), 4))
    return summary


def _require_nonneg_finite(qc, key):
    if key not in qc:
        raise ValueError(f"missing required QC metric {key!r} while its gate limit is active")
    val = qc[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0:
        raise ValueError(f"invalid required QC metric {key!r}: {val!r}")
    return float(val)


def _strip_internal_qc(qc):
    return {k: v for k, v in qc.items() if not k.startswith("_")}


def _validate_int_list(value, name, expected_len=None):
    if not isinstance(value, (list, tuple)) or isinstance(value, (str, bytes)):
        raise ValueError(f"invalid required refinement metadata {name!r}: expected list of non-negative ints")
    if expected_len is not None and len(value) != expected_len:
        raise ValueError(f"invalid {name!r} length: expected {expected_len}, got {len(value)}")
    out = []
    for item in value:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)) or int(item) < 0:
            raise ValueError(f"invalid entry in {name!r}: {item!r}")
        out.append(int(item))
    return out


def recompute_refined_qc(symbols, durations, qc_raw, wave, voiced, config, settings, limits=None):
    """Recompute all duration-dependent QC metrics on refined durations while keeping raw QC distinct.

    When pause-gap or divergence checks are active, strictly requires valid ``_phone_onsets``
    (matching the phone count) and ``_ctc_cons_hit_frames`` (empty list allowed). Never silently
    recycles raw values or substitutes 0.
    """
    qc_eff = _strip_internal_qc(qc_raw)
    dur_arr = np.asarray(durations, dtype=np.int64)
    ends = np.cumsum(dur_arr)
    starts = ends - dur_arr
    voiced_bool = np.asarray(voiced) > 0.5
    ph_durs = np.array([int(d) for s, d in zip(symbols, dur_arr) if s in PHONE_SET or s == UNK], dtype=np.int64)
    if len(ph_durs):
        qc_eff["max_phone_frames"] = int(ph_durs.max())
        qc_eff["one_frame_phone_fraction"] = round(float((ph_durs == 1).mean()), 4)
        qc_eff["tail_bunched_phones"] = int(sum(int(d) <= 2 for d in ph_durs[-5:])) if len(ph_durs) >= 5 else 0
    qc_eff["leading_frames"] = int(dur_arr[0])
    qc_eff["trailing_frames"] = int(dur_arr[-1])
    qc_eff["max_sp_pause_frames"] = int(max((int(d) for s, d in zip(symbols, dur_arr) if s == SP), default=0))

    def voiced_share(wanted):
        total = hits = 0
        for sym, st, en in zip(symbols, starts, ends):
            if wanted(sym) and (en - st) >= 3:
                total += int(en - st - 2)
                hits += float(voiced_bool[st + 1:en - 1].sum())
        return round(hits / total, 4) if total else None

    pause = np.zeros(len(voiced_bool), dtype=bool)
    for sym, st, en in zip(symbols, starts, ends):
        if sym not in PHONE_SET and sym != UNK:
            pause[st:en] = True
    speech_sec = float((~pause).sum() * config.hop / config.sample_rate)
    qc_eff["pause_frames"] = int(pause.sum())
    qc_eff["phones_per_second"] = round(len(ph_durs) / max(speech_sec, 1e-6), 2)
    qc_eff["vowel_voiced"] = voiced_share(lambda s: s in VOWEL_SET)
    qc_eff["voiceless_voiced"] = voiced_share(lambda s: s in VOICELESS)
    qc_eff["pause_voiced"] = round(float(voiced_bool[pause].mean()), 4) if pause.any() else None

    lvl = frame_energy_db(wave, config.hop, settings.energy_window)
    sil, _ = silence_mask(lvl, settings)
    qc_eff["pause_level_db"] = round(float(lvl[pause].mean()), 1) if pause.any() else None
    qc_eff["speech_level_db"] = round(float(np.percentile(lvl[~pause], 95)), 1) if (~pause).any() else None
    qc_eff["overlong_silent_phones"] = sum(
        1 for sym, st, en in zip(symbols, starts, ends)
        if (sym in PHONE_SET or sym == UNK) and (en - st) >= 42 and int(sil[st:en].sum()) >= 12
    )

    need_gap = (limits is None) or (limits.get("max_pause_onset_gap_frames") is not None)
    if need_gap or "_phone_onsets" in qc_raw:
        if "_phone_onsets" not in qc_raw:
            raise ValueError("missing required refinement metadata '_phone_onsets' while pause-onset gap QC is active")
        onsets = _validate_int_list(qc_raw["_phone_onsets"], "_phone_onsets", expected_len=len(ph_durs))
        qc_eff["max_pause_onset_gap_frames"] = max_pause_onset_gap(symbols, dur_arr, onsets)
    else:
        qc_eff.pop("max_pause_onset_gap_frames", None)

    if "_first_phone_onset" in qc_raw:
        first_ons = qc_raw["_first_phone_onset"]
        if isinstance(first_ons, (bool, np.bool_)) or not isinstance(first_ons, (int, np.integer)) or int(first_ons) < 0:
            raise ValueError(f"invalid '_first_phone_onset' value: {first_ons!r}")
        qc_eff["leading_onset_gap_frames"] = max(0, int(first_ons) - int(dur_arr[0]))

    need_div = (
        bool(limits.get("require_divergences_checked")) if limits is not None else bool(settings.detect_divergences)
    )
    if need_div or "_ctc_cons_hit_frames" in qc_raw:
        if "_ctc_cons_hit_frames" not in qc_raw:
            raise ValueError("missing required refinement metadata '_ctc_cons_hit_frames' while divergence QC is active")
        hits = _validate_int_list(qc_raw["_ctc_cons_hit_frames"], "_ctc_cons_hit_frames")
        sip = speech_in_pause_from_hits(symbols, dur_arr, hits, config.hop, config.sample_rate)
        div_reasons = [r for r in (qc_eff.get("divergence_reject_reasons") or ()) if r != "speech_in_pause"]
        if sip:
            qc_eff["speech_in_pause"] = sip[:10]
            div_reasons = sorted(set(div_reasons) | {"speech_in_pause"})
        else:
            qc_eff.pop("speech_in_pause", None)
        if div_reasons:
            qc_eff["divergence_reject_reasons"] = div_reasons
        else:
            qc_eff.pop("divergence_reject_reasons", None)
    return qc_eff


def load_validated_raw_journal(journal_path, split_rows, excluded_texts, limits,
                               require_provenance=False, require_refinement_meta=False,
                               excluded_ids=None):
    """Load and strictly validate a raw alignment journal before reusing any line.

    Rejects duplicate IDs, foreign IDs, prefilled ok=True lines whose text_hash or id is
    excluded, missing required QC metrics for active limits, missing refinement metadata
    when ``require_refinement_meta`` is set, and (when ``require_provenance`` is set)
    records without explicit ``reused_from`` origin metadata.
    """
    if not journal_path.exists():
        return {}
    excluded_ids = excluded_ids or {}
    expected_by_id = {row["id"]: row for row in split_rows}
    done = {}
    for record in recover(journal_path):
        rid = record.get("id")
        if not rid or rid not in expected_by_id:
            raise ValueError(f"foreign or missing id {rid!r} in raw journal {journal_path}")
        if rid in done:
            raise ValueError(f"duplicate id {rid!r} in raw journal {journal_path}")
        row = expected_by_id[rid]
        if require_provenance and not record.get("reused_from"):
            raise ValueError(f"prefilled raw journal record {rid!r} lacks explicit reused_from provenance")
        if row["text_hash"] in excluded_texts or rid in excluded_ids:
            if record.get("ok"):
                raise ValueError(
                    f"prefilled raw journal contains ok=True for excluded record {rid!r} (text_hash={row['text_hash']})"
                )
        elif record.get("ok"):
            qc = record.get("qc")
            if not isinstance(qc, dict):
                raise ValueError(f"raw journal record {rid!r} has ok=True without valid qc dict")
            if limits.get("max_pause_onset_gap_frames") is not None:
                _require_nonneg_finite(qc, "max_pause_onset_gap_frames")
                if require_refinement_meta:
                    if "_phone_onsets" not in qc:
                        raise ValueError(f"raw journal record {rid!r} missing '_phone_onsets' for refinement")
                    exp_n = (sum(1 for s in record["symbols"] if s in PHONE_SET or s == UNK)
                             if "symbols" in record else None)
                    _validate_int_list(qc["_phone_onsets"], "_phone_onsets", expected_len=exp_n)
            if limits.get("require_divergences_checked"):
                if not qc.get("divergences_checked"):
                    raise ValueError(f"raw journal record {rid!r} missing divergences_checked=True while active")
                if require_refinement_meta:
                    if "_ctc_cons_hit_frames" not in qc:
                        raise ValueError(f"raw journal record {rid!r} missing '_ctc_cons_hit_frames' for refinement")
                    _validate_int_list(qc["_ctc_cons_hit_frames"], "_ctc_cons_hit_frames")
        done[rid] = record
    return done


def verify_completion_invariants(split, split_rows, accepted, rejected, excluded_texts, limits, excluded_ids=None):
    """Verify exact partition, uniqueness, exclusion compliance, and loader invariants before completion."""
    excluded_ids = excluded_ids or {}
    src_by_id = {r["id"]: r for r in split_rows}
    acc_ids = [r["id"] for r in accepted]
    rej_ids = [r["id"] for r in rejected]
    if len(set(acc_ids)) != len(acc_ids):
        raise RuntimeError(f"duplicate accepted IDs in {split}")
    if len(set(rej_ids)) != len(rej_ids):
        raise RuntimeError(f"duplicate rejected IDs in {split}")
    acc_set, rej_set = set(acc_ids), set(rej_ids)
    if acc_set & rej_set:
        raise RuntimeError(f"overlap between accepted and rejected IDs in {split}: {len(acc_set & rej_set)}")
    if (acc_set | rej_set) != set(src_by_id):
        raise RuntimeError(
            f"manifest partition mismatch in {split}: expected {len(src_by_id)}, got {len(acc_set | rej_set)}"
        )
    for entry in accepted:
        row = src_by_id[entry["id"]]
        if entry["text_hash"] in excluded_texts:
            raise RuntimeError(f"excluded text_hash {entry['text_hash']} leaked into accepted {split} ({entry['id']})")
        if entry["id"] in excluded_ids:
            raise RuntimeError(f"excluded id {entry['id']} leaked into accepted {split}")
        if sum(entry["durations"]) != row["frames"] or len(entry["durations"]) != len(entry["tokens"]):
            raise RuntimeError(f"duration/frame/token invariant failed for {entry['id']}")
        if any(s not in (0, 1, 2) for s in entry["stress"]):
            raise RuntimeError(f"invalid stress in accepted {entry['id']}")
        reasons = gate(entry, limits)
        if reasons:
            raise RuntimeError(f"accepted entry {entry['id']} fails gate(): {reasons}")


def migrate_raw_journal(src_dir, dst_dir, features_dir, selector_fn, reason, splits=SPLITS):
    """Explicit, auditable selective migration of untouched raw lines from a completed alignment dir."""
    src_dir, dst_dir, features_dir = Path(src_dir), Path(dst_dir), Path(features_dir)
    src_meta_path = src_dir / "annotations.json"
    if not src_meta_path.exists():
        raise ValueError(f"cannot migrate from untracked directory without annotations.json: {src_dir}")
    src_meta = json.loads(src_meta_path.read_text(encoding="utf-8"))
    if not src_meta.get("complete"):
        raise ValueError(f"cannot migrate from incomplete alignment directory: {src_dir}")
    if (dst_dir / "annotations.json").exists():
        raise FileExistsError(f"destination annotation directory already initialized: {dst_dir}")
    (dst_dir / "raw").mkdir(parents=True, exist_ok=True)
    origin_tag = {
        "source_dir": str(src_dir.resolve()),
        "source_fingerprint": src_meta["fingerprint"],
        "source_alignment_version": src_meta["identity"]["alignment"].get("alignment_version"),
        "source_lattice_rules_version": src_meta["identity"]["alignment"].get("lattice_rules_version"),
        "source_lattice_rules_fingerprint": src_meta["identity"]["alignment"].get("lattice_rules_fingerprint"),
        "reason": reason,
    }
    stats = {}
    for sp in splits:
        src_rows = {
            r["id"]: r
            for r in (json.loads(l) for l in (features_dir / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
        }
        kept, skipped = 0, 0
        out_lines = []
        for rec in recover(src_dir / "raw" / f"{sp}.jsonl"):
            rid = rec["id"]
            row = src_rows.get(rid)
            if row is None:
                raise ValueError(f"foreign id {rid!r} in source journal {src_dir}/raw/{sp}.jsonl")
            if selector_fn(row, rec):
                skipped += 1
            else:
                tagged = dict(rec)
                tagged["reused_from"] = origin_tag
                out_lines.append(json.dumps(tagged, ensure_ascii=False))
                kept += 1
        (dst_dir / "raw" / f"{sp}.jsonl").write_text(("\n".join(out_lines) + "\n") if out_lines else "", encoding="utf-8")
        stats[sp] = {"reused": kept, "to_realign": skipped}
    manifest = {"origin": origin_tag, "splits": stats}
    atomic_json(dst_dir / "migration_manifest.json", manifest)
    return manifest


def gate(row, limits):
    qc, reasons = row["qc"], []
    if row["unknown"]:
        reasons.append("unknown_phoneme")
    if "max_tokens" in limits and len(row["tokens"]) > limits["max_tokens"]:
        reasons.append("too_many_tokens")
    if any(s not in (0, 1, 2) for s in row.get("stress", ())):
        reasons.append("invalid_stress")
    if qc["weak_phone_fraction"] > limits["max_weak_phone_fraction"]:
        reasons.append("weak_alignment")
    if qc["token_probability_mean"] < limits["min_token_probability"]:
        reasons.append("low_confidence")
    if qc["max_phone_frames"] > limits["max_phone_frames"]:
        reasons.append("overlong_phone")
    if qc["vowel_voiced"] is not None and qc["vowel_voiced"] < limits["min_vowel_voiced"]:
        reasons.append("vowels_not_voiced")
    if not limits["min_phones_per_second"] <= qc["phones_per_second"] <= limits["max_phones_per_second"]:
        reasons.append("implausible_rate")
    max_t50 = limits.get("max_tail_rms_50ms")
    max_t20 = limits.get("max_tail_rms_20ms")
    max_t20_hard = limits.get("max_tail_rms_20ms_hard")
    max_t10_hard = limits.get("max_tail_rms_10ms_hard", 0.020)
    if qc.get("trailing_frames", 99) <= 2:
        abrupt_dual = (max_t50 is not None and max_t20 is not None
                       and qc.get("tail_rms_50ms", 0.0) > max_t50
                       and qc.get("tail_rms_20ms", 0.0) > max_t20)
        abrupt_hard = (max_t20_hard is not None
                       and qc.get("tail_rms_20ms", 0.0) > max_t20_hard
                       and qc.get("tail_rms_10ms", qc.get("tail_rms_20ms", 0.0)) > max_t10_hard)
        # v1.2 persistent-energy tail screen (7/7 clipped vs 3/3 clean verified by ear!):
        # catches non-decaying cuts like Camille's 0.035/0.036 sitting just below 0.045/0.038.
        max_t50_pers = limits.get("max_tail_rms_50ms_persistent")
        abrupt_pers = (max_t50_pers is not None and max_t20 is not None
                       and qc.get("tail_rms_50ms", 0.0) > max_t50_pers
                       and qc.get("tail_rms_20ms", 0.0) > max_t20
                       and qc.get("tail_rms_10ms", 0.0) > max_t10_hard)
        if abrupt_dual or abrupt_hard or abrupt_pers:
            reasons.append("abrupt_truncation")
    max_bunched = limits.get("max_tail_bunched_phones")
    if (max_bunched is not None
            and qc.get("trailing_frames", 99) <= 2
            and qc.get("tail_rms_50ms", 0.0) > 0.025
            and qc.get("tail_bunched_phones", 0) >= max_bunched):
        reasons.append("tail_bunched_truncation")
    if limits.get("reject_overlong_silent") and qc.get("overlong_silent_phones", 0) > 0:
        reasons.append("overlong_silent_phone")
    max_eos = limits.get("max_eos_frames")
    if max_eos is not None and qc.get("trailing_frames", 0) > max_eos:
        reasons.append("overlong_eos")
    max_sp_pause = limits.get("max_sp_pause_frames")
    if max_sp_pause is not None and qc.get("max_sp_pause_frames", 0) > max_sp_pause:
        reasons.append("overlong_sp_pause")
    max_gap = limits.get("max_pause_onset_gap_frames")
    if max_gap is not None:
        gap_val = _require_nonneg_finite(qc, "max_pause_onset_gap_frames")
        if gap_val > max_gap:
            reasons.append("overlong_pause_onset_gap")
    if limits.get("require_divergences_checked") and not qc.get("divergences_checked"):
        raise ValueError("missing required QC flag 'divergences_checked' while detect_divergences is active")
    if limits.get("reject_text_audio_mismatch") and qc.get("text_audio_mismatch"):
        reasons.append(f"text_audio_mismatch:{qc['text_audio_mismatch']}")
    for r in qc.get("lattice_reject_reasons") or ():
        reasons.append(f"lattice:{r}")
    for r in qc.get("divergence_reject_reasons") or ():
        reasons.append(f"divergence:{r}")
    return reasons


def quantiles(values):
    values = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if not len(values):
        return None
    return {str(q): round(float(np.percentile(values, q)), 4) for q in (0, 1, 5, 25, 50, 75, 95, 99, 100)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, required=True, help="Directory with <split>.jsonl acoustic manifests")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--frontend", choices=FRONTENDS, default=None,
                        help="Phonemizer backend (default: neural, or TINY_VOCA_FRONTEND)")
    parser.add_argument("--g2p", type=Path,
                        default=Path(os.environ[G2P_PATH_VARIABLE]) if os.environ.get(G2P_PATH_VARIABLE) else None,
                        help="Path to neural FrenchG2P (.pt or .onnx) checkpoint")
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    parser.add_argument("--limit", type=int, help="Annotate only the first N rows per split (smoke test; never complete)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--refine", type=int, default=0, help="Boundary refinement passes with the from-scratch frame classifier")
    parser.add_argument("--refine-band", type=int, default=4)
    parser.add_argument("--stage", default="ctc", help="Durations used for the final manifests: ctc or refined-<n>")
    parser.add_argument("--min-pause-frames", type=int, default=AlignmentSettings.min_pause_frames)
    parser.add_argument("--min-punct-pause-frames", type=int, default=AlignmentSettings.min_punct_pause_frames)
    parser.add_argument("--silence-below-peak-db", type=float, default=AlignmentSettings.silence_below_peak_db)
    parser.add_argument("--verify-optional-liaisons", action="store_true",
                        help="B3: acoustically prune unpronounced optional liaison consonants using wav2vec2 CTC")
    parser.add_argument("--bidirectional-liaisons", action="store_true",
                        help="v1.1: restricted whole-word CTC lattice resolving spoken vs absent liaisons (fail-closed)")
    parser.add_argument("--detect-divergences", action="store_true",
                        help="v1.1: 1-pass Forward-Backward CTC detector for unexplained consonants, G2P glitches & speech-in-pause")
    parser.add_argument("--check-numeric-mismatch", action="store_true",
                        help="B7: detect & reject XXh00 ('heures zéro') and decimal ('point' vs 'virgule') teacher mismatches")
    parser.add_argument("--max-weak-phone-fraction", type=float, default=0.25)
    parser.add_argument("--min-token-probability", type=float, default=0.5)
    parser.add_argument("--max-phone-frames", type=int, default=70)
    parser.add_argument("--min-vowel-voiced", type=float, default=0.5)
    parser.add_argument("--min-phones-per-second", type=float, default=4.0)
    parser.add_argument("--max-phones-per-second", type=float, default=30.0)
    parser.add_argument("--max-tail-rms-50ms", type=float, default=0.045)
    parser.add_argument("--max-tail-rms-20ms", type=float, default=0.025)
    parser.add_argument("--max-tail-rms-20ms-hard", type=float, default=0.038)
    parser.add_argument("--max-tail-rms-10ms-hard", type=float, default=0.020)
    parser.add_argument("--max-tail-rms-50ms-persistent", type=float, default=None,
                        help="v1.2: reject EOS<=2 when RMS50>val, RMS20>max_tail_rms_20ms, and RMS10>max_tail_rms_10ms_hard")
    parser.add_argument("--max-tail-bunched-phones", type=int, default=4)
    parser.add_argument("--max-eos-frames", type=int, default=None)
    parser.add_argument("--max-sp-pause-frames", type=int, default=None)
    parser.add_argument("--max-pause-onset-gap-frames", type=int, default=None,
                        help="v1.2: reject clips whose residual post-pause onset gap exceeds N frames")
    parser.add_argument("--exclude-texts", type=Path, default=None,
                        help="v1.2: JSON list of curated broken-source text_hash records to exclude across all splits/voices")
    parser.add_argument("--exclude-ids", type=Path, default=None,
                        help="v1.2d: JSON list of curated single-recording id records to quarantine without dropping sibling voices")
    parser.add_argument("--ctc-cache", type=Path, default=None,
                        help="Optional persistent directory caching wav2vec2 log_probs (fp16 .npz keyed by aligner revision & clip id) to avoid recomputing wav2vec2 on future alignment/lattice iterations")
    parser.add_argument("--reject-overlong-silent", action="store_true", default=False)
    args = parser.parse_args()
    if args.bidirectional_liaisons and not args.detect_divergences:
        raise ValueError("--bidirectional-liaisons requires --detect-divergences for fail-closed acoustic QC")
    if args.g2p is not None:
        set_neural_g2p(args.g2p, device=args.device)
    elif args.frontend:
        set_frontend(args.frontend)
    config = Config.from_dict(json.loads(args.config.read_text())) if args.config else Config()
    settings = AlignmentSettings(
        min_pause_frames=args.min_pause_frames,
        min_punct_pause_frames=args.min_punct_pause_frames,
        silence_below_peak_db=args.silence_below_peak_db,
        verify_optional_liaisons=args.verify_optional_liaisons,
        bidirectional_liaisons=args.bidirectional_liaisons,
        detect_divergences=args.detect_divergences,
        check_numeric_mismatch=args.check_numeric_mismatch,
    )
    limits = {key: getattr(args, key) for key in ("max_weak_phone_fraction", "min_token_probability", "max_phone_frames",
                                                    "min_vowel_voiced", "min_phones_per_second", "max_phones_per_second",
                                                    "max_tail_rms_50ms", "max_tail_rms_20ms", "max_tail_rms_20ms_hard",
                                                    "max_tail_rms_10ms_hard", "max_tail_rms_50ms_persistent",
                                                    "max_tail_bunched_phones", "max_eos_frames", "max_sp_pause_frames",
                                                    "max_pause_onset_gap_frames", "reject_overlong_silent")}
    limits["reject_text_audio_mismatch"] = bool(args.check_numeric_mismatch)
    limits["require_divergences_checked"] = bool(args.detect_divergences)
    limits["max_tokens"] = config.max_tokens
    excluded_texts: dict[str, str] = {}
    exclude_texts_sha256 = None
    if args.exclude_texts is not None:
        exclude_texts_sha256 = file_hash(args.exclude_texts)
        for rec in json.loads(args.exclude_texts.read_text(encoding="utf-8")):
            excluded_texts[rec["text_hash"]] = rec.get("reason", "curated_text_exclusion")
    excluded_ids: dict[str, str] = {}
    exclude_ids_sha256 = None
    if args.exclude_ids is not None:
        exclude_ids_sha256 = file_hash(args.exclude_ids)
        for rec in json.loads(args.exclude_ids.read_text(encoding="utf-8")):
            excluded_ids[rec["id"]] = rec.get("reason", "curated_id_exclusion")
    started = time.time()

    def log(message):
        print(json.dumps({"elapsed": round(time.time() - started, 1), "message": message}), flush=True)

    rows = {split: load_acoustic_rows(args.features, split, config) for split in args.splits}
    if args.limit:
        rows = {split: value[:args.limit] for split, value in rows.items()}
    recognizer = PhoneRecognizer(args.device)
    feature_schema_path = args.features / "features.json"
    feature_schema_sha256 = file_hash(feature_schema_path) if feature_schema_path.exists() else None
    identity = {
        "annotation_version": ANNOTATION_VERSION, "acoustic": config.acoustic_fingerprint,
        "feature_schema_sha256": feature_schema_sha256, "frontend": frontend_fingerprint(),
        "frontend_rules": frontend_rules_fingerprint(), "frontend_rules_version": FRONTEND_RULES_VERSION,
        **frontend_runtime(), "aligner": {"model": ALIGNER_MODEL, "revision": recognizer.revision},
        "alignment": settings.to_dict(), "limits": limits, "stage": args.stage,
        "exclude_texts_sha256": exclude_texts_sha256,
        **({"exclude_ids_sha256": exclude_ids_sha256} if exclude_ids_sha256 is not None else {}),
        "refine_band": args.refine_band if args.refine else None,
        "dataset_revision": args.dataset_revision, "limit": args.limit,
        "sources": {split: file_hash(args.features / (split + ".jsonl")) for split in args.splits},
    }
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output / "annotations.json"
    migration_manifest_path = args.output / "migration_manifest.json"
    is_migrated_seed = False
    if metadata_path.exists():
        if not args.resume:
            raise FileExistsError("annotation directory exists; use --resume or a new directory")
        if json.loads(metadata_path.read_text())["identity"] != identity:
            raise ValueError("front end, aligner, settings or sources changed: these annotations are stale; use a new directory")
    else:
        # Refuse to silently reuse an orphaned raw journal of unknown provenance!
        existing_raw = [args.output / "raw" / (sp + ".jsonl") for sp in args.splits
                        if (args.output / "raw" / (sp + ".jsonl")).exists()
                        and (args.output / "raw" / (sp + ".jsonl")).stat().st_size > 0]
        if existing_raw:
            if not migration_manifest_path.exists():
                raise ValueError(
                    f"refusing to reuse orphaned raw journal without annotations.json or migration_manifest.json: {existing_raw[0]}"
                )
            is_migrated_seed = True
    atomic_json(metadata_path, {"identity": identity, "fingerprint": fingerprint, "complete": False})
    (args.output / "raw").mkdir(exist_ok=True)

    every = [row for split in args.splits for row in rows[split]]
    phonemes = phonemize_texts(every, args.output / "phonemes.jsonl", log=log)
    hashes = {split: {row["text_hash"] for row in rows[split]} for split in args.splits}
    for i, a in enumerate(args.splits):
        for b in args.splits[i + 1:]:
            if hashes[a] & hashes[b]:
                raise ValueError(f"sentence leakage between {a} and {b}")

    # Optional isolated-word cache for acoustic liaison verification (fail-closed!).
    isolated_phones_fn = None
    norm_text_cache = {}
    need_norm_and_iso = settings.verify_optional_liaisons or settings.bidirectional_liaisons
    if need_norm_and_iso:
        word_phones_cache = {}
        def _isolated_phones(word):
            w = word.lower()
            if w not in word_phones_cache:
                try:
                    res = phonemize(w)
                    ps = tuple(s for s in res.symbols if s in PHONE_SET)
                    word_phones_cache[w] = ps if ps else None
                except Exception:
                    word_phones_cache[w] = None  # Fail closed!
            return word_phones_cache[w]
        isolated_phones_fn = _isolated_phones

    def _effective_phonemized(row, record):
        if "symbols" in record:
            syms = tuple(record["symbols"])
            return Phonemized(syms, tuple(SYMBOL_TO_ID[s] for s in syms),
                              tuple(record["stress"]), tuple(phonemes[row["text_hash"]].unknown))
        return phonemes[row["text_hash"]]

    # 1. CTC alignment, journalled per utterance.
    raw = {}
    voicing = {}
    for split in args.splits:
        journal = args.output / "raw" / (split + ".jsonl")
        done = load_validated_raw_journal(
            journal, rows[split], excluded_texts, limits,
            require_provenance=is_migrated_seed,
            require_refinement_meta=(args.stage != "ctc"),
            excluded_ids=excluded_ids,
        )
        pending = [row for row in rows[split] if row["id"] not in done]
        log(f"aligning {split}: {len(pending)} pending, {len(done)} done")
        with journal.open("a", encoding="utf-8") as stream:
            for count, row in enumerate(pending, 1):
                if row["text_hash"] in excluded_texts:
                    record = {"id": row["id"], "ok": False, "reason": f"curated_exclusion:{excluded_texts[row['text_hash']]}"}
                    append(stream, record, sync=count % 200 == 0 or count == len(pending))
                    done[row["id"]] = record
                    continue
                if row["id"] in excluded_ids:
                    record = {"id": row["id"], "ok": False, "reason": f"curated_id_exclusion:{excluded_ids[row['id']]}"}
                    append(stream, record, sync=count % 200 == 0 or count == len(pending))
                    done[row["id"]] = record
                    continue
                ph = phonemes[row["text_hash"]]
                if not isinstance(ph, Phonemized):
                    record = {"id": row["id"], "ok": False, "reason": f"PhonemizeError: {ph}"}
                else:
                    item = torch.load(args.features / row["path"], map_location="cpu", weights_only=True)
                    voicing[row["id"]] = item["prosody"][:, 1].numpy() > 0.5
                    try:
                        if item["mel"].shape[0] != row["frames"]:
                            raise ValueError("frame count differs from the manifest")
                        if len(ph.ids) > config.max_tokens:
                            raise ValueError(f"too_many_tokens: {len(ph.ids)} > {config.max_tokens}")
                        norm_text = None
                        if need_norm_and_iso:
                            if frontend() == "neural":
                                th = row["text_hash"]
                                if th not in norm_text_cache:
                                    norm_text_cache[th] = normalize_french_for_g2p(row["text"])
                                norm_text = norm_text_cache[th]
                            else:
                                norm_text = row["text"]
                        durations, qc, eff_ph, dropped = align_utterance(
                            recognizer, ph, item["wave"].numpy(),
                            item["prosody"][:, 1].numpy(), config, settings,
                            norm_text=norm_text, raw_text=row["text"],
                            isolated_ends_with=isolated_phones_fn,
                            return_phonemized=True,
                            ctc_cache_dir=args.ctc_cache,
                            cache_key=row["id"],
                        )
                        record = {
                            "id": row["id"], "ok": True, "durations": durations, "qc": qc,
                            "symbols": list(eff_ph.symbols), "stress": list(eff_ph.stress),
                        }
                        if eff_ph.symbols != ph.symbols:
                            record["g2p_symbols"] = list(ph.symbols)
                    except (ValueError, RuntimeError, KeyError) as error:
                        record = {"id": row["id"], "ok": False, "reason": f"{type(error).__name__}: {error}"}
                append(stream, record, sync=count % 200 == 0 or count == len(pending))
                done[row["id"]] = record
                if count % 500 == 0:
                    log(f"aligned {split} {count}/{len(pending)}")
                    if args.device == "mps":
                        torch.mps.empty_cache()
        raw[split] = done
    del recognizer
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    # 2. Optional boundary refinement over clean rows only (exclude EVERY row failing gate()!).
    def _eligible_for_refine(row, rec):
        if not rec["ok"]:
            return False
        res = _effective_phonemized(row, rec)
        return not gate({"unknown": list(res.unknown), "tokens": list(res.ids),
                         "stress": list(res.stress), "qc": rec["qc"]}, limits)

    stages = {"ctc": {split: {key: value["durations"] for key, value in raw[split].items() if value["ok"]} for split in args.splits}}
    refinement_skipped = False
    if args.refine:
        from .refine import refine
        directories = [args.output / f"refined-{n + 1}" for n in range(args.refine)]
        can_reuse_refined = all((d / (split + ".jsonl")).exists() for d in directories for split in args.splits)
        if can_reuse_refined:
            for n, directory in enumerate(directories):
                stage = {}
                for split in args.splits:
                    recs = {r["id"]: r for r in recover(directory / (split + ".jsonl"))}
                    expected_ids = {row["id"] for row in rows[split] if _eligible_for_refine(row, raw[split][row["id"]])}
                    if set(recs) != expected_ids:
                        can_reuse_refined = False
                        break
                    for row in rows[split]:
                        if row["id"] in expected_ids:
                            exp_syms = list(_effective_phonemized(row, raw[split][row["id"]]).symbols)
                            if recs[row["id"]].get("symbols") != exp_syms:
                                can_reuse_refined = False
                                break
                    if not can_reuse_refined:
                        break
                    stage[split] = {k: r["durations"] for k, r in recs.items()}
                if not can_reuse_refined:
                    break
                stages[f"refined-{n + 1}"] = stage
        if not can_reuse_refined:
            items, owners, owner_syms = [], [], []
            for split in args.splits:
                for row in rows[split]:
                    if _eligible_for_refine(row, raw[split][row["id"]]):
                        item = torch.load(args.features / row["path"], map_location="cpu", weights_only=True)
                        eff_syms = _effective_phonemized(row, raw[split][row["id"]]).symbols
                        items.append({"symbols": eff_syms, "durations": raw[split][row["id"]]["durations"],
                                      "mel": item["mel"], "speaker": config.speakers.index(row["speaker"]),
                                      "group": row["text_hash"], "eval_only": (split != "train")})
                        owners.append((split, row["id"]))
                        owner_syms.append(list(eff_syms))
            log(f"refining {len(items)} alignments")
            refined_iters = None
            if not items:
                log("skipping refinement: 0 eligible alignments after QC filtering")
                refinement_skipped = True
                refined_iters = [[] for _ in range(args.refine)]
            else:
                try:
                    refined_iters = list(refine(items, config, args.device, args.refine, args.refine_band, log=log))
                except ValueError as err:
                    if "too few recordings" not in str(err):
                        raise
                    log(f"skipping refinement ({err}); keeping CTC durations for {len(items)} eligible alignments")
                    refinement_skipped = True
                    ctc_fallback = [list(item["durations"]) for item in items]
                    refined_iters = [ctc_fallback for _ in range(args.refine)]
            for n, durations in enumerate(refined_iters):
                directory = directories[n]
                stage = {split: {} for split in args.splits}
                stage_syms = {split: {} for split in args.splits}
                for (split, identifier), value, syms in zip(owners, durations, owner_syms):
                    stage[split][identifier] = value
                    stage_syms[split][identifier] = syms
                if not refinement_skipped:
                    directory.mkdir(exist_ok=True)
                    for split in args.splits:
                        temporary = directory / (split + ".jsonl.tmp")
                        temporary.write_text("".join(json.dumps({"id": k, "symbols": stage_syms[split][k], "durations": v}) + "\n" for k, v in stage[split].items()))
                        temporary.replace(directory / (split + ".jsonl"))
                stages[f"refined-{n + 1}"] = stage
            del items
    if args.stage not in stages:
        raise ValueError(f"unknown stage {args.stage!r}; available: {sorted(stages)}")

    # 3. Label-free timing probe for every stage, then gate and write manifests.
    probe = {}
    for name, stage in stages.items():
        collected = {voice: defaultdict(list) for voice in config.speakers}
        for split in args.splits:
            for row in rows[split]:
                if row["id"] not in stage[split]:
                    continue
                if row["id"] not in voicing:
                    voicing[row["id"]] = torch.load(args.features / row["path"], map_location="cpu", weights_only=True)["prosody"][:, 1].numpy() > 0.5
                found = boundary_offsets(_effective_phonemized(row, raw[split][row["id"]]).symbols, stage[split][row["id"]], voicing[row["id"]])
                for kind, values in found.items():
                    collected[row["speaker"]][kind].extend(values)
        probe[name] = {voice: summarize_offsets(collected[voice]) for voice in config.speakers}
        log({"timing_probe": name, **probe[name]})

    summary = {"limits": limits, "stage": args.stage, "refinement_skipped": refinement_skipped, "timing_probe": probe, "splits": {}}
    chosen = stages[args.stage]
    phone_frames = {voice: defaultdict(list) for voice in config.speakers}
    pause_tokens = Counter()
    pause_nonzero = Counter()
    stress_counts = Counter()
    for split in args.splits:
        accepted, rejected = [], []
        for row in rows[split]:
            record = raw[split][row["id"]]
            if not record["ok"]:
                rejected.append({"id": row["id"], "speaker": row["speaker"], "text": row["text"], "reasons": [record["reason"]]})
                continue
            result = _effective_phonemized(row, record)
            if row["id"] not in chosen[split]:
                # Excluded from refinement stage because raw acoustic/lattice/numeric QC already rejected it.
                pre_reasons = gate({"unknown": list(result.unknown), "tokens": list(result.ids),
                                    "stress": list(result.stress), "qc": record["qc"]}, limits)
                rej_rec = {"id": row["id"], "speaker": row["speaker"], "text": row["text"],
                           "reasons": pre_reasons or ["excluded_from_stage"], "qc": record["qc"]}
                if "g2p_symbols" in record:
                    rej_rec["g2p_symbols"] = " ".join(record["g2p_symbols"])
                rejected.append(rej_rec)
                continue
            durations = chosen[split][row["id"]]
            qc_raw_clean = _strip_internal_qc(record["qc"])
            if args.stage != "ctc":
                item = torch.load(args.features / row["path"], map_location="cpu", weights_only=True)
                qc_eff = recompute_refined_qc(
                    result.symbols, durations, record["qc"],
                    item["wave"].numpy(), item["prosody"][:, 1].numpy(), config, settings,
                    limits=limits,
                )
            else:
                qc_eff = dict(qc_raw_clean)
            entry = {"id": row["id"], "split": split, "speaker": row["speaker"], "text": row["text"], "text_hash": row["text_hash"],
                     "path": row["path"], "frames": row["frames"], "symbols": " ".join(result.symbols), "tokens": list(result.ids),
                     "stress": list(result.stress), "durations": durations, "unknown": list(result.unknown), "qc": qc_eff,
                     "provenance": {**row.get("provenance", {}), "dataset_revision": args.dataset_revision},
                     "acoustic": config.acoustic_fingerprint, "frontend": frontend_fingerprint(),
                     "frontend_rules": frontend_rules_fingerprint(), "annotation": fingerprint}
            if args.stage != "ctc":
                entry["qc_raw"] = qc_raw_clean
            if record.get("reused_from"):
                entry["provenance"]["reused_from"] = record["reused_from"]
            if "g2p_symbols" in record:
                entry["g2p_symbols"] = " ".join(record["g2p_symbols"])
            if sum(durations) != row["frames"] or len(durations) != len(result.ids):
                raise RuntimeError(f"durations of {row['id']} do not match its frames/tokens")
            reasons = gate(entry, limits)
            if reasons:
                rej_rec = {"id": row["id"], "speaker": row["speaker"], "text": row["text"], "reasons": reasons, "qc": qc_eff}
                if "g2p_symbols" in record:
                    rej_rec["g2p_symbols"] = " ".join(record["g2p_symbols"])
                rejected.append(rej_rec)
                continue
            accepted.append(entry)
            for symbol, frames, st in zip(result.symbols, durations, result.stress):
                if symbol in PHONE_SET or symbol == UNK:
                    phone_frames[row["speaker"]][symbol].append(frames)
                    stress_counts[str(st)] += 1
                else:
                    pause_tokens[symbol] += 1
                    pause_nonzero[symbol] += frames > 0
        verify_completion_invariants(split, rows[split], accepted, rejected, excluded_texts, limits, excluded_ids=excluded_ids)
        for name, payload in ((split + ".jsonl", accepted), (split + ".rejected.jsonl", rejected)):
            temporary = args.output / (name + ".tmp")
            temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in payload), encoding="utf-8")
            temporary.replace(args.output / name)
        by_voice = {voice: sum(r["speaker"] == voice for r in accepted) for voice in config.speakers}
        edit_kinds = Counter(
            f"{e.get('kind', '')}:{e.get('consonant', '')}"
            for r in accepted
            for e in (r.get("qc", {}).get("acoustic_edits") or ())
        )
        summary["splits"][split] = {
            "accepted": len(accepted), "rejected": len(rejected), "accepted_by_voice": by_voice,
            "accepted_hours": round(sum(r["frames"] for r in accepted) * config.hop / config.sample_rate / 3600, 3),
            "acoustic_edits_accepted": dict(edit_kinds),
            "rejection_reasons": dict(Counter(reason for r in rejected for reason in r["reasons"])),
            "qc_quantiles": {key: quantiles([raw[split][r["id"]]["qc"].get(key) for r in rows[split] if raw[split][r["id"]]["ok"]])
                             for key in ("token_probability_mean", "weak_phone_fraction", "max_phone_frames", "one_frame_phone_fraction",
                                         "phones_per_second", "vowel_voiced", "voiceless_voiced", "pause_voiced", "leading_frames",
                                         "trailing_frames", "pause_level_db", "max_pause_onset_gap_frames", "leading_onset_gap_frames")},
            "qc_quantiles_accepted": {key: quantiles([r["qc"].get(key) for r in accepted])
                                      for key in ("token_probability_mean", "weak_phone_fraction", "max_phone_frames", "one_frame_phone_fraction",
                                                  "phones_per_second", "vowel_voiced", "voiceless_voiced", "pause_voiced", "leading_frames",
                                                  "trailing_frames", "pause_level_db", "max_pause_onset_gap_frames", "leading_onset_gap_frames")},
        }
    summary["phone_duration_frames"] = {
        voice: {symbol: {"count": len(values), "mean": round(float(np.mean(values)), 2), "median": float(np.median(values)),
                         "one_frame": round(float(np.mean(np.asarray(values) == 1)), 3)}
                for symbol, values in sorted(table.items(), key=lambda kv: -len(kv[1]))}
        for voice, table in phone_frames.items()}
    summary["pause_tokens"] = {symbol: {"count": pause_tokens[symbol], "with_frames": round(pause_nonzero[symbol] / pause_tokens[symbol], 4)}
                               for symbol in pause_tokens}
    summary["stress_counts"] = dict(sorted(stress_counts.items()))
    complete = not args.limit and set(args.splits) == set(SPLITS)
    atomic_json(args.output / "summary.json", summary)
    atomic_json(metadata_path, {"identity": identity, "fingerprint": fingerprint, "complete": complete, "stage": args.stage,
                                "refinement_skipped": refinement_skipped, "acoustic_root": str(args.features.resolve()), "limits": limits,
                                "counts": {split: summary["splits"][split]["accepted"] for split in args.splits}})
    log({"complete": complete, "splits": {s: {k: v for k, v in summary["splits"][s].items() if k != "qc_quantiles"} for s in args.splits}})


if __name__ == "__main__":
    main()
