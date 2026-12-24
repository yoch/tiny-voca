"""Unpack fr5v binary shards and re-annotate fr5v natively with neural FrenchG2P (zero eSpeak).

Implements the selective CTC re-annotation protocol:
  1. Verifies source ``ann5v.tar.gz`` was produced at ``stage == "ctc"`` and ``complete == True``.
  2. Unpacks ``shard_0..3.bin`` via ``pack_index.jsonl.gz`` into ``<features_dir>/{train,validation}/*.pt``.
  3. Phonemizes all unique texts with neural ``FrenchG2P`` (FP32 .pt) and optionally audits FP32 vs INT8 ONNX.
  4. For utterances whose symbol sequence is unchanged (~94.5%), reuses exact ``ann5v`` durations & QC
     (mathematically identical since ``align_utterance`` depends only on symbols, wave, voiced) while updating
     ``stress``, ``frontend_rules``, and ``annotation`` fingerprints.
  5. For utterances whose symbol sequence changed (~5.5%):
     - Runs ``facebook/wav2vec2-lv-60-espeak-cv-ft`` once on GPU to obtain ``log_probs``.
     - Scores BOTH old eSpeak v3 and new FrenchG2P v2 sequences against the recording's audio.
     - For ``gn -> ɲ`` upgrades (where old had ``n j`` and new has ``ɲ``), benchmarks direct ``ɲ`` alignment
       against aligning ``n j`` and merging ``dur(ɲ) = dur(n) + dur(j)``, reporting per-voice median/mean
       durations and CTC probabilities. Uses ``--gn-strategy {auto,direct,merge}``.
     - Applies the exact same ``annotate.gate`` QC thresholds.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import concurrent.futures
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import tarfile
import time
from typing import Any

import numpy as np
import torch

from tiny_voca.align import (
    ALIGNER_MODEL,
    AlignmentSettings,
    PhoneRecognizer,
    assemble,
    frame_energy_db,
    quality,
    silence_mask,
    token_spans,
)
from tiny_voca.annotate import gate
from tiny_voca.config import ANNOTATION_VERSION, Config
from tiny_voca.g2p_fr import load_g2p
from tiny_voca.journal import atomic_json
from tiny_voca.text import (
    FRONTEND_RULES_VERSION,
    PHONE_SET,
    SYMBOL_TO_ID,
    UNK,
    frontend_fingerprint,
    frontend_rules_fingerprint,
    frontend_runtime,
    set_neural_g2p,
)


def unpack_shards(shards_dir: Path, features_dir: Path, workers: int = 8) -> dict[str, Any]:
    """Unpack shard_0..3.bin using pack_index.jsonl.gz into features_dir/{train,validation}/*.pt."""
    t0 = time.monotonic()
    idx_path = shards_dir / "pack_index.jsonl.gz"
    with gzip.open(idx_path, "rt", encoding="utf-8") as f:
        entries = [json.loads(line) for line in f if line.strip()]

    (features_dir / "train").mkdir(parents=True, exist_ok=True)
    (features_dir / "validation").mkdir(parents=True, exist_ok=True)

    # Group by shard so each worker opens one shard file sequentially.
    by_shard: dict[int, list[dict]] = defaultdict(list)
    for e in entries:
        by_shard[int(e["shard"])].append(e)

    def _unpack_one_shard(shard_id: int, items: list[dict]) -> tuple[int, int]:
        shard_path = shards_dir / f"shard_{shard_id}.bin"
        written = skipped = 0
        with shard_path.open("rb") as fh:
            for e in items:
                out_path = features_dir / e["path"]
                if out_path.exists() and out_path.stat().st_size > 0:
                    skipped += 1
                    continue
                frames = int(e["frames"])
                fh.seek(int(e["offset"]))
                w_raw = fh.read(int(e["w_bytes"]))
                m_raw = fh.read(int(e["m_bytes"]))
                p_raw = fh.read(int(e["p_bytes"]))
                if e["w_dtype"] == "i2":
                    wave = torch.from_numpy(np.frombuffer(w_raw, dtype=np.int16).copy()).float() / 32768.0
                elif e["w_dtype"] == "f4":
                    wave = torch.from_numpy(np.frombuffer(w_raw, dtype=np.float32).copy())
                else:
                    raise ValueError(f"unsupported w_dtype: {e['w_dtype']}")
                mel = torch.from_numpy(np.frombuffer(m_raw, dtype=np.float32).copy()).view(frames, 80)
                prosody = torch.from_numpy(np.frombuffer(p_raw, dtype=np.float32).copy()).view(frames, 3)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"wave": wave, "mel": mel, "prosody": prosody}, out_path)
                written += 1
        return written, skipped

    total_written = total_skipped = 0
    with concurrent.futures.ThreadPoolExecutor(min(workers, len(by_shard))) as pool:
        futs = [pool.submit(_unpack_one_shard, sid, items) for sid, items in sorted(by_shard.items())]
        for fut in futs:
            w, s = fut.result()
            total_written += w
            total_skipped += s

    dt = time.monotonic() - t0
    return {"total": len(entries), "written": total_written, "skipped": total_skipped, "seconds": round(dt, 1)}


def _align_from_log_probs(
    recognizer: PhoneRecognizer,
    symbols: tuple[str, ...],
    log_probs: np.ndarray,
    wave: np.ndarray,
    voiced: np.ndarray,
    config: Config,
    settings: AlignmentSettings,
) -> tuple[list[int], dict[str, Any], list[tuple[int, int]], list[int]]:
    frames = len(wave) // config.hop
    labels = [recognizer.label(s) for s in symbols if s in PHONE_SET or s == UNK]
    spans = token_spans(log_probs, labels, recognizer.blank)
    level = frame_energy_db(wave, config.hop, settings.energy_window)
    silent, threshold = silence_mask(level, settings)
    durations = assemble(symbols, spans, frames, silent, config.hop, config.sample_rate, settings)
    qc = quality(symbols, durations, spans, log_probs, labels, np.asarray(voiced) > 0.5, level, config.hop, config.sample_rate)
    qc["silence_threshold_db"] = round(threshold, 1)
    return durations.tolist(), qc, spans, labels


def _align_gn_merged(
    recognizer: PhoneRecognizer,
    symbols: tuple[str, ...],
    log_probs: np.ndarray,
    wave: np.ndarray,
    voiced: np.ndarray,
    config: Config,
    settings: AlignmentSettings,
) -> tuple[list[int], dict[str, Any], list[int]]:
    """Expand every ``ɲ`` in ``symbols`` to ``('n', 'j')``, align with wav2vec2, and merge dur(ɲ) = dur(n) + dur(j)."""
    expanded: list[str] = []
    mapping: list[tuple[int, int]] = []  # (start_idx, len_in_expanded) for each original token
    for sym in symbols:
        start = len(expanded)
        if sym == "ɲ":
            expanded.extend(("n", "j"))
            mapping.append((start, 2))
        else:
            expanded.append(sym)
            mapping.append((start, 1))
    exp_tuple = tuple(expanded)
    exp_durs, exp_qc, _, _ = _align_from_log_probs(recognizer, exp_tuple, log_probs, wave, voiced, config, settings)
    merged_durs = [sum(exp_durs[s : s + ln]) for s, ln in mapping]
    # Recompute phone_frames / max_phone_frames / one_frame_phone_fraction / phones_per_second on merged durations.
    phone_frames = np.array([d for s, d in zip(symbols, merged_durs) if s in PHONE_SET or s == UNK])
    pause_frames = sum(d for s, d in zip(symbols, merged_durs) if s not in PHONE_SET and s != UNK)
    speech_s = max((sum(merged_durs) - pause_frames) * config.hop / config.sample_rate, 1e-6)
    qc = dict(exp_qc)
    qc["max_phone_frames"] = int(phone_frames.max())
    qc["one_frame_phone_fraction"] = round(float((phone_frames == 1).mean()), 4)
    qc["phones_per_second"] = round(len(phone_frames) / speech_s, 2)
    qc["gn_merged"] = True
    gn_durs = [d for s, d in zip(symbols, merged_durs) if s == "ɲ"]
    return merged_durs, qc, gn_durs


def _old_nj_durations_at_gn(old_syms: list[str], old_durs: list[int], new_syms: tuple[str, ...]) -> list[int]:
    """Extract old n+j combined durations when new_syms differs from old_syms only by n j -> ɲ (exact match)."""
    i = j = 0
    found = []
    while i < len(old_syms) and j < len(new_syms):
        if old_syms[i] == new_syms[j]:
            i += 1
            j += 1
        elif i + 1 < len(old_syms) and old_syms[i] == "n" and old_syms[i + 1] == "j" and new_syms[j] == "ɲ":
            found.append(old_durs[i] + old_durs[i + 1])
            i += 2
            j += 1
        else:
            return []
    return found if (i == len(old_syms) and j == len(new_syms)) else []


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards-dir", type=Path, required=True, help="Dir containing shard_0..3.bin, pack_index.jsonl.gz, ann5v.tar.gz")
    p.add_argument("--features-dir", type=Path, required=True, help="Output dir for unpacked acoustic .pt files")
    p.add_argument("--output-dir", type=Path, required=True, help="Output dir for new native FrenchG2P annotation manifest")
    p.add_argument("--g2p", type=Path, required=True, help="FrenchG2P .pt checkpoint (FP32)")
    p.add_argument("--compare-onnx", type=Path, default=None, help="Optional INT8 ONNX to audit FP32 vs INT8 across all fr5v texts")
    p.add_argument("--config", type=Path, default=Path("configs/v2f_compact_fr5v.json"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--gn-strategy", choices=("auto", "direct", "merge"), default="auto",
                   help="How to align utterances with gn -> ɲ upgrades: auto compares prob(ɲ) vs prob(n,j)")
    p.add_argument("--skip-unpack", action="store_true")
    p.add_argument("--unpack-workers", type=int, default=8)
    args = p.parse_args()

    t_start = time.monotonic()
    config = Config.from_dict(json.loads(args.config.read_text(encoding="utf-8")))
    settings = AlignmentSettings(min_pause_frames=7)
    limits = {
        "max_weak_phone_fraction": 0.25,
        "min_token_probability": 0.5,
        "max_phone_frames": 70,
        "min_vowel_voiced": 0.5,
        "min_phones_per_second": 4.0,
        "max_phones_per_second": 30.0,
    }

    # 1. Inspect & validate source ann5v.tar.gz
    ann_tar = args.shards_dir / "ann5v.tar.gz"
    with tarfile.open(ann_tar, "r:gz") as tf:
        src_meta = json.loads(tf.extractfile("annotations.json").read().decode("utf-8"))
        assert src_meta.get("complete") is True, f"source ann5v not complete: {src_meta}"
        assert src_meta.get("stage") == "ctc", f"expected source stage=='ctc', got {src_meta.get('stage')}"
        splits_rows: dict[str, list[dict]] = {}
        for split in ("train", "validation"):
            raw = tf.extractfile(f"{split}.jsonl").read().decode("utf-8")
            splits_rows[split] = [json.loads(line) for line in raw.split("\n") if line.strip()]
    print(
        f"[1/5] Loaded source ann5v (stage={src_meta['stage']}, fp={src_meta['fingerprint'][:12]}, "
        f"train={len(splits_rows['train'])}, val={len(splits_rows['validation'])})",
        flush=True,
    )

    # 2. Unpack shards to features_dir
    if not args.skip_unpack:
        unpack_stats = unpack_shards(args.shards_dir, args.features_dir, workers=args.unpack_workers)
        print(f"[2/5] Unpacked shards: {unpack_stats}", flush=True)
    else:
        unpack_stats = {"skipped_step": True}
        print("[2/5] Skipped shard unpacking (--skip-unpack)", flush=True)

    # 3. Phonemize all unique texts with neural FrenchG2P (FP32 on GPU)
    g2p_model = set_neural_g2p(args.g2p, device=args.device)
    unique_texts: dict[str, str] = {}
    for split, rows in splits_rows.items():
        for r in rows:
            unique_texts.setdefault(r["text_hash"], r["text"])
    print(f"[3/5] Phonemizing {len(unique_texts):,} unique texts with neural FrenchG2P ({args.g2p.name})...", flush=True)
    t_ph = time.monotonic()
    phonemes: dict[str, Any] = {}
    ph_errors: list[tuple[str, str]] = []
    for h, txt in unique_texts.items():
        try:
            phonemes[h] = g2p_model.predict(txt, use_tn=True)
        except Exception as exc:
            ph_errors.append((txt[:80], repr(exc)))
    print(f"      Phonemized {len(phonemes):,} texts in {time.monotonic()-t_ph:.1f}s (errors={len(ph_errors)})", flush=True)

    # Claude Check #2: FP32 .pt vs INT8 .onnx parity across ALL 22.5k fr5v unique texts
    onnx_audit: dict[str, Any] = {}
    if args.compare_onnx is not None and args.compare_onnx.exists():
        t_ox = time.monotonic()
        g2p_onnx = load_g2p(args.compare_onnx)
        sym_diffs = stress_diffs = 0
        diff_samples = []
        for h, txt in unique_texts.items():
            if h not in phonemes:
                continue
            p_fp32 = phonemes[h]
            p_int8 = g2p_onnx.predict(txt, use_tn=True)
            if p_fp32.symbols != p_int8.symbols:
                sym_diffs += 1
                if len(diff_samples) < 10:
                    diff_samples.append({
                        "text": txt[:100],
                        "fp32": " ".join(p_fp32.symbols[1:-1]),
                        "int8": " ".join(p_int8.symbols[1:-1]),
                    })
            elif p_fp32.stress != p_int8.stress:
                stress_diffs += 1
        onnx_audit = {
            "checked": len(phonemes),
            "symbol_diffs": sym_diffs,
            "stress_only_diffs": stress_diffs,
            "seconds": round(time.monotonic() - t_ox, 1),
            "samples": diff_samples,
        }
        print(
            f"      [Audit FP32 vs INT8 ONNX] {sym_diffs}/{len(phonemes)} symbol diffs, "
            f"{stress_diffs} stress-only diffs ({onnx_audit['seconds']}s)",
            flush=True,
        )

    # 4. Selective CTC re-alignment on changed utterances + Claude Checks #1 & #3
    recognizer = PhoneRecognizer(args.device, local_files_only=False)
    print(f"[4/5] Loaded aligner {ALIGNER_MODEL} (rev={recognizer.revision[:12]})", flush=True)

    # First pass: classify utterances & measure direct ɲ vs n+j merged on all gn->ɲ utterances
    reused_counts = Counter()
    changed_rows: list[tuple[str, dict]] = []
    for split, rows in splits_rows.items():
        for r in rows:
            ph = phonemes.get(r["text_hash"])
            if ph is None:
                continue
            old_syms = tuple(r["symbols"].split())
            if ph.symbols == old_syms:
                reused_counts[split] += 1
            else:
                changed_rows.append((split, r))
    print(
        f"      Reusing exact durations: train={reused_counts['train']:,}, val={reused_counts['validation']:,}; "
        f"Re-aligning changed utterances: {len(changed_rows):,}",
        flush=True,
    )

    # Evaluate changed utterances with wav2vec2 once per utterance
    t_al = time.monotonic()
    aligned_results: dict[tuple[str, str], dict[str, Any]] = {}
    score_deltas: list[dict[str, Any]] = []
    gn_direct_probs: list[float] = []
    gn_nj_probs: list[float] = []
    gn_direct_durs_by_voice: dict[str, list[int]] = defaultdict(list)
    gn_merged_durs_by_voice: dict[str, list[int]] = defaultdict(list)
    gn_old_nj_durs_by_voice: dict[str, list[int]] = defaultdict(list)
    gn_direct_rej = gn_merged_rej = 0

    for idx, (split, r) in enumerate(changed_rows, 1):
        ph = phonemes[r["text_hash"]]
        old_syms = tuple(r["symbols"].split())
        item = torch.load(args.features_dir / r["path"], map_location="cpu", weights_only=True)
        wave = item["wave"].numpy()
        voiced = item["prosody"][:, 1].numpy()
        try:
            log_probs = recognizer.log_probs(wave, config.sample_rate)
            # Score old sequence on the exact same log_probs for fair A/B comparison
            old_labels = [recognizer.label(s) for s in old_syms if s in PHONE_SET or s == UNK]
            old_spans = token_spans(log_probs, old_labels, recognizer.blank)
            old_prob = float(np.mean([float(np.exp(log_probs[a : b + 1, lbl]).mean()) for (a, b), lbl in zip(old_spans, old_labels)]))

            # Direct alignment on new symbols
            dir_durs, dir_qc, dir_spans, dir_labels = _align_from_log_probs(
                recognizer, ph.symbols, log_probs, wave, voiced, config, settings
            )
            dir_prob = float(dir_qc["token_probability_mean"])
            is_gn_upgrade = ph.symbols.count("ɲ") > old_syms.count("ɲ")

            chosen_durs, chosen_qc, mode = dir_durs, dir_qc, "direct"
            if is_gn_upgrade:
                # Extract direct probability specifically on ɲ phones
                phone_syms = [s for s in ph.symbols if s in PHONE_SET or s == UNK]
                for sym, (a, b), lbl in zip(phone_syms, dir_spans, dir_labels):
                    if sym == "ɲ":
                        gn_direct_probs.append(float(np.exp(log_probs[a : b + 1, lbl]).mean()))
                for sym, d in zip(ph.symbols, dir_durs):
                    if sym == "ɲ":
                        gn_direct_durs_by_voice[r["speaker"]].append(int(d))
                old_nj = _old_nj_durations_at_gn(list(old_syms), list(r["durations"]), ph.symbols)
                for d in old_nj:
                    gn_old_nj_durs_by_voice[r["speaker"]].append(int(d))

                # Also compute merged n+j -> ɲ alignment
                m_durs, m_qc, m_gn_durs = _align_gn_merged(
                    recognizer, ph.symbols, log_probs, wave, voiced, config, settings
                )
                for d in m_gn_durs:
                    gn_merged_durs_by_voice[r["speaker"]].append(int(d))
                # Estimate prob of n,j spans on expanded
                exp_syms = []
                for s in ph.symbols:
                    exp_syms.extend(("n", "j") if s == "ɲ" else (s,))
                exp_phone_syms = [s for s in exp_syms if s in PHONE_SET or s == UNK]
                exp_labels = [recognizer.label(s) for s in exp_phone_syms]
                exp_spans = token_spans(log_probs, exp_labels, recognizer.blank)
                for k in range(len(exp_phone_syms) - 1):
                    if exp_phone_syms[k] == "n" and exp_phone_syms[k + 1] == "j":
                        pn = float(np.exp(log_probs[exp_spans[k][0] : exp_spans[k][1] + 1, exp_labels[k]]).mean())
                        pj = float(np.exp(log_probs[exp_spans[k + 1][0] : exp_spans[k + 1][1] + 1, exp_labels[k + 1]]).mean())
                        gn_nj_probs.append(0.5 * (pn + pj))

                if gate({"unknown": ph.unknown, "qc": dir_qc}, limits):
                    gn_direct_rej += 1
                if gate({"unknown": ph.unknown, "qc": m_qc}, limits):
                    gn_merged_rej += 1

                # Store both so auto mode can decide after seeing aggregate ɲ statistics
                aligned_results[(split, r["id"])] = {
                    "ok": True,
                    "is_gn": True,
                    "direct": (dir_durs, dir_qc),
                    "merged": (m_durs, m_qc),
                    "old_prob": old_prob,
                    "dir_prob": dir_prob,
                    "merged_prob": float(m_qc["token_probability_mean"]),
                }
            else:
                aligned_results[(split, r["id"])] = {
                    "ok": True,
                    "is_gn": False,
                    "direct": (dir_durs, dir_qc),
                    "old_prob": old_prob,
                    "dir_prob": dir_prob,
                }
                score_deltas.append({
                    "split": split,
                    "id": r["id"],
                    "speaker": r["speaker"],
                    "delta": round(dir_prob - old_prob, 4),
                    "old_prob": round(old_prob, 4),
                    "new_prob": round(dir_prob, 4),
                    "text": r["text"][:100],
                    "old": " ".join(old_syms[1:-1])[:100],
                    "new": " ".join(ph.symbols[1:-1])[:100],
                })
        except (ValueError, RuntimeError) as exc:
            aligned_results[(split, r["id"])] = {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}

        if idx % 500 == 0 or idx == len(changed_rows):
            print(f"      Aligned {idx}/{len(changed_rows)} changed utterances ({time.monotonic()-t_al:.1f}s)", flush=True)

    # Decide gn strategy if auto
    mean_gn_dir = float(np.mean(gn_direct_probs)) if gn_direct_probs else 1.0
    mean_gn_nj = float(np.mean(gn_nj_probs)) if gn_nj_probs else 0.0
    if args.gn_strategy == "auto":
        # If wav2vec2 gives notably lower confidence to ɲ than to n+j (< 0.55 or gap > 0.15), merge n+j!
        use_gn_merge = bool(gn_direct_probs) and (mean_gn_dir < 0.55 or (mean_gn_nj - mean_gn_dir) > 0.15)
    else:
        use_gn_merge = args.gn_strategy == "merge"

    print(
        f"      [Audit ɲ] count={len(gn_direct_probs)}, mean prob(ɲ direct)={mean_gn_dir:.3f} vs prob(n,j)={mean_gn_nj:.3f}, "
        f"direct_rej={gn_direct_rej}, merged_rej={gn_merged_rej} -> chosen={'merge(n+j->ɲ)' if use_gn_merge else 'direct(ɲ)'}",
        flush=True,
    )
    gn_voice_summary = {}
    for v in config.speakers:
        d_dir = gn_direct_durs_by_voice.get(v, [])
        d_mrg = gn_merged_durs_by_voice.get(v, [])
        d_old = gn_old_nj_durs_by_voice.get(v, [])
        gn_voice_summary[v] = {
            "count": len(d_dir),
            "direct_median": round(float(np.median(d_dir)), 2) if d_dir else None,
            "merged_median": round(float(np.median(d_mrg)), 2) if d_mrg else None,
            "old_nj_median": round(float(np.median(d_old)), 2) if d_old else None,
        }
        print(f"        voice {v}: {gn_voice_summary[v]}", flush=True)

    # 5. Assemble final manifests with clean neural identity & fingerprints
    rules_fp = frontend_rules_fingerprint()
    vocab_fp = frontend_fingerprint()
    merged_count = sum(1 for v in aligned_results.values() if v.get("ok") and v.get("is_gn") and use_gn_merge)
    direct_count = sum(1 for v in aligned_results.values() if v.get("ok") and not (v.get("is_gn") and use_gn_merge))
    identity = {
        "annotation_version": ANNOTATION_VERSION,
        "acoustic": config.acoustic_fingerprint,
        "frontend": vocab_fp,
        "frontend_rules": rules_fp,
        "frontend_rules_version": FRONTEND_RULES_VERSION,
        **frontend_runtime(),
        "derived_from": src_meta["fingerprint"],
        "aligner": {"model": ALIGNER_MODEL, "revision": recognizer.revision},
        "alignment": settings.to_dict(),
        "gn_strategy": "merge" if use_gn_merge else "direct",
        "reused_utterances": dict(reused_counts),
        "realigned_direct": direct_count,
        "realigned_gn_merged": merged_count,
        "dataset_revision": src_meta["identity"].get("dataset_revision", "fr5v-v1"),
    }
    ann_fp = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_counts = {}
    split_rej = {}
    for split in ("train", "validation"):
        accepted, rejected = [], []
        for r in splits_rows[split]:
            ph = phonemes.get(r["text_hash"])
            if ph is None:
                rejected.append({"id": r["id"], "speaker": r["speaker"], "text": r["text"], "reasons": ["g2p_error"]})
                continue
            old_syms = tuple(r["symbols"].split())
            if ph.symbols == old_syms:
                durations = list(r["durations"])
                qc = dict(r["qc"])
            else:
                res = aligned_results[(split, r["id"])]
                if not res.get("ok"):
                    rejected.append({"id": r["id"], "speaker": r["speaker"], "text": r["text"], "reasons": [res.get("reason", "align_failed")]})
                    continue
                if res.get("is_gn") and use_gn_merge:
                    durations, qc = res["merged"]
                else:
                    durations, qc = res["direct"]
            if len(ph.ids) > config.max_tokens or r["frames"] > config.max_frames:
                rejected.append({"id": r["id"], "speaker": r["speaker"], "text": r["text"], "reasons": ["exceeds_model_limits"]})
                continue
            if sum(durations) != r["frames"] or len(durations) != len(ph.ids):
                rejected.append({"id": r["id"], "speaker": r["speaker"], "text": r["text"], "reasons": ["length_mismatch"]})
                continue
            if any(d < 1 for t, d in zip(ph.ids, durations) if t in {SYMBOL_TO_ID[p] for p in PHONE_SET} | {SYMBOL_TO_ID[UNK]}):
                rejected.append({"id": r["id"], "speaker": r["speaker"], "text": r["text"], "reasons": ["zero_phone_frame"]})
                continue
            entry = {
                "id": r["id"],
                "split": split,
                "speaker": r["speaker"],
                "text": r["text"],
                "text_hash": r["text_hash"],
                "path": r["path"],
                "frames": r["frames"],
                "symbols": " ".join(ph.symbols),
                "tokens": list(ph.ids),
                "stress": list(ph.stress),
                "durations": durations,
                "unknown": list(ph.unknown),
                "qc": qc,
                "provenance": r.get("provenance", {}),
                "acoustic": config.acoustic_fingerprint,
                "frontend": vocab_fp,
                "frontend_rules": rules_fp,
                "annotation": ann_fp,
            }
            reasons = gate(entry, limits)
            if reasons:
                rejected.append({"id": r["id"], "speaker": r["speaker"], "text": r["text"], "reasons": reasons, "qc": qc})
                continue
            accepted.append(entry)

        (args.output_dir / f"{split}.jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in accepted), encoding="utf-8"
        )
        (args.output_dir / f"{split}.rejected.jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rejected), encoding="utf-8"
        )
        split_counts[split] = len(accepted)
        split_rej[split] = {
            "count": len(rejected),
            "reasons": dict(Counter(rsn.split(":")[0] for x in rejected for rsn in x["reasons"])),
        }

    atomic_json(
        args.output_dir / "annotations.json",
        {
            "identity": identity,
            "fingerprint": ann_fp,
            "complete": True,
            "stage": "ctc",
            "acoustic_root": str(args.features_dir.resolve()),
            "limits": limits,
            "counts": split_counts,
        },
    )

    # Sort score deltas to highlight both biggest improvements and worst drops
    score_deltas.sort(key=lambda x: x["delta"])
    improved = sum(1 for x in score_deltas if x["delta"] > 0.01)
    worsened = sum(1 for x in score_deltas if x["delta"] < -0.01)
    drops_gt_015 = [x for x in score_deltas if x["delta"] < -0.15]
    report = {
        "elapsed_seconds": round(time.monotonic() - t_start, 1),
        "unpack": unpack_stats,
        "counts": split_counts,
        "rejected": split_rej,
        "reused": dict(reused_counts),
        "realigned_direct": direct_count,
        "realigned_gn_merged": merged_count,
        "frontend_rules": rules_fp,
        "annotation_fingerprint": ann_fp,
        "onnx_audit": onnx_audit,
        "gn_audit": {
            "count": len(gn_direct_probs),
            "mean_prob_direct": round(mean_gn_dir, 4),
            "mean_prob_nj": round(mean_gn_nj, 4),
            "direct_rejections": gn_direct_rej,
            "merged_rejections": gn_merged_rej,
            "chosen_strategy": "merge" if use_gn_merge else "direct",
            "by_voice": gn_voice_summary,
        },
        "non_gn_ctc_score_audit": {
            "count": len(score_deltas),
            "mean_delta": round(float(np.mean([x["delta"] for x in score_deltas])), 4) if score_deltas else 0.0,
            "median_delta": round(float(np.median([x["delta"] for x in score_deltas])), 4) if score_deltas else 0.0,
            "improved_gt_001": improved,
            "worsened_gt_001": worsened,
            "drops_gt_015_count": len(drops_gt_015),
            "worst_20": score_deltas[:20],
            "best_10": score_deltas[-10:][::-1],
        },
    }
    atomic_json(args.output_dir / "reannotate_report.json", report)
    print(f"[5/5] Done in {report['elapsed_seconds']}s -> {args.output_dir}", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "non_gn_ctc_score_audit"}, indent=2, ensure_ascii=False), flush=True)
    print("Non-gn CTC score audit:", json.dumps({k: v for k, v in report["non_gn_ctc_score_audit"].items() if k not in ("worst_20", "best_10")}, indent=2), flush=True)
    print("Worst 10 CTC drops:")
    for item in score_deltas[:10]:
        print(f"  delta={item['delta']:+.3f} ({item['old_prob']:.2f}->{item['new_prob']:.2f}) [{item['speaker']}] {item['text']}")
        print(f"    OLD: {item['old']}")
        print(f"    NEW: {item['new']}")


if __name__ == "__main__":
    main()
