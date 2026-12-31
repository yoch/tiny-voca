#!/usr/bin/env python3
"""Auditable selective migration of untouched raw alignment records between annotation versions.

Refuses untracked or incomplete source directories, tags every reused raw row with
explicit ``reused_from`` origin metadata (source fingerprint, alignment/lattice versions,
and migration reason), and writes ``migration_manifest.json`` so ``tiny_voca.annotate``
can verify provenance on startup.

Never modifies the source directory or overwrites an existing destination ``annotations.json``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tiny_voca.annotate import SPLITS, migrate_raw_journal
from tiny_voca.g2p_fr import normalize_french_for_g2p


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True, help="Completed source alignment directory")
    parser.add_argument("--dst", type=Path, required=True, help="New destination alignment directory")
    parser.add_argument("--features", type=Path, required=True, help="Acoustic features directory (<split>.jsonl)")
    parser.add_argument("--reason", required=True, help="Human-readable reason for selective reuse")
    parser.add_argument("--realign-regex", default=None,
                        help="Case-insensitive regex matched against BOTH raw text and Micro-TN normalized text")
    parser.add_argument("--realign-reject-reason", action="append", default=[],
                        help="Re-align any clip whose raw QC reject reasons contain this substring (repeatable)")
    parser.add_argument("--realign-ids-file", type=Path, default=None,
                        help="Optional file with one clip ID per line to force re-alignment")
    parser.add_argument("--copy-phonemes", action="store_true",
                        help="Copy phonemes.jsonl only when frontend/G2P identity is unchanged")
    args = parser.parse_args()

    pat = re.compile(args.realign_regex, re.IGNORECASE) if args.realign_regex else None
    force_ids = set()
    if args.realign_ids_file is not None:
        force_ids = {l.strip() for l in args.realign_ids_file.read_text(encoding="utf-8").splitlines() if l.strip()}
    reject_filters = tuple(args.realign_reject_reason)
    norm_cache: dict[str, str] = {}

    def selector(row: dict, rec: dict) -> bool:
        if row["id"] in force_ids:
            return True
        qc = rec.get("qc") or {}
        if reject_filters:
            all_rej = list(qc.get("lattice_reject_reasons") or ()) + list(qc.get("divergence_reject_reasons") or ())
            if rec.get("reason"):
                all_rej.append(str(rec["reason"]))
            if any(f in r for f in reject_filters for r in all_rej):
                return True
        if pat is not None:
            raw_t = row.get("text", "")
            if pat.search(raw_t):
                return True
            th = row["text_hash"]
            if th not in norm_cache:
                norm_cache[th] = normalize_french_for_g2p(raw_t)
            if pat.search(norm_cache[th]):
                return True
        return False

    manifest = migrate_raw_journal(args.src, args.dst, args.features, selector, reason=args.reason, splits=SPLITS)
    if args.copy_phonemes and (args.src / "phonemes.jsonl").exists():
        shutil.copy2(args.src / "phonemes.jsonl", args.dst / "phonemes.jsonl")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
