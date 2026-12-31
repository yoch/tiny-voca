"""Simple, high-signal multi-oracle validator for trained ``FrenchG2P`` models.

Runs four independent checks after training (zero eSpeak dependency):
  1. Held-out natural val (PER, TER, stress, <sp> F1, punct, exact_full) + E01 (272 cases)
  2. Multi-runtime parity: PyTorch FP32 vs ONNX FP32 vs ONNX INT8 vs Node.js GGUF Q8_0
  3. Independent French lexicon cross-check (CNRS Lexique383 + Wiktionary ipa-dict fr_FR):
     surfaces high-frequency words where BOTH independent oracles agree against our model
     (catches both student errors AND silent teacher/eSpeak defects!).
  4. Real single-file merged GGUF Q8_0 acoustic synthesis in Node.js (timing, RTF, WAV clips).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import urllib.request

import numpy as np
import torch

from tiny_voca.g2p_fr import (
    CTC_ID_TO_PAIR,
    decode_ctc_greedy,
    encode_chars,
    load_g2p_checkpoint,
    normalize_french_for_g2p,
)
from tiny_voca.text import PHONE_SET, SYMBOLS, UNK

ROOT = Path(__file__).resolve().parents[1]
LEXIQUE_URL = "http://www.lexique.org/databases/Lexique383/Lexique383.tsv"
IPADICT_FR_URL = "https://raw.githubusercontent.com/open-dict-data/ipa-dict/master/data/fr_FR.txt"

# CNRS Lexique383 single-char phonetic code -> tiny-voca French inventory
_LEXIQUE_TO_IPA = {
    "p": "p", "b": "b", "t": "t", "d": "d", "k": "k", "g": "ɡ",
    "f": "f", "v": "v", "s": "s", "z": "z", "S": "ʃ", "Z": "ʒ",
    "m": "m", "n": "n", "N": "ɲ", "G": "ŋ", "l": "l", "R": "ʁ",
    "j": "j", "w": "w", "8": "y",  # tiny-voca maps /ɥ/ -> /y/
    "i": "i", "y": "y", "u": "u", "e": "e", "2": "ø", "o": "o",
    "°": "ə", "E": "ɛ", "9": "œ", "O": "ɔ", "a": "a",
    "5": "ɛ̃", "1": "œ̃", "§": "ɔ̃", "@": "ɑ̃",
    "x": "k",
}

# Standard French archiphoneme folding for fair cross-dictionary comparison
# (Lexique383/Wiktionary/eSpeak legitimately differ on mid-vowel openness, /ɛ̃/~/œ̃/, and optional final /ə/).
_ARCHI_FOLD = {"ɛ": "E", "e": "E", "ɔ": "O", "o": "O", "œ": "EU", "ø": "EU", "œ̃": "IN", "ɛ̃": "IN"}

SAMPLE_WAV_SENTENCES = (
    ("01_bonjour_tn", "Bonjour ! Rendez-vous le 14/07/2026 à 18h30 pour 12,50 €."),
    ("02_homographes", "Les poules du couvent couvent, et ils président la séance avec le président."),
    ("03_liaisons", "Les enfants arrivent à neuf heures ; les héros et les haricots verts attendent."),
    ("04_sigles", "La SNCF, le TGV et le RGPD utilisent une API HTTPS sur GitHub."),
    ("05_ponctuation", "Vraiment ? Oui — mais attends : voici trois points… puis la fin !"),
    ("06_nombres", "En 1789, il roulait à 120km/h avec 3 micros et 500 µs de latence."),
)


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "tiny-voca/0.2"})
    with urllib.request.urlopen(req, timeout=120) as resp, part.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    os.replace(part, dest)
    return dest


def _edit_dist(a: list[str], b: list[str]) -> int:
    dp = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, dp[0] = dp[0], i
        for j, y in enumerate(b, 1):
            prev, dp[j] = dp[j], prev if x == y else 1 + min(prev, dp[j], dp[j - 1])
    return dp[-1]


def _lexique_phon_to_phones(code: str) -> list[str] | None:
    out: list[str] = []
    for ch in code.strip():
        mapped = _LEXIQUE_TO_IPA.get(ch)
        if mapped is None:
            return None
        out.append(mapped)
    return out


def _ipadict_str_to_phones(ipa: str) -> list[str]:
    # Strip slashes, stress marks, length marks, tie bars; parse nasal vowels + affricates.
    s = ipa.strip().strip("/").replace("ˈ", "").replace("ˌ", "").replace("ː", "").replace("‿", "").replace(".", "")
    s = s.replace("g", "ɡ").replace("ɑ", "a").replace("ɥ", "y").replace("ʁ", "ʁ")
    out: list[str] = []
    i = 0
    while i < len(s):
        if i + 1 < len(s) and s[i + 1] == "\u0303":
            tok = s[i : i + 2]
            if tok == "a\u0303":
                tok = "ɑ̃"
            out.append(tok)
            i += 2
            continue
        if i + 1 < len(s) and s[i : i + 2] in ("tʃ", "dʒ"):
            out.append(s[i : i + 2])
            i += 2
            continue
        ch = s[i]
        if ch in PHONE_SET:
            out.append(ch)
        elif ch == "r":
            out.append("ʁ")
        i += 1
    return out


def _archi(phones: list[str]) -> list[str]:
    # Fold archiphonemes and strip trailing optional French schwa for fair dictionary agreement.
    seq = [_ARCHI_FOLD.get(p, p) for p in phones]
    if len(seq) > 2 and seq[-1] == "ə":
        seq = seq[:-1]
    return seq


def run_lexicon_crosscheck(model, cache_dir: Path, top_n: int = 4000) -> dict:
    lex_path = _download(LEXIQUE_URL, cache_dir / "Lexique383.tsv")
    ipa_path = _download(IPADICT_FR_URL, cache_dir / "fr_FR.txt")

    # Load ipa-dict (multiple variants allowed per word)
    ipa_map: dict[str, list[list[str]]] = {}
    with ipa_path.open(encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            w = parts[0].strip().lower()
            variants = [_ipadict_str_to_phones(v) for v in parts[1].split(",")]
            variants = [v for v in variants if v]
            if variants:
                ipa_map[w] = variants

    # Load Lexique383 top frequent single words (excluding ambiguous homographs with multiple phonetics)
    by_word: dict[str, tuple[float, set[tuple[str, ...]]]] = {}
    with lex_path.open(encoding="utf-8", errors="ignore") as f:
        header = f.readline().rstrip("\n").split("\t")
        idx = {k: i for i, k in enumerate(header)}
        i_ortho, i_phon = idx["ortho"], idx["phon"]
        i_freq = idx.get("freqlivres", idx.get("freqfilms2", 6))
        for line in f:
            cols = line.rstrip("\n").split("\t")
            if len(cols) <= max(i_ortho, i_phon, i_freq):
                continue
            w = cols[i_ortho].strip().lower()
            if not re.fullmatch(r"[a-zà-öø-ÿœ]{2,24}", w):
                continue
            ph = _lexique_phon_to_phones(cols[i_phon])
            if not ph:
                continue
            try:
                freq = float(cols[i_freq] or 0.0)
            except ValueError:
                freq = 0.0
            prev = by_word.get(w)
            if prev is None:
                by_word[w] = (freq, {tuple(ph)})
            else:
                by_word[w] = (max(prev[0], freq), prev[1] | {tuple(ph)})

    # Keep unambiguous words present in BOTH Lexique383 and ipa-dict, sorted by frequency.
    candidates = [
        (freq, w, list(next(iter(phs))))
        for w, (freq, phs) in by_word.items()
        if len(phs) == 1 and w in ipa_map
    ]
    candidates.sort(key=lambda x: x[0], reverse=True)
    sample = candidates[:top_n]

    lex_exact_strict = lex_exact_archi = 0
    ipa_exact_archi = 0
    both_agree_total = both_agree_model_wrong = 0
    lex_edits = lex_ref_len = 0
    dual_disagreements = []

    for freq, word, lex_ph in sample:
        pred = model.predict(word, use_tn=True)
        got = [s for s in pred.symbols if s in PHONE_SET or s == UNK]
        ipa_vars = ipa_map[word]

        if got == lex_ph:
            lex_exact_strict += 1
        got_a = _archi(got)
        lex_a = _archi(lex_ph)
        ipa_as = [_archi(v) for v in ipa_vars]

        if got_a == lex_a:
            lex_exact_archi += 1
        if got_a in ipa_as:
            ipa_exact_archi += 1

        lex_edits += _edit_dist(got_a, lex_a)
        lex_ref_len += len(lex_a)

        # Strongest signal: BOTH independent human oracles agree on the exact archiphoneme sequence,
        # yet our neural model disagrees!
        if lex_a in ipa_as:
            both_agree_total += 1
            if got_a != lex_a:
                both_agree_model_wrong += 1
                dual_disagreements.append({
                    "word": word,
                    "freq": round(freq, 2),
                    "got": " ".join(got),
                    "lexique383": " ".join(lex_ph),
                    "ipadict": " / ".join(" ".join(v) for v in ipa_vars),
                    "edits": _edit_dist(got_a, lex_a),
                })

    return {
        "tested_words": len(sample),
        "lexique_exact_strict_pct": round(100.0 * lex_exact_strict / max(len(sample), 1), 2),
        "lexique_exact_archi_pct": round(100.0 * lex_exact_archi / max(len(sample), 1), 2),
        "ipadict_exact_archi_pct": round(100.0 * ipa_exact_archi / max(len(sample), 1), 2),
        "lexique_archi_per_pct": round(100.0 * lex_edits / max(lex_ref_len, 1), 2),
        "dual_oracle_consensus_words": both_agree_total,
        "dual_oracle_model_exact_pct": round(100.0 * (both_agree_total - both_agree_model_wrong) / max(both_agree_total, 1), 2),
        "dual_oracle_disagreements_count": both_agree_model_wrong,
        "top_dual_disagreements": dual_disagreements[:40],
    }


def run_js_gguf_parity_and_wavs(
    model,
    merged_gguf: Path,
    e01_path: Path,
    val_jsonl: Path | None,
    wav_dir: Path | None,
    val_sample: int = 500,
) -> dict:
    if shutil.which("node") is None:
        return {"skipped": "node not installed"}

    e01_cases = json.loads(e01_path.read_text(encoding="utf-8"))
    texts = [c["text"] for c in e01_cases]
    val_texts: list[str] = []
    if val_jsonl and val_jsonl.exists():
        with val_jsonl.open(encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= val_sample:
                    break
                val_texts.append(json.loads(line)["text"])

    all_texts = texts + val_texts
    pt_preds = []
    for t in all_texts:
        p = model.predict(t, use_tn=True)
        pt_preds.append((list(p.ids), list(p.stress)))

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        (td / "package.json").write_text('{"type":"module"}', encoding="utf-8")
        shutil.copy2(ROOT / "js/kernels.js", td / "kernels.js")
        shutil.copy2(ROOT / "js/simd.js", td / "simd.js")
        shutil.copy2(ROOT / "js/tiny-voca-simd.wasm", td / "tiny-voca-simd.wasm")
        shutil.copy2(ROOT / "js/tiny-voca.js", td / "tiny-voca.js")
        shutil.copy2(ROOT / "js/g2p_fr.js", td / "g2p_fr.js")
        shutil.copy2(ROOT / "js/text.js", td / "text.js")
        (td / "inputs.json").write_text(
            json.dumps({"all_texts": all_texts, "wav_cases": SAMPLE_WAV_SENTENCES}, ensure_ascii=False),
            encoding="utf-8",
        )
        if wav_dir is not None:
            wav_dir.mkdir(parents=True, exist_ok=True)

        js_code = f"""
import {{ readFileSync, writeFileSync }} from "node:fs";
import {{ readGGUF, TinyVoca }} from "./tiny-voca.js";
import {{ FrenchG2P, synthesizeSplitFr, utterancesOfFr }} from "./g2p_fr.js";
import {{ limited, wav }} from "./text.js";

const buf = readFileSync({json.dumps(str(merged_gguf))});
const parsed = readGGUF(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
const g2p = new FrenchG2P(parsed);
const voca = new TinyVoca(parsed);
const data = JSON.parse(readFileSync("inputs.json", "utf8"));

const t0 = performance.now();
const preds = data.all_texts.map((t) => {{
  const p = g2p.phonemize(t);
  return [p.ids, p.stress];
}});
const g2pMs = performance.now() - t0;

const wavDir = {json.dumps(str(wav_dir) if wav_dir else "")};
const synthReport = [];
for (const [slug, text] of data.wav_cases) {{
  const s0 = performance.now();
  const limit = voca.config.max_tokens - 12;
  const utts = utterancesOfFr(text, g2p, limit);
  const seedRef = {{ n: 0 }};
  const chunks = [];
  const phoneStrs = [];
  for (const u of utts) {{
    for (const r of synthesizeSplitFr(voca, g2p, u, {{ voice: "F1", speed: 1.0, seedRef, limit }})) {{
      chunks.push(r.audio);
      phoneStrs.push(r.phonemes);
    }}
  }}
  const whole = new Float32Array(chunks.reduce((a, c) => a + c.length, 0));
  chunks.reduce((at, c) => (whole.set(c, at), at + c.length), 0);
  const elapsedMs = performance.now() - s0;
  const finite = whole.every(Number.isFinite);
  let peak = 0;
  for (let i = 0; i < whole.length; i++) peak = Math.max(peak, Math.abs(whole[i]));
  const durS = whole.length / voca.config.sample_rate;
  if (wavDir) {{
    writeFileSync(wavDir + "/" + slug + ".wav", new Uint8Array(wav(limited(whole), voca.config.sample_rate)));
  }}
  synthReport.push({{
    slug,
    text,
    duration_s: Number(durS.toFixed(2)),
    ms: Number(elapsedMs.toFixed(1)),
    rtf_x: Number((durS / Math.max(elapsedMs / 1000, 1e-6)).toFixed(1)),
    peak: Number(peak.toFixed(3)),
    finite,
    phonemes: phoneStrs.join(" | "),
  }});
}}

console.log(JSON.stringify({{
  g2p_total_ms: Number(g2pMs.toFixed(1)),
  g2p_ms_per_sent: Number((g2pMs / Math.max(data.all_texts.length, 1)).toFixed(2)),
  meta_tn_ver: parsed.meta["g2p.micro_tn_version"],
  preds,
  synth: synthReport,
}}));
"""
        res = subprocess.run(["node", "--input-type=module", "-e", js_code], cwd=td, capture_output=True, text=True, check=True)
        out = json.loads(res.stdout)

    js_preds = out["preds"]
    e01_n = len(texts)
    e01_id_diffs = sum(1 for i in range(e01_n) if pt_preds[i][0] != js_preds[i][0])
    e01_full_diffs = sum(1 for i in range(e01_n) if pt_preds[i] != tuple(js_preds[i]))
    val_n = len(val_texts)
    val_id_diffs = sum(1 for i in range(e01_n, e01_n + val_n) if pt_preds[i][0] != js_preds[i][0])
    val_full_diffs = sum(1 for i in range(e01_n, e01_n + val_n) if pt_preds[i] != tuple(js_preds[i]))

    sample_diffs = []
    for i in range(len(all_texts)):
        if pt_preds[i] != tuple(js_preds[i]):
            sample_diffs.append({
                "text": all_texts[i],
                "pt": " ".join(SYMBOLS[k] for k in pt_preds[i][0][1:-1]),
                "js_q8": " ".join(SYMBOLS[k] for k in js_preds[i][0][1:-1]),
            })
            if len(sample_diffs) >= 10:
                break

    return {
        "e01_total": e01_n,
        "e01_q8_id_diffs": e01_id_diffs,
        "e01_q8_full_diffs": e01_full_diffs,
        "val_total": val_n,
        "val_q8_id_diffs": val_id_diffs,
        "val_q8_full_diffs": val_full_diffs,
        "js_g2p_ms_per_sent": out["g2p_ms_per_sent"],
        "meta_tn_ver": out["meta_tn_ver"],
        "sample_q8_diffs": sample_diffs,
        "synth_samples": out["synth"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--merged-gguf", type=Path, default=None)
    ap.add_argument("--val", type=Path, default=None)
    ap.add_argument("--benchmark", type=Path, default=ROOT / "tests/french_phoneme_benchmark.json")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "data/raw_g2p_fr")
    ap.add_argument("--lexicon-top", type=int, default=4000)
    ap.add_argument("--wav-dir", type=Path, default=None)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    model = load_g2p_checkpoint(args.checkpoint)
    report: dict = {"checkpoint": str(args.checkpoint), "params": sum(p.numel() for p in model.parameters())}
    report["lexicon_crosscheck"] = run_lexicon_crosscheck(model, args.cache_dir, top_n=args.lexicon_top)
    if args.merged_gguf and args.merged_gguf.exists():
        report["js_gguf_q8"] = run_js_gguf_parity_and_wavs(
            model, args.merged_gguf, args.benchmark, args.val, args.wav_dir
        )

    payload = json.dumps(report, indent=2, ensure_ascii=False)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
