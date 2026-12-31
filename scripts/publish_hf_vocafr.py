#!/usr/bin/env python3
"""Reproducible stage, verification, and atomic Hugging Face publisher for ymelka/vocafr (Model + Static Space).

Default mode is --dry-run (strictly local, zero remote mutations).

Usage:
  # 1. Stage locally + verify GGUFs, SIMD/UI/WASM tests, synthesize 10 WAV samples, compute SHA-256s:
  python scripts/publish_hf_vocafr.py --verify \
    --standard-gguf web/public/vocafr/assets/vocafr-standard.gguf \
    --lite-gguf web/public/vocafr/assets/vocafr-lite.gguf

  # 2. Publish atomically to HF Model & Space (requires HF_TOKEN, zero [TBD_*] markers, and --allow-publish):
  python scripts/publish_hf_vocafr.py --publish --allow-publish --tag v1.0.0 \
    --standard-gguf ... --lite-gguf ... [--standard-pt ... --lite-pt ... --g2p-pt ...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_TEXT = "Le rendez-vous est fixé à 14h42 au 25 rue Victor Hugo."
EXPECTED_STD_VOICES = ["claire", "camille", "sophie", "thomas", "david", "bruno"]
EXPECTED_LITE_VOICES = ["camille", "sophie", "david", "bruno"]

JS_ALLOWLIST = [
    "tiny-voca.js",
    "g2p_fr.js",
    "kernels.js",
    "simd.js",
    "tiny-voca-simd.wasm",
    "text.js",
    "worker_fr.js",
    "say_fr.mjs",
]

SPACE_ROOT_ALLOWLIST = [
    "index.html",
    "vocafr.css",
    "vocafr.js",
    "worker_vocafr.js",
    "fonts.css",
    "og.png",
    "LICENSES.md",
]

SPACE_FONTS_ALLOWLIST = [
    "bricolage-grotesque-latin.woff2",
    "bricolage-grotesque-latin-ext.woff2",
    "inter-latin.woff2",
    "inter-latin-ext.woff2",
    "OFL-Bricolage-Grotesque.txt",
    "OFL-Inter.txt",
]

SPACE_LIB_ALLOWLIST = [
    "tiny-voca.js",
    "g2p_fr.js",
    "kernels.js",
    "simd.js",
    "tiny-voca-simd.wasm",
    "player.js",
]

MODEL_GITATTRIBUTES = """*.gguf filter=lfs diff=lfs merge=lfs -text
*.pt filter=lfs diff=lfs merge=lfs -text
*.wav filter=lfs diff=lfs merge=lfs -text
*.wasm filter=lfs diff=lfs merge=lfs -text
"""

SPACE_GITATTRIBUTES = """*.gguf filter=lfs diff=lfs merge=lfs -text
*.wasm filter=lfs diff=lfs merge=lfs -text
*.woff2 filter=lfs diff=lfs merge=lfs -text
*.png filter=lfs diff=lfs merge=lfs -text
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_real_binary(path: Path, magic: bytes | None = None, min_bytes: int = 1024) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required artifact: {path}")
    size = path.stat().st_size
    if size < min_bytes:
        raise ValueError(f"Artifact suspiciously small ({size} B < {min_bytes} B): {path}")
    head = path.read_bytes()[:64]
    if head.startswith(b"version https://git-lfs.github.com/spec"):
        raise ValueError(f"Git-LFS pointer detected instead of real binary bytes: {path}")
    if magic and not head.startswith(magic):
        raise ValueError(f"Bad magic header for {path}: got {head[:len(magic)]!r}, expected {magic!r}")


def git_head_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def run_cmd(cmd: list[str], cwd: Path = ROOT) -> None:
    print(f"+ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, check=True)


def verify_and_generate_samples(std_gguf: Path, lite_gguf: Path, samples_dir: Path) -> dict:
    """Parse both GGUFs via the shipped JS+WASM runtime, assert voice order/24kHz/G2P, and write 10 sample WAVs."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    node_script = r"""
import fs from "node:fs";
import path from "node:path";
import { readGGUF, TinyVoca } from "./js/tiny-voca.js";
import { fromGGUF, utterancesOfFr, synthesizeSplitFr } from "./js/g2p_fr.js";
import { initSimd, isSimdReady } from "./js/simd.js";

const [stdPath, litePath, outDir, text] = process.argv.slice(1);
const ok = await initSimd();
if (!ok || !isSimdReady()) throw new Error("WASM SIMD128 failed to initialize during verify");

function writeWav(file, samples, sr = 24000) {
  let peak = 0;
  for (let i = 0; i < samples.length; i++) {
    if (!Number.isFinite(samples[i])) throw new Error(`non-finite sample in ${file} at ${i}`);
    const a = Math.abs(samples[i]);
    if (a > peak) peak = a;
  }
  if (!(peak > 0.05)) throw new Error(`silent audio in ${file}: peak=${peak}`);
  const scale = peak > 0.99 ? 0.99 / peak : 1.0;
  const buf = Buffer.alloc(44 + samples.length * 2);
  buf.write("RIFF", 0); buf.writeUInt32LE(36 + samples.length * 2, 4); buf.write("WAVEfmt ", 8);
  buf.writeUInt32LE(16, 16); buf.writeUInt16LE(1, 20); buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sr, 24); buf.writeUInt32LE(sr * 2, 28); buf.writeUInt16LE(2, 32); buf.writeUInt16LE(16, 34);
  buf.write("data", 36); buf.writeUInt32LE(samples.length * 2, 40);
  for (let i = 0; i < samples.length; i++) {
    const v = Math.max(-1, Math.min(1, samples[i] * scale));
    buf.writeInt16LE(Math.round(v * 32767), 44 + i * 2);
  }
  fs.writeFileSync(file, buf);
  return { samples: samples.length, seconds: +(samples.length / sr).toFixed(2), peak: +peak.toFixed(4) };
}

const report = {};
for (const [ed, p, expVoices] of [
  ["standard", stdPath, ["claire", "camille", "sophie", "thomas", "david", "bruno"]],
  ["lite", litePath, ["camille", "sophie", "david", "bruno"]],
]) {
  const raw = fs.readFileSync(p);
  const file = readGGUF(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
  const tts = new TinyVoca(file);
  const g2p = fromGGUF(file);
  if (!tts.simdActive || !tts._simd.vocoderActive) throw new Error(`SIMD B2 inactive on ${ed}`);
  if (tts.config.sample_rate !== 24000) throw new Error(`Expected 24 kHz on ${ed}, got ${tts.config.sample_rate}`);
  if (JSON.stringify(tts.voices) !== JSON.stringify(expVoices)) {
    throw new Error(`Voice mismatch on ${ed}: got ${JSON.stringify(tts.voices)}, expected ${JSON.stringify(expVoices)}`);
  }
  const edDir = path.join(outDir, ed);
  fs.mkdirSync(edDir, { recursive: true });
  const voiceStats = {};
  for (const voice of expVoices) {
    const utts = utterancesOfFr(text, g2p, tts.config.max_tokens - 12);
    const chunks = [];
    const seedRef = { n: 42 };
    for (const u of utts) {
      for (const piece of synthesizeSplitFr(tts, g2p, u, { voice, speed: 1.0, seedRef })) {
        chunks.push(piece.audio);
      }
    }
    const total = chunks.reduce((a, b) => a + b.length, 0);
    const pcm = new Float32Array(total);
    let off = 0;
    for (const ch of chunks) { pcm.set(ch, off); off += ch.length; }
    voiceStats[voice] = writeWav(path.join(edDir, `${voice}.wav`), pcm, tts.config.sample_rate);
  }
  report[ed] = {
    bytes: raw.length,
    voices: tts.voices,
    voice_speeds: tts.voiceSpeeds,
    sample_rate: tts.config.sample_rate,
    micro_tn_version: g2p.microTnVersion ?? null,
    samples: voiceStats,
  };
}
console.log(JSON.stringify(report, null, 2));
"""
    res = subprocess.run(
        ["node", "--input-type=module", "-e", node_script, str(std_gguf), str(lite_gguf), str(samples_dir), SAMPLE_TEXT],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Node GGUF verification failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return json.loads(res.stdout)


def stage_release(args: argparse.Namespace, stage_root: Path) -> tuple[Path, Path, dict]:
    std_gguf = Path(args.standard_gguf).resolve()
    lite_gguf = Path(args.lite_gguf).resolve()
    ensure_real_binary(std_gguf, magic=b"GGUF", min_bytes=2_000_000)
    ensure_real_binary(lite_gguf, magic=b"GGUF", min_bytes=1_500_000)

    model_dir = stage_root / "model"
    space_dir = stage_root / "space"
    model_dir.mkdir(parents=True, exist_ok=True)
    space_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stage Model repo allowlist
    model_readme = (ROOT / "hf/vocafr/README.md").read_text(encoding="utf-8")
    if args.publish and "[TBD_" in model_readme:
        raise RuntimeError("Refusing to --publish while [TBD_*] placeholders remain in hf/vocafr/README.md!")
    (model_dir / "README.md").write_text(model_readme, encoding="utf-8")
    (model_dir / ".gitattributes").write_text(MODEL_GITATTRIBUTES, encoding="utf-8")
    shutil.copy2(ROOT / "LICENSE", model_dir / "LICENSE")
    shutil.copy2(ROOT / "web/public/vocafr/LICENSES.md", model_dir / "LICENSES.md")
    shutil.copy2(std_gguf, model_dir / "vocafr-standard.gguf")
    shutil.copy2(lite_gguf, model_dir / "vocafr-lite.gguf")

    js_out = model_dir / "js"
    js_out.mkdir(exist_ok=True)
    for name in JS_ALLOWLIST:
        src = ROOT / "js" / name
        if name.endswith(".wasm"):
            ensure_real_binary(src, magic=b"\x00asm", min_bytes=4096)
        shutil.copy2(src, js_out / name)

    # Optional PyTorch inference checkpoints
    pt_map = {
        "vocafr-standard.pt": args.standard_pt,
        "vocafr-lite.pt": args.lite_pt,
        "g2p-fr.pt": args.g2p_pt,
    }
    if any(pt_map.values()):
        pt_out = model_dir / "pytorch"
        pt_out.mkdir(exist_ok=True)
        for dst_name, src_str in pt_map.items():
            if not src_str:
                continue
            src = Path(src_str).resolve()
            ensure_real_binary(src, min_bytes=100_000)
            shutil.copy2(src, pt_out / dst_name)

    # Synthesize & verify all 10 sample WAVs from the exact staged GGUFs
    synth_report = verify_and_generate_samples(
        model_dir / "vocafr-standard.gguf",
        model_dir / "vocafr-lite.gguf",
        model_dir / "samples",
    )

    # Generate checksums.sha256 for every file in model_dir
    lines = []
    for f in sorted(p for p in model_dir.rglob("*") if p.is_file() and p.name != "checksums.sha256"):
        rel = f.relative_to(model_dir).as_posix()
        lines.append(f"{sha256_file(f)}  {rel}")
    (model_dir / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. Stage Static Space allowlist (with byte-identical GGUFs on Space origin)
    web_src = ROOT / "web/public/vocafr"
    shutil.copy2(ROOT / "hf/vocafr-space/README.md", space_dir / "README.md")
    (space_dir / ".gitattributes").write_text(SPACE_GITATTRIBUTES, encoding="utf-8")
    for name in SPACE_ROOT_ALLOWLIST:
        src = web_src / name
        if name.endswith(".png"):
            ensure_real_binary(src, magic=b"\x89PNG", min_bytes=4096)
        shutil.copy2(src, space_dir / name)

    (space_dir / "fonts").mkdir(exist_ok=True)
    for name in SPACE_FONTS_ALLOWLIST:
        shutil.copy2(web_src / "fonts" / name, space_dir / "fonts" / name)

    (space_dir / "lib").mkdir(exist_ok=True)
    for name in SPACE_LIB_ALLOWLIST:
        shutil.copy2(web_src / "lib" / name, space_dir / "lib" / name)

    (space_dir / "assets").mkdir(exist_ok=True)
    shutil.copy2(model_dir / "vocafr-standard.gguf", space_dir / "assets/vocafr-standard.gguf")
    shutil.copy2(model_dir / "vocafr-lite.gguf", space_dir / "assets/vocafr-lite.gguf")

    return model_dir, space_dir, synth_report


def run_verification_suite() -> None:
    run_cmd(["node", "scripts/sync_web_lib.mjs", "--check"])
    run_cmd(["node", "wasm/verify_wasm.mjs", "js/tiny-voca-simd.wasm"])
    run_cmd(["node", "js/test/vocafr_ui.test.mjs"])
    run_cmd(["node", "js/test/simd.test.mjs"])
    run_cmd(["node", "js/test/vocoder_b2.test.mjs"])


def print_manifest(label: str, root_dir: Path) -> None:
    files = sorted(p for p in root_dir.rglob("*") if p.is_file())
    total_bytes = sum(p.stat().st_size for p in files)
    print(f"\n=== {label} ({len(files)} files, {total_bytes / 1e6:.2f} MB) ===")
    for p in files:
        rel = p.relative_to(root_dir).as_posix()
        print(f"  {sha256_file(p)[:12]}  {p.stat().st_size:>10,} B  {rel}")


def publish_repo(api, repo_id: str, repo_type: str, local_dir: Path, message: str, tag: str | None) -> str:
    from huggingface_hub import CommitOperationAdd

    api.create_repo(repo_id=repo_id, repo_type=repo_type, exist_ok=True, private=False, space_sdk="static" if repo_type == "space" else None)
    info = api.repo_info(repo_id=repo_id, repo_type=repo_type)
    parent_sha = info.sha

    ops = []
    for p in sorted(f for f in local_dir.rglob("*") if f.is_file()):
        ops.append(CommitOperationAdd(path_in_repo=p.relative_to(local_dir).as_posix(), path_or_fileobj=str(p)))

    commit = api.create_commit(
        repo_id=repo_id,
        repo_type=repo_type,
        operations=ops,
        commit_message=message,
        parent_commit=parent_sha,
    )
    commit_oid = getattr(commit, "oid", None) or api.repo_info(repo_id=repo_id, repo_type=repo_type).sha
    print(f"PUBLISHED {repo_type}:{repo_id} @ {commit_oid}")
    if tag:
        api.create_tag(repo_id=repo_id, repo_type=repo_type, tag=tag, revision=commit_oid, exist_ok=False)
        print(f"TAGGED {repo_type}:{repo_id} -> {tag}")
    return commit_oid


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage, verify, and publish ymelka/vocafr Model + Static Space.")
    ap.add_argument("--standard-gguf", required=True, help="Path to verified vocafr-standard.gguf")
    ap.add_argument("--lite-gguf", required=True, help="Path to verified vocafr-lite.gguf")
    ap.add_argument("--standard-pt", default=None, help="Optional path to vocafr-standard.pt inference checkpoint")
    ap.add_argument("--lite-pt", default=None, help="Optional path to vocafr-lite.pt inference checkpoint")
    ap.add_argument("--g2p-pt", default=None, help="Optional path to g2p-fr.pt checkpoint")
    ap.add_argument("--model-repo", default="ymelka/vocafr")
    ap.add_argument("--space-repo", default="ymelka/vocafr")
    ap.add_argument("--stage-dir", default=None, help="Persist staged model/ & space/ dirs here instead of temp")
    ap.add_argument("--verify", action="store_true", help="Run full JS/WASM/UI verification suite before staging")
    ap.add_argument("--publish", action="store_true", help="Upload staged Model and Space to Hugging Face")
    ap.add_argument("--allow-publish", action="store_true", help="Explicit safety confirmation required with --publish")
    ap.add_argument("--tag", default=None, help="Optional immutable release tag (e.g. v1.0.0)")
    args = ap.parse_args()

    if args.publish and not args.allow_publish:
        raise SystemExit("Refusing to publish without --allow-publish (safety guard).")

    if args.verify or args.publish:
        run_verification_suite()

    if args.stage_dir:
        stage_root = Path(args.stage_dir).resolve()
        if stage_root.exists():
            shutil.rmtree(stage_root)
        stage_root.mkdir(parents=True)
        cleanup = False
    else:
        stage_root = Path(tempfile.mkdtemp(prefix="vocafr_hf_stage_"))
        cleanup = True

    try:
        model_dir, space_dir, synth_report = stage_release(args, stage_root)
        print(f"\nSource Git SHA: {git_head_sha()}")
        print(f"Target Model  : https://huggingface.co/{args.model_repo}")
        print(f"Target Space  : https://huggingface.co/spaces/{args.space_repo}")
        print("\n=== GGUF & 10-Voice Synthesis Verification ===")
        print(json.dumps(synth_report, indent=2))
        print_manifest(f"MODEL STAGE ({args.model_repo})", model_dir)
        print_manifest(f"SPACE STAGE ({args.space_repo})", space_dir)

        if not args.publish:
            print("\nDRY-RUN COMPLETE (zero remote mutations).")
            return

        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN")
        api = HfApi(token=token) if token else HfApi()
        msg = f"Release VocaFR ({args.tag or 'update'}) from git {git_head_sha()[:12]}"
        publish_repo(api, args.model_repo, "model", model_dir, msg, args.tag)
        publish_repo(api, args.space_repo, "space", space_dir, msg, args.tag)
    finally:
        if cleanup:
            shutil.rmtree(stage_root, ignore_errors=True)


if __name__ == "__main__":
    main()
