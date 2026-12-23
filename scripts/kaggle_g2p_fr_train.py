"""End-to-end Kaggle 2x T4 distillation, training, evaluation & export runner for ``FrenchG2P``.

Designed to run inside a Kaggle GPU T4 x2 kernel with:
  - attached code dataset ``tvfr-g2p-code`` (containing src/, scripts/, tests/, configs/, docs/experiments/)
  - internet enabled (installs espeak-ng 1.51, spaCy FR, downloads CC0 Common Voice FR + Lexique383 +
    ymelka/tiny-voca-french GGUF Q8_0 for single-file merging).

Trains two candidate architectures in parallel on the 2 T4 GPUs (FP16 + GradScaler):
  - GPU 0 (cuda:0): 4-block FrenchG2P (903k params, 1.33 MB Q8_0, ~7.43 MB merged)
  - GPU 1 (cuda:1): 6-block FrenchG2P (~1.30M params, ~1.76 MB Q8_0, ~7.86 MB merged)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


WORK_DIR = Path("/kaggle/working")
TMP_DIR = Path("/tmp/tiny-voca-g2p")


def _run(cmd: list[str], cwd: Path | None = None, env: dict | None = None, check: bool = True) -> subprocess.CompletedProcess:
    print(f"+ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=cwd, env=env, check=check)


def _locate_code_root() -> Path:
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.exists():
        # Handle any Kaggle dataset mount path (unpacked directly or nested inside repo/).
        for match in sorted(kaggle_in.rglob("g2p_fr.py")):
            if match.parts[-3:] == ("src", "tiny_voca", "g2p_fr.py"):
                return match.parents[2]
        # Fallback: extract single bundle tarball if Kaggle kept it packed.
        import tarfile
        for tgz in sorted(kaggle_in.rglob("*.tar.gz")):
            extract_dir = TMP_DIR / "unpacked_code"
            if extract_dir.exists():
                shutil.rmtree(extract_dir)
            extract_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tgz, "r:gz") as tf:
                tf.extractall(extract_dir)
            for match in sorted(extract_dir.rglob("g2p_fr.py")):
                if match.parts[-3:] == ("src", "tiny_voca", "g2p_fr.py"):
                    return match.parents[2]
    # Local fallback for dry-runs
    here = Path(__file__).resolve().parents[1]
    if (here / "src/tiny_voca/g2p_fr.py").exists():
        return here
    raise FileNotFoundError("Could not locate tiny-voca G2P code dataset under /kaggle/input")


def _install_deps() -> None:
    if shutil.which("espeak-ng") is None:
        _run(["apt-get", "update", "-qq"])
        _run(["apt-get", "install", "-y", "-qq", "espeak-ng", "libespeak-ng1"])
    _run(["espeak-ng", "--version"])
    _run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv"], check=False)

    # Install lightweight missing Python deps cleanly.
    needed = []
    for mod, pkg in (
        ("spacy", "spacy"),
        ("onnx", "onnx"),
        ("onnxruntime", "onnxruntime"),
        ("huggingface_hub", "huggingface_hub"),
    ):
        try:
            __import__(mod)
        except ImportError:
            needed.append(pkg)
    if needed:
        _run([sys.executable, "-m", "pip", "install", "-q", *needed])

    # Ensure French spaCy model is present (prefer lg for stronger POS disambiguation, fallback md -> sm).
    has_spacy_fr = False
    try:
        import spacy
        for m in ("fr_core_news_lg", "fr_core_news_md", "fr_core_news_sm"):
            try:
                spacy.load(m)
                has_spacy_fr = True
                print(f"spaCy model ready: {m}", flush=True)
                break
            except OSError:
                continue
    except Exception:
        pass
    if not has_spacy_fr:
        for m in ("fr_core_news_lg", "fr_core_news_md", "fr_core_news_sm"):
            res = _run([sys.executable, "-m", "spacy", "download", m], check=False)
            if res.returncode == 0:
                break


def _verify_onnx_parity(ckpt_path: Path, fp32_path: Path, int8_path: Path, benchmark_path: Path) -> dict:
    import numpy as np
    import onnxruntime as ort
    import torch
    from tiny_voca.g2p_fr import decode_ctc_greedy, encode_chars, load_g2p_checkpoint, normalize_french_for_g2p

    model = load_g2p_checkpoint(ckpt_path)
    s32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    s8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    cases = json.loads(benchmark_path.read_text(encoding="utf-8"))
    fp32_diffs = 0
    int8_diffs = 0
    for c in cases:
        norm = normalize_french_for_g2p(c["text"])
        ids = np.array([encode_chars(norm)], dtype=np.int64)
        with torch.inference_mode():
            pt_ctc = model(torch.from_numpy(ids))[0][0].argmax(-1).tolist()
        o32_ctc = s32.run(None, {"char_ids": ids})[0][0].tolist()
        o8_ctc = s8.run(None, {"char_ids": ids})[0][0].tolist()
        pt_dec = decode_ctc_greedy(pt_ctc)
        if decode_ctc_greedy(o32_ctc).ids != pt_dec.ids or decode_ctc_greedy(o32_ctc).stress != pt_dec.stress:
            fp32_diffs += 1
        if decode_ctc_greedy(o8_ctc).ids != pt_dec.ids or decode_ctc_greedy(o8_ctc).stress != pt_dec.stress:
            int8_diffs += 1
    return {"total": len(cases), "fp32_diffs": fp32_diffs, "int8_diffs": int8_diffs}


def main() -> None:
    t_start = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    _install_deps()

    code_src = _locate_code_root()
    repo = TMP_DIR / "repo"
    if repo.exists():
        shutil.rmtree(repo)
    shutil.copytree(code_src, repo)
    print(f"Copied code from {code_src} -> {repo}", flush=True)

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{repo / 'src'}:{env.get('PYTHONPATH', '')}"
    env["PYTHONUNBUFFERED"] = "1"
    sys.path.insert(0, str(repo / "src"))

    # 1. Measure offline teacher ceiling on E01 before distillation.
    print("\n=== STEP 1: Teacher ceiling check ===", flush=True)
    teacher_json = WORK_DIR / "teacher_ceiling.json"
    _run(
        [
            sys.executable, "scripts/train_g2p_fr.py", "check-teacher",
            "--use-spacy-pos",
            "--spacy-model", "fr_core_news_lg",
            "--json-out", str(teacher_json),
        ],
        cwd=repo,
        env=env,
    )
    teacher_report = json.loads(teacher_json.read_text(encoding="utf-8"))
    print(f"Teacher E01 ceiling: {teacher_report['exact']}/{teacher_report['total']} ({teacher_report['acc']}%) PER={teacher_report['per']}%", flush=True)
    if teacher_report["acc"] < 97.0:
        raise RuntimeError(f"Teacher ceiling too low ({teacher_report['acc']}% < 97.0%) — aborting distillation!")

    # 2. Build raw French corpus (+ strictly natural held-out val texts) & distill train/val JSONL.
    print("\n=== STEP 2: Build corpus & distill train/val ===", flush=True)
    texts_path = TMP_DIR / "texts_fr.txt"
    val_texts_path = TMP_DIR / "val_texts_fr.txt"
    train_jsonl = TMP_DIR / "g2p_fr_train.jsonl"
    val_jsonl = TMP_DIR / "g2p_fr_val.jsonl"
    build_stats_json = WORK_DIR / "build_data_stats.json"

    _run(
        [
            sys.executable, "scripts/build_g2p_corpus_fr.py",
            "--cache-dir", str(TMP_DIR / "raw_cache"),
            "--output", str(texts_path),
            "--val-output", str(val_texts_path),
            "--val-count", "5500",
            "--wiki-count", "360000",
            "--collector-count", "70000",
            "--lexique-words", "90000",
            "--synthetic-count", "65000",
        ],
        cwd=repo,
        env=env,
    )
    _run(
        [
            sys.executable, "scripts/train_g2p_fr.py", "build-data",
            "--texts", str(texts_path),
            "--val-texts", str(val_texts_path),
            "--output", str(train_jsonl),
            "--val-output", str(val_jsonl),
            "--val-count", "5000",
            "--upsample", "3",
            "--use-spacy-pos",
            "--spacy-model", "fr_core_news_lg",
            "--workers", "4",
            "--json-out", str(build_stats_json),
        ],
        cwd=repo,
        env=env,
    )
    build_stats = json.loads(build_stats_json.read_text(encoding="utf-8"))
    shutil.copy2(val_jsonl, WORK_DIR / "g2p_fr_val.jsonl")

    # 3. Launch 4-block and 6-block training in parallel on 2x T4 (or sequentially on 1 GPU).
    import torch
    n_gpus = torch.cuda.device_count()
    print(f"\n=== STEP 3: Training on {n_gpus} GPU(s) ===", flush=True)

    runs = [
        {
            "name": "g2p_4blk_v2",
            "gpu": 0,
            "channels": "160",
            "feedforward": "448",
            "blocks": "convnext:1,attn,convnext:2,attn",
            "lr": "1.2e-3",
            "steps": "60000",
            "batch_size": "256",
        },
        {
            "name": "g2p_4blk_wide_v2",
            "gpu": 1 if n_gpus >= 2 else 0,
            "channels": "192",
            "feedforward": "512",
            "blocks": "convnext:1,attn,convnext:2,attn",
            "lr": "1.1e-3",
            "steps": "60000",
            "batch_size": "256",
        },
    ]

    def _train_cmd(spec: dict) -> list[str]:
        return [
            sys.executable, "scripts/train_g2p_fr.py", "train",
            "--train", str(train_jsonl),
            "--val", str(val_jsonl),
            "--val-max-rows", "2000",
            "--benchmark", "tests/french_phoneme_benchmark.json",
            "--output", str(TMP_DIR / "runs" / spec["name"]),
            "--device", f"cuda:{spec['gpu']}" if n_gpus > 0 else "cpu",
            "--amp", "auto",
            "--steps", spec["steps"],
            "--batch-size", spec["batch_size"],
            "--lr", spec["lr"],
            "--weight-decay", "0.02",
            "--dropout", "0.05",
            "--strip-cap-accent-prob", "0.08",
            "--channels", spec["channels"],
            "--feedforward", spec["feedforward"],
            "--blocks", spec["blocks"],
            "--upsample", "3",
            "--num-workers", "2",
            "--log-every", "500",
            "--eval-every", "4000",
        ]

    if n_gpus >= 2:
        procs = []
        handles = []
        for spec in runs:
            log_p = WORK_DIR / f"train_{spec['name']}.log"
            fh = log_p.open("w", encoding="utf-8")
            handles.append((spec["name"], log_p, fh))
            cmd = _train_cmd(spec)
            print(f"Launching {spec['name']} on cuda:{spec['gpu']}: {' '.join(cmd)}", flush=True)
            procs.append((spec["name"], subprocess.Popen(cmd, cwd=repo, env=env, stdout=fh, stderr=subprocess.STDOUT)))

        # Periodically tail both logs until both complete.
        while any(p.poll() is None for _, p in procs):
            time.sleep(60)
            for name, log_p, fh in handles:
                fh.flush()
                lines = log_p.read_text(encoding="utf-8", errors="ignore").splitlines()
                tail = lines[-1] if lines else "(starting)"
                print(f"[{int(time.time() - t_start)}s] {name}: {tail}", flush=True)

        for _, _, fh in handles:
            fh.close()
        for name, p in procs:
            if p.returncode != 0:
                log_tail = (WORK_DIR / f"train_{name}.log").read_text(encoding="utf-8")[-2000:]
                raise RuntimeError(f"Training {name} failed with exit code {p.returncode}:\n{log_tail}")
    else:
        for spec in runs:
            _run(_train_cmd(spec), cwd=repo, env=env)

    # 4. Final full-val evaluation + GGUF Q8_0 merge + ONNX FP32/INT8 export + parity verification.
    print("\n=== STEP 4: Final Evaluation & Export ===", flush=True)
    from huggingface_hub import hf_hub_download
    from tiny_voca.g2p_fr import export_g2p_onnx, load_g2p_checkpoint

    base_v2f_gguf = Path(hf_hub_download("ymelka/tiny-voca-french", "gguf/tiny-voca-french-q8_0.gguf"))
    print(f"Downloaded base V2-F GGUF Q8_0: {base_v2f_gguf} ({base_v2f_gguf.stat().st_size:,} bytes)", flush=True)

    summary = {
        "elapsed_s": 0.0,
        "teacher_e01": {"exact": teacher_report["exact"], "total": teacher_report["total"], "acc": teacher_report["acc"], "per": teacher_report["per"]},
        "build_stats": build_stats,
        "models": {},
    }

    for spec in runs:
        name = spec["name"]
        best_ckpt = TMP_DIR / "runs" / name / "g2p_best.pt"
        dst_ckpt = WORK_DIR / f"{name}_best.pt"
        shutil.copy2(best_ckpt, dst_ckpt)

        # Full evaluation on ALL natural val rows + 272 E01 cases (on GPU if available)
        eval_json = WORK_DIR / f"eval_{name}.json"
        _run(
            [
                sys.executable, "scripts/train_g2p_fr.py", "eval",
                "--checkpoint", str(dst_ckpt),
                "--val", str(val_jsonl),
                "--benchmark", "tests/french_phoneme_benchmark.json",
                "--device", "cuda:0" if n_gpus > 0 else "cpu",
                "--json-out", str(eval_json),
            ],
            cwd=repo,
            env=env,
        )
        eval_report = json.loads(eval_json.read_text(encoding="utf-8"))

        # Export standalone Q8_0 GGUF + merged single-file Q8_0 GGUF
        standalone_gguf = WORK_DIR / f"{name}_q8_0.gguf"
        merged_gguf = WORK_DIR / f"tiny-voca-fr-v2f-{name}-q8_0.gguf"
        _run(
            [sys.executable, "scripts/export_g2p_gguf.py", "--checkpoint", str(dst_ckpt), "--output", str(standalone_gguf)],
            cwd=repo,
            env=env,
        )
        _run(
            [
                sys.executable, "scripts/export_g2p_gguf.py",
                "--checkpoint", str(dst_ckpt),
                "--merge-gguf", str(base_v2f_gguf),
                "--output", str(merged_gguf),
            ],
            cwd=repo,
            env=env,
        )

        # Export ONNX FP32 + INT8 per-channel & verify E01 parity
        model = load_g2p_checkpoint(dst_ckpt)
        fp32_onnx = WORK_DIR / f"{name}_fp32.onnx"
        int8_onnx = WORK_DIR / f"{name}_int8.onnx"
        onnx_sizes = export_g2p_onnx(model, fp32_onnx, quantize_int8_path=int8_onnx)
        onnx_parity = _verify_onnx_parity(dst_ckpt, fp32_onnx, int8_onnx, repo / "tests/french_phoneme_benchmark.json")

        summary["models"][name] = {
            "blocks": spec["blocks"],
            "params": sum(p.numel() for p in model.parameters()),
            "val": eval_report["val"],
            "e01": {k: v for k, v in eval_report["e01"].items() if k != "failures"},
            "e01_failure_count": len(eval_report["e01"]["failures"]),
            "sizes_bytes": {
                "ckpt": dst_ckpt.stat().st_size,
                "standalone_q8_gguf": standalone_gguf.stat().st_size,
                "merged_q8_gguf": merged_gguf.stat().st_size,
                **onnx_sizes,
            },
            "onnx_parity": onnx_parity,
        }
        print(f"=== {name} DONE ===\n{json.dumps(summary['models'][name], indent=2, ensure_ascii=False)}", flush=True)

    summary["elapsed_s"] = round(time.time() - t_start, 1)
    (WORK_DIR / "summary_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL DONE in {summary['elapsed_s']:.1f}s! Summary saved to {WORK_DIR / 'summary_report.json'}", flush=True)


if __name__ == "__main__":
    main()
