"""ONNX parity, dynamic INT8 and CPU speed of trained checkpoints.

    python scripts/onnx_int8_bench.py --checkpoint tier2.pt --baseline fr5v.pt --output out/ [--voices F1,M1]

For each checkpoint: export with ``--optimized`` twice (external noise, for exact comparisons; and the
release graph), quantize both to dynamic INT8 (MatMul weights only; the vocoder heads, the prosody head
and the cepstrum-to-spectrum projections stay FP32), then report

- parity PyTorch <-> ONNX FP32 on real sentences, same noise: max |diff|, RMS diff, log-mel distance;
- FP32 <-> INT8 on the same sentences and noise: changed durations, DTW-aligned log-mel distance (sample
  figures only when the lengths agree), against a floor: FP32 with another noise draw;
- file sizes;
- median real-time factor (audio seconds per compute second) at 1 and 4 threads for a short (~3 s),
  medium (~6 s) and long (~12 s) sentence, release graphs FP32 and INT8.

Writes report.json and the WAV files (torch, onnx, int8) for listening.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from tiny_voca.export import Exportable, export
from tiny_voca.infer import load_model
from tiny_voca.losses import SpectralLoss
from tiny_voca.text import phonemize

PARITY = (
    "Bonjour ! Voici tiny voca en français.",
    "Me promets-tu de m'appeler dès ton arrivée à Marseille ?",
    "Il fait très beau aujourd'hui, et je me sens vraiment détendu.",
    "As-tu vraiment payé quarante-deux euros et cinquante centimes pour cela ?",
    "Les chaussettes de l'archiduchesse sont-elles sèches, archi-sèches ?",
)
TIMED = {
    "court": "Bonjour ! Voici tiny voca en français.",
    "moyen": "Je n'arrive pas à croire qu'il soit déjà neuf heures et demie ; nous devrions partir maintenant !",
    "long": "Après un long et difficile voyage à travers les montagnes, les voyageurs atteignirent enfin le petit village, "
            "où ils furent accueillis avec un repas chaud et un endroit pour dormir.",
}
KEEP_FP32 = ("harmonic", "noise", "prosody_head", "response", "aperiodic")


def session(path, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def feeds(phones, voice, noise=None):
    one = lambda value: np.array([value], dtype=np.float32)
    feed = {"tokens": np.array([phones.ids], dtype=np.int64), "stress": np.array([phones.stress], dtype=np.int64),
            "voice": np.array([voice], dtype=np.int64), "speed": one(1.0), "pitch_shift": one(0.0), "pitch_range": one(1.0)}
    if noise is not None:
        feed["noise"] = noise
    return feed


def excluded_nodes(path):
    """MatMul/Gemm nodes that touch the sensitive heads or the cepstrum projections stay FP32."""
    graph = onnx.load(str(path)).graph
    out = []
    for node in graph.node:
        if node.op_type not in ("MatMul", "Gemm"):
            continue
        names = [node.name, *node.input]
        if any(key in name for name in names for key in KEEP_FP32):
            out.append(node.name)
    return out


def quantize(src, dst):
    keep = excluded_nodes(src)
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"],
                     nodes_to_exclude=keep)
    return keep


_SPECTRAL = {}


def log_mel(audio, rate):
    """The training loss's log-mel (1024/256, 80 bands)."""
    if rate not in _SPECTRAL:
        _SPECTRAL[rate] = SpectralLoss(rate)
    with torch.no_grad():
        return _SPECTRAL[rate].log_mel(torch.from_numpy(np.ascontiguousarray(audio)).float()[None])


def dtw_l1(x, y):
    """Mean L1 distance between log-mel frames along the best monotonic alignment (x, y: [bands, frames])."""
    x, y = x.T.numpy(), y.T.numpy()
    cost = np.abs(x[:, None, :] - y[None, :, :]).mean(-1)
    n, m = cost.shape
    acc = np.full((n + 1, m + 1), np.inf)
    steps = np.zeros((n + 1, m + 1))
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            prev = min((acc[i - 1, j - 1], steps[i - 1, j - 1]), (acc[i - 1, j], steps[i - 1, j]), (acc[i, j - 1], steps[i, j - 1]))
            acc[i, j], steps[i, j] = prev[0] + cost[i - 1, j - 1], prev[1] + 1
    return float(acc[n, m] / steps[n, m])


def compare(a, b, rate):
    """Sample-level figures only when the lengths agree; the log-mel distance is DTW-aligned, so a changed duration
    does not count as a changed sound."""
    ma, mb = log_mel(a, rate)[0], log_mel(b, rate)[0]
    out = {"same_length": len(a) == len(b), "log_mel_dtw_l1": round(dtw_l1(ma, mb), 5)}
    if len(a) == len(b):
        out.update(max_abs=float(np.abs(a - b).max()), rms=float(np.sqrt(np.mean((a - b) ** 2))),
                   log_mel_l1=float((ma - mb).abs().mean()))
    return out


def rtf(sess, phones, voice, rate, repeats=7):
    feed = feeds(phones, voice)
    for _ in range(2):
        audio = sess.run(None, feed)[0]
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        sess.run(None, feed)
        times.append(time.perf_counter() - start)
    seconds = audio.shape[1] / rate
    return {"audio_s": round(seconds, 2), "compute_s": round(statistics.median(times), 4),
            "rtfx": round(seconds / statistics.median(times), 1)}


def bench(name, checkpoint, out, voices):
    model = load_model(checkpoint, "cpu", check_frontend=False)
    c = model.config
    rate, hop = c.sample_rate, c.hop
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    exact, release = d / "exact.onnx", d / "release.onnx"
    export(model, exact, external_noise=True, optimized=True)
    export(model, release, external_noise=False, optimized=True)
    exact8, release8 = d / "exact.int8.onnx", d / "release.int8.onnx"
    kept = quantize(exact, exact8)
    quantize(release, release8)
    report = {"checkpoint": str(checkpoint), "params": sum(p.numel() for p in model.parameters()),
              "sizes_mb": {p.name: round(p.stat().st_size / 1e6, 2) for p in (exact, release, exact8, release8)},
              "int8_kept_fp32_nodes": len(kept), "parity": [], "rtf": []}
    s32, s8 = session(exact, 4), session(exact8, 4)
    wrapper = Exportable(model, external_noise=True).eval()
    for number, text in enumerate(PARITY):
        phones = phonemize(text)
        for voice_name in voices:
            voice = c.speakers.index(voice_name)
            tokens, stress = torch.tensor([phones.ids]), torch.tensor([phones.stress])
            noise = torch.randn(hop * c.max_frames, generator=torch.Generator().manual_seed(number))[None]
            one = lambda value: torch.tensor([value])
            with torch.no_grad():
                reference, _ = wrapper(tokens, stress, torch.tensor([voice]), one(1.0), one(0.0), one(1.0), noise)
            reference = reference[0].numpy()
            fp32, d32 = s32.run(None, feeds(phones, voice, noise.numpy()))
            int8, d8 = s8.run(None, feeds(phones, voice, noise.numpy()))
            fp32, int8 = fp32[0], int8[0]
            other = torch.randn(hop * c.max_frames, generator=torch.Generator().manual_seed(1000 + number))[None]
            fp32_other = s32.run(None, feeds(phones, voice, other.numpy()))[0][0]   # floor: same model, other noise
            report["parity"].append({"sentence": number, "voice": voice_name, "seconds": round(len(reference) / rate, 2),
                                     "int8_durations_changed": int((d32 != d8).sum()), "tokens": int(d32.size),
                                     "int8_frames_delta": int(d8.sum() - d32.sum()),
                                     "torch_vs_onnx": compare(reference, fp32, rate), "fp32_vs_int8": compare(fp32, int8, rate),
                                     "noise_floor": compare(fp32, fp32_other, rate)})
            for tag, audio in (("torch", reference), ("onnx", fp32), ("int8", int8)):
                sf.write(d / f"s{number}-{voice_name}-{tag}.wav", audio, rate)
    for threads in (1, 4):
        r32, r8 = session(release, threads), session(release8, threads)
        for length, text in TIMED.items():
            phones = phonemize(text)
            voice = c.speakers.index(voices[0])
            report["rtf"].append({"threads": threads, "length": length, "fp32": rtf(r32, phones, voice, rate),
                                  "int8": rtf(r8, phones, voice, rate)})
    (d / "report.json").write_text(json.dumps(report, indent=1))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Model to measure (inference.pt or a training state)")
    parser.add_argument("--baseline", type=Path, help="Reference model timed the same way (e.g. the published one)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--voices", default="F1,M1")
    args = parser.parse_args()
    torch.set_num_threads(4)
    voices = args.voices.split(",")
    summary = {"model": bench("model", args.checkpoint, args.output, voices)}
    if args.baseline:
        summary["baseline"] = bench("baseline", args.baseline, args.output, voices)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1))
    for key, rep in summary.items():
        worst = max(p["torch_vs_onnx"].get("max_abs", float("nan")) for p in rep["parity"])
        mel8 = statistics.mean(p["fp32_vs_int8"]["log_mel_dtw_l1"] for p in rep["parity"])
        changed = sum(p["int8_durations_changed"] for p in rep["parity"]), sum(p["tokens"] for p in rep["parity"])
        print(key, rep["params"], rep["sizes_mb"], "parity max", f"{worst:.2e}", "int8 log-mel dtw", f"{mel8:.4f}",
              "int8 durations changed", f"{changed[0]}/{changed[1]}",
              "noise floor dtw", f"{statistics.mean(p['noise_floor']['log_mel_dtw_l1'] for p in rep['parity']):.4f}")
        for r in rep["rtf"]:
            print(" ", r["threads"], r["length"], "fp32 x", r["fp32"]["rtfx"], "int8 x", r["int8"]["rtfx"])


if __name__ == "__main__":
    main()
