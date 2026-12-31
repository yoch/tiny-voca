"""Export a ``TinyVoca`` checkpoint (and optionally a ``FrenchG2P`` checkpoint) to a 100% standard
GGML GGUF v3 file readable directly by ``js/tiny-voca.js`` + ``js/g2p_fr.js``.

Quantization modes (all 100% GGML-standard, inner dimension divisible by 32 for Q8_0):
  - ``--f32``      : all tensors in float32 (exact reference).
  - default        : ``Q8_0`` on all 2D ``.blocks.`` matrices whose last dim % 32 == 0 (plus all 2D G2P
                     matrices with last dim % 32 == 0), rest in float32.
  - ``--f16-rest`` : same ``Q8_0`` matrices, plus float16 (GGML type 1) for remaining 2D/3D weights
                     (``vocoder.harmonic``, ``vocoder.noise``, ``duration``, embeddings) while keeping
                     all 1D biases and norms in float32.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import torch

from scripts.export_g2p_gguf import (
    GGUF_MAGIC,
    GGUF_VERSION,
    _pack_kv_string,
    _pack_kv_u32,
    _pack_string,
    _pad32,
    _quantize_q8_0,
)
from tiny_voca.g2p_fr import CHAR_VOCAB, CTC_ID_TO_PAIR, MICRO_TN_VERSION, load_g2p_checkpoint
from tiny_voca.infer import load_model
from tiny_voca.text import FRONTEND_VERSION, SYMBOL_TO_ID, SYMBOLS


def _pack_embedded_files_kvs(files: dict[str, bytes]) -> list[bytes]:
    names = list(files.keys())
    offsets = [0]
    for name in names:
        offsets.append(offsets[-1] + len(files[name]))
    blob = b"".join(files[name] for name in names)
    kv_names = _pack_string("audiocpp.embedded_files.names") + struct.pack("<IIQ", 9, 8, len(names)) + b"".join(_pack_string(n) for n in names)
    kv_offsets = _pack_string("audiocpp.embedded_files.offsets") + struct.pack("<IIQ", 9, 10, len(offsets)) + b"".join(struct.pack("<Q", o) for o in offsets)
    kv_data = _pack_string("audiocpp.embedded_files.data") + struct.pack("<IIQ", 9, 0, len(blob)) + blob
    return [kv_names, kv_offsets, kv_data]


def export_tiny_voca_gguf(
    tts_ckpt: Path,
    output_path: Path,
    g2p_ckpt: Path | None = None,
    quantize_q8: bool = True,
    f16_rest: bool = False,
    voice_speeds: dict[str, float] | None = None,
) -> dict:
    model = load_model(tts_ckpt, device="cpu", check_frontend=False)
    model_dict = model.config.to_dict()
    if voice_speeds:
        base = list(model.config.voice_speeds) if model.config.voice_speeds else [1.0] * len(model.config.speakers)
        for name, val in voice_speeds.items():
            if name not in model.config.speakers:
                raise ValueError(f"Unknown speaker in voice_speeds: {name!r} (expected one of {model.config.speakers})")
            fval = float(val)
            if not (0.25 <= fval <= 4.0):
                raise ValueError(f"Invalid voice speed for {name!r}: {fval}")
            base[model.config.speakers.index(name)] = fval
        if any(abs(x - 1.0) > 1e-6 for x in base):
            model_dict["voice_speeds"] = base
    embedded = {
        "config.json": json.dumps({"model": model_dict, "vocab": SYMBOL_TO_ID}).encode("utf-8"),
    }
    kvs = [
        _pack_kv_u32("general.alignment", 32),
        *_pack_embedded_files_kvs(embedded),
    ]

    tensor_infos: list[bytes] = []
    blobs: list[bytes] = []
    offset = 0
    counts = {"f32": 0, "f16": 0, "q8_0": 0}

    def _add(gname: str, arr: np.ndarray, mode: str) -> None:
        nonlocal offset
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if mode == "q8_0":
            raw = _quantize_q8_0(arr)
            gtype = 8
        elif mode == "f16":
            raw = np.ascontiguousarray(arr.astype(np.float16)).tobytes()
            gtype = 1
        else:
            raw = arr.tobytes()
            gtype = 0
        counts[mode] += 1
        dims_rev = list(reversed(arr.shape))
        tensor_infos.append(
            _pack_string(gname)
            + struct.pack("<I", len(dims_rev))
            + b"".join(struct.pack("<Q", d) for d in dims_rev)
            + struct.pack("<IQ", gtype, offset)
        )
        pad = _pad32(len(raw)) - len(raw)
        blobs.append(raw + b"\x00" * pad)
        offset += len(raw) + pad

    for name, tensor in model.state_dict().items():
        arr = tensor.detach().cpu().float().numpy()
        if quantize_q8 and arr.ndim == 2 and ".blocks." in name and arr.shape[-1] % 32 == 0:
            mode = "q8_0"
        elif f16_rest and arr.ndim >= 2:
            mode = "f16"
        else:
            mode = "f32"
        _add(f"model/{name}", arr, mode)

    if g2p_ckpt is not None:
        g2p_sha = hashlib.sha256(g2p_ckpt.read_bytes()).hexdigest()[:16]
        g2p_meta = torch.load(g2p_ckpt, map_location="cpu", weights_only=True)
        tn_ver = int(g2p_meta.get("micro_tn_version", MICRO_TN_VERSION))
        r_stress = bool(g2p_meta.get("rhythmic_stress", False))
        g2p = load_g2p_checkpoint(g2p_ckpt, device="cpu")
        kvs.extend([
            _pack_kv_u32("g2p.frontend_version", FRONTEND_VERSION),
            _pack_kv_u32("g2p.micro_tn_version", tn_ver),
            _pack_kv_u32("g2p.rhythmic_stress", 1 if r_stress else 0),
            _pack_kv_string("g2p.config_json", json.dumps(g2p.config.to_dict(), ensure_ascii=False)),
            _pack_kv_string("g2p.char_vocab_json", json.dumps(list(CHAR_VOCAB), ensure_ascii=False)),
            _pack_kv_string("g2p.ctc_pairs_json", json.dumps(list(CTC_ID_TO_PAIR))),
            _pack_kv_string("g2p.symbols_json", json.dumps(list(SYMBOLS), ensure_ascii=False)),
            _pack_kv_string("g2p.checkpoint_sha256", g2p_sha),
        ])
        for name, tensor in g2p.state_dict().items():
            arr = tensor.detach().cpu().float().numpy()
            if quantize_q8 and arr.ndim == 2 and arr.shape[-1] % 32 == 0:
                mode = "q8_0"
            elif f16_rest and arr.ndim >= 2:
                mode = "f16"
            else:
                mode = "f32"
            _add(f"g2p/{name}", arr, mode)

    header = struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(tensor_infos), len(kvs)) + b"".join(kvs) + b"".join(tensor_infos)
    header_pad = _pad32(len(header)) - len(header)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        f.write(header)
        if header_pad:
            f.write(b"\x00" * header_pad)
        for blob in blobs:
            f.write(blob)

    return {
        "path": str(output_path),
        "bytes": output_path.stat().st_size,
        "mb": round(output_path.stat().st_size / 1e6, 3),
        "tensors": len(tensor_infos),
        "counts": counts,
        "has_g2p": g2p_ckpt is not None,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True, help="TinyVoca inference.pt checkpoint")
    p.add_argument("--output", type=Path, required=True, help="Output .gguf path")
    p.add_argument("--g2p", type=Path, default=None, help="Optional FrenchG2P .pt checkpoint to bundle")
    p.add_argument("--f32", action="store_true", help="Export all tensors as float32")
    p.add_argument("--f16-rest", action="store_true", help="Quantize remaining 2D/3D weights (incl. vocoder/duration) to float16")
    p.add_argument("--voice-speeds", default="", help="Optional comma-separated voice=speed defaults (e.g. bruno=1.16)")
    args = p.parse_args()
    vs_map = None
    if args.voice_speeds.strip():
        vs_map = {}
        for item in args.voice_speeds.split(","):
            k, v = item.split("=", 1)
            vs_map[k.strip()] = float(v.strip())
    stats = export_tiny_voca_gguf(
        args.checkpoint,
        args.output,
        g2p_ckpt=args.g2p,
        quantize_q8=not args.f32,
        f16_rest=args.f16_rest,
        voice_speeds=vs_map,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
