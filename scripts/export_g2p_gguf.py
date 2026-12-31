"""Export a ``FrenchG2P`` checkpoint to GGUF v3 (F32 or GGML Q8_0) for ``js/g2p_fr.js``,
either as a standalone GGUF or merged directly into a ``TinyVoca`` V2-F GGUF file.

Tensors are stored under the ``g2p/`` prefix (mirroring ``model/`` in ``js/tiny-voca.js``)
so a single GGUF file can instantiate both ``new TinyVoca(file)`` and ``new FrenchG2P(file)``,
and ``js/pack.mjs`` automatically Q8_0-packs ``.blocks.`` matrices in both models.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import torch

from tiny_voca.g2p_fr import (
    CHAR_VOCAB,
    CTC_ID_TO_PAIR,
    MICRO_TN_VERSION,
    FrenchG2P,
    load_g2p_checkpoint,
)
from tiny_voca.text import FRONTEND_VERSION, SYMBOLS

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_STRING = 8


def _pack_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_kv_string(key: str, value: str) -> bytes:
    return _pack_string(key) + struct.pack("<I", GGUF_TYPE_STRING) + _pack_string(value)


def _pack_kv_u32(key: str, value: int) -> bytes:
    return _pack_string(key) + struct.pack("<II", GGUF_TYPE_UINT32, int(value))


def _pad32(n: int) -> int:
    return ((n + 31) // 32) * 32


def _quantize_q8_0(arr: np.ndarray) -> bytes:
    """GGML Q8_0: blocks of 32 floats -> float16 scale + 32 int8 values (34 bytes/block)."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 32)
    scales = np.max(np.abs(flat), axis=1) / 127.0
    scales_f16 = scales.astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    inv = np.divide(1.0, scales_f32, out=np.zeros_like(scales_f32), where=scales_f32 > 0)
    q = np.clip(np.round(flat * inv[:, None]), -127, 127).astype(np.int8)
    out = bytearray(flat.shape[0] * 34)
    scale_bytes = scales_f16.tobytes()
    q_bytes = q.tobytes()
    for b in range(flat.shape[0]):
        dst = b * 34
        out[dst : dst + 2] = scale_bytes[b * 2 : b * 2 + 2]
        out[dst + 2 : dst + 34] = q_bytes[b * 32 : b * 32 + 32]
    return bytes(out)


def _ggml_tensor_byte_size(shape: tuple[int, ...], ggml_type: int) -> int:
    count = 1
    for d in shape:
        count *= d
    if ggml_type == 0:
        return count * 4
    if ggml_type == 1:
        return count * 2
    if ggml_type == 8:
        return (count // 32) * 34
    if ggml_type == 2:
        return (count // 32) * 18
    raise ValueError(f"unsupported ggml tensor type: {ggml_type}")


def _read_existing_gguf_raw(
    buf: bytes,
) -> tuple[list[tuple[str, bytes]], list[tuple[str, tuple[int, ...], int, bytes]], int, dict[str, bytes]]:
    """Parse raw metadata KVs, raw tensor bytes, alignment, and embedded files from a GGUF v3 file."""
    magic, version, n_tensors, n_kv = struct.unpack_from("<IIQQ", buf, 0)
    if magic != GGUF_MAGIC or version != GGUF_VERSION:
        raise ValueError(f"expected GGUF v3, got magic={magic:#x} version={version}")
    at = 24
    scalar_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def read_val(vtype: int):
        nonlocal at
        if vtype == 8:
            slen = struct.unpack_from("<Q", buf, at)[0]
            at += 8
            val = buf[at : at + slen].decode("utf-8")
            at += slen
            return val
        if vtype == 9:
            inner, count = struct.unpack_from("<IQ", buf, at)
            at += 12
            if inner in (0, 1):
                val = buf[at : at + count]
                at += count
                return val
            if inner == 10:
                val = list(struct.unpack_from(f"<{count}Q", buf, at))
                at += count * 8
                return val
            if inner in scalar_sizes:
                at += count * scalar_sizes[inner]
                return None
            return [read_val(inner) for _ in range(count)]
        if vtype == 4:
            val = struct.unpack_from("<I", buf, at)[0]
            at += 4
            return val
        at += scalar_sizes[vtype]
        return None

    alignment = 32
    kvs: list[tuple[str, bytes]] = []
    parsed_meta: dict = {}
    for _ in range(n_kv):
        start = at
        klen = struct.unpack_from("<Q", buf, at)[0]
        key = buf[at + 8 : at + 8 + klen].decode("utf-8")
        at += 8 + klen
        vtype = struct.unpack_from("<I", buf, at)[0]
        at += 4
        val = read_val(vtype)
        if key == "general.alignment" and isinstance(val, int):
            alignment = val
        if key.startswith("audiocpp.embedded_files."):
            parsed_meta[key] = val
        kvs.append((key, buf[start:at]))

    embedded_files: dict[str, bytes] = {}
    ef_names = parsed_meta.get("audiocpp.embedded_files.names")
    ef_offsets = parsed_meta.get("audiocpp.embedded_files.offsets")
    ef_data = parsed_meta.get("audiocpp.embedded_files.data")
    if isinstance(ef_names, list) and isinstance(ef_offsets, list) and isinstance(ef_data, (bytes, bytearray)):
        for i, name in enumerate(ef_names):
            embedded_files[name] = bytes(ef_data[ef_offsets[i] : ef_offsets[i + 1]])

    t_headers = []
    for _ in range(n_tensors):
        nlen = struct.unpack_from("<Q", buf, at)[0]
        name = buf[at + 8 : at + 8 + nlen].decode("utf-8")
        at += 8 + nlen
        ndim = struct.unpack_from("<I", buf, at)[0]
        at += 4
        dims_rev = struct.unpack_from(f"<{ndim}Q", buf, at)
        at += 8 * ndim
        shape = tuple(reversed(dims_rev))
        gtype, rel_off = struct.unpack_from("<IQ", buf, at)
        at += 12
        t_headers.append((name, shape, gtype, rel_off))

    data_start = ((at + alignment - 1) // alignment) * alignment
    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []
    for name, shape, gtype, rel_off in t_headers:
        nbytes = _ggml_tensor_byte_size(shape, gtype)
        tensors.append((name, shape, gtype, buf[data_start + rel_off : data_start + rel_off + nbytes]))
    return kvs, tensors, alignment, embedded_files


def _verify_merged_vocab(embedded_files: dict[str, bytes]) -> None:
    """Refuse to merge FrenchG2P into a TinyVoca GGUF with an incompatible symbol vocabulary."""
    raw_cfg = embedded_files.get("config.json")
    if not raw_cfg:
        return
    cfg = json.loads(raw_cfg.decode("utf-8"))
    vocab = cfg.get("vocab")
    if not isinstance(vocab, dict):
        return
    acoustic_symbols = [sym for sym, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
    if acoustic_symbols != list(SYMBOLS):
        raise ValueError(
            f"refusing GGUF merge: acoustic vocab ({len(acoustic_symbols)} symbols) "
            f"does not match FrenchG2P SYMBOLS ({len(SYMBOLS)} symbols)"
        )


def export_g2p_gguf(
    model: FrenchG2P,
    output_path: Path,
    quantize_q8: bool = True,
    merge_gguf: Path | None = None,
    checkpoint_sha256: str = "",
    micro_tn_version: int | None = None,
    rhythmic_stress: bool = False,
) -> dict:
    """Write ``FrenchG2P`` weights to a standalone GGUF v3 or merge into an existing ``TinyVoca`` GGUF."""
    model.eval()
    cfg = model.config
    tn_ver = int(MICRO_TN_VERSION if micro_tn_version is None else micro_tn_version)

    existing_kvs: list[bytes] = []
    existing_tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []
    if merge_gguf is not None:
        raw_kvs, raw_tensors, align, embedded_files = _read_existing_gguf_raw(merge_gguf.read_bytes())
        if align != 32:
            raise ValueError(f"expected 32-byte GGUF alignment, got {align}")
        _verify_merged_vocab(embedded_files)
        existing_kvs = [kv_bytes for key, kv_bytes in raw_kvs if not key.startswith("g2p.") and key != "general.alignment"]
        existing_tensors = [(n, s, t, b) for n, s, t, b in raw_tensors if not (n.startswith("g2p/") or n.startswith("g2p."))]

    g2p_kvs = [
        _pack_kv_u32("general.alignment", 32),
        *existing_kvs,
        _pack_kv_u32("g2p.frontend_version", FRONTEND_VERSION),
        _pack_kv_u32("g2p.micro_tn_version", tn_ver),
        _pack_kv_u32("g2p.rhythmic_stress", 1 if rhythmic_stress else 0),
        _pack_kv_string("g2p.config_json", json.dumps(cfg.to_dict(), ensure_ascii=False)),
        _pack_kv_string("g2p.char_vocab_json", json.dumps(list(CHAR_VOCAB), ensure_ascii=False)),
        _pack_kv_string("g2p.ctc_pairs_json", json.dumps(list(CTC_ID_TO_PAIR))),
        _pack_kv_string("g2p.symbols_json", json.dumps(list(SYMBOLS), ensure_ascii=False)),
    ]
    if checkpoint_sha256:
        g2p_kvs.append(_pack_kv_string("g2p.checkpoint_sha256", checkpoint_sha256))

    tensor_infos: list[bytes] = []
    blobs: list[bytes] = []
    offset = 0
    n_q8 = 0

    def _append_tensor(gname: str, shape: tuple[int, ...], ggml_type: int, raw: bytes) -> None:
        nonlocal offset
        dims_rev = list(reversed(shape))
        info = (
            _pack_string(gname)
            + struct.pack("<I", len(dims_rev))
            + b"".join(struct.pack("<Q", d) for d in dims_rev)
            + struct.pack("<IQ", ggml_type, offset)
        )
        tensor_infos.append(info)
        pad_len = _pad32(len(raw)) - len(raw)
        blobs.append(raw + b"\x00" * pad_len)
        offset += len(raw) + pad_len

    for name, shape, gtype, raw in existing_tensors:
        _append_tensor(name, shape, gtype, raw)

    for name, tensor in model.state_dict().items():
        arr = tensor.detach().cpu().float().numpy()
        gname = f"g2p/{name}"
        # Quantize all 2D matrices whose inner dim is a multiple of 32 (embedding, blocks, upsample, head):
        # verified 0/500 diffs on natural val vs FP32 while shrinking 4-block G2P from 1.33 MB -> 1.00 MB.
        use_q8 = quantize_q8 and arr.ndim == 2 and (arr.shape[-1] % 32 == 0)
        if use_q8:
            raw = _quantize_q8_0(arr)
            ggml_type = 8
            n_q8 += 1
        else:
            raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
            ggml_type = 0
        _append_tensor(gname, arr.shape, ggml_type, raw)

    header = (
        struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(tensor_infos), len(g2p_kvs))
        + b"".join(g2p_kvs)
        + b"".join(tensor_infos)
    )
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
        "tensors": len(tensor_infos),
        "g2p_q8_matrices": n_q8,
        "merged": merge_gguf is not None,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--merge-gguf", type=Path, default=None, help="Optional TinyVoca GGUF to merge g2p/* tensors into")
    p.add_argument("--f32", action="store_true", help="Keep all G2P tensors in float32 instead of Q8_0")
    args = p.parse_args()
    ckpt_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()[:16]
    ckpt_meta = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    tn_ver = int(ckpt_meta.get("micro_tn_version", MICRO_TN_VERSION))
    r_stress = bool(ckpt_meta.get("rhythmic_stress", False))
    model = load_g2p_checkpoint(args.checkpoint)
    stats = export_g2p_gguf(
        model,
        args.output,
        quantize_q8=not args.f32,
        merge_gguf=args.merge_gguf,
        checkpoint_sha256=ckpt_sha,
        micro_tn_version=tn_ver,
        rhythmic_stress=r_stress,
    )
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
