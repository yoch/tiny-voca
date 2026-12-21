"""End-to-end JS TinyVoca.synthesize (js/tiny-voca.js) parity against PyTorch across Tier 1 and Tier 2 architectures.

Covers asymmetric frame_channels/frame_heads + bridge, ConvNeXt dilated blocks, duration_separable,
RMSNorm and LayerNorm, rope_layout='half' and 'interleaved', filter_pad, fixed aperiodicity,
French vowel voicing, synthesis options (speed, pitch_range, pitch_shift, sp_pause_threshold),
real js/pack.mjs Q8_0 packing on repo Tier 2 (144/432) widths with GGML row-divisibility checks,
and explicit validation of invalid configs, missing LayerNorm biases, and out-of-range token IDs.
Needs node; skipped without it.
"""

import json
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch

from tiny_voca.config import Config
from tiny_voca.model import TinyVoca
from tiny_voca.text import SYMBOL_TO_ID

ROOT = Path(__file__).resolve().parents[1]
_NODE_HAS_FLOAT16: bool | None = None


def _node_supports_float16() -> bool:
    global _NODE_HAS_FLOAT16
    if _NODE_HAS_FLOAT16 is None:
        if shutil.which("node") is None:
            _NODE_HAS_FLOAT16 = False
        else:
            res = subprocess.run(
                ["node", "-e", 'process.exit(typeof DataView.prototype.setFloat16 === "function" ? 0 : 1)'],
                capture_output=True, timeout=15,
            )
            _NODE_HAS_FLOAT16 = res.returncode == 0
    return _NODE_HAS_FLOAT16


def _gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pad32(size: int) -> int:
    return ((size + 31) // 32) * 32


def write_gguf(model: TinyVoca, path: Path, extra_files: dict[str, bytes] | None = None,
               drop_tensors: set[str] | None = None, config_override: dict | None = None) -> None:
    """Serialize a PyTorch TinyVoca model to float32 GGUF v3 readable by js/tiny-voca.js and js/pack.mjs."""
    model_cfg = dict(model.config.to_dict())
    if config_override:
        model_cfg.update(config_override)
    embedded = {"config.json": json.dumps({"model": model_cfg, "vocab": SYMBOL_TO_ID}).encode("utf-8")}
    if extra_files:
        embedded.update(extra_files)
    names = list(embedded.keys())
    offsets = [0]
    for name in names:
        offsets.append(offsets[-1] + len(embedded[name]))
    data_blob = b"".join(embedded[name] for name in names)

    drop = drop_tensors or set()
    items = [(k, v.detach().cpu().contiguous().float().numpy())
             for k, v in model.state_dict().items() if k not in drop]

    header = bytearray()
    header += struct.pack("<IIQQ", 0x46554747, 3, len(items), 3)
    header += _gguf_str("audiocpp.embedded_files.names") + struct.pack("<IIQ", 9, 8, len(names))
    for name in names:
        header += _gguf_str(name)
    header += _gguf_str("audiocpp.embedded_files.offsets") + struct.pack("<IIQ", 9, 10, len(offsets))
    for off in offsets:
        header += struct.pack("<Q", off)
    header += _gguf_str("audiocpp.embedded_files.data") + struct.pack("<IIQ", 9, 0, len(data_blob)) + data_blob

    offset = 0
    blobs = []
    for name, arr in items:
        raw = arr.tobytes()
        header += _gguf_str("model/" + name)
        header += struct.pack("<I", arr.ndim)
        for dim in reversed(arr.shape):
            header += struct.pack("<Q", dim)
        header += struct.pack("<IQ", 0, offset)
        pad = _pad32(len(raw)) - len(raw)
        blobs.append(raw + b"\x00" * pad)
        offset += len(raw) + pad

    header += b"\x00" * (_pad32(len(header)) - len(header))
    with path.open("wb") as handle:
        handle.write(header)
        for blob in blobs:
            handle.write(blob)


def _init_realistic_vocoder(model: TinyVoca, seed: int) -> None:
    """Give zero-initialized vocoder heads small non-zero weights so audio is non-trivial."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.vocoder.harmonic.weight.normal_(0.0, 0.08, generator=gen)
        model.vocoder.harmonic.bias.normal_(0.0, 0.1, generator=gen)
        model.vocoder.harmonic.bias[0] = -1.2
        model.vocoder.noise.weight.normal_(0.0, 0.08, generator=gen)
        model.vocoder.noise.bias.normal_(0.0, 0.1, generator=gen)
        model.vocoder.noise.bias[0] = -2.2
        model.duration.out.bias[0] = 1.6  # ~4 frames per token
        model.duration.out.bias[1] = 0.2  # moderate pause logit so sp_pause_threshold is exercised


@unittest.skipIf(shutil.which("node") is None, "node is not installed")
class JsTier2ParityTest(unittest.TestCase):
    def _run_parity(self, config: Config, voice: int = 0, speed: float = 1.0, pitch_shift: float = 0.0,
                    pitch_range: float = 1.0, sp_pause_threshold: float = 0.5, seed: int = 11,
                    run_real_packer: bool = False):
        torch.manual_seed(seed)
        model = TinyVoca(config).eval()
        _init_realistic_vocoder(model, seed + 100)

        # Include French vowels (y, ø, œ, ɛ̃, ɔ̃, ɑ̃), consonants, <sp>, punctuation, <bos>, <eos>
        syms = ["<bos>", "b", "ɔ̃", "ʒ", "u", "ʁ", "<sp>", "l", "ø", "<sp>", "ʃ", "a", ",", "y", "n", "œ", "<eos>"]
        ids = [SYMBOL_TO_ID[s] for s in syms]
        stress = [0, 0, 1, 0, 0, 0, 0, 0, 2, 0, 0, 1, 0, 0, 0, 1, 0]

        tokens_t = torch.tensor([ids])
        stress_t = torch.tensor([stress])
        lengths_t = torch.tensor([len(ids)])
        speakers_t = torch.tensor([voice])

        with torch.no_grad():
            wave, wav_len, details = model.synthesize(
                tokens_t, stress_t, lengths_t, speakers_t,
                speed=speed, pitch_shift=pitch_shift, seed=7,
                pitch_range=pitch_range, sp_pause_threshold=sp_pause_threshold,
            )
            hidden, mask = model.encode(tokens_t, stress_t, lengths_t, speakers_t)
            frames, fmask, _ = model.expand(hidden, details["durations"], mask, speakers_t)
            ph, _ = model.predict_prosody(frames, fmask)
            acoustic = model.decode(ph, model.hard_prosody(details["prosody"]), fmask)
            h_head = model.vocoder.harmonic(acoustic)[0]
            g_head = model.vocoder.noise(acoustic)[0]

            samples = int(wav_len[0])
            noise = torch.randn(samples, generator=torch.Generator().manual_seed(7))
            f0 = model.frequency(details["prosody"][0, :, 0] + pitch_shift)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gguf_path = root / "model.gguf"
            extra = {"phonemizer/lexicon.tsv": b"bonjour\tb\xc9\x94\xcc\x83\xca\x92u\xca\x81\n"} if run_real_packer else None
            write_gguf(model, gguf_path, extra_files=extra)
            if run_real_packer:
                tables = root / "tables"
                tables.mkdir()
                packed_path = root / "packed.gguf"
                pack_proc = subprocess.run(
                    ["node", str(ROOT / "js/pack.mjs"), str(gguf_path), str(tables), str(packed_path)],
                    capture_output=True, text=True, timeout=60,
                )
                self.assertEqual(pack_proc.returncode, 0, pack_proc.stderr)
                # Verify GGML Q8_0 compliance: every Q8_0 tensor must have inner dim (row width) divisible by 32.
                inspect_js = (
                    'import { readFileSync } from "node:fs";'
                    'import { readGGUF } from "./js/tiny-voca.js";'
                    'const g = readGGUF(new Uint8Array(readFileSync(process.argv[1])).buffer);'
                    'const q8 = Object.entries(g.tensors).filter(([, t]) => t.type === 8);'
                    'const bad = q8.filter(([, t]) => t.shape[t.shape.length - 1] % 32 !== 0).map(([n, t]) => [n, t.shape]);'
                    'console.log(JSON.stringify({ q8_count: q8.length, bad }));'
                )
                insp = json.loads(subprocess.check_output(
                    ["node", "--input-type=module", "-e", inspect_js, str(packed_path)],
                    cwd=ROOT, text=True, timeout=30,
                ))
                self.assertGreater(insp["q8_count"], 0)
                self.assertEqual(insp["bad"], [], f"Non-GGML Q8_0 tensors found: {insp['bad']}")
                gguf_path = packed_path

            case = {
                "gguf": str(gguf_path),
                "ids": ids,
                "stress": stress,
                "options": {
                    "voice": config.speakers[voice],
                    "speed": speed,
                    "pitchShift": pitch_shift,
                    "pitchRange": pitch_range,
                    "spPauseThreshold": sp_pause_threshold,
                },
                "noise": noise.tolist(),
                "durations": details["durations"][0].tolist(),
                "f0": f0.tolist(),
                "h": h_head.flatten().tolist(),
                "g": g_head.flatten().tolist(),
                "reference": wave[0, :samples].tolist(),
            }
            case_path = root / "case.json"
            case_path.write_text(json.dumps(case))
            proc = subprocess.run(
                ["node", str(ROOT / "js/test/synth.mjs"), str(case_path)],
                capture_output=True, text=True, timeout=60,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout)
        self.assertEqual(out["durations"], out["expected_durations"])
        self.assertEqual(out["length"], out["expected_length"])
        self.assertGreater(out["peak"], 1e-3)
        if not run_real_packer:
            self.assertLess(out["max_f0_cents"], 1e-2)
            self.assertLess(out["nn_max_abs"] / out["peak"], 1e-4)
            self.assertLess(out["max_abs"] / out["peak"], 5e-3)
        else:
            # Small F0 quantization shifts pulse phase over time, so compare F0, re-vocoded neural heads, and RMS ratio.
            self.assertLess(out["max_f0_cents"], 10.0)
            self.assertLess(out["nn_max_abs"] / out["peak"], 0.02)
            self.assertGreater(out["rms_ratio"], 0.95)
            self.assertLess(out["rms_ratio"], 1.05)

    def test_tier1_baseline(self):
        cfg = Config(
            speakers=("F1", "M1"), channels=64, heads=4, feedforward=128,
            encoder_layers=2, prosody_layers=1, acoustic_layers=2, predictor_channels=32,
        )
        self._run_parity(cfg, voice=1, seed=1)

    def test_tier2_asymmetric_layernorm_half_rope(self):
        cfg = Config(
            speakers=("F1", "M1", "GF2", "NM", "SW"),
            channels=64, heads=4, feedforward=160,
            frame_channels=48, frame_feedforward=128, frame_heads=2,
            encoder_layers=2, prosody_layers=2, acoustic_layers=4,
            prosody_blocks=("attn", "convnext:2"),
            acoustic_blocks=("convnext:1", "convnext:2", "convnext:4", "attn"),
            duration_separable=True, norm_type="layernorm", rope_layout="half",
            predictor_channels=32,
        )
        self._run_parity(cfg, voice=3, seed=2)

    def test_tier2_rmsnorm_pad2_aperiodic_and_options(self):
        cfg = Config(
            speakers=("F1", "M1"),
            channels=64, heads=4, feedforward=160,
            frame_channels=48, frame_feedforward=128, frame_heads=2,
            encoder_layers=2, prosody_layers=2, acoustic_layers=3,
            prosody_blocks=("convnext:1", "convnext:2"),
            acoustic_blocks=("convnext:1", "convnext:2", "convnext:4"),
            duration_separable=True, norm_type="rmsnorm", rope_layout="half",
            filter_pad=2, aperiodicity=((0.0, 0.0), (1200.0, 0.4)),
            predictor_channels=32,
        )
        self._run_parity(
            cfg, voice=1, speed=1.15, pitch_shift=-0.08, pitch_range=1.25, sp_pause_threshold=0.75, seed=3,
        )

    def test_tier2_repo_config_real_packer_ggml_valid(self):
        if not _node_supports_float16():
            self.skipTest("node DataView.prototype.setFloat16 (Node >= 24) required for pack.mjs")
        cfg = Config.from_dict(json.loads((ROOT / "configs/tier2_fr5v.json").read_text()))
        self._run_parity(cfg, voice=2, seed=4, run_real_packer=True)

    def test_validation_diagnostics_on_real_fixture(self):
        cfg = Config(
            speakers=("F1", "M1"), channels=64, heads=4, feedforward=128,
            frame_channels=48, frame_feedforward=128, frame_heads=2,
            encoder_layers=1, prosody_layers=1, acoustic_layers=1,
            prosody_blocks=("attn",), acoustic_blocks=("convnext:2",),
            duration_separable=True, norm_type="layernorm", rope_layout="half",
            predictor_channels=32,
        )
        torch.manual_seed(9)
        model = TinyVoca(cfg).eval()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases = [
                ("bad_norm", {"norm_type": "groupnorm"}, None, "unsupported norm_type"),
                ("bad_rope", {"rope_layout": "weird"}, None, "unsupported rope_layout"),
                ("bad_block", {"acoustic_blocks": ["invalid_block"]}, None, "invalid block spec"),
                ("conflict_harmonic", {"harmonic_fir_taps": 257, "harmonic_mode": "pulse_vocos"}, None,
                 "harmonic_fir_taps cannot be combined with spectral-FIR harmonic modes"),
                ("missing_ln_bias", None, {"encoder.norm.bias"}, "missing tensor: model/encoder.norm.bias"),
            ]
            for label, override, drop, expected_msg in cases:
                with self.subTest(case=label):
                    gp = root / f"{label}.gguf"
                    write_gguf(model, gp, drop_tensors=drop, config_override=override)
                    code = (
                        'import { readFileSync } from "node:fs";'
                        'import { readGGUF, TinyVoca } from "./js/tiny-voca.js";'
                        'new TinyVoca(readGGUF(new Uint8Array(readFileSync(process.argv[1])).buffer));'
                    )
                    proc = subprocess.run(["node", "--input-type=module", "-e", code, str(gp)],
                                          cwd=ROOT, capture_output=True, text=True, timeout=15)
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn(expected_msg, proc.stderr)

            # Out-of-range phoneme ID (e.g. English dizione ID >= 54 on 54-symbol French model) must throw loudly.
            valid_gp = root / "valid.gguf"
            write_gguf(model, valid_gp)
            for label, ids_js, stress_js, expected_msg in (
                ("oob_id", "[0, 60]", "[0, 0]", "phoneme id out of range"),
                ("neg_id", "[0, -1]", "[0, 0]", "phoneme id out of range"),
                ("oob_stress", "[0, 1]", "[0, 5]", "stress value out of range"),
            ):
                with self.subTest(case=label):
                    code = (
                        'import { readFileSync } from "node:fs";'
                        'import { readGGUF, TinyVoca } from "./js/tiny-voca.js";'
                        'const v = new TinyVoca(readGGUF(new Uint8Array(readFileSync(process.argv[1])).buffer));'
                        f'v.synthesize({ids_js}, {stress_js}, {{ voice: "F1" }});'
                    )
                    proc = subprocess.run(["node", "--input-type=module", "-e", code, str(valid_gp)],
                                          cwd=ROOT, capture_output=True, text=True, timeout=15)
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn(expected_msg, proc.stderr)


if __name__ == "__main__":
    unittest.main()
