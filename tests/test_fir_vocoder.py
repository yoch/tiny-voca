"""Tests for the V2-D dynamic mixed-phase linear-convolution FIR harmonic vocoder (harmonic_fir_taps > 0).

Verifies config compatibility, exact param budget, batched == alone invariance, training gradients,
ONNX (standard + optimized) parity, and pure JS (js/tiny-voca.js) end-to-end parity.
"""

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from tiny_voca.config import Config
from tiny_voca.export import export
from tiny_voca.model import TinyVoca
from tiny_voca.text import SYMBOL_TO_ID
from test_js_tier2 import write_gguf

ROOT = Path(__file__).resolve().parents[1]


def _fir_small_config(**overrides) -> Config:
    base = dict(
        speakers=("F1", "M1"),
        channels=64, heads=4, feedforward=160,
        frame_channels=48, frame_feedforward=128, frame_heads=2,
        encoder_layers=2, prosody_layers=2, acoustic_layers=3,
        prosody_blocks=("attn", "convnext"),
        acoustic_blocks=("convnext:1", "convnext:2", "convnext:4"),
        duration_separable=True, rope_layout="half", predictor_channels=32,
        harmonic_fir_taps=257, harmonic_fir_anti=96,
    )
    base.update(overrides)
    return Config(**base)


def _init_fir_heads(model: TinyVoca, seed: int = 17) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.vocoder.harmonic.weight.normal_(0.0, 0.02, generator=gen)
        model.vocoder.harmonic.bias.normal_(0.0, 0.02, generator=gen)
        model.vocoder.harmonic.bias[model.config.harmonic_fir_anti] = 0.25
        model.vocoder.noise.weight.normal_(0.0, 0.08, generator=gen)
        model.vocoder.noise.bias.normal_(0.0, 0.1, generator=gen)
        model.vocoder.noise.bias[0] = -2.2
        model.duration.out.bias[0] = 1.6


class FirVocoderTest(unittest.TestCase):
    def test_config_roundtrip_and_param_budget(self):
        legacy = Config()
        self.assertNotIn("harmonic_fir_taps", legacy.to_dict())
        self.assertNotIn("harmonic_fir_anti", legacy.to_dict())

        t2_dict = json.loads((ROOT / "configs/tier2_fr5v.json").read_text())
        fir_cfg = Config.from_dict({**t2_dict, "harmonic_fir_taps": 257, "harmonic_fir_anti": 96})
        self.assertEqual(Config.from_dict(fir_cfg.to_dict()), fir_cfg)
        n_params = sum(p.numel() for p in TinyVoca(fir_cfg).parameters())
        self.assertEqual(n_params, 2_489_546)

        with self.assertRaises(ValueError):
            Config(harmonic_fir_taps=300, harmonic_fir_anti=96)  # 256 + 300 - 1 > 512
        with self.assertRaises(ValueError):
            Config(harmonic_fir_taps=257, harmonic_fir_anti=257)
        with self.assertRaises(ValueError):
            Config(harmonic_fir_taps=257, harmonic_fir_anti=96, aperiodicity=((0.0, 0.0), (1200.0, 0.4)))

    def test_fresh_init_rms_matches_cepstral_vocoder(self):
        # Fresh FIR257 init must match cepstral SourceFilter init (exp(-1.5 * lifter[0]=2) = exp(-3)),
        # including when harmonic_fir_anti sits inside the cosine edge taper (e.g. anti=0).
        cep_cfg = _fir_small_config(harmonic_fir_taps=0)
        torch.manual_seed(0)
        cep_m = TinyVoca(cep_cfg).eval()
        gen = torch.Generator().manual_seed(2)
        hidden = torch.randn(1, 12, cep_cfg.effective_frame_channels, generator=gen)
        f0 = torch.full((1, 12), 110.0)
        noise = torch.zeros(1, 12 * cep_cfg.hop)
        with torch.no_grad():
            w_cep = cep_m.vocoder(hidden, f0, torch.tensor([12]), noise=noise)
        rms_cep = float(w_cep.square().mean().sqrt())
        for anti in (96, 0, 256):
            with self.subTest(harmonic_fir_anti=anti):
                fir_cfg = _fir_small_config(harmonic_fir_taps=257, harmonic_fir_anti=anti)
                torch.manual_seed(0)
                fir_m = TinyVoca(fir_cfg).eval()
                with torch.no_grad():
                    w_fir = fir_m.vocoder(hidden, f0, torch.tensor([12]), noise=noise)
                rms_fir = float(w_fir.square().mean().sqrt())
                self.assertAlmostEqual(rms_fir, rms_cep, delta=0.005)

    def test_batched_equals_alone_and_gradients_finite(self):
        cfg = _fir_small_config()
        torch.manual_seed(0)
        model = TinyVoca(cfg).eval()
        _init_fir_heads(model)
        gen = torch.Generator().manual_seed(1)
        hidden = torch.randn(2, 16, cfg.effective_frame_channels, generator=gen)
        f0 = 85.0 * torch.exp(0.15 * torch.sin(torch.arange(16) / 4.0))[None].expand(2, -1)
        noise = torch.randn(2, 16 * cfg.hop, generator=gen)
        lengths = torch.tensor([16, 9])
        speakers = torch.tensor([0, 1])

        with torch.no_grad():
            batched = model.vocoder(hidden, f0, lengths, noise=noise, speakers=speakers)
            alone = model.vocoder(hidden[1:2, :9], f0[1:2, :9], torch.tensor([9]),
                                  noise=noise[1:2, :9 * cfg.hop], speakers=speakers[1:2])
        self.assertLess(float((batched[1, :9 * cfg.hop] - alone[0]).abs().max()), 1e-5)

        model.train()
        h_in = hidden.clone().requires_grad_(True)
        wave = model.vocoder(h_in, f0, lengths, noise=noise, speakers=speakers)
        wave.square().mean().backward()
        self.assertTrue(torch.isfinite(h_in.grad).all())
        self.assertTrue(torch.isfinite(model.vocoder.harmonic.weight.grad).all())
        self.assertGreater(float(model.vocoder.harmonic.weight.grad.abs().max()), 0.0)

    def test_onnx_export_standard_and_optimized_match_pytorch(self):
        import onnxruntime as ort

        cfg = _fir_small_config()
        torch.manual_seed(5)
        model = TinyVoca(cfg).eval()
        _init_fir_heads(model, seed=19)

        syms = ["<bos>", "b", "ɔ̃", "ʒ", "u", "ʁ", "<sp>", "l", "a", "<eos>"]
        ids = [SYMBOL_TO_ID[s] for s in syms]
        stress = [0, 0, 1, 0, 0, 0, 0, 0, 1, 0]
        tokens_t = torch.tensor([ids])
        stress_t = torch.tensor([stress])
        with torch.no_grad():
            ref_wave, ref_len, details = model.synthesize(
                tokens_t, stress_t, torch.tensor([len(ids)]), torch.tensor([1]), seed=0,
            )
            samples = int(ref_len[0])
            noise = torch.randn(1, cfg.hop * cfg.max_frames, generator=torch.Generator().manual_seed(0))
            row_noise = torch.randn(samples, generator=torch.Generator().manual_seed(0))
            noise[0, :samples] = row_noise

        with tempfile.TemporaryDirectory() as directory:
            waves = {}
            for opt in (False, True):
                with self.subTest(optimized=opt):
                    onnx_path = Path(directory) / f"fir_{int(opt)}.onnx"
                    export(model, onnx_path, external_noise=True, opset=17, optimized=opt)
                    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
                    out_wave, out_dur = sess.run(None, {
                        "tokens": np.array([ids], dtype=np.int64),
                        "stress": np.array([stress], dtype=np.int64),
                        "voice": np.array([1], dtype=np.int64),
                        "speed": np.array([1.0], dtype=np.float32),
                        "pitch_shift": np.array([0.0], dtype=np.float32),
                        "pitch_range": np.array([1.0], dtype=np.float32),
                        "noise": noise.numpy().astype(np.float32),
                    })
                    np.testing.assert_array_equal(out_dur[0], details["durations"][0].numpy())
                    ref_np = ref_wave[0, :samples].numpy()
                    peak = float(np.max(np.abs(ref_np)))
                    rel_err = float(np.max(np.abs(out_wave[0] - ref_np))) / peak
                    self.assertLess(rel_err, 2e-3)
                    waves[opt] = out_wave[0]
            self.assertLess(float(np.max(np.abs(waves[False] - waves[True]))) / float(np.max(np.abs(waves[False]))), 1e-5)

    @unittest.skipIf(shutil.which("node") is None, "node is not installed")
    def test_js_end_to_end_matches_pytorch(self):
        cfg = _fir_small_config()
        torch.manual_seed(6)
        model = TinyVoca(cfg).eval()
        _init_fir_heads(model, seed=23)
        syms = ["<bos>", "b", "ɔ̃", "ʒ", "u", "ʁ", "<sp>", "l", "ø", "ʃ", "a", "<eos>"]
        ids = [SYMBOL_TO_ID[s] for s in syms]
        stress = [0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0]
        t, st, l, sp = torch.tensor([ids]), torch.tensor([stress]), torch.tensor([len(ids)]), torch.tensor([1])
        with torch.no_grad():
            wave, wav_len, details = model.synthesize(t, st, l, sp, seed=7)
            hidden, mask = model.encode(t, st, l, sp)
            frames, fmask, _ = model.expand(hidden, details["durations"], mask, sp)
            ph, _ = model.predict_prosody(frames, fmask)
            ac = model.decode(ph, model.hard_prosody(details["prosody"]), fmask)
            h_head, g_head = model.vocoder.harmonic(ac)[0], model.vocoder.noise(ac)[0]
            samples = int(wav_len[0])
            noise = torch.randn(samples, generator=torch.Generator().manual_seed(7))
            f0 = model.frequency(details["prosody"][0, :, 0])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gp = root / "fir.gguf"
            write_gguf(model, gp)
            cp = root / "case.json"
            cp.write_text(json.dumps({
                "gguf": str(gp), "ids": ids, "stress": stress, "options": {"voice": "M1"},
                "noise": noise.tolist(), "durations": details["durations"][0].tolist(),
                "f0": f0.tolist(), "h": h_head.flatten().tolist(), "g": g_head.flatten().tolist(),
                "reference": wave[0, :samples].tolist(),
            }))
            proc = subprocess.run(["node", str(ROOT / "js/test/synth.mjs"), str(cp)],
                                  capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout)
        self.assertEqual(out["durations"], out["expected_durations"])
        self.assertLess(out["max_f0_cents"], 1e-2)
        self.assertLess(out["nn_max_abs"] / out["peak"], 1e-4)
        self.assertLess(out["max_abs"] / out["peak"], 5e-3)


if __name__ == "__main__":
    unittest.main()
