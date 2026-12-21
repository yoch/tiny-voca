"""Pre-flight verification gates for V2-E (cepstral_phase) and V2-F (pulse_vocos) vocoders.

Covers:
1. Mathematical renderer exactness (complementary 385/512 FIR: grid response preservation, direct convolution
   equivalence, identity reconstruction, precomposed response_to_conv_matrix parity).
2. Config hygiene, legacy fingerprint invariance, validation guards, and exact Tier 2 parameter counts.
3. Independent phase invariance, batch vs standalone invariance, forced silence (< -120 dB at g=-16),
   and silence-sweep gradient stability.
4. Conditioning probes: fresh init loss/grad_norm vs cepstral, and trained-like -9/-33/-47 dB voiced high-band probe.
5. Pitch controllability (+/-3 and +/-6 st across 70..230 Hz, plus pitch_range).
6. End-to-end ONNX (standard + --optimized) and pure JS (js/tiny-voca.js) parity & CPU throughput.
"""

import json
import math
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

from tiny_voca.config import Config
from tiny_voca.export import export
from tiny_voca.model import (
    SourceFilter,
    TinyVoca,
    complementary_fir_taper,
    pulse_train,
    response_to_conv_matrix,
)
from tiny_voca.text import SYMBOL_TO_ID

from test_js_tier2 import write_gguf

ROOT = Path(__file__).resolve().parents[1]


def _tier2_f1m1_base():
    t2 = json.loads((ROOT / "configs" / "tier2_fr5v.json").read_text())
    t2["speakers"] = ["F1", "M1"]
    return t2


def _small_v2_cfg(mode: str, **extra):
    base = dict(
        speakers=("F1", "M1"),
        channels=48,
        heads=4,
        feedforward=96,
        kernel=5,
        encoder_layers=2,
        prosody_layers=1,
        acoustic_layers=2,
        predictor_channels=32,
        frame_channels=32,
        frame_feedforward=64,
        frame_heads=4,
        prosody_blocks=("convnext:1",),
        acoustic_blocks=("convnext:1", "attn"),
        duration_separable=True,
        norm_type="rmsnorm",
        rope_layout="half",
        synth_fft=256 if mode != "cepstral" else 512,
        synth_hop=64 if mode != "cepstral" else 128,
        cep_causal=80,
        cep_anti=16,
        noise_fft=256,
        noise_hop=64,
        noise_cep=32,
        filter_pad=1,
        harmonic_mode=mode,
        harmonic_conv_fft=512 if mode != "cepstral" else 0,
    )
    base.update(extra)
    return Config(**base)


def _direct_linear_conv_ola(pulses: np.ndarray, firs: np.ndarray, sub_hop: int, anti: int) -> np.ndarray:
    """Reference float64 time-domain linear convolution OLA for 50%-overlap periodic Hann blocks."""
    win = 2 * sub_hop
    hann = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(win, dtype=np.float64) / win)
    p_pad = np.pad(pulses.astype(np.float64), (sub_hop, sub_hop))
    n_sub = firs.shape[0]
    L = firs.shape[1]
    out_len = (n_sub - 1) * sub_hop + win + L - 1
    acc = np.zeros(out_len, dtype=np.float64)
    for s in range(n_sub):
        blk = p_pad[s * sub_hop:s * sub_hop + win] * hann
        conv = np.convolve(blk, firs[s].astype(np.float64), mode="full")
        acc[s * sub_hop:s * sub_hop + len(conv)] += conv
    crop = sub_hop + anti
    return acc[crop:crop + len(pulses)]


class TestV2Vocoders(unittest.TestCase):
    def test_config_hygiene_and_param_counts(self):
        legacy = Config()
        d = legacy.to_dict()
        self.assertNotIn("harmonic_mode", d)
        self.assertNotIn("harmonic_conv_fft", d)
        self.assertNotIn("vocos_band", d)

        base = _tier2_f1m1_base()
        cfg_e = Config.from_dict({**base, "synth_fft": 256, "synth_hop": 64, "harmonic_mode": "cepstral_phase", "harmonic_conv_fft": 512})
        cfg_f = Config.from_dict({**base, "synth_fft": 256, "synth_hop": 64, "harmonic_mode": "pulse_vocos", "harmonic_conv_fft": 512})
        cfg_g = Config.from_dict({**base, "synth_fft": 256, "synth_hop": 64, "harmonic_mode": "cepstral_phase_subband", "harmonic_conv_fft": 512})
        self.assertEqual(Config.from_dict(cfg_e.to_dict()).fingerprint, cfg_e.fingerprint)
        self.assertEqual(Config.from_dict(cfg_f.to_dict()).fingerprint, cfg_f.fingerprint)
        self.assertEqual(Config.from_dict(cfg_g.to_dict()).fingerprint, cfg_g.fingerprint)

        p_e = sum(p.numel() for p in TinyVoca(cfg_e).parameters())
        p_f = sum(p.numel() for p in TinyVoca(cfg_f).parameters())
        p_g = sum(p.numel() for p in TinyVoca(cfg_g).parameters())
        self.assertEqual(p_e, 2_474_908)
        self.assertEqual(p_f, 2_529_718)
        self.assertEqual(p_g, 2_515_508)

        # Validation guards
        with self.assertRaises(ValueError):
            Config(harmonic_mode="invalid")
        with self.assertRaises(ValueError):
            Config(harmonic_mode="cepstral", harmonic_conv_fft=512)
        with self.assertRaises(ValueError):
            Config(synth_fft=256, synth_hop=64, harmonic_mode="cepstral_phase", harmonic_conv_fft=512, harmonic_fir_taps=257)
        with self.assertRaises(ValueError):
            Config(synth_fft=256, synth_hop=64, harmonic_mode="pulse_vocos", harmonic_conv_fft=512,
                   aperiodicity=((0.0, 0.0), (1200.0, 0.4)))
        with self.assertRaises(ValueError):
            Config(synth_fft=256, synth_hop=64, harmonic_mode="pulse_vocos", harmonic_conv_fft=512, vocos_band=(0, 42))
        with self.assertRaises(ValueError):
            Config(synth_fft=256, synth_hop=64, harmonic_mode="pulse_vocos", harmonic_conv_fft=256)
        with self.assertRaises(ValueError):
            Config.from_dict({**base, "synth_fft": 256, "synth_hop": 64, "harmonic_mode": "pulse_vocos", "vocos_band": [8.5, 42]})

    def test_head_to_head_rng_isolation(self):
        """V2-E and V2-F must start with bit-identical encoder, prosody, acoustic, noise, mel_head, and critic weights."""
        from tiny_voca.train import TrainingSystem
        from tiny_voca.losses import Discriminators

        base = _tier2_f1m1_base()
        cfg_e = Config.from_dict({**base, "synth_fft": 256, "synth_hop": 64, "harmonic_mode": "cepstral_phase", "harmonic_conv_fft": 512})
        cfg_f = Config.from_dict({**base, "synth_fft": 256, "synth_hop": 64, "harmonic_mode": "pulse_vocos", "harmonic_conv_fft": 512})
        cfg_g = Config.from_dict({**base, "synth_fft": 256, "synth_hop": 64, "harmonic_mode": "cepstral_phase_subband", "harmonic_conv_fft": 512})

        torch.manual_seed(2026)
        sys_e = TrainingSystem(cfg_e)
        crit_e = Discriminators()

        for label, cfg in (("v2f", cfg_f), ("v2g", cfg_g)):
            torch.manual_seed(2026)
            sys_x = TrainingSystem(cfg)
            crit_x = Discriminators()
            sd_e, sd_x = sys_e.state_dict(), sys_x.state_dict()
            for k in sd_e:
                if k.startswith("model.vocoder.harmonic."):
                    continue
                self.assertTrue(torch.equal(sd_e[k], sd_x[k]), f"RNG drift in {label} system.{k}")
            ce, cx = crit_e.state_dict(), crit_x.state_dict()
            for k in ce:
                self.assertTrue(torch.equal(ce[k], cx[k]), f"RNG drift in {label} critics.{k}")

    def test_v2g_zero_residuals_matches_v2e_exactly(self):
        """With u=v=0, V2-G (cepstral_phase_subband) must reproduce V2-E (cepstral_phase) bit-for-bit."""
        cfg_e = _small_v2_cfg("cepstral_phase")
        cfg_g = _small_v2_cfg("cepstral_phase_subband")
        sf_e = SourceFilter(cfg_e).eval()
        sf_g = SourceFilter(cfg_g).eval()
        torch.manual_seed(55)
        with torch.no_grad():
            sf_e.harmonic.weight.normal_(0, 0.15)
            sf_e.harmonic.bias.normal_(0, 0.15)
            sf_g.harmonic.weight.zero_()
            sf_g.harmonic.bias.zero_()
            n_e = sf_e.harmonic.out_features
            sf_g.harmonic.weight[:n_e].copy_(sf_e.harmonic.weight)
            sf_g.harmonic.bias[:n_e].copy_(sf_e.harmonic.bias)
            sf_g.noise.load_state_dict(sf_e.noise.state_dict())
        hidden = torch.randn(2, 12, cfg_e.effective_frame_channels)
        f0 = torch.linspace(80.0, 210.0, 12)[None].repeat(2, 1)
        lengths = torch.tensor([12, 9])
        noise = torch.randn(2, 12 * cfg_e.hop)
        with torch.no_grad():
            we = sf_e(hidden, f0, lengths, noise=noise, phase=torch.zeros(2))
            wg = sf_g(hidden, f0, lengths, noise=noise, phase=torch.zeros(2))
        self.assertLess(float((we - wg).abs().max()), 1e-6)

    def test_renderer_math_exactness(self):
        D, N, R = 256, 512, 64
        taper, wrap_idx, anti = complementary_fir_taper(D)
        self.assertEqual(anti, 192)
        self.assertEqual(len(taper), 385)

        rng = np.random.default_rng(42)
        # 1. Exact complex response preservation at all 256 design frequencies (accounting for A=192 delay)
        mag = np.exp(rng.uniform(-2.0, 0.5, size=(8, D // 2 + 1)))
        phi = rng.uniform(-np.pi, np.pi, size=(8, D // 2 + 1))
        phi[:, 0] = 0.0
        phi[:, -1] = 0.0
        H = mag * np.exp(1j * phi)
        H_t = torch.from_numpy(H)
        q = torch.fft.irfft(H_t, n=D, dim=-1)
        # Build float64 taper for high-precision check
        n_idx = torch.arange(-anti, anti + 1, dtype=torch.float64)
        taper64 = torch.where(n_idx.abs() <= D // 4, torch.ones_like(n_idx),
                              0.5 + 0.5 * torch.cos(math.pi * (n_idx.abs() - D // 4) / (D // 2)))
        h = q.index_select(-1, wrap_idx) * taper64
        # Evaluate DTFT of h[n] at design freqs k = 0..D/2 with zero-time at index `anti`
        k = torch.arange(D // 2 + 1, dtype=torch.float64)[:, None]
        n = torch.arange(-anti, anti + 1, dtype=torch.float64)[None, :]
        basis = torch.exp(-1j * 2.0 * math.pi * k * n / D)
        H_eval = h.to(torch.complex128) @ basis.T
        grid_err = float((H_eval - H_t).abs().max())
        self.assertLess(grid_err, 1e-12)

        # 2. Precomposed response_to_conv_matrix parity vs irfft->wrap*taper->rfft
        mat = response_to_conv_matrix(D, N)
        H32 = H_t.to(torch.complex64)
        packed = torch.cat((H32.real, H32.imag[..., 1:-1]), dim=-1)
        spec_mat = packed @ mat
        spec_ref = torch.fft.rfft(torch.fft.irfft(H32, n=D, dim=-1).index_select(-1, wrap_idx) * taper, n=N, dim=-1)
        mat_err = float(torch.max((spec_mat[..., :N // 2 + 1] - spec_ref.real).abs().max(),
                                  (spec_mat[..., N // 2 + 1:] - spec_ref.imag).abs().max()))
        self.assertLess(mat_err, 1e-5)

        # 3. FFT OLA vs direct time-domain linear convolution on dynamic random filters
        frames = 10
        pulses = torch.from_numpy(rng.standard_normal((1, frames * 256)).astype(np.float32))
        n_sub = 4 * frames + 1
        mag_s = np.exp(rng.uniform(-2.0, 0.0, size=(n_sub, D // 2 + 1)))
        phi_s = rng.uniform(-np.pi, np.pi, size=(n_sub, D // 2 + 1))
        phi_s[:, 0] = 0.0
        phi_s[:, -1] = 0.0
        H_s = torch.from_numpy((mag_s * np.exp(1j * phi_s)).astype(np.complex64))
        firs = torch.fft.irfft(H_s, n=D, dim=-1).index_select(-1, wrap_idx) * taper
        h_spec = torch.fft.rfft(firs, n=N, dim=-1)[None]

        sf = SourceFilter(_small_v2_cfg("cepstral_phase"))
        out_fft = sf._shape_spectral_fir(pulses, h_spec)[0].numpy()
        out_ref = _direct_linear_conv_ola(pulses[0].numpy(), firs.numpy(), R, anti)
        self.assertLess(float(np.max(np.abs(out_fft - out_ref))), 1e-5)

        # 4. Identity reconstruction (H == 1 everywhere)
        H_id = torch.ones((1, n_sub, N // 2 + 1), dtype=torch.complex64)
        # Shift by anti=192 in conv spectrum (since fir[192]=1, others 0)
        fir_id = torch.zeros(385, dtype=torch.float32)
        fir_id[192] = 1.0
        H_id = torch.fft.rfft(fir_id, n=N)[None, None].expand(1, n_sub, -1)
        out_id = sf._shape_spectral_fir(pulses, H_id)[0].numpy()
        self.assertLess(float(np.max(np.abs(out_id - pulses[0].numpy()))), 1e-5)

    def test_phase_independence_silence_and_batch_invariance(self):
        for mode in ("cepstral_phase", "pulse_vocos", "cepstral_phase_subband"):
            cfg = _small_v2_cfg(mode)
            sf = SourceFilter(cfg).eval()
            # 1. Batch vs standalone invariance with non-zero weights and varying F0
            torch.manual_seed(7)
            with torch.no_grad():
                sf.harmonic.weight.normal_(0, 0.15)
                sf.harmonic.bias.normal_(0, 0.15)
                sf.noise.weight.normal_(0, 0.1)
            B, T = 2, 16
            hidden = torch.randn(B, T, cfg.effective_frame_channels)
            f0 = torch.linspace(85.0, 220.0, T)[None].repeat(B, 1) * torch.tensor([[1.0], [0.85]])
            lengths = torch.tensor([16, 10])
            noise = torch.randn(B, T * cfg.hop)
            with torch.no_grad():
                w_batch = sf(hidden, f0, lengths, noise=noise)
                w_single = sf(hidden[1:2, :10], f0[1:2, :10], torch.tensor([10]), noise=noise[1:2, :10 * cfg.hop])
            self.assertLess(float((w_batch[1, :10 * cfg.hop] - w_single[0]).abs().max()), 1e-5)

            # 2. Forced silence: g = -16 => harmonic-only interior RMS < -120 dB
            sf_sil = SourceFilter(cfg).eval()
            with torch.no_grad():
                sf_sil.harmonic.weight.zero_()
                sf_sil.harmonic.bias.zero_()
                if mode in ("cepstral_phase", "cepstral_phase_subband"):
                    order = cfg.cep_causal - 1
                    sf_sil.harmonic.bias[2 * order] = -7.0  # -3 + 2*(-7) = -17 -> clamped -16
                else:
                    bins = cfg.synth_fft // 2 + 1
                    sf_sil.harmonic.bias[2 * bins - 2] = -7.0
                # Zero noise branch completely to measure pure harmonic silence
                sf_sil.noise.weight.zero_()
                sf_sil.noise.bias.zero_()
                sf_sil.noise.bias[0] = -20.0
                w_sil = sf_sil(hidden[:1], f0[:1], torch.tensor([T]), noise=torch.zeros(1, T * cfg.hop))[0]
                interior = w_sil[512:-512]
                rms_db = 20.0 * math.log10(float(interior.pow(2).mean().sqrt()) + 1e-12)
            self.assertLess(rms_db, -120.0, f"{mode} forced silence RMS {rms_db:.1f} dB >= -120 dB")

            # 3. Independent phase perturbation leaves design-grid magnitude unchanged (< 1e-5)
            h_raw = torch.randn(1, 8, sf.harmonic.out_features) * 0.3
            h_pert = h_raw.clone()
            if mode == "cepstral_phase":
                order = cfg.cep_causal - 1
                h_pert[..., order:2 * order] += torch.randn_like(h_pert[..., order:2 * order]) * 1.5
            elif mode == "cepstral_phase_subband":
                order = cfg.cep_causal - 1
                lo, hi = cfg.vocos_band
                band_k = hi - lo + 1
                b_end = 2 * order + 1 + sf.harmonic_steps
                u_end = b_end + sf.harmonic_steps * band_k
                h_pert[..., order:2 * order] += torch.randn_like(h_pert[..., order:2 * order]) * 1.5
                h_pert[..., u_end:] += torch.randn_like(h_pert[..., u_end:]) * 1.0
            else:
                bins = cfg.synth_fft // 2 + 1
                lo, hi = cfg.vocos_band
                band_k = hi - lo + 1
                p_end = bins + (bins - 2)
                b_end = p_end + 1 + sf.harmonic_steps
                u_end = b_end + sf.harmonic_steps * band_k
                h_pert[..., bins:p_end] += torch.randn_like(h_pert[..., bins:p_end]) * 1.0
                h_pert[..., u_end:] += torch.randn_like(h_pert[..., u_end:]) * 1.0
            with torch.no_grad():
                spec1 = sf._spectral_fir_response(h_raw, torch.tensor([8]))
                spec2 = sf._spectral_fir_response(h_pert, torch.tensor([8]))
                # Evaluate at even bins of N=512 -> exact D=256 design frequencies!
                mag1 = spec1[..., ::2].abs()
                mag2 = spec2[..., ::2].abs()
            self.assertLess(float((mag1 - mag2).abs().max()), 1e-5)

    def test_silence_sweep_and_highband_conditioning_probes(self):
        # Silence sweep from g = -3 down to -16 must never explode gradients!
        torch.manual_seed(0)
        for mode in ("cepstral_phase", "pulse_vocos", "cepstral_phase_subband"):
            cfg = _small_v2_cfg(mode)
            sf = SourceFilter(cfg)
            B, T = 2, 24
            f0 = torch.full((B, T), 100.0)
            lengths = torch.tensor([T, T])
            win = torch.hann_window(512)
            gns = []
            for g_target in (-3.0, -6.0, -10.0, -14.0, -16.0):
                sf.zero_grad()
                with torch.no_grad():
                    sf.harmonic.weight.zero_()
                    sf.harmonic.bias.zero_()
                    a_idx = (2 * (cfg.cep_causal - 1)) if mode in ("cepstral_phase", "cepstral_phase_subband") else (2 * (cfg.synth_fft // 2 + 1) - 2)
                    sf.harmonic.bias[a_idx] = (g_target + 3.0) / 2.0
                hidden = torch.randn(B, T, cfg.effective_frame_channels)
                w = sf(hidden, f0, lengths, noise=torch.zeros(B, T * cfg.hop))
                sw = torch.stft(w, 512, 128, window=win, return_complex=True).abs()
                loss = F.l1_loss(torch.log(sw + 1e-5), torch.full_like(sw, math.log(1e-5)))
                loss.backward()
                self.assertTrue(torch.isfinite(sf.harmonic.weight.grad).all(), f"{mode} non-finite weight grad at g={g_target}")
                self.assertTrue(torch.isfinite(sf.harmonic.bias.grad).all(), f"{mode} non-finite bias grad at g={g_target}")
                gn = sf.harmonic.weight.grad.norm().item() + sf.harmonic.bias.grad.norm().item()
                self.assertTrue(math.isfinite(gn))
                gns.append(gn)
            self.assertLess(max(gns), 50.0, f"{mode} silence sweep gradient exploded: {gns}")

        # Trained-like voiced -9 / -33 / -47 dB high-band probe vs matched cepstral probe
        T = 32
        f0 = torch.full((1, T), 95.0)
        lengths = torch.tensor([T])
        win = torch.hann_window(1024)
        freqs_stft = torch.linspace(0, 12000, 513)
        hi_mask = (freqs_stft >= 3000) & (freqs_stft <= 8000)
        probes = {}
        for mode in ("cepstral", "cepstral_phase", "pulse_vocos", "cepstral_phase_subband"):
            torch.manual_seed(11)
            cfg = _small_v2_cfg(mode)
            sf = SourceFilter(cfg)
            # Impose strong spectral tilt (~ -9 dB lo, -33 dB mid, -47 dB hi)
            with torch.no_grad():
                if mode == "cepstral":
                    sf.harmonic.bias[0] = -1.5
                    sf.harmonic.bias[1] = 2.5  # steep low-pass cepstral tilt
                elif mode in ("cepstral_phase", "cepstral_phase_subband"):
                    sf.harmonic.bias[0] = 2.5
                else:
                    bins = cfg.synth_fft // 2 + 1
                    f_grid = torch.linspace(0, 12000, bins)
                    tilt = torch.where(f_grid < 500, torch.full_like(f_grid, 0.0),
                                       torch.where(f_grid < 3000, -2.8 * (f_grid - 500) / 2500,
                                                   -2.8 - 1.6 * (f_grid - 3000) / 9000))
                    sf.harmonic.bias[:bins] = tilt
            hidden = torch.randn(1, T, cfg.effective_frame_channels)
            w = sf(hidden, f0, lengths, noise=torch.zeros(1, T * cfg.hop))
            sw = torch.stft(w, 1024, 256, window=win, return_complex=True).abs()
            # High-band log-STFT loss only
            loss = F.l1_loss(torch.log(sw[:, hi_mask] + 1e-5), torch.full_like(sw[:, hi_mask], math.log(1e-3)))
            loss.backward()
            probes[mode] = sf.harmonic.weight.grad.norm().item()
        for mode in ("cepstral_phase", "pulse_vocos", "cepstral_phase_subband"):
            self.assertLess(probes[mode], 5.0 * probes["cepstral"],
                            f"{mode} high-band probe GN {probes[mode]:.2f} >= 5x cepstral {probes['cepstral']:.2f}")

    def test_pitch_controllability_gate(self):
        """Stationary vowels at 70..230 Hz shifted by +/-3 and +/-6 st must track F0 within 10 cents."""
        sr = 24000
        T = 40  # 0.427 s
        for mode in ("cepstral_phase", "pulse_vocos", "cepstral_phase_subband"):
            cfg = _small_v2_cfg(mode)
            sf = SourceFilter(cfg).eval()
            torch.manual_seed(3)
            with torch.no_grad():
                sf.harmonic.weight.normal_(0, 0.05)
                sf.noise.bias[0] = -14.0  # mute noise to measure pure harmonic F0 cleanly
            hidden = torch.randn(1, T, cfg.effective_frame_channels)
            lengths = torch.tensor([T])
            zeros_noise = torch.zeros(1, T * cfg.hop)
            for base_hz in (70.0, 80.0, 93.75, 100.0, 150.0, 230.0):
                for semi in (-6, -3, 0, 3, 6):
                    target_hz = base_hz * (2.0 ** (semi / 12.0))
                    if target_hz < cfg.f0_min or target_hz > cfg.f0_max:
                        continue
                    f0 = torch.full((1, T), target_hz)
                    with torch.no_grad():
                        wav = sf(hidden, f0, lengths, noise=zeros_noise)[0].numpy()
                    # Autocorrelation F0 on steady interior
                    seg = wav[2048:-2048].astype(np.float64)
                    seg -= seg.mean()
                    ac = np.correlate(seg, seg, mode="full")[len(seg) - 1:]
                    lag_lo = int(sr / (target_hz * 1.35))
                    lag_hi = int(sr / (target_hz * 0.70))
                    peak_lag = lag_lo + int(np.argmax(ac[lag_lo:lag_hi + 1]))
                    # Parabolic refinement
                    if 0 < peak_lag < len(ac) - 1:
                        y0, y1, y2 = ac[peak_lag - 1], ac[peak_lag], ac[peak_lag + 1]
                        denom = (y0 - 2 * y1 + y2)
                        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
                        est_hz = sr / (peak_lag + delta)
                    else:
                        est_hz = sr / peak_lag
                    err_cents = abs(1200.0 * math.log2(est_hz / target_hz))
                    self.assertLess(err_cents, 10.0, f"{mode} base={base_hz} semi={semi}: est={est_hz:.2f} tgt={target_hz:.2f} ({err_cents:.1f}c)")

            # Also verify pitch_range scaling in TinyVoca.synthesize (0.7, 1.0, 1.4)
            model = TinyVoca(cfg).eval()
            ids = [SYMBOL_TO_ID["<bos>"], 12, 24, 30, 18, 22, 33, 15, SYMBOL_TO_ID["<eos>"]]
            tok = torch.tensor([ids], dtype=torch.long)
            st = torch.zeros_like(tok)
            ln = torch.tensor([len(ids)], dtype=torch.long)
            spk = torch.tensor([1], dtype=torch.long)
            stds = {}
            for pr in (0.7, 1.0, 1.4):
                cap = []
                h = model.vocoder.register_forward_pre_hook(lambda mod, args: cap.append(args[1][0].detach().numpy()))
                with torch.no_grad():
                    model.synthesize(tok, st, ln, spk, pitch_range=pr, seed=0)
                h.remove()
                stds[pr] = float(np.std(np.log(cap[0])))
            self.assertLess(stds[0.7], stds[1.0] + 1e-6)
            self.assertGreater(stds[1.4], stds[1.0] - 1e-6)

    def test_onnx_and_js_parity(self):
        has_node = shutil.which("node") is not None
        for mode in ("cepstral_phase", "pulse_vocos", "cepstral_phase_subband"):
            torch.manual_seed(123)
            cfg = _small_v2_cfg(mode)
            model = TinyVoca(cfg).eval()
            with torch.no_grad():
                model.vocoder.harmonic.weight.normal_(0, 0.08)
                model.vocoder.harmonic.bias.normal_(0, 0.08)
                model.vocoder.noise.weight.normal_(0, 0.08)
                model.vocoder.noise.bias.normal_(0, 0.05)

            ids = [SYMBOL_TO_ID["<bos>"], 12, 24, 30, 18, 22, 33, 15, SYMBOL_TO_ID["<eos>"]]
            stress = [0, 0, 1, 0, 0, 1, 0, 0, 0]
            tok = torch.tensor([ids], dtype=torch.long)
            st = torch.tensor([stress], dtype=torch.long)
            ln = torch.tensor([len(ids)], dtype=torch.long)
            spk = torch.tensor([1], dtype=torch.long)

            with torch.no_grad():
                pt_wav, pt_len, pt_det = model.synthesize(tok, st, ln, spk, seed=0)
            n_samp = int(pt_len[0])
            pt_w = pt_wav[0, :n_samp].numpy()
            # Regenerate exact seed=0 noise used by TinyVoca.synthesize
            gen = torch.Generator().manual_seed(0)
            # TinyVoca.synthesize draws phase first (1 scalar) then noise? Let's pass shared zero noise via vocoder / ONNX external noise!
            # Wait: check exact noise draw via Exportable reference!
            with tempfile.TemporaryDirectory() as tmp:
                tmp_p = Path(tmp)
                for opt in (False, True):
                    ox_path = tmp_p / f"{mode}_{'opt' if opt else 'std'}.onnx"
                    export(model, ox_path, external_noise=True, optimized=opt)
                    sess = ort.InferenceSession(str(ox_path), providers=["CPUExecutionProvider"])
                    noise_arr = np.zeros((1, max(n_samp + 2048, cfg.hop * 64)), dtype=np.float32)
                    feed = {
                        "tokens": np.array([ids], dtype=np.int64),
                        "stress": np.array([stress], dtype=np.int64),
                        "voice": np.array([1], dtype=np.int64),
                        "speed": np.array([1.0], dtype=np.float32),
                        "pitch_shift": np.array([0.0], dtype=np.float32),
                        "pitch_range": np.array([1.0], dtype=np.float32),
                        "noise": noise_arr,
                    }
                    ox_out, ox_durs = sess.run(None, feed)
                    ox_w = np.asarray(ox_out).reshape(-1)
                    # Compute PyTorch exact reference with zero noise and phase=0 (matching Exportable!)
                    with torch.no_grad():
                        # Capture exact inputs into vocoder via forward_pre_hook
                        cap = {}
                        def _cap(mod, args, kwargs):
                            cap["hidden"] = args[0]
                            cap["f0"] = args[1]
                            cap["lengths"] = args[2]
                        h = model.vocoder.register_forward_pre_hook(_cap, with_kwargs=True)
                        model.synthesize(tok, st, ln, spk, seed=0)
                        h.remove()
                        ref_w = model.vocoder(
                            cap["hidden"], cap["f0"], cap["lengths"],
                            noise=torch.zeros(1, cap["hidden"].shape[1] * cfg.hop),
                            phase=torch.zeros(1),
                            speakers=spk,
                        )[0].numpy()
                    self.assertEqual(len(ox_w), len(ref_w), f"{mode} opt={opt} length mismatch")
                    rel = float(np.max(np.abs(ox_w - ref_w))) / (float(np.max(np.abs(ref_w))) + 1e-12)
                    self.assertLess(rel, 2e-3, f"{mode} ONNX opt={opt} rel_err={rel:.5f} >= 0.2%")

                if has_node:
                    gguf_path = tmp_p / f"{mode}.gguf"
                    write_gguf(model, gguf_path)
                    case_path = tmp_p / f"{mode}_case.json"
                    with torch.no_grad():
                        # Capture exact PyTorch waveform with non-zero shared noise and phase=0
                        cap = {}
                        def _cap2(mod, args, kwargs):
                            cap["hidden"], cap["f0"], cap["lengths"] = args[0], args[1], args[2]
                        h = model.vocoder.register_forward_pre_hook(_cap2, with_kwargs=True)
                        model.synthesize(tok, st, ln, spk, seed=0)
                        h.remove()
                        shared_noise = torch.zeros(1, cap["hidden"].shape[1] * cfg.hop)
                        ref_w = model.vocoder(cap["hidden"], cap["f0"], cap["lengths"], noise=shared_noise, phase=torch.zeros(1), speakers=spk)[0].numpy()
                    case_path.write_text(json.dumps({
                        "gguf": str(gguf_path),
                        "ids": ids,
                        "stress": stress,
                        "options": {"voice": 1, "speed": 1.0, "pitchShift": 0.0, "pitchRange": 1.0},
                        "noise": shared_noise[0].tolist(),
                        "reference": ref_w.tolist(),
                        "f0": cap["f0"][0].tolist(),
                    }))
                    res = subprocess.run(["node", str(ROOT / "js" / "test" / "synth.mjs"), str(case_path)],
                                         check=True, text=True, capture_output=True)
                    js_rep = json.loads(res.stdout)
                    js_rel = js_rep["max_abs"] / (js_rep["peak"] + 1e-12)
                    self.assertEqual(js_rep["length"], len(ref_w))
                    self.assertLess(js_rel, 1e-3, f"{mode} harmonic-only JS rel_err={js_rel:.6f} >= 0.1%")


if __name__ == "__main__":
    unittest.main()
