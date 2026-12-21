"""ONNX export of free-running synthesis.

    python -m tiny_voca.export --checkpoint inference.pt --output tiny-voca.onnx

The exported graph speaks one utterance: phoneme ids and stress in, waveform
out. Text is turned into ids outside the graph (``tiny_voca.text.phonemize``).

``Exportable`` computes the same audio as ``TinyVoca.synthesize`` for a single
utterance, written with operations ONNX has: the short-time Fourier transforms
of the source-filter head become real convolutions with fixed kernels, the
complex filter responses are kept as separate real and imaginary parts, and
the frame expansion uses a comparison instead of a sorted search.
``--optimized`` writes a smaller, faster graph with the same audio up to float
rounding (see ``Exportable``).

Inputs
    tokens       int64 [1, N]   phoneme ids, with the edge tokens
    stress       int64 [1, N]
    voice        int64 [1]      index into ``voices`` in the metadata
    speed        float32 [1]    1.0 = as predicted, larger is faster
    pitch_shift  float32 [1]    added to log F0 (0.058 is about a semitone)
    pitch_range  float32 [1]    scales pitch movement around the mean
Outputs
    audio        float32 [1, samples]
    durations    int64 [1, N]   frames per token (``hop`` samples each)
"""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from .infer import load_model, match_frontend
from .model import response_to_conv_matrix
from .text import SYMBOL_TO_ID, SYMBOLS, frontend_fingerprint, frontend_identity, frontend_rules_fingerprint

_SP_ID = SYMBOL_TO_ID["<sp>"]

INPUTS = ("tokens", "stress", "voice", "speed", "pitch_shift", "pitch_range")
OUTPUTS = ("audio", "durations")


def _cepstrum_matrices(positions, fft):
    """Real and imaginary parts of rfft for unit coefficients at ``positions``."""
    buffer = torch.zeros(len(positions), fft, dtype=torch.float64)
    buffer[torch.arange(len(positions)), torch.tensor(positions)] = 1
    spectrum = torch.fft.rfft(buffer, dim=-1)
    return spectrum.real.float(), spectrum.imag.float()


def _analysis_kernels(window):
    """Convolution kernels [bins, 1, fft] giving the real and imaginary STFT."""
    fft = len(window)
    spectrum = torch.fft.rfft(torch.eye(fft, dtype=torch.float64) * window.double(), dim=-1)
    return spectrum.real.T[:, None].float().contiguous(), spectrum.imag.T[:, None].float().contiguous()


def _synthesis_kernel(window):
    """Transposed-convolution kernel [2 * bins, 1, fft]: windowed inverse rfft
    of the real parts (first half of the channels) and imaginary parts."""
    fft = len(window)
    bins = fft // 2 + 1
    unit = torch.eye(bins, dtype=torch.complex128)
    real = torch.fft.irfft(unit, n=fft, dim=-1)
    imaginary = torch.fft.irfft(unit * 1j, n=fft, dim=-1)
    return (torch.cat((real, imaginary)) * window.double())[:, None].float().contiguous()


class _FrameOwners(torch.autograd.Function):
    """The token that owns each frame: count the token ends at every frame,
    then sum them along time. O(tokens + frames) instead of a comparison of
    every frame with every end. Equal ends (zero durations) add up."""

    @staticmethod
    def forward(ctx, ends, frame):
        zeros = torch.cat((torch.zeros_like(frame), ends.new_zeros((1, 1))), dim=1)
        counts = zeros.scatter_add(1, ends, torch.ones_like(ends))
        return counts.cumsum(1)[:, :-1]

    @staticmethod
    def symbolic(g, ends, frame):
        constant = lambda value: g.op("Constant", value_t=torch.tensor(value, dtype=torch.int64))
        zeros = g.op("ConstantOfShape", g.op("Shape", frame), value_t=torch.zeros(1, dtype=torch.int64))
        zeros = g.op("Concat", zeros, constant([[0]]), axis_i=1)
        ones = g.op("ConstantOfShape", g.op("Shape", ends), value_t=torch.ones(1, dtype=torch.int64))
        counts = g.op("ScatterElements", zeros, ends, ones, axis_i=1, reduction_s="add")
        owners = g.op("CumSum", counts, constant(1))
        return g.op("Slice", owners, constant([0]), constant([-1]), constant([1]))


def _envelope_rows(window):
    # In the kept crop the left edge lacks the fourth window for exactly one hop.
    # The right crop ends before the last analysis frame contributes any samples.
    quarters = window.double().square().float().reshape(4, -1)
    w0, w1, w2, w3 = quarters.unbind()
    prefix = (w2 + w1) + w0
    return prefix, ((w3 + w2) + w1) + w0


class Exportable(nn.Module):
    """Single-utterance synthesis in ONNX-friendly operations.

    ``optimized`` gives the same audio, up to float rounding, with a smaller
    graph that runs faster:
    no all-true masks (one utterance has no padding), real and imaginary
    parts in one convolution and one matrix product, no analysis frame past
    the end, a precomputed overlap-add envelope, and frame owners by a running
    count (opset 16 or later)."""

    def __init__(self, model, external_noise=False, optimized=False, omit_mask=True, sp_pause_threshold=0.5):
        super().__init__()
        self.model = model
        self.external_noise = external_noise
        self.optimized = optimized
        # fr: the all-true masks are left out by default; ``optimized`` always leaves them out.
        self.omit_mask = omit_mask or optimized
        self.sp_pause_threshold = float(sp_pause_threshold)
        if self.sp_pause_threshold >= 1.0:
            self._sp_logit_threshold = 1e9
        elif self.sp_pause_threshold <= 0.0:
            self._sp_logit_threshold = -1e9
        else:
            self._sp_logit_threshold = math.log(self.sp_pause_threshold / (1.0 - self.sp_pause_threshold))
        c = model.config
        v = model.vocoder
        if optimized and (c.synth_fft != 4 * c.synth_hop or c.noise_fft != 4 * c.noise_hop):
            raise ValueError("the optimized graph needs synthesis windows of four hops")
        # filter_pad: each window of ``fft`` samples is zero-padded to ``fft * filter_pad`` points (linear rather than
        # circular convolution inside the window), as in ``model.filtered``; 1 leaves every tensor as before.
        self.filter_pad = pad = c.filter_pad
        if c.harmonic_fir_taps > 0 or c.is_spectral_fir:
            n_fft = c.effective_harmonic_conv_fft
            win = 2 * c.synth_hop
            if c.harmonic_fir_taps > 0:
                real, imaginary = _cepstrum_matrices(list(range(c.harmonic_fir_taps)), n_fft)
                taper = v.fir_taper[:, None]
                real, imaginary = (real * taper).contiguous(), (imaginary * taper).contiguous()
                self.register_buffer("fir_real", real, persistent=False)
                self.register_buffer("fir_imaginary", imaginary, persistent=False)
                if optimized:
                    self.register_buffer("fir_response", torch.cat((real, imaginary), dim=1).contiguous(), persistent=False)
            else:
                self.register_buffer("v2_response_to_conv", response_to_conv_matrix(c.synth_fft, n_fft), persistent=False)
            padded_win = F.pad(v.fir_window, (0, n_fft - win))
            a_real, a_imag = (k[..., :win].contiguous() for k in _analysis_kernels(padded_win))
            self.register_buffer("fir_analysis_real", a_real, persistent=False)
            self.register_buffer("fir_analysis_imaginary", a_imag, persistent=False)
            self.register_buffer("fir_synthesis", _synthesis_kernel(torch.ones(n_fft, dtype=torch.float32)), persistent=False)
            if optimized:
                self.register_buffer("fir_analysis", torch.cat((a_real, a_imag), dim=0).contiguous(), persistent=False)
            noise_real, noise_imag = _cepstrum_matrices(list(range(c.noise_cep)), c.noise_fft * pad)
            self.register_buffer("noise_real", noise_real, persistent=False)
            self.register_buffer("noise_imaginary", noise_imag, persistent=False)
            if optimized:
                self.register_buffer("noise_response", torch.cat((noise_real, noise_imag), dim=1), persistent=False)
            win_pairs = (("noise", v.noise_window),)
        else:
            causal = list(range(c.cep_causal))
            anti = [c.synth_fft * pad - 1 - i for i in range(c.cep_anti)]
            for name, (real, imaginary) in (("harmonic", _cepstrum_matrices(causal + anti, c.synth_fft * pad)),
                                            ("noise", _cepstrum_matrices(list(range(c.noise_cep)), c.noise_fft * pad))):
                self.register_buffer(f"{name}_real", real, persistent=False)
                self.register_buffer(f"{name}_imaginary", imaginary, persistent=False)
                if optimized:
                    self.register_buffer(f"{name}_response", torch.cat((real, imaginary), dim=1), persistent=False)
            win_pairs = (("synth", v.synth_window), ("noise", v.noise_window))
        for name, window in win_pairs:
            # torch.stft centres a window shorter than n_fft inside the frame. The n_fft-point transforms are only
            # non-zero on the window's own support, so the kernels keep those taps alone: framing, overlap-add
            # envelope and crop are those of the unpadded window, only the number of bins grows.
            fft = len(window)
            margin = (fft * pad - fft) // 2
            padded = F.pad(window, (margin, margin))
            real, imaginary = (k[..., margin:margin + fft].contiguous() for k in _analysis_kernels(padded))
            self.register_buffer(f"{name}_analysis_real", real, persistent=False)
            self.register_buffer(f"{name}_analysis_imaginary", imaginary, persistent=False)
            self.register_buffer(f"{name}_synthesis", _synthesis_kernel(padded)[..., margin:margin + fft].contiguous(), persistent=False)
            self.register_buffer(f"{name}_envelope", (window.double() ** 2).float()[None, None].contiguous(), persistent=False)
            if optimized:
                self.register_buffer(f"{name}_analysis", torch.cat((real, imaginary)), persistent=False)
                prefix, steady = _envelope_rows(window)
                self.register_buffer(f"{name}_prefix", prefix[None], persistent=False)
                self.register_buffer(f"{name}_steady", steady[None], persistent=False)
        if c.aperiodicity:
            # Per voice and harmonic bin: pulse and aperiodic-noise amplitudes, sqrt(1 - share) and sqrt(share).
            share = v.aperiodicity.float()
            self.register_buffer("pulse_gains", (1 - share).sqrt(), persistent=False)
            self.register_buffer("aperiodic_gains", share.sqrt(), persistent=False)
        self.register_buffer("ramp", torch.arange(c.hop, dtype=torch.float32) / c.hop, persistent=False)
        self.phase_steps = 1 << 24

    def _filter(self, source, real, imaginary, name, fft, hop, aperiodic=None, gains=None):
        """Multiply the STFT of ``source`` [1, samples] by a response given as
        real and imaginary parts [1, frames, bins], and resynthesize. With
        ``aperiodic`` [1, samples] and ``gains`` (pulse, aperiodic) [1, bins], the two
        sources are mixed bin by bin in the STFT domain before the response (mixed
        excitation, ``SourceFilter._shape_mixed``)."""
        samples = source.shape[1]
        padded = F.pad(source[:, None], (fft // 2, fft))
        s_real = F.conv1d(padded, getattr(self, f"{name}_analysis_real"), stride=hop)
        s_imaginary = F.conv1d(padded, getattr(self, f"{name}_analysis_imaginary"), stride=hop)
        if aperiodic is not None:
            padded = F.pad(aperiodic[:, None], (fft // 2, fft))
            pulse_gain, aperiodic_gain = (g[..., None] for g in gains)
            s_real = s_real * pulse_gain + F.conv1d(padded, getattr(self, f"{name}_analysis_real"), stride=hop) * aperiodic_gain
            s_imaginary = (s_imaginary * pulse_gain
                           + F.conv1d(padded, getattr(self, f"{name}_analysis_imaginary"), stride=hop) * aperiodic_gain)
        real, imaginary = real.transpose(1, 2), imaginary.transpose(1, 2)
        product = torch.cat((s_real * real - s_imaginary * imaginary, s_real * imaginary + s_imaginary * real), dim=1)
        wave = F.conv_transpose1d(product, getattr(self, f"{name}_synthesis"), stride=hop)
        envelope = F.conv_transpose1d(torch.ones_like(s_real[:, :1]), getattr(self, f"{name}_envelope"), stride=hop)
        return (wave / envelope)[:, 0, fft // 2:fft // 2 + samples]

    def _packed_filter(self, source, real, imaginary, name, fft, hop, aperiodic=None, gains=None):
        samples = source.shape[1]
        n_fft = fft * self.filter_pad
        # The final analysis frame in the reference starts just after the crop.
        padded = F.pad(source[:, None], (fft // 2, fft - hop))
        analysis = F.conv1d(padded, getattr(self, f"{name}_analysis"), stride=hop)
        if aperiodic is not None:
            padded = F.pad(aperiodic[:, None], (fft // 2, fft - hop))
            pulse_gain, aperiodic_gain = (torch.cat((g, g), dim=-1)[..., None] for g in gains)
            analysis = analysis * pulse_gain + F.conv1d(padded, getattr(self, f"{name}_analysis"), stride=hop) * aperiodic_gain
        s_real, s_imaginary = analysis.split(n_fft // 2 + 1, dim=1)
        real, imaginary = real.transpose(1, 2), imaginary.transpose(1, 2)
        product = torch.cat((s_real * real - s_imaginary * imaginary, s_real * imaginary + s_imaginary * real), dim=1)
        wave = F.conv_transpose1d(product, getattr(self, f"{name}_synthesis"), stride=hop, padding=fft // 2)[:, 0, :samples]
        steady = getattr(self, f"{name}_steady").expand(samples // hop - 1, -1)
        envelope = torch.cat((getattr(self, f"{name}_prefix"), steady)).reshape(1, -1)
        return wave / envelope

    @staticmethod
    def _response(cepstrum, real, imaginary):
        magnitude = torch.exp((cepstrum @ real).clamp(-14, 6))
        angle = cepstrum @ imaginary
        return magnitude * torch.cos(angle), magnitude * torch.sin(angle)

    def _packed_response(self, cepstrum, name, fft):
        amplitude, angle = (cepstrum @ getattr(self, f"{name}_response")).split(fft // 2 + 1, dim=-1)
        magnitude = torch.exp(amplitude.clamp(-14, 6))
        return magnitude * torch.cos(angle), magnitude * torch.sin(angle)

    def _pulses(self, f0):
        """``pulse_train`` for one utterance, without 64-bit floats (the web
        runtime has none). The phase is summed inside each frame in float32,
        where it stays below a few cycles, and across frames as 24-bit integer
        fractions of a cycle, which wrap exactly however long the utterance is."""
        c = self.model.config
        knots = torch.log(f0.clamp_min(1.0))
        knots = torch.cat((knots, knots[:, -1:]), dim=1)
        low, high = knots[:, :-1, None], knots[:, 1:, None]
        frequency = torch.exp(low * (1 - self.ramp) + high * self.ramp)
        within = torch.cumsum(frequency / c.sample_rate, dim=2)
        whole_frame = within[:, :, -1]
        steps = torch.round((whole_frame - torch.floor(whole_frame)) * self.phase_steps).long()
        start = torch.remainder(torch.cumsum(steps, dim=1) - steps, self.phase_steps).to(within.dtype) / self.phase_steps
        cycles = within + start[:, :, None]
        theta = (2 * math.pi * (cycles - torch.floor(cycles))).reshape(1, -1)
        frequency = frequency.reshape(1, -1)
        harmonics = (c.harmonic_limit * c.sample_rate / frequency).clamp_min(1.0)
        whole = torch.floor(harmonics)
        denominator = 2 * torch.sin(theta / 2)
        tiny = denominator.abs() < 1e-6
        core = torch.where(tiny, whole, torch.sin((whole + 0.5) * theta) / torch.where(tiny, torch.ones_like(denominator), denominator) - 0.5)
        wave = core + (harmonics - whole) * torch.cos((whole + 1) * theta)
        return wave * torch.sqrt(2.0 / harmonics)

    def _filter_fir(self, source, real, imaginary, aperiodic=None, gains=None):
        """Exact linear-convolution overlap-add for the dynamic mixed-phase FIR / V2 spectral-FIR harmonic branch."""
        c = self.model.config
        samples = source.shape[1]
        sub_hop = c.synth_hop
        n_fft = c.effective_harmonic_conv_fft
        bins = n_fft // 2 + 1
        padded = F.pad(source[:, None], (sub_hop, sub_hop))
        if self.optimized:
            analysis = F.conv1d(padded, self.fir_analysis, stride=sub_hop)
            if aperiodic is not None:
                ap_pad = F.pad(aperiodic[:, None], (sub_hop, sub_hop))
                pulse_gain, aperiodic_gain = (torch.cat((g, g), dim=-1)[..., None] for g in gains)
                analysis = analysis * pulse_gain + F.conv1d(ap_pad, self.fir_analysis, stride=sub_hop) * aperiodic_gain
            s_real, s_imaginary = analysis.split(bins, dim=1)
        else:
            s_real = F.conv1d(padded, self.fir_analysis_real, stride=sub_hop)
            s_imaginary = F.conv1d(padded, self.fir_analysis_imaginary, stride=sub_hop)
            if aperiodic is not None:
                ap_pad = F.pad(aperiodic[:, None], (sub_hop, sub_hop))
                pulse_gain, aperiodic_gain = (g[..., None] for g in gains)
                s_real = s_real * pulse_gain + F.conv1d(ap_pad, self.fir_analysis_real, stride=sub_hop) * aperiodic_gain
                s_imaginary = s_imaginary * pulse_gain + F.conv1d(ap_pad, self.fir_analysis_imaginary, stride=sub_hop) * aperiodic_gain
        real, imaginary = real.transpose(1, 2), imaginary.transpose(1, 2)
        product = torch.cat((s_real * real - s_imaginary * imaginary, s_real * imaginary + s_imaginary * real), dim=1)
        wave = F.conv_transpose1d(product, self.fir_synthesis, stride=sub_hop)
        anti = 3 * c.synth_fft // 4 if c.is_spectral_fir else c.harmonic_fir_anti
        crop = sub_hop + anti
        return wave[:, 0, crop:crop + samples]

    def _vocoder(self, hidden, f0, total, noise, voice=None):
        c = self.model.config
        v = self.model.vocoder
        last = total - 1
        tail = 2 if self.optimized else 3
        # Harmonic branch.
        h = v.harmonic(hidden)
        steps = v.harmonic_steps
        if c.harmonic_fir_taps > 0:
            sub = torch.minimum(torch.arange(steps * total + 1, device=hidden.device), steps * total - 1)
            here = torch.div(sub, steps, rounding_mode="floor")
            following = torch.minimum(torch.div(sub + 1, steps, rounding_mode="floor"), last)
            if self.optimized:
                h_spec = h @ self.fir_response
                h_spec = 0.5 * (h_spec.index_select(1, here) + h_spec.index_select(1, following))
                harmonic_real, harmonic_imaginary = h_spec.split(c.synth_fft * self.filter_pad // 2 + 1, dim=-1)
            else:
                fir_sub = 0.5 * (h.index_select(1, here) + h.index_select(1, following))
                harmonic_real, harmonic_imaginary = fir_sub @ self.fir_real, fir_sub @ self.fir_imaginary
        elif c.is_spectral_fir:
            sub = torch.minimum(torch.arange(steps * total + 1, device=hidden.device), steps * total - 1)
            here = torch.div(sub, steps, rounding_mode="floor")
            following = torch.minimum(here + 1, last)
            rem = sub - here * steps
            alpha = (rem.to(h.dtype) / steps)[None, :, None]

            def interp(x):
                return (1.0 - alpha) * x.index_select(1, here) + alpha * x.index_select(1, following)

            if c.harmonic_mode in ("cepstral_phase", "cepstral_phase_subband"):
                order = c.cep_causal - 1
                b_end = 2 * order + 1 + steps
                c_coef = h[..., :order]
                d_coef = h[..., order:2 * order]
                a_frame = h[..., 2 * order:2 * order + 1]
                b_sub = h[..., 2 * order + 1:b_end].flatten(1).index_select(1, sub)
                m_s = interp(c_coef @ v.v2_cos_basis)
                phi_min = interp(c_coef @ v.v2_sin_min_basis)
                phi_free = interp(d_coef @ v.v2_sin_free_basis)
                if c.harmonic_mode == "cepstral_phase_subband":
                    lo, hi = c.vocos_band
                    band_k = hi - lo + 1
                    u_end = b_end + steps * band_k
                    u_sub = h[..., b_end:u_end].reshape(1, steps * total, band_k).index_select(1, sub)
                    v_sub = h[..., u_end:].reshape(1, steps * total, band_k).index_select(1, sub)
                    delta_m = (math.log(2.0) * v.v2_band_mask) * torch.tanh(u_sub)
                    delta_p = (0.5 * v.v2_band_mask) * torch.tanh(v_sub)
                    m_s = torch.cat((m_s[..., :lo], m_s[..., lo:hi + 1] + delta_m, m_s[..., hi + 1:]), dim=-1)
                    phi_arg = phi_free / math.pi
                    phi_arg = torch.cat((phi_arg[..., :lo], phi_arg[..., lo:hi + 1] + delta_p, phi_arg[..., hi + 1:]), dim=-1)
                    phi_s = phi_min + math.pi * torch.tanh(phi_arg)
                else:
                    phi_s = phi_min + math.pi * torch.tanh(phi_free / math.pi)
                a_s = interp(a_frame).squeeze(-1)
            else:
                bins = c.synth_fft // 2 + 1
                lo, hi = c.vocos_band
                band_k = hi - lo + 1
                p_end = bins + (bins - 2)
                b_end = p_end + 1 + steps
                u_end = b_end + steps * band_k
                m_base = h[..., :bins]
                p_base = h[..., bins:p_end]
                a_frame = h[..., p_end:p_end + 1]
                b_sub = h[..., p_end + 1:b_end].flatten(1).index_select(1, sub)
                u_sub = h[..., b_end:u_end].reshape(1, steps * total, band_k).index_select(1, sub)
                v_sub = h[..., u_end:].reshape(1, steps * total, band_k).index_select(1, sub)
                m_s = interp(m_base)
                p_s = interp(p_base)
                a_s = interp(a_frame).squeeze(-1)
                delta_m = (math.log(2.0) * v.v2_band_mask) * torch.tanh(u_sub)
                delta_p = (0.5 * v.v2_band_mask) * torch.tanh(v_sub)
                m_s = torch.cat((m_s[..., :lo], m_s[..., lo:hi + 1] + delta_m, m_s[..., hi + 1:]), dim=-1)
                phi_in = math.pi * torch.tanh(torch.cat((p_s[..., :lo - 1], p_s[..., lo - 1:hi] + delta_p, p_s[..., hi:]), dim=-1))
                edge0 = torch.zeros_like(phi_in[..., :1])
                phi_s = torch.cat((edge0, phi_in, edge0), dim=-1)

            raw_mag = torch.exp(m_s.clamp(-10.0, 6.0))
            rms = torch.sqrt((raw_mag * raw_mag * v.v2_herm_weights).sum(dim=-1, keepdim=True).clamp_min(1e-12))
            unit_mag = raw_mag / rms
            g_s = (-3.0 + 2.0 * a_s + b_sub).clamp(-16.0, 2.0)
            mag = torch.exp(g_s)[..., None] * unit_mag
            h_real = mag * torch.cos(phi_s)
            h_imag = mag * torch.sin(phi_s)
            packed = torch.cat((h_real, h_imag[..., 1:-1]), dim=-1)
            h_spec = packed @ self.v2_response_to_conv
            harmonic_real, harmonic_imaginary = h_spec.split(c.effective_harmonic_conv_fft // 2 + 1, dim=-1)
        else:
            split = c.cep_causal + c.cep_anti
            sub = torch.minimum(torch.arange(steps * total + tail, device=hidden.device), steps * total - 1)
            here = torch.div(sub, steps, rounding_mode="floor")
            following = torch.minimum(torch.div(sub + 1, steps, rounding_mode="floor"), last)
            gain = h[..., split:].flatten(1).index_select(1, sub)[..., None]
            if self.optimized:
                # Frame-rate cepstrum projection (2x fewer MatMuls than subframe rate, mathematically identical).
                h_spec = (h[..., :split] * torch.cat((v.causal_lifter, v.anti_lifter))) @ self.harmonic_response
                h_spec = 0.5 * (h_spec.index_select(1, here) + h_spec.index_select(1, following))
                amplitude, angle = h_spec.split(c.synth_fft * self.filter_pad // 2 + 1, dim=-1)
                magnitude = torch.exp((amplitude + gain).clamp(-14, 6))
                harmonic_real, harmonic_imaginary = magnitude * torch.cos(angle), magnitude * torch.sin(angle)
            else:
                envelope = 0.5 * (h[..., :split].index_select(1, here) + h[..., :split].index_select(1, following))
                envelope = envelope * torch.cat((v.causal_lifter, v.anti_lifter))
                envelope = torch.cat((envelope[..., :1] + gain, envelope[..., 1:]), dim=-1)
                harmonic_real, harmonic_imaginary = self._response(envelope, self.harmonic_real, self.harmonic_imaginary)
        # Noise branch.
        n = v.noise(hidden)
        steps = v.noise_steps
        sub = torch.minimum(torch.arange(steps * total + tail, device=hidden.device), steps * total - 1)
        gain = n[..., c.noise_cep:].flatten(1).index_select(1, sub)[..., None]
        if self.optimized:
            # Frame-rate cepstrum projection (4x fewer MatMuls than subframe rate, mathematically identical).
            n_spec = (n[..., :c.noise_cep] * v.noise_lifter) @ self.noise_response
            n_spec = n_spec.index_select(1, torch.div(sub, steps, rounding_mode="floor"))
            amplitude, angle = n_spec.split(c.noise_fft * self.filter_pad // 2 + 1, dim=-1)
            magnitude = torch.exp((amplitude + gain).clamp(-14, 6))
            noise_real, noise_imaginary = magnitude * torch.cos(angle), magnitude * torch.sin(angle)
        else:
            shape = n[..., :c.noise_cep].index_select(1, torch.div(sub, steps, rounding_mode="floor")) * v.noise_lifter
            shape = torch.cat((shape[..., :1] + gain, shape[..., 1:]), dim=-1)
            noise_real, noise_imaginary = self._response(shape, self.noise_real, self.noise_imaginary)
        pulses = self._pulses(f0)
        if noise is None:
            noise = torch.randn_like(pulses)
        else:
            noise = noise.index_select(1, torch.arange(c.hop * total, device=hidden.device))
        filter_source = self._packed_filter if self.optimized else self._filter
        mixed = {}
        if c.aperiodicity:
            # The aperiodic stream is the noise played backwards over the utterance (``model.reversed_rows``), so one
            # noise input still gives the same audio as PyTorch.
            mixed = {"aperiodic": noise.flip(1), "gains": (self.pulse_gains.index_select(0, voice),
                                                           self.aperiodic_gains.index_select(0, voice))}
        harmonic_part = (self._filter_fir(pulses, harmonic_real, harmonic_imaginary, **mixed)
                         if (c.harmonic_fir_taps > 0 or c.is_spectral_fir)
                         else filter_source(pulses, harmonic_real, harmonic_imaginary, "synth", c.synth_fft, c.synth_hop, **mixed))
        return harmonic_part + filter_source(noise, noise_real, noise_imaginary, "noise", c.noise_fft, c.noise_hop)

    def forward(self, tokens, stress, voice, speed, pitch_shift, pitch_range, noise=None):
        m = self.model
        c = m.config
        token_mask = None if self.omit_mask else torch.ones_like(tokens, dtype=torch.bool)
        hidden = m.encoder(m.tokens(tokens) + m.stress(stress) + m.voices(voice)[:, None], token_mask)
        # Durations.
        output = m.duration(hidden, token_mask)
        frames = torch.round((torch.exp(output[..., 0].clamp(0, math.log1p(400))) - 1) / speed).long().clamp_min(1)
        if self.sp_pause_threshold != 0.5:
            thresh = torch.where(
                tokens == _SP_ID,
                output.new_full(tokens.shape, self._sp_logit_threshold),
                output.new_zeros(tokens.shape),
            )
            present = m.phone_tokens[tokens] | (output[..., 1] > thresh)
        else:
            present = m.phone_tokens[tokens] | (output[..., 1] > 0)
        durations = torch.where(present, frames, torch.zeros_like(frames))
        # Repeat token states by duration.
        ends = durations.cumsum(1)
        total = ends[0, -1]
        frame = torch.arange(total, device=tokens.device)[None]
        index = _FrameOwners.apply(ends, frame) if self.optimized else (ends[:, None, :] <= frame[:, :, None]).sum(-1)
        owned = durations.gather(1, index).clamp_min(1)
        offset = frame - (ends.gather(1, index) - durations.gather(1, index))
        relative = (offset.to(hidden.dtype) + 0.5) / owned
        features = torch.stack((relative, 1 - relative, torch.log1p(owned.to(hidden.dtype)) / 4), dim=-1)
        if m.bridge is not None:
            hidden = m.bridge(hidden)
        expanded = hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1]))
        expanded = expanded + m.frame_position(features) + m.frame_voices(voice)[:, None]
        frame_mask = None if self.omit_mask else torch.ones_like(frame, dtype=torch.bool)
        # Pitch, voicing, energy.
        prosody_hidden = m.prosody_stack(expanded, frame_mask)
        prosody = m.prosody_head(prosody_hidden)
        vowel = m.vowel_tokens[tokens].gather(1, index)
        voicing = torch.where(vowel, prosody[..., 1].clamp_min(2.0), prosody[..., 1])
        voiced = (voicing > 0).to(prosody.dtype)
        mean = (prosody[..., 0] * voiced).sum(1, keepdim=True) / voiced.sum(1, keepdim=True).clamp_min(1)
        pitch = mean + (prosody[..., 0] - mean) * pitch_range
        condition = torch.stack((pitch.clamp(-2.0, 1.5), voiced, prosody[..., 2].clamp(-4.5, 3.0)), dim=-1)
        acoustic = m.acoustic_stack(prosody_hidden + m.prosody_projection(condition), frame_mask)
        f0 = (c.pitch_reference_hz * torch.exp(pitch + pitch_shift)).clamp(c.f0_min, c.f0_max)
        return self._vocoder(acoustic, f0, total, noise, voice), durations


def example_inputs(length=24):
    tokens = torch.randint(5, len(SYMBOLS), (1, length))
    one = lambda value: torch.tensor([value], dtype=torch.float32)
    return tokens, torch.zeros_like(tokens), torch.tensor([0]), one(1.0), one(0.0), one(1.0)


def export(model, path, external_noise=False, opset=17, optimized=False, omit_mask=True, sp_pause_threshold=0.5):
    if optimized and opset < 16:
        raise ValueError("the optimized graph needs opset 16 or later (ScatterElements with a reduction)")
    if model.config.aperiodicity_bands:
        raise NotImplementedError("learned aperiodicity bands and glottal noise are not ported to the ONNX synthesis yet")
    if model.config.harmonic_mask_order >= 0:
        raise NotImplementedError("the glottal-phase harmonic mask is not ported to the ONNX synthesis yet")
    wrapper = Exportable(model, external_noise, optimized, omit_mask=omit_mask, sp_pause_threshold=sp_pause_threshold).eval()
    inputs = example_inputs()
    names = list(INPUTS)
    axes = {"tokens": {1: "tokens"}, "stress": {1: "tokens"}, "audio": {1: "samples"}, "durations": {1: "tokens"}}
    if external_noise:
        inputs = (*inputs, torch.randn(1, model.config.hop * model.config.max_frames))
        names.append("noise")
        axes["noise"] = {1: "noise_samples"}
    with torch.no_grad():
        torch.onnx.export(wrapper, inputs, str(path), input_names=names, output_names=list(OUTPUTS), dynamic_axes=axes,
                          opset_version=opset, do_constant_folding=True, dynamo=False)
    return path


def metadata(model, checkpoint):
    c = model.config
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    return {"sample_rate": c.sample_rate, "hop": c.hop, "voices": list(c.speakers), "symbols": list(SYMBOLS),
            "max_tokens": c.max_tokens, "max_frames": c.max_frames, "step": state.get("step"),
            "frontend": frontend_identity().get("phonemizer", "espeak"), "frontend_fingerprint": frontend_fingerprint(),
            "frontend_rules_fingerprint": frontend_rules_fingerprint(),
            "inputs": list(INPUTS), "outputs": list(OUTPUTS)}


def main():
    parser = argparse.ArgumentParser(description="Export a tiny-voca inference checkpoint to ONNX")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--external-noise", action="store_true", help="Take the noise signal as an input (for exact comparisons)")
    parser.add_argument("--optimized", action="store_true", help="Same audio, smaller and faster graph (see Exportable)")
    parser.add_argument("--keep-mask", action="store_true", help="Keep redundant all-true attention masks in single-utterance ONNX")
    parser.add_argument("--sp-pause-threshold", type=float, default=0.5, help="Word-space <sp> pause threshold baked into ONNX (default: 0.5)")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    match_frontend(args.checkpoint)
    model = load_model(args.checkpoint, "cpu")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export(model, args.output, args.external_noise, args.opset, args.optimized, omit_mask=not args.keep_mask,
           sp_pause_threshold=args.sp_pause_threshold)
    meta = metadata(model, args.checkpoint)
    if args.sp_pause_threshold != 0.5:
        meta["sp_pause_threshold"] = args.sp_pause_threshold
    args.output.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB) and {args.output.with_suffix('.json').name}")


if __name__ == "__main__":
    main()
