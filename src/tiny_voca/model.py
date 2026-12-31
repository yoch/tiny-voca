"""tiny-voca v2: feed-forward transformer with a pitch-driven source-filter head.

All weights start random. Tensor conventions: hidden [B,T,C], frame features
[B,T], waveform [B,S]. Acoustic frame i is centred on sample ``i * hop``.

    phoneme + stress + voice -> transformer encoder -> duration predictor
        -> repeat tokens by duration (supervised durations while training)
        -> frame stack A (prosody) -> pitch / voicing / energy
        -> frame stack B (acoustic) -> filter parameters
        -> harmonic pulse train (from pitch) and noise, each shaped by its
           time-varying filter in the STFT domain -> 24 kHz waveform

The waveform head has no neural upsampling network. The oscillator supplies the
periodicity that a tiny decoder cannot render reliably on its own; the network
only has to predict slowly varying spectral envelopes (complex cepstra), which
is what keeps the voice from sounding buzzy or unstable at this size.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F
from .config import Config, parse_block_spec
from .text import PHONE_IDS, SYMBOL_TO_ID, VOWELS


class UtteranceTooLong(ValueError):
    """The utterance needs more frames than ``max_frames``: split the input."""


def length_mask(lengths, size=None):
    size = int(lengths.max()) if size is None else size
    return torch.arange(size, device=lengths.device)[None, :] < lengths[:, None]


class RMSNorm(nn.Module):
    """ONNX-opset-17-friendly RMSNorm (no mean subtraction, single weight vector)."""

    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def make_norm(channels, norm_type="layernorm"):
    return RMSNorm(channels) if norm_type == "rmsnorm" else nn.LayerNorm(channels)


def rotary_table(size, width, device):
    inverse = 1.0 / (10000 ** (torch.arange(0, width, 2, device=device, dtype=torch.float32) / width))
    angle = torch.arange(size, device=device, dtype=torch.float32)[:, None] * inverse[None]
    return angle.cos(), angle.sin()


def rotate(x, table, layout="interleaved"):
    cos, sin = table[0].to(x.dtype), table[1].to(x.dtype)
    if layout == "half":
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class Attention(nn.Module):
    """Self-attention with rotary (relative) positions: no absolute position
    table, so utterances longer than those seen in training stay in range."""

    def __init__(self, channels, heads, dropout, rope_layout="interleaved"):
        super().__init__()
        self.heads, self.dropout, self.rope_layout = heads, dropout, rope_layout
        self.qkv = nn.Linear(channels, 3 * channels)
        self.out = nn.Linear(channels, channels)

    def forward(self, x, mask, table):
        b, t, c = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(rotate(q, table, self.rope_layout), rotate(k, table, self.rope_layout), v,
                                           attn_mask=None if mask is None else mask[:, None, None, :],
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(b, t, c))


class Block(nn.Module):
    def __init__(self, channels, heads, feedforward, kernel, dropout, norm_type="layernorm", rope_layout="interleaved"):
        super().__init__()
        self.norm1 = make_norm(channels, norm_type)
        self.attention = Attention(channels, heads, dropout, rope_layout)
        self.norm2 = make_norm(channels, norm_type)
        self.depthwise = nn.Conv1d(channels, channels, kernel, padding=kernel // 2, groups=channels)
        self.expand = nn.Linear(channels, feedforward)
        self.project = nn.Linear(feedforward, channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask, table):
        if mask is None:
            x = x + self.dropout(self.attention(self.norm1(x), None, table))
            y = self.depthwise(self.norm2(x).transpose(1, 2)).transpose(1, 2)
            return x + self.dropout(self.project(self.dropout(F.gelu(self.expand(y)))))
        keep = mask[..., None]
        x = (x + self.dropout(self.attention(self.norm1(x), mask, table))) * keep
        # Mask before the convolution so padded positions cannot leak back in.
        y = self.depthwise((self.norm2(x) * keep).transpose(1, 2)).transpose(1, 2)
        y = self.project(self.dropout(F.gelu(self.expand(y))))
        return (x + self.dropout(y)) * keep


class ConvNeXtBlock(nn.Module):
    """Dilated depthwise Conv1d + norm + pointwise FFN block (O(T), no attention)."""

    def __init__(self, channels, feedforward, kernel, dilation, dropout, norm_type="layernorm"):
        super().__init__()
        pad = (kernel - 1) * dilation // 2
        self.depthwise = nn.Conv1d(channels, channels, kernel, padding=pad, dilation=dilation, groups=channels)
        self.norm = make_norm(channels, norm_type)
        self.expand = nn.Linear(channels, feedforward)
        self.project = nn.Linear(feedforward, channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask, table=None):
        if mask is None:
            y = self.depthwise(x.transpose(1, 2)).transpose(1, 2)
            return x + self.dropout(self.project(self.dropout(F.gelu(self.expand(self.norm(y))))))
        keep = mask[..., None]
        # Mask before the depthwise convolution so padded frames cannot leak back in.
        y = self.depthwise((x * keep).transpose(1, 2)).transpose(1, 2)
        y = self.project(self.dropout(F.gelu(self.expand(self.norm(y)))))
        return (x + self.dropout(y)) * keep


class Stack(nn.Module):
    def __init__(self, channels, heads, feedforward, kernel, dropout, block_specs, norm_type="layernorm",
                 rope_layout="interleaved"):
        super().__init__()
        blocks = []
        self.has_attention = False
        for spec in block_specs:
            kind, dilation = parse_block_spec(spec)
            if kind == "attn":
                self.has_attention = True
                blocks.append(Block(channels, heads, feedforward, kernel, dropout, norm_type, rope_layout))
            else:
                blocks.append(ConvNeXtBlock(channels, feedforward, kernel, dilation, dropout, norm_type))
        self.blocks = nn.ModuleList(blocks)
        self.norm = make_norm(channels, norm_type)
        self.width = channels // heads

    def forward(self, x, mask):
        table = rotary_table(x.shape[1], self.width, x.device) if self.has_attention else None
        for block in self.blocks:
            x = block(x, mask, table)
        out = self.norm(x)
        return out if mask is None else out * mask[..., None]


class Predictor(nn.Module):
    def __init__(self, c, outputs):
        super().__init__()
        p = c.predictor_channels
        self.separable = c.duration_separable
        if self.separable:
            self.dw1 = nn.Conv1d(c.channels, c.channels, 5, padding=2, groups=c.channels)
            self.conv1 = nn.Conv1d(c.channels, p, 1)
            self.dw2 = nn.Conv1d(p, p, 5, padding=2, groups=p)
            self.conv2 = nn.Conv1d(p, p, 1)
        else:
            self.conv1 = nn.Conv1d(c.channels, p, 3, padding=1)
            self.conv2 = nn.Conv1d(p, p, 3, padding=1)
        self.norm1 = make_norm(p, c.norm_type)
        self.norm2 = make_norm(p, c.norm_type)
        self.drop = nn.Dropout(c.dropout)
        self.out = nn.Linear(p, outputs)

    def forward(self, x, mask):
        if mask is None:
            t = x.transpose(1, 2)
            t = self.conv1(self.dw1(t) if self.separable else t).transpose(1, 2)
            x = self.drop(self.norm1(F.gelu(t)))
            t = x.transpose(1, 2)
            t = self.conv2(self.dw2(t) if self.separable else t).transpose(1, 2)
            return self.out(self.drop(self.norm2(F.gelu(t))))
        t = (x * mask[..., None]).transpose(1, 2)
        t = self.conv1(self.dw1(t) if self.separable else t).transpose(1, 2)
        x = self.drop(self.norm1(F.gelu(t))) * mask[..., None]
        t = x.transpose(1, 2)
        t = self.conv2(self.dw2(t) if self.separable else t).transpose(1, 2)
        x = self.drop(self.norm2(F.gelu(t)))
        return self.out(x) * mask[..., None]


def pulse_train(f0, sample_rate, hop, limit=0.47, phase=None, return_phase=False):
    """Band-limited pulse train [B, T*hop] with unit power for f0 [B, T] in Hz.

    Frame values sit at samples i*hop and are interpolated in the log domain.
    The sum of all harmonics below ``limit * sample_rate`` has the closed form
    sin((K+1/2)x) / (2 sin(x/2)) - 1/2; the top harmonic fades in and out so the
    signal stays continuous while the pitch glides. Float64 keeps the phase exact.
    With ``return_phase`` also returns the phase theta [B, T*hop] in [0, 2 pi), 0 at each pulse.
    """
    frames = f0.shape[1]
    knots = torch.log(f0.double().clamp_min(1.0))
    knots = torch.cat((knots, knots[:, -1:]), dim=1)
    position = torch.arange(frames * hop, device=f0.device, dtype=torch.float64) / hop
    low = position.floor().long()
    weight = position - low
    frequency = torch.exp(knots[:, low] * (1 - weight) + knots[:, low + 1] * weight)
    theta = 2 * math.pi * torch.cumsum(frequency / sample_rate, dim=1)
    if phase is not None:
        theta = theta + phase.double()[:, None]
    theta = torch.remainder(theta, 2 * math.pi)
    harmonics = (limit * sample_rate / frequency).clamp_min(1.0)
    whole = torch.floor(harmonics)
    denominator = 2 * torch.sin(theta / 2)
    tiny = denominator.abs() < 1e-7
    core = torch.where(tiny, whole, torch.sin((whole + 0.5) * theta) / torch.where(tiny, torch.ones_like(denominator), denominator) - 0.5)
    wave = core + (harmonics - whole) * torch.cos((whole + 1) * theta)
    wave = (wave * torch.sqrt(2.0 / harmonics)).float()
    return (wave, theta.float()) if return_phase else wave


def filtered(source, response, fft, hop, window, n_fft=None):
    """Time-varying filtering: response [B, frames, bins] multiplies the STFT.

    Each window of ``fft`` samples is zero-padded to ``n_fft`` points; with n_fft == fft the product is a
    circular convolution inside the window, with n_fft >= 2 * fft it is a linear one."""
    n_fft = n_fft or fft
    spectrum = torch.stft(source, n_fft, hop, win_length=fft, window=window, center=True, pad_mode="constant", return_complex=True)
    if spectrum.shape[-1] != response.shape[1]:
        raise ValueError("filter frames do not match the source")
    return torch.istft(spectrum * response.transpose(1, 2), n_fft, hop, win_length=fft, window=window, center=True, length=source.shape[-1])


def cepstrum_spectrum(causal, anticausal, fft):
    """Complex log-frequency response FFT(cepstrum) before exp()."""
    buffer = causal.new_zeros(*causal.shape[:-1], fft)
    buffer[..., :causal.shape[-1]] = causal
    if anticausal is not None:
        buffer[..., fft - anticausal.shape[-1]:] = anticausal.flip(-1)
    return torch.fft.rfft(buffer, dim=-1)


def cepstrum_response(causal, anticausal, fft):
    """Complex frequency response exp(FFT(cepstrum)). Causal coefficients give a
    minimum-phase filter; anticausal ones add a maximum-phase part (glottal pulse)."""
    spectrum = cepstrum_spectrum(causal, anticausal, fft)
    return torch.polar(torch.exp(spectrum.real.clamp(-14, 6)), spectrum.imag)


def aperiodicity_table(c):
    """Per speaker and harmonic-filter bin, the share of pulse power replaced by noise [S, bins]."""
    frequency = torch.linspace(0, c.sample_rate / 2, c.synth_fft * c.filter_pad // 2 + 1)
    return torch.stack([share * ((frequency - (cutoff - 500)) / 500).clamp(0, 1) for cutoff, share in c.aperiodicity])


def band_weights(c):
    """[bands, bins] linear interpolation in frequency between the aperiodicity band centers, flat beyond the ends."""
    centers = torch.tensor(c.aperiodicity_bands, dtype=torch.float64)
    frequency = torch.linspace(0, c.sample_rate / 2, c.synth_fft * c.filter_pad // 2 + 1, dtype=torch.float64)
    weights = torch.zeros(len(centers), len(frequency), dtype=torch.float64)
    upper = torch.searchsorted(centers, frequency).clamp(1, len(centers) - 1) if len(centers) > 1 else None
    if upper is None:
        return weights.add_(1).float()
    lower = upper - 1
    t = ((frequency - centers[lower]) / (centers[upper] - centers[lower])).clamp(0, 1)
    columns = torch.arange(len(frequency))
    weights[lower, columns] += 1 - t
    weights[upper, columns] += t
    return weights.float()


def reversed_rows(noise, lengths):
    """Each row's noise played backwards over its own length: a second stream,
    independent sample by sample, that needs no extra random draw."""
    position = torch.arange(noise.shape[1], device=noise.device)[None]
    return noise.gather(1, (lengths[:, None] - 1 - position).clamp_min(0))


def fir_taper(taps):
    """Smooth raised-cosine taper on the outer taps of a dynamic FIR filter."""
    taper = torch.ones(taps, dtype=torch.float32)
    edge = min(16, taps // 8)
    if edge > 0:
        ramp = 0.5 * (1.0 - torch.cos(math.pi * (torch.arange(edge, dtype=torch.float32) + 0.5) / edge))
        taper[:edge] = ramp
        taper[-edge:] = ramp.flip(0)
    return taper


def complementary_fir_taper(design_fft):
    """Complementary raised-cosine taper on n = -3D/4..+3D/4 (length 3D/2 + 1) satisfying
    sum_j w[n + j*D] == 1, so multiplying the periodic iRFFT_D by w preserves the exact
    complex response at all D design frequencies."""
    anti = 3 * design_fft // 4
    qtr = design_fft // 4
    half = design_fft // 2
    n = torch.arange(-anti, anti + 1, dtype=torch.float64)
    abs_n = n.abs()
    taper = torch.where(abs_n <= qtr, torch.ones_like(n),
                        0.5 + 0.5 * torch.cos(math.pi * (abs_n - qtr) / half))
    wrap_idx = torch.remainder(torch.arange(-anti, anti + 1, dtype=torch.long), design_fft)
    return taper.float(), wrap_idx, anti


def response_to_conv_matrix(design_fft, conv_fft):
    """Precomposed linear map [D, 2 * (conv_fft // 2 + 1)] from real-packed design-grid response
    [Re(0..D/2), Im(1..D/2-1)] to convolution-grid [Re(0..N/2), Im(0..N/2)] via iRFFT_D -> wrap*taper -> RFFT_N."""
    bins = design_fft // 2 + 1
    anti = 3 * design_fft // 4
    qtr = design_fft // 4
    half = design_fft // 2
    n = torch.arange(-anti, anti + 1, dtype=torch.float64)
    abs_n = n.abs()
    taper = torch.where(abs_n <= qtr, torch.ones_like(n),
                        0.5 + 0.5 * torch.cos(math.pi * (abs_n - qtr) / half))
    wrap_idx = torch.remainder(torch.arange(-anti, anti + 1, dtype=torch.long), design_fft)
    eye = torch.eye(design_fft, dtype=torch.float64)
    re = eye[:, :bins]
    im = torch.zeros(design_fft, bins, dtype=torch.float64)
    im[:, 1:bins - 1] = eye[:, bins:]
    q = torch.fft.irfft(torch.complex(re, im), n=design_fft, dim=-1)
    h = q.index_select(-1, wrap_idx) * taper
    spec = torch.fft.rfft(h, n=conv_fft, dim=-1)
    return torch.cat((spec.real, spec.imag), dim=-1).float().contiguous()


def cepstral_phase_bases(order, design_fft):
    """[order, D/2 + 1] cosine/sine bases for V2-E (cepstral magnitude + independent phase)."""
    q = torch.arange(1, order + 1, dtype=torch.float64)[:, None]
    k = torch.arange(design_fft // 2 + 1, dtype=torch.float64)[None, :]
    ang = 2.0 * math.pi * q * k / design_fft
    l_q = 1.0 / (1.0 + q / 4.0)
    r_q = 1.0 / (1.0 + q / 16.0)
    cos_b = (l_q * torch.cos(ang)).float()
    sin_min_b = (-l_q * torch.sin(ang)).float()
    sin_free_b = (r_q * torch.sin(ang)).float()
    sin_min_b[:, 0] = 0.0
    sin_min_b[:, -1] = 0.0
    sin_free_b[:, 0] = 0.0
    sin_free_b[:, -1] = 0.0
    return cos_b.contiguous(), sin_min_b.contiguous(), sin_free_b.contiguous()


def vocos_band_mask(lo, hi):
    """Band mask on bins [lo..hi] inclusive: 1 on interior, two-bin raised-cosine transition on each edge."""
    k = hi - lo + 1
    mask = torch.ones(k, dtype=torch.float64)
    ramp = 0.5 * (1.0 - torch.cos(math.pi * (torch.arange(2, dtype=torch.float64) + 1.0) / 3.0))
    mask[:2] = ramp
    mask[-2:] = ramp.flip(0)
    return mask.float().contiguous()


def hermitian_rms_weights(design_fft):
    """Parseval bin weights summing to 1 over an rfft grid of size D."""
    w = torch.full((design_fft // 2 + 1,), 2.0 / design_fft, dtype=torch.float64)
    w[0] = 1.0 / design_fft
    w[-1] = 1.0 / design_fft
    return w.float().contiguous()


class SourceFilter(nn.Module):
    """Harmonic-plus-noise synthesis controlled per frame by two linear heads."""

    def __init__(self, c):
        super().__init__()
        self.config = c
        fc = c.effective_frame_channels
        self.harmonic_steps, self.noise_steps = c.hop // c.synth_hop, c.hop // c.noise_hop
        if c.harmonic_fir_taps > 0:
            self.harmonic = nn.Linear(fc, c.harmonic_fir_taps)
            nn.init.zeros_(self.harmonic.weight)
            nn.init.zeros_(self.harmonic.bias)
            taper = fir_taper(c.harmonic_fir_taps)
            # Compensate for edge taper so fresh init matches cepstral exp(-1.5 * lifter[0]=2) = exp(-3) for any anti-causal index.
            self.harmonic.bias.data[c.harmonic_fir_anti] = math.exp(-3.0) / float(taper[c.harmonic_fir_anti])
            self.register_buffer("fir_taper", taper, persistent=False)
            self.register_buffer("fir_window", torch.hann_window(2 * c.synth_hop, periodic=True), persistent=False)
        elif c.harmonic_mode in ("cepstral_phase", "cepstral_phase_subband"):
            order = c.cep_causal - 1
            extra = 0
            if c.harmonic_mode == "cepstral_phase_subband":
                lo, hi = c.vocos_band
                band_k = hi - lo + 1
                extra = 2 * self.harmonic_steps * band_k
                self.register_buffer("v2_band_mask", vocos_band_mask(lo, hi), persistent=False)
            # Isolate RNG consumption of zero-initialized harmonic head so head-to-head runs
            # with different head widths start with identical mel_head and critic weights.
            with torch.random.fork_rng(devices=[]):
                self.harmonic = nn.Linear(fc, 2 * order + 1 + self.harmonic_steps + extra)
            nn.init.zeros_(self.harmonic.weight)
            nn.init.zeros_(self.harmonic.bias)
            cos_b, sin_min_b, sin_free_b = cepstral_phase_bases(order, c.synth_fft)
            self.register_buffer("v2_cos_basis", cos_b, persistent=False)
            self.register_buffer("v2_sin_min_basis", sin_min_b, persistent=False)
            self.register_buffer("v2_sin_free_basis", sin_free_b, persistent=False)
            self.register_buffer("v2_herm_weights", hermitian_rms_weights(c.synth_fft), persistent=False)
            taper, wrap_idx, _ = complementary_fir_taper(c.synth_fft)
            self.register_buffer("v2_fir_taper", taper, persistent=False)
            self.register_buffer("v2_fir_wrap_idx", wrap_idx, persistent=False)
            self.register_buffer("fir_window", torch.hann_window(2 * c.synth_hop, periodic=True), persistent=False)
        elif c.harmonic_mode == "pulse_vocos":
            bins = c.synth_fft // 2 + 1
            lo, hi = c.vocos_band
            band_k = hi - lo + 1
            out_dim = bins + (bins - 2) + 1 + self.harmonic_steps + 2 * self.harmonic_steps * band_k
            with torch.random.fork_rng(devices=[]):
                self.harmonic = nn.Linear(fc, out_dim)
            nn.init.zeros_(self.harmonic.weight)
            nn.init.zeros_(self.harmonic.bias)
            self.register_buffer("v2_band_mask", vocos_band_mask(lo, hi), persistent=False)
            self.register_buffer("v2_herm_weights", hermitian_rms_weights(c.synth_fft), persistent=False)
            taper, wrap_idx, _ = complementary_fir_taper(c.synth_fft)
            self.register_buffer("v2_fir_taper", taper, persistent=False)
            self.register_buffer("v2_fir_wrap_idx", wrap_idx, persistent=False)
            self.register_buffer("fir_window", torch.hann_window(2 * c.synth_hop, periodic=True), persistent=False)
        else:
            self.harmonic = nn.Linear(fc, c.cep_causal + c.cep_anti + self.harmonic_steps)
            nn.init.zeros_(self.harmonic.weight)
            nn.init.zeros_(self.harmonic.bias)
            self.harmonic.bias.data[0] = -1.5
        self.noise = nn.Linear(fc, c.noise_cep + self.noise_steps)
        nn.init.zeros_(self.noise.weight)
        nn.init.zeros_(self.noise.bias)
        self.noise.bias.data[0] = -2.5

        def lifter(size, first):
            scale = 1.0 / (1.0 + torch.arange(first, first + size, dtype=torch.float32) / 4)
            if first == 0:
                scale[0] = 2.0      # coefficient 0 is the log gain and needs range
            return scale
        self.register_buffer("causal_lifter", lifter(c.cep_causal, 0), persistent=False)
        self.register_buffer("anti_lifter", lifter(c.cep_anti, 1), persistent=False)
        self.register_buffer("noise_lifter", lifter(c.noise_cep, 0), persistent=False)
        self.register_buffer("synth_window", torch.hann_window(c.synth_fft), persistent=False)
        self.register_buffer("noise_window", torch.hann_window(c.noise_fft), persistent=False)
        if c.aperiodicity:
            self.register_buffer("aperiodicity", aperiodicity_table(c), persistent=False)
        if c.aperiodicity_bands:
            bands = len(c.aperiodicity_bands)
            self.aperiodic = nn.Linear(fc, bands + int(c.glottal_noise))
            nn.init.zeros_(self.aperiodic.weight)
            nn.init.zeros_(self.aperiodic.bias)
            self.register_buffer("band_weights", band_weights(c), persistent=False)
        if c.harmonic_mask_order >= 0:
            step = c.sample_rate / c.mask_fft
            bins = [b for b in range(c.mask_fft // 2 + 1) if c.mask_band[0] <= b * step <= c.mask_band[1]]
            self.register_buffer("mask_bins", torch.tensor(bins), persistent=False)
            self.register_buffer("mask_orders", torch.arange(-c.harmonic_mask_order, c.harmonic_mask_order + 1,
                                                             dtype=torch.float32), persistent=False)
            self.register_buffer("mask_window", torch.hann_window(c.mask_fft), persistent=False)
            self.mask = nn.Linear(fc, 2 * len(bins) * (2 * c.harmonic_mask_order + 1))
            nn.init.zeros_(self.mask.weight)
            nn.init.zeros_(self.mask.bias)

    @staticmethod
    def _take(values, index):
        return values.gather(1, index[..., None].expand(-1, -1, values.shape[-1]))

    def _subframes(self, frames, lengths, steps):
        """Sub-frame j uses frame j // steps; indices past an utterance's end
        repeat its last sub-frame so padding never changes real audio. Two extra
        sub-frames cover the half window of zeros appended to the source."""
        sub = torch.arange(steps * frames + 3, device=lengths.device)[None].expand(len(lengths), -1)
        return torch.minimum(sub, (steps * lengths - 1).clamp_min(0)[:, None])

    def _shape(self, source, response, fft, hop, window):
        # Half a window of trailing zeros: the frames around an utterance's end are
        # then the same whether it stands alone or is padded inside a batch.
        return filtered(F.pad(source, (0, fft // 2)), response, fft, hop, window,
                        fft * self.config.filter_pad)[:, :source.shape[-1]]

    def _shape_mixed(self, pulses, aperiodic, pulse_gain, noise_gain, response, fft, hop, window):
        """Linearity of iSTFT: fuse pulse and aperiodic branches in STFT domain before one iSTFT."""
        n_fft = fft * self.config.filter_pad
        p_pad = F.pad(pulses, (0, fft // 2))
        a_pad = F.pad(aperiodic, (0, fft // 2))
        sp = torch.stft(p_pad, n_fft, hop, win_length=fft, window=window, center=True, pad_mode="constant", return_complex=True)
        sa = torch.stft(a_pad, n_fft, hop, win_length=fft, window=window, center=True, pad_mode="constant", return_complex=True)
        mixed = (sp * pulse_gain.transpose(1, 2) + sa * noise_gain.transpose(1, 2)) * response.transpose(1, 2)
        return torch.istft(mixed, n_fft, hop, win_length=fft, window=window, center=True, length=p_pad.shape[-1])[:, :pulses.shape[-1]]

    def _glottal_mask(self, harmonic, hidden, theta, lengths):
        """harmonic + iSTFT((M - 1) STFT(harmonic)); M is held over each model frame's STFT frames, theta is read at
        the frame centres (clamped to the utterance) so batch padding never changes real audio."""
        c = self.config
        fft, hop = c.mask_fft, c.mask_fft // 4
        steps, frames, samples = c.hop // hop, hidden.shape[1], harmonic.shape[-1]
        spec = torch.stft(F.pad(harmonic, (0, fft // 2)), fft, hop, win_length=fft, window=self.mask_window,
                          center=True, pad_mode="constant", return_complex=True)
        count = spec.shape[-1]                      # steps * frames + 3, as _subframes
        sub = self._subframes(frames, lengths, steps)
        coef = self._take(self.mask(hidden), sub // steps)
        coef = coef.view(*coef.shape[:2], len(self.mask_orders), len(self.mask_bins), 2)
        centre = torch.arange(count, device=theta.device)[None] * hop
        centre = torch.minimum(centre, (lengths * c.hop - 1).clamp_min(0)[:, None])
        basis = torch.polar(torch.ones_like(centre, dtype=theta.dtype)[..., None],
                            theta.gather(1, centre)[..., None] * self.mask_orders)      # [B, N, orders]
        log_mask = (torch.complex(coef[..., 0], coef[..., 1]) * basis[..., None]).sum(2)  # [B, N, bins]
        half = math.log(2.0)
        excess = torch.polar(torch.exp(half * torch.tanh(log_mask.real / half)),
                             (math.pi / 2) * torch.tanh(log_mask.imag / (math.pi / 2))) - 1
        self.last_mask_excess = excess.detach()     # |M - 1| of the last call, for monitoring only
        full = torch.zeros_like(spec)
        full[:, self.mask_bins] = excess.transpose(1, 2)
        correction = torch.istft(spec * full, fft, hop, win_length=fft, window=self.mask_window, center=True,
                                 length=samples + fft // 2)[:, :samples]
        return harmonic + correction

    def _shape_fir(self, pulses, h_spec_sub, aperiodic=None, pulse_gain=None, noise_gain=None):
        """Exact linear-convolution overlap-add of pulses with dynamic mixed-phase FIR spectra."""
        c = self.config
        n_fft, sub_hop, win = c.synth_fft * c.filter_pad, c.synth_hop, 2 * c.synth_hop
        p_pad = F.pad(pulses, (sub_hop, sub_hop))
        sp = torch.fft.rfft(p_pad.unfold(1, win, sub_hop) * self.fir_window, n=n_fft, dim=-1)
        if aperiodic is not None:
            a_pad = F.pad(aperiodic, (sub_hop, sub_hop))
            sa = torch.fft.rfft(a_pad.unfold(1, win, sub_hop) * self.fir_window, n=n_fft, dim=-1)
            sp = sp * pulse_gain + sa * noise_gain
        y_frames = torch.fft.irfft(sp * h_spec_sub, n=n_fft, dim=-1)
        out_len = sub_hop * (y_frames.shape[1] - 1) + n_fft
        buf = F.fold(y_frames.transpose(1, 2), output_size=(1, out_len), kernel_size=(1, n_fft), stride=(1, sub_hop))[:, 0, 0]
        crop = sub_hop + c.harmonic_fir_anti
        return buf[:, crop:crop + pulses.shape[-1]]

    def _shape_spectral_fir(self, pulses, h_spec_sub):
        """Exact linear-convolution OLA for V2-E / V2-F: 128-pt Hann blocks x 385-pt FIR in 512-pt FFT."""
        c = self.config
        n_fft, sub_hop, win = c.effective_harmonic_conv_fft, c.synth_hop, 2 * c.synth_hop
        anti = 3 * c.synth_fft // 4
        p_pad = F.pad(pulses, (sub_hop, sub_hop))
        sp = torch.fft.rfft(p_pad.unfold(1, win, sub_hop) * self.fir_window, n=n_fft, dim=-1)
        y_frames = torch.fft.irfft(sp * h_spec_sub, n=n_fft, dim=-1)
        out_len = sub_hop * (y_frames.shape[1] - 1) + n_fft
        buf = F.fold(y_frames.transpose(1, 2), output_size=(1, out_len), kernel_size=(1, n_fft), stride=(1, sub_hop))[:, 0, 0]
        crop = sub_hop + anti
        return buf[:, crop:crop + pulses.shape[-1]]

    def _spectral_fir_response(self, h, lengths):
        """Decode V2-E (cepstral_phase) or V2-F (pulse_vocos) head outputs to convolution-grid spectra."""
        c = self.config
        bsz, frames = h.shape[0], h.shape[1]
        steps = self.harmonic_steps
        last = (lengths - 1).clamp_min(0)[:, None]
        sub = torch.minimum(
            torch.arange(steps * frames + 1, device=lengths.device)[None].expand(bsz, -1),
            (steps * lengths - 1).clamp_min(0)[:, None],
        )
        here = sub // steps
        following = torch.minimum(here + 1, last)
        alpha = ((sub % steps).to(h.dtype) / steps)[..., None]

        def interp(x):
            return (1.0 - alpha) * self._take(x, here) + alpha * self._take(x, following)

        if c.harmonic_mode in ("cepstral_phase", "cepstral_phase_subband"):
            order = c.cep_causal - 1
            b_end = 2 * order + 1 + steps
            c_coef = h[..., :order]
            d_coef = h[..., order:2 * order]
            a_frame = h[..., 2 * order:2 * order + 1]
            b_sub = h[..., 2 * order + 1:b_end].flatten(1).gather(1, sub)
            m_s = interp(c_coef @ self.v2_cos_basis)
            phi_min = interp(c_coef @ self.v2_sin_min_basis)
            phi_free = interp(d_coef @ self.v2_sin_free_basis)
            if c.harmonic_mode == "cepstral_phase_subband":
                lo, hi = c.vocos_band
                band_k = hi - lo + 1
                u_end = b_end + steps * band_k
                u_sub = self._take(h[..., b_end:u_end].reshape(bsz, frames * steps, band_k), sub)
                v_sub = self._take(h[..., u_end:].reshape(bsz, frames * steps, band_k), sub)
                delta_m = (math.log(2.0) * self.v2_band_mask) * torch.tanh(u_sub)
                delta_p = (0.5 * self.v2_band_mask) * torch.tanh(v_sub)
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
            b_sub = h[..., p_end + 1:b_end].flatten(1).gather(1, sub)
            u_sub = self._take(h[..., b_end:u_end].reshape(bsz, frames * steps, band_k), sub)
            v_sub = self._take(h[..., u_end:].reshape(bsz, frames * steps, band_k), sub)
            m_s = interp(m_base)
            p_s = interp(p_base)
            a_s = interp(a_frame).squeeze(-1)
            delta_m = (math.log(2.0) * self.v2_band_mask) * torch.tanh(u_sub)
            delta_p = (0.5 * self.v2_band_mask) * torch.tanh(v_sub)
            m_s = torch.cat((m_s[..., :lo], m_s[..., lo:hi + 1] + delta_m, m_s[..., hi + 1:]), dim=-1)
            phi_in = math.pi * torch.tanh(torch.cat((p_s[..., :lo - 1], p_s[..., lo - 1:hi] + delta_p, p_s[..., hi:]), dim=-1))
            edge0 = phi_in.new_zeros(*phi_in.shape[:-1], 1)
            phi_s = torch.cat((edge0, phi_in, edge0), dim=-1)

        raw_mag = torch.exp(m_s.clamp(-10.0, 6.0))
        rms = torch.sqrt((raw_mag.square() * self.v2_herm_weights).sum(dim=-1, keepdim=True).clamp_min(1e-12))
        unit_mag = raw_mag / rms
        g_s = (-3.0 + 2.0 * a_s + b_sub).clamp(-16.0, 2.0)
        h_design = torch.polar(torch.exp(g_s)[..., None] * unit_mag, phi_s)
        q_s = torch.fft.irfft(h_design, n=c.synth_fft, dim=-1)
        fir_s = q_s.index_select(-1, self.v2_fir_wrap_idx) * self.v2_fir_taper
        return torch.fft.rfft(fir_s, n=c.effective_harmonic_conv_fft, dim=-1)

    def forward(self, hidden, f0, lengths, noise=None, phase=None, speakers=None):
        c = self.config
        frames = hidden.shape[1]
        samples = frames * c.hop
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            hidden = hidden.float()
            audible = length_mask(lengths * c.hop, samples)
            last = (lengths - 1).clamp_min(0)[:, None]
            # Harmonic branch: compute spectrum at frame rate T (2x fewer FFTs), then interpolate across subframes.
            h = self.harmonic(hidden)
            if c.harmonic_fir_taps > 0:
                sub = torch.minimum(
                    torch.arange(self.harmonic_steps * frames + 1, device=lengths.device)[None].expand(len(lengths), -1),
                    (self.harmonic_steps * lengths - 1).clamp_min(0)[:, None],
                )
                here, following = sub // self.harmonic_steps, torch.minimum((sub + 1) // self.harmonic_steps, last)
                h_spec = torch.fft.rfft(h * self.fir_taper, n=c.synth_fft * c.filter_pad, dim=-1)
                harmonic_response = 0.5 * (self._take(h_spec, here) + self._take(h_spec, following))
            elif c.is_spectral_fir:
                harmonic_response = self._spectral_fir_response(h, lengths)
            else:
                split = c.cep_causal + c.cep_anti
                sub = self._subframes(frames, lengths, self.harmonic_steps)
                here, following = sub // self.harmonic_steps, torch.minimum((sub + 1) // self.harmonic_steps, last)
                h_spec = cepstrum_spectrum(h[..., :c.cep_causal] * self.causal_lifter,
                                           h[..., c.cep_causal:split] * self.anti_lifter,
                                           c.synth_fft * c.filter_pad)
                h_spec_sub = 0.5 * (self._take(h_spec, here) + self._take(h_spec, following))
                h_gain = h[..., split:].flatten(1).gather(1, sub)[..., None]
                harmonic_response = torch.polar(torch.exp((h_spec_sub.real + h_gain).clamp(-14, 6)), h_spec_sub.imag)
            # Noise branch: compute cepstrum rfft at frame rate T (4x fewer FFTs), then add per-subframe gain.
            n = self.noise(hidden)
            sub = self._subframes(frames, lengths, self.noise_steps)
            n_spec = cepstrum_spectrum(n[..., :c.noise_cep] * self.noise_lifter, None, c.noise_fft * c.filter_pad)
            n_spec_sub = self._take(n_spec, sub // self.noise_steps)
            n_gain = n[..., c.noise_cep:].flatten(1).gather(1, sub)[..., None]
            noise_response = torch.polar(torch.exp((n_spec_sub.real + n_gain).clamp(-14, 6)), n_spec_sub.imag)
            # Hold the last real pitch value through padding: the pitch glide inside an
            # utterance's final frame must not depend on what the batch was padded with.
            f0 = f0.float().gather(1, torch.minimum(torch.arange(frames, device=f0.device)[None], last))
            pulses, theta = pulse_train(f0, c.sample_rate, c.hop, c.harmonic_limit, phase, return_phase=True)
            pulses = pulses * audible
            if noise is None:
                noise = torch.randn(hidden.shape[0], samples, device=hidden.device)
            noise = noise * audible
            if c.aperiodicity:
                if speakers is None:
                    raise ValueError("this vocoder has per-speaker aperiodicity: pass speakers")
                share = self.aperiodicity[speakers][:, None, :]
                pulse_gain, noise_gain = (1 - share).sqrt(), share.sqrt()
                aperiodic = reversed_rows(noise, lengths * c.hop) * audible
                if c.harmonic_fir_taps > 0:
                    harmonic = self._shape_fir(pulses, harmonic_response, aperiodic, pulse_gain, noise_gain)
                else:
                    if c.aperiodicity_bands:
                        bands = len(c.aperiodicity_bands)
                        a = self.aperiodic(hidden)
                        # Same sub-frame interpolation as the harmonic envelope, then bands -> bins.
                        sub = self._subframes(frames, lengths, self.harmonic_steps)
                        here, following = sub // self.harmonic_steps, torch.minimum((sub + 1) // self.harmonic_steps, last)
                        logits = 0.5 * (self._take(a[..., :bands], here) + self._take(a[..., :bands], following))
                        # sqrt(table) * sqrt(factor): no sqrt of the learned product, whose gradient is infinite at share 0.
                        noise_gain = (noise_gain * ((2 * torch.sigmoid(logits)) @ self.band_weights).sqrt()).clamp(max=1.0)
                        pulse_gain = (1 - noise_gain.square()).clamp_min(1e-8).sqrt()
                        if c.glottal_noise:
                            # Hold the last real frame through padding (as for f0) before interpolating to samples.
                            held = a[..., bands].gather(1, torch.minimum(torch.arange(frames, device=a.device)[None], last))
                            depth = 0.9 * torch.tanh(F.interpolate(held[:, None], size=samples, mode="linear", align_corners=False)[:, 0])
                            aperiodic = aperiodic * (1 + depth * torch.cos(theta)).sqrt()
                    # Mixed excitation fused before a single iSTFT.
                    harmonic = self._shape_mixed(pulses, aperiodic, pulse_gain, noise_gain, harmonic_response,
                                                 c.synth_fft, c.synth_hop, self.synth_window)
            elif c.harmonic_fir_taps > 0:
                harmonic = self._shape_fir(pulses, harmonic_response)
            elif c.is_spectral_fir:
                harmonic = self._shape_spectral_fir(pulses, harmonic_response)
            else:
                harmonic = self._shape(pulses, harmonic_response, c.synth_fft, c.synth_hop, self.synth_window)
            if c.harmonic_mask_order >= 0:
                harmonic = self._glottal_mask(harmonic, hidden, theta, lengths)
            wave = harmonic + self._shape(noise, noise_response, c.noise_fft, c.noise_hop, self.noise_window)
            return wave * audible


class TinyVoca(nn.Module):
    def __init__(self, config=Config()):
        super().__init__()
        self.config = c = config
        fc = c.effective_frame_channels
        ff_fr = c.effective_frame_feedforward
        fh = c.effective_frame_heads
        self.tokens = nn.Embedding(c.vocab_size, c.channels, padding_idx=0)
        self.stress = nn.Embedding(3, c.channels)
        self.voices = nn.Embedding(len(c.speakers), c.channels)
        self.encoder = Stack(c.channels, c.heads, c.feedforward, c.kernel, c.dropout,
                             ("attn",) * c.encoder_layers, c.norm_type, c.rope_layout)
        # Outputs per token: log(1 + frames) and, for pause-capable tokens, a
        # "has frames at all" logit. A pause is absent more often than present, so
        # one regression would average both cases into a pause that is too short.
        self.duration = Predictor(c, 2)
        self.bridge = nn.Linear(c.channels, fc) if fc != c.channels else None
        self.frame_voices = nn.Embedding(len(c.speakers), fc)
        self.frame_position = nn.Linear(3, fc)
        self.prosody_stack = Stack(fc, fh, ff_fr, c.kernel, c.dropout,
                                   c.effective_prosody_blocks, c.norm_type, c.rope_layout)
        # Outputs: continuous log(F0/reference), voiced logit, normalized log RMS energy.
        self.prosody_head = nn.Linear(fc, 3)
        self.prosody_projection = nn.Linear(3, fc)
        self.acoustic_stack = Stack(fc, fh, ff_fr, c.kernel, c.dropout,
                                    c.effective_acoustic_blocks, c.norm_type, c.rope_layout)
        self.vocoder = SourceFilter(c)
        phones = torch.zeros(c.vocab_size, dtype=torch.bool)
        phones[sorted(PHONE_IDS)] = True
        self.register_buffer("phone_tokens", phones, persistent=False)
        vowels = torch.zeros(c.vocab_size, dtype=torch.bool)
        vowels[[SYMBOL_TO_ID[v] for v in VOWELS]] = True
        self.register_buffer("vowel_tokens", vowels, persistent=False)

    def encode(self, tokens, stress, lengths, speakers):
        if tokens.ndim != 2 or stress.shape != tokens.shape or lengths.shape != (tokens.shape[0],) or speakers.shape != lengths.shape:
            raise ValueError("expected tokens[B,N], stress[B,N], lengths[B], speakers[B]")
        if tokens.shape[1] > self.config.max_tokens or bool((lengths < 1).any()) or bool((lengths > tokens.shape[1]).any()):
            raise ValueError("invalid token length")
        mask = length_mask(lengths, tokens.shape[1])
        x = (self.tokens(tokens) + self.stress(stress) + self.voices(speakers)[:, None]) * mask[..., None]
        return self.encoder(x, mask), mask

    def expand(self, hidden, durations, token_mask, speakers):
        """Repeat token states by integer durations (zero is allowed for pause
        tokens) and add each frame's position inside its token."""
        if durations.shape != token_mask.shape or bool((durations < 0).any()) or bool((durations[~token_mask] != 0).any()):
            raise ValueError("invalid durations")
        lengths = durations.sum(1)
        if bool((lengths < 1).any()):
            raise ValueError("utterance has no frames")
        if bool((lengths > self.config.max_frames).any()):
            raise UtteranceTooLong("utterance exceeds max_frames; split the input")
        if self.bridge is not None:
            hidden = self.bridge(hidden) * token_mask[..., None]
        size = int(lengths.max())
        ends = durations.cumsum(1)
        frame = torch.arange(size, device=hidden.device)[None].expand(hidden.shape[0], size).contiguous()
        index = torch.searchsorted(ends, frame, right=True).clamp(max=durations.shape[1] - 1)
        owned = durations.gather(1, index).clamp_min(1)
        offset = frame - (ends.gather(1, index) - durations.gather(1, index))
        relative = (offset.to(hidden.dtype) + 0.5) / owned
        features = torch.stack((relative, 1 - relative, torch.log1p(owned.to(hidden.dtype)) / 4), dim=-1)
        mask = frame < lengths[:, None]
        expanded = hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1]))
        expanded = expanded + self.frame_position(features) + self.frame_voices(speakers)[:, None]
        return expanded * mask[..., None], mask, lengths

    def predict_prosody(self, frames, frame_mask):
        hidden = self.prosody_stack(frames, frame_mask)
        return hidden, self.prosody_head(hidden) * frame_mask[..., None]

    @staticmethod
    def hard_prosody(prediction):
        """What the decoder is conditioned on when it is not teacher-forced."""
        return torch.stack((prediction[..., 0].clamp(-2.0, 1.5), (prediction[..., 1] > 0).to(prediction.dtype),
                            prediction[..., 2].clamp(-4.5, 3.0)), dim=-1)

    def decode(self, prosody_hidden, condition, frame_mask):
        return self.acoustic_stack((prosody_hidden + self.prosody_projection(condition)) * frame_mask[..., None], frame_mask)

    def frequency(self, log_f0):
        c = self.config
        return (c.pitch_reference_hz * torch.exp(log_f0.float())).clamp(c.f0_min, c.f0_max)

    def effective_speed(self, speed, speakers):
        """Combine caller ``speed`` with per-speaker ``config.voice_speeds`` (clamped to [0.25, 4.0])."""
        if self.config.voice_speeds:
            vs = torch.tensor(self.config.voice_speeds, device=speakers.device, dtype=torch.float32)[speakers]
            return (float(speed) * vs).clamp(0.25, 4.0)[:, None]
        return float(speed)

    @staticmethod
    def pause_threshold_logit(threshold):
        """Convert a probability pause threshold in [0, 1] to its exact logit cutoff."""
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or not 0.0 <= threshold <= 1.0
        ):
            raise ValueError(f"pause threshold must be a finite number in [0, 1], got {threshold!r}")
        if threshold == 0.5:
            return 0.0
        if threshold == 1.0:
            return float("inf")
        if threshold == 0.0:
            return float("-inf")
        return math.log(threshold / (1.0 - threshold))

    def predict_durations(self, hidden, mask, tokens, speed=1.0, sp_pause_threshold=0.5):
        sp_logit = self.pause_threshold_logit(sp_pause_threshold)
        output = self.duration(hidden, mask).float()
        frames = torch.round(torch.expm1(output[..., 0].clamp(0, math.log1p(400))) / speed).long().clamp_min(1)
        # Every phoneme is audible for at least one frame. A pause-capable token
        # (edge, punctuation, word boundary) lasts its predicted length when the
        # presence logit says there is a pause, and vanishes otherwise.
        # sp (word boundary) can use a higher threshold to suppress unwanted brief hesitations.
        if sp_logit != 0.0:
            threshold = torch.where(tokens == SYMBOL_TO_ID["<sp>"], sp_logit, 0.0)
        else:
            threshold = 0.0
        present = self.phone_tokens[tokens] | (output[..., 1] > threshold)
        return torch.where(present, frames, torch.zeros_like(frames)) * mask

    @staticmethod
    def widen_pitch(prosody, frame_mask, pitch_range):
        """Scale the predicted pitch movement around each utterance's voiced mean.
        Regression predicts a flatter contour than the recordings; values above 1
        restore range (1.0 leaves the prediction untouched)."""
        if pitch_range == 1.0:
            return prosody
        voiced = ((prosody[..., 1] > 0) & frame_mask).to(prosody.dtype)
        mean = (prosody[..., 0] * voiced).sum(1, keepdim=True) / voiced.sum(1, keepdim=True).clamp_min(1)
        pitch = mean + (prosody[..., 0] - mean) * pitch_range
        return torch.cat((pitch[..., None], prosody[..., 1:]), dim=-1) * frame_mask[..., None]

    @staticmethod
    def pitch_wobble(shape, semitones, seed, device):
        """Small random pitch movement for the oscillator only (log-F0 units).
        Recorded pitch has cycle-to-cycle irregularity that a predicted contour
        lacks; two thirds of the wobble is slow drift, one third frame-level."""
        generator = torch.Generator().manual_seed(seed + 7919)
        fast = torch.randn(shape, generator=generator)
        slow = F.avg_pool1d(torch.randn(shape[0], 1, shape[1] + 16, generator=generator), 17, stride=1)[:, 0]
        slow = slow / slow.std().clamp_min(1e-6)
        return ((2 * slow + fast) / 5 ** 0.5 * semitones * math.log(2) / 12).to(device)

    @staticmethod
    def validate_synthesis_params(speed, pitch_shift, pitch_range):
        """Reject non-finite values, booleans, and out-of-range synthesis controls."""
        for name, val in (("speed", speed), ("pitch_shift", pitch_shift), ("pitch_range", pitch_range)):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"{name} must be a finite number, got {val!r}")
        if not 0.25 <= speed <= 4 or not 0 <= pitch_range <= 3:
            raise ValueError("speed must be between 0.25 and 4, pitch_shift finite and pitch_range between 0 and 3")

    @torch.inference_mode()
    def synthesize(self, tokens, stress, lengths, speakers, speed=1.0, pitch_shift=0.0, seed=0, pitch_range=1.0, pitch_jitter=0.0,
                   voiced_vowels=True, sp_pause_threshold=0.5):
        """Free-running synthesis: predicted durations, pitch, voicing and energy."""
        self.validate_synthesis_params(speed, pitch_shift, pitch_range)
        hidden, mask = self.encode(tokens, stress, lengths, speakers)
        eff_speed = self.effective_speed(speed, speakers)
        durations = self.predict_durations(hidden, mask, tokens, eff_speed, sp_pause_threshold=sp_pause_threshold)
        frames, frame_mask, frame_lengths = self.expand(hidden, durations, mask, speakers)
        prosody_hidden, prosody = self.predict_prosody(frames, frame_mask)
        if voiced_vowels:
            # The pitch tracker missed creaky vowels in the recordings, and the
            # voicing predictor learned to drop whole vowels (heard as a whispered
            # word). A vowel is voiced by definition, so its frames are kept voiced.
            ends = durations.cumsum(1)
            frame = torch.arange(frames.shape[1], device=tokens.device)[None].expand(len(lengths), -1).contiguous()
            owner = torch.searchsorted(ends, frame, right=True).clamp(max=tokens.shape[1] - 1)
            vowel = self.vowel_tokens[tokens].gather(1, owner) & frame_mask
            prosody = torch.cat((prosody[..., :1], torch.where(vowel, prosody[..., 1].clamp_min(2.0), prosody[..., 1])[..., None],
                                 prosody[..., 2:]), dim=-1)
        prosody = self.widen_pitch(prosody, frame_mask, pitch_range)
        acoustic = self.decode(prosody_hidden, self.hard_prosody(prosody), frame_mask)
        # One noise stream per row, drawn at the row's own length, so batching or
        # padding never changes a row's audio.
        noise = nn.utils.rnn.pad_sequence([torch.randn(int(n) * self.config.hop, generator=torch.Generator().manual_seed(seed + row))
                                           for row, n in enumerate(frame_lengths)], batch_first=True)
        pitch = prosody[..., 0] + pitch_shift
        if pitch_jitter > 0:
            pitch = pitch + self.pitch_wobble(pitch.shape, pitch_jitter, seed, pitch.device)
        wave = self.vocoder(acoustic, self.frequency(pitch), frame_lengths, noise=noise.to(hidden.device), speakers=speakers)
        return wave, frame_lengths * self.config.hop, {"durations": durations, "prosody": prosody, "frame_mask": frame_mask}
