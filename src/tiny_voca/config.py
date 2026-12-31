from dataclasses import asdict, dataclass
import hashlib
import json

CHECKPOINT_FORMAT = 4  # 2-3: byte tokens + learned aligner (rejected explicitly).
ANNOTATION_VERSION = 4  # 4 separates vocab compatibility from effective E01 phonetic rules.

# Config fields a run may branch (--init-from) across: they change only the waveform synthesis, or add vocoder
# parameters whose fresh initialisation is a stated prior (the aperiodicity bands' initial shares).
BRANCHABLE = frozenset({"filter_pad", "aperiodicity", "aperiodicity_bands", "glottal_noise",
                        "harmonic_mask_order", "mask_fft", "mask_band", "voice_speeds"})


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def parse_block_spec(spec):
    """Parse a stack block spec: 'attn', 'convnext', or 'convnext:<dilation>'."""
    if spec == "attn":
        return "attn", 1
    if spec == "convnext":
        return "convnext", 1
    if isinstance(spec, str) and spec.startswith("convnext:"):
        try:
            dilation = int(spec.split(":", 1)[1])
        except ValueError as exc:
            raise ValueError(f"invalid block spec: {spec!r}") from exc
        if dilation >= 1:
            return "convnext", dilation
    raise ValueError(f"invalid block spec: {spec!r} (expected 'attn', 'convnext', or 'convnext:<dilation>')")


@dataclass(frozen=True)
class Config:
    # Acoustic features (unchanged since feature schema 2; existing files are reused).
    sample_rate: int = 24000
    hop: int = 256
    n_fft: int = 1024
    n_mels: int = 80
    f0_min: float = 50.0
    f0_max: float = 600.0
    speakers: tuple[str, ...] = ("F1", "M1")
    # Optional per-speaker default inference speed multipliers (aligned with speakers; () = all 1.0).
    voice_speeds: tuple[float, ...] = ()
    # Phoneme tokens from tiny_voca.text.SYMBOLS (French front-end version 4).
    vocab_size: int = 54
    # Text encoder and frame-level transformer.
    channels: int = 192
    heads: int = 4
    feedforward: int = 640
    kernel: int = 7
    encoder_layers: int = 4
    prosody_layers: int = 2
    acoustic_layers: int = 5
    dropout: float = 0.1
    predictor_channels: int = 128
    # Optional asymmetric / ConvNeXt architecture overrides (0 / () / legacy defaults preserve old fingerprints).
    frame_channels: int = 0          # 0 -> same as channels
    frame_feedforward: int = 0       # 0 -> same as feedforward
    frame_heads: int = 0             # 0 -> same as heads
    prosody_blocks: tuple[str, ...] = ()   # () -> ("attn",) * prosody_layers
    acoustic_blocks: tuple[str, ...] = ()  # () -> ("attn",) * acoustic_layers
    duration_separable: bool = False       # True -> depthwise-separable k=5 Conv1d in Predictor
    norm_type: str = "layernorm"           # "layernorm" | "rmsnorm"
    rope_layout: str = "interleaved"       # "interleaved" | "half"
    # Source-filter waveform head: harmonic branch and noise branch STFT sizes,
    # causal/anticausal complex-cepstrum orders.
    synth_fft: int = 512
    synth_hop: int = 128
    noise_fft: int = 256
    noise_hop: int = 64
    cep_causal: int = 80
    cep_anti: int = 16
    noise_cep: int = 32
    harmonic_limit: float = 0.47
    # Zero-padding factor of the synthesis filters' FFT. 1 (legacy) multiplies an unpadded STFT by the response,
    # i.e. circular convolution inside each window, which folds the filter's ringing back into the frame.
    # 2 gives linear convolution (the response's ringing fits in the padding).
    filter_pad: int = 1
    # Trained-in mixed excitation, one (cutoff_hz, share) pair per speaker, or () for none (legacy): above the cutoff
    # (500 Hz linear ramp), ``share`` of the pulse power is replaced by noise under the same harmonic envelope.
    # A magnitude-only spectral loss prefers deterministic pulses to noise, so voices whose recordings are breathy
    # get a strictly periodic, buzzy upper band unless the aperiodicity is imposed (DanielSuncost/tiny-voca-fr).
    aperiodicity: tuple = ()
    # Learned modulation of the aperiodicity table: band centers in Hz (increasing), or () for none. A linear head
    # (zero init) predicts per frame and band a factor 2 * sigmoid(.) in (0, 2), interpolated linearly in frequency
    # between centers (flat beyond the ends), that scales the speaker's fixed share (capped at 1). It starts at exactly
    # the fixed table; a speaker with share 0 stays periodic.
    aperiodicity_bands: tuple = ()
    # With aperiodicity_bands: the aperiodic noise is amplitude-modulated by sqrt(1 + d cos(theta)) where theta is
    # the pulse phase and d in (-0.9, 0.9) is predicted per frame, so breath noise can cluster around glottal closure.
    glottal_noise: bool = False
    # Glottal-phase mask on the harmonic output (P6, "O3"): order K >= 0 enables it, -1 (legacy) leaves it out. A linear
    # head (zero init) predicts per frame and per bin of a mask_fft / mask_fft/4 STFT inside mask_band (Hz) the complex
    # d_k, k = -K..K, of log M(theta) = sum_k d_k e^{ik theta}, theta being the pulse phase at each STFT frame centre.
    # Bounded smoothly to |M| in (1/2, 2) and |angle M| < pi/2, applied as harmonic + iSTFT((M - 1) STFT(harmonic)),
    # so the vocoder is exactly unchanged at initialization.
    harmonic_mask_order: int = -1
    mask_fft: int = 128
    mask_band: tuple = (800.0, 4000.0)
    # V2-D dynamic mixed-phase linear-convolution FIR harmonic filter (0 = legacy cepstral harmonic branch).
    # When > 0 (e.g. 257 taps, 96 anticausal = -4.0..+6.67 ms at 24 kHz), replaces the harmonic cepstrum with
    # directly predicted real FIR taps linearly convolved with pulse_train via 50%-overlap Hann blocks.
    harmonic_fir_taps: int = 0
    harmonic_fir_anti: int = 96
    # V2-E / V2-F spectral-domain linear-convolution harmonic modes ("cepstral" = legacy default):
    # - "cepstral_phase": cepstral magnitude + independent learned mixed phase on D=synth_fft grid, exact 385/512 OLA.
    # - "pulse_vocos": direct log-magnitude + phase + 2.67 ms subframe residuals on vocos_band, exact 385/512 OLA.
    harmonic_mode: str = "cepstral"
    harmonic_conv_fft: int = 0
    vocos_band: tuple[int, int] = (8, 42)
    max_tokens: int = 512
    max_frames: int = 3000
    mel_mean: float = -5.0
    mel_scale: float = 5.0
    energy_mean: float = -4.0
    energy_scale: float = 2.0
    pitch_reference_hz: float = 200.0

    @property
    def effective_frame_channels(self):
        return self.frame_channels or self.channels

    @property
    def effective_frame_feedforward(self):
        return self.frame_feedforward or self.feedforward

    @property
    def effective_frame_heads(self):
        return self.frame_heads or self.heads

    @property
    def effective_prosody_blocks(self):
        return self.prosody_blocks or ("attn",) * self.prosody_layers

    @property
    def effective_acoustic_blocks(self):
        return self.acoustic_blocks or ("attn",) * self.acoustic_layers

    @property
    def is_spectral_fir(self):
        return self.harmonic_mode in ("cepstral_phase", "pulse_vocos", "cepstral_phase_subband")

    @property
    def effective_harmonic_conv_fft(self):
        if self.is_spectral_fir:
            return self.harmonic_conv_fft or 2 * self.synth_fft
        return self.synth_fft * self.filter_pad

    def __post_init__(self):
        from .text import SYMBOLS
        if self.vocab_size != len(SYMBOLS):
            raise ValueError(f"vocab_size must equal the phoneme inventory size {len(SYMBOLS)}")
        if self.channels % self.heads or (self.channels // self.heads) % 2:
            raise ValueError("channels must be divisible by heads with an even head width")
        if self.frame_channels < 0 or self.frame_feedforward < 0 or self.frame_heads < 0:
            raise ValueError("frame_channels, frame_feedforward and frame_heads must be non-negative")
        fc, fh = self.effective_frame_channels, self.effective_frame_heads
        if fc % fh or (fc // fh) % 2:
            raise ValueError("frame_channels must be divisible by frame_heads with an even head width")
        if self.norm_type not in ("layernorm", "rmsnorm"):
            raise ValueError("norm_type must be 'layernorm' or 'rmsnorm'")
        if self.rope_layout not in ("interleaved", "half"):
            raise ValueError("rope_layout must be 'interleaved' or 'half'")
        for spec in (*self.prosody_blocks, *self.acoustic_blocks):
            parse_block_spec(spec)
        if not self.speakers or len(set(self.speakers)) != len(self.speakers):
            raise ValueError("speaker names must be unique and nonempty")
        if self.voice_speeds and (len(self.voice_speeds) != len(self.speakers)
                                  or any(not (0.25 <= float(s) <= 4.0) for s in self.voice_speeds)):
            raise ValueError("voice_speeds needs one multiplier in [0.25, 4.0] per speaker")
        for fft, hop in ((self.synth_fft, self.synth_hop), (self.noise_fft, self.noise_hop)):
            if fft != 4 * hop or self.hop % hop:
                raise ValueError("synthesis windows need 4x overlap and a hop dividing the acoustic hop")
        if self.cep_causal + self.cep_anti >= self.synth_fft // 2 or self.noise_cep >= self.noise_fft // 2:
            raise ValueError("cepstrum orders must be well below half the synthesis FFT size")
        if min(self.encoder_layers, self.prosody_layers, self.acoustic_layers, self.kernel) < 1 or not self.kernel % 2:
            raise ValueError("layer counts must be positive and the kernel odd")
        if self.harmonic_mask_order >= 0:
            if self.harmonic_mask_order > 4 or self.mask_fft % 4 or self.hop % (self.mask_fft // 4):
                raise ValueError("harmonic_mask_order must be in -1..4 and mask_fft / 4 must divide the acoustic hop")
            if len(self.mask_band) != 2 or not 0 <= self.mask_band[0] < self.mask_band[1] <= self.sample_rate / 2:
                raise ValueError("mask_band must be (low_hz, high_hz) inside the Nyquist band")
        if self.filter_pad not in (1, 2, 4):
            raise ValueError("filter_pad must be 1, 2 or 4")
        if self.aperiodicity and (len(self.aperiodicity) != len(self.speakers)
                                  or any(len(pair) != 2 or not 0 <= pair[1] <= 1 or pair[0] < 0 for pair in self.aperiodicity)):
            raise ValueError("aperiodicity needs one (cutoff_hz >= 0, share in [0, 1]) pair per speaker")
        bands = self.aperiodicity_bands
        if bands and (not self.aperiodicity or any(b <= a for a, b in zip(bands, bands[1:])) or bands[0] < 0):
            raise ValueError("aperiodicity_bands needs increasing centers >= 0 and the aperiodicity table it modulates")
        if self.glottal_noise and not bands:
            raise ValueError("glottal_noise needs aperiodicity_bands")
        if self.harmonic_fir_taps < 0:
            raise ValueError("harmonic_fir_taps must be non-negative")
        if self.harmonic_mode not in ("cepstral", "cepstral_phase", "pulse_vocos", "cepstral_phase_subband"):
            raise ValueError("harmonic_mode must be 'cepstral', 'cepstral_phase', 'pulse_vocos', or 'cepstral_phase_subband'")
        if self.harmonic_conv_fft < 0:
            raise ValueError("harmonic_conv_fft must be non-negative")
        if self.harmonic_mode == "cepstral" and self.harmonic_conv_fft != 0:
            raise ValueError("harmonic_conv_fft is only used with harmonic_mode != 'cepstral'")
        if self.harmonic_fir_taps > 0:
            if self.harmonic_mode != "cepstral":
                raise ValueError("harmonic_fir_taps cannot be combined with harmonic_mode != 'cepstral'")
            if not 0 <= self.harmonic_fir_anti < self.harmonic_fir_taps:
                raise ValueError("harmonic_fir_anti must satisfy 0 <= harmonic_fir_anti < harmonic_fir_taps")
            if 2 * self.synth_hop + self.harmonic_fir_taps - 1 > self.synth_fft * self.filter_pad:
                raise ValueError("2 * synth_hop + harmonic_fir_taps - 1 must fit inside synth_fft * filter_pad for linear convolution")
            if self.aperiodicity or self.aperiodicity_bands or self.harmonic_mask_order >= 0:
                raise ValueError("harmonic_fir_taps cannot be combined with aperiodicity, aperiodicity_bands, or harmonic_mask_order")
        if self.is_spectral_fir:
            if self.aperiodicity or self.aperiodicity_bands or self.harmonic_mask_order >= 0:
                raise ValueError("spectral-FIR harmonic modes cannot be combined with aperiodicity, aperiodicity_bands, or harmonic_mask_order")
            d = self.synth_fft
            n = self.effective_harmonic_conv_fft
            if d < 64 or (d & (d - 1)) != 0 or d % 4 != 0:
                raise ValueError("spectral-FIR harmonic modes require synth_fft to be a power of 2 >= 64")
            if n < 2 * d or (n & (n - 1)) != 0:
                raise ValueError("harmonic_conv_fft must be a power of 2 >= 2 * synth_fft")
            fir_len = 3 * d // 2 + 1
            if 2 * self.synth_hop + fir_len - 1 > n:
                raise ValueError("2 * synth_hop + (3 * synth_fft // 2 + 1) - 1 must fit inside harmonic_conv_fft")
            if self.harmonic_mode in ("cepstral_phase", "cepstral_phase_subband") and self.cep_causal < 2:
                raise ValueError("cepstral_phase modes require cep_causal >= 2")
            if self.harmonic_mode in ("pulse_vocos", "cepstral_phase_subband"):
                if len(self.vocos_band) != 2:
                    raise ValueError("vocos_band must be a (low_bin, high_bin) pair")
                lo, hi = self.vocos_band
                if not (isinstance(lo, int) and not isinstance(lo, bool)
                        and isinstance(hi, int) and not isinstance(hi, bool)
                        and 1 <= lo and hi <= d // 2 - 1 and hi - lo + 1 >= 5):
                    raise ValueError("vocos_band must satisfy 1 <= low < high <= synth_fft // 2 - 1 with at least 5 bins")
        if min(self.mel_scale, self.energy_scale) <= 0 or not 0 < self.harmonic_limit < 0.5:
            raise ValueError("invalid normalization scale or harmonic limit")

    def to_dict(self):
        value = asdict(self)
        # Omit legacy defaults so existing checkpoints keep identical dicts and fingerprints.
        for key, default in (("filter_pad", 1), ("frame_channels", 0), ("frame_feedforward", 0), ("frame_heads", 0),
                             ("duration_separable", False), ("norm_type", "layernorm"), ("rope_layout", "interleaved")):
            if value[key] == default:
                del value[key]
        for key in ("prosody_blocks", "acoustic_blocks"):
            if not value[key]:
                del value[key]
            else:
                value[key] = list(value[key])
        if not value["voice_speeds"]:
            del value["voice_speeds"]
        else:
            value["voice_speeds"] = list(value["voice_speeds"])
        if not value["aperiodicity"]:
            del value["aperiodicity"]
        else:
            value["aperiodicity"] = [list(pair) for pair in value["aperiodicity"]]
        if not value["aperiodicity_bands"]:
            del value["aperiodicity_bands"]
        else:
            value["aperiodicity_bands"] = list(value["aperiodicity_bands"])
        if not value["glottal_noise"]:
            del value["glottal_noise"]
        if value["harmonic_mask_order"] < 0:
            for key in ("harmonic_mask_order", "mask_fft", "mask_band"):
                del value[key]
        else:
            value["mask_band"] = list(value["mask_band"])
        if value["harmonic_fir_taps"] == 0:
            del value["harmonic_fir_taps"]
            del value["harmonic_fir_anti"]
        if value["harmonic_mode"] == "cepstral":
            del value["harmonic_mode"]
        if value["harmonic_conv_fft"] == 0:
            del value["harmonic_conv_fft"]
        if self.harmonic_mode not in ("pulse_vocos", "cepstral_phase_subband"):
            del value["vocos_band"]
        else:
            value["vocos_band"] = list(value["vocos_band"])
        return value

    @classmethod
    def from_dict(cls, value):
        value = {**value, "speakers": tuple(value["speakers"])}
        for key in ("prosody_blocks", "acoustic_blocks"):
            if key in value:
                value[key] = tuple(str(x) for x in value[key])
        if "voice_speeds" in value:
            value["voice_speeds"] = tuple(float(x) for x in value["voice_speeds"])
        if "aperiodicity" in value:
            value["aperiodicity"] = tuple(tuple(float(x) for x in pair) for pair in value["aperiodicity"])
        if "aperiodicity_bands" in value:
            value["aperiodicity_bands"] = tuple(float(x) for x in value["aperiodicity_bands"])
        if "mask_band" in value:
            value["mask_band"] = tuple(float(x) for x in value["mask_band"])
        if "vocos_band" in value:
            band = value["vocos_band"]
            if any(isinstance(x, bool) or not isinstance(x, int) for x in band):
                raise ValueError("vocos_band entries must be integers")
            value["vocos_band"] = tuple(band)
        return cls(**value)

    @property
    def fingerprint(self):
        return _digest(self.to_dict())

    @property
    def acoustic_config(self):
        """Settings that determine stored wave/mel/prosody tensors. Tokens and
        durations are versioned separately by the annotation layer."""
        fields = ("sample_rate", "hop", "n_fft", "n_mels", "f0_min", "f0_max")
        return {**{key: getattr(self, key) for key in fields}, "feature_version": 2,
                "pitch_reference_hz": 200, "log_floor": 1e-5}

    @property
    def acoustic_fingerprint(self):
        return _digest(self.acoustic_config)

    @property
    def legacy_feature_fingerprint(self):
        """Fingerprint written by the byte-token preparation (front end 2).

        Feature files carrying it hold compatible acoustics and STALE tokens;
        only the annotation step may read them, and it ignores their tokens.
        """
        fields = ("sample_rate", "hop", "n_fft", "n_mels", "f0_min", "f0_max", "speakers")
        return _digest({**{key: getattr(self, key) for key in fields}, "vocab_size": 259, "feature_version": 2,
                        "frontend_version": 2, "pitch_reference_hz": 200, "log_floor": 1e-5})
