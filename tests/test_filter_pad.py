import dataclasses
import torch
from tiny_voca.config import Config
from tiny_voca.model import TinyVoca, cepstrum_response, filtered


def test_legacy_config_dict_unchanged():
    assert "filter_pad" not in Config().to_dict()
    assert Config.from_dict(Config().to_dict()) == Config()
    assert Config.from_dict(dataclasses.replace(Config(), filter_pad=2).to_dict()).filter_pad == 2


def test_padded_filter_is_linear_convolution():
    """A fixed response must give the same output as direct convolution with its impulse response."""
    torch.manual_seed(0)
    fft, hop, n = 512, 128, 4096
    cep = torch.zeros(1, 80); cep[0, 1:20] = 0.4 * torch.randn(19) / torch.arange(1, 20)
    source = torch.zeros(1, n); source[0, ::240] = 1.0
    frames = n // hop + 1
    response = cepstrum_response(cep, None, 2 * fft)[:, None].expand(1, frames, -1)
    out = filtered(source, response, fft, hop, torch.hann_window(fft), 2 * fft)
    impulse = torch.fft.irfft(cepstrum_response(cep, None, 8192)[0], n=8192)[:fft]
    ref = torch.nn.functional.conv1d(torch.nn.functional.pad(source, (fft - 1, 0))[:, None], impulse.flip(0)[None, None])[0]
    inner = slice(fft, n - fft)
    err = (out[:, inner] - ref[:, inner]).pow(2).sum() / ref[:, inner].pow(2).sum()
    assert err < 1e-4


def test_padded_model_runs():
    c = dataclasses.replace(Config(), filter_pad=2)
    m = TinyVoca(c).eval()
    hidden = torch.randn(1, 12, c.channels); f0 = torch.full((1, 12), 110.0)
    w = m.vocoder(hidden, f0, torch.tensor([12]))
    assert w.shape == (1, 12 * c.hop) and torch.isfinite(w).all()
