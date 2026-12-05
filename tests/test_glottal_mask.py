import dataclasses
import torch
from tiny_voca.config import Config
from tiny_voca.model import TinyVoca

MASKED = dataclasses.replace(Config(), harmonic_mask_order=2)


def test_legacy_config_dict_unchanged():
    assert "harmonic_mask_order" not in Config().to_dict()
    back = Config.from_dict(MASKED.to_dict())
    assert back == MASKED and back.fingerprint == MASKED.fingerprint


def test_band_and_head_size():
    v = TinyVoca(MASKED).vocoder
    assert v.mask_bins.tolist() == list(range(5, 22))           # 937.5 .. 3937.5 Hz at 187.5 Hz per bin
    assert v.mask.out_features == 2 * 17 * 5


def _pair(order):
    torch.manual_seed(0)
    legacy = TinyVoca(Config()).eval()
    masked = TinyVoca(dataclasses.replace(Config(), harmonic_mask_order=order)).eval()
    masked.load_state_dict(legacy.state_dict(), strict=False)
    return legacy, masked


def test_identity_at_init():
    """Zero-initialized mask head: the masked vocoder renders bit for bit like the legacy one."""
    legacy, masked = _pair(2)
    hidden, f0, lengths = torch.randn(2, 40, 192), torch.full((2, 40), 110.0), torch.tensor([40, 31])
    noise = torch.randn(2, 40 * 256)
    with torch.no_grad():
        a = legacy.vocoder(hidden, f0, lengths, noise=noise)
        b = masked.vocoder(hidden, f0, lengths, noise=noise)
    assert torch.equal(a, b)


def test_mask_acts_in_band_only():
    _, masked = _pair(0)
    torch.nn.init.normal_(masked.vocoder.mask.bias, std=0.5)
    hidden, f0, lengths = torch.randn(1, 60, 192), torch.full((1, 60), 110.0), torch.tensor([60])
    noise = torch.zeros(1, 60 * 256)
    with torch.no_grad():
        base = masked.vocoder(hidden, f0, lengths, noise=noise, phase=torch.zeros(1))
        masked.vocoder.mask.bias.zero_()
        ref = masked.vocoder(hidden, f0, lengths, noise=noise, phase=torch.zeros(1))
    d = torch.fft.rfft(base - ref)[0].abs()
    freq = torch.fft.rfftfreq(base.shape[-1], 1 / 24000)
    inside, below = d[(freq > 1200) & (freq < 3500)].mean(), d[freq < 400].mean()
    assert inside > 50 * below


def test_padding_does_not_change_audio():
    _, masked = _pair(2)
    torch.nn.init.normal_(masked.vocoder.mask.weight, std=0.05)
    hidden, f0 = torch.randn(1, 30, 192), torch.full((1, 30), 120.0)
    noise = torch.randn(1, 30 * 256)
    with torch.no_grad():
        alone = masked.vocoder(hidden, f0, torch.tensor([30]), noise=noise, phase=torch.zeros(1))
        padded = masked.vocoder(torch.cat((hidden, torch.randn(1, 9, 192)), 1), torch.cat((f0, torch.full((1, 9), 300.0)), 1),
                                torch.tensor([30]), noise=torch.cat((noise, torch.randn(1, 9 * 256)), 1), phase=torch.zeros(1))
    assert torch.allclose(alone, padded[:, :alone.shape[-1]], atol=1e-5)


def test_gradient_reaches_head():
    _, masked = _pair(2)
    hidden, f0, lengths = torch.randn(1, 20, 192), torch.full((1, 20), 110.0), torch.tensor([20])
    masked.vocoder(hidden, f0, lengths, noise=torch.randn(1, 20 * 256)).square().sum().backward()
    assert masked.vocoder.mask.weight.grad.abs().sum() > 0
if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
