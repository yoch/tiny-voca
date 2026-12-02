import dataclasses
import torch
from tiny_voca.config import Config
from tiny_voca.model import TinyVoca


def test_legacy_config_dict_unchanged():
    assert "aperiodicity" not in Config().to_dict()
    c = dataclasses.replace(Config(), aperiodicity=((0.0, 0.0), (1000.0, 0.5)))
    back = Config.from_dict(c.to_dict())
    assert back == c and back.fingerprint == c.fingerprint


def test_zero_share_equals_legacy():
    """A speaker with share 0 renders exactly like the legacy vocoder."""
    torch.manual_seed(0)
    legacy = TinyVoca(Config()).eval()
    mixed = TinyVoca(dataclasses.replace(Config(), aperiodicity=((0.0, 0.0), (1000.0, 0.5)))).eval()
    mixed.load_state_dict(legacy.state_dict())
    for m in (legacy, mixed):
        torch.nn.init.normal_(m.vocoder.harmonic.weight, std=0.02); torch.nn.init.normal_(m.vocoder.noise.weight, std=0.02)
    mixed.load_state_dict(legacy.state_dict())
    hidden, f0, lengths = torch.randn(1, 40, 192), torch.full((1, 40), 110.0), torch.tensor([40])
    noise = torch.randn(1, 40 * 256)
    with torch.no_grad():
        a = legacy.vocoder(hidden, f0, lengths, noise=noise)
        b = mixed.vocoder(hidden, f0, lengths, noise=noise, speakers=torch.tensor([0]))
        d = mixed.vocoder(hidden, f0, lengths, noise=noise, speakers=torch.tensor([1]))
    assert torch.allclose(a, b, atol=1e-6)
    assert not torch.allclose(a, d, atol=1e-3)


def test_share_lowers_periodicity_above_cutoff():
    """With share 0.5, the upper band of a held frame is no longer exactly periodic; below 500 Hz it still is."""
    torch.manual_seed(0)
    m = TinyVoca(dataclasses.replace(Config(), aperiodicity=((0.0, 0.0), (1000.0, 0.5)))).eval()
    T, P = 100, 240
    hidden, f0, lengths = torch.zeros(1, T, 192), torch.full((1, T), 24000 / P), torch.tensor([T])
    noise = torch.randn(1, T * 256)
    with torch.no_grad():
        m.vocoder.noise.bias.data[0] = -20.0     # silence the noise branch: only the harmonic branch remains
        out = [m.vocoder(hidden, f0, lengths, noise=noise, phase=torch.zeros(1), speakers=torch.tensor([s]))[0] for s in (0, 1)]
    def residual(x):
        x = x[20 * 256:80 * 256].double(); return float((x[P:] - x[:-P]).norm() / x.norm())
    assert residual(out[0]) < 1e-3 and residual(out[1]) > 0.1


def test_training_objective_runs():
    from tiny_voca.train import TrainingSystem
    c = dataclasses.replace(Config(), aperiodicity=((1000.0, 0.5), (1000.0, 0.5)), filter_pad=2)
    m = TinyVoca(c)
    hidden, f0, lengths = torch.randn(2, 30, 192), torch.full((2, 30), 100.0), torch.tensor([30, 20])
    w = m.vocoder(hidden, f0, lengths, speakers=torch.tensor([0, 1]))
    w.square().mean().backward()
    assert m.vocoder.harmonic.weight.grad.abs().sum() > 0
    assert TrainingSystem is not None


BANDS = (250.0, 750.0, 1500.0, 3000.0, 6000.0, 10000.0)
TABLE = ((0.0, 0.0), (1000.0, 0.5))   # F1 periodic, M1 as in ftap


def test_band_config_round_trip_and_validation():
    c = dataclasses.replace(Config(), aperiodicity=TABLE, aperiodicity_bands=BANDS, glottal_noise=True)
    back = Config.from_dict(c.to_dict())
    assert back == c and back.fingerprint == c.fingerprint
    assert "aperiodicity_bands" not in Config().to_dict() and "glottal_noise" not in Config().to_dict()
    for bad in (dict(glottal_noise=True), dict(aperiodicity_bands=BANDS),
                dict(aperiodicity=TABLE, aperiodicity_bands=(500.0, 400.0))):
        try:
            dataclasses.replace(Config(), **bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_band_weights_interpolate():
    from tiny_voca.model import band_weights
    c = dataclasses.replace(Config(), aperiodicity=TABLE, aperiodicity_bands=(1000.0, 3000.0))
    w = band_weights(c)
    share = torch.tensor([0.1, 0.9]) @ w
    frequency = torch.linspace(0, 12000, w.shape[1])
    assert torch.allclose(w.sum(0), torch.ones(w.shape[1]))
    assert torch.allclose(share[frequency <= 1000], torch.tensor(0.1)) and torch.allclose(share[frequency >= 3000], torch.tensor(0.9))
    middle = int((frequency - 2000).abs().argmin())
    assert abs(float(share[middle]) - (0.1 + 0.8 * (float(frequency[middle]) - 1000) / 2000)) < 1e-5


def _pair(**learned):
    torch.manual_seed(0)
    fixed = TinyVoca(dataclasses.replace(Config(), aperiodicity=TABLE)).eval()
    torch.nn.init.normal_(fixed.vocoder.harmonic.weight, std=0.02); torch.nn.init.normal_(fixed.vocoder.noise.weight, std=0.02)
    band = TinyVoca(dataclasses.replace(Config(), aperiodicity=TABLE, aperiodicity_bands=BANDS, **learned)).eval()
    missing, unexpected = band.load_state_dict(fixed.state_dict(), strict=False)
    assert sorted(missing) == ["vocoder.aperiodic.bias", "vocoder.aperiodic.weight"] and not unexpected
    return fixed, band


def test_initial_bands_equal_fixed_table():
    """Zero-initialised head: the render is exactly the fixed per-speaker table's, for every voice (F1 at share 0)."""
    for learned in ({}, {"glottal_noise": True}):
        fixed, band = _pair(**learned)
        hidden, f0, lengths = torch.randn(2, 40, 192), torch.full((2, 40), 110.0), torch.tensor([40, 31])
        noise, speakers = torch.randn(2, 40 * 256), torch.tensor([0, 1])
        with torch.no_grad():
            a = fixed.vocoder(hidden, f0, lengths, noise=noise, speakers=speakers)
            b = band.vocoder(hidden, f0, lengths, noise=noise, speakers=speakers)
        assert torch.allclose(a, b, atol=1e-5), learned


def test_head_learns_and_zero_share_voice_stays_periodic():
    fixed, band = _pair(glottal_noise=True)
    hidden, f0, lengths = torch.randn(1, 30, 192), torch.full((1, 30), 100.0), torch.tensor([30])
    noise = torch.randn(1, 30 * 256)
    band.vocoder(hidden, f0, lengths, noise=noise, speakers=torch.tensor([1])).square().mean().backward()
    g = band.vocoder.aperiodic.weight.grad
    assert g[:-1].abs().sum() > 0 and g[-1].abs().sum() > 0
    with torch.no_grad():
        torch.nn.init.normal_(band.vocoder.aperiodic.weight, std=0.5)
        a = fixed.vocoder(hidden, f0, lengths, noise=noise, speakers=torch.tensor([0]))
        b = band.vocoder(hidden, f0, lengths, noise=noise, speakers=torch.tensor([0]))
    assert torch.allclose(a, b, atol=1e-5)    # F1 has share 0: the modulation cannot add noise


def test_batched_equals_alone():
    _, band = _pair(glottal_noise=True)
    with torch.no_grad():
        torch.nn.init.normal_(band.vocoder.aperiodic.weight, std=0.5)
        hidden, f0 = torch.randn(2, 40, 192), 90 + 40 * torch.rand(2, 40)
        lengths, noise, speakers = torch.tensor([40, 27]), torch.randn(2, 40 * 256), torch.tensor([1, 1])
        both = band.vocoder(hidden, f0, lengths, noise=noise, speakers=speakers)
        alone = band.vocoder(hidden[1:, :27], f0[1:, :27], lengths[1:], noise=noise[1:, :27 * 256], speakers=speakers[1:])
    assert torch.allclose(both[1, :27 * 256], alone[0], atol=1e-5)


def test_band_model_branches_from_legacy_checkpoint():
    from tiny_voca.train import load_compatible, remap_optimizer
    legacy = TinyVoca(Config())
    band = TinyVoca(dataclasses.replace(Config(), aperiodicity=TABLE, aperiodicity_bands=BANDS, glottal_noise=True))
    report = load_compatible(band, legacy.state_dict())
    assert sorted(report["new"]) == ["vocoder.aperiodic.bias", "vocoder.aperiodic.weight"] and not report["dropped"]
    old = torch.optim.AdamW(legacy.parameters())
    for p in legacy.parameters():
        p.grad = torch.ones_like(p)
    old.step()
    names = [n for n, _ in band.named_parameters()]
    new = torch.optim.AdamW(band.parameters())
    new.load_state_dict(remap_optimizer(old.state_dict(), names, set(report["new"])))
    legacy_params = dict(legacy.named_parameters())
    for name, p in band.named_parameters():
        if name in report["new"]:
            assert p not in new.state
        else:
            assert torch.equal(new.state[p]["exp_avg"], old.state[legacy_params[name]]["exp_avg"])
