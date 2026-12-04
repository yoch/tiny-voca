"""ONNX export of the synthesis-only vocoder options: ``filter_pad`` (linear convolution inside each STFT window)
and the fixed per-speaker ``aperiodicity`` table (mixed excitation), plain and optimized graphs."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from test_export import utterance
from tiny_voca.config import Config
from tiny_voca.export import Exportable, export
from tiny_voca.model import TinyVoca

VARIANTS = {"pad2": {"filter_pad": 2},
            "aperiodic": {"aperiodicity": ((0.0, 0.0), (1000.0, 0.5))},
            "pad2_aperiodic": {"filter_pad": 2, "aperiodicity": ((1500.0, 0.3), (1000.0, 0.5))},
            "pad4": {"filter_pad": 4}}


def mixed_model(**changes):
    torch.manual_seed(0)
    model = TinyVoca(Config(**changes)).eval()
    torch.nn.init.zeros_(model.duration.out.weight)
    model.duration.out.bias.data[:] = torch.tensor([1.5, 1.0])
    torch.nn.init.normal_(model.vocoder.harmonic.weight, std=0.05)
    torch.nn.init.normal_(model.vocoder.noise.weight, std=0.05)
    return model


def reference(model, tokens, stress, voice):
    audio, lengths, details = model.synthesize(tokens, stress, torch.tensor([tokens.shape[1]]), torch.tensor([voice]))
    noise = torch.randn(int(lengths[0]), generator=torch.Generator().manual_seed(0))[None]
    return audio, noise, details["durations"]


class MixedExportTest(unittest.TestCase):
    def test_rewrite_matches_synthesize(self):
        tokens, stress = utterance()
        one = lambda value: torch.tensor([value])
        for name, changes in VARIANTS.items():
            model = mixed_model(**changes)
            for optimized in (False, True):
                wrapper = Exportable(model, external_noise=True, optimized=optimized).eval()
                for voice in (0, 1):
                    target, noise, durations = reference(model, tokens, stress, voice)
                    with torch.no_grad():
                        audio, got = wrapper(tokens, stress, torch.tensor([voice]), one(1.0), one(0.0), one(1.0), noise)
                    self.assertTrue(torch.equal(got, durations))
                    self.assertEqual(audio.shape, target.shape)
                    error = float((audio - target).abs().max()) / float(target.abs().max())
                    self.assertLess(error, 2e-3, f"{name} optimized={optimized} voice={voice}")

    def test_aperiodicity_changes_only_the_listed_voice(self):
        model = mixed_model(**VARIANTS["aperiodic"])
        plain = mixed_model()
        tokens, stress = utterance()
        one = lambda value: torch.tensor([value])
        for voice, same in ((0, True), (1, False)):
            _, noise, _ = reference(model, tokens, stress, voice)
            with torch.no_grad():
                a, _ = Exportable(model, external_noise=True)(tokens, stress, torch.tensor([voice]), one(1.0), one(0.0), one(1.0), noise)
                b, _ = Exportable(plain, external_noise=True)(tokens, stress, torch.tensor([voice]), one(1.0), one(0.0), one(1.0), noise)
            self.assertEqual(bool(torch.allclose(a, b, atol=1e-6)), same)

    def test_packed_filter_matches_filter_when_padded_and_mixed(self):
        model = mixed_model(**VARIANTS["pad2_aperiodic"])
        plain, packed = Exportable(model), Exportable(model, optimized=True)
        rng = torch.Generator().manual_seed(3)
        gains = (plain.pulse_gains[1:2], plain.aperiodic_gains[1:2])
        for name, fft, hop in (("synth", 512, 128), ("noise", 256, 64)):
            bins = fft * 2 // 2 + 1
            for samples in (256, 768, 2304):
                signal, second = torch.randn(1, samples, generator=rng), torch.randn(1, samples, generator=rng)
                shape = (1, samples // hop + 3, bins)
                real, imaginary = torch.randn(shape, generator=rng), torch.randn(shape, generator=rng)
                mixed = {"aperiodic": second, "gains": gains} if name == "synth" else {}
                target = plain._filter(signal, real, imaginary, name, fft, hop, **mixed)
                result = packed._packed_filter(signal, real[:, :-1], imaginary[:, :-1], name, fft, hop, **mixed)
                torch.testing.assert_close(result, target, rtol=1e-5, atol=3e-6)

    def test_onnx_matches_pytorch(self):
        try:
            import onnxruntime as ort
        except ImportError:
            self.skipTest("onnxruntime is not installed")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        one = lambda value: np.array([value], dtype=np.float32)
        for name in ("pad2", "aperiodic", "pad2_aperiodic"):
            model = mixed_model(**VARIANTS[name])
            with tempfile.TemporaryDirectory() as directory:
                for optimized in (False, True):
                    path = export(model, Path(directory) / f"{name}-{optimized}.onnx", external_noise=True, optimized=optimized)
                    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
                    for length, voice in ((5, 1), (30, 0), (30, 1)):
                        tokens, stress = utterance(length)
                        target, noise, durations = reference(model, tokens, stress, voice)
                        feed = np.zeros((1, model.config.hop * model.config.max_frames), dtype=np.float32)
                        feed[0, :noise.shape[1]] = noise.numpy()
                        audio, got = session.run(None, {"tokens": tokens.numpy(), "stress": stress.numpy(), "voice": np.array([voice]),
                                                        "speed": one(1.0), "pitch_shift": one(0.0), "pitch_range": one(1.0),
                                                        "noise": feed})
                        np.testing.assert_array_equal(got, durations.numpy())
                        self.assertEqual(audio.shape, tuple(target.shape))
                        error = float(np.abs(audio - target.numpy()).max()) / float(target.abs().max())
                        self.assertLess(error, 2e-3, f"{name} optimized={optimized} length={length} voice={voice}")

    def test_bands_are_still_refused(self):
        model = mixed_model(aperiodicity=((0.0, 0.0), (1000.0, 0.5)), aperiodicity_bands=(500.0, 2000.0))
        with self.assertRaises(NotImplementedError):
            export(model, "unused.onnx")


if __name__ == "__main__":
    unittest.main()
