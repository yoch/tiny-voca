"""C DSP (scripts/e04/dsp.c) with filter_pad > 1 and the fixed per-speaker aperiodicity, against the ONNX rewrite."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from e04.runtime import CDspVocoder, compile_dsp, export_compact, export_fused, extract_vocoder_constants
from test_e04 import _snr_db
from test_export import utterance
from test_export_mixed import VARIANTS, mixed_model
from tiny_voca.export import Exportable, export


class MixedDspTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.directory = tempfile.TemporaryDirectory()
        cls.so = compile_dsp(Path(cls.directory.name) / "dsp.so")

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def dsp(self, model, max_samples=60000):
        constants = Path(self.directory.name) / "constants.json"
        constants.write_text(json.dumps(extract_vocoder_constants(model)), encoding="utf-8")
        return CDspVocoder(self.so, constants, max_samples=max_samples)

    def test_filter_matches_rewrite_when_padded_and_mixed(self):
        rng = torch.Generator().manual_seed(42)
        for name in ("pad2", "pad4", "pad2_aperiodic"):
            model = mixed_model(**VARIANTS[name])
            wrapper = Exportable(model, external_noise=True).eval()
            dsp = self.dsp(model)
            pad = model.config.filter_pad
            for branch, (label, size, hop) in enumerate((("synth", 512, 128), ("noise", 256, 64))):
                bins = size * pad // 2 + 1
                for samples in (hop - 1, size + 1, 1792, 9001):
                    src, second = torch.randn(1, samples, generator=rng), torch.randn(1, samples, generator=rng)
                    frames = samples // hop + 3
                    re = torch.randn(1, frames, bins, generator=rng) * 0.2
                    im = torch.randn(re.shape, generator=rng) * 0.2
                    mixed = {}
                    if branch == 0 and model.config.aperiodicity:
                        mixed = {"aperiodic": second, "gains": (wrapper.pulse_gains[1:2], wrapper.aperiodic_gains[1:2])}
                    with torch.no_grad():
                        ref = wrapper._filter(src, re, im, label, size, hop, **mixed).numpy()[0]
                    got = dsp.filter_single(branch, src.numpy()[0], re.numpy()[0], im.numpy()[0],
                                            **({"aperiodic": second.numpy()[0], "gains": [g.numpy() for g in mixed["gains"]]}
                                               if mixed else {}))
                    self.assertTrue(np.isfinite(got).all())
                    np.testing.assert_allclose(got, ref, atol=3e-5, rtol=3e-4, err_msg=f"{name} {label} samples={samples}")

    def test_fused_and_compact_match_dense_onnx(self):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        for name in ("pad2", "pad2_aperiodic"):
            model = mixed_model(**VARIANTS[name])
            dsp = self.dsp(model, max_samples=model.config.hop * model.config.max_frames)
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                sessions = [ort.InferenceSession(str(p), options, providers=["CPUExecutionProvider"]) for p in
                            (export(model, root / "dense.onnx", external_noise=True), export_fused(model, root / "fused.onnx"),
                             export_compact(model, root / "compact.onnx"))]
                tokens, stress = utterance()
                noise = np.random.default_rng(7).standard_normal(model.config.hop * model.config.max_frames, dtype=np.float32)
                for voice in (0, 1):
                    feed = {"tokens": tokens.numpy(), "stress": stress.numpy(), "voice": np.array([voice], dtype=np.int64),
                            "speed": np.array([1.0], dtype=np.float32), "pitch_shift": np.array([0.0], dtype=np.float32),
                            "pitch_range": np.array([1.0], dtype=np.float32)}
                    ref, ref_durations = sessions[0].run(None, {**feed, "noise": noise[None]})
                    fused, fused_durations = dsp.run_fused(sessions[1].run(None, {**feed, "noise": noise[None]}))
                    compact, compact_durations = dsp.run_compact(sessions[2].run(None, feed), noise, voice=voice)
                    for audio, durations in ((fused, fused_durations), (compact, compact_durations)):
                        np.testing.assert_array_equal(durations, ref_durations)
                        self.assertEqual(audio.shape, ref.shape)
                        self.assertGreater(_snr_db(ref, audio), 100.0, f"{name} voice={voice}")


if __name__ == "__main__":
    unittest.main()
