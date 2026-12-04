"""JS source-filter synthesis (js/tiny-voca.js ``vocode``) against PyTorch's SourceFilter, including filter_pad
and the fixed per-speaker aperiodicity. Needs node; skipped without it."""

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch

from test_export_mixed import mixed_model

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(shutil.which("node") is None, "node is not installed")
class JsVocoderTest(unittest.TestCase):
    def check(self, changes, voice, frames=40):
        model = mixed_model(**changes)
        c, v = model.config, model.vocoder
        generator = torch.Generator().manual_seed(5)
        hidden = torch.randn(1, frames, c.effective_frame_channels, generator=generator)
        f0 = 120 * torch.exp(0.2 * torch.sin(torch.arange(frames) / 6.0))[None]
        noise = torch.randn(1, frames * c.hop, generator=generator)
        with torch.no_grad():
            reference = v(hidden, f0, torch.tensor([frames]), noise=noise, speakers=torch.tensor([voice]))[0]
            h, g = v.harmonic(hidden)[0], v.noise(hidden)[0]
        case = {"config": c.to_dict(), "h": h.flatten().tolist(), "g": g.flatten().tolist(), "f0": f0[0].tolist(),
                "frames": frames, "noise": noise[0].tolist(), "voice": voice, "reference": reference.tolist()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case.json"
            path.write_text(json.dumps(case))
            result = subprocess.run(["node", str(ROOT / "js/test/vocode.mjs"), str(path)], capture_output=True, text=True,
                                    timeout=300)
        self.assertEqual(result.returncode, 0, result.stderr)
        out = json.loads(result.stdout)
        self.assertEqual(out["length"], out["expected"])
        return out["max_abs"] / out["peak"]

    def test_js_matches_pytorch(self):
        for name, changes in (("legacy", {}), ("pad2", {"filter_pad": 2}), ("pad4", {"filter_pad": 4}),
                              ("aperiodic", {"aperiodicity": ((0.0, 0.0), (1000.0, 0.5))}),
                              ("pad2_aperiodic", {"filter_pad": 2, "aperiodicity": ((1500.0, 0.3), (1000.0, 0.5))})):
            for voice in (0, 1):
                with self.subTest(name=name, voice=voice):
                    self.assertLess(self.check(changes, voice), 1e-4)


if __name__ == "__main__":
    unittest.main()
