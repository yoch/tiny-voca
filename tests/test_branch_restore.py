"""A full-state branch (--restore-state-from-init) may add the glottal mask head and an extra critic: the old
parameters keep their weights and optimizer moments, the added ones start fresh."""
import dataclasses
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from test_model import small_config, write_annotations


class BranchRestoreTest(unittest.TestCase):
    def test_restore_state_accepts_a_mask_head_and_an_extra_critic(self):
        c = small_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(c.to_dict()))
            (root / "mask.json").write_text(json.dumps(dataclasses.replace(c, harmonic_mask_order=2).to_dict()))
            train = write_annotations(root, c, "train")
            validation = write_annotations(root, c, "validation")
            base = [sys.executable, "-m", "tiny_voca.train", "--train", str(train), "--validation", str(validation),
                    "--device", "cpu", "--batch-frames", "200", "--max-batch", "2",
                    "--save-every", "1", "--gan-start", "1", "--warmup", "2", "--teacher-hold", "1", "--teacher-ramp", "1",
                    "--crop-samples", "4096", "--crops", "1", "--validation-size", "2", "--max-seconds", "300"]
            env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

            def run(arguments):
                result = subprocess.run(base + arguments, capture_output=True, text=True, env=env, timeout=600)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            run(["--config", str(root / "config.json"), "--output", str(root / "parent"), "--steps", "2"])
            parent = torch.load(root / "parent/last.pt", weights_only=True)
            run(["--config", str(root / "mask.json"), "--output", str(root / "child"), "--steps", "3",
                 "--init-from", str(root / "parent/last.pt"), "--restore-state-from-init",
                 "--extra-critic-resolutions", "128:32", "--extra-critics-adversarial-only",
                 "--gan-ratio-schedule", "2:0.7,3:6"])
            recipe = json.loads((root / "child/recipe.json").read_text())
            loaded = recipe["branched_from"]["loaded"]
            self.assertEqual(sorted(loaded["new"]), ["model.vocoder.mask.bias", "model.vocoder.mask.weight"])
            self.assertTrue(loaded["new_critics"] and all(k.startswith("networks.8.") for k in loaded["new_critics"]))
            self.assertIn("harmonic_mask_order", recipe["branched_from"]["config_changed"])
            child = torch.load(root / "child/last.pt", weights_only=True)
            self.assertEqual(child["step"], 3)
            self.assertIn("networks.8.output.bias", child["critics"])
            self.assertIn("model.vocoder.mask.weight", child["system"])
            self.assertEqual(len(child["optimizer"]["param_groups"][0]["params"]),
                             len(parent["optimizer"]["param_groups"][0]["params"]) + 2)
            record = [json.loads(l) for l in (root / "child/metrics.jsonl").read_text().splitlines()]
            self.assertTrue(any("validation_mask_excess" in r for r in record))


if __name__ == "__main__":
    unittest.main()
