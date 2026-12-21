import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from tiny_voca.losses import CRITIC_RESOLUTIONS, Discriminators, generator_gan_loss
from test_model import small_config, write_annotations


class ShortCriticsTest(unittest.TestCase):
    def test_extra_critics_come_last_and_leave_the_default_ones_unchanged(self):
        torch.manual_seed(0)
        default = Discriminators()
        torch.manual_seed(0)
        extended = Discriminators(resolutions=CRITIC_RESOLUTIONS + ((128, 32), (256, 64)))
        self.assertEqual(len(extended.networks), len(default.networks) + 2)
        for key, value in default.state_dict().items():
            torch.testing.assert_close(extended.state_dict()[key], value, rtol=0, atol=0)
        outputs = extended(torch.randn(2, 4096))
        self.assertEqual(len(outputs), 10)
        self.assertTrue(all(torch.isfinite(score).all() for score, _ in outputs))

    def test_feature_matching_can_skip_critics(self):
        critics = Discriminators(resolutions=CRITIC_RESOLUTIONS + ((128, 32),))
        real, fake = critics(torch.randn(1, 4096)), critics(torch.randn(1, 4096))
        adversarial, everything = generator_gan_loss(real, fake)
        adversarial_kept, without_last = generator_gan_loss(real, fake, list(range(len(fake) - 1)))
        torch.testing.assert_close(adversarial, adversarial_kept)          # the adversarial term still uses every critic
        _, explicit = generator_gan_loss(real, fake, list(range(len(fake))))
        torch.testing.assert_close(everything, explicit)
        pairs = [(r, f) for (_, rs), (_, fs) in zip(real[:-1], fake[:-1]) for r, f in zip(rs, fs)]
        manual = sum(torch.nn.functional.l1_loss(f, r) for r, f in pairs) / len(pairs)
        torch.testing.assert_close(without_last, manual)

    def test_training_cli_records_the_extra_critics_and_refuses_a_mismatched_resume(self):
        c = small_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(c.to_dict()))
            train = write_annotations(root, c, "train")
            validation = write_annotations(root, c, "validation")
            base = [sys.executable, "-m", "tiny_voca.train", "--train", str(train), "--validation", str(validation),
                    "--config", str(root / "config.json"), "--device", "cpu", "--batch-frames", "200", "--max-batch", "2",
                    "--save-every", "1", "--gan-start", "1", "--warmup", "2", "--teacher-hold", "1", "--teacher-ramp", "1",
                    "--crop-samples", "4096", "--crops", "1", "--validation-size", "2", "--max-seconds", "300"]
            extra = ["--extra-critic-resolutions", "128:32,256:64", "--extra-critics-adversarial-only"]
            env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

            def run(arguments, expect=0):
                result = subprocess.run(base + arguments, capture_output=True, text=True, env=env, timeout=600)
                self.assertEqual(result.returncode != 0, expect != 0, result.stdout + result.stderr)
                return result
            run(extra + ["--output", str(root / "run"), "--steps", "2"])
            state = torch.load(root / "run/last.pt", weights_only=True)
            self.assertEqual(state["recipe"]["extra_critic_resolutions"], [[128, 32], [256, 64]])
            self.assertEqual(state["recipe"]["matching_critics"], list(range(8)))
            self.assertIn("networks.9.output.bias", state["critics"])
            record = json.loads((root / "run/metrics.jsonl").read_text().splitlines()[-1])
            self.assertIn("feature_matching", record)
            run(extra + ["--output", str(root / "run"), "--steps", "3", "--resume", str(root / "run/last.pt")])
            failed = run(["--output", str(root / "run"), "--steps", "4", "--resume", str(root / "run/last.pt")], expect=1)
            self.assertIn("recipe", failed.stderr)
            run(["--extra-critics-adversarial-only", "--output", str(root / "bad"), "--steps", "1"], expect=1)

    def test_no_period_fm_selects_only_spectrogram_critics_and_preserves_branch_restore(self):
        c = small_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(c.to_dict()))
            train = write_annotations(root, c, "train")
            validation = write_annotations(root, c, "validation")
            base = [sys.executable, "-m", "tiny_voca.train", "--train", str(train), "--validation", str(validation),
                    "--config", str(root / "config.json"), "--device", "cpu", "--batch-frames", "200", "--max-batch", "2",
                    "--save-every", "1", "--gan-start", "1", "--warmup", "2", "--teacher-hold", "1", "--teacher-ramp", "1",
                    "--crop-samples", "4096", "--crops", "1", "--validation-size", "2", "--max-seconds", "300"]
            env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

            def run(arguments, expect=0):
                result = subprocess.run(base + arguments, capture_output=True, text=True, env=env, timeout=600)
                self.assertEqual(result.returncode != 0, expect != 0, result.stdout + result.stderr)
                return result

            # Baseline run to step 2 (no matching_critics in recipe)
            run(["--output", str(root / "parent"), "--steps", "2"])
            parent_state = torch.load(root / "parent/last.pt", weights_only=True)
            self.assertNotIn("matching_critics", parent_state["recipe"])

            # Paired branch with --no-period-fm + --restore-state-from-init
            run(["--output", str(root / "r1"), "--steps", "3", "--init-from", str(root / "parent/last.pt"),
                 "--restore-state-from-init", "--no-period-fm", "--feature-matching", "12.857142857142858"])
            r1_state = torch.load(root / "r1/last.pt", weights_only=True)
            self.assertEqual(r1_state["recipe"]["matching_critics"], [5, 6, 7])
            self.assertAlmostEqual(r1_state["recipe"]["feature_matching"], 12.857142857142858, places=9)
            self.assertTrue(r1_state["recipe"]["branched_from"]["keep_schedule"])

            # Combining --no-period-fm and --extra-critics-adversarial-only leaves only the 3 base MRD critics
            run(["--output", str(root / "both"), "--steps", "2", "--extra-critic-resolutions", "128:32",
                 "--extra-critics-adversarial-only", "--no-period-fm"])
            both_state = torch.load(root / "both/last.pt", weights_only=True)
            self.assertEqual(both_state["recipe"]["matching_critics"], [5, 6, 7])


if __name__ == "__main__":
    unittest.main()
