"""Front-end selection tests for ``tiny_voca.text``."""

import os
from pathlib import Path
import subprocess
import sys
import unittest

from tiny_voca import text
from tiny_voca.text import frontend_fingerprint, frontend_rules_fingerprint

ROOT = Path(__file__).resolve().parents[1]


class FrontEndSwitchTests(unittest.TestCase):
    def setUp(self):
        self._prev = text.frontend()

    def tearDown(self):
        text.set_frontend(self._prev)

    def test_neural_is_the_fresh_process_default_offline(self):
        env = {k: v for k, v in os.environ.items() if k not in (text.FRONTEND_VARIABLE, text.G2P_PATH_VARIABLE)}
        env["HF_HUB_OFFLINE"] = "1"
        env["PYTHONPATH"] = str(ROOT / "src")
        code = (
            "from tiny_voca import text; "
            "print(text.frontend(), text.frontend_fingerprint(), text.frontend_rules_fingerprint())"
        )
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        backend, fp, rules = proc.stdout.strip().split()
        self.assertEqual(backend, "neural")
        self.assertEqual(fp, "31807ddbd16771299960e70d15addc80902ab70ae20738240178903e23c7f7a6")
        self.assertEqual(len(rules), 64)

    def test_espeak_switch_keeps_its_identity_and_rejects_unknown_backends(self):
        text.set_frontend("neural")
        neural_rules = frontend_rules_fingerprint()
        text.set_frontend("espeak")
        self.assertEqual(text.frontend(), "espeak")
        self.assertEqual(text.frontend_identity()["frontend_version"], 4)
        self.assertEqual(text.frontend_identity()["voice"], "fr")
        self.assertEqual(text.frontend_fingerprint(), frontend_fingerprint())
        self.assertNotEqual(frontend_rules_fingerprint(), neural_rules)
        with self.assertRaises(ValueError):
            text.set_frontend("festival")


if __name__ == "__main__":
    unittest.main()
