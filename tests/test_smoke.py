"""Exercise the user-facing offline example in an independent process."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]


class SmokeTests(unittest.TestCase):
    def test_standalone_cpu_training_reload_and_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result"
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="",
                HF_HUB_OFFLINE="1",
                TACWAM_SKIP_DOWNLOAD="true",
                ACCELERATE_USE_CPU="true",
            )
            command = [
                sys.executable,
                str(ROOT / "scripts/smoke_test.py"),
                "--output-dir",
                str(output),
            ]
            result = subprocess.run(
                command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=120
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("SMOKE_TEST_PASS", result.stdout)
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(report["status"], "passed")
            self.assertFalse(report["pretrained_components"])
            self.assertEqual(report["inference_steps"], 20)
            self.assertTrue(report["checkpoint_reload"])
            prediction = torch.load(output / "prediction.pt", weights_only=True)
            self.assertEqual(prediction["action"].shape, (32, 7))
            self.assertEqual(prediction["tactile"].shape, (32, 128))
            before = (output / "report.json").read_bytes()
            duplicate = subprocess.run(
                command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=120
            )
            self.assertNotEqual(duplicate.returncode, 0)
            self.assertIn("must be empty", duplicate.stderr)
            self.assertEqual((output / "report.json").read_bytes(), before)
