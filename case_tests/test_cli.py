"""Check the real entry point without site packages or a CUDA environment."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from inference_delta import CaseError, load_case, validate_case

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "cases" / "opt-1.3b-a100-b8-s512-g128" / "case.json"


class CaseCLI(unittest.TestCase):
    def run_cli(self, path):
        return subprocess.run(
            [sys.executable, "-BS", "-m", "inference_delta", str(path)],
            cwd=ROOT, text=True, capture_output=True,
        )

    def test_planned_offline(self):
        result = self.run_cli(CASE)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), {
            "id": CASE.parent.name,
            "status": "planned",
            "tokens_per_request": 640,
            "batch_output_tokens": 1024,
            "validation": "offline",
        })

    def test_first_case_is_pinned(self):
        case = load_case(CASE)
        self.assertEqual(case["model"]["repo"], "facebook/opt-1.3b")
        self.assertEqual(case["model"]["revision"], "3f5c25d0bc631cb57ac65913f76e22c2dfb61d62")
        self.assertEqual(case["hardware"], {
            "gpu": "NVIDIA A100-SXM4-40GB", "count": 1, "memory_gb": 40,
        })
        self.assertEqual(case["model"]["context_window"], 2048)
        self.assertEqual(case["engine"]["max_model_len"], 2048)
        self.assertIs(case["workload"]["distinct_inputs"], True)
        self.assertEqual(case["model"]["usage"], "non-commercial-research-only")
        self.assertIsNone(case["target_operator"])

    def test_cross_field_errors_point_to_the_conflict(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case.json"
            for section, field, value, error_path in (
                ("engine", "max_model_len", 2049, "case.engine.max_model_len"),
                ("workload", "requests", 4, "case.id"),
                ("tokenizer", "repo", "facebook/opt-125m", "case.tokenizer.repo"),
            ):
                with self.subTest(field=field):
                    data = load_case(CASE)
                    data[section][field] = value
                    path.write_text(json.dumps(data), encoding="utf-8")
                    result = self.run_cli(path)
                    self.assertEqual(result.returncode, 2)
                    self.assertEqual(result.stdout, "")
                    self.assertIn(error_path, result.stderr)
                    self.assertNotIn("Traceback", result.stderr)

    def test_bad_json_and_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case.json"
            for payload in ('{', '{"engine": {}, "engine": {}}'):
                path.write_text(payload, encoding="utf-8")
                with self.assertRaises(CaseError):
                    load_case(path)
                result = self.run_cli(path)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertNotIn("Traceback", result.stderr)
            self.assertIn("duplicate key", result.stderr)

    def test_excessive_nesting_is_a_usage_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "deep.json"
            path.write_text("[" * 5000 + "]" * 5000, encoding="utf-8")
            result = self.run_cli(path)
            self.assertEqual(result.returncode, 2)
            self.assertNotIn("Traceback", result.stderr)

    def test_cold_includes_startup(self):
        case = load_case(CASE)
        case["measurement"]["cold_first_request"]["includes_model_load"] = False
        with self.assertRaisesRegex(CaseError, "includes_model_load"):
            validate_case(case)
