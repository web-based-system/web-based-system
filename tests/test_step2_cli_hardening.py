"""A CLI가 query 특징을 읽어 실제 M1 검증까지 전달하는지 확인한다."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.a_step2 import main
from scripts.make_step2_mock_fixture import create_fixture


class Step2CliHardeningTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="a_step2_cli_hardening_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.fixture = create_fixture(self.root / "fixture")

    def invoke(self, output, extra):
        args = ["verify-m1", "--config", str(self.fixture / "config.json"),
                "--preparation-dir", str(self.fixture / "preparation"), "--output-dir", str(self.root / output)]
        for flag, name in (("before-bank", "before_bank.json"), ("after-bank", "after_bank.json"),
                           ("before-predictions", "before_predictions.jsonl"), ("after-predictions", "after_predictions.jsonl"),
                           ("before-checkpoint", "before_checkpoint.pt"), ("after-checkpoint", "after_checkpoint.pt")):
            args += ["--" + flag, str(self.fixture / name)]
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main([*args, *map(str, extra)])
        return code, stderr.getvalue()

    def test_two_query_sidecars_recompute_neighbors_and_are_preserved(self):
        queries = self.fixture / "query_features.json"
        code, error = self.invoke("verified", ["--before-query-features", queries, "--after-query-features", queries])
        self.assertEqual(code, 0, error)
        report = json.loads((self.root / "verified/validation_report.json").read_text(encoding="utf-8"))
        self.assertTrue(report["nearest_neighbors_recomputed"])
        self.assertTrue(report["query_features_unchanged"])
        self.assertTrue(report["team_neighbor_policy_compatible"])
        for role in ("before", "after"):
            self.assertEqual((self.root / ("verified/evidence/" + role + "_query_features.json")).read_bytes(), queries.read_bytes())

    def test_one_query_or_wrong_pipeline_cannot_create_success_result(self):
        code, _ = self.invoke("one", ["--before-query-features", self.fixture / "query_features.json"])
        self.assertEqual(code, 1)
        value = json.loads((self.fixture / "query_features.json").read_text(encoding="utf-8"))
        value["feature_pipeline_id"] = "feature_wrong"
        wrong = self.root / "wrong.json"
        wrong.write_text(json.dumps(value), encoding="utf-8")
        code, _ = self.invoke("wrong", ["--before-query-features", wrong, "--after-query-features", wrong])
        self.assertEqual(code, 1)
        for name in ("one", "wrong"):
            self.assertFalse((self.root / name / "run_result.json").exists())

    def test_different_query_and_extra_id_are_rejected(self):
        original = self.fixture / "query_features.json"
        value = json.loads(original.read_text(encoding="utf-8"))
        sample = next(iter(value["features"]))
        value["features"][sample][0] += 0.1
        different = self.root / "different.json"
        different.write_text(json.dumps(value), encoding="utf-8")
        code, _ = self.invoke("different", ["--before-query-features", original, "--after-query-features", different])
        self.assertEqual(code, 1)
        value = json.loads(original.read_text(encoding="utf-8"))
        value["features"]["foreign_sample"] = [0.0] * 128
        different.write_text(json.dumps(value), encoding="utf-8")
        code, _ = self.invoke("extra", ["--before-query-features", different, "--after-query-features", different])
        self.assertEqual(code, 1)
        self.assertFalse((self.root / "extra/run_result.json").exists())

    def test_evidence_input_changed_after_validation_cannot_be_reported_as_success(self):
        from evaluation.step2_validation import validate_m1
        def replace_after_validation(*args, **kwargs):
            result = validate_m1(*args, **kwargs)
            (self.fixture / "before_predictions.jsonl").write_text("replaced after validation", encoding="utf-8")
            return result
        with patch("scripts.a_step2.validate_m1", side_effect=replace_after_validation):
            code, error = self.invoke("changed", [])
        self.assertEqual(code, 1)
        self.assertIn("CONFLICT", error)
        self.assertFalse((self.root / "changed/run_result.json").exists())
        self.assertFalse((self.root / "changed/validation_report.json").exists())


if __name__ == "__main__":
    unittest.main()
