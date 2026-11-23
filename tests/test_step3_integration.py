"""공개 worker와 CLI의 여러 Reference·실행 예제·기존 준비 계약을 검증한다."""

import copy
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from contracts.step2 import ProjectError, file_sha256, write_csv
from contracts.step3 import load_preparation, validate_step3_config
from data_pipeline.step2_data import prepare_data
from data_pipeline.step3 import iter_plan_rows, load_schedule
from evaluation.step3 import evaluate
from scripts.make_step3_mock_fixture import make_fixture
from tests.test_step2_data import CONFIG, make_source
from tests.test_step3_metrics import make_metric_fixture

ROOT = Path(__file__).resolve().parents[1]


class Step3IntegrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="step3_integration_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_team_nested_evaluation_normalizes_and_conflict_is_rejected(self):
        cfg = {**CONFIG, "evaluation": {"reference_policy": "paired_original", "prediction_types": ["model"]}}
        validated = validate_step3_config(cfg)
        self.assertEqual(validated["reference_policy"], "paired_original")
        self.assertNotIn("reference_policy", cfg)
        cfg["reference_policy"] = "paired_finetuned"
        with self.assertRaises(ProjectError):
            validate_step3_config(cfg)

    def test_two_m2_reference_policies_have_separate_fixed_outputs(self):
        cfg, inputs, rows = make_metric_fixture(self.root)
        cfg.update(method="M2", reference_policy="paired_finetuned", extra_reference_policies=["paired_original"])
        original = copy.deepcopy(rows["reference"])
        original_context = dict(cfg["reference_context"], model_id="model_ref_original", checkpoint_id="ckpt_ref_original")
        for row in original:
            row.update(original_context)
            row["model_probs"] = [0.1] * 10
            row["knn_probs"] = [0.1] * 10
            row["combined_probs"] = [0.1] * 10
        path = self.root / "extra.json"
        path.write_text(json.dumps(original), encoding="utf-8")
        cfg["extra_reference_contexts"] = {"paired_original": original_context}
        inputs["extra_reference_predictions"] = {"paired_original": path}
        output = self.root / "evaluated"
        result = evaluate(cfg, inputs, output)
        index = json.loads((output / "reference_comparisons.json").read_text(encoding="utf-8"))
        self.assertEqual([row["reference_policy"] for row in index["comparisons"]], ["paired_finetuned", "paired_original"])
        def gap(relative):
            with (output / relative).open(encoding="utf-8", newline="") as stream:
                return next(float(row["value"]) for row in csv.DictReader(stream)
                            if row["metric_name"] == "prediction_gap" and row["eval_set"] == "forget" and row["prediction_type"] == "model")
        self.assertNotAlmostEqual(gap("metrics/metrics.csv"), gap("references/paired_original/metrics/metrics.csv"))
        self.assertEqual(result["cost"]["gradient_updates"], 0)
        self.assertTrue(all((output / item["path"]).is_file() for item in result["artifacts"]))

    def test_requested_extra_reference_cannot_be_silently_omitted(self):
        cfg, inputs, _ = make_metric_fixture(self.root)
        cfg.update(method="M2", reference_policy="paired_finetuned", extra_reference_policies=["paired_original"])
        with self.assertRaises(ProjectError):
            evaluate(cfg, inputs, self.root / "missing")
        self.assertFalse((self.root / "missing").exists())

    def test_shared_inputs_cannot_change_between_reference_policies(self):
        cfg, inputs, rows = make_metric_fixture(self.root)
        cfg.update(method="M2", reference_policy="paired_finetuned", extra_reference_policies=["paired_original"])
        cfg["extra_reference_contexts"] = {"paired_original": dict(cfg["reference_context"])}
        inputs["extra_reference_predictions"] = {"paired_original": inputs["reference_predictions"]}
        from evaluation import step3_metrics
        original = step3_metrics.evaluate
        calls = 0
        def mutate_between_policies(*args, **kwargs):
            nonlocal calls
            result = original(*args, **kwargs)
            calls += 1
            if calls == 1:
                path = Path(inputs["after_predictions"])
                path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            return result
        with patch.object(step3_metrics, "evaluate", side_effect=mutate_between_policies):
            with self.assertRaises(ProjectError):
                evaluate(cfg, inputs, self.root / "changed_between_policies")

    def test_preparation_changes_after_initial_hash_verification_are_rejected(self):
        cfg, inputs, _ = make_metric_fixture(self.root)
        from contracts import step3
        original_verify = step3.verify_artifact_hashes
        calls = 0
        def mutate_after_verification(root, metadata, names):
            nonlocal calls
            original_verify(root, metadata, names)
            calls += 1
            if calls == 1:
                path = Path(root) / "eval_sets.json"
                path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        with patch.object(step3, "verify_artifact_hashes", side_effect=mutate_after_verification):
            with self.assertRaises(ProjectError):
                load_preparation(cfg, inputs["preparation_dir"])

    def test_research_preparation_cannot_reduce_memory_and_rehash_it(self):
        source, prepared = self.root / "source", self.root / "prepared"
        make_source(source)
        cfg = {**CONFIG, "run_mode": "research"}
        prepare_data(cfg, {"data_dir": source}, prepared)
        path = prepared / "memory_selection.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        write_path = self.root / "one.csv"
        write_csv(write_path, rows[:1], ["sample_id", "class_id", "role"])
        path.write_bytes(write_path.read_bytes())
        metadata_path = prepared / "data_preparation.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["output_hashes"][path.name] = file_sha256(path)
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaises(ProjectError):
            load_preparation(cfg, prepared)

    def test_all_cli_operations_and_extra_reference_from_generated_mock(self):
        fixture = make_fixture(self.root / "fixture")
        cfg, prepared = fixture["config"], fixture["preparation_dir"]
        env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
        def cli(command, output, *args, expected=0):
            result = subprocess.run([sys.executable, "-B", "-X", "utf8", str(ROOT / "scripts/a_step3.py"), command,
                                     "--config", cfg, "--preparation-dir", prepared, "--output-dir", str(output), *map(str, args)],
                                    cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", timeout=45)
            self.assertEqual(result.returncode, expected, result.stderr)
            return result
        plan_dir, mia_dir = self.root / "plan", self.root / "mia"
        cli("build-schedule", plan_dir)
        cli("prepare-mia", mia_dir)
        schedule_path = plan_dir / "schedules/batch_schedule.json"
        # 합성 실행 로그는 mock에서만 만든다. 실제 학습 로그로 주장하지 않는다.
        exposure = self.root / "mock_exposure.csv"
        write_csv(exposure, list(iter_plan_rows(load_schedule(schedule_path), "early")), ["step", "batch_position", "sample_id", "role"])
        cli("validate-exposure", self.root / "checked", "--schedule", schedule_path,
            "--exposure-log", exposure, "--schedule-name", "early")
        fixture_root = Path(fixture["root"])
        output = self.root / "result"
        cli("evaluate", output, "--before-predictions", fixture_root / "before_predictions.jsonl",
            "--after-predictions", fixture_root / "after_predictions.jsonl", "--reference-predictions", fixture_root / "reference_predictions.jsonl",
            "--mia-samples", mia_dir / "mia/mia_samples.json", "--extra-reference-predictions",
            "paired_original=" + str(fixture_root / "reference_original_predictions.jsonl"))
        report = json.loads((output / "metrics/evaluation_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["coverage"], {"forget": 10, "retain": 100, "validation": 10, "public_test": 20})
        self.assertFalse(report["training_provenance_verified"])
        cli("build-schedule", plan_dir, expected=1)


if __name__ == "__main__":
    unittest.main()
