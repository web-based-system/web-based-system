"""파일이 평가 중 교체돼도 읽지 않은 바이트의 SHA를 성공 근거로 쓰지 않는다."""

import json
from pathlib import Path
import tempfile
import unittest

from contracts.step2 import ProjectError, file_sha256
from evaluation.step2_metrics import evaluate
from scripts.make_step2_mock_fixture import create_fixture


class Step2EvaluationInputIntegrityTests(unittest.TestCase):
    def fixture(self, root):
        fixture = create_fixture(root / "fixture")
        config = json.loads((fixture / "config.json").read_text(encoding="utf-8"))
        inputs = {"preparation_dir": fixture / "preparation", "predictions": fixture / "before_predictions.jsonl",
                  "memory_bank": fixture / "before_bank.json"}
        paths = {"metadata": fixture / "preparation/data_preparation.json",
                 "selection": fixture / "preparation/memory_selection.csv",
                 "labels": fixture / "preparation/evaluation_labels.csv",
                 "eval_sets": fixture / "preparation/eval_sets.json",
                 "predictions": inputs["predictions"], "memory_bank": inputs["memory_bank"]}
        return config, inputs, paths

    def test_unchanged_inputs_record_the_bytes_used_for_evaluation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, inputs, paths = self.fixture(root)
            expected = {name: file_sha256(path) for name, path in paths.items()}
            result = evaluate(config, inputs, root / "output")
            report = json.loads((root / "output/metrics/evaluation_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["input_sha256"], expected)
            self.assertEqual(expected, {name: file_sha256(path) for name, path in paths.items()})
            self.assertEqual(result["metadata"]["prediction_rows"], 2)

    def test_each_consumed_input_changed_after_read_is_rejected_before_output(self):
        for name in ("metadata", "selection", "labels", "eval_sets", "predictions", "memory_bank"):
            with self.subTest(input=name), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                config, inputs, paths = self.fixture(root)
                def replace_after_read(event):
                    if event["stage"] == "calculate_metrics":
                        paths[name].write_bytes(b"replaced after the evaluator read this input")
                with self.assertRaises(ProjectError) as caught:
                    evaluate(config, inputs, root / "output", replace_after_read)
                self.assertEqual(caught.exception.code, "CONFLICT")
                self.assertIn(name, caught.exception.details["changed_inputs"])
                self.assertFalse((root / "output").exists())

    def test_missing_input_after_read_is_a_structured_conflict(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, inputs, paths = self.fixture(root)
            def remove_after_read(event):
                if event["stage"] == "calculate_metrics":
                    paths["predictions"].unlink()
            with self.assertRaises(ProjectError) as caught:
                evaluate(config, inputs, root / "output", remove_after_read)
            self.assertEqual(caught.exception.code, "CONFLICT")
            self.assertFalse((root / "output").exists())

    def test_final_callback_cannot_change_input_and_still_return_success(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, inputs, paths = self.fixture(root)
            def replace_at_completion(event):
                if event["stage"] == "evaluate_complete":
                    paths["predictions"].write_bytes(b"changed in the last progress callback")
            with self.assertRaises(ProjectError) as caught:
                evaluate(config, inputs, root / "output", replace_at_completion)
            self.assertEqual(caught.exception.code, "CONFLICT")
            self.assertIn("predictions", caught.exception.details["changed_inputs"])

    def test_missing_or_directory_inputs_are_structured_invalid_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, inputs, _ = self.fixture(root)
            for name, value in (("predictions", root / "missing.jsonl"), ("memory_bank", root)):
                with self.subTest(input=name):
                    with self.assertRaises(ProjectError) as caught:
                        evaluate(config, {**inputs, name: value}, root / "output")
                    self.assertEqual(caught.exception.code, "INVALID_CONFIG")
            self.assertFalse((root / "output").exists())


if __name__ == "__main__":
    unittest.main()
