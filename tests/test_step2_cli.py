"""실제 형제 모듈을 거친 CLI 왕복과 불변 파일/연구-모의 구분을 확인한다."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from contracts.step2 import ProjectError, ensure_new_files, validate_config, write_json
from scripts.a_step2 import main
from scripts.make_step2_mock_fixture import create_fixture
from data_pipeline.step2_seed import prepare_seed_data


class LocalStep2CliTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.fixture = create_fixture(self.root / "mock fixture")

    def call(self, command, output, *extra):
        args = [command, "--config", str(self.fixture / "config.json"), "--preparation-dir", str(self.fixture / "preparation"), "--output-dir", str(self.root / output), *map(str, extra)]
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(args)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_bank_and_exact_nearest_prediction_commands(self):
        self.assertEqual(self.call("validate-bank", "bank", "--bank", self.fixture / "before_bank.json")[0], 0)
        code, _, _ = self.call("validate-predictions", "pred", "--bank", self.fixture / "before_bank.json", "--predictions", self.fixture / "before_predictions.jsonl", "--query-features", self.fixture / "query_features.json")
        self.assertEqual(code, 0)
        report = json.loads((self.root / "pred/validation_report.json").read_text(encoding="utf-8"))
        self.assertTrue(report["nearest_neighbors_recomputed"])
        self.assertEqual(report["run_mode"], "mock")

    def test_evaluate_command_joins_real_fixture_validators(self):
        code, stdout, _ = self.call("evaluate", "eval", "--bank", self.fixture / "before_bank.json", "--predictions", self.fixture / "before_predictions.jsonl")
        self.assertEqual(code, 0)
        self.assertTrue((self.root / "eval/metrics/metrics.csv").is_file())
        self.assertEqual(json.loads(stdout)["metadata"]["prediction_rows"], 2)

    def test_m1_preserves_both_snapshots_and_checks_actual_tensors(self):
        extra = []
        for flag, name in (("before-bank", "before_bank.json"), ("after-bank", "after_bank.json"), ("before-predictions", "before_predictions.jsonl"), ("after-predictions", "after_predictions.jsonl"), ("before-checkpoint", "before_checkpoint.pt"), ("after-checkpoint", "after_checkpoint.pt")):
            extra.extend(["--" + flag, self.fixture / name])
        code, _, error = self.call("verify-m1", "m1", *extra)
        self.assertEqual(code, 0, error)
        report = json.loads((self.root / "m1/validation_report.json").read_text(encoding="utf-8"))
        self.assertTrue(report["cnn_state"]["state_dict_equal"])
        for label in ("before_predictions.jsonl", "after_predictions.jsonl"):
            self.assertEqual((self.root / "m1/evidence" / label).read_bytes(), (self.fixture / label).read_bytes())

    def test_overwrite_and_changed_preparation_fail(self):
        args = ("--bank", self.fixture / "before_bank.json")
        self.assertEqual(self.call("validate-bank", "bank", *args)[0], 0)
        before = (self.root / "bank/validation_report.json").read_bytes()
        self.assertEqual(self.call("validate-bank", "bank", *args)[0], 1)
        self.assertEqual((self.root / "bank/validation_report.json").read_bytes(), before)
        path = self.fixture / "preparation/memory_selection.csv"
        path.write_bytes(path.read_bytes() + b"tampered\n")
        self.assertEqual(self.call("validate-bank", "tampered", *args)[0], 1)

    def test_bad_probabilities_do_not_create_success_report(self):
        path = self.fixture / "before_predictions.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        rows[0]["combined_probs"][0] += 0.1
        path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
        code, _, _ = self.call("validate-predictions", "bad", "--bank", self.fixture / "before_bank.json", "--predictions", path)
        self.assertEqual(code, 1)
        self.assertFalse((self.root / "bad/run_result.json").exists())

    def test_configured_wrong_prediction_context_is_rejected(self):
        path = self.fixture / "config.json"
        original = json.loads(path.read_text(encoding="utf-8"))
        for index, field in enumerate(("experiment_id", "model_id", "checkpoint_id", "memory_bank_id", "feature_pipeline_id")):
            path.write_text(json.dumps({**original, field: "wrong_resource"}), encoding="utf-8")
            code, _, _ = self.call("validate-predictions", f"wrong{index}", "--bank", self.fixture / "before_bank.json", "--predictions", self.fixture / "before_predictions.jsonl")
            self.assertEqual(code, 1, field)
            self.assertFalse((self.root / f"wrong{index}/validation_report.json").exists())

    def test_missing_hash_map_is_not_silently_ignored(self):
        path = self.fixture / "preparation/data_preparation.json"
        metadata = json.loads(path.read_text(encoding="utf-8"))
        metadata["output_hashes"] = {}
        path.write_text(json.dumps(metadata), encoding="utf-8")
        code, _, _ = self.call("validate-bank", "nohash", "--bank", self.fixture / "before_bank.json")
        self.assertEqual(code, 1)
        self.assertFalse((self.root / "nohash/run_result.json").exists())


class SharedContractTests(unittest.TestCase):
    def test_strict_seed_and_research_override(self):
        base = {"schema_version": "1.1", "run_mode": "research", "dataset_id": "cifar10", "dataset_version": "v1", "seed": 21, "scenario": "S1"}
        for changes in ({"seed": True}, {"seed": 21.0}, {"seed": "21"}, {"memory_base_per_class": 100}, {"schema_version": "1.0"}):
            with self.assertRaises(ProjectError):
                validate_config({**base, **changes})

    def test_path_escape_and_existing_json_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(ProjectError):
                ensure_new_files(root, ["../escape.json"])
            write_json(root / "one.json", {"value": 1})
            with self.assertRaises(ProjectError):
                write_json(root / "one.json", {"value": 2})
            self.assertEqual(json.loads((root / "one.json").read_text())["value"], 1)


class SeedOutputGuardTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data = self.root / "source"
        (self.data / "raw").mkdir(parents=True)
        self.config = {"schema_version": "1.1", "run_mode": "research", "dataset_id": "cifar10", "dataset_version": "v1", "seed": 42, "scenario": "S1"}

    def test_raw_and_source_output_are_protected(self):
        for output in (self.data, self.data / "raw", self.data / "raw/child"):
            with self.assertRaises(ProjectError):
                prepare_seed_data(self.config, {"data_dir": self.data}, output)

    def test_file_or_nonempty_output_are_protected(self):
        file = self.root / "file"
        file.write_text("preserve")
        folder = self.root / "folder"
        folder.mkdir()
        (folder / "keep").write_text("preserve")
        for output in (file, folder):
            with self.assertRaises(ProjectError):
                prepare_seed_data(self.config, {"data_dir": self.data}, output)
        self.assertEqual(file.read_text(), "preserve")
        self.assertEqual((folder / "keep").read_text(), "preserve")

    def test_missing_raw_does_not_download(self):
        with self.assertRaises(ProjectError) as caught:
            prepare_seed_data(self.config, {"data_dir": self.root / "missing"}, self.root / "output")
        self.assertEqual(caught.exception.code, "NOT_FOUND")
        self.assertFalse((self.root / "output").exists())


if __name__ == "__main__":
    unittest.main()
