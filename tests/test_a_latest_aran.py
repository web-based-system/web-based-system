"""Regression checks for aran's standalone runner without downloading datasets."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from data_pipeline import split_dataset
from data_pipeline import verify_reproducibility as verifier

ROOT = Path(__file__).resolve().parents[1]


class LatestAranScriptTests(unittest.TestCase):
    def test_request_validation_supports_package_import(self):
        import importlib
        module = importlib.import_module("data_pipeline.validate_requests")
        self.assertTrue(callable(module.select_episode))

    def setUp(self):
        temporary_root = ROOT / ".test-tmp"
        temporary_root.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="latest-aran-", dir=temporary_root)
        self.root = Path(self.temp.name)
        self.source = self.root / "source project"
        (self.source / "data_pipeline").mkdir(parents=True)
        (self.source / "data/raw").mkdir(parents=True)
        self.output = self.root / "isolated output"
        self.output.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def manifest(self, seed, records=None):
        path = self.source / "data/manifests/dataset_manifest.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"configuration": {"seed": seed},
                                   "files": {"raw": records or []}}), encoding="utf-8")

    def test_recorded_seed_42_is_returned_after_hash_validation(self):
        raw = self.source / "data/raw/source.bin"
        raw.write_bytes(b"original")
        self.manifest(42, [{"path": "data/raw/source.bin",
                            "sha256": hashlib.sha256(raw.read_bytes()).hexdigest()}])
        with patch.object(verifier, "PROJECT_DIR", self.source), patch.object(verifier, "DATA_DIR", self.source / "data"):
            self.assertEqual(verifier.check_recorded_files(), 42)
            raw.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verifier.check_recorded_files()

    def test_missing_or_nonstandard_recorded_seed_is_rejected(self):
        for seed in (None, True, 21.0, "42", 7):
            self.manifest(seed)
            with self.subTest(seed=seed), patch.object(verifier, "DATA_DIR", self.source / "data"):
                with self.assertRaises(ValueError):
                    verifier.check_recorded_files()

    def test_real_subprocess_imports_fixture_and_preserves_raw_source_with_seed_42(self):
        fixture = """
import json
from pathlib import Path
SEED = 21
def main():
    assert RAW_DIR == Path({raw!r})
    assert DATA_DIR == Path({output!r}) / "data"
    assert PROJECT_DIR == Path({output!r})
    assert SEED == 42
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "result.json").write_text(json.dumps({{"seed": SEED, "raw": str(RAW_DIR)}}))
""".format(raw=str(self.source / "data/raw"), output=str(self.output))
        (self.source / "data_pipeline/split_dataset.py").write_text(fixture, encoding="utf-8")
        with patch.object(verifier, "PROJECT_DIR", self.source):
            verifier.run_script("split_dataset", self.output, 42)
        observed = json.loads((self.output / "data/result.json").read_text())
        self.assertEqual(observed["seed"], 42)
        self.assertEqual(list((self.source / "data/raw").iterdir()), [])

    def test_real_subprocess_rebinds_create_episode_output_paths(self):
        fixture = """
from pathlib import Path
def main():
    assert TRAIN_PATH == DATA_DIR / "labeled/train_labels.csv"
    assert MANIFEST_PATH == DATA_DIR / "manifests/split_manifest.csv"
    assert OUTPUT_PATH == DATA_DIR / "forget_requests.csv"
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text("temporary only")
"""
        (self.source / "data_pipeline/create_episode.py").write_text(fixture, encoding="utf-8")
        with patch.object(verifier, "PROJECT_DIR", self.source):
            verifier.run_script("create_episode", self.output, 21)
        self.assertEqual((self.output / "data/forget_requests.csv").read_text(), "temporary only")
        self.assertFalse((self.source / "data/forget_requests.csv").exists())

    def test_child_process_failure_is_not_reported_as_success(self):
        (self.source / "data_pipeline/split_dataset.py").write_text(
            "def main():\n    raise RuntimeError('fixture failure')\n", encoding="utf-8")
        original_run = subprocess.run
        with patch.object(verifier, "PROJECT_DIR", self.source), \
             patch.object(verifier.subprocess, "run", side_effect=lambda *args, **kwargs: original_run(
                 *args, capture_output=True, **kwargs)), \
             self.assertRaises(subprocess.CalledProcessError) as failure:
            verifier.run_script("split_dataset", self.output, 42)
        self.assertIn(b"fixture failure", failure.exception.stderr)

    def test_main_passes_recorded_seed_to_all_four_scripts(self):
        names = ("split_dataset", "create_episode", "validate_labels", "validate_requests")
        for name in names:
            (self.source / "data_pipeline" / (name + ".py")).touch()
        original_temp = tempfile.TemporaryDirectory
        with patch.object(verifier, "PROJECT_DIR", self.source), \
             patch.object(verifier, "RAW_DIR", self.source / "data/raw"), \
             patch.object(verifier, "check_recorded_files", return_value=42), \
             patch.object(verifier, "run_script") as run, \
             patch.object(verifier, "compare_files"), \
             patch.object(verifier.tempfile, "TemporaryDirectory",
                          side_effect=lambda **kwargs: original_temp(dir=self.root, **kwargs)):
            verifier.main()
        self.assertEqual([call.args[0] for call in run.call_args_list], list(names))
        self.assertTrue(all(call.args[2] == 42 for call in run.call_args_list))

    def test_runner_rejects_bad_seed_before_spawning(self):
        for seed in (True, 42.0, -1, 7):
            with self.subTest(seed=seed), patch.object(verifier.subprocess, "run") as run:
                with self.assertRaises(ValueError):
                    verifier.run_script("split_dataset", self.output, seed)
                run.assert_not_called()

    def test_split_cli_help_and_invalid_seed_work_without_loading_data(self):
        path = ROOT / "data_pipeline/split_dataset.py"
        help_result = subprocess.run([sys.executable, "-B", "-X", "utf8", str(path), "--help"],
                                     capture_output=True, text=True)
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        self.assertIn("--seed", help_result.stdout)
        invalid = subprocess.run([sys.executable, "-B", "-X", "utf8", str(path), "--seed", "7"],
                                 capture_output=True, text=True)
        self.assertEqual(invalid.returncode, 2)
        self.assertIn("invalid choice", invalid.stderr)

    def test_split_main_rejects_invalid_seed_before_dataset_import(self):
        for seed in (True, 21.0, 0):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                split_dataset.main(seed=seed)


if __name__ == "__main__":
    unittest.main()
