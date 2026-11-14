"""실제 backend 배열 계약을 모의 크기로 만들어 변환·오염 거절을 검사한다."""

import csv
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from contracts.step2 import CLASS_NAMES, ProjectError, validate_config
from evaluation.step2_backend import evaluate_backend, read_backend_bank
from evaluation.step2_validation import validate_memory_bank, validate_prediction_records


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class BackendArtifactImportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.prepared = self.root / "prepared"
        self.prepared.mkdir()
        self.config = {
            "schema_version": "1.1", "run_mode": "mock", "operation": "evaluate",
            "dataset_id": "cifar10", "dataset_version": "v1", "seed": 21, "scenario": "S1",
            "memory_selection_policy": "backend_numpy_v1", "backend_phase": "before",
            "experiment_id": "exp_fixture", "model_id": "model_fixture", "checkpoint_id": "ckpt_fixture",
            "memory_base_per_class": 1, "memory_episode_count": 2,
        }
        self.rows = []
        self.labels = []
        self.selection = []
        self.deletion = []
        self.eval_sets = {name: [] for name in ("forget", "retain", "validation", "public_test", "holdout")}
        for index in range(10):
            self.add_sample("retain", "train", index, index, "base")
        self.add_sample("forget", "train", 10, 3, "episode")
        self.add_sample("forget", "train", 11, 7, "episode")
        self.add_sample("validation", "train", 20, 0)
        self.add_sample("validation", "train", 21, 1)
        self.add_sample("public_test", "test", 0, 0)
        self.add_sample("public_test", "test", 1, 1)
        self.add_sample("holdout", "test", 2, None)
        self.add_sample("holdout", "test", 3, None)
        self.metadata = {key: value for key, value in self.config.items() if key in ("schema_version", "run_mode", "dataset_id", "dataset_version", "seed", "scenario", "memory_selection_policy")}
        self.metadata["class_names"] = list(CLASS_NAMES["cifar10"])
        write_csv(self.prepared / "sample_id_map.csv", ["sample_id", "source_sample_id", "dataset_id", "dataset_version", "source_split", "source_index", "split"], self.rows)
        write_csv(self.prepared / "memory_selection.csv", ["sample_id", "class_id", "role"], self.selection)
        write_csv(self.prepared / "deletion_manifest.csv", ["sample_id", "role"], self.deletion)
        write_csv(self.prepared / "evaluation_labels.csv", ["eval_set", "sample_id", "label"], self.labels)
        (self.prepared / "eval_sets.json").write_text(json.dumps(self.eval_sets), encoding="utf-8")
        self.refresh_hashes()
        self.checkpoint = self.root / "base.pt"
        torch.save({"weight": torch.tensor([1.0, 2.0])}, self.checkpoint)
        self.bank_path = self.root / "bank.npz"
        self.bank_arrays = {
            "ids": np.array([row["source_sample_id"] for row in self.rows[:12]]),
            "labels": np.array([int(row["class_id"]) for row in self.selection], dtype=np.int64),
            "roles": np.array([row["role"] for row in self.selection]),
            "features": np.random.default_rng(21).random((12, 128), dtype=np.float32),
        }
        self.save_bank()
        self.prediction_path = self.root / "predictions.npz"
        self.prediction_arrays = {}
        for prefix, cohort in (("episode", "forget"), ("public_test", "public_test")):
            ids = self.eval_sets[cohort]
            labels = [next(row["label"] for row in self.labels if row["sample_id"] == sid) for sid in ids]
            cnn = np.full((len(ids), 10), .3 / 9, dtype=np.float64)
            knn = np.zeros((len(ids), 10), dtype=np.float64)
            for i, label in enumerate(labels):
                cnn[i, label] = .7
                knn[i, label] = 1.0
            self.prediction_arrays[prefix + "_ids"] = np.array([next(row["source_sample_id"] for row in self.rows if row["sample_id"] == sid) for sid in ids])
            self.prediction_arrays[prefix + "_labels"] = np.array(labels, dtype=np.int64)
            for phase in ("before", "after"):
                self.prediction_arrays[prefix + "_" + phase + "_cnn"] = cnn.copy()
                self.prediction_arrays[prefix + "_" + phase + "_knn"] = knn.copy()
                self.prediction_arrays[prefix + "_" + phase + "_combined"] = .8 * cnn + .2 * knn
        self.save_predictions()
        self.inputs = {"preparation_dir": self.prepared, "bank": self.bank_path, "checkpoint": self.checkpoint, "predictions": self.prediction_path}

    def add_sample(self, cohort, source_split, index, label, role=None):
        canonical = f"cifar10_v1_{source_split}_{index:06d}"
        self.rows.append({"sample_id": canonical, "source_sample_id": f"cifar10_{source_split}_{index:06d}", "dataset_id": "cifar10", "dataset_version": "v1", "source_split": source_split, "source_index": index, "split": "train" if cohort in ("forget", "retain") else cohort})
        self.eval_sets[cohort].append(canonical)
        if label is not None:
            self.labels.append({"eval_set": cohort, "sample_id": canonical, "label": label})
        if role is not None:
            self.selection.append({"sample_id": canonical, "class_id": label, "role": role})
            self.deletion.append({"sample_id": canonical, "role": role})

    def refresh_hashes(self):
        names = ("sample_id_map.csv", "memory_selection.csv", "deletion_manifest.csv", "evaluation_labels.csv", "eval_sets.json")
        self.metadata["output_hashes"] = {name: hashlib.sha256((self.prepared / name).read_bytes()).hexdigest() for name in names}
        (self.prepared / "data_preparation.json").write_text(json.dumps(self.metadata), encoding="utf-8")

    def save_bank(self):
        np.savez(self.bank_path, **self.bank_arrays)

    def save_predictions(self):
        np.savez(self.prediction_path, **self.prediction_arrays)

    def read_bank(self, config=None, retained_only=False):
        return read_backend_bank(config or self.config, self.prepared, self.bank_path, checkpoint_path=self.checkpoint, retained_only=retained_only)

    def evaluate(self, config=None):
        return evaluate_backend(config or self.config, self.inputs, self.root / "output")

    def test_source_ids_become_explicit_canonical_and_resource_ids_bind_bytes(self):
        bank = self.read_bank()
        self.assertEqual(bank["bank_id"], "bank_" + hashlib.sha256(self.bank_path.read_bytes()).hexdigest()[:16])
        self.assertEqual(bank["feature_pipeline_id"], "feature_" + hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()[:16])
        self.assertEqual([entry["sample_id"] for entry in bank["entries"]], [row["sample_id"] for row in self.selection])
        self.assertFalse(bank["features_source_provenance_verified"])

    def test_probabilities_evaluate_by_id_and_do_not_claim_nearest_or_full_scope(self):
        original_hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (self.bank_path, self.prediction_path, self.checkpoint)}
        result = self.evaluate()
        self.assertEqual(len(result["artifacts"]), 4)
        report = json.loads((self.root / "output/backend_evaluation_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["scope"], "probability_artifact_validation")
        self.assertEqual(report["available_cohorts"], ["forget", "public_test"])
        self.assertEqual(report["omitted_cohorts"], ["retain", "validation"])
        self.assertFalse(report["nearest_neighbors_recomputed"])
        self.assertIsNone(report["neighbor_votes_valid"])
        self.assertTrue(report["formal_checks"]["S2-06"].startswith("BLOCKED"))
        with (self.root / "output/metrics/metrics.csv").open(encoding="utf-8", newline="") as file:
            metrics = list(csv.DictReader(file))
        loss = next(row for row in metrics if row["eval_set"] == "forget" and row["prediction_type"] == "model" and row["metric_name"] == "cross_entropy")
        self.assertAlmostEqual(float(loss["value"]), -math.log(.7))
        rows = [json.loads(line) for line in (self.root / "output/probability_records.jsonl").read_text(encoding="utf-8").splitlines()]
        with self.assertRaises(ProjectError):
            validate_prediction_records(rows, self.read_bank())
        self.assertEqual(original_hashes, {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in original_hashes})

    def test_after_requires_retained_bank_and_preserves_feature_identity(self):
        full = self.read_bank()
        self.bank_arrays = {key: array[:10] for key, array in self.bank_arrays.items()}
        self.save_bank()
        after = self.read_bank({**self.config, "backend_phase": "after", "memory_state": "retain_only"}, retained_only=True)
        self.assertNotEqual(full["bank_id"], after["bank_id"])
        self.assertEqual(full["feature_pipeline_id"], after["feature_pipeline_id"])
        self.evaluate({**self.config, "backend_phase": "after", "memory_state": "retain_only"})

    def test_policy_or_source_profile_mismatch_is_rejected(self):
        for change in ({"memory_selection_policy": "a_python_v1"}, {"source_profile": "lsy_step1"}):
            with self.subTest(change=change), self.assertRaises(ProjectError):
                self.read_bank({**self.config, **change})

    def test_omitted_policy_still_binds_default_in_cli_and_direct_bank_validator(self):
        from scripts.a_step2 import validate_preparation
        bank = self.read_bank()
        config_without_policy = validate_config({key: value for key, value in self.config.items() if key != "memory_selection_policy"})
        # 키 생략은 backend 준비 자료의 정책을 암묵적으로 채택하는 것이 아니다.
        # 키가 없으면 기존 A 정책이므로 명시적 backend 자료와 충돌해야 한다.
        with self.assertRaises(ProjectError):
            validate_preparation(config_without_policy, self.prepared)
        with self.assertRaises(ProjectError):
            validate_memory_bank(bank, self.selection, config=config_without_policy)

    def test_preparation_file_tamper_and_missing_hash_are_rejected(self):
        with (self.prepared / "memory_selection.csv").open("a", encoding="utf-8") as file:
            file.write("tampered\n")
        with self.assertRaises(ProjectError):
            self.read_bank()
        self.metadata["output_hashes"].pop("sample_id_map.csv")
        (self.prepared / "data_preparation.json").write_text(json.dumps(self.metadata), encoding="utf-8")
        with self.assertRaises(ProjectError):
            self.read_bank()

    def test_bank_shapes_dtypes_roles_features_and_extra_keys_are_rejected(self):
        changes = [
            {"features": np.zeros((12, 127), dtype=np.float32)},
            {"features": np.zeros((12, 128), dtype=np.int64)},
            {"features": np.full((12, 128), np.nan, dtype=np.float32)},
            {"labels": np.zeros((12, 1), dtype=np.int64)},
            {"labels": np.zeros(12, dtype=np.float64)},
            {"roles": np.array(["unknown"] * 12)}, {"extra": np.zeros(1)},
        ]
        original = self.bank_arrays.copy()
        for change in changes:
            with self.subTest(fields=list(change)):
                self.bank_arrays = {**original, **change}
                self.save_bank()
                with self.assertRaises(ProjectError):
                    self.read_bank()

    def test_object_npz_and_unreadable_tensor_checkpoint_are_rejected(self):
        self.bank_arrays["ids"] = np.array([object()] * 12, dtype=object)
        self.save_bank()
        with self.assertRaises(ProjectError):
            self.read_bank()
        torch.save({"weight": "not a tensor"}, self.checkpoint)
        with self.assertRaises(ProjectError):
            self.read_bank()

    def test_cross_dataset_and_duplicate_alias_ids_are_rejected(self):
        original = self.bank_arrays["ids"].astype("U64")
        for first in ("svhn_train_000000", "cifar10_v1_train_000001"):
            self.bank_arrays["ids"] = original.copy()
            self.bank_arrays["ids"][0] = first
            self.save_bank()
            with self.subTest(first=first), self.assertRaises(ProjectError):
                self.read_bank()

    def test_resource_id_memory_state_and_checkpoint_context_are_bound(self):
        for change in ({"memory_bank_id": "bank_wrong"}, {"feature_pipeline_id": "feature_wrong"}, {"memory_state": "retain_only"}):
            with self.subTest(change=change), self.assertRaises(ProjectError):
                self.read_bank({**self.config, **change})
        for field in ("experiment_id", "model_id", "checkpoint_id"):
            with self.subTest(field=field), self.assertRaises(ProjectError):
                self.evaluate({**self.config, field: ""})

    def test_missing_cohort_rows_and_requested_full_scope_are_rejected(self):
        original = {key: array.copy() for key, array in self.prediction_arrays.items()}
        self.prediction_arrays = {key: array[:1] if key.startswith("episode_") else array for key, array in original.items()}
        self.save_predictions()
        with self.assertRaises(ProjectError):
            self.evaluate()
        self.prediction_arrays = original
        self.save_predictions()
        with self.assertRaises(ProjectError):
            self.evaluate({**self.config, "eval_sets": ["forget", "retain", "validation", "public_test"]})
        self.assertFalse((self.root / "output").exists())

    def test_predictions_validate_every_phase_formula_labels_and_unknown_keys(self):
        changes = [
            {"episode_before_cnn": np.zeros((2, 10))},
            {"episode_after_knn": np.full((2, 10), np.inf)},
            {"episode_after_combined": np.full((2, 10), .1)},
            {"episode_labels": np.array([0, 0])},
            {"holdout_ids": np.array(["cifar10_test_000002"])},
            {"episode_middle_cnn": np.zeros((2, 10))},
        ]
        original = {key: array.copy() for key, array in self.prediction_arrays.items()}
        for change in changes:
            with self.subTest(fields=list(change)):
                self.prediction_arrays = {**original, **change}
                self.save_predictions()
                with self.assertRaises(ProjectError):
                    self.evaluate()

    def test_other_phase_missing_or_changed_cnn_is_rejected(self):
        original = {key: array.copy() for key, array in self.prediction_arrays.items()}
        self.prediction_arrays.pop("episode_after_knn")
        self.save_predictions()
        with self.assertRaises(ProjectError):
            self.evaluate()
        self.prediction_arrays = original
        self.prediction_arrays["episode_after_cnn"] = self.prediction_arrays["episode_after_cnn"][:, ::-1].copy()
        self.prediction_arrays["episode_after_combined"] = .8 * self.prediction_arrays["episode_after_cnn"] + .2 * self.prediction_arrays["episode_after_knn"]
        self.save_predictions()
        with self.assertRaises(ProjectError):
            self.evaluate()

    def test_existing_output_is_not_overwritten(self):
        self.evaluate()
        output = self.root / "output"
        before = {p.relative_to(output).as_posix(): p.read_bytes() for p in output.rglob("*") if p.is_file()}
        with self.assertRaises(ProjectError):
            self.evaluate()
        self.assertEqual(before, {p.relative_to(output).as_posix(): p.read_bytes() for p in output.rglob("*") if p.is_file()})


if __name__ == "__main__":
    unittest.main()
