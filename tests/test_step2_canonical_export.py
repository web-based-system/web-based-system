"""B 공통 파일 프로필을 A의 기존 전체 코호트 검사에 연결한다.

모델은 작은 합성 fixture다. 실제 B 학습이나 전달 아티팩트를 재검증했다는
뜻은 아니며, 외부 클래스명·전체 checkpoint·JSON bank 계약을 검사한다.
"""

import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from contracts.step2 import CLASS_NAMES, ProjectError, file_sha256
from evaluation.step2_backend_export import export_backend_predictions
from evaluation.step2_metrics import evaluate
from tests import test_step2_backend_export as fixture_module


class CanonicalExportTests(unittest.TestCase):
    def setUp(self):
        # TestCase 클래스를 전역 import하지 않아 기존8개 테스트를 중복 수집하지 않는다.
        self.fixture = fixture_module.BackendExportTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        fixture = self.fixture
        self.root = fixture.root
        self.config = {**fixture.config, "memory_selection_policy": "a_python_v1", "step": 950,
                       "bank_profile": "canonical_v1", "model_profile": "b_step2_base_cnn_v1"}
        metadata = copy.deepcopy(fixture.metadata)
        metadata["memory_selection_policy"] = "a_python_v1"
        metadata.pop("selection_policy", None)
        (fixture.prepared / "data_preparation.json").write_text(json.dumps(metadata), encoding="utf-8")
        self.code = fixture.backend / "base_cnn.py"
        self.code.write_text(fixture_module.MODEL_CODE.replace("SpecCNN", "BaseCNN"), encoding="utf-8")
        self.checkpoint = self.root / "b_base.pt"
        self.checkpoint_value = {
            "model_state_dict": fixture.net.state_dict(), "optimizer_state_dict": {},
            "rng_state": {"numpy": {"keys": [1, 2, 3]}, "torch_cpu": fixture.torch.get_rng_state()},
            "model_id": self.config["model_id"], "checkpoint_id": self.config["checkpoint_id"],
            "feature_pipeline_id": "feature_actual_b", "schema_version": "1.1", "run_mode": "mock",
            "step": 950, "phase": "base", "preparation_sha256": file_sha256(fixture.prepared / "data_preparation.json"),
            "config": {**self.config, "class_names": CLASS_NAMES["cifar10"]},
        }
        fixture.torch.save(self.checkpoint_value, self.checkpoint)
        with fixture.np.load(fixture.bank, allow_pickle=False) as source:
            entries = [{"sample_id": str(sid).replace("_train_", "_v1_train_"), "class_id": int(label),
                        "role": str(role), "feature_vector": vector.tolist()}
                       for sid, label, role, vector in zip(source["ids"], source["labels"], source["roles"], source["features"])]
        self.bank = {
            "schema_version": "1.1", "run_mode": "mock", "bank_id": "bank_actual_b_full",
            "feature_pipeline_id": "feature_actual_b", "class_names": CLASS_NAMES["cifar10"],
            "model_id": self.config["model_id"], "checkpoint_id": self.config["checkpoint_id"],
            "dataset_id": "cifar10", "dataset_version": "v1", "seed": 21, "scenario": "S1",
            "source_profile": "pipeline_v1", "memory_selection_policy": "a_python_v1",
            "neighbor_policy": "distance_sample_id_v1", "entries": entries,
            "checkpoint_sha256": file_sha256(self.checkpoint),
            "preparation_sha256": file_sha256(fixture.prepared / "data_preparation.json"),
        }
        self.bank_path = self.root / "b_full_bank.json"
        self.save_bank()
        self.inputs = {**fixture.inputs, "checkpoint": self.checkpoint, "bank": self.bank_path}

    def save_bank(self):
        self.bank_path.write_text(json.dumps(self.bank), encoding="utf-8")

    def export(self, name="exported", **config):
        return export_backend_predictions({**self.config, **config}, self.inputs, self.root / name)

    def read_rows(self, name="exported"):
        return [json.loads(line) for line in (self.root / name / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]

    def test_full_checkpoint_json_bank_ids_precision_and_existing_evaluate(self):
        before = {str(path): file_sha256(path) for path in (self.checkpoint, self.code, self.bank_path)}
        self.export()
        output = self.root / "exported"
        report = json.loads((output / "export_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["coverage"], {"forget": 2, "retain": 10, "validation": 2, "public_test": 2})
        self.assertTrue(report["team_neighbor_policy_compatible"])
        self.assertEqual(report["bank_profile"], "canonical_v1")
        self.assertEqual(report["model_profile"], "b_step2_base_cnn_v1")
        self.assertFalse(report["training_provenance_verified"])
        saved_bank = json.loads((output / "bank.json").read_text(encoding="utf-8"))
        self.assertEqual(saved_bank, self.bank)
        rows = self.read_rows()
        self.assertEqual(len(rows), 16)
        self.assertTrue(all(row["memory_bank_id"] == self.bank["bank_id"] and row["feature_pipeline_id"] == "feature_actual_b" for row in rows))
        self.assertTrue(any(abs(p-round(p,4)) > 1e-6 for row in rows for p in row["model_probs"]))
        self.assertEqual(before, {name: file_sha256(Path(name)) for name in before})
        evaluate(self.config, {"preparation_dir": self.fixture.prepared, "predictions": output / "predictions.jsonl",
                              "memory_bank": output / "bank.json"}, self.root / "evaluated")
        self.assertTrue((self.root / "evaluated/metrics/metrics.csv").is_file())

    def test_canonical_ties_ignore_bank_order_and_exclude_self(self):
        self.bank["entries"] = list(reversed(self.bank["entries"]))
        for entry in self.bank["entries"]:
            entry["feature_vector"] = [0.0] * 128
        self.save_bank()
        self.export()
        ids = sorted(entry["sample_id"] for entry in self.bank["entries"])
        for row in self.read_rows():
            self.assertEqual(row["neighbor_ids"], [sid for sid in ids if sid != row["sample_id"]][:5])
            self.assertEqual(row["neighbor_distances"], [1.0] * 5)

    def test_retain_only_preserves_cnn_and_explicit_source_bank_id(self):
        self.export("before")
        self.bank["entries"] = [entry for entry in self.bank["entries"] if entry["role"] == "base"]
        self.bank["bank_id"] = "bank_actual_b_retained"
        self.save_bank()
        self.export("after", memory_state="retain_only", phase="base", step=950)
        before = {row["sample_id"]: row for row in self.read_rows("before")}
        after = {row["sample_id"]: row for row in self.read_rows("after")}
        self.assertEqual({sid: row["model_probs"] for sid,row in before.items()}, {sid: row["model_probs"] for sid,row in after.items()})
        self.assertTrue(all(row["memory_bank_id"] == "bank_actual_b_retained" for row in after.values()))

    def test_canonical_source_hash_context_policy_and_preparation_mismatch_fail(self):
        original = copy.deepcopy(self.bank)
        for field, wrong in (("checkpoint_sha256", "0"*64), ("preparation_sha256", "0"*64),
                             ("model_id", "other_model"), ("checkpoint_id", "other_checkpoint"),
                             ("seed", 42), ("neighbor_policy", "backend_numpy_v1")):
            with self.subTest(field=field):
                self.bank = {**original, field: wrong}
                self.save_bank()
                with self.assertRaises(ProjectError):
                    self.export("bad_"+field)
                self.assertFalse((self.root / ("bad_"+field)).exists())
        self.bank = original
        self.save_bank()
        with (self.fixture.prepared / "sample_id_map.csv").open("ab") as stream:
            stream.write(b"\n")
        with self.assertRaises(ProjectError):
            self.export("bad_preparation")

    def test_full_checkpoint_metadata_must_match_source_bank(self):
        self.checkpoint_value["feature_pipeline_id"] = "other_feature"
        self.fixture.torch.save(self.checkpoint_value, self.checkpoint)
        self.bank["checkpoint_sha256"] = file_sha256(self.checkpoint)
        self.save_bank()
        with self.assertRaises(ProjectError) as caught:
            self.export()
        self.assertEqual(caught.exception.code, "CONFLICT")

    def test_explicit_profiles_and_supported_string_cohorts_are_required(self):
        for change in ({"bank_profile": "auto"}, {"model_profile": "BaseCNN"}, {"eval_sets": [{}]}, {"eval_sets": ["holdout"]}):
            with self.subTest(change=change), self.assertRaises(ProjectError):
                self.export(**change)
        self.assertFalse((self.root / "exported").exists())

    def test_checkpoint_phase_step_cannot_be_relabelled_but_m1_experiment_can_change(self):
        for change in ({"step": 0}, {"phase": "after_m1"}):
            with self.subTest(change=change), self.assertRaises(ProjectError) as caught:
                self.export(**change)
            self.assertEqual(caught.exception.code, "CONFLICT")
        self.export("new_m1_experiment", experiment_id="exp_new_m1_request")
        self.assertTrue(all(row["experiment_id"] == "exp_new_m1_request" for row in self.read_rows("new_m1_experiment")))
        self.checkpoint_value["step"] = 950.0
        self.fixture.torch.save(self.checkpoint_value, self.checkpoint)
        self.bank["checkpoint_sha256"] = file_sha256(self.checkpoint)
        self.save_bank()
        with self.assertRaises(ProjectError):
            self.export("bad_step_type")

    def test_checkpoint_common_config_must_match_preparation_and_defaults(self):
        original = copy.deepcopy(self.checkpoint_value["config"])
        for field, wrong in (("schema_version", "1.0"), ("run_mode", "research"),
                             ("dataset_id", "svhn"), ("dataset_version", "v2"), ("seed", 42), ("seed", 21.0),
                             ("scenario", "S2"), ("class_names", list(reversed(CLASS_NAMES["cifar10"]))),
                             ("memory_selection_policy", "backend_numpy_v1"), ("source_profile", "lsy_step1")):
            with self.subTest(field=field):
                self.checkpoint_value["config"] = {**original, field: wrong}
                self.fixture.torch.save(self.checkpoint_value, self.checkpoint)
                self.bank["checkpoint_sha256"] = file_sha256(self.checkpoint)
                self.save_bank()
                with self.assertRaises(ProjectError) as caught:
                    self.export("bad_config_"+field)
                self.assertEqual(caught.exception.code, "CONFLICT")
        self.checkpoint_value["config"] = original
        del self.checkpoint_value["config"]["source_profile"]
        del self.checkpoint_value["config"]["memory_selection_policy"]
        self.fixture.torch.save(self.checkpoint_value, self.checkpoint)
        self.bank["checkpoint_sha256"] = file_sha256(self.checkpoint)
        self.save_bank()
        self.export("default_config_profiles")

    def test_input_mutation_or_deletion_after_nearest_validation_is_rejected(self):
        import evaluation.step2_backend_export as exporter
        original_validator = exporter.validate_prediction_records
        original_bytes = self.bank_path.read_bytes()
        for action in ("mutate", "delete"):
            with self.subTest(action=action):
                self.bank_path.write_bytes(original_bytes)
                def validate_then_change(*args, **kwargs):
                    result = original_validator(*args, **kwargs)
                    if action == "mutate":
                        self.bank_path.write_bytes(original_bytes+b"\n")
                    else:
                        self.bank_path.unlink()
                    return result
                with patch.object(exporter, "validate_prediction_records", side_effect=validate_then_change):
                    with self.assertRaises(ProjectError) as caught:
                        self.export("changed_"+action)
                self.assertEqual(caught.exception.code, "CONFLICT")
                self.assertFalse((self.root / ("changed_"+action)).exists())


if __name__ == "__main__":
    unittest.main()
