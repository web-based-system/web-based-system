"""팀 history.py의 실제 golden 순서와 NPZ/5열 로그 연결을 검사한다."""

import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from contracts.step2 import ProjectError, write_csv
from contracts.step3 import validate_step3_config
from data_pipeline.step3 import build_schedule, import_backend_schedule, iter_plan_rows, load_schedule, validate_exposure
from data_pipeline.step2_data import prepare_data
from tests.test_step2_data import CONFIG, make_source
from tests.test_step3_schedule import make_tiny_preparation


# main backend/history.make_batches @ c9d08379의 seed21 작은 입력을 실제
# 호출해 확보한 고정 결과다. 테스트에서 같은 알고리즘을 다시 작성하지 않는다.
GOLDEN = {
    "B_core": [[1, 0], [4, 6], [7, 5], [8, 3]],
    "B_fill": [[5, 2], [3, 7], [4, 9], [0, 8]],
    "E": [[10, 11], [10, 11], [11, 10], [10, 11]],
    "retain": [[1, 4], [9, 7]],
}
CONDITIONS = {"early": "early", "late": "late", "r_early": "reference_early", "r_late": "reference_late"}
FIELDS = ["condition", "step", "batch_set", "position", "sample_id"]


def sid(index, *, canonical=True):
    return f"cifar10_{'v1_' if canonical else ''}train_{index:06d}"


class Step3ScheduleCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="step3_schedule_compat_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.prepared = self.root / "prepared"
        config, self.sets = make_tiny_preparation(self.prepared)
        self.config = {**config, "schedule_profile": "backend_history_numpy_v1"}
        self.schedule_dir = self.root / "schedule"
        build_schedule(self.config, {"preparation_dir": self.prepared}, self.schedule_dir)
        self.schedule_path = self.schedule_dir / "schedules/batch_schedule.json"
        self.schedule = load_schedule(self.schedule_path)
        self.arrays = {name: np.array([[sid(i, canonical=False) for i in row] for row in rows]) for name, rows in GOLDEN.items()}
        self.bank_file = self.root / "batches.npz"
        np.savez(self.bank_file, **self.arrays)
        self.counter = 0

    def destination(self):
        self.counter += 1
        return self.root / ("result_" + str(self.counter))

    def import_batches(self, **config):
        return import_backend_schedule({**self.config, **config},
                                       {"preparation_dir": self.prepared, "batches": self.bank_file}, self.destination())

    def exposure_rows(self):
        rows = []
        for condition, plan_name in CONDITIONS.items():
            for entry in self.schedule["plans"][plan_name]:
                for position, sample_id in enumerate(self.schedule["groups"][entry["batch_group"]][entry["batch_index"]]):
                    rows.append({"condition": condition, "step": entry["step"], "batch_set": entry["batch_group"],
                                 "position": position, "sample_id": sample_id.replace("_v1_", "_")})
        return rows

    def validate_log(self, rows, name="early", **config):
        path = self.root / "backend_exposure.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        output = self.destination()
        validate_exposure({**self.config, "operation": "evaluate", "exposure_profile": "backend_history_v1", "schedule_name": name, **config},
                          {"preparation_dir": self.prepared, "schedule": self.schedule_path, "exposure_log": path}, output)
        return json.loads((output / "schedules/exposure_validation.json").read_text(encoding="utf-8"))

    def test_backend_groups_equal_actual_team_golden_order(self):
        for name, expected in GOLDEN.items():
            canonical_name = "FT" if name == "retain" else name
            self.assertEqual(self.schedule["groups"][canonical_name], [[sid(i) for i in row] for row in expected])
        self.assertEqual(self.schedule["conditions"]["schedule_profile"], "backend_history_numpy_v1")

    def test_default_python_profile_output_is_unchanged_and_distinct(self):
        config = dict(self.config)
        del config["schedule_profile"]
        first, second = self.destination(), self.destination()
        build_schedule(config, {"preparation_dir": self.prepared}, first)
        build_schedule({**config, "exposure_profile": "a_v1"}, {"preparation_dir": self.prepared}, second)
        self.assertEqual((first / "schedules/batch_schedule.json").read_bytes(), (second / "schedules/batch_schedule.json").read_bytes())
        self.assertNotEqual(load_schedule(first / "schedules/batch_schedule.json")["groups"], self.schedule["groups"])

    def test_npz_source_alias_import_preserves_every_position(self):
        result = self.import_batches()
        output = self.root / "result_1"
        self.assertEqual(load_schedule(output / "schedules/batch_schedule.json"), self.schedule)
        report = json.loads((output / "schedules/backend_import_report.json").read_text(encoding="utf-8"))
        self.assertTrue(report["groups_exactly_reproduced"])
        self.assertFalse(report["training_execution_provenance_verified"])
        self.assertEqual(report["source_alias_ids"], 28)
        self.assertEqual(result["cost"]["gradient_updates"], 0)

    def test_import_requires_explicit_schedule_profile(self):
        config = dict(self.config)
        del config["schedule_profile"]
        with self.assertRaises(ProjectError):
            import_backend_schedule(config, {"preparation_dir": self.prepared, "batches": self.bank_file}, self.destination())
        for field in ("schedule_profile", "exposure_profile"):
            with self.assertRaises(ProjectError):
                validate_step3_config({**self.config, field: "automatic"})

    def test_npz_bad_shape_order_unknown_id_object_and_keys_fail(self):
        variants = []
        value = copy.deepcopy(self.arrays); value["B_core"] = value["B_core"][:, :1]; variants.append(value)
        value = copy.deepcopy(self.arrays); value["B_core"] = value["B_core"][::-1]; variants.append(value)
        value = copy.deepcopy(self.arrays); value["E"][0, 0] = sid(99, canonical=False); variants.append(value)
        value = copy.deepcopy(self.arrays); value["B_fill"] = value["B_fill"].astype(object); variants.append(value)
        value = copy.deepcopy(self.arrays); value["unknown"] = np.array([1]); variants.append(value)
        for arrays in variants:
            np.savez(self.bank_file, **arrays)
            with self.assertRaises(ProjectError):
                self.import_batches()

    def test_backend_log_validates_all_conditions_and_source_ids(self):
        report = self.validate_log(self.exposure_rows(), "reference_late")
        self.assertEqual(report["validated_conditions"], list(CONDITIONS))
        self.assertEqual(report["validated_artifact_rows"], 64)
        self.assertEqual(report["exposure_rows"], 16)
        self.assertEqual(report["backend_source_alias_rows"], 64)
        self.assertFalse(report["training_execution_provenance_verified"])

    def test_error_in_unselected_condition_is_not_ignored(self):
        rows = self.exposure_rows()
        rows[-1]["sample_id"] = sid(10, canonical=False)
        with self.assertRaises(ProjectError):
            self.validate_log(rows, "early")

    def test_backend_log_missing_condition_or_reordered_blocks_fails(self):
        rows = self.exposure_rows()
        for changed in (rows[:-1], rows[16:32] + rows[:16] + rows[32:]):
            with self.assertRaises(ProjectError):
                self.validate_log(changed)

    def test_wrong_batch_set_position_or_reference_episode_fails(self):
        for field, value in (("batch_set", "retain"), ("position", "01"), ("condition", "reference_early")):
            rows = self.exposure_rows(); rows[0][field] = value
            with self.assertRaises(ProjectError):
                self.validate_log(rows)

    def test_backend_file_cannot_be_claimed_as_ft_or_python_schedule(self):
        with self.assertRaises(ProjectError):
            self.validate_log(self.exposure_rows(), "finetune")
        with self.assertRaises(ProjectError):
            self.validate_log(self.exposure_rows(), schedule_profile="a_python_v1")

    def test_generic_a_log_still_works_for_declared_backend_schedule(self):
        path = self.root / "a_exposure.csv"
        write_csv(path, list(iter_plan_rows(self.schedule, "early")), ["step", "batch_position", "sample_id", "role"])
        validate_exposure({**self.config, "operation": "evaluate", "schedule_name": "early"},
                          {"preparation_dir": self.prepared, "schedule": self.schedule_path, "exposure_log": path}, self.destination())

    def test_backend_default_size_mock_keeps_actual_checkpoint_100(self):
        source, prepared = self.root / "full_source", self.root / "full_prepared"
        make_source(source)
        prepare_data(CONFIG, {"data_dir": source}, prepared)
        cfg = {**CONFIG, "operation": "build_schedule", "schedule_profile": "backend_history_numpy_v1"}
        output = self.destination()
        build_schedule(cfg, {"preparation_dir": prepared}, output)
        schedule = load_schedule(output / "schedules/batch_schedule.json")
        self.assertEqual(schedule["checkpoint_steps"], [0, 40, 100, 160, 200])
        self.assertEqual(len(schedule["plans"]["early"]), 200)


if __name__ == "__main__":
    unittest.main()
