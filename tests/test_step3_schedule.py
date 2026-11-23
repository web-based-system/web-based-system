"""배치 계획/실노출 대조의 계약 검사. 합성 로그는 실제 학습 증거가 아니다."""

import copy
import csv
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from contracts.step2 import CLASS_NAMES, ProjectError, file_sha256, sha256_json, write_csv, write_json
from data_pipeline.step2_data import SAMPLE_MAP_FIELDS, prepare_data
from data_pipeline.step3_schedule import build_schedule, iter_plan_rows, load_schedule, validate_exposure
from tests.test_step2_data import CONFIG, make_source


TINY_SIZES = {"batch_size": 2, "core_batches": 4, "fill_batches": 4,
              "episode_repeats": 4, "finetune_batches": 2}


def make_tiny_preparation(root, *, source_profile="pipeline_v1"):
    """모든 비Holdout 코호트를 포함하는 작은 stdlib fixture. 이미지/모델은 없다."""
    def sid(source, index):
        return f"cifar10_v1_{source}_{index:06d}"
    sets = {"retain": [sid("train", i) for i in range(10)],
            "forget": [sid("train", 10), sid("train", 11)],
            "validation": [sid("train", 12), sid("train", 13)],
            "public_test": [sid("test", 0), sid("test", 1)], "holdout": [sid("test", 2)]}
    maps, labels, selection, deletions = [], [], [], []
    for name, ids in sets.items():
        for sample_id in ids:
            _, _, source, index = sample_id.split("_")
            label = 3 if name in ("forget", "public_test") else int(index) % 10
            source_id = (f"cifar10-{source}-{int(index):05d}" if source_profile == "lsy_step1"
                         else f"cifar10_{source}_{int(index):06d}")
            maps.append({"sample_id": sample_id, "source_sample_id": source_id, "dataset_id": "cifar10",
                         "dataset_version": "v1", "source_split": source, "source_index": int(index),
                         "split": "train" if name in ("forget", "retain") else name})
            if name != "holdout":
                labels.append({"eval_set": name, "sample_id": sample_id, "label": label})
            if name in ("forget", "retain"):
                role = "episode" if name == "forget" else "base"
                selection.append({"sample_id": sample_id, "class_id": label, "role": role})
                deletions.append({"sample_id": sample_id, "role": role})
    root = Path(root)
    write_csv(root / "sample_id_map.csv", maps, SAMPLE_MAP_FIELDS)
    write_csv(root / "memory_selection.csv", selection, ["sample_id", "class_id", "role"])
    write_csv(root / "deletion_manifest.csv", deletions, ["sample_id", "role"])
    write_csv(root / "evaluation_labels.csv", labels, ["eval_set", "sample_id", "label"])
    write_json(root / "eval_sets.json", sets)
    config = {**CONFIG, "operation": "build_schedule", "schedule_sizes": copy.deepcopy(TINY_SIZES)}
    if source_profile != "pipeline_v1":
        config["source_profile"] = source_profile
    metadata = {key: value for key, value in config.items() if key not in ("schedule_sizes", "operation")}
    metadata.update({"operation": "prepare_data", "class_names": CLASS_NAMES["cifar10"],
                     "split_id": "split_tiny", "deletion_request_id": "del_tiny",
                     "output_hashes": {name: file_sha256(root / name) for name in
                                       ("sample_id_map.csv", "memory_selection.csv", "deletion_manifest.csv", "evaluation_labels.csv", "eval_sets.json")}})
    write_json(root / "data_preparation.json", metadata)
    return config, sets


class Step3ScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="step3_schedule_full_")
        cls.full_root = Path(cls.temporary.name)
        source = cls.full_root / "source"
        make_source(source)
        cls.research_prepared = cls.full_root / "prepared"
        prepare_data({**CONFIG, "run_mode": "research"}, {"data_dir": source}, cls.research_prepared)
        cls.research_config = {**CONFIG, "operation": "build_schedule", "run_mode": "research"}
        cls.research_result = build_schedule(cls.research_config, {"preparation_dir": cls.research_prepared}, cls.full_root / "schedule")
        cls.research_path = cls.full_root / "schedule/schedules/batch_schedule.json"
        cls.research_schedule = load_schedule(cls.research_path)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="step3_schedule_case_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.prepared = self.root / "prepared"
        self.config, self.sets = make_tiny_preparation(self.prepared)
        self.output = self.root / "schedule"
        build_schedule(self.config, {"preparation_dir": self.prepared}, self.output)
        self.path = self.output / "schedules/batch_schedule.json"
        self.schedule = load_schedule(self.path)

    def exposure(self, name="early", *, aliases=False):
        rows = list(iter_plan_rows(self.schedule, name))
        if aliases:
            for row in rows:
                row["sample_id"] = row["sample_id"].replace("_v1_", "_")
        path = self.root / "actual_mock_exposure.csv"
        write_csv(path, rows, ["step", "batch_position", "sample_id", "role"])
        return path, rows

    def validate(self, path, name="early", **changes):
        cfg = {**self.config, "operation": "evaluate", "schedule_name": name, **changes}
        return validate_exposure(cfg, {"preparation_dir": self.prepared, "schedule": self.path, "exposure_log": path}, self.root / "validation")

    def rewrite(self, path, rows):
        with Path(path).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["step", "batch_position", "sample_id", "role"])
            writer.writeheader()
            writer.writerows(rows)

    def test_research_counts_repeats_shared_order_and_checkpoints(self):
        schedule = self.research_schedule
        groups, plans = schedule["groups"], schedule["plans"]
        self.assertEqual({name: len(value) for name, value in groups.items()}, {"B_core": 160, "B_fill": 40, "E": 40, "FT": 50})
        episode = Counter(sid for batch in groups["E"] for sid in batch)
        self.assertEqual(len(episode), 500)
        self.assertEqual(set(episode.values()), {4})
        core = {sid for batch in groups["B_core"] for sid in batch}
        fill = {sid for batch in groups["B_fill"] for sid in batch}
        self.assertEqual((len(core), len(fill), len(core | fill), len(core & fill)), (8000, 2000, 9500, 500))
        self.assertFalse((core | fill) & set(episode))
        self.assertEqual([x["batch_group"] for x in plans["early"]], ["E"] * 40 + ["B_core"] * 160)
        self.assertEqual([x["batch_group"] for x in plans["late"]], ["B_core"] * 160 + ["E"] * 40)
        self.assertEqual(schedule["checkpoint_steps"], [0, 40, 100, 160, 200])
        self.assertEqual(len(plans["early"]), 200)
        self.assertEqual(schedule["plan_sha256"]["reference_early"], schedule["plan_sha256"]["replay_early"])
        self.assertEqual([x["step"] for x in plans["replay_late"]], list(range(161, 201)))
        for name in ("reference_early", "reference_late", "replay_early", "replay_late", "finetune"):
            self.assertFalse(any(row["role"] == "episode" for row in iter_plan_rows(schedule, name)))

    def test_schedule_deterministic_and_only_plan_files_are_created(self):
        repeat = self.root / "repeat"
        hashes = {p.name: file_sha256(p) for p in self.prepared.iterdir()}
        build_schedule(self.config, {"preparation_dir": self.prepared}, repeat)
        self.assertEqual(self.path.read_bytes(), (repeat / "schedules/batch_schedule.json").read_bytes())
        self.assertEqual(hashes, {p.name: file_sha256(p) for p in self.prepared.iterdir()})
        self.assertFalse(list(self.output.rglob("*exposure_log*")))
        report = json.loads((self.output / "schedules/schedule_report.json").read_text(encoding="utf-8"))
        self.assertFalse(report["actual_exposure_log_generated"])
        self.assertEqual(report["run_mode"], "mock")

    def test_valid_full_mock_log_and_explicit_source_aliases(self):
        path, rows = self.exposure(aliases=True)
        result = self.validate(path)
        self.assertTrue(result["metadata"]["all_rows_match"])
        report = json.loads((self.root / "validation/schedules/exposure_validation.json").read_text(encoding="utf-8"))
        self.assertEqual(report["source_alias_rows"], len(rows))
        self.assertFalse(report["training_execution_provenance_verified"])

    def test_missing_reordered_duplicate_and_wrong_role_log_rows_are_rejected(self):
        path, original = self.exposure()
        variations = [original[:-1], [original[1], original[0], *original[2:]], [original[0], original[0], *original[2:]],
                      [{**original[0], "role": "base"}, *original[1:]],
                      [{**original[0], "batch_position": True}, *original[1:]]]
        for rows in variations:
            with self.subTest(rows=rows[:2]):
                self.rewrite(path, rows)
                with self.assertRaises(ProjectError):
                    self.validate(path)

    def test_reference_rejects_episode_exposure_and_history_mismatch(self):
        path, rows = self.exposure("reference_late")
        rows[0]["sample_id"] = self.sets["forget"][0]
        rows[0]["role"] = "episode"
        self.rewrite(path, rows)
        with self.assertRaises(ProjectError):
            self.validate(path, "reference_late")
        self.rewrite(path, list(iter_plan_rows(self.schedule, "reference_late")))
        with self.assertRaises(ProjectError):
            self.validate(path, "reference_late", history="early")

    def test_tampered_schedule_and_rehashed_rogue_plan_are_rejected(self):
        path, _ = self.exposure()
        rogue = copy.deepcopy(self.schedule)
        rogue["groups"]["E"][0][0] = self.sets["holdout"][0]
        self.path.write_text(json.dumps(rogue), encoding="utf-8")
        with self.assertRaises(ProjectError):
            load_schedule(self.path)
        rogue["group_sha256"]["E"] = sha256_json(rogue["groups"]["E"])
        rogue["schedule_sha256"] = sha256_json({key: value for key, value in rogue.items() if key != "schedule_sha256"})
        self.path.write_text(json.dumps(rogue), encoding="utf-8")
        with self.assertRaises(ProjectError):
            self.validate(path)

    def test_research_override_and_impossible_mock_sizes_rejected(self):
        with self.assertRaises(ProjectError):
            build_schedule({**self.research_config, "schedule_sizes": {"batch_size": 50}}, {"preparation_dir": self.research_prepared}, self.root / "bad_research")
        for sizes in ({"batch_size": True}, {"core_batches": 1, "fill_batches": 1}, {"finetune_batches": 6}, {"unknown": 1}, {"fill_batches": 2}):
            with self.subTest(sizes=sizes), self.assertRaises(ProjectError):
                build_schedule({**self.config, "schedule_sizes": {**TINY_SIZES, **sizes}}, {"preparation_dir": self.prepared}, self.root / "bad_mock")

    def test_missing_log_and_nonfinite_schedule_are_structured_errors(self):
        with self.assertRaises(ProjectError):
            self.validate(self.root / "missing.csv")
        bad = copy.deepcopy(self.schedule)
        bad["untrusted_nan"] = float("nan")
        self.path.write_text(json.dumps(bad), encoding="utf-8")
        with self.assertRaises(ProjectError):
            load_schedule(self.path)

    def test_null_mock_sizes_and_mismatched_reference_steps_are_rejected(self):
        for sizes in (None, {**TINY_SIZES, "fill_batches": 2}):
            with self.subTest(sizes=sizes), self.assertRaises(ProjectError):
                build_schedule({**self.config, "schedule_sizes": sizes}, {"preparation_dir": self.prepared}, self.root / "null_sizes")
        lengths = {name: len(plan) for name, plan in self.schedule["plans"].items()}
        self.assertEqual([lengths[name] for name in ("early", "late", "reference_early", "reference_late")], [8] * 4)

    def test_rehashed_reference_with_episode_group_is_rejected_by_public_loader(self):
        rogue = copy.deepcopy(self.schedule)
        rogue["plans"]["reference_early"][0] = {"step": 1, "batch_group": "E", "batch_index": 0}
        rogue["plan_sha256"]["reference_early"] = sha256_json(rogue["plans"]["reference_early"])
        rogue["schedule_sha256"] = sha256_json({key: value for key, value in rogue.items() if key != "schedule_sha256"})
        self.path.write_text(json.dumps(rogue), encoding="utf-8")
        with self.assertRaises(ProjectError):
            load_schedule(self.path)
        with self.assertRaises(ProjectError):
            list(iter_plan_rows(rogue, "reference_early"))

    def test_rehashed_mock_cannot_claim_research_sizes_or_skip_save_points(self):
        research = copy.deepcopy(self.schedule)
        research["run_mode"] = research["conditions"]["run_mode"] = "research"
        changed_checkpoints = copy.deepcopy(self.research_schedule)
        changed_checkpoints["checkpoint_steps"] = [0, 200]
        for rogue in (research, changed_checkpoints):
            with self.subTest(mode=rogue["run_mode"]):
                rogue["schedule_sha256"] = sha256_json({key: value for key, value in rogue.items() if key != "schedule_sha256"})
                self.path.write_text(json.dumps(rogue), encoding="utf-8")
                with self.assertRaises(ProjectError):
                    load_schedule(self.path)

    def test_lsy_aliases_are_consumed_from_the_explicit_preparation_mapping(self):
        prepared = self.root / "lsy_prepared"
        config, _ = make_tiny_preparation(prepared, source_profile="lsy_step1")
        out = self.root / "lsy_schedule"
        build_schedule(config, {"preparation_dir": prepared}, out)
        schedule_path = out / "schedules/batch_schedule.json"
        rows = list(iter_plan_rows(load_schedule(schedule_path), "late"))
        for row in rows:
            _, _, source, index = row["sample_id"].split("_")
            row["sample_id"] = f"cifar10-{source}-{int(index):05d}"
        path = self.root / "lsy_mock_log.csv"
        write_csv(path, rows, ["step", "batch_position", "sample_id", "role"])
        result = validate_exposure({**config, "operation": "evaluate", "schedule_name": "late"},
                                   {"preparation_dir": prepared, "schedule": schedule_path, "exposure_log": path}, self.root / "lsy_validation")
        self.assertTrue(result["metadata"]["all_rows_match"])

    def test_preparation_tamper_and_existing_output_are_rejected(self):
        with self.assertRaises(ProjectError):
            build_schedule(self.config, {"preparation_dir": self.prepared}, self.output)
        target = self.prepared / "deletion_manifest.csv"
        target.write_bytes(target.read_bytes() + b"\n")
        with self.assertRaises(ProjectError):
            build_schedule(self.config, {"preparation_dir": self.prepared}, self.root / "bad_preparation")


if __name__ == "__main__":
    unittest.main()
