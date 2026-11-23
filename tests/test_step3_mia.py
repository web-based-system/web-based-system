"""MIA 표본을 예측과 독립적으로 고정하고 점수·동률 AUC를 손계산과 비교한다."""

from collections import Counter
import copy
import csv
import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest

from contracts.step2 import CLASS_NAMES, ProjectError, file_sha256, sha256_json
from data_pipeline.step2_data import prepare_data
from evaluation.step3_mia import calculate_mia, load_mia_samples, prepare_mia_samples
from tests.test_step2_data import CONFIG, make_source


def rehash(manifest):
    manifest["manifest_content_hash"] = sha256_json({key: value for key, value in manifest.items() if key != "manifest_content_hash"})
    return manifest


def records_for(manifest, member_probability=.8, nonmember_probability=.2):
    rows = []
    for sample in manifest["samples"]:
        probability = member_probability if sample["member"] else nonmember_probability
        vector = [(1 - probability) / 9] * 10
        vector[sample["label"]] = probability
        rows.append({
            "schema_version": "1.1", "run_mode": manifest["run_mode"],
            "experiment_id": "exp_mia", "model_id": "model_mia", "checkpoint_id": "ckpt_mia",
            "phase": "after", "step": 200, "memory_bank_id": "bank_mia", "feature_pipeline_id": "feat_mia",
            "class_names": list(CLASS_NAMES[manifest["dataset_id"]]), "modality": "image",
            "sample_id": sample["sample_id"], "eval_set": sample["eval_set"],
            "model_probs": vector, "knn_probs": vector[:], "combined_probs": vector[:],
        })
    return rows


class Step3MIATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="step3_mia_fixture_")
        cls.root = Path(cls.temporary.name)
        cls.source = cls.root / "source"
        make_source(cls.source)
        cls.configs, cls.prepared = {}, {}
        for mode, scenario in (("mock", "S1"), ("mock", "S2"), ("research", "S1"), ("research", "S2")):
            key = mode + scenario
            config = {**CONFIG, "run_mode": mode, "scenario": scenario}
            directory = cls.root / key
            prepare_data(config, {"data_dir": cls.source}, directory)
            cls.configs[key], cls.prepared[key] = config, directory
        cls.small_config = {**cls.configs["mockS1"], "mia_samples_per_class": 1}
        cls.small_output = cls.root / "small_samples"
        prepare_mia_samples(cls.small_config, {"preparation_dir": cls.prepared["mockS1"]}, cls.small_output)
        cls.small_manifest = load_mia_samples(cls.small_config, cls.prepared["mockS1"], cls.small_output / "mia/mia_samples.json")

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setUp(self):
        self.temporary_case = tempfile.TemporaryDirectory(prefix="step3_mia_case_")
        self.addCleanup(self.temporary_case.cleanup)
        self.case = Path(self.temporary_case.name)

    def prepare(self, key="mockS1", config=None, destination=None):
        destination = destination or self.case / "samples"
        config = config or self.configs[key]
        prepare_mia_samples(config, {"preparation_dir": self.prepared[key]}, destination)
        return load_mia_samples(config, self.prepared[key], destination / "mia/mia_samples.json")

    def test_research_s1_and_s2_exact_class_matched_sample_counts(self):
        s1 = self.prepare("researchS1", destination=self.case / "s1")
        s2 = self.prepare("researchS2", destination=self.case / "s2")
        self.assertEqual((s1["counts"]["members"], s1["counts"]["nonmembers"]), (500, 500))
        self.assertEqual((s2["counts"]["members"], s2["counts"]["nonmembers"]), (200, 200))
        for manifest in (s1, s2):
            by_member = {member: Counter(row["label"] for row in manifest["samples"] if row["member"] == member) for member in (0, 1)}
            self.assertEqual(by_member[0], by_member[1])
        self.assertEqual({row["label"] for row in s2["samples"]}, {3})

    def test_selection_is_deterministic_across_history_and_method(self):
        first = self.prepare(config=self.small_config, destination=self.case / "first")
        second_config = {**self.small_config, "history": "late", "method": "M3"}
        second = self.prepare(config=second_config, destination=self.case / "second")
        self.assertEqual(first, second)
        self.assertEqual((self.case / "first/mia/mia_samples.json").read_bytes(), (self.case / "second/mia/mia_samples.json").read_bytes())
        self.assertTrue(first["selection_scope"].startswith("prediction-independent"))

    def test_candidate_order_does_not_change_selected_ids(self):
        copied = self.case / "copied_preparation"
        shutil.copytree(self.prepared["mockS1"], copied)
        sets_path = copied / "eval_sets.json"
        sets = json.loads(sets_path.read_text(encoding="utf-8"))
        sets = {name: list(reversed(ids)) for name, ids in sets.items()}
        sets_path.write_text(json.dumps(sets), encoding="utf-8")
        metadata_path = copied / "data_preparation.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["output_hashes"]["eval_sets.json"] = file_sha256(sets_path)
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        output = self.case / "reordered_samples"
        prepare_mia_samples(self.small_config, {"preparation_dir": copied}, output)
        manifest = load_mia_samples(self.small_config, copied, output / "mia/mia_samples.json")
        self.assertEqual(manifest["samples"], self.small_manifest["samples"])
        self.assertNotEqual(manifest["preparation_sha256"], self.small_manifest["preparation_sha256"])

    def test_mock_sizes_are_explicit_and_research_overrides_rejected(self):
        self.assertEqual(self.small_manifest["counts"]["members"], 10)
        for key, value in (("mia_samples_per_class", 50), ("mia_samples_per_group", 200)):
            with self.subTest(key=key), self.assertRaises(ProjectError):
                self.prepare("researchS1", config={**self.configs["researchS1"], key: value})
        for value in (0, -1, True, 1.0, "1"):
            with self.subTest(value=value), self.assertRaises(ProjectError):
                self.prepare(config={**self.small_config, "mia_samples_per_class": value})
        with self.assertRaises(ProjectError):
            self.prepare(config={**self.small_config, "mia_samples_per_group": 1})

    def test_source_preparation_and_physical_files_are_immutable(self):
        before = {p.name: file_sha256(p) for p in self.prepared["mockS1"].iterdir()}
        self.prepare(config=self.small_config)
        after = {p.name: file_sha256(p) for p in self.prepared["mockS1"].iterdir()}
        self.assertEqual(before, after)
        report = json.loads((self.case / "samples/mia/sampling_report.json").read_text(encoding="utf-8"))
        self.assertFalse(report["selection_uses_predictions"])
        self.assertFalse(report["selection_time_order_provenance_verified"])
        self.assertFalse(report["holdout_accessed"])
        with self.assertRaises(ProjectError):
            prepare_mia_samples(self.small_config, {"preparation_dir": self.prepared["mockS1"]}, self.case / "samples")

    def test_wrong_sample_reshuffled_seed_or_modified_sidecar_fails(self):
        destination = self.case / "samples"
        self.prepare(config=self.small_config, destination=destination)
        path = destination / "mia/mia_samples.json"
        modified = json.loads(path.read_text(encoding="utf-8"))
        modified["samples"][0]["label"] = (modified["samples"][0]["label"] + 1) % 10
        path.write_text(json.dumps(rehash(modified)), encoding="utf-8")
        with self.assertRaises(ProjectError):
            load_mia_samples(self.small_config, self.prepared["mockS1"], path)
        shutil.rmtree(destination)
        self.prepare(config=self.small_config, destination=destination)
        path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        with self.assertRaises(ProjectError):
            load_mia_samples(self.small_config, self.prepared["mockS1"], path)

    def test_missing_sidecar_still_requires_exact_semantic_selection(self):
        path = self.case / "manifest_only.json"
        path.write_text(json.dumps(self.small_manifest), encoding="utf-8")
        self.assertEqual(load_mia_samples(self.small_config, self.prepared["mockS1"], path), self.small_manifest)
        with self.assertRaises(ProjectError):
            load_mia_samples({**self.small_config, "seed": 42}, self.prepared["mockS1"], path)

    def test_csv_semantics_match_json_even_when_sidecar_hash_is_updated(self):
        destination = self.case / "samples"
        manifest = self.prepare(config=self.small_config, destination=destination)
        path = destination / "mia/mia_samples.json"
        csv_path = destination / "mia/mia_samples.csv"
        report_path = destination / "mia/sampling_report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        fields = ["sample_id", "eval_set", "member", "label"]
        original = [{field: str(row[field]) for field in fields} for row in manifest["samples"]]
        wrong_label = copy.deepcopy(original)
        wrong_label[0]["label"] = str((int(wrong_label[0]["label"]) + 1) % 10)
        wrong_member = copy.deepcopy(original)
        wrong_member[0]["member"] = "0"
        for rows in (wrong_label, wrong_member, [original[1], original[0], *original[2:]], original[:-1], [original[0], *original[:-1]]):
            with self.subTest(first=rows[:2]):
                with csv_path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
                report["samples_csv_sha256"] = file_sha256(csv_path)
                report_path.write_text(json.dumps(report), encoding="utf-8")
                with self.assertRaises(ProjectError):
                    load_mia_samples(self.small_config, self.prepared["mockS1"], path)

    def test_auc_orientation_is_not_flipped_and_ties_receive_half_credit(self):
        for member, nonmember, expected in ((.8, .2, 1.0), (.2, .8, 0.0), (.5, .5, .5)):
            with self.subTest(member=member):
                result = calculate_mia(records_for(self.small_manifest, member, nonmember), self.small_manifest)
                self.assertEqual(result["metrics"][0]["auc"], expected)
                self.assertEqual(result["metrics"][0]["n_samples"], 20)
                self.assertEqual(result["roc"][0], {"prediction_type": "model", "threshold": None, "fpr": 0.0, "tpr": 0.0})
                self.assertEqual((result["roc"][-1]["fpr"], result["roc"][-1]["tpr"]), (1.0, 1.0))
                self.assertAlmostEqual(result["scores"][0]["score"], math.log(member))

    def test_mixed_ties_auc_matches_pairwise_hand_calculation(self):
        rows = records_for(self.small_manifest, .8, .2)
        nonmembers = [row for row in rows if row["eval_set"] == "public_test"]
        for row, sample in zip(nonmembers[:5], [s for s in self.small_manifest["samples"] if s["member"] == 0][:5]):
            vector = [.2 / 9] * 10
            vector[sample["label"]] = .8
            row["model_probs"] = vector
        result = calculate_mia(rows, self.small_manifest)
        self.assertAlmostEqual(result["metrics"][0]["auc"], .75)
        self.assertEqual(len(result["roc"]), 3)

    def test_default_is_model_and_other_prediction_types_are_separate(self):
        rows = records_for(self.small_manifest)
        self.assertEqual([r["prediction_type"] for r in calculate_mia(rows, self.small_manifest)["metrics"]], ["model"])
        result = calculate_mia(rows, self.small_manifest, prediction_types=("model", "knn", "combined"))
        self.assertEqual([r["prediction_type"] for r in result["metrics"]], ["model", "knn", "combined"])
        for kinds in (("model", "model"), ("cnn",), ([],), (), "model"):
            with self.subTest(kinds=kinds), self.assertRaises(ProjectError):
                calculate_mia(rows, self.small_manifest, prediction_types=kinds)

    def test_missing_duplicate_mixed_context_or_holdout_predictions_fail(self):
        original = records_for(self.small_manifest)
        cases = [original[:-1], original + [original[0]]]
        for update in ({"eval_set": "holdout"}, {"checkpoint_id": "different"}, {"step": True}, {"model_id": ""}, {"modality": "text"}):
            rows = copy.deepcopy(original)
            rows[0].update(update)
            cases.append(rows)
        for rows in cases:
            with self.subTest(first=rows[0]), self.assertRaises(ProjectError):
                calculate_mia(rows, self.small_manifest)

    def test_invalid_probabilities_and_tampered_manifest_fail(self):
        for vector in ([.1] * 9, [.1] * 9 + [float("nan")], [.1] * 9 + [.1002], [True] + [.1] * 9, [-.1] + [.1] * 8 + [.3]):
            rows = records_for(self.small_manifest)
            rows[0]["model_probs"] = vector
            with self.subTest(vector=vector), self.assertRaises(ProjectError):
                calculate_mia(rows, self.small_manifest)
        malformed = copy.deepcopy(self.small_manifest)
        malformed["samples"][0]["eval_set"] = "holdout"
        with self.assertRaises(ProjectError):
            calculate_mia(records_for(self.small_manifest), rehash(malformed))
        malformed = copy.deepcopy(self.small_manifest)
        malformed["member_value"] = True
        with self.assertRaises(ProjectError):
            calculate_mia(records_for(self.small_manifest), rehash(malformed))

    def test_zero_probability_loss_floor_and_unselected_extra_records(self):
        rows = records_for(self.small_manifest)
        sample = self.small_manifest["samples"][0]
        vector = [1 / 9] * 10
        vector[sample["label"]] = 0.0
        rows[0]["model_probs"] = vector
        extra = copy.deepcopy(rows[-1])
        extra.update(sample_id="cifar10_v1_train_999998", eval_set="retain")
        rows.append(extra)
        result = calculate_mia(rows, self.small_manifest)
        self.assertAlmostEqual(result["scores"][0]["loss"], -math.log(1e-12))
        self.assertEqual(result["metrics"][0]["n_samples"], 20)


if __name__ == "__main__":
    unittest.main()
