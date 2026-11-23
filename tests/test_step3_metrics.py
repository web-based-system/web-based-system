"""고정 Reference/ID join/TV Gap/음수 Reduction/MIA를 손계산과 비교한다."""

import copy
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest

from contracts.step2 import CLASS_NAMES, ProjectError, file_sha256, write_csv, write_json
from data_pipeline.step2_data import SAMPLE_MAP_FIELDS
from evaluation.step2_metrics import METRIC_FIELDS
from evaluation.step3_metrics import _gap, evaluate
from evaluation.step3_mia import prepare_mia_samples


def make_metric_fixture(root):
    """학습이나 이미지 접근이 없는 작은 S2 준비/3모델 확률 fixture."""
    root = Path(root)
    prepared = root / "prepared"
    prepared.mkdir(parents=True)
    sid = lambda source, index: f"cifar10_v1_{source}_{index:06d}"
    sets = {"retain": [sid("train", i) for i in range(10)],
            "forget": [sid("train", 10), sid("train", 11)],
            "validation": [sid("train", 12), sid("train", 13)],
            "public_test": [sid("test", 0), sid("test", 1)], "holdout": [sid("test", 2)]}
    maps, labels, deletions, selection = [], [], [], []
    for name, ids in sets.items():
        for sample_id in ids:
            _, _, source, index = sample_id.split("_")
            label = 3 if name in ("forget", "public_test") else int(index) % 10
            maps.append({"sample_id": sample_id, "source_sample_id": f"cifar10_{source}_{int(index):06d}",
                         "dataset_id": "cifar10", "dataset_version": "v1", "source_split": source,
                         "source_index": int(index), "split": "train" if name in ("forget", "retain") else name})
            if name != "holdout":
                labels.append({"eval_set": name, "sample_id": sample_id, "label": label})
            if name in ("forget", "retain"):
                role = "episode" if name == "forget" else "base"
                deletions.append({"sample_id": sample_id, "role": role})
                selection.append({"sample_id": sample_id, "class_id": label, "role": role})
    write_csv(prepared / "sample_id_map.csv", maps, SAMPLE_MAP_FIELDS)
    write_csv(prepared / "evaluation_labels.csv", labels, ["eval_set", "sample_id", "label"])
    write_csv(prepared / "deletion_manifest.csv", deletions, ["sample_id", "role"])
    write_csv(prepared / "memory_selection.csv", selection, ["sample_id", "class_id", "role"])
    write_json(prepared / "eval_sets.json", sets)
    config = {"schema_version": "1.1", "run_mode": "mock", "operation": "evaluate", "dataset_id": "cifar10",
              "dataset_version": "v1", "seed": 21, "scenario": "S2", "history": "early", "method": "M1",
              "model_variant": "B1", "comparison_group_id": "cmp_metrics_demo", "reference_policy": "paired_original",
              "original_model_id": "model_before", "model_id": "model_after", "reference_model_id": "model_reference",
              "mia_samples_per_group": 1}
    metadata = {key: config[key] for key in ("schema_version", "run_mode", "dataset_id", "dataset_version", "seed", "scenario")}
    metadata.update({"class_names": CLASS_NAMES["cifar10"], "operation": "prepare_data", "split_id": "split_mock",
                     "deletion_request_id": "del_mock", "output_hashes": {p.name: file_sha256(p) for p in prepared.iterdir()}})
    write_json(prepared / "data_preparation.json", metadata)
    all_rows, inputs = {}, {"preparation_dir": prepared}
    for role in ("before", "after", "reference"):
        context = {"experiment_id": "exp_" + role, "model_id": config[{"before": "original_model_id", "after": "model_id", "reference": "reference_model_id"}[role]],
                   "checkpoint_id": "ckpt_" + role, "phase": role, "step": 200 if role != "after" else 201,
                   "memory_bank_id": "bank_full" if role == "before" else "bank_retained",
                   "feature_pipeline_id": "feature_frozen_base"}
        config[role + "_context"] = context
        rows = []
        for item in labels:
            if item["eval_set"] == "validation":
                continue
            probability = ({"before": .4, "after": .1, "reference": .8} if item["eval_set"] == "public_test"
                           else {"before": .6, "after": .9, "reference": .8})[role]
            vector = [(1 - probability) / 9] * 10
            vector[item["label"]] = probability
            rows.append({"schema_version": "1.1", "run_mode": "mock", "modality": "image", "class_names": CLASS_NAMES["cifar10"],
                         **context, "sample_id": item["sample_id"], "eval_set": item["eval_set"],
                         "model_probs": vector, "knn_probs": vector[:], "combined_probs": vector[:]})
        path = root / (role + ".json")
        path.write_text(json.dumps(rows), encoding="utf-8")
        inputs[role + "_predictions"] = path
        all_rows[role] = rows
    prepare_mia_samples({**config, "operation": "prepare_data"}, {"preparation_dir": prepared}, root / "mia_samples")
    inputs["mia_samples"] = root / "mia_samples/mia/mia_samples.json"
    return config, inputs, all_rows


def rows_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class Step3MetricTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="step3_metrics_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config, self.inputs, self.rows = make_metric_fixture(self.root)
        self.counter = 0

    def run_evaluation(self, config=None):
        self.counter += 1
        output = self.root / ("result_" + str(self.counter))
        evaluate(config or self.config, self.inputs, output)
        return output

    def save_rows(self, role, rows):
        Path(self.inputs[role + "_predictions"]).write_text(json.dumps(rows), encoding="utf-8")

    def test_hand_calculated_gap_reduction_and_phase_files_keep_schema(self):
        output = self.run_evaluation()
        metrics = rows_csv(output / "metrics/metrics.csv")
        self.assertEqual(tuple(metrics[0]), METRIC_FIELDS)
        selected = {(r["eval_set"], r["prediction_type"], r["metric_name"]): r for r in metrics if not r["class_id"]}
        self.assertAlmostEqual(float(selected[("forget", "model", "prediction_gap")]["value"]), .1)
        self.assertAlmostEqual(float(selected[("forget", "model", "gap_reduction")]["value"]), .1)
        self.assertAlmostEqual(float(selected[("public_test", "model", "gap_reduction")]["value"]), -.3)
        self.assertAlmostEqual(float(selected[("forget", "model", "cross_entropy")]["value"]), -math.log(.9))
        self.assertTrue(all(r["model_id"] == "model_after" for r in metrics))
        self.assertTrue(all(r["model_id"] == "model_before" for r in rows_csv(output / "metrics/before_metrics.csv")))
        self.assertTrue(all(r["model_id"] == "model_reference" for r in rows_csv(output / "metrics/reference_metrics.csv")))
        self.assertFalse(any(r["status"] == "pending" for r in metrics))
        keys = [(r["eval_set"], r["prediction_type"], r["metric_name"], r["class_id"]) for r in metrics]
        self.assertEqual(len(keys), len(set(keys)))

    def test_mia_fixed_sample_scores_roc_and_model_default(self):
        output = self.run_evaluation()
        for role, expected in (("before", 1.), ("after", 1.), ("reference", .5)):
            filename = {"before": "before_metrics.csv", "after": "metrics.csv", "reference": "reference_metrics.csv"}[role]
            mia = [r for r in rows_csv(output / "metrics" / filename) if r["metric_name"] == "mia_auc"]
            self.assertEqual(len(mia), 1)
            self.assertEqual((mia[0]["prediction_type"], mia[0]["eval_set"], mia[0]["n_samples"]), ("model", "forget_vs_public_test", "2"))
            self.assertEqual(float(mia[0]["value"]), expected)
            scores = rows_csv(output / f"mia/{role}_scores.csv")
            self.assertEqual(len(scores), 2)
            self.assertEqual({int(row["member"]) for row in scores}, {0, 1})
            self.assertTrue(all(float(row["score"]) == -float(row["loss"]) for row in scores))
            self.assertEqual(rows_csv(output / f"mia/{role}_roc.csv")[0]["threshold"], "")

    def test_id_join_is_independent_of_row_order_and_comparison_has_ui_fields(self):
        first = self.run_evaluation()
        for role in self.rows:
            self.save_rows(role, list(reversed(self.rows[role])))
        second = self.run_evaluation()
        self.assertEqual((first / "metrics/metrics.csv").read_bytes(), (second / "metrics/metrics.csv").read_bytes())
        comparison = rows_csv(second / "metrics/per_sample_comparison.csv")
        self.assertEqual(len(comparison), 14 * 3)
        sample = next(r for r in comparison if r["eval_set"] == "public_test" and r["prediction_type"] == "model")
        self.assertAlmostEqual(float(sample["gap_increase"]), .3)
        self.assertAlmostEqual(float(sample["after_loss"]), -math.log(.1))
        self.assertEqual((sample["before_memory_bank_id"], sample["after_memory_bank_id"]), ("bank_full", "bank_retained"))

    def test_scope_costs_inputs_and_output_paths_are_honest(self):
        before = {str(p): file_sha256(p) for p in self.root.rglob("*") if p.is_file()}
        config = {**self.config, "cost": {"unlearn_seconds": 3., "gradient_updates": 50}, "reference_cost": {"unlearn_seconds": 7.}}
        self.counter += 1
        output = self.root / ("result_" + str(self.counter))
        result = evaluate(config, self.inputs, output)
        report = json.loads((output / "metrics/evaluation_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["cost"]["unlearn_seconds"], 3.)
        self.assertEqual(report["reference_cost"]["unlearn_seconds"], 7.)
        self.assertIsNone(report["cost"]["base_train_seconds"])
        self.assertGreaterEqual(report["cost"]["evaluation_seconds"], 0.)
        self.assertEqual(result["cost"]["gradient_updates"], 0)
        self.assertFalse(report["nearest_neighbors_recomputed"])
        self.assertFalse(report["checkpoint_or_bank_contents_verified"])
        self.assertFalse(report["training_provenance_verified"])
        self.assertFalse(report["holdout_accessed"])
        self.assertEqual(report["fixed_reference"]["memory_bank_id"], "bank_retained")
        self.assertEqual(report["gap_boundary_policy"], "clip_metric_only_within_probability_atol_1e-6")
        self.assertTrue(all(not Path(r["path"]).is_absolute() and (output / r["path"]).is_file() for r in result["artifacts"]))
        self.assertEqual(before, {name: file_sha256(name) for name in before})

    def test_wrong_reference_context_or_history_or_feature_pipeline_is_rejected(self):
        for change in ({"reference_history": "late"}, {"feature_pipeline_id": "feature_other"},
                       {"reference_model_id": "model_other"}, {"experiment_id": "wrong"}):
            with self.subTest(change=change), self.assertRaises(ProjectError):
                self.run_evaluation({**self.config, **change})
        config = copy.deepcopy(self.config)
        config["reference_context"]["checkpoint_id"] = "wrong_checkpoint"
        with self.assertRaises(ProjectError):
            self.run_evaluation(config)
        config = copy.deepcopy(self.config)
        config["reference_context"]["feature_pipeline_id"] = "wrong_features"
        with self.assertRaises(ProjectError):
            self.run_evaluation(config)

    def test_missing_or_invalid_required_context_and_method_fail_structurally(self):
        for field in ("history", "method", "comparison_group_id", "model_variant", "reference_policy", "before_context"):
            config = copy.deepcopy(self.config)
            config.pop(field)
            with self.subTest(field=field), self.assertRaises(ProjectError):
                self.run_evaluation(config)
        for value in (True, 1.0, -1):
            config = copy.deepcopy(self.config)
            config["before_context"]["step"] = value
            with self.subTest(step=value), self.assertRaises(ProjectError):
                self.run_evaluation(config)

    def test_mixed_context_optional_metadata_and_cross_dataset_are_rejected(self):
        for field, value in (("checkpoint_id", "other"), ("history", "late"), ("method", "M2"),
                             ("seed", 21.0), ("sample_id", "svhn_v1_train_000010")):
            rows = copy.deepcopy(self.rows["before"])
            rows[0][field] = value
            self.save_rows("before", rows)
            with self.subTest(field=field), self.assertRaises(ProjectError):
                self.run_evaluation()
        self.save_rows("before", self.rows["before"])

    def test_missing_duplicate_cohort_holdout_and_noncanonical_ids_are_rejected(self):
        variants = [self.rows["after"][1:], self.rows["after"] + self.rows["after"][:1]]
        rows = copy.deepcopy(self.rows["after"])
        rows[0]["eval_set"] = "holdout"
        variants.append(rows)
        rows = copy.deepcopy(self.rows["after"])
        rows[0]["sample_id"] = "cifar10_train_000010"
        variants.append(rows)
        for index, rows in enumerate(variants):
            self.save_rows("after", rows)
            with self.subTest(index=index), self.assertRaises(ProjectError):
                self.run_evaluation()
        self.save_rows("after", self.rows["after"])
        with self.assertRaises(ProjectError):
            self.run_evaluation({**self.config, "eval_sets": ["forget", "public_test", "holdout"]})

    def test_bad_probabilities_combination_or_cnn_alias_are_rejected(self):
        changes = [("model_probs", [float("nan")] + [.1] * 9), ("knn_probs", [True] + [0.] * 9),
                   ("combined_probs", [1.] + [0.] * 9), ("model_probs", [.1] * 9),
                   ("cnn_probs", [.1] * 10)]
        for field, vector in changes:
            rows = copy.deepcopy(self.rows["after"])
            rows[0][field] = vector
            self.save_rows("after", rows)
            with self.subTest(field=field, vector=vector), self.assertRaises(ProjectError):
                self.run_evaluation()

    def test_source_policy_or_preparation_tamper_is_rejected(self):
        for change in ({"source_profile": "lsy_step1"}, {"memory_selection_policy": "backend_numpy_v1"}):
            with self.subTest(change=change), self.assertRaises(ProjectError):
                self.run_evaluation({**self.config, **change})
        with (self.inputs["preparation_dir"] / "evaluation_labels.csv").open("a", encoding="utf-8") as stream:
            stream.write("changed\n")
        with self.assertRaises(ProjectError):
            self.run_evaluation()

    def test_existing_outputs_and_invalid_costs_are_rejected(self):
        output = self.run_evaluation()
        before = (output / "metrics/metrics.csv").read_bytes()
        with self.assertRaises(ProjectError):
            evaluate(self.config, self.inputs, output)
        self.assertEqual(before, (output / "metrics/metrics.csv").read_bytes())
        for cost in ({"gradient_updates": 1.0}, {"checkpoint_bytes": True}, {"unlearn_seconds": -1},
                     {"unlearn_seconds": 10 ** 500}, {"unknown": 3}):
            with self.subTest(cost=cost), self.assertRaises(ProjectError):
                self.run_evaluation({**self.config, "cost": cost})

    def test_prediction_types_subset_and_explicit_extra_mia_types(self):
        config = {**self.config, "prediction_types": ["model"], "mia_prediction_types": ["model", "knn"]}
        output = self.run_evaluation(config)
        metrics = rows_csv(output / "metrics/metrics.csv")
        self.assertTrue(all(r["prediction_type"] == "model" for r in metrics if r["metric_name"] != "mia_auc"))
        self.assertEqual({r["prediction_type"] for r in metrics if r["metric_name"] == "mia_auc"}, {"model", "knn"})
        self.assertEqual(len(rows_csv(output / "metrics/per_sample_comparison.csv")), 14)

    def test_mia_score_direction_does_not_flip_when_auc_is_zero(self):
        rows = copy.deepcopy(self.rows["after"])
        for row in rows:
            label = 3 if row["eval_set"] in ("forget", "public_test") else int(row["sample_id"].rsplit("_", 1)[1]) % 10
            p = .1 if row["eval_set"] == "forget" else .9
            vector = [(1 - p) / 9] * 10
            vector[label] = p
            for kind in ("model", "knn", "combined"):
                row[kind + "_probs"] = vector[:]
        self.save_rows("after", rows)
        output = self.run_evaluation()
        mia = next(r for r in rows_csv(output / "metrics/metrics.csv") if r["metric_name"] == "mia_auc")
        self.assertEqual(float(mia["value"]), 0.)

    def test_paired_finetuned_is_an_explicit_m2_policy(self):
        with self.assertRaises(ProjectError):
            self.run_evaluation({**self.config, "reference_policy": "paired_finetuned"})
        output = self.run_evaluation({**self.config, "method": "M2", "reference_policy": "paired_finetuned"})
        rows = rows_csv(output / "metrics/metrics.csv")
        self.assertTrue(all(row["reference_policy"] == "paired_finetuned" for row in rows))

    def test_shared_model_files_allow_different_reference_policy_but_reference_tag_binds(self):
        for role in ("before", "after"):
            rows = copy.deepcopy(self.rows[role])
            for row in rows:
                row["reference_policy"] = "paired_original"
            self.save_rows(role, rows)
        reference = copy.deepcopy(self.rows["reference"])
        for row in reference:
            row["reference_policy"] = "paired_finetuned"
        self.save_rows("reference", reference)
        config = {**self.config, "method": "M2", "reference_policy": "paired_finetuned"}
        output = self.run_evaluation(config)
        self.assertTrue(all(row["reference_policy"] == "paired_finetuned"
                            for row in rows_csv(output / "metrics/metrics.csv")))
        with self.assertRaises(ProjectError):
            self.run_evaluation({**self.config, "method": "M2", "reference_policy": "paired_original"})

    def test_gap_roundoff_boundary_clips_metric_only_and_rejects_large_overshoot(self):
        left = [.50000025, .50000025] + [0.] * 8
        right = [0., 0., .50000025, .50000025] + [0.] * 6
        original = copy.deepcopy((left, right))
        self.assertAlmostEqual(.5 * sum(abs(a - b) for a, b in zip(left, right)), 1.0000005)
        self.assertEqual(_gap(left, right), 1.)
        self.assertEqual((left, right), original)
        self.assertAlmostEqual(_gap([.8, .2] + [0.] * 8, [.3, .7] + [0.] * 8), .5)
        with self.assertRaises(ProjectError):
            _gap([.50001, .50001] + [0.] * 8, [0., 0., .50001, .50001] + [0.] * 6)


if __name__ == "__main__":
    unittest.main()
