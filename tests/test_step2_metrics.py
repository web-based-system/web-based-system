"""확률 검증기와 별개로 지표 계산·ID 결합·파일 계약을 검사한다."""

import csv
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from contracts.step2 import CLASS_NAMES, ProjectError
from evaluation.step2_metrics import (
    METRIC_FIELDS,
    calculate_metric_rows,
    evaluate,
    read_prediction_file,
)


def config(**extra):
    return {
        "schema_version": "1.1", "run_mode": "mock", "operation": "evaluate",
        "dataset_id": "cifar10", "dataset_version": "v1", "seed": 21, "scenario": "S1",
        **extra,
    }


def record(sample_id, model, knn, **extra):
    return {
        "schema_version": "1.1", "run_mode": "mock", "experiment_id": "exp_demo",
        "model_id": "model_demo", "checkpoint_id": "ckpt_demo", "phase": "base", "step": 0,
        "sample_id": sample_id, "eval_set": "validation", "modality": "image",
        "class_names": list(CLASS_NAMES["cifar10"]), "memory_bank_id": "bank_demo",
        "feature_pipeline_id": "feat_demo", "model_probs": model, "knn_probs": knn,
        "combined_probs": [.8 * a + .2 * b for a, b in zip(model, knn)],
        "neighbor_ids": [], "neighbor_distances": [], **extra,
    }


def examples():
    first, second = "cifar10_v1_train_000001", "cifar10_v1_train_000002"
    rows = [
        record(first, [.8, .2] + [0.] * 8, [1., 0.] + [0.] * 8),
        record(second, [.7, .3] + [0.] * 8, [0., 1.] + [0.] * 8),
    ]
    return rows, {("validation", first): 0, ("validation", second): 1}


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class MetricCalculationTests(unittest.TestCase):
    def test_hand_calculated_accuracy_cross_entropy_and_combination(self):
        rows, labels = examples()
        metrics = calculate_metric_rows(rows, labels, config())
        overall = {(row["prediction_type"], row["metric_name"]): row for row in metrics if row["class_id"] is None}
        self.assertEqual(overall[("model", "accuracy")]["value"], .5)
        self.assertEqual(overall[("knn", "accuracy")]["value"], 1.)
        self.assertEqual(overall[("combined", "accuracy")]["value"], .5)
        self.assertAlmostEqual(overall[("model", "cross_entropy")]["value"], (-math.log(.8) - math.log(.3)) / 2)
        self.assertAlmostEqual(overall[("combined", "cross_entropy")]["value"], (-math.log(.84) - math.log(.44)) / 2)
        self.assertEqual(overall[("model", "cross_entropy")]["unit"], "nat")

    def test_labels_join_by_id_not_row_order(self):
        rows, labels = examples()
        expected = calculate_metric_rows(rows, labels, config())
        shuffled_labels = dict(reversed(list(labels.items())))
        actual = calculate_metric_rows(list(reversed(rows)), shuffled_labels, config())
        self.assertEqual(expected, actual)

    def test_absent_class_is_not_applicable_and_references_pending(self):
        rows, labels = examples()
        metrics = calculate_metric_rows(rows, labels, config())
        absent = [row for row in metrics if row["metric_name"] == "accuracy" and row["class_id"] == 2]
        self.assertEqual(len(absent), 3)
        self.assertTrue(all(row["status"] == "not_applicable" and row["value"] is None and row["n_samples"] == 0 for row in absent))
        pending = [row for row in metrics if row["metric_name"] in ("prediction_gap", "gap_reduction", "mia_auc")]
        self.assertEqual(len(pending), 9)
        self.assertTrue(all(row["status"] == "pending" and row["value"] is None and row["n_samples"] == 0 for row in pending))

    def test_zero_probability_has_explicit_finite_loss_floor(self):
        rows, labels = examples()
        rows = rows[:1]
        rows[0]["model_probs"] = [0., 1.] + [0.] * 8
        metrics = calculate_metric_rows(rows, labels, config())
        loss = next(row for row in metrics if row["prediction_type"] == "model" and row["metric_name"] == "cross_entropy")
        self.assertAlmostEqual(loss["value"], -math.log(1e-12))

    def test_label_range_and_mixed_checkpoint_rejected(self):
        rows, labels = examples()
        labels[("validation", rows[0]["sample_id"])] = 10
        with self.assertRaises(ProjectError):
            calculate_metric_rows(rows, labels, config())
        rows, labels = examples()
        rows[1]["checkpoint_id"] = "ckpt_other"
        with self.assertRaises(ProjectError):
            calculate_metric_rows(rows, labels, config())


class PredictionFileTests(unittest.TestCase):
    def test_json_array_and_jsonl_blank_lines(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows, _ = examples()
            (root / "p.json").write_text(json.dumps(rows), encoding="utf-8")
            (root / "p.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n\n", encoding="utf-8")
            self.assertEqual(read_prediction_file(root / "p.json"), rows)
            self.assertEqual(read_prediction_file(root / "p.jsonl"), rows)

    def test_empty_malformed_and_wrapped_json_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "p.json"
            for text in ("[]", "{}", '{"predictions":[]}', "[null]", "["):
                path.write_text(text, encoding="utf-8")
                with self.assertRaises(ProjectError):
                    read_prediction_file(path)
            path = Path(temporary) / "p.jsonl"
            path.write_text('{}\nnot json\n', encoding="utf-8")
            with self.assertRaises(ProjectError):
                read_prediction_file(path)

    def test_parquet_without_local_engine_reports_dependency(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "p.parquet"
            path.write_bytes(b"PAR1")
            with patch("evaluation.step2_metrics.importlib.import_module", side_effect=ImportError("not installed")):
                with self.assertRaises(ProjectError) as caught:
                    read_prediction_file(path)
            self.assertEqual(caught.exception.code, "DEPENDENCY_MISSING")
            self.assertFalse(caught.exception.details["automatic_install"])


class EvaluateFileContractTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.prepared = self.root / "prepared"
        self.prepared.mkdir()
        self.rows, labels = examples()
        metadata = {key: value for key, value in config().items() if key != "operation"}
        metadata["class_names"] = list(CLASS_NAMES["cifar10"])
        (self.prepared / "data_preparation.json").write_text(json.dumps(metadata), encoding="utf-8")
        write_csv(self.prepared / "evaluation_labels.csv", ["eval_set", "sample_id", "label"], [{"eval_set": group, "sample_id": sample_id, "label": label} for (group, sample_id), label in reversed(list(labels.items()))])
        (self.prepared / "eval_sets.json").write_text(json.dumps({"validation": [row["sample_id"] for row in self.rows]}), encoding="utf-8")
        write_csv(self.prepared / "memory_selection.csv", ["sample_id", "class_id", "role"], [{"sample_id": "cifar10_v1_train_000010", "class_id": 0, "role": "base"}])
        self.refresh_preparation_hashes()
        self.predictions = self.root / "predictions.json"
        self.predictions.write_text(json.dumps(self.rows), encoding="utf-8")
        self.bank = self.root / "bank.json"
        self.bank.write_text("{}", encoding="utf-8")
        self.inputs = {"preparation_dir": str(self.prepared), "predictions": str(self.predictions), "memory_bank": str(self.bank)}
        # These tests isolate the metric/I/O layer. The sibling validation suite tests
        # real bank/probability validation; mocking it here does not claim research PASS.
        self.bank_check = patch("evaluation.step2_metrics.validate_memory_bank", return_value={"valid": True})
        self.prediction_check = patch("evaluation.step2_metrics.validate_prediction_records", return_value={"nearest_neighbors_recomputed": False})
        self.mock_bank = self.bank_check.start()
        self.mock_predictions = self.prediction_check.start()
        self.addCleanup(self.bank_check.stop)
        self.addCleanup(self.prediction_check.stop)

    def refresh_preparation_hashes(self):
        metadata_path = self.prepared / "data_preparation.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["output_hashes"] = {name: hashlib.sha256((self.prepared / name).read_bytes()).hexdigest() for name in ("memory_selection.csv", "evaluation_labels.csv", "eval_sets.json")}
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    def test_success_relative_artifacts_exact_csv_schema_and_pending_nulls(self):
        output = self.root / "result"
        progress = []
        result = evaluate(config(), self.inputs, output, progress.append)
        self.assertEqual([item["path"] for item in result["artifacts"]], ["metrics/metrics.csv", "metrics/evaluation_report.json"])
        with (output / "metrics/metrics.csv").open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            self.assertEqual(reader.fieldnames, list(METRIC_FIELDS))
            rows = list(reader)
        self.assertEqual(len(rows), 45)
        self.assertTrue(all(row["value"] == "" for row in rows if row["status"] == "pending"))
        report = json.loads((output / "metrics/evaluation_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["prediction_rows"], 2)
        self.assertFalse(report["holdout_accessed"])
        self.assertEqual(report["loss"]["probability_floor"], 1e-12)
        self.assertFalse(report["nearest_neighbors_recomputed"])
        self.assertTrue(report["preparation_hashes_verified"])
        self.assertTrue(progress)
        self.assertEqual(set(self.mock_predictions.call_args.kwargs["expected_sample_ids"]), {row["sample_id"] for row in self.rows})

    def test_unmocked_validator_and_metric_pipeline(self):
        # A small bank is explicitly mock; this verifies sibling interface integration,
        # not the research requirement of 1,500 entries or learned CNN provenance.
        self.bank_check.stop()
        self.prediction_check.stop()
        ids = ["cifar10_v1_train_000010", "cifar10_v1_train_000011"]
        selection = [{"sample_id": ids[0], "class_id": 0, "role": "base"}, {"sample_id": ids[1], "class_id": 1, "role": "episode"}]
        write_csv(self.prepared / "memory_selection.csv", ["sample_id", "class_id", "role"], selection)
        self.refresh_preparation_hashes()
        bank = {"schema_version": "1.1", "run_mode": "mock", "bank_id": "bank_demo", "feature_pipeline_id": "feat_demo", "class_names": list(CLASS_NAMES["cifar10"]), "entries": [{**item, "feature_vector": [1.] + [0.] * 127} for item in selection]}
        self.bank.write_text(json.dumps(bank), encoding="utf-8")
        for row in self.rows:
            row["neighbor_ids"] = ids
            row["neighbor_distances"] = [0., 0.]
            row["knn_probs"] = [.5, .5] + [0.] * 8
            row["combined_probs"] = [.8 * a + .2 * b for a, b in zip(row["model_probs"], row["knn_probs"])]
        self.predictions.write_text(json.dumps(self.rows), encoding="utf-8")
        output = self.root / "integrated"
        evaluate(config(), self.inputs, output)
        report = json.loads((output / "metrics/evaluation_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["memory_validation"]["n_entries"], 2)
        self.assertTrue(report["prediction_validation"]["combination_valid"])
        self.assertFalse(report["nearest_neighbors_recomputed"])
        self.rows[0]["combined_probs"] = [1.] + [0.] * 9
        self.predictions.write_text(json.dumps(self.rows), encoding="utf-8")
        with self.assertRaises(ProjectError):
            evaluate(config(), self.inputs, self.root / "invalid-combination")
        self.assertFalse((self.root / "invalid-combination").exists())

    def test_existing_output_not_overwritten(self):
        output = self.root / "result"
        evaluate(config(), self.inputs, output)
        before = (output / "metrics/metrics.csv").read_bytes()
        with self.assertRaises(ProjectError):
            evaluate(config(), self.inputs, output)
        self.assertEqual((output / "metrics/metrics.csv").read_bytes(), before)

    def test_retain_only_bank_flag_is_explicit(self):
        evaluate(config(memory_state="retain_only"), self.inputs, self.root / "result")
        self.assertTrue(self.mock_bank.call_args.kwargs["retained_only"])

    def test_missing_duplicate_or_extra_prediction_id_rejected(self):
        for rows in (self.rows[:1], self.rows + self.rows[:1], [dict(self.rows[0], sample_id="cifar10_v1_train_999999"), self.rows[1]]):
            self.predictions.write_text(json.dumps(rows), encoding="utf-8")
            output = self.root / "bad"
            with self.assertRaises(ProjectError):
                evaluate(config(), self.inputs, output)
            self.assertFalse(output.exists())

    def test_holdout_and_wrong_dataset_rejected_without_outputs(self):
        for rows in ([dict(row, eval_set="holdout") for row in self.rows], [dict(row, sample_id=row["sample_id"].replace("cifar10", "svhn")) for row in self.rows]):
            self.predictions.write_text(json.dumps(rows), encoding="utf-8")
            with self.assertRaises(ProjectError):
                evaluate(config(), self.inputs, self.root / "bad")
            self.assertFalse((self.root / "bad").exists())

    def test_bad_label_and_research_scaled_cohort_rejected(self):
        path = self.prepared / "evaluation_labels.csv"
        original = path.read_bytes()
        path.write_bytes(original.replace(b",0\r\n", b",10\r\n"))
        # Re-sign this intentionally invalid fixture to exercise semantic label validation;
        # the separate tamper tests below leave the recorded hash unchanged.
        self.refresh_preparation_hashes()
        with self.assertRaises(ProjectError):
            evaluate(config(), self.inputs, self.root / "bad")
        path.write_bytes(original)
        self.refresh_preparation_hashes()
        metadata_path = self.prepared / "data_preparation.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["run_mode"] = "research"
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        for row in self.rows:
            row["run_mode"] = "research"
        self.predictions.write_text(json.dumps(self.rows), encoding="utf-8")
        with self.assertRaises(ProjectError):
            evaluate(config(run_mode="research"), self.inputs, self.root / "bad")
        self.assertFalse((self.root / "bad").exists())

    def test_missing_preparation_hash_map_or_required_hash_rejected(self):
        path = self.prepared / "data_preparation.json"
        original = json.loads(path.read_text(encoding="utf-8"))
        missing_map = dict(original)
        del missing_map["output_hashes"]
        missing_entry = {**original, "output_hashes": dict(original["output_hashes"])}
        del missing_entry["output_hashes"]["evaluation_labels.csv"]
        for metadata in (missing_map, missing_entry):
            path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaises(ProjectError):
                evaluate(config(), self.inputs, self.root / "bad")
            self.assertFalse((self.root / "bad").exists())

    def test_tampered_consumed_preparation_file_rejected_before_outputs(self):
        for name in ("memory_selection.csv", "evaluation_labels.csv", "eval_sets.json"):
            with self.subTest(name=name):
                path = self.prepared / name
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                with self.assertRaises(ProjectError):
                    evaluate(config(), self.inputs, self.root / "bad")
                self.assertFalse((self.root / "bad").exists())
                path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
