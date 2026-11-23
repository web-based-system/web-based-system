"""실제 app.py의90키 NPZ·재실행 형식을 작은 확률 배열로 재현한다."""

import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from contracts.step2 import CLASS_NAMES, ProjectError, file_sha256
from contracts.step3 import load_preparation
from data_pipeline.step2_data import prepare_data
from evaluation.step3_backend import CONDITIONS, STEPS, SETS, _expected_keys, import_backend_experiment, evaluate_backend_subset
from evaluation.step3_metrics import evaluate
from evaluation.step3_mia import prepare_mia_samples
from evaluation.step2_metrics import METRIC_FIELDS
from tests.test_step2_data import CONFIG, make_source
from tests.test_step3_metrics import make_metric_fixture


def make_backend_files(root, config, prepared):
    root.mkdir(parents=True)
    arrays = {}
    for source, group in SETS.items():
        ids = (sorted(r["sample_id"] for r in prepared["selection"] if r["role"] == "base")
               if source == "retain" else prepared["sets"][group])
        labels = [prepared["labels"][(group, sid)] for sid in ids]
        arrays[source + "_ids"] = np.array([prepared["samples"][sid]["source_sample_id"] for sid in ids])
        arrays[source + "_labels"] = np.array(labels, dtype=np.int64)
        def probabilities(probability):
            result = np.full((len(ids), 10), (1-probability)/9, dtype=np.float64)
            result[np.arange(len(ids)), labels] = probability
            return result
        arrays["knn_orig_" + source] = probabilities(.4)
        arrays["knn_del_" + source] = probabilities(.5)
        for condition in CONDITIONS:
            for step in STEPS:
                arrays[f"cnn_{condition}_step{step:03d}_{source}"] = probabilities(.6 if condition in ("early", "late") else .7)
        for hist in ("early", "late"):
            arrays[f"cnn_{hist}_M2_{source}"] = probabilities(.8)
            arrays[f"cnn_{hist}_M3_{source}"] = probabilities(.7)
            arrays[f"{hist}_M2_ref_ft_{source}"] = probabilities(.9)
    np.savez(root / "predictions.npz", **arrays)
    history = {"checkpoint_steps": list(STEPS), "runs": [{
        "run": name, "reference": "r_"+name if name in ("early", "late") else None,
        "points": [{"step": step} for step in STEPS],
        "checkpoints": [{"step": step, "path": f"artifacts/experiments/source/checkpoints/{name}_step{step:03d}.pt", "size_bytes": 1} for step in STEPS],
    } for name in CONDITIONS]}
    metrics = {"rows": [{"history": hist, "method": method, "reference": "r_"+hist,
                         "gap": {"forget": 0.1234}, "cost": {"seconds": 0.1, "gradient_updates": 50 if method == "M2" else 0 if method == "M1" else 200}}
                        for hist in ("early", "late") for method in ("M0", "M1", "M2", "M3")]}
    (root / "history.json").write_text(json.dumps(history), encoding="utf-8")
    (root / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return arrays, history, metrics


class Step3BackendTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="step3_backend_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        cfg, original_inputs, self.old_rows = make_metric_fixture(self.root)
        self.prepared_path = original_inputs["preparation_dir"]
        metadata_path = self.prepared_path / "data_preparation.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["memory_selection_policy"] = "backend_numpy_v1"
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        self.config = {**cfg, "memory_selection_policy": "backend_numpy_v1", "history": "early", "method": "M2",
                       "reference_policy": "paired_finetuned", "source_experiment_id": "exp_source",
                       "source_base_model_id": "model_source_base", "backend_subset_sizes": {"forget": 2, "retain": 10, "public_test": 2}}
        self.prepared = load_preparation(self.config, self.prepared_path)
        self.source = self.root / "source_experiment"
        self.arrays, self.history, self.metrics = make_backend_files(self.source, self.config, self.prepared)
        self.inputs = {"preparation_dir": self.prepared_path, "experiment_dir": self.source}
        self.output = self.root / "imported"

    def run_import(self, **change):
        return import_backend_experiment({**self.config, **change}, self.inputs, self.output)

    def save_arrays(self):
        np.savez(self.source / "predictions.npz", **self.arrays)

    def test_exact_actual_source_keys_and_unrounded_comparison_are_converted(self):
        self.assertEqual(len(_expected_keys()), 90)
        self.assertEqual(set(self.arrays), _expected_keys())
        before = {p.name: file_sha256(p) for p in self.source.iterdir()}
        result = self.run_import()
        self.assertEqual(before, {p.name: file_sha256(p) for p in self.source.iterdir()})
        report = json.loads((self.output / "backend_import_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["scope"], "backend_saved_subset")
        self.assertFalse(report["formal_step3_completion"])
        self.assertFalse(report["checkpoint_contents_verified"])
        rows = [json.loads(line) for line in (self.output / "after_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 14)
        self.assertEqual(rows[0]["eval_set"], "forget")
        self.assertTrue(rows[0]["sample_id"].startswith("cifar10_v1_"))
        self.assertAlmostEqual(rows[0]["model_probs"][3], .8)
        self.assertAlmostEqual(rows[0]["combined_probs"][3], .8*.8+.2*.5)
        self.assertTrue(all((self.output / item["path"]).is_file() for item in result["artifacts"]))

    def test_reference_policy_selects_exact_source_probability(self):
        self.run_import(reference_policy="paired_original")
        rows = [json.loads(line) for line in (self.output / "reference_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertAlmostEqual(rows[0]["model_probs"][3], .7)

    def test_m1_preserves_original_cnn_ids_but_changes_bank(self):
        self.run_import(method="M1", reference_policy="paired_original")
        report = json.loads((self.output / "backend_import_report.json").read_text(encoding="utf-8"))
        before, after = report["contexts"]["before"], report["contexts"]["after"]
        self.assertEqual(before["model_id"], after["model_id"])
        self.assertEqual(before["checkpoint_id"], after["checkpoint_id"])
        self.assertNotEqual(before["memory_bank_id"], after["memory_bank_id"])

    def test_invalid_or_cross_dataset_ids_and_mixed_aliases_are_rejected(self):
        for replacement in ("svhn_train_000000", self.prepared["sets"]["holdout"][0], self.prepared["sets"]["forget"][0]):
            with self.subTest(replacement=replacement):
                original = self.arrays["forget_ids"].copy()
                self.arrays["forget_ids"] = np.array([replacement, str(original[1])])
                self.save_arrays()
                with self.assertRaises(ProjectError):
                    self.run_import()
                self.arrays["forget_ids"] = original

    def test_duplicate_or_wrong_labels_are_rejected(self):
        self.arrays["forget_labels"][0] = 4
        self.save_arrays()
        with self.assertRaises(ProjectError):
            self.run_import()
        self.arrays["forget_labels"][0] = 3
        self.arrays["forget_ids"][1] = self.arrays["forget_ids"][0]
        self.save_arrays()
        with self.assertRaises(ProjectError):
            self.run_import()

    def test_unused_method_and_condition_arrays_are_also_validated(self):
        self.arrays["cnn_late_M3_test"][0, 0] = np.nan
        self.save_arrays()
        with self.assertRaises(ProjectError):
            self.run_import()

    def test_missing_unknown_object_or_incorrect_shapes_are_rejected(self):
        original = self.arrays
        for changed in ({k:v for k,v in original.items() if k != "cnn_r_late_step000_test"},
                        {**original, "holdout_ids": np.array(["x"])},
                        {**original, "test_ids": np.array([object()], dtype=object)},
                        {**original, "knn_orig_test": np.ones((2, 9))}):
            with self.subTest(keys=len(changed)):
                np.savez(self.source / "predictions.npz", **changed)
                with self.assertRaises(ProjectError):
                    self.run_import()

    def test_history_and_metrics_cross_condition_are_rejected(self):
        self.history["runs"][0]["reference"] = "r_late"
        (self.source / "history.json").write_text(json.dumps(self.history), encoding="utf-8")
        with self.assertRaises(ProjectError):
            self.run_import()
        self.history["runs"][0]["reference"] = "r_early"
        (self.source / "history.json").write_text(json.dumps(self.history), encoding="utf-8")
        self.metrics["rows"][0]["history"] = "late"
        (self.source / "metrics.json").write_text(json.dumps(self.metrics), encoding="utf-8")
        with self.assertRaises(ProjectError):
            self.run_import()

    def test_source_api_metadata_conditions_are_bound(self):
        path = self.root / "experiment_metadata.json"
        value = {"schema_version": "1.1", "status": "succeeded", "experiment_id": "exp_source", "model_id": "model_source_base",
                 "run_mode": "mock", "config": {"seed": 21, "model_id": "model_source_base"}}
        path.write_text(json.dumps(value), encoding="utf-8")
        self.inputs["experiment_metadata"] = path
        self.run_import()
        self.output = self.root / "invalid_metadata"
        value["config"]["seed"] = 42
        path.write_text(json.dumps(value), encoding="utf-8")
        with self.assertRaises(ProjectError):
            self.run_import()

    def test_rerun_m2_uses_its_own_cnn_and_reference_ft(self):
        rerun = self.root / "rerun"
        rerun.mkdir()
        row = {"history": "early", "method": "M2", "reference": "r_early", "run_id": "unl_source",
               "config": {"seed": 21, "model_id": "model_source_base"}, "cost":{"gradient_updates":50}}
        (rerun / "row.json").write_text(json.dumps(row), encoding="utf-8")
        values = {"cnn_"+s:self.arrays["cnn_early_M3_"+s] for s in SETS}
        values.update({"ref_ft_"+s:self.arrays["early_M2_ref_ft_"+s] for s in SETS})
        np.savez(rerun / "predictions.npz", **values)
        self.inputs["rerun_unlearning_dir"] = rerun
        self.run_import(source_run_id="unl_source")
        rows = [json.loads(line) for line in (self.output / "after_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertAlmostEqual(rows[0]["model_probs"][3], .7)
        self.assertEqual(rows[0]["step"], 50)
        self.output = self.root / "wrong_rerun"
        with self.assertRaises(ProjectError):
            self.run_import(source_run_id="unl_other")

    def test_preparation_profiles_or_existing_outputs_are_not_silently_changed(self):
        with self.assertRaises(ProjectError):
            self.run_import(memory_selection_policy="a_python_v1")
        self.run_import()
        with self.assertRaises(ProjectError):
            self.run_import()

    def test_m2_update_count_comes_from_saved_result_not_an_assumed_fifty(self):
        selected = next(row for row in self.metrics["rows"] if row["history"] == "early" and row["method"] == "M2")
        selected["cost"]["gradient_updates"] = 7
        (self.source / "metrics.json").write_text(json.dumps(self.metrics), encoding="utf-8")
        self.run_import()
        report = json.loads((self.output / "backend_import_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["contexts"]["after"]["step"], 7)
        self.assertEqual(report["contexts"]["reference"]["step"], 7)
        self.output = self.root / "missing_update_count"
        selected["cost"].pop("gradient_updates")
        (self.source / "metrics.json").write_text(json.dumps(self.metrics), encoding="utf-8")
        with self.assertRaises(ProjectError):
            self.run_import()

    def test_subset_metrics_keep_retain_bank_and_fixed_reference_values_explicit(self):
        mia_dir = self.root / "new_mia"
        prepare_mia_samples({**self.config, "operation":"prepare_data"}, {"preparation_dir":self.prepared_path}, mia_dir)
        inputs = {**self.inputs, "mia_samples":mia_dir / "mia/mia_samples.json"}
        result = evaluate_backend_subset(self.config, inputs, self.root / "subset_evaluated")
        output = self.root / "subset_evaluated"
        report = json.loads((output / "backend_subset_evaluation_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["scope"], "backend_saved_subset")
        self.assertEqual(report["retain_scope"], "bank_subset")
        self.assertFalse(report["strict_step3_evaluation_compatible"])
        self.assertFalse(report["formal_step3_completion"])
        with (output / "metrics/metrics.csv").open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(reader.fieldnames, list(METRIC_FIELDS))
            rows = list(reader)
        self.assertNotIn("retain", {row["eval_set"] for row in rows})
        self.assertIn("retain_bank", {row["eval_set"] for row in rows})
        gap = next(row for row in rows if row["metric_name"] == "prediction_gap" and row["eval_set"] == "forget" and row["prediction_type"] == "model")
        reduction = next(row for row in rows if row["metric_name"] == "gap_reduction" and row["eval_set"] == "forget" and row["prediction_type"] == "model")
        self.assertAlmostEqual(float(gap["value"]), .1)
        self.assertAlmostEqual(float(reduction["value"]), .2)
        auc = next(row for row in rows if row["metric_name"] == "mia_auc")
        self.assertEqual(float(auc["value"]), .5)
        self.assertTrue(all((output/item["path"]).is_file() for item in result["artifacts"]))
        with self.assertRaises(ProjectError):
            evaluate_backend_subset(self.config, inputs, output)

    def test_subset_evaluation_missing_or_stale_mia_is_not_accepted(self):
        with self.assertRaises(ProjectError):
            evaluate_backend_subset(self.config, self.inputs, self.root / "missing_mia")
        mia_dir = self.root / "new_mia"
        prepare_mia_samples({**self.config, "operation":"prepare_data"}, {"preparation_dir":self.prepared_path}, mia_dir)
        manifest = mia_dir / "mia/mia_samples.json"
        raw = json.loads(manifest.read_text(encoding="utf-8"))
        raw["samples"][0]["label"] = 0
        manifest.write_text(json.dumps(raw), encoding="utf-8")
        with self.assertRaises(ProjectError):
            evaluate_backend_subset(self.config, {**self.inputs,"mia_samples":manifest}, self.root / "stale_mia")

    def test_research_subset_is_never_presented_as_full_retain(self):
        source = self.root / "real_shape_source"
        make_source(source)
        prepared_dir = self.root / "research_preparation"
        cfg = {**CONFIG, "run_mode": "research", "memory_selection_policy": "backend_numpy_v1"}
        prepare_data(cfg, {"data_dir": source}, prepared_dir)
        config = {**cfg, "operation": "evaluate", "history": "early", "method": "M2", "model_variant": "B1",
                  "reference_policy": "paired_finetuned", "comparison_group_id": "cmp_full_shape",
                  "source_experiment_id": "exp_shape", "source_base_model_id": "model_shape"}
        prepared = load_preparation(config, prepared_dir)
        experiment = self.root / "research_shape_experiment"
        make_backend_files(experiment, config, prepared)
        out = self.root / "research_subset_import"
        import_backend_experiment(config, {"preparation_dir":prepared_dir,"experiment_dir":experiment}, out)
        report = json.loads((out / "backend_import_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["coverage"]["retain"], {"stored":1000,"prepared":9500,"complete":False})
        self.assertFalse(report["strict_step3_evaluation_compatible"])
        self.assertFalse(report["formal_step3_completion"])
        self.assertEqual(report["omitted_cohorts"], ["validation"])
        mia = self.root / "research_mia"
        prepare_mia_samples({**config, "operation":"prepare_data"}, {"preparation_dir":prepared_dir}, mia)
        converted_config = json.loads((out/"comparison_config.json").read_text(encoding="utf-8"))
        with self.assertRaises(ProjectError) as failure:
            evaluate(converted_config, {"preparation_dir":prepared_dir,
                "before_predictions":out/"before_predictions.jsonl", "after_predictions":out/"after_predictions.jsonl",
                "reference_predictions":out/"reference_predictions.jsonl", "mia_samples":mia/"mia/mia_samples.json"}, self.root/"not_full")
        self.assertEqual(failure.exception.details.get("expected_count"), 9500)
        self.assertEqual(failure.exception.details.get("actual_count"), 1000)
        with self.assertRaises(ProjectError):
            import_backend_experiment({**config, "backend_subset_sizes":{"forget":500,"retain":1000,"public_test":2000}},
                                      {"preparation_dir":prepared_dir,"experiment_dir":experiment}, self.root / "research_override")


if __name__ == "__main__":
    unittest.main()
