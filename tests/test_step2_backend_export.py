"""외부 팀 모델로 실제 추론한 출력을 기존 A 평가기에 연결하는 통합 검사."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from contracts.step2 import CLASS_NAMES, ProjectError, file_sha256, write_csv, write_json
from data_pipeline.step2_data import SAMPLE_MAP_FIELDS


MODEL_CODE = '''import torch
from torch import nn
class SpecCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 128), nn.ReLU())
        self.classifier = nn.Linear(128, 10)
    def forward(self, x):
        return self.classifier(self.features(x))
'''


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"), "torch/numpy inference test")
class BackendExportTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import torch
        self.np, self.torch = np, torch
        self.temporary = tempfile.TemporaryDirectory(prefix="a_backend_export_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.prepared = self.root / "preparation"
        self.prepared.mkdir()
        self.backend = self.root / "backend"
        self.backend.mkdir()
        (self.backend / "cnn.py").write_text(MODEL_CODE, encoding="utf-8")
        namespace = {}
        exec(MODEL_CODE, namespace)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            self.net = namespace["SpecCNN"]().eval()
        self.checkpoint = self.root / "base.pt"
        torch.save(self.net.state_dict(), self.checkpoint)
        self.config = {
            "schema_version": "1.1", "run_mode": "mock", "operation": "evaluate",
            "dataset_id": "cifar10", "dataset_version": "v1", "seed": 21, "scenario": "S1",
            "source_profile": "pipeline_v1", "memory_selection_policy": "backend_numpy_v1",
            "memory_base_per_class": 1, "memory_episode_count": 2,
            "experiment_id": "exp_test_export", "model_id": "model_external",
            "checkpoint_id": "checkpoint_external", "phase": "base", "step": 0, "batch_size": 3,
        }
        def sid(source, index):
            return f"cifar10_v1_{source}_{index:06d}"
        sets = {"forget": [sid("train", 10), sid("train", 11)],
                "retain": [sid("train", i) for i in range(10)],
                "validation": [sid("train", 12), sid("train", 13)],
                "public_test": [sid("test", 0), sid("test", 1)],
                "holdout": [sid("test", 2)]}
        self.sets = sets
        maps, labels, selection, deletions = [], [], [], []
        for group, ids in sets.items():
            for sample in ids:
                _, _, source, index_text = sample.split("_")
                index = int(index_text)
                split = "train" if group in ("forget", "retain") else group
                maps.append({"sample_id": sample, "source_sample_id": f"cifar10_{source}_{index:06d}",
                             "dataset_id": "cifar10", "dataset_version": "v1", "source_split": source,
                             "source_index": index, "split": split})
                if group != "holdout":
                    labels.append({"eval_set": group, "sample_id": sample, "label": index % 10})
                if group in ("forget", "retain"):
                    role = "episode" if group == "forget" else "base"
                    selection.append({"sample_id": sample, "class_id": index % 10, "role": role})
                    deletions.append({"sample_id": sample, "role": role})
        selection.sort(key=lambda row: (row["role"] == "episode", row["sample_id"]))
        write_csv(self.prepared / "sample_id_map.csv", maps, SAMPLE_MAP_FIELDS)
        write_csv(self.prepared / "memory_selection.csv", selection, ["sample_id", "class_id", "role"])
        write_csv(self.prepared / "deletion_manifest.csv", deletions, ["sample_id", "role"])
        write_csv(self.prepared / "evaluation_labels.csv", labels, ["eval_set", "sample_id", "label"])
        write_json(self.prepared / "eval_sets.json", sets)
        self.metadata = {**self.config, "class_names": CLASS_NAMES["cifar10"], "operation": "prepare_data",
                         "split_id": "split_mock", "deletion_request_id": "del_mock",
                         "selection_policy": {"profile": "backend_numpy_v1", "algorithm": "numpy.random.default_rng.choice"},
                         "output_hashes": {name: file_sha256(self.prepared / name) for name in
                                           ("sample_id_map.csv", "memory_selection.csv", "deletion_manifest.csv", "evaluation_labels.csv", "eval_sets.json")}}
        write_json(self.prepared / "data_preparation.json", self.metadata)
        source_ids = [row["sample_id"].replace("_v1_", "_") for row in selection]
        images = np.stack([np.full((32, 32, 3), int(sample.rsplit("_", 1)[1]) * 7, dtype=np.uint8) for sample in source_ids])
        x = torch.from_numpy(images).permute(0, 3, 1, 2).float().div(255).sub(.5).div(.5)
        with torch.inference_mode():
            features = self.net.features(x).numpy()
        self.bank = self.root / "bank.npz"
        np.savez(self.bank, ids=np.array(source_ids), labels=np.array([row["class_id"] for row in selection], dtype=np.int64),
                 roles=np.array([row["role"] for row in selection]), features=features.astype(np.float32))
        class FakeDataset:
            def __len__(inner):
                return 20
            def __getitem__(inner, index):
                return np.full((32, 32, 3), index * 7, dtype=np.uint8), index % 10
        self.factory = lambda dataset, source, raw_dir: FakeDataset()
        self.inputs = {"preparation_dir": self.prepared, "bank": self.bank, "checkpoint": self.checkpoint,
                       "raw_dir": self.root / "raw", "backend_dir": self.backend, "dataset_factory": self.factory}

    def export(self, output="export", **updates):
        from evaluation.step2_backend_export import export_backend_predictions
        return export_backend_predictions({**self.config, **updates}, self.inputs, self.root / output)

    def test_full_cohort_forward_matches_single_normalization_and_existing_evaluator(self):
        from evaluation.step2_metrics import evaluate
        result = self.export()
        output = self.root / "export"
        self.assertEqual(result["cost"]["gradient_updates"], 0)
        report = json.loads((output / "export_report.json").read_text(encoding="utf-8"))
        self.assertTrue(report["nearest_neighbors_recomputed"])
        self.assertTrue(report["checkpoint_state_unchanged"])
        self.assertFalse(report["training_provenance_verified"])
        self.assertEqual(report["coverage"], {"forget": 2, "retain": 10, "validation": 2, "public_test": 2})
        features = json.loads((output / "query_features.json").read_text(encoding="utf-8"))["features"]
        with self.torch.inference_mode():
            expected = self.net.features(self.torch.full((1, 3, 32, 32), -1.0))[0].tolist()
        self.assertEqual(features["cifar10_v1_train_000000"], expected)
        evaluate(self.config, {"preparation_dir": self.prepared, "predictions": output / "predictions.jsonl", "memory_bank": output / "bank.json"}, self.root / "metrics")
        self.assertTrue((self.root / "metrics" / "metrics" / "metrics.csv").is_file())

    def test_retain_only_bank_exports_same_model_probabilities(self):
        self.export("before")
        with self.np.load(self.bank, allow_pickle=False) as original:
            keep = original["roles"] == "base"
            after = self.root / "bank_after.npz"
            self.np.savez(after, **{key: original[key][keep] for key in original.files})
        self.inputs["bank"] = after
        self.export("after", memory_state="retain_only", phase="m1", step=1)
        def records(directory):
            return {row["sample_id"]: row for row in [json.loads(line) for line in (self.root / directory / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]}
        before, after = records("before"), records("after")
        self.assertEqual({sid: row["model_probs"] for sid, row in before.items()}, {sid: row["model_probs"] for sid, row in after.items()})
        bank = json.loads((self.root / "after" / "bank.json").read_text(encoding="utf-8"))
        self.assertTrue(all(row["role"] == "base" for row in bank["entries"]))

    def test_holdout_and_missing_context_are_rejected_before_output(self):
        for updates in ({"eval_sets": ["holdout"]}, {"phase": ""}, {"step": True}, {"batch_size": 0}, {"model_id": ""}):
            with self.subTest(updates=updates), self.assertRaises(ProjectError):
                self.export(**updates)
        self.assertFalse((self.root / "export").exists())

    def test_bad_checkpoint_is_rejected_before_output(self):
        self.torch.save({"not_a_model_key": self.torch.ones(1)}, self.checkpoint)
        with self.assertRaises(ProjectError):
            self.export()
        self.assertFalse((self.root / "export").exists())

    def test_tampered_preparation_is_rejected_before_output(self):
        with (self.prepared / "sample_id_map.csv").open("ab") as stream:
            stream.write(b"\n")
        with self.assertRaises(ProjectError):
            self.export()
        self.assertFalse((self.root / "export").exists())

    def test_existing_artifacts_are_not_overwritten(self):
        output = self.root / "export"
        output.mkdir()
        (output / "predictions.jsonl").write_text("keep me", encoding="utf-8")
        with self.assertRaises(ProjectError) as error:
            self.export()
        self.assertEqual(error.exception.code, "CONFLICT")
        self.assertEqual((output / "predictions.jsonl").read_text(encoding="utf-8"), "keep me")

    def test_missing_external_model_is_rejected(self):
        self.inputs["backend_dir"] = self.root / "missing"
        with self.assertRaises(ProjectError):
            self.export()
        self.assertFalse((self.root / "export").exists())

    def test_selected_cohorts_are_complete_and_omissions_explicit(self):
        self.export(eval_sets=["validation"])
        report = json.loads((self.root / "export" / "export_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["prediction_rows"], 2)
        self.assertEqual(set(report["omitted_eval_sets"]), {"forget", "retain", "public_test"})


if __name__ == "__main__":
    unittest.main()
