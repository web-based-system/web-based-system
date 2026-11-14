"""A Step 2 데이터 계약 테스트. 모든 합성 입력은 run_mode=mock이다."""

import csv
import importlib.util
import json
import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from contracts.step2 import ProjectError, file_sha256, write_csv
from data_pipeline.create_episode import select_episode
from data_pipeline.step2_data import (
    LABEL_FIELDS, MANIFEST_FIELDS, REQUEST_FIELDS, OUTPUT_NAMES,
    load_step1_inputs, prepare_data, read_strict_csv,
)
from data_pipeline.step2_loaders import ImageBatchLoader


CONFIG = {"schema_version": "1.1", "run_mode": "mock", "operation": "prepare_data", "dataset_id": "cifar10", "dataset_version": "v1", "seed": 21, "scenario": "S1"}


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def rewrite_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_source(root):
    """정식 수량을 유지하는 합성 원본 메타데이터. 실제 연구 증거가 아니다."""
    manifest, labeled = [], {name: [] for name in ("train", "validation", "public_test")}
    for class_id in range(10):
        for split, source, offset, count in (("train", "train", 0, 1000), ("validation", "train", 1000, 200), ("public_test", "test", 0, 200), ("holdout", "test", 200, 50)):
            width = 1200 if source == "train" else 250
            for position in range(count):
                index = class_id * width + offset + position
                sample_id = f"cifar10_{source}_{index:06d}"
                row = {"sample_id": sample_id, "dataset": "cifar10", "source_split": source, "source_index": str(index), "split": split, "seed": "21"}
                manifest.append(row)
                if split in labeled:
                    labeled[split].append({key: row[key] for key in LABEL_FIELDS if key != "label"} | {"label": str(class_id)})
    write_csv(root / "manifests/split_manifest.csv", manifest, MANIFEST_FIELDS)
    for split, rows in labeled.items():
        write_csv(root / f"labeled/{split}_labels.csv", rows, LABEL_FIELDS)
    requests = []
    for scenario in ("S1", "S2"):
        for sample_id in sorted(select_episode(labeled["train"], scenario, 21)):
            requests.append({"request_id": f"cifar10_seed21_{scenario}", "dataset": "cifar10", "seed": "21", "scenario": scenario, "sample_id": sample_id})
    write_csv(root / "forget_requests.csv", requests, REQUEST_FIELDS)
    # 유효한 정답 CSV조차 아니다. prepare_data가 이 파일을 읽지 않음을 확인한다.
    (root / "holdout").mkdir()
    (root / "holdout/holdout_labels.csv").write_bytes(b"DO NOT READ HOLDOUT LABELS\xff")


class Step2DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="step2_data_contract_")
        cls.root = Path(cls.temporary.name)
        cls.source = cls.root / "source"
        make_source(cls.source)
        cls.prepared = cls.root / "prepared"
        cls.result = prepare_data(CONFIG, {"data_dir": cls.source}, cls.prepared)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setUp(self):
        self.case = tempfile.TemporaryDirectory(prefix="step2_data_case_")
        self.case_root = Path(self.case.name)

    def tearDown(self):
        self.case.cleanup()

    def copied_source(self):
        destination = self.case_root / "source"
        shutil.copytree(self.source, destination)
        return destination

    def test_exact_output_counts_roles_and_mapping(self):
        self.assertEqual({p.name for p in self.prepared.iterdir()}, set(OUTPUT_NAMES))
        mapping = read_csv(self.prepared / "sample_id_map.csv")
        self.assertEqual(len(mapping), 14500)
        self.assertEqual(len({r["sample_id"] for r in mapping}), 14500)
        self.assertEqual(len({r["source_sample_id"] for r in mapping}), 14500)
        self.assertTrue(all(r["sample_id"].startswith("cifar10_v1_") for r in mapping))
        deletion = read_csv(self.prepared / "deletion_manifest.csv")
        self.assertEqual(Counter(r["role"] for r in deletion), {"base": 9500, "episode": 500})
        memory = read_csv(self.prepared / "memory_selection.csv")
        self.assertEqual(len(memory), 1500)
        self.assertEqual(len({r["sample_id"] for r in memory}), 1500)
        self.assertEqual(Counter(int(r["class_id"]) for r in memory if r["role"] == "base"), {c: 100 for c in range(10)})
        self.assertEqual(Counter(int(r["class_id"]) for r in memory if r["role"] == "episode"), {c: 50 for c in range(10)})

    def test_repeated_preparation_is_byte_identical_and_preserves_inputs(self):
        before = {str(p.relative_to(self.source)): p.read_bytes() for p in self.source.rglob("*") if p.is_file()}
        other = self.case_root / "repeat"
        progress = []
        prepare_data(CONFIG, {"data_dir": self.source}, other, progress.append)
        for name in OUTPUT_NAMES:
            self.assertEqual((other / name).read_bytes(), (self.prepared / name).read_bytes())
        self.assertEqual(before, {str(p.relative_to(self.source)): p.read_bytes() for p in self.source.rglob("*") if p.is_file()})
        self.assertEqual(progress[-1]["stage"], "prepare_data")

    def test_s2_memory_contains_only_class3_episode(self):
        output = self.case_root / "s2"
        result = prepare_data({**CONFIG, "scenario": "S2"}, {"data_dir": self.source}, output)
        memory = read_csv(output / "memory_selection.csv")
        self.assertEqual(Counter(int(r["class_id"]) for r in memory if r["role"] == "episode"), {3: 500})
        self.assertEqual(result["metadata"]["counts"]["memory_total"], 1500)
        self.assertNotEqual(result["metadata"]["deletion_request_id"], self.result["metadata"]["deletion_request_id"])
        self.assertEqual(result["metadata"]["split_id"], self.result["metadata"]["split_id"])

    def test_holdout_is_only_unlabeled_ids(self):
        labels = read_csv(self.prepared / "evaluation_labels.csv")
        self.assertEqual(len(labels), 14000)
        self.assertEqual(Counter(r["eval_set"] for r in labels), {"forget": 500, "retain": 9500, "validation": 2000, "public_test": 2000})
        sets = json.loads((self.prepared / "eval_sets.json").read_text(encoding="utf-8"))
        self.assertEqual(len(sets["holdout"]), 500)
        self.assertFalse({r["sample_id"] for r in labels} & set(sets["holdout"]))
        self.assertNotIn("holdout/holdout_labels.csv", self.result["metadata"]["input_hashes"])

    def test_output_overwrite_is_rejected(self):
        with self.assertRaises(ProjectError) as error:
            prepare_data(CONFIG, {"data_dir": self.source}, self.prepared)
        self.assertEqual(error.exception.code, "CONFLICT")

    def test_mixed_seed_in_late_manifest_row_is_rejected(self):
        source = self.copied_source()
        path = source / "manifests/split_manifest.csv"
        rows = read_csv(path)
        rows[-1]["seed"] = "42"
        rewrite_csv(path, rows, MANIFEST_FIELDS)
        with self.assertRaises(ProjectError):
            load_step1_inputs(CONFIG, {"data_dir": source})

    def test_duplicate_manifest_id_is_rejected(self):
        source = self.copied_source()
        path = source / "manifests/split_manifest.csv"
        rows = read_csv(path)
        rows[-1] = dict(rows[0])
        rewrite_csv(path, rows, MANIFEST_FIELDS)
        with self.assertRaises(ProjectError):
            load_step1_inputs(CONFIG, {"data_dir": source})

    def test_correct_size_but_wrong_episode_ids_are_rejected(self):
        source = self.copied_source()
        path = source / "forget_requests.csv"
        rows = read_csv(path)
        selected = {r["sample_id"] for r in rows if r["scenario"] == "S1"}
        train = read_csv(source / "labeled/train_labels.csv")
        changed = next(r for r in rows if r["scenario"] == "S1")
        old_label = next(r["label"] for r in train if r["sample_id"] == changed["sample_id"])
        changed["sample_id"] = next(r["sample_id"] for r in train if r["label"] == old_label and r["sample_id"] not in selected)
        rewrite_csv(path, rows, REQUEST_FIELDS)
        with self.assertRaises(ProjectError):
            load_step1_inputs(CONFIG, {"data_dir": source})

    def test_label_metadata_mismatch_is_rejected(self):
        source = self.copied_source()
        path = source / "labeled/validation_labels.csv"
        rows = read_csv(path)
        rows[0]["source_index"] = "999999"
        rewrite_csv(path, rows, LABEL_FIELDS)
        with self.assertRaises(ProjectError):
            load_step1_inputs(CONFIG, {"data_dir": source})

    def test_header_and_extra_cell_validation(self):
        path = self.case_root / "bad.csv"
        path.write_text("sample_id,label\na,3,extra\n", encoding="utf-8")
        with self.assertRaises(ProjectError):
            read_strict_csv(path, ["sample_id", "label"])

    def test_loader_resolves_only_explicit_ids_and_guards_holdout(self):
        loader = ImageBatchLoader(self.prepared, self.case_root / "raw")
        self.assertEqual(loader.resolve_sample_id("cifar10_train_000000"), "cifar10_v1_train_000000")
        with self.assertRaises(ProjectError):
            loader.resolve_sample_id("svhn_train_000000")
        with self.assertRaises(ProjectError):
            loader.load([loader.eval_sets["holdout"][0]])
        with self.assertRaises(ProjectError):
            loader.load_holdout([loader.eval_sets["retain"][0]])

    def test_loader_detects_changed_preparation_files(self):
        copied = self.case_root / "prepared"
        shutil.copytree(self.prepared, copied)
        path = copied / "sample_id_map.csv"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaises(ProjectError) as error:
            ImageBatchLoader(copied, self.case_root / "raw")
        self.assertEqual(error.exception.code, "CONFLICT")

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"), "torch/numpy image loader test")
    def test_image_batch_normalizes_once_and_holdout_has_no_labels(self):
        import numpy as np
        import torch
        calls = []
        class FakeDataset:
            def __init__(self, source): self.source = source
            def __len__(self): return 12000 if self.source == "train" else 2500
            def __getitem__(self, index):
                return np.full((32, 32, 3), index % 256, dtype=np.uint8), index // (1200 if self.source == "train" else 250)
        def factory(dataset, source, raw_dir):
            calls.append((dataset, source))
            return FakeDataset(source)
        loader = ImageBatchLoader(self.prepared, self.case_root / "raw", factory)
        batch = loader.load(["cifar10_train_000000", "cifar10_v1_train_001200"])
        self.assertEqual(batch["inputs"].shape, (2, 3, 32, 32))
        self.assertEqual(batch["inputs"].dtype, torch.float32)
        self.assertEqual(batch["labels"].dtype, torch.int64)
        self.assertEqual(batch["labels"].tolist(), [0, 1])
        self.assertTrue(torch.equal(batch["inputs"][0], torch.full((3, 32, 32), -1.0)))
        self.assertTrue(torch.equal(batch["inputs"], loader.load(batch["sample_ids"])["inputs"]))
        holdout = loader.load_holdout(loader.eval_sets["holdout"][:2])
        self.assertEqual(set(holdout), {"sample_ids", "inputs"})
        self.assertEqual(holdout["inputs"].shape, (2, 3, 32, 32))
        self.assertEqual(calls, [("cifar10", "train"), ("cifar10", "test")])


if __name__ == "__main__":
    unittest.main()
