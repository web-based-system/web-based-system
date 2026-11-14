"""명시적인 이전 CSV/모델 선정 정책 연결. 합성 입력은 mock으로만 검사한다."""

import csv
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from contracts.step2 import ProjectError, validate_config, write_csv
from data_pipeline.step2_data import OUTPUT_NAMES, load_step1_inputs, prepare_data, select_memory_samples
from data_pipeline.step2_loaders import ImageBatchLoader
from tests.test_step2_data import CONFIG, make_source, read_csv, rewrite_csv


def make_legacy(root, seed=21, dataset="cifar10"):
    """Full-count mock LSY export with original ID and NumPy Episode order."""
    source = root / "pipeline"
    make_source(source)
    manifest = read_csv(source / "manifests/split_manifest.csv")
    aliases = {r["sample_id"]: f"{dataset}-{r['source_split']}-{int(r['source_index']):05d}" for r in manifest}
    export = root / f"{dataset}_seed{seed}"
    write_csv(export / "manifests/split_manifest.csv", [
        {"image_id": aliases[r["sample_id"]], "split": r["split"], "source_part": r["source_split"], "source_index": r["source_index"]} for r in manifest
    ], ["image_id", "split", "source_part", "source_index"])
    train = None
    for split in ("train", "validation", "public_test"):
        rows = read_csv(source / f"labeled/{split}_labels.csv")
        # Deliberately use a non-ID order: NumPy selection is sensitive to rows.
        random.Random(80).shuffle(rows)
        converted = [{"image_id": aliases[r["sample_id"]], "label": r["label"]} for r in rows]
        write_csv(export / f"labeled/{split}_labels.csv", converted, ["image_id", "label"])
        if split == "train":
            train = converted
    y = np.array([int(r["label"]) for r in train])
    for scenario in ("S1", "S2"):
        rng, picked = np.random.default_rng(seed), []
        for c in (range(10) if scenario == "S1" else [3]):
            picked.extend(rng.choice(np.flatnonzero(y == c), size=50 if scenario == "S1" else 500, replace=False).tolist())
        picked = set(picked)
        folder = export / "deletion" / (f"{scenario}_seed{seed}" + ("_class3" if scenario == "S2" else ""))
        for role in ("base", "episode"):
            write_csv(folder / f"{role}.csv", [row for i, row in enumerate(train) if (i in picked) == (role == "episode")], ["image_id", "label"])
    (export / "holdout").mkdir()
    (export / "holdout/holdout_labels.csv").write_bytes(b"NO HOLDOUT ACCESS\xff")
    return export


class DataCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix="data_compat_")
        cls.root = Path(cls.directory.name)
        cls.pipeline = cls.root / "pipeline_source"
        make_source(cls.pipeline)
        cls.legacy = make_legacy(cls.root / "legacy_source")

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def setUp(self):
        self.case = tempfile.TemporaryDirectory(prefix="data_compat_case_")
        self.case_root = Path(self.case.name)

    def tearDown(self):
        self.case.cleanup()

    def test_unknown_or_nonstring_profiles_are_rejected(self):
        for key in ("source_profile", "memory_selection_policy"):
            for value in ("auto", "", None, True, [], {}):
                with self.subTest(key=key, value=value), self.assertRaises(ProjectError):
                    validate_config({**CONFIG, key: value})

    def test_default_prepare_remains_identical_without_profile_keys(self):
        prepared = self.case_root / "default"
        result = prepare_data(CONFIG, {"data_dir": self.pipeline}, prepared)
        self.assertNotIn("source_profile", result["metadata"])
        self.assertNotIn("memory_selection_policy", result["metadata"])
        explicit = self.case_root / "explicit"
        prepare_data({**CONFIG, "source_profile": "pipeline_v1", "memory_selection_policy": "a_python_v1"}, {"data_dir": self.pipeline}, explicit)
        for name in OUTPUT_NAMES[:-1]:
            self.assertEqual((prepared / name).read_bytes(), (explicit / name).read_bytes())

    def test_backend_memory_selection_uses_original_row_positions(self):
        data = load_step1_inputs(CONFIG, {"data_dir": self.pipeline})
        labels = data["labels"]
        episode = {r["sample_id"] for r in data["requests"]["cifar10_seed21_S1"]}
        base_order = [sid for sid in data["train_order"] if sid not in episode]
        random.Random(442).shuffle(base_order)
        selected = select_memory_samples(set(base_order), episode, labels, 21, policy="backend_numpy_v1", base_order=base_order)
        y = np.array([labels[sid] for sid in base_order])
        rng, indexes = np.random.default_rng(21), []
        for c in range(10):
            indexes.extend(rng.choice(np.flatnonzero(y == c), size=100, replace=False).tolist())
        expected = [base_order[i] for i in sorted(indexes)] + sorted(episode)
        self.assertEqual([r["sample_id"] for r in selected], expected)
        reordered = select_memory_samples(base_order, episode, labels, 21, policy="backend_numpy_v1", base_order=sorted(base_order))
        self.assertNotEqual({r["sample_id"] for r in selected}, {r["sample_id"] for r in reordered})
        with self.assertRaises(ProjectError):
            select_memory_samples(base_order, episode, labels, 21, policy="backend_numpy_v1")

    def test_backend_policy_is_recorded_and_bound_to_output_hash(self):
        config = {**CONFIG, "memory_selection_policy": "backend_numpy_v1"}
        result = prepare_data(config, {"data_dir": self.pipeline}, self.case_root / "backend")
        self.assertEqual(result["metadata"]["memory_selection_policy"], "backend_numpy_v1")
        self.assertEqual(result["metadata"]["selection_policy"]["algorithm"], "numpy.random.default_rng.choice")
        default = prepare_data(CONFIG, {"data_dir": self.pipeline}, self.case_root / "default")
        self.assertNotEqual(result["metadata"]["memory_selection_hash"], default["metadata"]["memory_selection_hash"])
        self.assertEqual(result["metadata"]["split_id"], default["metadata"]["split_id"])

    def test_lsy_preserves_source_ids_and_does_not_open_holdout_labels(self):
        config = {**CONFIG, "source_profile": "lsy_step1", "memory_selection_policy": "backend_numpy_v1"}
        original_open = Path.open
        seen = []
        def guarded(path, *args, **kwargs):
            seen.append(str(path))
            if path.name == "holdout_labels.csv":
                raise AssertionError("Holdout labels must never be opened")
            return original_open(path, *args, **kwargs)
        before = {p.relative_to(self.legacy).as_posix(): p.read_bytes() for p in self.legacy.rglob("*") if p.is_file()}
        with patch.object(Path, "open", guarded):
            result = prepare_data(config, {"data_dir": self.legacy}, self.case_root / "lsy")
            loader = ImageBatchLoader(self.case_root / "lsy", self.case_root / "raw")
            self.assertEqual(loader.resolve_sample_id("cifar10-train-00000"), "cifar10_v1_train_000000")
            with self.assertRaises(ProjectError):
                loader.resolve_sample_id("cifar10_train_000000")
        self.assertFalse(any(Path(name).name == "holdout_labels.csv" for name in seen))
        self.assertEqual(before, {p.relative_to(self.legacy).as_posix(): p.read_bytes() for p in self.legacy.rglob("*") if p.is_file()})
        metadata = result["metadata"]
        self.assertEqual(metadata["source_profile"], "lsy_step1")
        self.assertTrue(metadata["source_split_id"].startswith("lsy_split_"))
        self.assertEqual(metadata["source_request_id"], "lsy:deletion/S1_seed21")
        self.assertFalse(metadata["source_split_seed_verified"])
        self.assertNotIn("holdout/holdout_labels.csv", metadata["input_hashes"])
        for row in read_csv(self.case_root / "lsy/sample_id_map.csv"):
            self.assertIn("-", row["source_sample_id"])

    def test_lsy_requires_explicit_source_profile(self):
        with self.assertRaises(ProjectError):
            prepare_data(CONFIG, {"data_dir": self.legacy}, self.case_root / "wrong_profile")

    def test_lsy_loader_reads_pixels_by_recorded_index_and_normalizes_once(self):
        prepared = self.case_root / "pixels"
        prepare_data({**CONFIG, "source_profile": "lsy_step1"}, {"data_dir": self.legacy}, prepared)
        class Dataset:
            def __init__(self, source):
                self.source = source
            def __len__(self):
                return 12000 if self.source == "train" else 2500
            def __getitem__(self, index):
                return np.full((32, 32, 3), 255, dtype=np.uint8), index // (1200 if self.source == "train" else 250)
        loader = ImageBatchLoader(prepared, self.case_root / "raw", dataset_factory=lambda dataset, source, root: Dataset(source))
        batch = loader.load(["cifar10-train-00000"])
        self.assertEqual(batch["sample_ids"], ["cifar10_v1_train_000000"])
        self.assertEqual(batch["labels"].tolist(), [0])
        self.assertEqual(tuple(batch["inputs"].shape), (1, 3, 32, 32))
        self.assertTrue(bool((batch["inputs"] == 1.0).all()))
        holdout = loader.load_holdout(loader.eval_sets["holdout"][:1])
        self.assertNotIn("labels", holdout)

    def test_lsy_s2_only_needs_selected_request_and_retains_class3_episode(self):
        config = {**CONFIG, "scenario": "S2", "source_profile": "lsy_step1"}
        result = prepare_data(config, {"data_dir": self.legacy}, self.case_root / "s2")
        memory = read_csv(self.case_root / "s2/memory_selection.csv")
        self.assertEqual([int(r["class_id"]) for r in memory if r["role"] == "episode"], [3] * 500)
        self.assertEqual(result["metadata"]["source_request_id"], "lsy:deletion/S2_seed21_class3")

    def test_lsy_rejects_wrong_same_class_episode_and_base_label(self):
        import shutil
        for failure in ("episode", "label"):
            with self.subTest(failure=failure):
                source = self.case_root / failure
                shutil.copytree(self.legacy, source)
                path = source / "deletion/S1_seed21/episode.csv"
                rows = read_csv(path)
                if failure == "episode":
                    base_path = source / "deletion/S1_seed21/base.csv"
                    base = read_csv(base_path)
                    index = next(i for i, r in enumerate(base) if r["label"] == rows[0]["label"])
                    rows[0], base[index] = base[index], rows[0]
                    rewrite_csv(base_path, base, ["image_id", "label"])
                else:
                    rows[0]["label"] = str((int(rows[0]["label"]) + 1) % 10)
                rewrite_csv(path, rows, ["image_id", "label"])
                with self.assertRaises(ProjectError):
                    load_step1_inputs({**CONFIG, "source_profile": "lsy_step1"}, {"data_dir": source})


if __name__ == "__main__":
    unittest.main()
