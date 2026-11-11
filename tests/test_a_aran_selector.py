import ast
import hashlib
import json
from pathlib import Path
import random
import unittest
import zipfile

import numpy as np

from data_pipeline.contrib.aran import create_episode as original_episode
from data_pipeline.contrib.aran import split_dataset as original_split
from data_pipeline.contrib.aran_selector import AranSelector
from data_pipeline.identifiers import make_sample_id, parse_sample_id
from data_pipeline.providers import SyntheticProvider
from data_pipeline.selection import load_selector


# Parse the archived original and adapted code in the same Python runtime.
# This avoids fixed AST hashes changing across supported Python versions.
REUSED_FUNCTIONS = {
    "split_dataset.py": ("select_indices", "make_rows", "validate_rows"),
    "create_episode.py": ("validate_train", "select_episode", "validate_partition"),
}


class AranSelectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.labels = {part: SyntheticProvider().get_labels(part) for part in ("train", "test")}

    def train_arguments(self, dataset="cifar10", version="v1", seed=21):
        selector = AranSelector(dataset, version)
        selection = selector.select_splits(self.labels, seed)
        ids = [make_sample_id(dataset, version, "train", i) for i in selection["train"]]
        labels = [int(self.labels["train"][i]) for i in selection["train"]]
        return ids, labels

    def test_reused_upstream_functions_are_unchanged(self):
        folder = Path(original_split.__file__).parent
        provenance = json.loads((folder / "UPSTREAM.json").read_text(encoding="utf-8"))
        self.assertEqual(provenance["commit"], "70721a52e4cfa360a14eb04846ce0af9517f1fc2")
        self.assertEqual(provenance["snapshot"]["path"], "ORIGINAL_SOURCE.zip")
        archive = folder / provenance["snapshot"]["path"]
        data = archive.read_bytes()
        self.assertEqual(len(data), provenance["snapshot"]["bytes"])
        self.assertEqual(hashlib.sha256(data).hexdigest(), provenance["snapshot"]["sha256"])
        with zipfile.ZipFile(archive) as source:
            for relative, record in provenance["files"].items():
                archived = source.read(relative)
                with self.subTest(archive_file=relative):
                    self.assertEqual(len(archived), record["bytes"])
                    self.assertEqual(hashlib.sha256(archived).hexdigest(), record["sha256"])
                    header = f"blob {len(archived)}".encode() + b"\0"
                    self.assertEqual(hashlib.sha1(header + archived).hexdigest(), record["git_blob_sha1"])
            for filename, names in REUSED_FUNCTIONS.items():
                original = ast.parse(source.read("data_pipeline/" + filename).decode("utf-8"))
                adapted = ast.parse((folder / filename).read_text(encoding="utf-8"))
                originals = {node.name: node for node in original.body if isinstance(node, ast.FunctionDef)}
                adaptations = {node.name: node for node in adapted.body if isinstance(node, ast.FunctionDef)}
                for name in names:
                    with self.subTest(filename=filename, function=name):
                        self.assertEqual(ast.dump(originals[name], include_attributes=False),
                                         ast.dump(adaptations[name], include_attributes=False))

    def test_eight_mock_cases_preserve_teammate_split_and_episode_indices(self):
        for dataset in ("cifar10", "svhn"):
            for seed in (21, 42):
                original_rows = original_split.make_rows(dataset, {}, self.labels, seed)
                original_split.validate_rows(original_rows)
                original_train = [row for row in original_rows if row["split"] == "train"]
                selector = AranSelector(dataset, "v2")
                selection = selector.select_splits(self.labels, seed)
                for name in selection:
                    self.assertEqual(selection[name], [r["source_index"] for r in original_rows if r["split"] == name])
                ids = [make_sample_id(dataset, "v2", "train", row["source_index"]) for row in original_train]
                labels = [row["label"] for row in original_train]
                index_by_legacy_id = {r["sample_id"]: r["source_index"] for r in original_train}
                for scenario in ("S1", "S2"):
                    with self.subTest(dataset=dataset, seed=seed, scenario=scenario):
                        legacy = original_episode.select_episode(original_train, scenario, seed)
                        actual = selector.select_episode(ids, labels, scenario, seed)
                        self.assertEqual({parse_sample_id(sid)["source_index"] for sid in actual},
                                         {index_by_legacy_id[sid] for sid in legacy})
                        self.assertEqual(len(actual), 500)
                        self.assertEqual(actual, selector.select_episode(ids, labels, scenario, seed))
                        self.assertTrue(all(parse_sample_id(sid)["dataset_version"] == "v2" for sid in actual))

    def test_explicit_factory_loads_selector(self):
        selector = load_selector({"factory": "data_pipeline.contrib.aran_selector:create_selector",
                                  "options": {"dataset_id": "svhn", "dataset_version": "v2"}})
        self.assertIsInstance(selector, AranSelector)
        self.assertEqual(selector.dataset_version, "v2")

    def test_pinned_provenance_and_original_id_mapping(self):
        selector = AranSelector("svhn", "v2")
        reference = selector.source_reference()
        self.assertEqual(reference["commit"], "70721a52e4cfa360a14eb04846ce0af9517f1fc2")
        self.assertEqual(reference["algorithm"], "python.random.Random")
        self.assertIs(reference["source_version_recorded"], False)
        self.assertEqual(selector.upstream_sample_id("svhn_v2_train_000123"), "svhn_train_000123")
        self.assertEqual(selector.upstream_sample_id("svhn_v2_test_000123"), "svhn_test_000123")
        for sample_id in ("svhn_v1_train_000123", "cifar10_v2_train_000123", "svhn_v2_train_0000123"):
            with self.subTest(sample_id=sample_id), self.assertRaises(ValueError):
                selector.upstream_sample_id(sample_id)

    def test_rejects_bool_float_negative_seeds(self):
        selector = AranSelector("cifar10")
        for seed in (True, 21.0, -1, 2**63):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                selector.select_splits(self.labels, seed)
        ids, labels = self.train_arguments()
        for seed in (True, 21.0):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                selector.select_episode(ids, labels, "S1", seed)

    def test_rejects_source_labels_and_insufficient_class_counts(self):
        selector = AranSelector("cifar10")
        for sources in ({"train": self.labels["train"]},
                        {"train": np.array([1.0]), "test": np.array([1.0])},
                        {"train": np.array([True]), "test": np.array([True])},
                        {"train": np.zeros(100, dtype=np.int64), "test": self.labels["test"]}):
            with self.subTest(sources=list(sources)), self.assertRaises(ValueError):
                selector.select_splits(sources, 21)

    def test_rejects_foreign_dataset_version_and_test_ids(self):
        ids, labels = self.train_arguments()
        for replacement in ("svhn_v1_train_000000", "cifar10_v2_train_000000", "cifar10_v1_test_000000"):
            bad = list(ids)
            bad[0] = replacement
            with self.subTest(identity=replacement), self.assertRaises(ValueError):
                AranSelector("cifar10").select_episode(bad, labels, "S1", 21)

    def test_rejects_wrong_scenario_duplicate_ids_and_float_labels(self):
        ids, labels = self.train_arguments()
        selector = AranSelector("cifar10")
        for scenario in ("S3", "", None):
            with self.subTest(scenario=scenario), self.assertRaises(ValueError):
                selector.select_episode(ids, labels, scenario, 21)
        with self.assertRaises(ValueError):
            selector.select_episode(ids[:-1], labels, "S1", 21)
        duplicate = list(ids)
        duplicate[1] = duplicate[0]
        with self.assertRaises(ValueError):
            selector.select_episode(duplicate, labels, "S1", 21)
        bad_labels = list(labels)
        bad_labels[0] = float(bad_labels[0])
        with self.assertRaises(ValueError):
            selector.select_episode(ids, bad_labels, "S1", 21)

    def test_selection_does_not_change_global_random_state(self):
        state = random.getstate()
        selector = AranSelector("cifar10")
        selector.select_splits(self.labels, 42)
        ids, labels = self.train_arguments()
        selector.select_episode(ids, labels, "S2", 42)
        self.assertEqual(random.getstate(), state)


if __name__ == "__main__":
    unittest.main()
