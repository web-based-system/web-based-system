import collections
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from data_pipeline.identifiers import parse_sample_id
from data_pipeline.io import file_hash
from data_pipeline.providers import SyntheticProvider
from scripts.generate_a_fixtures import generate_fixtures

ROOT = Path(__file__).resolve().parents[1]


class ASourceFixtureTests(unittest.TestCase):
    def test_twenty_samples_preserve_source_identity_labels_and_pixels(self):
        samples = json.loads((ROOT / "fixtures/samples.json").read_text(encoding="utf-8"))
        provider = SyntheticProvider("cifar10", "v1")
        labels = provider.get_labels("train")
        self.assertEqual(samples["schema_version"], "1.1")
        self.assertEqual(samples["run_mode"], "mock")
        self.assertEqual(samples["class_names"], provider.class_names)
        self.assertEqual(samples["source"]["revision"], provider.source_manifest()["revision"])
        self.assertEqual(len(samples["items"]), 20)
        self.assertEqual(len({r["sample_id"] for r in samples["items"]}), 20)
        self.assertEqual(collections.Counter(r["label"] for r in samples["items"]),
                         collections.Counter({c: 2 for c in range(10)}))
        self.assertEqual(collections.Counter(r["role"] for r in samples["items"]),
                         collections.Counter({"base": 10, "episode": 10}))
        for row in samples["items"]:
            identity = parse_sample_id(row["sample_id"])
            self.assertEqual(identity, {key: row[key] for key in
                             ("dataset_id", "dataset_version", "source_split", "source_index")})
            self.assertEqual(row["label"], int(labels[row["source_index"]]))
            path = ROOT / row["input_path"]
            self.assertEqual(file_hash(path), row["sha256"])
            with Image.open(path) as image:
                self.assertEqual(image.mode, "RGB")
                self.assertEqual(image.size, (32, 32))
                self.assertTrue(np.array_equal(np.asarray(image).transpose(2, 0, 1),
                                               provider.get_image("train", row["source_index"])))

    def test_dataset_fixture_matches_source_class_orders(self):
        bundle = json.loads((ROOT / "fixtures/datasets.json").read_text(encoding="utf-8"))
        self.assertEqual(bundle["schema_version"], "1.1")
        self.assertEqual(bundle["run_mode"], "mock")
        self.assertEqual([r["dataset_id"] for r in bundle["items"]], ["cifar10", "svhn"])
        for row in bundle["items"]:
            self.assertEqual(row["dataset_version"], "v1")
            self.assertEqual(row["modality"], "image")
            self.assertEqual(row["image_shape"], [3, 32, 32])
            self.assertEqual(row["class_names"], SyntheticProvider(row["dataset_id"]).class_names)

    def test_generation_in_empty_roots_is_deterministic_and_source_only(self):
        parent = ROOT / ".test-tmp"
        parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="a-fixtures-", dir=parent) as temporary:
            first, second = Path(temporary) / "first", Path(temporary) / "second"
            generate_fixtures(first)
            generate_fixtures(second)
            records = lambda root: {p.relative_to(root).as_posix(): file_hash(p)
                                    for p in root.rglob("*") if p.is_file()}
            self.assertEqual(records(first), records(second))
            self.assertEqual(set(records(first)), {
                "fixtures/samples.json", "fixtures/datasets.json",
                *[f"fixtures/images/cifar10_v1_train_{i:06d}.png" for i in range(20)],
            })
            self.assertFalse((first / "fixtures/metrics.json").exists())


if __name__ == "__main__":
    unittest.main()
