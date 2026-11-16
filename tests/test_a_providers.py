import hashlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_pipeline.providers import SyntheticProvider, TorchvisionProvider, load_provider, validate_provider
from data_pipeline.loaders import load_holdout_batch, load_labeled_batch


class ProviderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_root = Path(__file__).resolve().parents[1] / ".test-tmp"
        cls.temp_root.mkdir(exist_ok=True)

    def test_synthetic_is_deterministic_and_explicitly_mock(self):
        provider = SyntheticProvider("svhn")
        self.assertEqual(provider.run_mode, "mock")
        self.assertEqual(provider.source_manifest()["source_urls"], [])
        self.assertIsNone(provider.source_manifest()["official_split_counts"])
        np.testing.assert_array_equal(provider.get_image("test", 23), SyntheticProvider("svhn").get_image("test", 23))
        self.assertEqual(np.bincount(provider.get_labels("train")).tolist(), [5000] * 10)

    def test_synthetic_index_and_split_validation(self):
        provider = SyntheticProvider()
        for part, index in [("extra", 0), ("train", -1), ("test", 10000), ("test", True), ("test", 1.0)]:
            with self.subTest(part=part, index=index), self.assertRaises(ValueError):
                provider.get_image(part, index)

    def test_provider_choice_never_silently_falls_back(self):
        for spec in [{}, {"type": "missing"}, {"type": "synthetic", "run_mode": "research"},
                     {"type": "torchvision"}, {"type": "torchvision", "root": ".", "download": "false"}]:
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                load_provider(spec, "cifar10", "v1")

    def test_teammate_factory_receives_explicit_identity_and_options(self):
        module = types.ModuleType("a_teammate_test_provider")
        received = {}
        def create(**kwargs):
            received.update(kwargs)
            return SyntheticProvider(kwargs["dataset_id"], kwargs["dataset_version"])
        module.create = create
        with patch.dict(sys.modules, {module.__name__: module}):
            provider = load_provider({"factory": module.__name__ + ":create", "options": {"cache": "local"}}, "svhn", "v2")
        self.assertEqual(received, {"dataset_id": "svhn", "dataset_version": "v2", "cache": "local"})
        self.assertEqual(provider.dataset_version, "v2")

    def test_custom_provider_must_declare_identity_mode_and_class_order(self):
        provider = SyntheticProvider()
        for attribute, value in [("dataset_version", "v2"), ("run_mode", "unknown"),
                                 ("class_names", list(reversed(provider.class_names)))]:
            original = getattr(provider, attribute)
            setattr(provider, attribute, value)
            with self.subTest(attribute=attribute), self.assertRaises(ValueError):
                validate_provider(provider, "cifar10", "v1")
            setattr(provider, attribute, original)

    def test_torchvision_svhn_zero_label_is_not_remapped_and_files_are_hashed(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as temporary:
            root = Path(temporary)
            (root / "svhn").mkdir()
            class FakeSVHN:
                def __init__(self, location, split, download, transform, target_transform):
                    self.data = np.zeros((2, 3, 32, 32), dtype=np.uint8)
                    self.labels = np.array([0, 9], dtype=np.int64)
                    self.filename = split + "_32x32.mat"
                    self.url = "https://example.invalid/" + self.filename
                    (Path(location) / self.filename).write_bytes(split.encode())
            module = types.ModuleType("torchvision")
            module.datasets = types.SimpleNamespace(SVHN=FakeSVHN)
            provider = TorchvisionProvider("svhn", root)
            with patch.dict(sys.modules, {"torchvision": module}), patch("importlib.metadata.version", return_value="test-only"):
                self.assertEqual(provider.get_labels("train").tolist(), [0, 9])
                manifest = provider.source_manifest()
                self.assertEqual(provider.get_image("train", 0).shape, (3, 32, 32))
            self.assertEqual(manifest["official_split_counts"], {"train": 2, "test": 2})
            self.assertEqual(manifest["files"][0]["sha256"], hashlib.sha256(b"train").hexdigest())

    def test_labeled_batch_normalizes_once_with_labels_in_id_order(self):
        provider = SyntheticProvider()
        ids = ["cifar10_v1_train_000023", "cifar10_v1_test_000017"]
        batch = load_labeled_batch(ids, provider)
        self.assertEqual(batch["sample_ids"], ids)
        self.assertEqual(batch["inputs"].shape, (2, 3, 32, 32))
        self.assertEqual(batch["inputs"].dtype, np.float32)
        self.assertEqual(batch["labels"].dtype, np.int64)
        self.assertEqual(batch["labels"].tolist(), [3, 7])
        expected = (provider.get_image("train", 23).astype(np.float32) / np.float32(255) - np.float32(.5)) / np.float32(.5)
        np.testing.assert_array_equal(batch["inputs"][0], expected)

    def test_labeled_batch_rejects_foreign_id_or_already_normalized_image(self):
        provider = SyntheticProvider()
        for identity in ["svhn_v1_train_000001", "cifar10_v2_train_000001", "cifar10_v1_test_999999"]:
            with self.subTest(identity=identity), self.assertRaises(ValueError):
                load_labeled_batch([identity], provider)
        with patch.object(provider, "get_image", return_value=np.zeros((3, 32, 32), dtype=np.float32)):
            with self.assertRaises(ValueError):
                load_labeled_batch(["cifar10_v1_train_000001"], provider)

    def test_holdout_returns_only_inputs_and_does_not_read_labels(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as temporary:
            root = Path(temporary)
            Image.fromarray(np.full((32, 32, 3), 255, dtype=np.uint8)).save(root / "input.png")
            (root / "holdout_inputs.csv").write_text("sample_id,input_path\ncifar10_v1_test_000001,input.png\n", encoding="utf-8")
            (root / "holdout_labels.csv").write_text("SHOULD NEVER BE READ", encoding="utf-8")
            original_open = Path.open
            def guarded_open(path, *args, **kwargs):
                self.assertNotEqual(path.name, "holdout_labels.csv")
                return original_open(path, *args, **kwargs)
            with patch.object(Path, "open", guarded_open):
                result = load_holdout_batch(root / "holdout_inputs.csv", root)
            self.assertEqual(set(result), {"sample_ids", "inputs"})
            self.assertTrue(np.all(result["inputs"] == 1))

    def test_holdout_rejects_labels_paths_duplicates_and_training_samples(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as temporary:
            root = Path(temporary)
            Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(root / "input.png")
            cases = [
                "sample_id,input_path,label\ncifar10_v1_test_000001,input.png,1\n",
                "sample_id,input_path\ncifar10_v1_train_000001,input.png\n",
                "sample_id,input_path\ncifar10_v1_test_000001,../input.png\n",
                "sample_id,input_path\ncifar10_v1_test_000001," + (root / "input.png").as_posix() + "\n",
                "sample_id,input_path\ncifar10_v1_test_000001,input.png\ncifar10_v1_test_000001,input.png\n",
            ]
            for content in cases:
                (root / "inputs.csv").write_text(content, encoding="utf-8")
                with self.subTest(content=content), self.assertRaises(ValueError):
                    load_holdout_batch(root / "inputs.csv", root)


if __name__ == "__main__":
    unittest.main()
