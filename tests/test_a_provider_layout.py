import hashlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

from data_pipeline.providers import TorchvisionProvider, load_provider


class ProviderLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_root = Path(__file__).resolve().parents[1] / ".test-tmp"
        cls.temp_root.mkdir(exist_ok=True)

    def fake_torchvision(self, calls):
        class FakeSVHN:
            def __init__(self, location, split, download, transform, target_transform):
                calls.append((Path(location), split, download))
                self.filename = split + "_32x32.mat"
                self.url = "https://example.invalid/" + self.filename
                path = Path(location) / self.filename
                if not path.exists():
                    raise RuntimeError("Expected preserved source file is missing")
                self.labels = np.array([0, 9], dtype=np.int64)
                self.data = np.zeros((2, 3, 32, 32), dtype=np.uint8)
        module = types.ModuleType("torchvision")
        module.datasets = types.SimpleNamespace(SVHN=FakeSVHN)
        return module

    def test_default_subdirectory_and_explicit_flat_root_load_and_hash_same_layout(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as temporary:
            root = Path(temporary)
            (root / "svhn").mkdir()
            for part in ("train", "test"):
                (root / (part + "_32x32.mat")).write_bytes(("flat-" + part).encode())
                (root / "svhn" / (part + "_32x32.mat")).write_bytes(("nested-" + part).encode())
            for subdir, prefix, expected in [("svhn", "nested-", root / "svhn"), ("", "flat-", root)]:
                with self.subTest(subdir=subdir):
                    calls = []
                    spec = {"type": "torchvision", "root": str(root), "download": False}
                    if not subdir:
                        spec["svhn_subdir"] = ""
                    provider = load_provider(spec, "svhn", "v1")
                    with patch.dict(sys.modules, {"torchvision": self.fake_torchvision(calls)}), patch(
                            "importlib.metadata.version", return_value="test-only"):
                        self.assertEqual(provider.get_labels("train").tolist(), [0, 9])
                        manifest = provider.source_manifest()
                    self.assertEqual(calls, [(expected, "train", False), (expected, "test", False)])
                    expected_paths = [((Path(subdir) / (part + "_32x32.mat")).as_posix())
                                      for part in ("train", "test")]
                    self.assertEqual([row["path"] for row in manifest["files"]], expected_paths)
                    self.assertEqual([row["sha256"] for row in manifest["files"]],
                                     [hashlib.sha256((prefix + part).encode()).hexdigest() for part in ("train", "test")])

    def test_layout_does_not_fall_back_or_move_an_existing_flat_source(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as temporary:
            root = Path(temporary)
            source = root / "train_32x32.mat"
            source.write_bytes(b"preserve-this")
            calls = []
            default = TorchvisionProvider("svhn", root)
            with patch.dict(sys.modules, {"torchvision": self.fake_torchvision(calls)}):
                with self.assertRaises(RuntimeError):
                    default.get_labels("train")
            self.assertEqual(source.read_bytes(), b"preserve-this")
            self.assertFalse((root / "svhn").exists())
            self.assertEqual(calls, [(root / "svhn", "train", False)])

    def test_relative_nested_subdirectory_is_supported(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as temporary:
            root = Path(temporary)
            nested = root / "preserved" / "svhn"
            nested.mkdir(parents=True)
            (nested / "train_32x32.mat").write_bytes(b"source")
            calls = []
            provider = TorchvisionProvider("svhn", root, svhn_subdir="preserved/svhn")
            with patch.dict(sys.modules, {"torchvision": self.fake_torchvision(calls)}):
                self.assertEqual(provider.get_labels("train").tolist(), [0, 9])
            self.assertEqual(calls, [(nested, "train", False)])

    def test_absolute_drive_and_escaping_subdirectories_are_rejected(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as temporary:
            root = Path(temporary)
            bad_values = [None, True, "../outside", "..\\outside", "/outside", "\\outside",
                          "C:/outside", "C:outside", "\\\\server\\share"]
            for value in bad_values:
                with self.subTest(value=value), self.assertRaises(ValueError):
                    load_provider({"type": "torchvision", "root": str(root), "svhn_subdir": value}, "svhn")

    def test_svhn_layout_does_not_change_cifar_source_root(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as temporary:
            root = Path(temporary)
            calls = []
            class FakeCIFAR10:
                def __init__(self, location, train, download, transform, target_transform):
                    calls.append((Path(location), train, download))
                    self.targets = [0, 9]
                    self.data = np.zeros((2, 32, 32, 3), dtype=np.uint8)
            module = types.ModuleType("torchvision")
            module.datasets = types.SimpleNamespace(CIFAR10=FakeCIFAR10)
            provider = load_provider({"type": "torchvision", "root": str(root), "svhn_subdir": ""}, "cifar10")
            with patch.dict(sys.modules, {"torchvision": module}):
                self.assertEqual(provider.get_labels("train").tolist(), [0, 9])
            self.assertEqual(calls, [(root, True, False)])


if __name__ == "__main__":
    unittest.main()
