"""Replaceable image sources; no Flask, database, or model dependency.

Internal versions such as v1 identify a team's preserved source files, rather
than an official dataset release. Custom providers use the same small protocol.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
from pathlib import Path, PureWindowsPath
import re

import numpy as np


CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog",
                   "frog", "horse", "ship", "truck"]
SOURCE_URLS = {
    "cifar10": "https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.CIFAR10.html",
    "svhn": "https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.SVHN.html",
}


def _identity(dataset_id, dataset_version):
    if dataset_id not in SOURCE_URLS:
        raise ValueError("Supported image datasets are cifar10 and svhn")
    if not isinstance(dataset_version, str) or not re.fullmatch(r"v[1-9][0-9]*", dataset_version):
        raise ValueError("An explicit internal dataset version such as v1 is required")


def _part(source_split):
    if source_split not in ("train", "test"):
        raise ValueError("Only official train/test source splits are supported")


def _labels(values):
    array = np.asarray(values)
    if array.ndim != 1 or not np.issubdtype(array.dtype, np.integer):
        raise ValueError("Source labels must be a one-dimensional integer array")
    if array.size == 0 or np.any((array < 0) | (array > 9)):
        raise ValueError("Source labels must use classes 0 through 9")
    return array.astype(np.int64, copy=True)


def _index(index, count):
    if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
        raise ValueError("Source index must be an integer")
    if not 0 <= index < count:
        raise ValueError("Source index is outside the preserved dataset")


def _file_record(path, root):
    path, root = Path(path), Path(root)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": path.relative_to(root).as_posix(), "sha256": digest.hexdigest(),
            "bytes": path.stat().st_size}


def _relative_directory(root, value):
    """Resolve an explicit layout inside the chosen raw-data root."""
    if not isinstance(value, str):
        raise ValueError("svhn_subdir must be a relative directory string")
    windows = PureWindowsPath(value)
    if windows.drive or windows.root:
        raise ValueError("svhn_subdir must be relative to the raw-data root")
    result = (root / value.replace("\\", "/")).resolve()
    if not result.is_relative_to(root):
        raise ValueError("svhn_subdir escapes the raw-data root")
    return result


class SyntheticProvider:
    """Deterministic, clearly marked synthetic development input, not research."""

    run_mode = "mock"

    def __init__(self, dataset_id="cifar10", dataset_version="v1"):
        _identity(dataset_id, dataset_version)
        self.dataset_id = dataset_id
        self.dataset_version = dataset_version
        self.class_names = list(CIFAR10_CLASSES if dataset_id == "cifar10" else map(str, range(10)))

    def get_labels(self, source_split):
        _part(source_split)
        return np.arange(50000 if source_split == "train" else 10000, dtype=np.int64) % 10

    def get_image(self, source_split, index):
        _part(source_split)
        _index(index, 50000 if source_split == "train" else 10000)
        offset = int(index) + (71 if source_split == "test" else 0)
        return ((np.arange(3 * 32 * 32, dtype=np.uint32).reshape(3, 32, 32) + offset) % 256).astype(np.uint8)

    def source_manifest(self):
        return {
            "dataset_id": self.dataset_id, "dataset_version": self.dataset_version,
            "internal_version": self.dataset_version, "run_mode": self.run_mode,
            "provider": "synthetic", "class_names": list(self.class_names),
            "source_urls": [], "revision": "synthetic-index-ramp-v1",
            "files": [], "official_split_counts": None,
            "synthetic_split_counts": {"train": 50000, "test": 10000},
            "warning": "Synthetic labels/images; these counts are not official SVHN counts.",
        }


class TorchvisionProvider:
    """Official torchvision train/test data; loading and downloads are explicit.

    No normalization is configured here. SVHN labels supplied by torchvision
    already map digit zero to 0, so this adapter never remaps them a second time.
    """

    run_mode = "research"

    def __init__(self, dataset_id, root, dataset_version="v1", download=False, svhn_subdir="svhn"):
        _identity(dataset_id, dataset_version)
        if type(download) is not bool:
            raise ValueError("download must be an explicit boolean")
        self.dataset_id = dataset_id
        self.dataset_version = dataset_version
        self.root = Path(root).expanduser().resolve()
        svhn_root = _relative_directory(self.root, svhn_subdir)
        self.svhn_subdir = svhn_root.relative_to(self.root).as_posix()
        self.download = download
        self.class_names = list(CIFAR10_CLASSES if dataset_id == "cifar10" else map(str, range(10)))
        self._datasets = {}
        self._label_arrays = {}

    def _dataset(self, source_split):
        _part(source_split)
        if source_split not in self._datasets:
            try:
                from torchvision import datasets
            except (ImportError, RuntimeError, OSError) as exc:
                raise RuntimeError("TorchvisionProvider requires compatible torch/torchvision and scipy for SVHN; "
                                   "install the real-data dependencies or use the explicitly mock provider") from exc
            try:
                if self.dataset_id == "cifar10":
                    dataset = datasets.CIFAR10(str(self.root), train=source_split == "train",
                                               download=self.download, transform=None, target_transform=None)
                    labels = dataset.targets
                else:
                    dataset = datasets.SVHN(str(_relative_directory(self.root, self.svhn_subdir)), split=source_split,
                                            download=self.download, transform=None, target_transform=None)
                    labels = dataset.labels
            except (RuntimeError, OSError) as exc:
                raise RuntimeError("Could not load preserved official data. Check the data root, or explicitly "
                                   "set download=true in the provider configuration") from exc
            label_array = _labels(labels)
            if len(dataset.data) != len(label_array):
                raise ValueError("Source image and label counts disagree")
            self._datasets[source_split] = dataset
            self._label_arrays[source_split] = label_array
        return self._datasets[source_split]

    def get_labels(self, source_split):
        self._dataset(source_split)
        return self._label_arrays[source_split].copy()

    def get_image(self, source_split, index):
        dataset = self._dataset(source_split)
        _index(index, len(self._label_arrays[source_split]))
        image = np.asarray(dataset.data[int(index)])
        if self.dataset_id == "cifar10":
            image = image.transpose(2, 0, 1)
        if image.shape != (3, 32, 32) or image.dtype != np.uint8:
            raise ValueError("Expected untransformed uint8 RGB source image of shape (3,32,32)")
        return image.copy()

    def source_manifest(self):
        train, test = self._dataset("train"), self._dataset("test")
        if self.dataset_id == "cifar10":
            names = {name for name, _ in train.train_list + train.test_list}
            names.add(train.meta["filename"])
            paths = [self.root / train.base_folder / name for name in sorted(names)]
            download_urls = [train.url]
        else:
            svhn_root = _relative_directory(self.root, self.svhn_subdir)
            paths = [svhn_root / dataset.filename for dataset in (train, test)]
            download_urls = [train.url, test.url]
        return {
            "dataset_id": self.dataset_id, "dataset_version": self.dataset_version,
            "internal_version": self.dataset_version, "run_mode": self.run_mode,
            "provider": "torchvision", "class_names": list(self.class_names),
            "source_urls": [SOURCE_URLS[self.dataset_id], *download_urls],
            "revision": {"torchvision": importlib.metadata.version("torchvision"),
                         "label_policy": "torchvision 0..9; no additional SVHN mapping"},
            "files": [_file_record(path, self.root) for path in paths],
            "official_split_counts": {part: len(self._label_arrays[part]) for part in ("train", "test")},
        }


def validate_provider(provider, dataset_id, dataset_version):
    _identity(dataset_id, dataset_version)
    if getattr(provider, "dataset_id", None) != dataset_id or getattr(provider, "dataset_version", None) != dataset_version:
        raise ValueError("Provider dataset identity does not match the requested dataset/version")
    if getattr(provider, "run_mode", None) not in ("mock", "research"):
        raise ValueError("Provider must explicitly declare mock or research run_mode")
    names = getattr(provider, "class_names", None)
    if not isinstance(names, list) or len(names) != 10 or not all(isinstance(name, str) for name in names) or len(set(names)) != 10:
        raise ValueError("Provider must declare ten ordered, unique class names")
    expected = CIFAR10_CLASSES if dataset_id == "cifar10" else list(map(str, range(10)))
    if names != expected:
        raise ValueError("Provider class order must match the official dataset's 0..9 labels")
    for method in ("get_labels", "get_image", "source_manifest"):
        if not callable(getattr(provider, method, None)):
            raise ValueError("Provider is missing required method: " + method)
    return provider


def load_provider(spec, dataset_id, dataset_version="v1"):
    """Build an explicitly selected source, including a teammate's import adapter.

    Example custom spec: {"factory":"teammate.adapter:make_provider", "options":{}}.
    The factory receives dataset_id, dataset_version, and its explicit options.
    """
    if not isinstance(spec, dict):
        raise ValueError("Provider configuration must be an object")
    kind = spec.get("type")
    factory_path = spec.get("factory")
    if factory_path is not None and kind is not None:
        raise ValueError("Choose a builtin type or a custom factory, not both")
    if kind == "synthetic":
        if set(spec) != {"type"}:
            raise ValueError("Synthetic provider accepts only its explicit type")
        provider = SyntheticProvider(dataset_id, dataset_version)
    elif kind == "torchvision":
        if not spec.get("root") or set(spec) - {"type", "root", "download", "svhn_subdir"}:
            raise ValueError("Torchvision provider requires root and optional download/svhn_subdir")
        provider = TorchvisionProvider(dataset_id, spec["root"], dataset_version, spec.get("download", False),
                                       svhn_subdir=spec.get("svhn_subdir", "svhn"))
    elif factory_path is not None:
        if set(spec) - {"factory", "options"} or not isinstance(factory_path, str) or factory_path.count(":") != 1:
            raise ValueError("Custom provider requires module:factory and optional options object")
        module_name, attribute = factory_path.split(":")
        options = spec.get("options", {})
        if not module_name or not attribute.isidentifier() or not isinstance(options, dict) or set(options) & {"dataset_id", "dataset_version"}:
            raise ValueError("Invalid custom provider factory or options")
        factory = getattr(importlib.import_module(module_name), attribute)
        if not callable(factory):
            raise ValueError("Configured provider factory is not callable")
        provider = factory(dataset_id=dataset_id, dataset_version=dataset_version, **options)
    else:
        raise ValueError("Choose type=synthetic, type=torchvision, or an explicit factory")
    return validate_provider(provider, dataset_id, dataset_version)
