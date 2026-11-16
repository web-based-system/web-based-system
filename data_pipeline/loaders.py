"""Image batch boundaries; Holdout inputs never expose or read a label file."""
from __future__ import annotations

import csv
from pathlib import Path, PureWindowsPath

import numpy as np
from PIL import Image

from data_pipeline.identifiers import parse_sample_id


def _normalize(images):
    if not images:
        return np.empty((0, 3, 32, 32), dtype=np.float32)
    for image in images:
        if image.dtype != np.uint8 or image.shape != (3, 32, 32):
            raise ValueError("Loader requires unnormalized uint8 (3,32,32) images")
    array = np.stack(images).astype(np.float32)
    return (array / np.float32(255.0) - np.float32(0.5)) / np.float32(0.5)


def load_labeled_batch(sample_ids, provider):
    """Load explicit source IDs, applying the required normalization once."""
    sample_ids = list(sample_ids)
    images, labels, source_labels = [], [], {}
    for sample_id in sample_ids:
        identity = parse_sample_id(sample_id)
        if identity["dataset_id"] != provider.dataset_id or identity["dataset_version"] != provider.dataset_version:
            raise ValueError("Batch sample ID belongs to another dataset/version")
        part, index = identity["source_split"], identity["source_index"]
        if part not in source_labels:
            values = np.asarray(provider.get_labels(part))
            if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer) or np.any((values < 0) | (values > 9)):
                raise ValueError("Invalid source label array")
            source_labels[part] = values
        if not 0 <= index < len(source_labels[part]):
            raise ValueError("Batch source index is outside preserved source data")
        images.append(np.asarray(provider.get_image(part, index)))
        labels.append(int(source_labels[part][index]))
    return {"sample_ids": sample_ids, "inputs": _normalize(images), "labels": np.asarray(labels, dtype=np.int64)}


def load_holdout_batch(input_csv, data_root):
    """Read ID and relative image paths only. No label path/provider is accepted."""
    root = Path(data_root).resolve()
    with Path(input_csv).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["sample_id", "input_path"]:
            raise ValueError("Holdout input columns must be exactly sample_id,input_path")
        rows = list(reader)
    sample_ids, images, identities = [], [], set()
    for row in rows:
        sample_id, relative = row["sample_id"], row["input_path"]
        identity = parse_sample_id(sample_id)
        if identity["source_split"] != "test":
            raise ValueError("Holdout images must originate from official test data")
        identities.add((identity["dataset_id"], identity["dataset_version"]))
        if len(identities) != 1 or sample_id in sample_ids:
            raise ValueError("Holdout input contains duplicate IDs or mixed datasets/versions")
        if not relative or PureWindowsPath(relative).drive or Path(relative.replace("\\", "/")).is_absolute():
            raise ValueError("Holdout image path must be relative to the data root")
        path = (root / relative.replace("\\", "/")).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Holdout image path escapes the data root")
        with Image.open(path) as image:
            array = np.asarray(image.convert("RGB"), dtype=np.uint8).transpose(2, 0, 1).copy()
        images.append(array)
        sample_ids.append(sample_id)
    return {"sample_ids": sample_ids, "inputs": _normalize(images)}
