"""Adapt aran's selection functions to the shared A selector interface.

No upstream main() function is executed. Source paths, output file layouts, and
unversioned legacy IDs remain the responsibility of the canonical A pipeline.
"""
from __future__ import annotations

import numpy as np

from data_pipeline.identifiers import make_sample_id, parse_sample_id
from .aran import create_episode as upstream_episode
from .aran import split_dataset as upstream_split


def _seed(seed):
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Aran selector seed must be a nonnegative JSON integer below 2**63")


class AranSelector:
    """Reuse the teammate's Python random selection, preserving source indices."""

    def __init__(self, dataset_id, dataset_version="v1"):
        make_sample_id(dataset_id, dataset_version, "train", 0)
        self.dataset_id = dataset_id
        self.dataset_version = dataset_version

    def source_reference(self):
        """Expose pinned team-code provenance without claiming a recorded data version."""
        return {
            "repository": "https://github.com/web-based-system/web-based-system",
            "branch": "aran",
            "commit": "70721a52e4cfa360a14eb04846ce0af9517f1fc2",
            "algorithm": "python.random.Random",
            "source_id_format": "{dataset}_{source_split}_{source_index:06d}",
            "source_version_recorded": False,
            "adapter_version": 1,
        }

    def upstream_sample_id(self, sample_id):
        """Map a canonical ID to the teammate's exact original ID spelling."""
        identity = parse_sample_id(sample_id)
        if (identity["dataset_id"] != self.dataset_id
                or identity["dataset_version"] != self.dataset_version):
            raise ValueError("Sample ID has a different dataset/version")
        return f'{self.dataset_id}_{identity["source_split"]}_{identity["source_index"]:06d}'

    def select_splits(self, labels, seed):
        _seed(seed)
        if not isinstance(labels, dict) or set(labels) != {"train", "test"}:
            raise ValueError("Aran selector requires train/test source label arrays")
        normalized = {}
        for part, values in labels.items():
            array = np.asarray(values)
            if array.ndim != 1 or array.dtype.kind not in "iu" or np.any((array < 0) | (array > 9)):
                raise ValueError("Source labels must be one-dimensional integers 0..9")
            normalized[part] = array
        # make_rows' sources parameter is unused by the pure original algorithm.
        rows = upstream_split.make_rows(self.dataset_id, {}, normalized, seed)
        upstream_split.validate_rows(rows)
        return {name: [int(row["source_index"]) for row in rows if row["split"] == name]
                for name in ("train", "validation", "public_test", "holdout")}

    def select_episode(self, train_ids, train_labels, scenario, seed):
        _seed(seed)
        if scenario not in ("S1", "S2"):
            raise ValueError("Aran selector scenario must be S1 or S2")
        train_ids, train_labels = list(train_ids), list(train_labels)
        if len(train_ids) != len(train_labels):
            raise ValueError("Train IDs and labels must have the same length")
        rows = []
        for sample_id, label in zip(train_ids, train_labels):
            identity = parse_sample_id(sample_id)
            if (identity["dataset_id"] != self.dataset_id
                    or identity["dataset_version"] != self.dataset_version
                    or identity["source_split"] != "train"):
                raise ValueError("Train ID has a different dataset/version or is not an official train source")
            if (isinstance(label, (bool, np.bool_))
                    or not isinstance(label, (int, np.integer)) or not 0 <= label < 10):
                raise ValueError("Train labels must be integers 0..9")
            rows.append({"sample_id": sample_id, "label": int(label)})
        upstream_episode.validate_train(rows, self.dataset_id)
        selected = upstream_episode.select_episode(rows, scenario, seed)
        upstream_episode.validate_partition(rows, selected, scenario)
        # Preserve input order for callers; the canonical writer binds sorted IDs
        # to the deletion identity independently of this return ordering.
        return [sample_id for sample_id in train_ids if sample_id in selected]


def create_selector(**options):
    return AranSelector(**options)
