"""Replace this small interface through an explicit selector factory."""
import importlib
import copy
import numpy as np
from .errors import ProjectError

SIZES = {"train": 1000, "validation": 200, "public_test": 200, "holdout": 50}
SOURCES = {"train": "train", "validation": "train", "public_test": "test", "holdout": "test"}

class DefaultSelector:
    def select_splits(self, labels, seed):
        rng = np.random.default_rng(seed)
        result = {}
        for source, names in [("train", ("train", "validation")), ("test", ("public_test", "holdout"))]:
            buckets = {name: [] for name in names}
            for c in range(10):
                candidates = rng.permutation(np.flatnonzero(labels[source] == c))
                required = sum(SIZES[name] for name in names)
                if len(candidates) < required:
                    raise ProjectError("INSUFFICIENT_CLASS", "Required class count must not be relaxed",
                                       {"source": source, "class_id": c, "available": len(candidates), "required": required})
                start = 0
                for name in names:
                    buckets[name].extend(int(i) for i in candidates[start:start + SIZES[name]])
                    start += SIZES[name]
            result.update({name: sorted(rows) for name, rows in buckets.items()})
        return result

    def select_episode(self, train_ids, train_labels, scenario, seed):
        rng = np.random.default_rng(seed)
        labels = np.asarray(train_labels)
        classes = range(10) if scenario == "S1" else [3]
        amount = 50 if scenario == "S1" else 500
        picked = set()
        for c in classes:
            candidates = np.flatnonzero(labels == c)
            if len(candidates) < amount:
                raise ProjectError("INSUFFICIENT_CLASS", "Not enough Train rows for Episode")
            picked.update(int(i) for i in rng.choice(candidates, size=amount, replace=False))
        return [train_ids[i] for i in sorted(picked)]

def load_selector(spec):
    if not spec or spec == {"type": "default"}:
        return DefaultSelector()
    try:
        module, name = spec["factory"].split(":", 1)
        result = getattr(importlib.import_module(module), name)(**spec.get("options", {}))
    except (KeyError, ValueError, ImportError, AttributeError, TypeError) as exc:
        raise ProjectError("INVALID_SELECTOR", "Cannot load explicit selector factory", {"error": str(exc)}) from exc
    if any(not callable(getattr(result, method, None)) for method in ("select_splits", "select_episode")):
        raise ProjectError("INVALID_SELECTOR", "Selector must implement select_splits and select_episode")
    return result

def selector_for_matrix(spec, dataset_id, dataset_version):
    """Bind the known dataset-aware selector; unknown custom options stay manual."""
    if not spec or spec == {"type": "default"}:
        return {"type": "default"}
    if spec.get("factory") != "data_pipeline.contrib.aran_selector:create_selector":
        raise ProjectError("MATRIX_CONFIG", "This custom selector requires per-case options; use prepare_a_step1.py")
    selected = copy.deepcopy(spec)
    options = selected.setdefault("options", {})
    if set(options) - {"dataset_id", "dataset_version"}:
        raise ProjectError("MATRIX_CONFIG", "Unknown Aran selector options")
    options.update(dataset_id=dataset_id, dataset_version=dataset_version)
    return selected
