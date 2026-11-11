"""A's public worker entry point. No Flask, DB or model imports."""
from datetime import datetime, timezone
from pathlib import Path
import copy
import re
import time
import numpy as np
from .errors import ProjectError
from .identifiers import make_sample_id
from .io import digest, file_hash, write_csv, write_json
from .selection import load_selector, SOURCES
from .validation import validate_bundle

def _settings(config):
    if config.get("schema_version") != "1.1" or config.get("run_mode") not in ("mock", "research"):
        raise ProjectError("INVALID_CONFIG", "Explicit schema_version=1.1 and mock/research mode required")
    if config.get("dataset_id") not in ("cifar10", "svhn"):
        raise ProjectError("INVALID_CONFIG", "Step 1 supports CIFAR-10 and SVHN")
    if not re.fullmatch(r"v[1-9][0-9]*", str(config.get("dataset_version", ""))):
        raise ProjectError("INVALID_CONFIG", "Explicit internal dataset_version required")
    if type(config.get("seed")) is not int or not 0 <= config["seed"] < 2**63:
        raise ProjectError("INVALID_SEED", "seed must be a nonnegative JSON integer below 2**63")
    if config.get("scenario") not in ("S1", "S2") or config.get("target_class", 3) != 3:
        raise ProjectError("INVALID_CONFIG", "Step 1 uses S1 or S2 with fixed target class 3")

def _labels(provider):
    result = {}
    for source in ("train", "test"):
        labels = np.asarray(provider.get_labels(source))
        if labels.ndim != 1 or labels.dtype.kind not in "iu" or np.any((labels < 0) | (labels > 9)):
            raise ProjectError("INVALID_LABELS", "Expected one-dimensional integer labels 0..9")
        result[source] = labels.astype(np.int64, copy=False)
    return result

def _prepare_data(config, inputs, output_dir, on_progress=None):
    """config/inputs are JSON dicts; output_dir must be a new job directory.

    inputs.source and inputs.selector may supply C-resolved local paths. Never
    infer a teammate implementation or overwrite an existing experiment.
    """
    from .providers import load_provider
    started = time.perf_counter()
    _settings(config)
    if Path(output_dir).exists():
        raise ProjectError("OUTPUT_EXISTS", "Choose a fresh job directory; no overwrite is performed")
    notify = on_progress or (lambda event: None)
    provider_spec = inputs.get("source", config.get("source", {}))
    selector_spec = inputs.get("selector", config.get("selector", {"type": "default"}))
    effective_config = copy.deepcopy(config)
    effective_config.update(source=copy.deepcopy(provider_spec), selector=copy.deepcopy(selector_spec))
    provider = load_provider(provider_spec, config["dataset_id"], config["dataset_version"])
    if provider.run_mode != config["run_mode"]:
        raise ProjectError("MODE_MISMATCH", "Synthetic data must never be promoted to research")
    labels = _labels(provider)
    provenance = provider.source_manifest()
    if provenance.get("run_mode") != provider.run_mode or provenance.get("class_names") != list(provider.class_names):
        raise ProjectError("INVALID_PROVENANCE", "Provider metadata conflicts with its data contract")
    if provider.run_mode == "research" and not provenance.get("files"):
        raise ProjectError("INVALID_PROVENANCE", "Research requires raw-file hashes")
    selector = load_selector(selector_spec)
    reference_method = getattr(selector, "source_reference", None)
    upstream_mapper = getattr(selector, "upstream_sample_id", None)
    reference = reference_method() if callable(reference_method) else None
    if (reference is not None) != callable(upstream_mapper):
        raise ProjectError("INVALID_SELECTOR", "Source reference and upstream ID mapping must be provided together")
    selection = selector.select_splits(labels, config["seed"])
    if not isinstance(selection, dict) or set(selection) != set(SOURCES):
        raise ProjectError("INVALID_SELECTION", "Selector must return all four splits")
    rows, labeled = [], {}
    for split, source in SOURCES.items():
        indices = list(selection[split])
        if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) for i in indices):
            raise ProjectError("INVALID_INDEX", "Source indices must be integers")
        indices = [int(i) for i in indices]
        if len(set(indices)) != len(indices) or any(not 0 <= i < len(labels[source]) for i in indices):
            raise ProjectError("INVALID_INDEX", "Duplicate or out-of-bounds original index")
        labeled[split] = []
        for index in sorted(indices):
            sid = make_sample_id(provider.dataset_id, provider.dataset_version, source, index)
            rows.append(dict(sample_id=sid, dataset_id=provider.dataset_id, dataset_version=provider.dataset_version,
                             source_split=source, source_index=index, split=split))
            labeled[split].append({"sample_id": sid, "label": int(labels[source][index])})
    train = labeled["train"]
    episode_list = selector.select_episode([r["sample_id"] for r in train], [r["label"] for r in train],
                                            config["scenario"], config["seed"])
    if len(episode_list) != len(set(episode_list)):
        raise ProjectError("INVALID_EPISODE", "Duplicate Episode IDs")
    episode = set(episode_list)
    if not episode <= {r["sample_id"] for r in train}:
        raise ProjectError("INVALID_EPISODE", "Episode must be a subset of Train")
    split_identity = {"dataset_id": provider.dataset_id, "dataset_version": provider.dataset_version,
                      "run_mode": provider.run_mode, "seed": config["seed"],
                      "selector": type(selector).__module__ + ":" + type(selector).__qualname__,
                      "source_fingerprint": digest(provenance), "rows": rows}
    if reference is not None:
        split_identity["selection_reference_sha256"] = digest(reference)
    split_hash = digest(split_identity)
    split_id = "split_" + split_hash[:16]
    deletion_identity = {"split_id": split_id, "scenario": config["scenario"], "seed": config["seed"],
                         "target_class": 3 if config["scenario"] == "S2" else None, "episode_ids": sorted(episode)}
    deletion_hash = digest(deletion_identity)
    bundle = {"schema_version": "1.1", "run_mode": provider.run_mode, "dataset_id": provider.dataset_id,
              "dataset_version": provider.dataset_version, "seed": config["seed"], "scenario": config["scenario"],
              "split_id": split_id, "split_identity": split_identity, "split_identity_sha256": split_hash,
              "deletion_request_id": "del_" + deletion_hash[:16], "deletion_identity": deletion_identity,
              "deletion_identity_sha256": deletion_hash, "files": {}}
    # All outputs belong to this job; mkdir is also the concurrent-creation guard.
    root = Path(output_dir)
    root.parent.mkdir(parents=True, exist_ok=True)
    try:
        root.mkdir()
    except FileExistsError as exc:
        raise ProjectError("OUTPUT_EXISTS", "Choose a fresh job directory; no overwrite is performed") from exc
    try:
        write_json(root / "dataset_manifest.json", provenance)
        write_json(root / "run_config.json", effective_config)
        write_csv(root / "split_manifest.csv",
                  ["sample_id", "dataset_id", "dataset_version", "source_split", "source_index", "split"], rows)
        for split in ("train", "validation", "public_test"):
            write_csv(root / f"{split}_labels.csv", ["sample_id", "label"], labeled[split])
        write_csv(root / "private/holdout_labels.csv", ["sample_id", "label"], labeled["holdout"])
        write_csv(root / "deletion_manifest.csv", ["sample_id", "role"],
                  [{"sample_id": r["sample_id"], "role": "episode" if r["sample_id"] in episode else "base"} for r in train])
        write_csv(root / "forget_requests.csv", ["deletion_request_id", "split_id", "scenario", "seed", "sample_id"],
                  [dict(deletion_request_id=bundle["deletion_request_id"], split_id=split_id,
                        scenario=config["scenario"], seed=config["seed"], sample_id=sid) for sid in sorted(episode)])
        write_csv(root / "id_map.csv", ["sample_id", "image_id"],
                  [{"sample_id": r["sample_id"], "image_id": f'{provider.dataset_id}-{r["source_split"]}-{r["source_index"]:05d}'} for r in rows])
        if reference is not None:
            write_json(root / "selection_source.json", reference)
            write_csv(root / "upstream_id_map.csv", ["sample_id", "upstream_sample_id"],
                      [{"sample_id": row["sample_id"], "upstream_sample_id": upstream_mapper(row["sample_id"])} for row in rows])
        from PIL import Image
        holdout = []
        for current, row in enumerate((r for r in rows if r["split"] == "holdout"), 1):
            relative = f'images/test/{row["source_index"]:06d}.png'
            image = np.asarray(provider.get_image("test", row["source_index"]))
            if image.shape != (3, 32, 32) or image.dtype != np.uint8:
                raise ProjectError("INVALID_IMAGE", "Provider must return raw uint8 CHW RGB images")
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(image.transpose(1, 2, 0)).save(target)
            holdout.append({"sample_id": row["sample_id"], "input_path": relative})
            if current % 100 == 0:
                notify({"stage": "holdout_export", "current": current, "total": 500, "unit": "image"})
        write_csv(root / "holdout_inputs.csv", ["sample_id", "input_path"], holdout)
        bundle["files"] = {p.relative_to(root).as_posix(): file_hash(p) for p in sorted(root.rglob("*")) if p.is_file()}
        write_json(root / "bundle.json", bundle)
        report = validate_bundle(root, provider=provider)
        report["checked_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(root / "validation_report.json", report)
    except Exception as exc:
        write_json(root / "failure.json", {"status": "FAIL", "error": str(exc)})
        if isinstance(exc, ProjectError):
            raise
        raise ProjectError("PREPARE_FAILED", "Data job failed; inspect failure.json", {"error": str(exc)}) from exc
    notify({"stage": "prepare_data", "current": 1, "total": 1, "unit": "job"})
    return {"artifacts": [{"kind": "data_bundle" if p == "bundle.json" else "data_file", "path": p}
                          for p in sorted([*bundle["files"], "bundle.json", "validation_report.json"])],
            "cost": {"elapsed_seconds": time.perf_counter() - started, "gradient_updates": 0},
            "split_id": split_id, "deletion_request_id": bundle["deletion_request_id"], "run_mode": provider.run_mode}

def prepare_data(config, inputs, output_dir, on_progress=None):
    """Return registered relative artifacts or ProjectError at the worker boundary."""
    try:
        return _prepare_data(config, inputs, output_dir, on_progress)
    except ProjectError:
        raise
    except Exception as exc:
        raise ProjectError("PREPARE_FAILED", str(exc), {"exception": type(exc).__name__}) from exc
