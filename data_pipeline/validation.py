"""Independent, file-based checks for our own or a teammate's normalized bundle."""
import json
import re
import numpy as np
from pathlib import Path
from .errors import ProjectError
from .identifiers import parse_sample_id
from .io import confined, digest, file_hash, read_csv
from .selection import SIZES, SOURCES

def _validate_bundle(bundle_dir, provider=None):
    root = Path(bundle_dir)
    checks = []
    def require(name, condition):
        if not condition:
            raise ProjectError("BUNDLE_INVALID", name)
        checks.append({"name": name, "status": "PASS"})
    meta = json.loads((root / "bundle.json").read_text(encoding="utf-8"))
    require("explicit schema and run mode", meta["schema_version"] == "1.1" and meta["run_mode"] in ("mock", "research"))
    require("valid seed and scenario", type(meta["seed"]) is int and 0 <= meta["seed"] < 2**63 and meta["scenario"] in ("S1", "S2"))
    required = {"dataset_manifest.json", "run_config.json", "split_manifest.csv", "train_labels.csv",
                "validation_labels.csv", "public_test_labels.csv", "holdout_inputs.csv",
                "private/holdout_labels.csv", "deletion_manifest.csv", "forget_requests.csv", "id_map.csv"}
    require("all required files registered", required <= set(meta["files"]))
    for relative, expected in meta["files"].items():
        path = confined(root, relative)
        require("file hash: " + relative, bool(re.fullmatch(r"[0-9a-f]{64}", expected)) and path.is_file() and file_hash(path) == expected)
    saved_config = json.loads((root / "run_config.json").read_text(encoding="utf-8"))
    require("saved config matches actual run", all(saved_config.get(key) == meta[key] for key in
            ("schema_version", "dataset_id", "dataset_version", "run_mode", "seed", "scenario"))
            and type(saved_config["seed"]) is int and saved_config.get("target_class", 3) == 3
            and isinstance(saved_config.get("source"), dict) and isinstance(saved_config.get("selector"), dict))
    provenance = json.loads((root / "dataset_manifest.json").read_text(encoding="utf-8"))
    require("provenance identity and class order",
            provenance["dataset_id"] == meta["dataset_id"] and provenance["dataset_version"] == meta["dataset_version"]
            and provenance["run_mode"] == meta["run_mode"] and len(provenance["class_names"]) == 10)
    if meta["run_mode"] == "research":
        require("raw research file hashes", bool(provenance.get("files")) and all(
            re.fullmatch(r"[0-9a-f]{64}", str(f.get("sha256", ""))) for f in provenance["files"]))
    fields = ["sample_id", "dataset_id", "dataset_version", "source_split", "source_index", "split"]
    rows = read_csv(root / "split_manifest.csv", fields)
    ids = [r["sample_id"] for r in rows]
    require("unique total split IDs", len(ids) == 14500 and len(set(ids)) == 14500)
    groups = {name: [] for name in SOURCES}
    for row in rows:
        parsed = parse_sample_id(row["sample_id"])
        require("canonical source identity", parsed == {k: (int(row[k]) if k == "source_index" else row[k])
                                                       for k in ("dataset_id", "dataset_version", "source_split", "source_index")}
                and row["dataset_id"] == meta["dataset_id"] and row["dataset_version"] == meta["dataset_version"]
                and row["split"] in SOURCES and row["source_split"] == SOURCES[row["split"]])
        groups[row["split"]].append(row)
    labels = {}
    for split in SOURCES:
        filename = f"{split}_labels.csv" if split != "holdout" else "private/holdout_labels.csv"
        records = read_csv(root / filename, ["sample_id", "label"])
        require(split + " unique IDs and exact correspondence", len(records) == SIZES[split] * 10
                and len({r["sample_id"] for r in records}) == len(records)
                and {r["sample_id"] for r in records} == {r["sample_id"] for r in groups[split]})
        require(split + " integer labels", all(re.fullmatch(r"[0-9]", r["label"]) for r in records))
        labels[split] = {r["sample_id"]: int(r["label"]) for r in records}
        require(split + " balanced classes", [sum(v == c for v in labels[split].values()) for c in range(10)] == [SIZES[split]] * 10)
    if provider is not None:
        require("provider matches bundle", provider.dataset_id == meta["dataset_id"] and provider.dataset_version == meta["dataset_version"]
                and provider.run_mode == meta["run_mode"])
        source_labels = {part: provider.get_labels(part) for part in ("train", "test")}
        require("exact original labels and index bounds", all(
            0 <= int(r["source_index"]) < len(source_labels[r["source_split"]])
            and int(source_labels[r["source_split"]][int(r["source_index"])]) == labels[r["split"]][r["sample_id"]]
            for r in rows))
        require("source manifest matches provider", digest(provider.source_manifest()) == digest(provenance))
    holdout = read_csv(root / "holdout_inputs.csv", ["sample_id", "input_path"])
    require("Holdout inputs IDs match private labels", len(holdout) == 500
            and len({r["sample_id"] for r in holdout}) == 500
            and {r["sample_id"] for r in holdout} == set(labels["holdout"]))
    require("Holdout input paths unique", len({r["input_path"] for r in holdout}) == 500)
    from PIL import Image
    for r in holdout:
        path = confined(root, r["input_path"])
        require("Holdout image registered and present", r["input_path"] in meta["files"] and path.is_file())
        with Image.open(path) as image:
            require("Holdout raw RGB 32x32", image.mode == "RGB" and image.size == (32, 32))
            if provider is not None:
                identity = parse_sample_id(r["sample_id"])
                original = np.asarray(provider.get_image(identity["source_split"], identity["source_index"]))
                require("Holdout pixels match original source index", original.dtype == np.uint8
                        and original.shape == (3, 32, 32)
                        and np.array_equal(np.asarray(image).transpose(2, 0, 1), original))
    deletion = read_csv(root / "deletion_manifest.csv", ["sample_id", "role"])
    require("deletion exactly partitions Train", len(deletion) == 10000 and len({r["sample_id"] for r in deletion}) == 10000
            and {r["sample_id"] for r in deletion} == set(labels["train"])
            and all(r["role"] in ("base", "episode") for r in deletion))
    episode = {r["sample_id"] for r in deletion if r["role"] == "episode"}
    base = {r["sample_id"] for r in deletion if r["role"] == "base"}
    require("Base 9500 / Episode 500, disjoint union", len(base) == 9500 and len(episode) == 500
            and not base & episode and base | episode == set(labels["train"]))
    expected = [50]*10 if meta["scenario"] == "S1" else [500 if c == 3 else 0 for c in range(10)]
    require("scenario Episode class counts", [sum(labels["train"][sid] == c for sid in episode) for c in range(10)] == expected)
    if meta["scenario"] == "S2":
        require("S2 leaves class 3 Base 500", sum(labels["train"][sid] == 3 for sid in base) == 500)
    requests = read_csv(root / "forget_requests.csv", ["deletion_request_id", "split_id", "scenario", "seed", "sample_id"])
    require("forget requests correspond exactly to Episode", len(requests) == 500
            and {r["sample_id"] for r in requests} == episode and all(
                r["deletion_request_id"] == meta["deletion_request_id"] and r["split_id"] == meta["split_id"]
                and r["scenario"] == meta["scenario"] and r["seed"] == str(meta["seed"]) for r in requests))
    mapping = read_csv(root / "id_map.csv", ["sample_id", "image_id"])
    expected_map = {r["sample_id"]: f'{r["dataset_id"]}-{r["source_split"]}-{int(r["source_index"]):05d}' for r in rows}
    require("legacy ID correspondence", len(mapping) == len(rows) and len({r["sample_id"] for r in mapping}) == len(rows)
            and {r["sample_id"]: r["image_id"] for r in mapping} == expected_map)
    reference = None
    sidecars = {"selection_source.json", "upstream_id_map.csv"}
    if meta["split_identity"].get("selector") == "data_pipeline.contrib.aran_selector:AranSelector":
        require("Aran source and ID mapping registered", sidecars <= set(meta["files"]))
    if sidecars & set(meta["files"]):
        require("complete upstream mapping sidecars", sidecars <= set(meta["files"]))
        reference = json.loads((root / "selection_source.json").read_text(encoding="utf-8"))
        require("upstream version absence explicit", reference.get("source_id_format") == "{dataset}_{source_split}_{source_index:06d}"
                and reference.get("source_version_recorded") is False and bool(re.fullmatch(r"[0-9a-f]{40}", str(reference.get("commit", "")))))
        source_map = read_csv(root / "upstream_id_map.csv", ["sample_id", "upstream_sample_id"])
        expected_source_map = {row["sample_id"]: f'{row["dataset_id"]}_{row["source_split"]}_{int(row["source_index"]):06d}' for row in rows}
        require("upstream IDs preserve original split/index", len(source_map) == len(rows)
                and len({row["sample_id"] for row in source_map}) == len(rows)
                and {row["sample_id"]: row["upstream_sample_id"] for row in source_map} == expected_source_map)
    split_identity = dict(meta["split_identity"])
    # Rebuild selected rows from CSV rather than trusting metadata's recorded rows.
    actual_rows = [dict(r, source_index=int(r["source_index"])) for r in rows]
    expected_identity = {
        "dataset_id": meta["dataset_id"], "dataset_version": meta["dataset_version"], "run_mode": meta["run_mode"],
        "seed": meta["seed"], "selector": split_identity.get("selector"), "source_fingerprint": digest(provenance), "rows": actual_rows}
    if reference is not None:
        expected_identity["selection_reference_sha256"] = digest(reference)
    require("split identity bound to actual files", split_identity == expected_identity)
    require("deterministic split ID", digest(split_identity) == meta["split_identity_sha256"]
            and meta["split_id"] == "split_" + digest(split_identity)[:16])
    deletion_identity = {"split_id": meta["split_id"], "scenario": meta["scenario"], "seed": meta["seed"],
                         "target_class": 3 if meta["scenario"] == "S2" else None, "episode_ids": sorted(episode)}
    require("deterministic deletion ID", deletion_identity == meta["deletion_identity"]
            and digest(deletion_identity) == meta["deletion_identity_sha256"]
            and meta["deletion_request_id"] == "del_" + digest(deletion_identity)[:16])
    # Keep reports readable: aggregate repetitive row/image checks by name.
    counts = {}
    for check in checks:
        counts[check["name"]] = counts.get(check["name"], 0) + 1
    return {"status": "PASS", "schema_version": "1.1", "run_mode": meta["run_mode"],
            "scope": "structural + source labels" if provider is not None else "structural files only; not original-dataset certification",
            "split_id": meta["split_id"], "deletion_request_id": meta["deletion_request_id"],
            "checks": [{"name": key, "status": "PASS", "instances": value} for key, value in counts.items()],
            "split_counts": {name: len(group) for name, group in groups.items()},
            "base_count": len(base), "episode_count": len(episode),
            "formal_completion": "NOT_RUN" if meta["run_mode"] == "mock" else "A local checks passed; C/D joint evidence still required"}

def validate_bundle(bundle_dir, provider=None):
    """Normalize malformed files into the same error contract as prepare_data."""
    try:
        return _validate_bundle(bundle_dir, provider)
    except ProjectError:
        raise
    except Exception as exc:
        raise ProjectError("BUNDLE_INVALID", str(exc), {"exception": type(exc).__name__}) from exc
