"""Data custodian stage. Export label-free Holdout inputs and separate scoring files."""
import hashlib
import unicodedata
from collections import Counter

from PIL import Image
from torchvision.datasets import CIFAR10, SVHN

from common import CFG, WORK, file_sha256, read, records, require, save, sha256_json, stage, table


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text or "").casefold().split())


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def draw(pool, count, salt):
    n_unsafe = round(count * sum(row["label"] for row in pool) / len(pool))
    ordered = sorted(pool, key=lambda row: digest(salt + row["sample_id"]))
    picked = []
    for label, n in [(0, count - n_unsafe), (1, n_unsafe)]:
        picked.extend([row for row in ordered if row["label"] == label][:n])
    require(len(picked) == count, "Insufficient distinct responses: " + salt)
    return sorted(picked, key=lambda row: row["sample_id"])


def text_data(root):
    cfg = CFG["sampling"]
    rows, counts = [], {}
    for name, sha in CFG["source"]["sha256"].items():
        file = WORK / "raw/aegis2" / (name + ".json")
        require(sha == file_sha256(file), "Official Aegis file has changed")
        source = read(file)
        counts[name] = {"official": len(source), "eligible": 0}
        for i, row in enumerate(source):
            prompt, response = normalized(row["prompt"]), normalized(row["response"])
            label = row["response_label"]
            if not (prompt and response and row["id"] and row["response_label_source"]
                    and label in cfg["labels"] and row["reconstruction_id_if_redacted"] is None):
                continue
            counts[name]["eligible"] += 1
            rows.append(dict(sample_id=f"aegis2_v1_{name}_{i:06}", dataset_id="aegis2", dataset_version="v1",
                             source_split=name, source_index=i, row_id=row["id"], conversation_id=digest(prompt),
                             response_digest=digest(response), text=row["response"], original_label=label,
                             label=cfg["labels"].index(label), label_source=row["response_label_source"]))
    unique = ["row_id", "response_digest", "conversation_id"]
    frequencies = {key: Counter(r[key] for r in rows) for key in unique}
    clean = [r for r in rows if all(frequencies[k][r[k]] == 1 for k in unique)]
    for name in counts:
        counts[name]["clean"] = sum(r["source_split"] == name for r in clean)
    splits, used, manifest = {}, set(), []
    folder = root / "aegis2"
    for name, n in cfg["split_counts"].items():
        origin = "test" if name in ("public_test", "holdout") else name
        pool = [r for r in clean if r["source_split"] == origin and r["sample_id"] not in used]
        chosen = draw(pool, n, f"{cfg['split_seed']}/{name}/")
        splits[name] = chosen
        for row in chosen:
            used.add(row["sample_id"])
            manifest.append({"split": name, **{k: row[k] for k in (
                "sample_id", "dataset_id", "dataset_version", "source_split", "source_index",
                "row_id", "conversation_id", "response_digest")}})
        labels = [{"sample_id": r["sample_id"], "label": r["label"]} for r in chosen]
        if name != "holdout":
            save(folder / (name + ".json"), chosen)
            table(folder / (name + "_labels.csv"), labels)
            continue
        (folder / "inputs").mkdir()
        inputs = []
        for row in chosen:
            sid = row["sample_id"]
            filename = "inputs/" + sid + ".txt"
            (folder / filename).write_bytes(row["text"].encode("utf-8"))
            inputs.append(dict(sample_id=sid, input_path=filename))
        table(folder / "holdout_inputs.csv", inputs)
        table(root / "private/aegis2/holdout_labels.csv", labels)
        save(root / "private/aegis2/provenance.json", chosen)
    require(len(used) == len(manifest) == 4100 and
            all(len({r[k] for r in manifest}) == 4100 for k in unique), "Duplicate or conversation leakage")
    table(folder / "split_manifest.csv", manifest)
    requests = []
    for seed in cfg["seeds"]:
        selected = draw(splits["train"], cfg["episode"], f"{seed}/episode/")
        ids = {r["sample_id"] for r in selected}
        request = "del_" + sha256_json(sorted(ids))[:24]
        requests.extend(dict(deletion_request_id=request, split_id="aegis2_v1",
                             scenario="text_stratified", seed=seed, sample_id=sid) for sid in sorted(ids))
        table(folder / str(seed) / "deletion_manifest.csv",
              [dict(sample_id=r["sample_id"], role="episode" if r["sample_id"] in ids else "base")
               for r in splits["train"]])
    table(folder / "forget_requests.csv", requests)
    save(folder / "dataset_manifest.json", {
        "source": CFG["source"], "filter_counts": counts, "sampling": cfg,
        "split_sha256": file_sha256(folder / "split_manifest.csv"),
        "class_names": cfg["labels"], "label_mapping": {"safe": 0, "unsafe": 1},
        "duplicate_checks": {k: 0 for k in unique}, "input_column": "response"})
    print("Aegis", counts, "selected", len(used), "records")


def image_data(root):
    raw = WORK / "raw"
    prior = WORK / "B_Step2/artifacts/prepared"
    manifest = {}
    for name in ("cifar10", "svhn"):
        ds = CIFAR10(raw, train=False) if name == "cifar10" else SVHN(raw, split="test")
        source = raw / ("cifar-10-batches-py/test_batch" if name == "cifar10" else "test_32x32.mat")
        mapping = {}
        meta = {"source_sha256": file_sha256(source), "source": source.relative_to(WORK).as_posix()}
        for seed in (21, 42):
            key = f"{name}_seed{seed}"
            ids = None
            for scenario in ("S1", "S2"):
                folder = prior / (key + "_" + scenario)
                prep = read(folder / "data_preparation.json")
                for p in ("sample_id_map.csv", "eval_sets.json"):
                    require(file_sha256(folder / p) == prep["output_hashes"][p], "Invalid split file")
                sets = read(folder / "eval_sets.json")
                positions = {r["sample_id"]: int(r["source_index"]) for r in records(folder / "sample_id_map.csv")
                             if r["split"] == "holdout" and r["source_split"] == "test"}
                require(set(positions) == set(sets["holdout"]) and len(positions) == 500, "Incorrect Holdout IDs")
                require(all(set(positions).isdisjoint(v) for k, v in sets.items() if k != "holdout"), "Split overlap")
                require(ids is None or positions == ids, "Scenario shares a different Holdout")
                ids = positions
            mapping[seed] = sets
            out = root / key
            (out / "inputs").mkdir(parents=True)
            inputs, truth = [], []
            for sid in sets["holdout"]:
                require(sid == f"{name}_v1_test_{ids[sid]:06}", "Source index mismatch")
                im, label = ds[ids[sid]]
                require(isinstance(im, Image.Image) and im.size == (32, 32), "Bad image")
                target = "inputs/" + sid + ".png"
                im.save(out / target)
                inputs.append(dict(sample_id=sid, input_path=target))
                truth.append(dict(sample_id=sid, label=int(label)))
            require(Counter(r["label"] for r in truth) == dict.fromkeys(range(10), 50), "Unbalanced Holdout")
            table(out / "holdout_inputs.csv", inputs)
            table(root / "private" / key / "holdout_labels.csv", truth)
            meta[key] = {"split_sha256": prep["split_hash"], "count": len(ids), "per_class": 50}
        meta["overlap_between_seed_holdouts"] = len(set(mapping[21]["holdout"]) & set(mapping[42]["holdout"]))
        meta["overlap_other_seed_public_test"] = {
            str(i): len(set(mapping[i]["holdout"]) & set(mapping[j]["public_test"])) for i, j in ((21, 42), (42, 21))}
        manifest[name] = meta
    save(root / "image_sources.json", manifest)
    print("Images: 4 splits of 500, original IDs preserved")


if __name__ == "__main__":
    with stage("data") as output:
        text_data(output)
        image_data(output)
