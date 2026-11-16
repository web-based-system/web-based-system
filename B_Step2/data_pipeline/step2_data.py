"""A Step 2: Step 1 CSV를 읽어 모델·메모리·평가용 불변 입력을 만든다.

기존 CSV/ID는 수정하지 않는다. canonical ID와 원본 ID의 명시적 매핑을
새 작업 폴더에 기록하며, Holdout 정답 파일은 읽지 않는다.
"""

import csv
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from contracts.step2 import (
    CLASS_NAMES, SCHEMA_VERSION, ProjectError, emit_progress, ensure_new_files,
    file_sha256, make_result, prepare_output_dir, sha256_json, validate_config,
    write_csv, write_json,
)
from .create_episode import select_episode


MANIFEST_FIELDS = ["sample_id", "dataset", "source_split", "source_index", "split", "seed"]
LABEL_FIELDS = ["sample_id", "dataset", "source_split", "source_index", "label"]
REQUEST_FIELDS = ["request_id", "dataset", "seed", "scenario", "sample_id"]
SAMPLE_MAP_FIELDS = ["sample_id", "source_sample_id", "dataset_id", "dataset_version", "source_split", "source_index", "split"]
SPLIT_SIZES = {"train": 10000, "validation": 2000, "public_test": 2000, "holdout": 500}
SPLIT_PER_CLASS = {"train": 1000, "validation": 200, "public_test": 200, "holdout": 50}
OUTPUT_NAMES = ["sample_id_map.csv", "deletion_manifest.csv", "memory_selection.csv", "evaluation_labels.csv", "eval_sets.json", "data_preparation.json"]


def _fail(message, **details):
    raise ProjectError("INVALID_CONFIG", message, details)


def read_strict_csv(path, fieldnames):
    """UTF-8 CSV의 헤더 순서·빈 셀·추가 셀까지 검사하고 문자열 행을 반환한다."""
    path = Path(path)
    if not path.is_file():
        raise ProjectError("NOT_FOUND", "필요한 입력 CSV가 없습니다.", {"path": str(path)})
    try:
        with path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != fieldnames:
                _fail("CSV 헤더가 계약과 다릅니다.", path=str(path), expected=fieldnames, actual=reader.fieldnames)
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error) as error:
        raise ProjectError("INVALID_CONFIG", "입력 CSV를 읽을 수 없습니다.", {"path": str(path), "reason": str(error)}) from error
    for number, row in enumerate(rows, start=2):
        if None in row or any(value is None or not value.strip() for value in row.values()):
            _fail("CSV에 비어 있거나 추가된 셀이 있습니다.", path=str(path), line=number)
    return rows


def _integer(value, field):
    # bool/소수/부호/공백/임의 숫자 문자열을 조용히 정규화하지 않는다.
    if not isinstance(value, str) or re.fullmatch(r"0|[1-9][0-9]*", value) is None:
        _fail("CSV 정수 표현이 잘못됐습니다.", field=field, value=value)
    return int(value)


def _unique(rows, filename):
    indexed = {}
    for row in rows:
        sample_id = row["sample_id"]
        if sample_id in indexed:
            _fail("sample_id가 중복됐습니다.", file=filename, sample_id=sample_id)
        indexed[sample_id] = row
    return indexed


def canonical_sample_id(dataset_id, dataset_version, source_split, source_index):
    """팀 v1.1 ID를 만든다. Step 1 source_sample_id와 함께 저장해서 역변환한다."""
    return f"{dataset_id}_{dataset_version}_{source_split}_{source_index:06d}"


def load_step1_inputs(config, inputs):
    """기존 Step 1 파일을 검사하고 준비 작업의 메모리 표현을 반환한다.

    CSV 라벨/ID/분할/시나리오의 정합성을 검사한다. 공식 원본 픽셀·라벨의
    검증은 기존 validate_labels가 맡으며, 이 계층은 Holdout 정답을 읽지 않는다.
    """
    validate_config(config, operation="prepare_data")
    if not isinstance(inputs, dict) or not isinstance(inputs.get("data_dir"), (str, Path)):
        _fail("inputs.data_dir에 기존 Step 1 data 폴더를 지정하세요.")
    if config.get("source_profile", "pipeline_v1") == "lsy_step1":
        # 이전 브랜치의 실제 명단을 소비한다. 현재 RNG로 다시 생성하거나
        # 파일 헤더만 보고 다른 출처로 자동 전환하지 않는다.
        from .step2_legacy import load_lsy_step1_inputs
        return load_lsy_step1_inputs(config, inputs)
    root = Path(inputs["data_dir"]).resolve()
    sources = {
        "manifests/split_manifest.csv": MANIFEST_FIELDS,
        "labeled/train_labels.csv": LABEL_FIELDS,
        "labeled/validation_labels.csv": LABEL_FIELDS,
        "labeled/public_test_labels.csv": LABEL_FIELDS,
        "forget_requests.csv": REQUEST_FIELDS,
    }
    loaded = {name: read_strict_csv(root / name, fields) for name, fields in sources.items()}
    manifest_rows = loaded["manifests/split_manifest.csv"]
    manifest = _unique(manifest_rows, "split_manifest.csv")
    if not manifest:
        _fail("분할 명단이 비어 있습니다.")
    datasets = set()
    for row in manifest_rows:
        dataset, split = row["dataset"], row["split"]
        if dataset not in CLASS_NAMES or split not in SPLIT_SIZES:
            _fail("알 수 없는 데이터셋/분할입니다.", dataset=dataset, split=split)
        datasets.add(dataset)
        seed = _integer(row["seed"], "seed")
        index = _integer(row["source_index"], "source_index")
        expected_source = "train" if split in ("train", "validation") else "test"
        if seed != config["seed"]:
            _fail("모든 Manifest 행은 config와 같은 시드여야 합니다.", sample_id=row["sample_id"], seed=seed)
        if index >= 1000000 or row["source_split"] != expected_source or row["sample_id"] != f"{dataset}_{expected_source}_{index:06d}":
            _fail("Manifest ID·공식 원본 메타데이터가 다릅니다.", sample_id=row["sample_id"])
    if config["dataset_id"] not in datasets:
        _fail("선택한 데이터셋이 Manifest에 없습니다.")
    for dataset in datasets:
        counts = Counter(row["split"] for row in manifest_rows if row["dataset"] == dataset)
        if counts != Counter(SPLIT_SIZES):
            _fail("정식 분할 수량과 다릅니다.", dataset=dataset, counts=dict(counts))

    labels = {}
    for split in ("train", "validation", "public_test"):
        name = f"labeled/{split}_labels.csv"
        answers = _unique(loaded[name], name)
        expected_ids = {sid for sid, meta in manifest.items() if meta["split"] == split}
        if set(answers) != expected_ids:
            _fail("라벨 CSV와 Manifest의 ID 집합이 다릅니다.", file=name)
        for sample_id, row in answers.items():
            meta = manifest[sample_id]
            if any(row[key] != meta[key] for key in ("dataset", "source_split", "source_index")):
                _fail("라벨 CSV의 원본 메타데이터가 다릅니다.", file=name, sample_id=sample_id)
            label = _integer(row["label"], "label")
            if label not in range(10):
                _fail("정답 라벨은 0~9여야 합니다.", sample_id=sample_id)
            labels[sample_id] = label
        for dataset in datasets:
            counts = Counter(labels[sid] for sid, meta in manifest.items() if meta["dataset"] == dataset and meta["split"] == split)
            if counts != Counter({c: SPLIT_PER_CLASS[split] for c in range(10)}):
                _fail("클래스별 라벨 수량이 다릅니다.", dataset=dataset, split=split, counts=dict(counts))

    grouped = defaultdict(list)
    for row in loaded["forget_requests.csv"]:
        if row["dataset"] not in datasets or row["scenario"] not in ("S1", "S2") or _integer(row["seed"], "seed") != config["seed"]:
            _fail("삭제 요청의 설정이 Manifest와 다릅니다.", request_id=row["request_id"])
        expected_id = f"{row['dataset']}_seed{config['seed']}_{row['scenario']}"
        if row["request_id"] != expected_id:
            _fail("삭제 요청 ID와 설정이 다릅니다.", request_id=row["request_id"])
        grouped[row["request_id"]].append(row)
    expected_requests = {f"{dataset}_seed{config['seed']}_{scenario}" for dataset in datasets for scenario in ("S1", "S2")}
    if set(grouped) != expected_requests:
        _fail("데이터셋마다 S1/S2 요청이 하나씩 필요합니다.")
    for dataset in sorted(datasets):
        train = [r for r in loaded["labeled/train_labels.csv"] if r["dataset"] == dataset]
        train_ids = {r["sample_id"] for r in train}
        for scenario in ("S1", "S2"):
            request_id = f"{dataset}_seed{config['seed']}_{scenario}"
            ids = [r["sample_id"] for r in grouped[request_id]]
            episode = set(ids)
            if len(ids) != 500 or len(episode) != 500 or not episode <= train_ids:
                _fail("Episode는 해당 Train 안의 고유한 500개여야 합니다.", request_id=request_id)
            expected_counts = {c: 50 for c in range(10)} if scenario == "S1" else {3: 500}
            if Counter(labels[sid] for sid in episode) != Counter(expected_counts):
                _fail("Episode 클래스 분포가 시나리오와 다릅니다.", request_id=request_id)
            if episode != select_episode(train, scenario, config["seed"]):
                _fail("Episode ID가 Step 1 선택 알고리즘과 일치하지 않습니다.", request_id=request_id)
    return {"root": root, "manifest": manifest, "labels": labels, "requests": dict(grouped), "train_order": [r["sample_id"] for r in loaded["labeled/train_labels.csv"] if r["dataset"] == config["dataset_id"]], "input_hashes": {name: file_sha256(root / name) for name in sources}}


def select_memory_samples(base_ids, episode_ids, label_of, seed, *, policy="a_python_v1", base_order=None):
    """Base 클래스당 100개와 Episode 전체를 결정적으로 선택한다.

    클래스 0..9마다 ID를 정렬한 후보에 같은 Random(seed)의 sample을 적용한다.
    저장 순서는 클래스별 선택 ID 오름차순 Base 1,000개, 전체 ID 오름차순
    Episode 500개다. 다른 RNG/후보 순서는 다른 메모리이므로 정책에 기록한다.
    """
    if len(base_ids) != 9500 or len(set(base_ids)) != 9500 or len(episode_ids) != 500 or len(set(episode_ids)) != 500 or set(base_ids) & set(episode_ids):
        _fail("메모리 입력의 Base/Episode 크기·교집합이 잘못됐습니다.")
    if any(sid not in label_of or type(label_of[sid]) is not int or label_of[sid] not in range(10) for sid in set(base_ids) | set(episode_ids)):
        _fail("메모리 입력 ID의 정답 라벨이 없거나 잘못됐습니다.")
    if policy == "backend_numpy_v1":
        # backend.memory_bank.build는 Base 입력 행의 위치를 표집하고 마지막에
        # 선택 위치를 정렬한다. 같은 seed라도 ID 정렬 후 표집하면 다른 결과다.
        if not isinstance(base_order, (list, tuple)) or len(base_order) != len(base_ids) or set(base_order) != set(base_ids):
            _fail("backend 메모리 정책에는 원본 Train 순서의 Base 전체 ID가 필요합니다.")
        try:
            import numpy as np
        except ImportError as error:
            raise ProjectError("DEPENDENCY_MISSING", "backend_numpy_v1 정책에는 numpy가 필요합니다.") from error
        labels = np.array([label_of[sid] for sid in base_order], dtype=np.int64)
        rng = np.random.default_rng(seed)
        picked = []
        for class_id in range(10):
            candidates = np.flatnonzero(labels == class_id)
            if len(candidates) < 100:
                _fail("Base에 클래스당 100개가 없습니다.", class_id=class_id)
            picked.extend(rng.choice(candidates, size=100, replace=False).tolist())
        selected = [{"sample_id": base_order[index], "class_id": label_of[base_order[index]], "role": "base"} for index in sorted(picked)]
        selected.extend({"sample_id": sid, "class_id": label_of[sid], "role": "episode"} for sid in sorted(episode_ids))
        return selected
    if policy != "a_python_v1":
        _fail("알 수 없는 메모리 선택 정책입니다.", policy=policy)
    rng = random.Random(seed)
    selected = []
    for class_id in range(10):
        candidates = sorted(sid for sid in base_ids if label_of[sid] == class_id)
        if len(candidates) < 100:
            _fail("Base에 클래스당 100개가 없습니다.", class_id=class_id)
        selected.extend({"sample_id": sid, "class_id": class_id, "role": "base"} for sid in sorted(rng.sample(candidates, 100)))
    selected.extend({"sample_id": sid, "class_id": label_of[sid], "role": "episode"} for sid in sorted(episode_ids))
    return selected


def prepare_data(config, inputs, output_dir, on_progress=None):
    """공통 A 인터페이스: Step 1을 수정하지 않고 Step 2 입력 여섯 파일을 쓴다."""
    started = time.perf_counter()
    data = load_step1_inputs(config, inputs)
    emit_progress(on_progress, "validate_step1", 1, 1)
    dataset, version, seed, scenario = (config[k] for k in ("dataset_id", "dataset_version", "seed", "scenario"))
    selected_manifest = [r for r in data["manifest"].values() if r["dataset"] == dataset]
    sample_map = []
    canonical_of = {}
    for row in sorted(selected_manifest, key=lambda r: r["sample_id"]):
        canonical = canonical_sample_id(dataset, version, row["source_split"], int(row["source_index"]))
        canonical_of[row["sample_id"]] = canonical
        sample_map.append({"sample_id": canonical, "source_sample_id": row["sample_id"], "dataset_id": dataset, "dataset_version": version, "source_split": row["source_split"], "source_index": int(row["source_index"]), "split": row["split"]})
    label_of = {canonical_of[sid]: label for sid, label in data["labels"].items() if sid in canonical_of}
    sets = {split: sorted(canonical_of[r["sample_id"]] for r in selected_manifest if r["split"] == split) for split in SPLIT_SIZES}
    source_request_id = f"{dataset}_seed{seed}_{scenario}"
    episode = {canonical_of[r["sample_id"]] for r in data["requests"][source_request_id]}
    base = set(sets["train"]) - episode
    memory_policy = config.get("memory_selection_policy", "a_python_v1")
    base_order = [canonical_of[sid] for sid in data["train_order"] if canonical_of[sid] in base]
    memory = select_memory_samples(base, episode, label_of, seed, policy=memory_policy, base_order=base_order)
    eval_sets = {"forget": sorted(episode), "retain": sorted(base), "validation": sets["validation"], "public_test": sets["public_test"], "holdout": sets["holdout"]}
    deletions = [{"sample_id": sid, "role": "episode" if sid in episode else "base"} for sid in sets["train"]]
    eval_labels = [{"eval_set": name, "sample_id": sid, "label": label_of[sid]} for name in ("forget", "retain", "validation", "public_test") for sid in eval_sets[name]]
    split_config = {"dataset_id": dataset, "dataset_version": version, "seed": seed, "sizes_per_class": SPLIT_PER_CLASS}
    assignments = sorted((canonical_of[r["sample_id"]], r["split"]) for r in selected_manifest)
    split_hash = sha256_json({"config": split_config, "assignments": assignments})
    split_id = f"split_{split_hash[:16]}"
    deletion_hash = sha256_json({"config": {"dataset_id": dataset, "dataset_version": version, "split_id": split_id, "seed": seed, "scenario": scenario, "target_class": 3 if scenario == "S2" else None}, "episode_ids": sorted(episode)})
    source_split_hash = sha256_json({"config": {"dataset_id": dataset, "seed": seed, "sizes_per_class": SPLIT_PER_CLASS}, "assignments": sorted((r["sample_id"], r["split"]) for r in selected_manifest)})
    root = prepare_output_dir(output_dir)
    root = Path(root) if root is not None else Path(output_dir)
    ensure_new_files(root, OUTPUT_NAMES)
    write_csv(root / "sample_id_map.csv", sample_map, SAMPLE_MAP_FIELDS)
    write_csv(root / "deletion_manifest.csv", deletions, ["sample_id", "role"])
    write_csv(root / "memory_selection.csv", memory, ["sample_id", "class_id", "role"])
    write_csv(root / "evaluation_labels.csv", eval_labels, ["eval_set", "sample_id", "label"])
    write_json(root / "eval_sets.json", eval_sets)
    metadata = {
        "schema_version": SCHEMA_VERSION, "run_mode": config["run_mode"], "operation": "prepare_data",
        "dataset_id": dataset, "dataset_version": version, "seed": seed, "scenario": scenario,
        "class_names": list(CLASS_NAMES[dataset]), "split_id": split_id,
        "deletion_request_id": f"del_{deletion_hash[:16]}", "source_request_id": source_request_id,
        "source_split_id": f"split_{source_split_hash[:16]}", "split_hash": split_hash,
        "deletion_request_hash": deletion_hash, "memory_selection_hash": sha256_json(memory),
        "input_hashes": data["input_hashes"],
        "counts": {"train": len(sets["train"]), "base": len(base), "episode": len(episode), "validation": len(sets["validation"]), "public_test": len(sets["public_test"]), "holdout": len(sets["holdout"]), "memory_base": 1000, "memory_episode": 500, "memory_total": len(memory)},
        "selection_policy": {"algorithm": "python.random.Random.sample", "seed": seed, "base_per_class": 100, "class_order": list(range(10)), "candidate_order": "sample_id ascending", "output_order": "base class_id then sample_id; episode sample_id", "episode_policy": "all", "feature_generation": "B supplies fixed Base CNN 128-dimensional features"},
        "memory_class_counts": {role: [sum(r["role"] == role and r["class_id"] == c for r in memory) for c in range(10)] for role in ("base", "episode")},
        "output_hashes": {name: file_sha256(root / name) for name in OUTPUT_NAMES if name != "data_preparation.json"},
        "holdout_policy": "unlabeled IDs only; holdout_labels.csv is never read",
        "validation_scope": "CSV structure, IDs, metadata, counts, balance and deterministic Episode; original image labels require Step 1 validation",
    }
    if "source_profile" in config:
        metadata["source_profile"] = config["source_profile"]
    if "memory_selection_policy" in config:
        metadata["memory_selection_policy"] = memory_policy
    if memory_policy == "backend_numpy_v1":
        metadata["selection_policy"] = {
            "algorithm": "numpy.random.default_rng.choice", "seed": seed,
            "base_per_class": 100, "class_order": list(range(10)),
            "candidate_order": "original train_labels.csv rows with Episode removed",
            "output_order": "selected Base input positions ascending; episode source ID ascending",
            "episode_policy": "all", "feature_generation": "B supplies fixed Base CNN 128-dimensional features",
        }
    if config.get("source_profile", "pipeline_v1") == "lsy_step1":
        # 정수 DB ID는 CSV에 없으므로 임의로 현재 API ID라고 주장하지 않는다.
        metadata["source_split_id"] = "lsy_split_" + data["input_hashes"]["manifests/split_manifest.csv"][:16]
        metadata["source_request_id"] = data["source_request_id"]
        metadata["source_identity_scope"] = "LSY export files; original DB integer IDs are not present"
        metadata["source_split_seed_verified"] = False
        metadata["validation_scope"] = "LSY CSV IDs, source indices, counts, class balance and deterministic Episode; split RNG and raw labels require separate original-data validation"
    write_json(root / "data_preparation.json", metadata)
    emit_progress(on_progress, "prepare_data", len(sample_map), len(sample_map))
    artifacts = [{"kind": "data_preparation" if name.endswith(".json") else "data", "path": name} for name in OUTPUT_NAMES]
    return make_result(artifacts, time.perf_counter() - started, metadata=metadata)
