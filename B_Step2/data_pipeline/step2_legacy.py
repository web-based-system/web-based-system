"""LSY Step1 CSV export를 A의 준비 계층으로 읽는 명시적 호환 입력.

분할/삭제 명단을 다시 만들거나 원본 파일을 수정하지 않는다. LSY CSV에는
DB split ID나 split seed 열이 없으므로 그 출처를 현재 API의 ID와 혼동하지
않는다. Holdout 정답 파일은 이름 확인/존재 확인을 포함해 접근하지 않는다.
"""

from collections import Counter
from pathlib import Path

from contracts.step2 import ProjectError, file_sha256


def load_lsy_step1_inputs(config, inputs):
    """data_dir=<dataset>_seed<seed> 폴더의 선택 시나리오 export만 읽는다."""
    # 순환 import를 피하면서 공통 CSV/정수 검증을 그대로 사용한다.
    from .step2_data import SPLIT_PER_CLASS, SPLIT_SIZES, _fail, _integer, _unique, read_strict_csv

    root = Path(inputs["data_dir"]).resolve()
    dataset, seed, scenario = config["dataset_id"], config["seed"], config["scenario"]
    folder = f"deletion/{scenario}_seed{seed}" + ("_class3" if scenario == "S2" else "")
    sources = {
        "manifests/split_manifest.csv": ["image_id", "split", "source_part", "source_index"],
        **{f"labeled/{split}_labels.csv": ["image_id", "label"] for split in ("train", "validation", "public_test")},
        f"{folder}/base.csv": ["image_id", "label"],
        f"{folder}/episode.csv": ["image_id", "label"],
    }
    loaded = {name: read_strict_csv(root / name, fields) for name, fields in sources.items()}
    manifest_rows = []
    for row in loaded["manifests/split_manifest.csv"]:
        split, source = row["split"], row["source_part"]
        if split not in SPLIT_SIZES:
            _fail("LSY Manifest에 알 수 없는 split이 있습니다.")
        index = _integer(row["source_index"], "source_index")
        if index >= 1000000 or source != ("train" if split in ("train", "validation") else "test") or row["image_id"] != f"{dataset}-{source}-{index:05d}":
            _fail("LSY image_id와 데이터셋·원본 인덱스가 다릅니다.", image_id=row["image_id"])
        manifest_rows.append({"sample_id": row["image_id"], "dataset": dataset, "source_split": source, "source_index": row["source_index"], "split": split, "seed": str(seed)})
    manifest = _unique(manifest_rows, "LSY split_manifest.csv")
    if Counter(row["split"] for row in manifest_rows) != Counter(SPLIT_SIZES):
        _fail("LSY 분할 명단은 정식 수량이어야 합니다.")

    labels, train_order = {}, []
    for split in ("train", "validation", "public_test"):
        rows = loaded[f"labeled/{split}_labels.csv"]
        indexed = _unique([{"sample_id": row["image_id"], "label": row["label"]} for row in rows], f"LSY {split}_labels.csv")
        expected = {sid for sid, row in manifest.items() if row["split"] == split}
        if set(indexed) != expected:
            _fail("LSY 라벨 파일과 Manifest의 ID가 다릅니다.", split=split)
        for sid, row in indexed.items():
            label = _integer(row["label"], "label")
            if label not in range(10):
                _fail("LSY 정답 라벨은 0~9여야 합니다.", image_id=sid)
            labels[sid] = label
        if Counter(labels[sid] for sid in indexed) != Counter({c: SPLIT_PER_CLASS[split] for c in range(10)}):
            _fail("LSY 분할의 클래스별 수량이 다릅니다.", split=split)
        if split == "train":
            train_order = [row["image_id"] for row in rows]

    train_ids = set(train_order)
    roles = {}
    for role in ("base", "episode"):
        rows = loaded[f"{folder}/{role}.csv"]
        indexed = _unique([{"sample_id": row["image_id"], "label": row["label"]} for row in rows], f"LSY {role}.csv")
        for sid, row in indexed.items():
            if sid not in train_ids or _integer(row["label"], "label") != labels[sid]:
                _fail("LSY 삭제 명단의 ID·라벨이 Train과 다릅니다.", image_id=sid)
        roles[role] = set(indexed)
    if len(roles["base"]) != 9500 or len(roles["episode"]) != 500 or roles["base"] & roles["episode"] or roles["base"] | roles["episode"] != train_ids:
        _fail("LSY Base/Episode는 Train을 9500/500으로 완전히 분할해야 합니다.")
    expected_counts = {c: 50 for c in range(10)} if scenario == "S1" else {3: 500}
    if Counter(labels[sid] for sid in roles["episode"]) != Counter(expected_counts):
        _fail("LSY Episode의 클래스 분포가 시나리오와 다릅니다.")
    try:
        import numpy as np
    except ImportError as error:
        raise ProjectError("DEPENDENCY_MISSING", "LSY Episode 검증에는 numpy가 필요합니다.") from error
    y = np.array([labels[sid] for sid in train_order], dtype=np.int64)
    rng = np.random.default_rng(seed)
    chosen = []
    for class_id in (range(10) if scenario == "S1" else [3]):
        chosen.extend(rng.choice(np.flatnonzero(y == class_id), size=50 if scenario == "S1" else 500, replace=False).tolist())
    if roles["episode"] != {train_order[index] for index in chosen}:
        _fail("LSY Episode가 해당 브랜치의 선택 알고리즘과 다릅니다.")
    request_id = f"{dataset}_seed{seed}_{scenario}"
    return {
        "root": root, "manifest": manifest, "labels": labels, "train_order": train_order,
        "requests": {request_id: [{"sample_id": sid} for sid in sorted(roles["episode"])]},
        "source_request_id": "lsy:" + folder,
        "input_hashes": {name: file_sha256(root / name) for name in sources},
    }
