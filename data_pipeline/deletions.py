"""삭제 요청 생성 (팀 공통 개발 규격 v1.1 §03.2, §03.4).

분할의 Train 10,000장을 Base 9,500장과 Episode(삭제 대상) 500장으로 나눈다.
  S1 Balanced Random     : 클래스마다 50장씩, 총 500장
  S2 Class-Concentrated  : 클래스 3 에서 500장. 같은 클래스의 나머지 500장은 Base 에 남는다.
같은 split_id·scenario·seed 면 언제나 같은 Episode 가 나온다.

저장 위치 (data/{dataset_id}_{dataset_version}/deletion_requests/):
    forget_requests.csv                              deletion_request_id,split_id,scenario,seed,sample_id
    {deletion_request_id}/deletion_manifest.csv      sample_id,role   (role = episode / base)
    {deletion_request_id}/deletion_config.json       설정·전체 해시
"""

import csv
import json
import os

import numpy as np

from . import datasets, splits
from .contrib.aran_selector import AranSelector
from .create_episode import validate_train, validate_partition

EPISODE_SIZE = 500
SCENARIOS = {"S1": "Balanced Random", "S2": "Class-Concentrated"}
DEFAULT_S2_TARGET_CLASS = 3

FORGET_REQUESTS_HEADER = ["deletion_request_id", "split_id", "scenario", "seed", "sample_id"]


def deletion_requests_dir(dataset_id, dataset_version):
    """data/{dataset_id}_{dataset_version}/deletion_requests/"""
    return os.path.join(datasets.dataset_dir(dataset_id, dataset_version), "deletion_requests")


def read_train_labels(dataset_id, dataset_version, split_id):
    """분할의 train_labels.csv 를 읽어 (sample_id 목록, 라벨 배열)을 돌려준다."""
    path = os.path.join(
        splits.split_dir(dataset_id, dataset_version, split_id), "labeled", "train_labels.csv"
    )
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r["sample_id"] for r in rows], np.array([int(r["label"]) for r in rows])


def select_episode_indices(labels, scenario, seed, target_class, num_classes):
    """Train 안에서 Episode 로 뽑힌 위치(인덱스) 집합."""
    rng = np.random.default_rng(seed)
    if scenario == "S1":
        per_class = EPISODE_SIZE // num_classes
        picked = []
        for c in range(num_classes):
            picked.extend(
                rng.choice(np.flatnonzero(labels == c), size=per_class, replace=False).tolist()
            )
    elif scenario == "S2":
        candidates = np.flatnonzero(labels == target_class)
        if len(candidates) < EPISODE_SIZE:
            raise ValueError(
                f"클래스 {target_class} 의 Train 이미지가 {len(candidates)}장뿐이라 {EPISODE_SIZE}장을 뽑을 수 없습니다"
            )
        picked = rng.choice(candidates, size=EPISODE_SIZE, replace=False).tolist()
    else:
        raise ValueError(f"알 수 없는 scenario: {scenario}")
    return set(picked)


def create_deletion_request(
    dataset_id,
    dataset_version,
    split_id,
    scenario,
    seed,
    target_class=DEFAULT_S2_TARGET_CLASS,
):
    """Base / Episode 를 나눠 파일로 저장하고, DB 에 넣을 요약을 돌려준다.

    deletion_request_id = "del_" + (정규화한 설정 + Episode sample_id 목록)의 SHA-256 앞 16자.
    """
    datasets.dataset_dir(dataset_id, dataset_version)  # Validate identity before any filesystem use.
    num_classes = datasets.DATASETS[dataset_id]["num_classes"]
    if scenario == "S2" and (type(target_class) is not int or target_class != DEFAULT_S2_TARGET_CLASS):
        raise ValueError("S2 requires fixed target class 3")
    if scenario != "S2":
        target_class = None
    sample_ids, labels = read_train_labels(dataset_id, dataset_version, split_id)
    rows = [{"sample_id": sid, "label": int(label)} for sid, label in zip(sample_ids, labels)]
    validate_train(rows, dataset_id)
    # Validate the full split manifest/hash before consuming its labels.
    manifest_path = os.path.join(splits.split_dir(dataset_id, dataset_version, split_id), "manifests", "split_manifest.csv")
    saved = splits.read_split_config(dataset_id, dataset_version, split_id)
    if saved.get("manifest_sha256") != splits.sha256_file(manifest_path):
        raise ValueError("Split manifest changed after creation")
    with open(manifest_path, encoding="utf-8", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    train_manifest = {row["sample_id"] for row in manifest if row["split"] == "train"}
    if set(sample_ids) != train_manifest:
        raise ValueError("Train labels differ from the saved split manifest")
    original_labels = datasets.load_source_labels(dataset_id, "train", dataset_version)
    for sid, label in zip(sample_ids, labels):
        parsed = datasets.parse_sample_id(sid)
        if (parsed is None or parsed[:3] != (dataset_id, dataset_version, "train")
                or parsed[3] >= len(original_labels) or int(original_labels[parsed[3]]) != int(label)):
            raise ValueError("Train ID/label differs from original source")
    selected_ids = set(AranSelector(dataset_id, dataset_version).select_episode(sample_ids, labels, scenario, seed))
    validate_partition(rows, selected_ids, scenario)
    picked = {i for i, sid in enumerate(sample_ids) if sid in selected_ids}

    episode = [(sample_ids[i], int(labels[i])) for i in range(len(sample_ids)) if i in picked]
    base = [(sample_ids[i], int(labels[i])) for i in range(len(sample_ids)) if i not in picked]
    episode_ids = sorted(s for s, _ in episode)

    request_config = {
        "dataset_id": dataset_id,
        "dataset_version": dataset_version,
        "split_id": split_id,
        "scenario": scenario,
        "seed": seed,
        "target_class": target_class,
    }
    request_hash = splits.sha256_json({"config": request_config, "episode_ids": episode_ids})
    deletion_request_id = f"del_{request_hash[:16]}"
    root = os.path.join(deletion_requests_dir(dataset_id, dataset_version), deletion_request_id)

    splits.write_json(
        os.path.join(root, "deletion_config.json"),
        {"deletion_request_id": deletion_request_id, "request_hash": request_hash, **request_config},
    )

    # deletion_manifest.csv : Train 전체의 역할 (episode / base)
    manifest_path = os.path.join(root, "deletion_manifest.csv")
    splits.write_csv(
        manifest_path,
        ["sample_id", "role"],
        [(s, "episode") for s, _ in episode] + [(s, "base") for s, _ in base],
    )

    update_forget_requests(
        dataset_id,
        dataset_version,
        deletion_request_id,
        [(deletion_request_id, split_id, scenario, seed, s) for s in episode_ids],
    )

    # 필수 데이터 검증: Base∩Episode=∅, Base∪Episode=Train, Episode=500
    episode_set = set(episode_ids)
    base_set = {s for s, _ in base}
    checks = {
        "overlap_ids": len(episode_set & base_set),
        "union_equals_train": (episode_set | base_set) == set(sample_ids),
        "episode_count_ok": len(episode) == EPISODE_SIZE,
    }

    return {
        "deletion_request_id": deletion_request_id,
        "split_id": split_id,
        "scenario": scenario,
        "seed": seed,
        "target_class": target_class,
        "request_hash": request_hash,
        "deletion_manifest_sha256": splits.sha256_file(manifest_path),
        "base_count": len(base),
        "episode_count": len(episode),
        "base_class_counts": np.bincount([l for _, l in base], minlength=num_classes).tolist(),
        "episode_class_counts": np.bincount([l for _, l in episode], minlength=num_classes).tolist(),
        "checks": checks,
    }


def update_forget_requests(dataset_id, dataset_version, deletion_request_id, new_rows):
    """forget_requests.csv(장형)에 이 요청의 Episode 행을 넣는다. 같은 요청의 이전 행은 교체한다."""
    path = os.path.join(deletion_requests_dir(dataset_id, dataset_version), "forget_requests.csv")
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            rows = [
                [r[k] for k in FORGET_REQUESTS_HEADER]
                for r in csv.DictReader(f)
                if r["deletion_request_id"] != deletion_request_id
            ]
    splits.write_csv(path, FORGET_REQUESTS_HEADER, rows + [list(r) for r in new_rows])


def read_deletion_config(dataset_id, dataset_version, deletion_request_id):
    path = os.path.join(
        deletion_requests_dir(dataset_id, dataset_version), deletion_request_id, "deletion_config.json"
    )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_episode_samples(dataset_id, dataset_version, deletion_request_id):
    """삭제 대상 목록 [{"sample_id", "label"}, ...] (라벨은 해당 분할의 train_labels.csv 에서 결합)."""
    config = read_deletion_config(dataset_id, dataset_version, deletion_request_id)
    sample_ids, labels = read_train_labels(dataset_id, dataset_version, config["split_id"])
    label_by_id = dict(zip(sample_ids, labels.tolist()))
    path = os.path.join(
        deletion_requests_dir(dataset_id, dataset_version), deletion_request_id, "deletion_manifest.csv"
    )
    with open(path, encoding="utf-8") as f:
        return [
            {"sample_id": r["sample_id"], "label": int(label_by_id[r["sample_id"]])}
            for r in csv.DictReader(f)
            if r["role"] == "episode"
        ]
