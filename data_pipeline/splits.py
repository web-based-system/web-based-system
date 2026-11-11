"""Train / Validation / Public Test / Holdout 분할 생성 (팀 공통 개발 규격 v1.1 §03.2, §03.4).

Train · Validation 은 공식 train 데이터에서, Public Test · Holdout 은 공식 test 데이터에서
클래스마다 정해진 수만큼 겹치지 않게 뽑는다. 같은 dataset_version·seed 면 언제나 같은 분할이 나온다.

저장 위치 (data/{dataset_id}_{dataset_version}/splits/{split_id}/):
    split_config.json                 생성 시드·설정·전체 해시
    manifests/split_manifest.csv      sample_id,dataset_id,dataset_version,source_split,source_index,split
    labeled/{train,validation,public_test}_labels.csv   sample_id,label
    holdout/holdout_inputs.csv        sample_id,input_path   (정답 없음)
    holdout/holdout_labels.csv        sample_id,label        (최종 평가 전용)
    holdout/inputs/{sample_id}.png
"""

import csv
import hashlib
import json
import os

import numpy as np

import datasets

# 분할 이름 (규격 §03.1)
SPLIT_NAMES = ("train", "validation", "public_test", "holdout")

# 클래스당 표본 수 (규격 §03.2)
SPLIT_SIZES_PER_CLASS = {"train": 1000, "validation": 200, "public_test": 200, "holdout": 50}

# 어느 공식 원본(source_split)에서 뽑는지. 같은 원본에서 뽑는 분할끼리 한 묶음이다.
SPLITS_BY_SOURCE = {"train": ["train", "validation"], "test": ["public_test", "holdout"]}


def make_sample_id(dataset_id, dataset_version, source_split, source_index):
    """sample_id 형식: {dataset}_{version}_{source_split}_{source_index:06d}
    예: cifar10_v1_train_000123 (원본 인덱스를 그대로 보존)"""
    return f"{dataset_id}_{dataset_version}_{source_split}_{int(source_index):06d}"


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def sha256_json(obj):
    """정렬된 JSON 으로 정규화한 객체의 SHA-256 (규격 §08.1)."""
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_dir(dataset_id, dataset_version, split_id):
    """data/{dataset_id}_{dataset_version}/splits/{split_id}/"""
    return os.path.join(datasets.dataset_dir(dataset_id, dataset_version), "splits", split_id)


def sample_split_indices(dataset_id, seed, dataset_version=datasets.DEFAULT_DATASET_VERSION):
    """{split: [(source_split, source_index, label), ...]} 를 돌려준다."""
    rng = np.random.default_rng(seed)
    num_classes = datasets.DATASETS[dataset_id]["num_classes"]
    result = {}
    for source_split, split_names in SPLITS_BY_SOURCE.items():
        labels = datasets.load_source_labels(dataset_id, source_split, dataset_version)
        picked = {split: [] for split in split_names}
        need = sum(SPLIT_SIZES_PER_CLASS[split] for split in split_names)
        for c in range(num_classes):
            idx = rng.permutation(np.flatnonzero(labels == c))  # 클래스 c 의 원본 인덱스를 섞기
            if len(idx) < need:
                raise ValueError(
                    f"{source_split} 의 클래스 {c} 이미지가 {len(idx)}장뿐이라 {need}장을 뽑을 수 없습니다"
                )
            start = 0
            for split in split_names:  # 섞은 앞부분부터 차례로 잘라 가므로 서로 겹치지 않는다
                picked[split].extend(idx[start : start + SPLIT_SIZES_PER_CLASS[split]].tolist())
                start += SPLIT_SIZES_PER_CLASS[split]
        for split in split_names:
            result[split] = [(source_split, i, int(labels[i])) for i in sorted(picked[split])]
    return result


def generate_split(dataset_id, seed, dataset_version=datasets.DEFAULT_DATASET_VERSION):
    """분할을 만들어 파일로 저장하고, DB 에 넣을 요약을 돌려준다.

    split_id = "split_" + (정규화한 설정 + sample_id 목록)의 SHA-256 앞 16자 (규격 §08.1).
    """
    rows_by_split = sample_split_indices(dataset_id, seed, dataset_version)
    num_classes = datasets.DATASETS[dataset_id]["num_classes"]

    def sid(source_split, source_index):
        return make_sample_id(dataset_id, dataset_version, source_split, source_index)

    split_config = {
        "dataset_id": dataset_id,
        "dataset_version": dataset_version,
        "seed": seed,
        "sizes_per_class": SPLIT_SIZES_PER_CLASS,
    }
    assignments = sorted(
        (sid(s, i), split) for split, rows in rows_by_split.items() for s, i, _ in rows
    )
    split_hash = sha256_json({"config": split_config, "assignments": assignments})
    split_id = f"split_{split_hash[:16]}"
    root = split_dir(dataset_id, dataset_version, split_id)
    data_root = datasets.dataset_dir(dataset_id, dataset_version)

    # split_config.json : 생성 시드·설정·전체 해시 보존
    write_json(
        os.path.join(root, "split_config.json"),
        {"split_id": split_id, "split_hash": split_hash, **split_config},
    )

    # manifests/split_manifest.csv : 모든 분할의 원본 ID·인덱스 (정답 없음)
    manifest_path = os.path.join(root, "manifests", "split_manifest.csv")
    write_csv(
        manifest_path,
        ["sample_id", "dataset_id", "dataset_version", "source_split", "source_index", "split"],
        [
            (sid(s, i), dataset_id, dataset_version, s, i, split)
            for split in SPLIT_NAMES
            for s, i, _ in rows_by_split[split]
        ],
    )

    # labeled/ : 정답 파일 (train · validation · public_test)
    for split in ("train", "validation", "public_test"):
        write_csv(
            os.path.join(root, "labeled", f"{split}_labels.csv"),
            ["sample_id", "label"],
            [(sid(s, i), label) for s, i, label in rows_by_split[split]],
        )

    # holdout/ : 입력과 정답을 다른 파일로 분리. input_path 는 데이터 루트 기준 상대 경로.
    from PIL import Image

    holdout_rows = rows_by_split["holdout"]
    images = datasets.load_source_images(dataset_id, "test", dataset_version)
    input_rows = []
    for s, i, _ in holdout_rows:
        abs_path = os.path.join(root, "holdout", "inputs", f"{sid(s, i)}.png")
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        Image.fromarray(images[i]).save(abs_path)
        input_rows.append((sid(s, i), os.path.relpath(abs_path, data_root).replace(os.sep, "/")))
    write_csv(
        os.path.join(root, "holdout", "holdout_inputs.csv"),
        ["sample_id", "input_path"],
        input_rows,
    )
    write_csv(
        os.path.join(root, "holdout", "holdout_labels.csv"),
        ["sample_id", "label"],
        [(sid(s, i), label) for s, i, label in holdout_rows],
    )

    # 필수 프로토콜: 분할 간 중복 ID 0건, 분할별 개수 확인
    all_ids = [sample_id for sample_id, _ in assignments]
    checks = {
        "duplicate_ids": len(all_ids) - len(set(all_ids)),
        "sizes_ok": all(
            len(rows_by_split[split]) == n * num_classes
            for split, n in SPLIT_SIZES_PER_CLASS.items()
        ),
    }

    split_summaries = []
    for split in SPLIT_NAMES:
        rows = rows_by_split[split]
        counts = np.bincount([label for _, _, label in rows], minlength=num_classes)
        split_summaries.append(
            {
                "split": split,
                "source_split": rows[0][0],
                "count": len(rows),
                "class_counts": counts.tolist(),
            }
        )

    return {
        "split_id": split_id,
        "dataset_id": dataset_id,
        "dataset_version": dataset_version,
        "seed": seed,
        "split_hash": split_hash,
        "manifest_sha256": sha256_file(manifest_path),
        "splits": split_summaries,
        "checks": checks,
    }


def read_split_config(dataset_id, dataset_version, split_id):
    with open(os.path.join(split_dir(dataset_id, dataset_version, split_id), "split_config.json"), encoding="utf-8") as f:
        return json.load(f)
