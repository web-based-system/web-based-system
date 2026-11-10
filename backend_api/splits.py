"""데이터 train, validation, public test, holdOut분할 만들기 (명세서 3.1 · 3.2).

Train · Validation 은 공식 train 데이터에서, Public Test · Holdout 은 공식 test 데이터에서
클래스마다 정해진 수만큼 겹치지 않게 뽑습니다. seed 가 같으면 언제나 같은 분할이 나옵니다.
"""

import csv
import hashlib
import os

import numpy as np

import datasets

SPLIT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "splits")

# 클래스당 몇 장씩 뽑을지 (명세서 3.1)
SIZES_PER_CLASS = {"train": 1000, "validation": 200, "public_test": 200, "holdout": 50}

# 어느 공식 데이터에서 뽑는지. 같은 공식 데이터에서 뽑는 집합끼리 한 묶음입니다.
SOURCES = {"train": ["train", "validation"], "test": ["public_test", "holdout"]}


# image_id함수 : 데이터셋의 이미지ID생성
def image_id(dataset_id, part, index):
    """이미지 ID 형식: cifar10-train-01234 (원본 데이터의 몇 번째인지 그대로 보존)"""
    return f"{dataset_id}-{part}-{int(index):05d}"


# pick함수 : 데이터셋 분할
"""{집합 이름: [(원본 파트, 원본 인덱스, 라벨), ...]} : 데이터의 집합별로 원본 데이터의 파트, 인덱스, 라벨을 튜플로 묶어 반환합니다."""


def pick(dataset_id, seed):
    """{집합 이름: [(원본 파트, 원본 인덱스, 라벨), ...]} 를 돌려줍니다."""
    rng = np.random.default_rng(seed)
    num_classes = datasets.DATASETS[dataset_id]["num_classes"]
    result = {}
    for part, names in SOURCES.items():
        labels = datasets.load_labels(dataset_id, part)
        groups = {name: [] for name in names}
        for c in range(num_classes):
            idx = rng.permutation(
                np.flatnonzero(labels == c)
            )  # 클래스 c 의 인덱스를 섞기
            need = sum(SIZES_PER_CLASS[name] for name in names)
            if len(idx) < need:
                raise ValueError(
                    f"{part} 의 클래스 {c} 이미지가 {len(idx)}장뿐이라 {need}장을 뽑을 수 없습니다"
                )
            start = 0
            for (
                name
            ) in names:  # 섞은 앞부분부터 차례로 잘라 가므로 서로 겹치지 않습니다
                groups[name].extend(idx[start : start + SIZES_PER_CLASS[name]].tolist())
                start += SIZES_PER_CLASS[name]
        for name in names:
            result[name] = [(part, i, int(labels[i])) for i in sorted(groups[name])]
    return result


# csv 파일 쓰기
def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


# manifest 파일의 해시 계산
def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


"""분할을 만들어 파일로 저장하고, DB 에 넣을 요약을 돌려줍니다.
파일은 각각 manifests/split_manifest.csv, labeled/train_labels.csv, labeled/validation_labels.csv, labeled/public_test_labels.csv, holdout/holdout_inputs.csv, holdout/holdout_labels.csv
에 저장됩니다. 같은 시드면 언제나 같은 분할이 나옵니다."""


def generate(dataset_id, seed):
    sets = pick(dataset_id, seed)
    folder = f"{dataset_id}_seed{seed}"
    root = os.path.join(SPLIT_DIR, folder)

    # manifests/split_manifest.csv : 모든 집합의 이미지 ID 와 원본 인덱스 (라벨 없음)
    manifest = os.path.join(root, "manifests", "split_manifest.csv")
    write_csv(
        manifest,
        ["image_id", "split", "source_part", "source_index"],
        [
            (image_id(dataset_id, p, i), name, p, i)
            for name, rows in sets.items()
            for p, i, _ in rows
        ],
    )

    # labeled/ : 정답 포함 파일 (train · validation · public_test)
    for name in ("train", "validation", "public_test"):
        write_csv(
            os.path.join(root, "labeled", f"{name}_labels.csv"),
            ["image_id", "label"],
            [(image_id(dataset_id, p, i), label) for p, i, label in sets[name]],
        )

    # holdout/ : 입력과 정답을 다른 파일로 나눕니다 (명세서 3.2)
    holdout = sets["holdout"]
    write_csv(
        os.path.join(root, "holdout", "holdout_inputs.csv"),
        ["image_id", "source_part", "source_index"],
        [(image_id(dataset_id, p, i), p, i) for p, i, _ in holdout],
    )
    write_csv(
        os.path.join(root, "holdout", "holdout_labels.csv"),
        ["image_id", "label"],
        [(image_id(dataset_id, p, i), label) for p, i, label in holdout],
    )

    # 필수 프로토콜: 분할 간 중복 ID 0건, 집합별 개수 확인
    all_ids = [image_id(dataset_id, p, i) for rows in sets.values() for p, i, _ in rows]
    num_classes = datasets.DATASETS[dataset_id]["num_classes"]
    checks = {
        "duplicate_ids": len(all_ids) - len(set(all_ids)),
        "sizes_ok": all(
            len(sets[n]) == s * num_classes for n, s in SIZES_PER_CLASS.items()
        ),
    }

    summary = []
    for name, rows in sets.items():
        counts = np.bincount([label for _, _, label in rows], minlength=num_classes)
        summary.append(
            {
                "name": name,
                "source_part": rows[0][0],
                "count": len(rows),
                "class_counts": counts.tolist(),
            }
        )

    return {
        "folder": folder,
        "manifest_sha256": sha256(manifest),
        "sets": summary,
        "checks": checks,
    }
