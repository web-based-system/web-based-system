
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import CIFAR10, SVHN

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from history import ImageStore, DEFAULT_CONFIG, make_batches

TRAIN_PATH = ROOT / "data" / "labeled" / "train_labels.csv"
REQUEST_PATH = ROOT / "data" / "forget_requests.csv"
RAW_DIR = ROOT / "data" / "raw"


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(name, condition):
    print(f"[{'PASS' if condition else 'FAIL'}] {name}")
    assert condition, name


def load_images(sample_ids):
    """app.py와 동일한 방식으로 원본 이미지를 불러온다."""
    datasets = {}
    images = []

    for sample_id in sample_ids:
        dataset_id, source_split, index = sample_id.rsplit("_", 2)
        index = int(index)

        key = (dataset_id, source_split)

        if key not in datasets:
            if dataset_id == "cifar10":
                datasets[key] = CIFAR10(
                    root=str(RAW_DIR),
                    train=(source_split == "train"),
                    download=False,
                )
            elif dataset_id == "svhn":
                datasets[key] = SVHN(
                    root=str(RAW_DIR),
                    split=source_split,
                    download=False,
                )
            else:
                raise ValueError(f"알 수 없는 데이터셋: {dataset_id}")

        image = datasets[key].data[index]

        # SVHN: (3,32,32) → (32,32,3)
        if image.shape[0] == 3:
            image = image.transpose(1, 2, 0)

        images.append(image)

    return np.stack(images)


def verify(dataset, scenario, train_rows, request_rows):
    print(f"\n===== {dataset} / {scenario} =====")

    # 1. Train 데이터 및 정답 라벨
    rows = [
        row for row in train_rows
        if row["dataset"] == dataset
    ]

    train_ids = [row["sample_id"] for row in rows]
    label_of = {
        row["sample_id"]: int(row["label"])
        for row in rows
    }

    # 2. Episode ID
    episode_ids = [
        row["sample_id"]
        for row in request_rows
        if row["dataset"] == dataset
        and row["scenario"] == scenario
    ]

    episode_set = set(episode_ids)
    base_ids = [
        sample_id for sample_id in train_ids
        if sample_id not in episode_set
    ]

    # 3. 기존 학습 일정과 동일한 배치 생성
    batches = make_batches(
        base_ids,
        episode_ids,
        42,
        DEFAULT_CONFIG.copy(),
    )

    batch_ids = [str(s) for s in batches["E"][0]]
    check("Episode 배치 크기", len(batch_ids) == 50)

    # 4. 실제 이미지 50장 로딩
    images = load_images(batch_ids)

    check("이미지 배열 크기", images.shape == (50, 32, 32, 3))
    check("이미지 자료형", images.dtype == np.uint8)

    # 5. ImageStore 구성
    # 배치 순서와 다르게 저장하여 ID 기반 조회를 검증
    reversed_ids = list(reversed(batch_ids))
    reversed_images = images[::-1].copy()
    reversed_labels = [
        label_of[s] for s in reversed_ids
    ]

    store = ImageStore(
        reversed_ids,
        reversed_images,
        reversed_labels,
    )

    # 6. 원래 배치 순서대로 조회
    x, y = store.batch(batch_ids)

    check("CNN 입력 텐서 크기", tuple(x.shape) == (50, 3, 32, 32))
    check("라벨 텐서 크기", tuple(y.shape) == (50,))
    check("이미지 텐서 자료형", x.dtype == torch.float32)
    check("라벨 텐서 자료형", y.dtype == torch.int64)

    # 7. 정규화 범위 확인
    check(
        "이미지 정규화 범위",
        bool(torch.all(x >= -1.0).item())
        and bool(torch.all(x <= 1.0).item()),
    )

    # 8. 이미지 ID와 라벨 대응 확인
    expected_labels = torch.tensor(
        [label_of[s] for s in batch_ids],
        dtype=torch.int64,
        device=y.device,
    )

    check(
        "이미지 ID와 라벨 대응",
        torch.equal(y, expected_labels),
    )

    # 9. 이미지 순서와 픽셀값 확인
    expected_images = torch.tensor(
        images,
        dtype=torch.float32,
        device=x.device,
    ).permute(0, 3, 1, 2) / 127.5 - 1.0

    check(
        "이미지 순서 및 픽셀값 일치",
        torch.allclose(x, expected_images, atol=1e-6),
    )

    print(f"[완료] {dataset} / {scenario}")


def main():
    train_rows = read_csv(TRAIN_PATH)
    request_rows = read_csv(REQUEST_PATH)

    for dataset in ("cifar10", "svhn"):
        for scenario in ("S1", "S2"):
            verify(dataset, scenario, train_rows, request_rows)

    print("\n모든 ImageStore 검증 통과!")


if __name__ == "__main__":
    main()
