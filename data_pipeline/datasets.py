"""CIFAR-10 / SVHN 데이터셋 정보, 원본 로드, 클래스별 개수 요약 (팀 공통 개발 규격 v1.1 §03).

저장 위치 (규격 §08.1):
    data/{dataset_id}_{dataset_version}/raw/   torchvision 원본 다운로드
"""

import os

import numpy as np

# 프로젝트 루트의 data/ (규격 §02 폴더 구조)
DATA_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"
)

# [팀규칙] dataset_version 은 팀 내부 v1 부터 시작한다. 공식 배포 버전이 아니다.
DEFAULT_DATASET_VERSION = "v1"

CIFAR10_CLASS_NAMES = [  # CIFAR-10 공식 클래스 순서
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

# [팀규칙] dataset_id 는 cifar10, svhn, aegis2 (aegis2 는 아직 미구현)
DATASETS = {
    "cifar10": {
        "dataset_id": "cifar10",
        "name": "CIFAR-10",
        "modality": "image",
        "purpose": "기본 모델 및 Unlearning 검증",
        "image_shape": [32, 32, 3],
        "num_classes": 10,
        "class_names": CIFAR10_CLASS_NAMES,
        "source": "https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.CIFAR10.html",
    },
    "svhn": {
        "dataset_id": "svhn",
        "name": "SVHN",
        "modality": "image",
        "purpose": "다른 이미지 도메인에서 결과 검증",
        "image_shape": [32, 32, 3],
        "num_classes": 10,
        # [필수] torchvision 의 0~9 라벨을 그대로 사용한다. 10→0 변환을 다시 하지 않는다.
        "class_names": [str(i) for i in range(10)],
        "source": "https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.SVHN.html",
    },
}

# 공식 원본 데이터의 구분 (sample_id 의 source_split)
SOURCE_SPLITS = ("train", "test")

_source_cache = {}


def dataset_dir(dataset_id, dataset_version=DEFAULT_DATASET_VERSION):
    """data/{dataset_id}_{dataset_version}/"""
    return os.path.join(DATA_ROOT, f"{dataset_id}_{dataset_version}")


def raw_dir(dataset_id, dataset_version=DEFAULT_DATASET_VERSION):
    """data/{dataset_id}_{dataset_version}/raw/"""
    return os.path.join(dataset_dir(dataset_id, dataset_version), "raw")


def _load_source(dataset_id, source_split, dataset_version):
    """공식 train/test 원본을 (images uint8 [N,32,32,3], labels int64 [N]) 로 돌려준다.
    처음 호출 시 torchvision 이 raw/ 에 내려받고, 이후에는 메모리에 캐시한다."""
    key = (dataset_id, dataset_version, source_split)
    if key not in _source_cache:
        import torchvision

        root = raw_dir(dataset_id, dataset_version)
        if dataset_id == "cifar10":
            ds = torchvision.datasets.CIFAR10(
                root, train=(source_split == "train"), download=True
            )
            images, labels = ds.data, ds.targets  # NHWC
        elif dataset_id == "svhn":
            ds = torchvision.datasets.SVHN(root, split=source_split, download=True)
            images, labels = ds.data.transpose(0, 2, 3, 1), ds.labels  # NCHW → NHWC
        else:
            raise KeyError(dataset_id)
        _source_cache[key] = (
            np.asarray(images, dtype=np.uint8),
            np.asarray(labels, dtype=np.int64),
        )
    return _source_cache[key]


def load_source_labels(dataset_id, source_split, dataset_version=DEFAULT_DATASET_VERSION):
    """공식 train/test 원본의 라벨 배열 int64 [N]. 인덱스 = source_index."""
    return _load_source(dataset_id, source_split, dataset_version)[1]


def load_source_images(dataset_id, source_split, dataset_version=DEFAULT_DATASET_VERSION):
    """공식 train/test 원본의 이미지 배열 uint8 [N,32,32,3]. 인덱스 = source_index."""
    return _load_source(dataset_id, source_split, dataset_version)[0]


def parse_sample_id(sample_id):
    """'cifar10_v1_train_000123' → (dataset_id, dataset_version, source_split, source_index).
    형식이 틀리거나 범위를 벗어나면 None."""
    parts = sample_id.split("_")
    if len(parts) != 4:
        return None
    dataset_id, dataset_version, source_split, index = parts
    if (
        dataset_id not in DATASETS
        or source_split not in SOURCE_SPLITS
        or len(index) != 6
        or not index.isdigit()
    ):
        return None
    return dataset_id, dataset_version, source_split, int(index)


def sample_image_png(dataset_id, dataset_version, source_split, source_index):
    """원본 이미지 한 장을 PNG 바이트로 돌려준다. 인덱스가 범위를 벗어나면 None."""
    import io

    from PIL import Image

    images = load_source_images(dataset_id, source_split, dataset_version)
    if not 0 <= source_index < len(images):
        return None
    buf = io.BytesIO()
    Image.fromarray(images[source_index]).save(buf, format="PNG")
    return buf.getvalue()


def summarize_dataset(dataset_id, dataset_version=DEFAULT_DATASET_VERSION):
    """공식 train/test 별 이미지 수와 클래스별 개수 (GET /api/datasets/{id}/summary)."""
    info = DATASETS[dataset_id]
    source_splits = {}
    for source_split in SOURCE_SPLITS:
        labels = load_source_labels(dataset_id, source_split, dataset_version)
        counts = np.bincount(labels, minlength=info["num_classes"])
        source_splits[source_split] = {
            "count": int(len(labels)),
            "class_counts": [
                {
                    "class_id": c,
                    "class_name": info["class_names"][c],
                    "count": int(counts[c]),
                }
                for c in range(info["num_classes"])
            ],
        }
    return {
        "dataset_id": info["dataset_id"],
        "dataset_version": dataset_version,
        "name": info["name"],
        "modality": info["modality"],
        "num_classes": info["num_classes"],
        "class_names": info["class_names"],
        "total": sum(s["count"] for s in source_splits.values()),
        **source_splits,
    }
