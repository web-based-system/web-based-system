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

# Boundary adapted from C commit 18dd7ff; data loading uses A's provider.
# A's standalone source layout is shared data/raw (SVHN .mat files are flat).
_provider_cache = {}


def _validate_identity(dataset_id, dataset_version):
    from .identifiers import make_sample_id
    make_sample_id(dataset_id, dataset_version, "train", 0)


def dataset_dir(dataset_id, dataset_version=DEFAULT_DATASET_VERSION):
    _validate_identity(dataset_id, dataset_version)
    return os.path.join(DATA_ROOT, f"{dataset_id}_{dataset_version}")


def raw_dir(dataset_id, dataset_version=DEFAULT_DATASET_VERSION):
    _validate_identity(dataset_id, dataset_version)
    return os.environ.get("PROJECT6_RAW_DIR", os.path.join(DATA_ROOT, "raw"))


def get_provider(dataset_id, dataset_version=DEFAULT_DATASET_VERSION):
    from .providers import TorchvisionProvider
    _validate_identity(dataset_id, dataset_version)
    raw_root = os.path.abspath(raw_dir(dataset_id, dataset_version))
    download = os.environ.get("PROJECT6_DOWNLOAD_DATA", "0") == "1"
    subdir = os.environ.get("PROJECT6_SVHN_SUBDIR", "")
    key = (dataset_id, dataset_version, raw_root, download, subdir)
    if key not in _provider_cache:
        _provider_cache[key] = TorchvisionProvider(
            dataset_id, raw_root, dataset_version, download=download, svhn_subdir=subdir
        )
    return _provider_cache[key]


def load_source_labels(dataset_id, source_split, dataset_version=DEFAULT_DATASET_VERSION):
    return get_provider(dataset_id, dataset_version).get_labels(source_split)


def load_source_images(dataset_id, source_split, dataset_version=DEFAULT_DATASET_VERSION):
    """Compatibility array interface. Normal image requests load one item only."""
    provider = get_provider(dataset_id, dataset_version)
    count = len(provider.get_labels(source_split))
    return np.stack([provider.get_image(source_split, index).transpose(1, 2, 0) for index in range(count)])


def parse_sample_id(sample_id):
    from .identifiers import parse_sample_id as parse
    try:
        parsed = parse(sample_id)
    except (ValueError, TypeError):
        return None
    return tuple(parsed[key] for key in ("dataset_id", "dataset_version", "source_split", "source_index"))


def sample_image_png(dataset_id, dataset_version, source_split, source_index):
    import io
    from PIL import Image
    provider = get_provider(dataset_id, dataset_version)
    if not 0 <= source_index < len(provider.get_labels(source_split)):
        return None
    image = np.asarray(provider.get_image(source_split, source_index))
    if image.dtype != np.uint8 or image.shape != (3, 32, 32):
        raise ValueError("A source must return uint8 RGB CHW images")
    buf = io.BytesIO()
    Image.fromarray(image.transpose(1, 2, 0)).save(buf, format="PNG")
    return buf.getvalue()


def summarize_dataset(dataset_id, dataset_version=DEFAULT_DATASET_VERSION):
    _validate_identity(dataset_id, dataset_version)
    info = DATASETS[dataset_id]
    source_splits = {}
    for part in SOURCE_SPLITS:
        labels = load_source_labels(dataset_id, part, dataset_version)
        counts = np.bincount(labels, minlength=info["num_classes"])
        source_splits[part] = {
            "count": int(len(labels)),
            "class_counts": [{"class_id": c, "class_name": info["class_names"][c], "count": int(counts[c])}
                             for c in range(info["num_classes"])]
        }
    return {"dataset_id": dataset_id, "dataset_version": dataset_version, "name": info["name"],
            "modality": info["modality"], "num_classes": info["num_classes"],
            "class_names": info["class_names"], "total": sum(s["count"] for s in source_splits.values()),
            **source_splits}
