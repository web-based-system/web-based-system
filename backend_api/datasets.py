"""CIFAR-10 / SVHN 데이터셋 정보와 클래스별 개수 등 기본 정보 계산."""

import os 

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw") #데이터 경로 저장

CIFAR10_CLASSES = [ #CiFAR-10에 기본적으로 포함된 클래스 이름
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

#
DATASETS = {  #클래스 개수 등 전체적은 데이터셋 정보 저장
    "cifar10": {
        "id": "cifar10",
        "spec_id": "D1",
        "name": "CIFAR-10",
        "purpose": "기본 모델 및 Unlearning 검증",
        "image_shape": [32, 32, 3],
        "num_classes": 10,
        "classes": CIFAR10_CLASSES,
        "source": "https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.CIFAR10.html", #Data-Dir에 내려받은 데이터셋의 출처
    },
    "svhn": {
        "id": "svhn",
        "spec_id": "D2",
        "name": "SVHN",
        "purpose": "다른 이미지 도메인에서 결과 검증",
        "image_shape": [32, 32, 3],
        "num_classes": 10,
        "classes": [str(i) for i in range(10)],
        "source": "https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.SVHN.html",
    },
}

PARTS = ("train", "test") #train, test 데이터셋 구분

_label_cache = {}

#라벨 배열을 통해서 여러 번 데이터를 내려받지 않도록 함.
def load_labels(dataset_id, part):
    """공식 train/test 데이터의 라벨(클래스를 인덱스로 매핑한 것) 배열. 처음 호출 시 torchvision이 data/raw/에 내려받는다."""
    key = (dataset_id, part)
    if key not in _label_cache:
        import torchvision

        if dataset_id == "cifar10":
            ds = torchvision.datasets.CIFAR10(
                DATA_DIR, train=(part == "train"), download=True
            )
            labels = ds.targets
        elif dataset_id == "svhn":
            ds = torchvision.datasets.SVHN(
                os.path.join(DATA_DIR, "svhn"), split=part, download=True
            )
            labels = ds.labels
        else:
            raise KeyError(dataset_id)
        _label_cache[key] = np.asarray(labels, dtype=np.int64)
    return _label_cache[key]

#데이터셋 요약 정보 계산(아직 사용 안함)
def summarize(dataset_id):
    info = DATASETS[dataset_id]
    parts = {}
    for part in PARTS:
        labels = load_labels(dataset_id, part)
        counts = np.bincount(labels, minlength=info["num_classes"])
        parts[part] = {
            "count": int(len(labels)),
            "class_counts": [
                {
                    "class_id": c,
                    "class_name": info["classes"][c],
                    "count": int(counts[c]),
                }
                for c in range(info["num_classes"])
            ], 
        }
    return {
        "id": info["id"],
        "name": info["name"],
        "num_classes": info["num_classes"],
        "total": sum(p["count"] for p in parts.values()),
        **parts,
    }
