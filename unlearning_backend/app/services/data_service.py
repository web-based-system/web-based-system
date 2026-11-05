"""(A) 데이터셋 로딩·분할·삭제 요청 — 실제 구현.

명세서 2장(데이터셋), 3장(분할 및 정답 관리), 4장(삭제 데이터 구성)을 따릅니다.
torchvision이 없으면 'synthetic' 모드로 동작합니다. synthetic 모드는 공식 데이터셋과 같은
크기의 가짜 라벨을 만들어 API/화면 개발용으로만 쓰며, 연구 결과에 사용하면 안 됩니다.
"""
import csv
import hashlib
import json
import os
import platform
import threading

import numpy as np
from flask import current_app

from .. import db
from ..errors import ApiError, not_found
from .pngio import encode_png

# ---------------------------------------------------------------- 데이터셋 목록 (명세서 2.1)
CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
SVHN_CLASSES = [str(i) for i in range(10)]

DATASETS = {
    "cifar10": {
        "id": "cifar10", "code": "D1", "name": "CIFAR-10", "num_classes": 10, "classes": CIFAR10_CLASSES,
        "image_shape": [3, 32, 32], "purpose": "기본 모델 및 Unlearning 검증", "level": "20~100%",
        "url": "https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.CIFAR10.html",
        "official_sizes": {"train": 50000, "test": 10000}, "supported": True,
    },
    "svhn": {
        "id": "svhn", "code": "D2", "name": "SVHN", "num_classes": 10, "classes": SVHN_CLASSES,
        "image_shape": [3, 32, 32], "purpose": "다른 이미지 도메인에서 결과 검증", "level": "20~100%",
        "url": "https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.SVHN.html",
        "official_sizes": {"train": 73257, "test": 26032}, "supported": True,
    },
    "cifar100": {
        "id": "cifar100", "code": "D3", "name": "CIFAR-100", "num_classes": 100, "classes": None,
        "image_shape": [3, 32, 32], "purpose": "상위·하위 클래스 관계에 따른 추가 분석", "level": "심화",
        "url": "https://www.cs.toronto.edu/~kriz/cifar.html",
        "official_sizes": {"train": 50000, "test": 10000}, "supported": False,
    },
    "aegis2": {
        "id": "aegis2", "code": "D4", "name": "Aegis AI Content Safety Dataset 2.0", "num_classes": 2,
        "classes": ["safe", "unsafe"], "image_shape": None,
        "purpose": "AI 콘텐츠 안전성 판단에 대한 삭제 효과 평가", "level": "100%",
        "url": "https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0",
        "official_sizes": None, "supported": False,
    },
}

# 명세서 3.1: 클래스당 개수
DEFAULT_SPLIT_CONFIG = {"train_per_class": 1000, "validation_per_class": 200,
                        "public_test_per_class": 200, "holdout_per_class": 50}
EPISODE_SIZE = 500  # 명세서 4장

_cache = {}
_cache_lock = threading.Lock()


# ---------------------------------------------------------------- 원본 로딩
def resolve_source():
    src = current_app.config["DATASET_SOURCE"]
    if src != "auto":
        return src
    try:
        import torchvision  # noqa: F401
        return "torchvision"
    except ImportError:
        return "synthetic"


def get_dataset_info(dataset_id):
    info = DATASETS.get(dataset_id)
    if info is None:
        raise not_found("데이터셋", dataset_id)
    return info


def _require_supported(dataset_id):
    info = get_dataset_info(dataset_id)
    if not info["supported"]:
        raise ApiError(f"{info['name']}은(는) 아직 지원하지 않습니다 (심화/100% 단계).", 400, "unsupported_dataset")
    return info


def _load_torchvision(dataset_id, part):
    import torchvision
    root = os.path.join(current_app.config["DATA_DIR"], "raw")
    dl = current_app.config["DATASET_DOWNLOAD"]
    if dataset_id == "cifar10":
        ds = torchvision.datasets.CIFAR10(root=root, train=(part == "train"), download=dl)
        return np.asarray(ds.targets, dtype=np.int64), ds.data  # data: (N, 32, 32, 3)
    if dataset_id == "svhn":
        ds = torchvision.datasets.SVHN(root=os.path.join(root, "svhn"), split=part, download=dl)
        return np.asarray(ds.labels, dtype=np.int64), ds.data  # data: (N, 3, 32, 32)
    raise ApiError("지원하지 않는 데이터셋", 400)


def _load_synthetic(dataset_id, part):
    n = DATASETS[dataset_id]["official_sizes"][part]
    rng = np.random.default_rng({"cifar10": 1000, "svhn": 2000}[dataset_id] + (0 if part == "train" else 1))
    labels = np.arange(n) % 10
    rng.shuffle(labels)
    return labels.astype(np.int64), None


def load_official(dataset_id, part):
    """공식 train/test 라벨과 (있으면) 이미지 배열을 돌려줍니다. 메모리에 캐시됩니다."""
    _require_supported(dataset_id)
    source = resolve_source()
    key = (source, dataset_id, part)
    with _cache_lock:
        if key not in _cache:
            loader = _load_torchvision if source == "torchvision" else _load_synthetic
            labels, images = loader(dataset_id, part)
            _cache[key] = {"labels": labels, "images": images, "source": source}
    return _cache[key]


def image_id(dataset_id, part, index):
    return f"{dataset_id}-{part}-{int(index):05d}"


def parse_image_id(img_id):
    try:
        dataset_id, part, idx = img_id.rsplit("-", 2)
        return dataset_id, part, int(idx)
    except ValueError:
        raise ApiError(f"잘못된 이미지 ID: {img_id}", 400, "bad_image_id")


def get_image_png(img_id):
    dataset_id, part, idx = parse_image_id(img_id)
    data = load_official(dataset_id, part)
    if idx < 0 or idx >= len(data["labels"]):
        raise not_found("이미지", img_id)
    if data["images"] is not None:
        arr = data["images"][idx]
        if arr.shape[0] == 3:  # SVHN: CHW → HWC
            arr = np.transpose(arr, (1, 2, 0))
    else:  # synthetic: 클래스별 색 + 노이즈 placeholder
        label = int(data["labels"][idx])
        rng = np.random.default_rng(idx)
        hue = np.array([(label * 70) % 256, (label * 130 + 60) % 256, (label * 190 + 120) % 256])
        arr = np.clip(hue + rng.integers(-40, 40, size=(32, 32, 3)), 0, 255)
    return encode_png(arr)


def official_summary(dataset_id):
    info = get_dataset_info(dataset_id)
    if not info["supported"]:
        return None
    out = {}
    for part in ("train", "test"):
        labels = load_official(dataset_id, part)["labels"]
        out[part] = {"count": int(len(labels)),
                     "class_counts": np.bincount(labels, minlength=info["num_classes"]).tolist()}
    return out


# ---------------------------------------------------------------- 파일 유틸
def _write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(path):
    return os.path.relpath(path, current_app.config["DATA_DIR"]).replace(os.sep, "/")


def abs_data_path(rel):
    return os.path.join(current_app.config["DATA_DIR"], rel)


# ---------------------------------------------------------------- 분할 생성 (명세서 3장)
def _per_class_pick(labels, num_classes, sizes, rng):
    """각 클래스에서 sizes 순서대로 겹치지 않게 인덱스를 뽑습니다."""
    picks = [[] for _ in sizes]
    for c in range(num_classes):
        idx = np.flatnonzero(labels == c)
        need = sum(sizes)
        if len(idx) < need:
            raise ApiError(f"클래스 {c}의 이미지가 부족합니다 ({len(idx)} < {need}).", 400, "not_enough_data")
        idx = rng.permutation(idx)
        start = 0
        for i, s in enumerate(sizes):
            picks[i].extend(idx[start:start + s].tolist())
            start += s
    return [sorted(p) for p in picks]


def generate_split(dataset_id, seed, config=None):
    info = _require_supported(dataset_id)
    cfg = {**DEFAULT_SPLIT_CONFIG, **(config or {})}
    seed = int(seed)
    source = resolve_source()
    split_id = f"{dataset_id}-seed{seed}" + ("" if cfg == DEFAULT_SPLIT_CONFIG else "-" + hashlib.sha1(
        json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:6])

    train = load_official(dataset_id, "train")["labels"]
    test = load_official(dataset_id, "test")["labels"]
    rng = np.random.default_rng(seed)
    nc = info["num_classes"]
    tr_idx, val_idx = _per_class_pick(train, nc, [cfg["train_per_class"], cfg["validation_per_class"]], rng)
    pt_idx, ho_idx = _per_class_pick(test, nc, [cfg["public_test_per_class"], cfg["holdout_per_class"]], rng)

    sets = {
        "train": ("train", tr_idx, train),
        "validation": ("train", val_idx, train),
        "public_test": ("test", pt_idx, test),
        "holdout": ("test", ho_idx, test),
    }

    root = os.path.join(current_app.config["DATA_DIR"], "splits", split_id)
    files = {}
    manifest_rows = []
    for name, (part, idxs, labels) in sets.items():
        for i in idxs:
            manifest_rows.append([image_id(dataset_id, part, i), dataset_id, part, i, name])
        if name == "holdout":
            continue
        p = os.path.join(root, "labeled", f"{name}_labels.csv")
        _write_csv(p, ["image_id", "source_split", "source_index", "label"],
                   [[image_id(dataset_id, part, i), part, i, int(labels[i])] for i in idxs])
        files[f"{name}_labels"] = _rel(p)

    # split_manifest.csv: 라벨 없음 (Holdout 정답이 섞이지 않도록)
    p = os.path.join(root, "manifests", "split_manifest.csv")
    _write_csv(p, ["image_id", "dataset", "source_split", "source_index", "split"], manifest_rows)
    files["split_manifest"] = _rel(p)

    # Holdout: 입력과 정답을 별도 파일로 (명세서 3.2)
    ho_inputs = [[image_id(dataset_id, "test", i), f"holdout/inputs/{image_id(dataset_id, 'test', i)}.png"]
                 for i in ho_idx]
    p = os.path.join(root, "holdout", "holdout_inputs.csv")
    _write_csv(p, ["image_id", "input_path"], ho_inputs)
    files["holdout_inputs"] = _rel(p)
    p = os.path.join(root, "holdout", "holdout_labels.csv")
    _write_csv(p, ["image_id", "label"], [[image_id(dataset_id, "test", i), int(test[i])] for i in ho_idx])
    files["holdout_labels"] = _rel(p)
    inputs_dir = os.path.join(root, "holdout", "inputs")
    os.makedirs(inputs_dir, exist_ok=True)
    for img_id, _ in ho_inputs:
        with open(os.path.join(inputs_dir, f"{img_id}.png"), "wb") as f:
            f.write(get_image_png(img_id))
    os.makedirs(os.path.join(root, "predictions"), exist_ok=True)

    # 해시: 분할 결과(이미지 ID와 집합)가 같으면 같은 값 → 재현성 확인
    content_hash = hashlib.sha256(json.dumps(
        {k: v[1] for k, v in sets.items()}, sort_keys=True).encode()).hexdigest()

    counts = {name: {"count": len(idxs), "class_counts": np.bincount(labels[idxs], minlength=nc).tolist()}
              for name, (_, idxs, labels) in sets.items()}

    validation = _validate_split(sets, cfg, nc)
    previous = db.get("splits", split_id)
    validation["reproducible"] = None if previous is None else (previous["content_hash"] == content_hash)
    validation["passed"] = all(v for k, v in validation.items() if isinstance(v, bool))

    manifest = {
        "split_id": split_id, "dataset": info["name"], "dataset_id": dataset_id, "source": source,
        "source_url": info["url"], "source_version": _torchvision_version() if source == "torchvision" else "synthetic",
        "seed": seed, "split_config": cfg, "content_hash": content_hash,
        "file_sha256": {k: file_sha256(abs_data_path(v)) for k, v in files.items()},
        "generator": "app/services/data_service.py:generate_split", "created_at": db.now(),
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
    }
    p = os.path.join(root, "manifests", "dataset_manifest.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    files["dataset_manifest"] = _rel(p)

    db.insert("splits", {"id": split_id, "dataset": dataset_id, "seed": seed, "source": source, "config": cfg,
                         "counts": counts, "files": files, "content_hash": content_hash,
                         "validation": validation, "created_at": db.now()}, replace=True)
    return db.get("splits", split_id)


def _torchvision_version():
    try:
        import torchvision
        return torchvision.__version__
    except ImportError:
        return None


def _validate_split(sets, cfg, nc):
    ids = {name: {(part, i) for i in idxs} for name, (part, idxs, _) in sets.items()}
    names = list(ids)
    overlaps = {f"{a}&{b}": len(ids[a] & ids[b]) for i, a in enumerate(names) for b in names[i + 1:]}
    expected = {"train": cfg["train_per_class"] * nc, "validation": cfg["validation_per_class"] * nc,
                "public_test": cfg["public_test_per_class"] * nc, "holdout": cfg["holdout_per_class"] * nc}
    return {
        "no_overlap": all(v == 0 for v in overlaps.values()),
        "overlap_counts": overlaps,
        "counts_match": all(len(ids[k]) == v for k, v in expected.items()),
        "expected_counts": expected,
        "train_val_from_official_train": all(p == "train" for p, _ in ids["train"] | ids["validation"]),
        "test_holdout_from_official_test": all(p == "test" for p, _ in ids["public_test"] | ids["holdout"]),
    }


def split_ids(split, name):
    """분할의 특정 집합(train/validation/public_test)의 [(image_id, label)] 목록."""
    rows = read_csv(abs_data_path(split["files"][f"{name}_labels"]))
    return [(r["image_id"], int(r["label"])) for r in rows]


def get_split(split_id):
    split = db.get("splits", split_id)
    if split is None:
        raise not_found("데이터 분할", split_id)
    return split


# ---------------------------------------------------------------- 삭제 요청 (명세서 4장)
def create_deletion_request(split_id, scenario, seed, target_class=3):
    split = get_split(split_id)
    scenario = str(scenario).upper()
    if scenario not in ("S1", "S2"):
        raise ApiError("scenario는 'S1'(Balanced Random) 또는 'S2'(Class-Concentrated)여야 합니다.", 400, "bad_scenario")
    seed = int(seed)
    nc = get_dataset_info(split["dataset"])["num_classes"]
    train = split_ids(split, "train")
    labels = np.array([l for _, l in train])
    rng = np.random.default_rng(seed)

    if scenario == "S1":
        per = EPISODE_SIZE // nc
        episode_pos = []
        for c in range(nc):
            episode_pos.extend(rng.choice(np.flatnonzero(labels == c), per, replace=False).tolist())
        target_class = None
    else:
        target_class = int(target_class)
        if not 0 <= target_class < nc:
            raise ApiError(f"target_class는 0~{nc - 1} 사이여야 합니다.", 400, "bad_class")
        cand = np.flatnonzero(labels == target_class)
        if len(cand) < EPISODE_SIZE:
            raise ApiError("대상 클래스의 이미지가 500장보다 적습니다.", 400, "not_enough_data")
        episode_pos = rng.choice(cand, EPISODE_SIZE, replace=False).tolist()

    ep_set = set(episode_pos)
    rows = [[img, lbl, "episode" if i in ep_set else "base"] for i, (img, lbl) in enumerate(train)]
    req_id = f"{split_id}-{scenario}-seed{seed}" + (f"-c{target_class}" if scenario == "S2" else "")
    root = os.path.join(current_app.config["DATA_DIR"], "deletion_requests", req_id)
    p = os.path.join(root, "forget_requests.csv")
    _write_csv(p, ["image_id", "label", "role"], rows)
    files = {"forget_requests": _rel(p)}

    base_ids = {r[0] for r in rows if r[2] == "base"}
    ep_ids = {r[0] for r in rows if r[2] == "episode"}
    counts = {
        "train": len(rows), "base": len(base_ids), "episode": len(ep_ids),
        "class_counts": {
            "base": np.bincount([r[1] for r in rows if r[2] == "base"], minlength=nc).tolist(),
            "episode": np.bincount([r[1] for r in rows if r[2] == "episode"], minlength=nc).tolist(),
        },
    }
    content_hash = hashlib.sha256(json.dumps(sorted(ep_ids)).encode()).hexdigest()
    previous = db.get("deletion_requests", req_id)
    validation = {
        "no_overlap": len(base_ids & ep_ids) == 0,
        "union_equals_train": (base_ids | ep_ids) == {img for img, _ in train},
        "episode_is_500": len(ep_ids) == EPISODE_SIZE,
        "reproducible": None if previous is None else previous["content_hash"] == content_hash,
    }
    validation["passed"] = all(v for v in validation.values() if isinstance(v, bool))
    with open(os.path.join(root, "request.json"), "w", encoding="utf-8") as f:
        json.dump({"id": req_id, "split_id": split_id, "scenario": scenario, "seed": seed,
                   "target_class": target_class, "content_hash": content_hash, "counts": counts},
                  f, ensure_ascii=False, indent=2)
    files["request"] = _rel(os.path.join(root, "request.json"))

    db.insert("deletion_requests", {"id": req_id, "split_id": split_id, "scenario": scenario, "seed": seed,
                                    "target_class": target_class, "counts": counts, "files": files,
                                    "content_hash": content_hash, "validation": validation,
                                    "created_at": db.now()}, replace=True)
    return db.get("deletion_requests", req_id)


def get_deletion_request(req_id):
    req = db.get("deletion_requests", req_id)
    if req is None:
        raise not_found("삭제 요청", req_id)
    return req


def deletion_rows(req):
    """[{image_id, label, role}] — role: base | episode"""
    return [{"image_id": r["image_id"], "label": int(r["label"]), "role": r["role"]}
            for r in read_csv(abs_data_path(req["files"]["forget_requests"]))]


# ---------------------------------------------------------------- 배치 일정 (명세서 8.2~8.4)
BATCH_SIZE = 50
N_CORE, N_FILL, N_EPISODE = 160, 40, 40


def build_batch_schedule(req, seed):
    """B_core 160 / B_fill 40 / E 40 배치를 만듭니다. Episode 500장은 각각 정확히 4회 등장합니다.

    같은 삭제 요청·시드면 항상 같은 배치가 나오므로 Early/Late/Reference가 동일한 배치를 공유합니다.
    """
    rows = deletion_rows(req)
    base = np.array([r["image_id"] for r in rows if r["role"] == "base"])
    episode = np.array([r["image_id"] for r in rows if r["role"] == "episode"])
    rng = np.random.default_rng(int(seed))

    def stream(ids, total):
        out = []
        while len(out) < total:
            out.extend(rng.permutation(ids).tolist())
        return out[:total]

    base_stream = stream(base, (N_CORE + N_FILL) * BATCH_SIZE)
    core = [base_stream[i * BATCH_SIZE:(i + 1) * BATCH_SIZE] for i in range(N_CORE)]
    fill = [base_stream[(N_CORE + i) * BATCH_SIZE:(N_CORE + i + 1) * BATCH_SIZE] for i in range(N_FILL)]
    ep_stream = []
    for _ in range(4):  # 이미지당 4회
        ep_stream.extend(rng.permutation(episode).tolist())
    ep = [ep_stream[i * BATCH_SIZE:(i + 1) * BATCH_SIZE] for i in range(N_EPISODE)]
    return {"seed": int(seed), "batch_size": BATCH_SIZE, "B_core": core, "B_fill": fill, "E": ep}


# 학습 순서 (명세서 8.3, 8.4). Early ↔ R_early, Late ↔ R_late
ORDERS = {
    "early": ["E", "B_core"],
    "late": ["B_core", "E"],
    "r_early": ["B_fill", "B_core"],
    "r_late": ["B_core", "B_fill"],
}
REFERENCE_OF = {"early": "r_early", "late": "r_late"}
CHECKPOINT_STEPS = [0, 40, 100, 160, 200]


def ordered_batches(schedule, run):
    """[(step(1부터), phase, [image_ids])]"""
    out, step = [], 0
    for phase in ORDERS[run]:
        for batch in schedule[phase]:
            step += 1
            out.append((step, phase, batch))
    return out


def validate_schedule(schedule, req):
    rows = deletion_rows(req)
    episode = {r["image_id"] for r in rows if r["role"] == "episode"}
    from collections import Counter
    ep_counts = Counter(i for b in schedule["E"] for i in b)
    base_used = {i for b in schedule["B_core"] + schedule["B_fill"] for i in b}
    return {
        "episode_each_4_times": set(ep_counts.values()) == {4} and set(ep_counts) == episode,
        "no_episode_in_base_batches": not (base_used & episode),
        "total_steps_200": all(len(sum((schedule[p] for p in ORDERS[r]), [])) == 200 for r in ORDERS),
        "batch_size_50": all(len(b) == BATCH_SIZE for p in ("B_core", "B_fill", "E") for b in schedule[p]),
    }
