import csv
import functools
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from flask import Flask, Blueprint, Response, render_template, request
from flask_sqlalchemy import SQLAlchemy
from flask_restx import Api, Resource, fields
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

# data_pipeline/ (A 담당 모듈)을 import 할 수 있게 경로에 추가합니다.
# data_pipeline 코드는 수정하지 않고, 이 파일이 그 코드와 산출물 형식에 맞춥니다.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "data_pipeline"))

import split_dataset  # noqa: E402  (분할 생성: python data_pipeline/split_dataset.py)
import create_episode  # noqa: E402  (삭제 요청 생성: python data_pipeline/create_episode.py)
from torchvision.datasets import CIFAR10, SVHN  # noqa: E402

# 같은 폴더(backend/)의 모델 코드. Flask 없이 동작하는 순수 계산 코드입니다 (B 담당 ml/ 로 옮길 부분).
sys.path.insert(0, str(Path(__file__).resolve().parent))
import artifact_cleanup  # noqa: E402
import cnn  # noqa: E402  (CNN 학습·예측, 명세서 6.1)
import memory_bank  # noqa: E402  (Memory Bank·k-NN·결합 예측·M1, 명세서 6.2·6.3·9장)
import history  # noqa: E402  (Step 3: Early/Late/Reference 학습, M2·M3, Gap·MIA, 명세서 8~10장)
import improve  # noqa: E402  (Step 4: 학습 설정·학습 시간 기록, Fine-tuning 개선, B0~B3 구분)
import s2_classes  # noqa: E402  (S2 대상 클래스 0~9 허용. 클래스 3 은 create_episode.py 그대로)

improve.install()  # Step 4: 구조를 바꾼 CNN(B2) 체크포인트도 cnn.load / history 가 읽을 수 있게 합니다

SCHEMA_VERSION = "1.1"

# ----------------------------------------------------------------- 데이터 파이프라인 규칙
# 아래 값들은 data_pipeline/ 코드에 고정되어 있는 규칙을 그대로 옮긴 것입니다.
DATA_DIR = Path(split_dataset.DATA_DIR)  # 프로젝트/data (파이프라인 기본 산출물 위치)
RAW_DIR = Path(
    split_dataset.RAW_DIR
)  # 프로젝트/data/raw (load_dataset.py 가 내려받는 곳)
# 파이프라인 기본 산출물(data/)과 다른 시드를 API 로 만들 때 쓰는 위치
API_RUNS_DIR = DATA_DIR / "api_runs"
# 체크포인트·Memory Bank·Unlearning 결과 위치 (git 에 올리지 않음)
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# 파이프라인에는 데이터 버전 개념이 없습니다. API 응답 형식 유지를 위해 v1 로 고정합니다.
DATASET_VERSION = "v1"
# create_episode.py / record_dataset.py 가 허용하는 시드
PIPELINE_SEEDS = (21, 42)
# create_episode.py 의 S2 는 클래스 3 에서 500장으로 고정입니다 (기본값).
# 다른 클래스는 s2_classes.py 가 같은 규칙으로 뽑습니다.
S2_TARGET_CLASS = 3
EPISODE_SIZE = 500

SPLIT_NAMES = ("train", "validation", "public_test", "holdout")
SPLIT_SIZES_PER_CLASS = {
    "train": 1000,
    "validation": 200,
    "public_test": 200,
    "holdout": 50,
}
SCENARIOS = {"S1": "Balanced Random", "S2": "Class-Concentrated"}

CIFAR10_CLASS_NAMES = [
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

DATASETS = {
    "cifar10": {
        "dataset_id": "cifar10",
        "name": "CIFAR-10",
        "modality": "image",
        "purpose": "기본 모델 및 Unlearning 검증",
        "image_shape": [32, 32, 3],
        "num_classes": 10,
        "class_names": CIFAR10_CLASS_NAMES,
        "source": "https://www.cs.toronto.edu/~kriz/cifar.html",
    },
    "svhn": {
        "dataset_id": "svhn",
        "name": "SVHN",
        "modality": "image",
        "purpose": "다른 이미지 도메인에서 결과 검증",
        "image_shape": [32, 32, 3],
        "num_classes": 10,
        # torchvision 의 0~9 라벨을 그대로 사용합니다 (파이프라인과 동일).
        "class_names": [str(i) for i in range(10)],
        "source": "http://ufldl.stanford.edu/housenumbers/",
    },
}

# 화면 템플릿은 frontend/templates/ 에 있습니다.
app = Flask(__name__, template_folder=str(PROJECT_ROOT / "frontend" / "templates"))
# 테스트할 때는 DATABASE_URL 로 다른 DB 를 쓸 수 있게 합니다.
# 예전 형식(cifar10_v1_...)의 기록과 섞이지 않도록 새 DB 파일을 씁니다.
app.config["SQLALCHEMY_DATABASE_URI"] = os.environ.get(
    "DATABASE_URL", "sqlite:///pipeline_api.db"
)
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
# 404 에 "did you mean ...?" 라는 긴 안내가 따라붙는 것을 끕니다.
app.config["ERROR_404_HELP"] = False
# 한글을 그대로 내보냅니다.
app.config["RESTX_JSON"] = {"ensure_ascii": False}
db = SQLAlchemy(app)


def utc_now():
    """[팀규칙] 실행 시각은 UTC 로 저장합니다."""
    return datetime.now(timezone.utc)


def rel_path(path):
    """프로젝트 루트 기준 상대 경로 (응답에 절대 경로를 내보내지 않습니다)."""
    return Path(os.path.relpath(path, PROJECT_ROOT)).as_posix()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(obj):
    """정렬된 JSON 으로 정규화한 객체의 SHA-256."""
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class PipelineError(Exception):
    """데이터 파이프라인을 실행하거나 산출물을 읽지 못했을 때. status 는 HTTP 코드."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


# ----------------------------------------------------------------- 원본 데이터 (data/raw)
@functools.lru_cache(maxsize=None)
def load_source(dataset_id, source_split):
    """load_dataset.py 가 data/raw 에 받아 둔 공식 원본을 불러옵니다 (다운로드하지 않음)."""
    try:
        if dataset_id == "cifar10":
            return CIFAR10(
                root=str(RAW_DIR), train=(source_split == "train"), download=False
            )
        return SVHN(root=str(RAW_DIR), split=source_split, download=False)
    except RuntimeError as e:  # torchvision: Dataset not found or corrupted
        raise PipelineError(
            503,
            "data/raw 에 원본이 없습니다. 먼저 python data_pipeline/load_dataset.py 를 실행하십시오",
        ) from e


def source_labels(dataset_id, source_split):
    ds = load_source(dataset_id, source_split)
    # CIFAR-10 과 SVHN 은 라벨 속성 이름이 다릅니다 (split_dataset.py 와 동일).
    return ds.targets if dataset_id == "cifar10" else ds.labels


def summarize_dataset(dataset_id):
    info = DATASETS[dataset_id]
    result = {}
    for source_split in ("train", "test"):
        labels = source_labels(dataset_id, source_split)
        counts = Counter(int(label) for label in labels)
        result[source_split] = {
            "count": len(labels),
            "class_counts": [
                {
                    "class_id": c,
                    "class_name": info["class_names"][c],
                    "count": counts[c],
                }
                for c in range(info["num_classes"])
            ],
        }
    return {
        "dataset_id": dataset_id,
        "dataset_version": DATASET_VERSION,
        "name": info["name"],
        "modality": info["modality"],
        "num_classes": info["num_classes"],
        "class_names": info["class_names"],
        "total": result["train"]["count"] + result["test"]["count"],
        **result,
    }


def parse_sample_id(sample_id):
    """파이프라인 형식 'cifar10_train_000123' → (dataset_id, source_split, source_index)."""
    parts = sample_id.split("_")
    if len(parts) != 3:
        return None
    dataset_id, source_split, index = parts
    if (
        dataset_id not in DATASETS
        or source_split not in ("train", "test")
        or len(index) != 6
        or not index.isdigit()
    ):
        return None
    return dataset_id, source_split, int(index)


def sample_image_png(dataset_id, source_split, source_index):
    ds = load_source(dataset_id, source_split)
    if not 0 <= source_index < len(ds):
        return None
    image, _ = ds[
        source_index
    ]  # PIL 이미지 (split_dataset.py 의 Holdout 저장과 같은 방식)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


# ----------------------------------------------------------------- 파이프라인 산출물
@functools.lru_cache(maxsize=64)
def _read_csv(path, mtime_ns, size):
    with open(path, "r", newline="", encoding="utf-8") as f:
        return tuple(csv.DictReader(f))


def read_csv(path):
    """CSV 를 읽습니다. 파일이 바뀌지 않았으면 이전에 읽은 결과를 재사용합니다 (수정 금지)."""
    path = Path(path)
    if not path.is_file():
        raise PipelineError(500, f"파이프라인 산출물이 없습니다: {rel_path(path)}")
    st = path.stat()
    return _read_csv(str(path), st.st_mtime_ns, st.st_size)


def manifest_seed(data_dir):
    """data_dir 의 split_manifest.csv 에 기록된 시드. 파일이 없으면 None."""
    path = Path(data_dir) / "manifests" / "split_manifest.csv"
    if not path.is_file():
        return None
    rows = read_csv(path)
    return int(rows[0]["seed"]) if rows else None


def run_data_dir(seed):
    """시드의 산출물 위치. 파이프라인으로 만든 data/ 의 시드와 같으면 data/ 를 그대로 씁니다."""
    if manifest_seed(DATA_DIR) == seed:
        return DATA_DIR
    return API_RUNS_DIR / f"seed{seed}"


_pipeline_lock = threading.Lock()


def run_pipeline(data_dir, seed):
    """split_dataset.py → create_episode.py 를 data_dir 에 출력하도록 실행합니다.

    verify_reproducibility.py 와 같은 방법으로 모듈의 경로·시드 변수만 바꾸고 main() 을 부릅니다.
    """
    saved_split = (split_dataset.DATA_DIR, split_dataset.RAW_DIR, split_dataset.SEED)
    saved_episode = (
        create_episode.DATA_DIR,
        create_episode.TRAIN_PATH,
        create_episode.MANIFEST_PATH,
        create_episode.OUTPUT_PATH,
    )
    try:
        split_dataset.DATA_DIR = data_dir
        split_dataset.RAW_DIR = RAW_DIR
        split_dataset.SEED = seed
        split_dataset.main()

        create_episode.DATA_DIR = data_dir
        create_episode.TRAIN_PATH = data_dir / "labeled" / "train_labels.csv"
        create_episode.MANIFEST_PATH = data_dir / "manifests" / "split_manifest.csv"
        create_episode.OUTPUT_PATH = data_dir / "forget_requests.csv"
        create_episode.main()
    finally:
        split_dataset.DATA_DIR, split_dataset.RAW_DIR, split_dataset.SEED = saved_split
        (
            create_episode.DATA_DIR,
            create_episode.TRAIN_PATH,
            create_episode.MANIFEST_PATH,
            create_episode.OUTPUT_PATH,
        ) = saved_episode


def ensure_dataset_manifest(data_dir):
    """data_dir/manifests/dataset_manifest.json 이 없으면 record_dataset.py 로 만듭니다 (명세서 3.2, 16장).

    run_pipeline 과 같은 방법으로 record_dataset 모듈의 경로 변수만 바꿔 main() 을 부릅니다.
    원본·분할·정답·삭제 요청·Holdout 이미지·코드 파일의 SHA-256 과 시드·패키지 버전이 기록됩니다.
    """
    data_dir = Path(data_dir)
    out = data_dir / "manifests" / "dataset_manifest.json"
    if out.is_file():
        return out
    import record_dataset  # data_pipeline/record_dataset.py

    with _pipeline_lock:
        if out.is_file():
            return out
        saved = (
            record_dataset.DATA_DIR,
            record_dataset.RAW_DIR,
            record_dataset.OUTPUT_PATH,
        )
        try:
            (
                record_dataset.DATA_DIR,
                record_dataset.RAW_DIR,
                record_dataset.OUTPUT_PATH,
            ) = (data_dir, RAW_DIR, out)
            record_dataset.main()
        except (ValueError, OSError) as e:
            raise PipelineError(500, f"dataset_manifest.json 생성 실패: {e}") from e
        finally:
            (
                record_dataset.DATA_DIR,
                record_dataset.RAW_DIR,
                record_dataset.OUTPUT_PATH,
            ) = saved
    return out


def _move_dir(src, dst):
    """임시 폴더를 최종 위치로 옮깁니다.

    Windows 에서는 방금 쓴 파일(Holdout PNG 1,000장)을 백신·색인 프로그램이 잠깐 잡고 있어 rename 이
    '액세스 거부'로 실패할 수 있으므로 몇 번 다시 시도하고, 그래도 안 되면 복사합니다.
    """
    for attempt in range(5):
        try:
            Path(src).rename(dst)
            return
        except PermissionError:
            time.sleep(1 + attempt)
    shutil.copytree(src, dst)


def ensure_run(seed):
    """시드의 분할·삭제 요청 산출물과 dataset_manifest.json 이 있게 하고, 그 위치를 돌려줍니다."""
    data_dir = _ensure_run_files(seed)
    ensure_dataset_manifest(data_dir)
    return data_dir


def _ensure_run_files(seed):
    """시드의 분할·삭제 요청 산출물이 있게 하고, 그 위치를 돌려줍니다."""
    if seed not in PIPELINE_SEEDS:
        raise PipelineError(
            400,
            f"데이터 파이프라인은 시드 {PIPELINE_SEEDS[0]} 또는 {PIPELINE_SEEDS[1]} 만 지원합니다",
        )
    data_dir = run_data_dir(seed)
    if data_dir == DATA_DIR:
        # 파이프라인 기본 산출물은 API 가 덮어쓰거나 추가하지 않습니다.
        if not (DATA_DIR / "forget_requests.csv").is_file():
            raise PipelineError(
                409,
                "data/forget_requests.csv 가 없습니다. 먼저 python data_pipeline/create_episode.py 를 실행하십시오",
            )
        return data_dir

    with _pipeline_lock:
        if (data_dir / "forget_requests.csv").is_file():
            return data_dir
        # 파이프라인 스크립트는 기존 파일을 덮어쓰지 않으므로, 임시 폴더에 만든 뒤 옮깁니다.
        API_RUNS_DIR.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=f".seed{seed}_", dir=API_RUNS_DIR))
        try:
            run_pipeline(tmp, seed)
            if data_dir.exists():  # 중간에 실패했던 흔적
                shutil.rmtree(data_dir)
            _move_dir(tmp, data_dir)
        except RuntimeError as e:  # torchvision: 원본 없음
            raise PipelineError(
                503,
                "data/raw 에 원본이 없습니다. 먼저 python data_pipeline/load_dataset.py 를 실행하십시오",
            ) from e
        except (ValueError, OSError) as e:
            raise PipelineError(500, f"데이터 파이프라인 실행 실패: {e}") from e
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return data_dir


def label_rows(data_dir, dataset_id):
    """정답 파일들에서 이 데이터셋의 {sample_id: label}."""
    data_dir = Path(data_dir)
    labels = {}
    for split in ("train", "validation", "public_test"):
        for row in read_csv(data_dir / "labeled" / f"{split}_labels.csv"):
            if row["dataset"] == dataset_id:
                labels[row["sample_id"]] = int(row["label"])
    # holdout_labels.csv 에는 dataset 열이 없으므로 sample_id 앞부분으로 고릅니다.
    for row in read_csv(data_dir / "holdout" / "holdout_labels.csv"):
        if row["sample_id"].startswith(f"{dataset_id}_"):
            labels[row["sample_id"]] = int(row["label"])
    return labels


def summarize_split(data_dir, dataset_id, seed):
    """파이프라인 산출물에서 데이터셋 하나의 분할 요약을 만듭니다 (DB 에 저장할 값)."""
    num_classes = DATASETS[dataset_id]["num_classes"]
    manifest_path = Path(data_dir) / "manifests" / "split_manifest.csv"
    rows = [r for r in read_csv(manifest_path) if r["dataset"] == dataset_id]
    labels = label_rows(data_dir, dataset_id)

    split_summaries = []
    sizes_ok = True
    for split in SPLIT_NAMES:
        selected = [r for r in rows if r["split"] == split]
        counts = Counter(labels[r["sample_id"]] for r in selected)
        class_counts = [counts[c] for c in range(num_classes)]
        sizes_ok &= class_counts == [SPLIT_SIZES_PER_CLASS[split]] * num_classes
        split_summaries.append(
            {
                "split": split,
                "source_split": selected[0]["source_split"] if selected else None,
                "count": len(selected),
                "class_counts": class_counts,
            }
        )

    ids = [r["sample_id"] for r in rows]
    assignments = sorted((r["sample_id"], r["split"]) for r in rows)
    config = {
        "dataset_id": dataset_id,
        "seed": seed,
        "sizes_per_class": SPLIT_SIZES_PER_CLASS,
    }
    split_hash = sha256_json({"config": config, "assignments": assignments})
    return {
        "split_id": f"split_{split_hash[:16]}",
        "dataset_id": dataset_id,
        "dataset_version": DATASET_VERSION,
        "seed": seed,
        "data_dir": rel_path(data_dir),
        "split_hash": split_hash,
        "manifest_sha256": sha256_file(manifest_path),
        "splits": split_summaries,
        "checks": {
            "duplicate_ids": len(ids) - len(set(ids)),
            "sizes_ok": bool(sizes_ok),
        },
    }


def train_rows(data_dir, dataset_id):
    """train_labels.csv 중 이 데이터셋의 행 (create_episode.py 가 쓰는 형태 그대로)."""
    return [
        r
        for r in read_csv(Path(data_dir) / "labeled" / "train_labels.csv")
        if r["dataset"] == dataset_id
    ]


def episode_ids(data_dir, request_id):
    """forget_requests.csv 에서 요청 하나의 Episode sample_id 목록."""
    if s2_classes.is_extra_id(request_id):  # 클래스 3 이 아닌 S2
        return s2_classes.episode_ids(request_id)
    return sorted(
        r["sample_id"]
        for r in read_csv(Path(data_dir) / "forget_requests.csv")
        if r["request_id"] == request_id
    )


def summarize_deletion(
    data_dir, dataset_id, seed, scenario, split_id, target_class=S2_TARGET_CLASS
):
    """forget_requests.csv 의 요청 하나를 Base/Episode 요약으로 만듭니다 (DB 에 저장할 값)."""
    num_classes = DATASETS[dataset_id]["num_classes"]
    # create_episode.py 의 요청 ID 규칙: {dataset}_seed{seed}_{scenario}
    request_id = s2_classes.request_id(dataset_id, seed, scenario, target_class)
    extra = s2_classes.is_extra(scenario, target_class)
    train = train_rows(data_dir, dataset_id)
    if extra:
        s2_classes.ensure_episode(train, dataset_id, seed, target_class)
    source_csv = (
        s2_classes.csv_path(request_id)
        if extra
        else Path(data_dir) / "forget_requests.csv"
    )
    train_ids = {r["sample_id"] for r in train}
    episode = episode_ids(data_dir, request_id)
    if not episode:
        raise PipelineError(500, f"forget_requests.csv 에 {request_id} 요청이 없습니다")
    episode_set = set(episode)
    base_set = train_ids - episode_set

    label_of = {r["sample_id"]: int(r["label"]) for r in train}
    base_counts = Counter(label_of[s] for s in base_set)
    episode_counts = Counter(label_of[s] for s in episode_set if s in label_of)

    # create_episode.py 의 선택 함수로 같은 결과가 다시 나오는지도 확인합니다.
    if extra:
        reproduced = s2_classes.select_episode(train, seed, target_class) == episode_set
    else:
        reproduced = create_episode.select_episode(train, scenario, seed) == episode_set

    config = {
        "dataset_id": dataset_id,
        "split_id": split_id,
        "scenario": scenario,
        "seed": seed,
        "target_class": target_class if scenario == "S2" else None,
    }
    request_hash = sha256_json({"config": config, "episode_ids": episode})
    return {
        "deletion_request_id": request_id,
        "split_id": split_id,
        "scenario": scenario,
        "seed": seed,
        "target_class": config["target_class"],
        "request_hash": request_hash,
        "forget_requests_sha256": sha256_file(source_csv),
        "base_count": len(base_set),
        "episode_count": len(episode_set),
        "base_class_counts": [base_counts[c] for c in range(num_classes)],
        "episode_class_counts": [episode_counts[c] for c in range(num_classes)],
        "checks": {
            "overlap_ids": len(base_set & episode_set),
            "union_equals_train": (base_set | episode_set) == train_ids,
            "episode_count_ok": len(episode) == EPISODE_SIZE
            and len(episode_set) == EPISODE_SIZE,
            "reproduced": reproduced,
        },
    }


# ----------------------------------------------------------------- 학습용 데이터 (Step 2)
def split_samples(data_dir, dataset_id, split):
    """labeled/{split}_labels.csv 에서 이 데이터셋의 (sample_id 목록, 라벨 배열)."""
    rows = [
        r
        for r in read_csv(Path(data_dir) / "labeled" / f"{split}_labels.csv")
        if r["dataset"] == dataset_id
    ]
    return [r["sample_id"] for r in rows], np.array(
        [int(r["label"]) for r in rows], dtype=np.int64
    )


def load_images(sample_ids):
    """sample_id 목록 → (N, 32, 32, 3) uint8 이미지 배열 (data/raw 원본에서 읽습니다)."""
    images = []
    for sample_id in sample_ids:
        dataset_id, source_split, index = parse_sample_id(sample_id)
        image = load_source(dataset_id, source_split).data[index]
        if (
            image.shape[0] == 3
        ):  # SVHN 은 (3, 32, 32) 로 저장되어 있어 (32, 32, 3) 으로 바꿉니다
            image = image.transpose(1, 2, 0)
        images.append(image)
    return np.stack(images)


def known_labels(data_dir, dataset_id):
    """예측 화면에 보여 줄 정답. Holdout 정답은 읽지 않습니다 (명세서 3.3 정답 가림)."""
    labels = {}
    for split in ("train", "validation", "public_test"):
        ids, values = split_samples(data_dir, dataset_id, split)
        labels.update(zip(ids, values.tolist()))
    return labels


# ----------------------------------------------------------------- DB
class Split(db.Model):
    """데이터셋 하나의 분할 요약. sample_id 목록은 파이프라인 산출물(data_dir)에 있습니다."""

    split_id = db.Column(db.String(40), primary_key=True)  # split_ + 해시 앞 16자
    dataset_id = db.Column(db.String(20), nullable=False)
    dataset_version = db.Column(db.String(20), nullable=False)
    seed = db.Column(db.Integer, nullable=False)
    data_dir = db.Column(db.String(200), nullable=False)  # 프로젝트 기준 산출물 폴더
    split_hash = db.Column(db.String(64), nullable=False)
    manifest_sha256 = db.Column(db.String(64), nullable=False)
    splits = db.Column(db.JSON, nullable=False)
    checks = db.Column(db.JSON, nullable=False)
    created_at = db.Column(db.DateTime(timezone=True), default=utc_now)


class DeletionRequest(db.Model):
    """삭제 요청 하나. Episode sample_id 목록은 forget_requests.csv 에 있습니다."""

    deletion_request_id = db.Column(
        db.String(40), primary_key=True
    )  # 예: cifar10_seed21_S1
    split_id = db.Column(db.String(40), db.ForeignKey("split.split_id"), nullable=False)
    scenario = db.Column(db.String(2), nullable=False)
    seed = db.Column(db.Integer, nullable=False)
    target_class = db.Column(db.Integer)  # S2 일 때만 (기본 3, 0~9 가능)
    request_hash = db.Column(db.String(64), nullable=False)
    forget_requests_sha256 = db.Column(db.String(64), nullable=False)
    base_count = db.Column(db.Integer, nullable=False)
    episode_count = db.Column(db.Integer, nullable=False)
    base_class_counts = db.Column(db.JSON, nullable=False)
    episode_class_counts = db.Column(db.JSON, nullable=False)
    checks = db.Column(db.JSON, nullable=False)
    created_at = db.Column(db.DateTime(timezone=True), default=utc_now)


class TrainedModel(db.Model):
    """학습 요청 하나 (M0). 진행 상태와 결과는 같은 job_id 의 Job 에 있습니다."""

    model_id = db.Column(db.String(40), primary_key=True)  # model_ + UUID
    job_id = db.Column(db.String(40), nullable=False, unique=True)  # job_ + UUID
    split_id = db.Column(db.String(40), db.ForeignKey("split.split_id"), nullable=False)
    # 주면 Base 9,500장으로 학습하고 Memory Bank 를 만듭니다. 없으면 Train 10,000장 전체로 학습합니다.
    deletion_request_id = db.Column(
        db.String(40), db.ForeignKey("deletion_request.deletion_request_id")
    )
    config = db.Column(db.JSON, nullable=False)  # epochs, batch_size, lr, seed
    created_at = db.Column(db.DateTime(timezone=True), default=utc_now)


class Experiment(db.Model):
    """실험 실행 요청 하나. 지금은 설정만 저장합니다 (실행은 다음 단계)."""

    experiment_id = db.Column(db.String(40), primary_key=True)  # exp_ + UUID
    job_id = db.Column(db.String(40), nullable=False, unique=True)
    split_id = db.Column(db.String(40), db.ForeignKey("split.split_id"), nullable=False)
    deletion_request_id = db.Column(
        db.String(40), db.ForeignKey("deletion_request.deletion_request_id")
    )
    run_mode = db.Column(db.String(10), nullable=False)  # mock / research
    config = db.Column(db.JSON, nullable=False)
    created_at = db.Column(db.DateTime(timezone=True), default=utc_now)


class UnlearningRun(db.Model):
    """Unlearning 실행 하나 (지금은 M1 만). 결과는 같은 job_id 의 Job 에 있습니다."""

    unlearning_id = db.Column(db.String(40), primary_key=True)  # unl_ + UUID
    job_id = db.Column(db.String(40), nullable=False, unique=True)
    model_id = db.Column(
        db.String(40), db.ForeignKey("trained_model.model_id"), nullable=False
    )
    method = db.Column(db.String(4), nullable=False)  # M1
    created_at = db.Column(db.DateTime(timezone=True), default=utc_now)


class ExperimentRun(db.Model):
    """(Step 3) 끝난 실험의 Early/Late 모델에 M1~M3 를 다시 실행한 것. 결과는 artifacts/unlearning/<run_id>/"""

    run_id = db.Column(db.String(40), primary_key=True)  # unl_ + UUID
    job_id = db.Column(db.String(40), nullable=False, unique=True)
    experiment_id = db.Column(
        db.String(40), db.ForeignKey("experiment.experiment_id"), nullable=False
    )
    history = db.Column(db.String(10), nullable=False)  # early / late
    method = db.Column(db.String(4), nullable=False)  # M1 / M2 / M3
    config = db.Column(db.JSON, nullable=False)
    created_at = db.Column(db.DateTime(timezone=True), default=utc_now)


class Job(db.Model):
    """오래 걸리는 작업 하나 (학습, 실험, Unlearning). 진행 상태를 여기서 봅니다."""

    job_id = db.Column(db.String(40), primary_key=True)  # job_ + UUID
    operation = db.Column(
        db.String(20), nullable=False
    )  # train_base / train_full / experiment / unlearning
    target_id = db.Column(
        db.String(40), nullable=False
    )  # model_... / exp_... / unl_...
    status = db.Column(
        db.String(10), nullable=False, default="queued"
    )  # queued/running/succeeded/failed
    progress = db.Column(db.JSON)  # {"stage", "percent", "message"}
    result = db.Column(db.JSON)
    error = db.Column(db.JSON)
    created_at = db.Column(db.DateTime(timezone=True), default=utc_now)
    updated_at = db.Column(db.DateTime(timezone=True), default=utc_now)


with app.app_context():
    db.create_all()
    # 서버가 꺼질 때 실행 중이던 학습·Unlearning 은 이어서 할 수 없으므로 실패로 표시합니다.
    for stale in Job.query.filter(Job.status.in_(["queued", "running"])):
        stale.status = "failed"
        stale.error = {
            "code": "server_restarted",
            "message": "서버가 다시 시작되어 작업이 중단되었습니다",
        }
    db.session.commit()


# ----------------------------------------------------------------- 화면
@app.route("/")
def index():
    """Step 1 화면 (데이터 및 삭제 요청). 화면 안의 자바스크립트가 아래 /api 를 부릅니다."""
    return render_template("index.html")


@app.route("/experiments")
def experiments_page():
    """Step 3 화면 (학습 이력과 Unlearning 결과 비교). /api/experiments 를 부릅니다."""
    return render_template("experiments.html")


@app.route("/compare")
def compare_page():
    """결과 비교 화면 (여러 실험을 한 표·그래프로 비교). /api/improvements/compare 를 부릅니다."""
    return render_template("compare.html")


# ----------------------------------------------------------------- API
api_bp = Blueprint("api", __name__, url_prefix="/api")

api = Api(
    api_bp,
    version=SCHEMA_VERSION,
    title="Unlearning API",
    description="Step 1: 데이터셋·분할·삭제 요청 (data_pipeline 산출물 기반) / "
    "Step 2: M0 학습·Memory Bank·M1·예측",
    doc="/docs",  # 문서는 /api/docs 에 열립니다
)


def abort_pipeline(namespace, error):
    namespace.abort(error.status, str(error))


# ===================================================================== datasets
ns = api.namespace("datasets", description="데이터셋 목록과 클래스별 개수")

dataset_model = api.model(
    "Dataset",
    {
        "dataset_id": fields.String(
            description="데이터셋 id. 주소에 씁니다", example="cifar10"
        ),
        "name": fields.String(description="데이터셋 이름", example="CIFAR-10"),
        "modality": fields.String(description="image / text", example="image"),
        "purpose": fields.String(
            description="사용 목적", example="기본 모델 및 Unlearning 검증"
        ),
        "image_shape": fields.List(
            fields.Integer,
            description="이미지 모양 (높이, 너비, 채널)",
            example=[32, 32, 3],
        ),
        "num_classes": fields.Integer(description="클래스 수", example=10),
        "class_names": fields.List(
            fields.String,
            description="클래스 이름 (순서 = 라벨)",
            example=["airplane", "automobile"],
        ),
        "source": fields.String(description="데이터 출처"),
    },
)
class_count_model = api.model(
    "ClassCount",
    {
        "class_id": fields.Integer(description="클래스 번호", example=0),
        "class_name": fields.String(description="클래스 이름", example="airplane"),
        "count": fields.Integer(description="이미지 수", example=5000),
    },
)
source_split_model = api.model(
    "SourceSplit",
    {
        "count": fields.Integer(description="이미지 수", example=50000),
        "class_counts": fields.List(
            fields.Nested(class_count_model), description="클래스별 이미지 수"
        ),
    },
)
summary_model = api.model(
    "DatasetSummary",
    {
        "schema_version": fields.String(example=SCHEMA_VERSION),
        "dataset_id": fields.String(description="데이터셋 id", example="cifar10"),
        "dataset_version": fields.String(
            description="데이터 버전 (v1 고정)", example="v1"
        ),
        "name": fields.String(description="데이터셋 이름", example="CIFAR-10"),
        "modality": fields.String(example="image"),
        "num_classes": fields.Integer(description="클래스 수", example=10),
        "class_names": fields.List(fields.String, description="클래스 이름"),
        "total": fields.Integer(description="train + test 이미지 수", example=60000),
        "train": fields.Nested(source_split_model, description="공식 학습 데이터"),
        "test": fields.Nested(source_split_model, description="공식 테스트 데이터"),
    },
)


@ns.route("/")
class DatasetList(Resource):
    @ns.doc("목록 보기")
    @ns.marshal_list_with(dataset_model)
    def get(self):
        """사용할 수 있는 데이터셋을 전부 돌려준다"""
        return list(DATASETS.values())


@ns.route("/<string:dataset_id>/summary")
@ns.param("dataset_id", "데이터셋 id (cifar10 또는 svhn)")
@ns.response(404, "그 id 의 데이터셋이 없습니다")
@ns.response(503, "data/raw 에 원본이 없습니다 (load_dataset.py 를 먼저 실행)")
class DatasetSummary(Resource):
    @ns.doc("요약 보기")
    @ns.marshal_with(summary_model)
    def get(self, dataset_id):
        """data/raw 의 공식 train/test 이미지 수와 클래스별 개수를 돌려준다"""
        if dataset_id not in DATASETS:
            ns.abort(404, f"{dataset_id} 데이터셋이 없습니다")
        try:
            return {"schema_version": SCHEMA_VERSION, **summarize_dataset(dataset_id)}
        except PipelineError as e:
            abort_pipeline(ns, e)


# ================================================================= splits
ns_splits = api.namespace(
    "splits", description="Train/Validation/Public Test/Holdout 분할"
)

split_input = api.model(
    "SplitInput",
    {
        "dataset_id": fields.String(
            required=True,
            enum=list(DATASETS),
            description="데이터셋 id",
            example="cifar10",
        ),
        "dataset_version": fields.String(
            enum=[DATASET_VERSION],
            description="데이터 버전. 파이프라인에는 버전이 없어 v1 만 받습니다",
            example=DATASET_VERSION,
        ),
        "seed": fields.Integer(
            enum=list(PIPELINE_SEEDS),
            description="분할 시드 (파이프라인 규칙상 21 또는 42)",
            example=21,
        ),
    },
)
split_summary_model = api.model(
    "SplitSummary",
    {
        "split": fields.String(description="분할 이름", example="train"),
        "source_split": fields.String(
            description="어느 공식 데이터에서 뽑았나", example="train"
        ),
        "count": fields.Integer(description="이미지 수", example=10000),
        "class_counts": fields.List(
            fields.Integer, description="클래스 0~9 의 이미지 수", example=[1000] * 10
        ),
    },
)
split_checks_model = api.model(
    "SplitChecks",
    {
        "duplicate_ids": fields.Integer(
            description="분할 간 중복 sample_id 수. 0 이어야 합니다", example=0
        ),
        "sizes_ok": fields.Boolean(
            description="분할별·클래스별 개수가 규격과 같은가", example=True
        ),
    },
)
split_model = api.model(
    "Split",
    {
        "schema_version": fields.String(example=SCHEMA_VERSION),
        "split_id": fields.String(
            readonly=True,
            description="분할 ID (split_ + 해시 앞 16자)",
            example="split_20835ba5092846d1",
        ),
        "nickname": fields.String(readonly=True, description="저장소에 지정한 분할 닉네임. 없으면 null"),
        "dataset_id": fields.String(description="데이터셋 id", example="cifar10"),
        "dataset_version": fields.String(description="데이터 버전", example="v1"),
        "seed": fields.Integer(description="분할 시드", example=21),
        "sizes_per_class": fields.Raw(
            description="클래스당 이미지 수", example=SPLIT_SIZES_PER_CLASS
        ),
        "splits": fields.List(
            fields.Nested(split_summary_model), description="분할별 개수"
        ),
        "checks": fields.Nested(
            split_checks_model, description="필수 프로토콜 확인 결과"
        ),
        "files": fields.Raw(description="저장된 파일 위치 (data_pipeline 산출물)"),
        "split_hash": fields.String(description="설정 + sample_id 목록의 전체 SHA-256"),
        "manifest_sha256": fields.String(
            description="split_manifest.csv (CIFAR-10·SVHN 공통 파일)의 해시. 같은 시드면 같아야 합니다"
        ),
        "created_at": fields.DateTime(description="만든 시각 (UTC)"),
    },
)


def split_view(split):
    """DB 의 Split 한 줄을 내보낼 모양으로 바꿉니다."""
    root = split.data_dir
    nickname = db.session.get(LibrarySplitNickname, split.split_id)
    return {
        "schema_version": SCHEMA_VERSION,
        "split_id": split.split_id,
        "nickname": nickname.nickname if nickname else None,
        "dataset_id": split.dataset_id,
        "dataset_version": split.dataset_version,
        "seed": split.seed,
        "sizes_per_class": SPLIT_SIZES_PER_CLASS,
        "splits": split.splits,
        "checks": split.checks,
        "files": {
            "split_manifest": f"{root}/manifests/split_manifest.csv",
            "labeled": [
                f"{root}/labeled/{n}_labels.csv"
                for n in ("train", "validation", "public_test")
            ],
            "holdout_inputs": f"{root}/holdout/holdout_inputs.csv",
            "holdout_labels": f"{root}/holdout/holdout_labels.csv",
            "forget_requests": f"{root}/forget_requests.csv",
        },
        "split_hash": split.split_hash,
        "manifest_sha256": split.manifest_sha256,
        "created_at": split.created_at,
    }


@ns_splits.route("/generate")
class SplitGenerate(Resource):
    @ns_splits.doc("분할 만들기")
    @ns_splits.expect(split_input, validate=True)
    @ns_splits.response(
        200, "같은 데이터셋·시드의 분할이 이미 있어 그것을 돌려줍니다", split_model
    )
    @ns_splits.response(
        503, "data/raw 에 원본이 없습니다 (load_dataset.py 를 먼저 실행)"
    )
    @ns_splits.marshal_with(split_model, code=201)
    def post(self):
        """split_dataset.py · create_episode.py 로 분할(과 삭제 요청)을 만든다

        시드가 data/ 의 파이프라인 산출물과 같으면 그 파일을 그대로 쓰고,
        다르면 data/api_runs/seed{seed}/ 에 같은 형식으로 만듭니다.
        """
        dataset_id = api.payload["dataset_id"]
        seed = api.payload.get("seed", PIPELINE_SEEDS[0])

        # 같은 데이터셋 + 시드는 한 번만 만듭니다.
        old = Split.query.filter_by(dataset_id=dataset_id, seed=seed).first()
        if old is not None:
            return split_view(old), 200
        db.session.rollback()

        try:
            data_dir = ensure_run(seed)
            result = summarize_split(data_dir, dataset_id, seed)
        except PipelineError as e:
            abort_pipeline(ns_splits, e)
        lock_job_records()
        old = Split.query.filter_by(dataset_id=dataset_id, seed=seed).first()
        if old is not None:
            return split_view(old), 200
        split = Split(**result)
        db.session.add(split)
        db.session.commit()
        return split_view(split), 201, {"Location": f"/api/splits/{split.split_id}"}


@ns_splits.route("/<string:split_id>")
@ns_splits.param("split_id", "분할 ID. 예: split_20835ba5092846d1")
@ns_splits.response(404, "그 ID 의 분할이 없습니다")
class SplitItem(Resource):
    @ns_splits.doc("분할 보기")
    @ns_splits.marshal_with(split_model)
    def get(self, split_id):
        """분할 하나를 돌려준다"""
        return split_view(get_split_or_abort(split_id))

    @ns_splits.doc("분할 기록 삭제")
    @ns_splits.response(409, "삭제 요청이나 모델 또는 실험이 이 분할을 참조합니다")
    def delete(self, split_id):
        lock_job_records()
        split = get_split_or_abort(split_id)
        return delete_data_record(ns_splits, split, split_id=split_id)


def get_split_or_abort(split_id):
    split = db.session.get(Split, split_id)
    if split is None:
        ns_splits.abort(404, f"{split_id} 분할이 없습니다")
    return split


# =================================================================== Deletions
ns_deletions = api.namespace(
    "deletion-requests", description="Base/Episode 삭제 요청 (S1/S2)"
)

deletion_input = api.model(
    "DeletionRequestInput",
    {
        "split_id": fields.String(
            required=True,
            description="POST /api/splits/generate 로 만든 분할 ID",
            example="split_20835ba5092846d1",
        ),
        "scenario": fields.String(
            required=True,
            enum=list(SCENARIOS),
            description="S1: 클래스마다 50장 · S2: 대상 클래스(기본 3)에서 500장",
            example="S1",
        ),
        "seed": fields.Integer(
            description="삭제 시드. create_episode.py 는 분할 시드를 그대로 쓰므로 분할 시드와 같아야 합니다",
            example=21,
        ),
        "target_class": fields.Integer(
            min=0,
            max=9,
            description=f"S2 의 대상 클래스 0~9 (기본 {S2_TARGET_CLASS}). "
            f"{S2_TARGET_CLASS} 이 아니면 요청 ID 뒤에 _c{{클래스}} 가 붙습니다",
            example=S2_TARGET_CLASS,
        ),
    },
)
deletion_checks_model = api.model(
    "DeletionChecks",
    {
        "overlap_ids": fields.Integer(
            description="Base 와 Episode 사이 중복 ID 수. 0 이어야 합니다", example=0
        ),
        "union_equals_train": fields.Boolean(
            description="Base + Episode 가 Train 과 정확히 같은가", example=True
        ),
        "episode_count_ok": fields.Boolean(
            description="Episode 가 500장인가", example=True
        ),
        "reproduced": fields.Boolean(
            description="create_episode.select_episode 로 다시 뽑아도 같은가",
            example=True,
        ),
    },
)
episode_sample_model = api.model(
    "EpisodeSample",
    {
        "sample_id": fields.String(
            description="샘플 ID", example="cifar10_train_000123"
        ),
        "label": fields.Integer(description="정답 라벨", example=3),
    },
)
deletion_model = api.model(
    "DeletionRequest",
    {
        "schema_version": fields.String(example=SCHEMA_VERSION),
        "deletion_request_id": fields.String(
            readonly=True,
            description="삭제 요청 ID (forget_requests.csv 의 request_id)",
            example="cifar10_seed21_S1",
        ),
        "split_id": fields.String(
            description="분할 ID", example="split_20835ba5092846d1"
        ),
        "dataset_id": fields.String(description="데이터셋 id", example="cifar10"),
        "dataset_version": fields.String(description="데이터 버전", example="v1"),
        "scenario": fields.String(description="시나리오", example="S1"),
        "scenario_name": fields.String(
            description="시나리오 이름", example="Balanced Random"
        ),
        "seed": fields.Integer(description="시드", example=21),
        "target_class": fields.Integer(description="S2 의 대상 클래스. S1 이면 null"),
        "base_count": fields.Integer(description="Base 이미지 수", example=9500),
        "episode_count": fields.Integer(description="Episode 이미지 수", example=500),
        "base_class_counts": fields.List(
            fields.Integer, description="Base 의 클래스 0~9 개수"
        ),
        "episode_class_counts": fields.List(
            fields.Integer, description="Episode 의 클래스 0~9 개수"
        ),
        "checks": fields.Nested(
            deletion_checks_model, description="필수 데이터 검증 결과"
        ),
        "files": fields.Raw(description="저장된 파일 위치 (data_pipeline 산출물)"),
        "request_hash": fields.String(
            description="설정 + Episode sample_id 목록의 전체 SHA-256"
        ),
        "forget_requests_sha256": fields.String(
            description="forget_requests.csv 의 해시"
        ),
        "created_at": fields.DateTime(description="만든 시각 (UTC)"),
    },
)
deletion_detail_model = api.inherit(
    "DeletionRequestDetail",
    deletion_model,
    {
        "episode_samples": fields.List(
            fields.Nested(episode_sample_model), description="삭제 대상 샘플 500개"
        ),
    },
)


def deletion_view(req):
    """DB 의 삭제 요청 한 줄을 deletion_model 모양으로 바꿉니다."""
    split = db.session.get(Split, req.split_id)
    return {
        "schema_version": SCHEMA_VERSION,
        "deletion_request_id": req.deletion_request_id,
        "split_id": req.split_id,
        "dataset_id": split.dataset_id,
        "dataset_version": split.dataset_version,
        "scenario": req.scenario,
        "scenario_name": SCENARIOS[req.scenario],
        "seed": req.seed,
        "target_class": req.target_class,
        "base_count": req.base_count,
        "episode_count": req.episode_count,
        "base_class_counts": req.base_class_counts,
        "episode_class_counts": req.episode_class_counts,
        "checks": req.checks,
        "files": {
            "forget_requests": (
                rel_path(s2_classes.csv_path(req.deletion_request_id))
                if s2_classes.is_extra_id(req.deletion_request_id)
                else f"{split.data_dir}/forget_requests.csv"
            ),
            "train_labels": f"{split.data_dir}/labeled/train_labels.csv",
        },
        "request_hash": req.request_hash,
        "forget_requests_sha256": req.forget_requests_sha256,
        "created_at": req.created_at,
    }


@ns_deletions.route("/")
class DeletionRequestList(Resource):
    @ns_deletions.doc("삭제 요청 만들기")
    @ns_deletions.expect(deletion_input, validate=True)
    @ns_deletions.response(
        200, "같은 삭제 요청이 이미 있어 그것을 돌려줍니다", deletion_model
    )
    @ns_deletions.response(400, "분할이 없거나 입력이 파이프라인 규칙과 다릅니다")
    @ns_deletions.marshal_with(deletion_model, code=201)
    def post(self):
        """create_episode.py 가 만든 삭제 요청(forget_requests.csv)을 등록한다"""
        lock_job_records()
        split = db.session.get(Split, api.payload["split_id"])
        if split is None:
            ns_deletions.abort(
                400,
                f"{api.payload['split_id']} 분할이 없습니다. 먼저 POST /api/splits/generate 를 하십시오",
            )
        scenario = api.payload["scenario"]
        seed = api.payload.get("seed", split.seed)
        if seed != split.seed:
            ns_deletions.abort(
                400,
                f"create_episode.py 는 분할 시드로 Episode 를 뽑습니다. seed 는 {split.seed} 이어야 합니다",
            )
        target_class = None
        if scenario == "S2":  # 대상 클래스 0~9 (안 주면 create_episode.py 와 같은 3)
            target_class = api.payload.get("target_class")
            target_class = S2_TARGET_CLASS if target_class is None else target_class
        num_classes = DATASETS[split.dataset_id]["num_classes"]
        if scenario == "S2" and not 0 <= target_class < num_classes:
            ns_deletions.abort(
                400, f"S2 의 대상 클래스는 0~{num_classes - 1} 이어야 합니다"
            )

        request_id = s2_classes.request_id(
            split.dataset_id, seed, scenario, target_class
        )
        old = db.session.get(DeletionRequest, request_id)
        if old is not None:
            return deletion_view(old), 200

        try:
            result = summarize_deletion(
                PROJECT_ROOT / split.data_dir,
                split.dataset_id,
                seed,
                scenario,
                split.split_id,
                target_class=target_class,
            )
        except PipelineError as e:
            abort_pipeline(ns_deletions, e)
        req = DeletionRequest(**result)
        db.session.add(req)
        db.session.commit()
        return (
            deletion_view(req),
            201,
            {"Location": f"/api/deletion-requests/{req.deletion_request_id}"},
        )


@ns_deletions.route("/<string:deletion_request_id>")
@ns_deletions.param("deletion_request_id", "삭제 요청 ID. 예: cifar10_seed21_S1")
@ns_deletions.response(404, "그 ID 의 삭제 요청이 없습니다")
class DeletionRequestItem(Resource):
    @ns_deletions.doc("삭제 요청 보기")
    @ns_deletions.marshal_with(deletion_detail_model)
    def get(self, deletion_request_id):
        """삭제 요청 하나와 삭제 대상 샘플 목록을 돌려준다"""
        req = get_deletion_or_abort(deletion_request_id)
        split = db.session.get(Split, req.split_id)
        data_dir = PROJECT_ROOT / split.data_dir
        try:
            label_of = {
                r["sample_id"]: int(r["label"])
                for r in train_rows(data_dir, split.dataset_id)
            }
            samples = [
                {"sample_id": s, "label": label_of[s]}
                for s in episode_ids(data_dir, req.deletion_request_id)
            ]
        except PipelineError as e:
            abort_pipeline(ns_deletions, e)
        return {**deletion_view(req), "episode_samples": samples}

    @ns_deletions.doc("삭제 요청 기록 삭제")
    @ns_deletions.response(409, "모델 또는 실험이 이 삭제 요청을 참조합니다")
    def delete(self, deletion_request_id):
        lock_job_records()
        req = get_deletion_or_abort(deletion_request_id)
        return delete_data_record(
            ns_deletions, req, deletion_request_id=deletion_request_id
        )


def get_deletion_or_abort(deletion_request_id):
    req = db.session.get(DeletionRequest, deletion_request_id)
    if req is None:
        ns_deletions.abort(404, f"{deletion_request_id} 삭제 요청이 없습니다")
    return req


# ================================================================= samples
ns_samples = api.namespace("samples", description="sample_id 로 원본 이미지(PNG) 보기")


@ns_samples.route("/<string:sample_id>/image")
@ns_samples.param("sample_id", "샘플 ID. 예: cifar10_train_000123")
@ns_samples.response(404, "그 ID 의 이미지가 없습니다")
class SampleImage(Resource):
    @ns_samples.doc("이미지 보기")
    @ns_samples.produces(["image/png"])
    @ns_samples.response(200, "32x32 PNG 이미지")
    def get(self, sample_id):
        """이미지 한 장을 PNG 로 돌려준다"""
        parsed = parse_sample_id(sample_id)
        try:
            png = sample_image_png(*parsed) if parsed else None
        except PipelineError as e:
            abort_pipeline(ns_samples, e)
        if png is None:
            ns_samples.abort(404, f"{sample_id} 이미지가 없습니다")
        # 같은 ID 의 그림은 바뀌지 않으므로 브라우저가 하루 동안 저장해 두게 합니다.
        return Response(
            png, mimetype="image/png", headers={"Cache-Control": "max-age=86400"}
        )


# ================================================================= 작업 실행 (Step 2)
# 학습·Unlearning 은 오래 걸리므로 요청에는 바로 202 와 job_id 를 돌려주고, 뒤에서 실행합니다.
# 한 번에 작업 하나만 실행합니다 (CPU/GPU 1개 기준).
_executor = ThreadPoolExecutor(max_workers=1)

# 명세서 7장 기본값
DEFAULT_TRAIN_CONFIG = {"epochs": 5, "batch_size": 50, "lr": 0.001}


def new_id(prefix):
    """[팀규칙] 실행 ID 는 접두사 + UUID."""
    return f"{prefix}_{uuid.uuid4().hex}"


_cancelled_jobs = set()


class JobCancelled(Exception):
    """사용자가 실행 중인 작업을 취소했을 때 발생합니다."""


def start_job(job_id, work):
    """work(report) 를 백그라운드에서 실행하고, 상태를 Job 테이블에 기록합니다.

    work 안에서 report(stage, fraction, message) 로 진행 상황(0~1)을 알립니다.
    work 가 돌려주는 dict 는 Job 의 result 에 저장됩니다.
    """

    def update(**values):
        job = db.session.get(Job, job_id)
        if job is None:
            return
        for key, value in values.items():
            setattr(job, key, value)
        job.updated_at = utc_now()
        db.session.commit()

    def check_cancelled():
        if job_id in _cancelled_jobs:
            raise JobCancelled("사용자가 작업을 취소했습니다")

    def report(stage, fraction, message=""):
        check_cancelled()
        update(
            progress={
                "stage": stage,
                "percent": round(fraction * 100),
                "message": message,
            }
        )

    def run():
        with app.app_context():  # 스레드 안에서도 DB 를 쓰기 위해
            try:
                check_cancelled()
                update(status="running")
                result = work(report)
                check_cancelled()
                update(
                    status="succeeded",
                    result=result,
                    progress={"stage": "done", "percent": 100, "message": "완료"},
                )
            except JobCancelled as e:
                db.session.rollback()
                update(
                    status="cancelled",
                    error={"code": "JobCancelled", "message": str(e)},
                )
            except (
                Exception
            ) as e:  # 실패해도 서버는 멈추지 않고, 오류를 Job 에 남깁니다
                db.session.rollback()
                update(
                    status="failed", error={"code": type(e).__name__, "message": str(e)}
                )
            finally:
                _cancelled_jobs.discard(job_id)

    _executor.submit(run)


def job_status(job_id):
    job = db.session.get(Job, job_id)
    return job.status if job else None


def lock_job_records():
    """SQLite 에서 기록 등록과 삭제가 서로의 확인을 앞지르지 않게 합니다."""
    if db.engine.dialect.name == "sqlite":
        db.session.execute(text("BEGIN IMMEDIATE"))


def delete_data_record(namespace, record, **identifier):
    """모델, 실험, 삭제 요청이 참조하지 않는 데이터 등록 정보만 삭제합니다."""
    references = {
        "model_ids": db.session.scalars(
            db.select(TrainedModel.model_id)
            .filter_by(**identifier)
            .order_by(TrainedModel.model_id)
        ).all(),
        "experiment_ids": db.session.scalars(
            db.select(Experiment.experiment_id)
            .filter_by(**identifier)
            .order_by(Experiment.experiment_id)
        ).all(),
    }
    if "split_id" in identifier:
        references["deletion_request_ids"] = db.session.scalars(
            db.select(DeletionRequest.deletion_request_id)
            .filter_by(split_id=identifier["split_id"])
            .order_by(DeletionRequest.deletion_request_id)
        ).all()
    labels = {
        "model_ids": "모델",
        "experiment_ids": "실험",
        "deletion_request_ids": "삭제 요청",
    }
    linked = [
        f"{labels[key]} {', '.join(ids)}" for key, ids in references.items() if ids
    ]
    if linked:
        namespace.abort(
            409,
            f"이 기록을 참조하는 항목이 있습니다. {' · '.join(linked)}",
            **references,
        )

    if "split_id" in identifier:
        split_id = identifier["split_id"]
        db.session.execute(
            db.delete(LibraryItem).filter_by(kind="pair", split_id=split_id)
        )
        db.session.execute(db.delete(LibrarySplitNickname).filter_by(split_id=split_id))
    else:
        db.session.execute(
            db.delete(LibraryItem).filter_by(
                item_id=f"pair:{identifier['deletion_request_id']}"
            )
        )
    db.session.delete(record)
    db.session.commit()
    return {"schema_version": SCHEMA_VERSION, **identifier}


def artifact_database_key():
    """테스트에서 별도 DB를 열어도 기존 DB의 임시 파일은 건드리지 않습니다."""
    url = db.engine.url
    if url.get_backend_name() == "sqlite":
        if not url.database or url.database == ":memory:":
            return "memory-" + _artifact_session_id
        identity = os.path.normcase(str(Path(url.database).resolve()))
    else:
        identity = url.render_as_string(hide_password=True)
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


_artifact_session_id = uuid.uuid4().hex


def artifact_owner_exists(bucket, identifier):
    if bucket == "models":
        return db.session.get(TrainedModel, identifier) is not None
    if bucket == "experiments":
        return db.session.get(Experiment, identifier) is not None
    if bucket == "ablation":
        return db.session.get(AblationRun, identifier) is not None
    return (
        db.session.get(ExperimentRun, identifier) is not None
        or db.session.get(UnlearningRun, identifier) is not None
    )


def recover_artifact_deletions(database_key):
    try:
        artifact_cleanup.recover(ARTIFACTS_DIR, database_key, artifact_owner_exists)
    except (OSError, ValueError):
        app.logger.warning(
            "결과 파일의 임시 삭제 정리를 완료하지 못했습니다.", exc_info=True
        )


def delete_run_records(namespace, record, target_id, bucket, runs):
    """대상과 연결된 실행·작업 기록과 전용 결과 폴더를 삭제합니다."""
    targets = {record.job_id: target_id, **{run.job_id: run_id for run, run_id in runs}}
    owners = [(bucket, target_id), *(("unlearning", run_id) for _, run_id in runs)]
    item_kind = {
        "models": "model",
        "experiments": "experiment",
        "unlearning": "unlearning",
    }[bucket]
    item_ids = [
        f"{item_kind}:{target_id}",
        *(f"unlearning:{run_id}" for _, run_id in runs),
    ]
    result = delete_record_with_artifacts(
        namespace, record, owners=owners, dependent_records=[run for run, _ in runs],
        job_targets=targets, item_ids=item_ids,
    )
    return {**result, "deleted_runs": len(runs)}


def delete_record_with_artifacts(namespace, record, *, owners, dependent_records, job_targets, item_ids):
    """DB 커밋이 끝날 때까지 전용 결과를 복구할 수 있는 상태로 둡니다."""
    jobs = Job.query.filter(Job.job_id.in_(job_targets)).all() if job_targets else []
    if any(job.target_id != job_targets[job.job_id] for job in jobs):
        namespace.abort(
            409, "연결된 작업 기록의 대상 ID가 일치하지 않아 삭제할 수 없습니다."
        )
    active_ids = sorted(
        job.job_id for job in jobs
        if job.status in ("queued", "running") or job.job_id in _cancelled_jobs
    )
    if active_ids:
        namespace.abort(
            409,
            f"대기 중이거나 실행 또는 취소 처리 중인 작업이 있습니다. {', '.join(active_ids)}",
            job_ids=active_ids,
        )

    staged = None
    if owners:
        database_key = artifact_database_key()
        recover_artifact_deletions(database_key)
        try:
            staged = artifact_cleanup.stage(ARTIFACTS_DIR, database_key, owners)
        except (OSError, ValueError):
            app.logger.warning("삭제할 결과 폴더를 준비하지 못했습니다.", exc_info=True)
            namespace.abort(
                409,
                "결과 폴더를 정리할 수 없습니다. 열려 있는 파일과 폴더 권한을 확인한 뒤 다시 시도하십시오.",
            )
    try:
        db.session.execute(
            db.delete(LibraryItem).where(LibraryItem.item_id.in_(item_ids))
        )
        for dependent in dependent_records:
            db.session.delete(dependent)
        db.session.flush()
        db.session.delete(record)
        for job in jobs:
            db.session.delete(job)
        db.session.commit()
    except Exception:
        try:
            if staged is not None:
                staged.restore()
        except (OSError, ValueError):
            app.logger.error("결과 폴더 복원을 완료하지 못했습니다.", exc_info=True)
        finally:
            db.session.rollback()
        raise

    deleted_files = remaining = 0
    if staged is not None and staged.entries:
        try:
            lock_job_records()
            deleted_files, remaining = staged.purge()
        except SQLAlchemyError:
            app.logger.warning(
                "결과 파일의 최종 삭제를 시작하지 못했습니다.", exc_info=True
            )
            remaining = len(staged.entries)
        finally:
            db.session.rollback()
    result = {
        "schema_version": SCHEMA_VERSION,
        "deleted_jobs": len(jobs),
        "deleted_files": deleted_files,
        "cleanup_pending": bool(remaining),
        "remaining_artifact_dirs": remaining,
    }
    if remaining:
        result["cleanup_message"] = (
            "DB 기록은 삭제되었고 일부 파일 정리가 대기 중입니다. 파일을 닫은 뒤 서버를 다시 시작하십시오."
        )
    return result


def check_evaluation_references(experiment_id, run_id=None):
    """Holdout 결과와 Ablation이 참조하는 실험 및 재실행을 보호합니다."""
    finalizations = db.select(HoldoutFinalization.finalization_id).filter_by(
        experiment_id=experiment_id
    )
    if run_id is not None:
        finalizations = finalizations.filter_by(run_id=run_id)
    finalization_ids = db.session.scalars(
        finalizations.order_by(HoldoutFinalization.finalization_id)
    ).all()
    ablation_ids = []
    if run_id is None:
        ablation_ids = db.session.scalars(
            db.select(AblationRun.ablation_id)
            .filter_by(experiment_id=experiment_id)
            .order_by(AblationRun.ablation_id)
        ).all()
    references = [f"Holdout {identifier}" for identifier in finalization_ids]
    references.extend(f"Ablation {identifier}" for identifier in ablation_ids)
    if references:
        ns_experiments.abort(
            409,
            f"이 기록을 참조하는 평가가 있습니다. {' · '.join(references)}",
            finalization_ids=finalization_ids,
            ablation_ids=ablation_ids,
        )


def model_dir(model_id):
    return ARTIFACTS_DIR / "models" / model_id


def bank_path(model_id, after_m1=False):
    return model_dir(model_id) / ("bank_after_m1.npz" if after_m1 else "bank.npz")


def check_split_and_deletion(namespace, payload):
    """요청 본문의 split_id, deletion_request_id 가 실제로 있는지 확인합니다. 없으면 400."""
    split = db.session.get(Split, payload["split_id"])
    if split is None:
        namespace.abort(
            400,
            f"{payload['split_id']} 분할이 없습니다. 먼저 POST /api/splits/generate 를 하십시오",
        )
    req = None
    if payload.get("deletion_request_id"):
        req = db.session.get(DeletionRequest, payload["deletion_request_id"])
        if req is None or req.split_id != split.split_id:
            namespace.abort(
                400,
                f"{payload['deletion_request_id']} 는 이 분할의 삭제 요청이 아닙니다",
            )
    return split, req


# ================================================================= models (#7, #8)
ns_models = api.namespace(
    "models", description="M0 학습과 Memory Bank (명세서 6장, 8.1)"
)

train_input = api.model(
    "TrainInput",
    {
        "split_id": fields.String(
            required=True,
            description="학습에 쓸 분할 ID",
            example="split_20835ba5092846d1",
        ),
        "deletion_request_id": fields.String(
            description="주면 Base 9,500장으로 학습하고 Memory Bank 를 만듭니다",
            example="cifar10_seed21_S1",
        ),
        "config": fields.Raw(
            description="학습 설정. 비우면 명세서 7장 기본값 (B1). Step 4 에서 바꿀 수 있는 키와 범위는 "
            "GET /api/improvements/options 를 보십시오 (architecture, optimizer, weight_decay, dropout, "
            "augmentation, early_stopping, model_tag ...)",
            example={
                **DEFAULT_TRAIN_CONFIG,
                "optimizer": "adamw",
                "weight_decay": 0.0005,
                "augmentation": "crop_flip",
                "early_stopping": {"enabled": True, "patience": 3},
            },
        ),
    },
)
memory_bank_model = api.model(
    "MemoryBank",
    {
        "counts": fields.Raw(
            description="항목 수", example={"base": 1000, "episode": 500, "total": 1500}
        ),
        "deleted": fields.Boolean(
            description="M1 으로 Episode 를 지운 상태인가", example=False
        ),
        "deletion_request_id": fields.String(example="cifar10_seed21_S1"),
        "feature_dim": fields.Integer(description="특징 벡터 크기", example=128),
        "base_class_counts": fields.List(
            fields.Integer, description="Base 항목의 클래스 0~9 개수"
        ),
        "episode_class_counts": fields.List(
            fields.Integer, description="Episode 항목의 클래스 0~9 개수"
        ),
        "base_ids": fields.List(fields.String, description="Base 항목 sample_id"),
        "episode_ids": fields.List(
            fields.String, description="Episode 항목 sample_id (M1 뒤에는 빈 목록)"
        ),
    },
)
model_model = api.model(
    "Model",
    {
        "schema_version": fields.String(example=SCHEMA_VERSION),
        "model_id": fields.String(
            readonly=True, description="모델 ID", example="model_3f2a..."
        ),
        "job_id": fields.String(
            readonly=True, description="학습 작업 ID", example="job_9c21..."
        ),
        "method": fields.String(example="M0"),
        "split_id": fields.String(example="split_20835ba5092846d1"),
        "deletion_request_id": fields.String(
            description="없으면 null (Train 전체로 학습)"
        ),
        "train_on": fields.String(
            description="base (9,500장) / train (10,000장)", example="base"
        ),
        "config": fields.Raw(description="학습 설정"),
        "status": fields.String(
            description="queued / running / succeeded / failed", example="queued"
        ),
        "result": fields.Raw(
            description="학습이 끝나면 에폭별 기록·최종 정확도·체크포인트. 그 전에는 null"
        ),
        "memory_bank": fields.Nested(
            memory_bank_model, allow_null=True, description="없으면 null"
        ),
        "created_at": fields.DateTime(description="요청 시각 (UTC)"),
    },
)


def bank_view(m):
    """Memory Bank 상태. M1 을 했으면 삭제 뒤(1,000개)를 보여줍니다. 아직 없으면 None."""
    if m.deletion_request_id is None or not bank_path(m.model_id).is_file():
        return None
    deleted = bank_path(m.model_id, after_m1=True).is_file()
    bank = memory_bank.load(bank_path(m.model_id, after_m1=deleted))
    s = memory_bank.summary(bank)
    return {
        "counts": {
            "base": s["base_count"],
            "episode": s["episode_count"],
            "total": s["total"],
        },
        "deleted": deleted,
        "deletion_request_id": m.deletion_request_id,
        "feature_dim": s["feature_dim"],
        "base_class_counts": s["base_class_counts"],
        "episode_class_counts": s["episode_class_counts"],
        "base_ids": [str(i) for i, r in zip(bank["ids"], bank["roles"]) if r == "base"],
        "episode_ids": [
            str(i) for i, r in zip(bank["ids"], bank["roles"]) if r == "episode"
        ],
    }


def model_view(m):
    """DB 의 TrainedModel 한 줄 + 그 Job 상태를 내보낼 모양으로 바꿉니다."""
    job = db.session.get(Job, m.job_id)
    return {
        "schema_version": SCHEMA_VERSION,
        "model_id": m.model_id,
        "job_id": m.job_id,
        "method": "M0",
        "split_id": m.split_id,
        "deletion_request_id": m.deletion_request_id,
        "train_on": "base" if m.deletion_request_id else "train",
        "config": m.config,
        "status": job.status,
        "result": job.result,
        "memory_bank": bank_view(m),
        "created_at": m.created_at,
    }


def train_work(model_id, split, req, config):
    """백그라운드에서 실행할 학습 내용. (split, req 는 DB 행이 아니라 값만 넘깁니다)"""

    def work(report):
        data_dir = PROJECT_ROOT / split["data_dir"]
        dataset_id = split["dataset_id"]
        train_ids, train_labels = split_samples(data_dir, dataset_id, "train")
        val_ids, val_labels = split_samples(data_dir, dataset_id, "validation")
        test_ids, test_labels = split_samples(data_dir, dataset_id, "public_test")

        # 학습할 이미지: Base 9,500장 (삭제 요청이 있으면) 또는 Train 10,000장
        episode = set(episode_ids(data_dir, req)) if req else set()
        keep = [i for i, s in enumerate(train_ids) if s not in episode]
        base_ids = [train_ids[i] for i in keep]
        base_labels = train_labels[keep]

        report("loading_data", 0.0, "이미지 읽는 중")
        base_images = load_images(base_ids)
        out = model_dir(model_id)
        out.mkdir(parents=True, exist_ok=True)
        checkpoint = out / "base.pt"

        # Step 4: improve.train_model 은 기본 설정이면 cnn.train_m0 과 같고, 학습 시간도 기록합니다.
        net, result = improve.train_model(
            base_images,
            base_labels,
            load_images(val_ids),
            val_labels,
            load_images(test_ids),
            test_labels,
            config,
            save_path=checkpoint,
            report=lambda fraction, message: report("training", fraction, message),
        )
        result["checkpoint"] = rel_path(checkpoint)
        result["checkpoint_sha256"] = sha256_file(checkpoint)

        if req:  # 학습이 끝난 Base Checkpoint 로 Memory Bank 만들기 (명세서 6.2)
            report("memory_bank", 0.95, "Memory Bank 만드는 중")
            ep_ids = sorted(episode)
            label_of = dict(zip(train_ids, train_labels.tolist()))
            memory_bank.build(
                net,
                base_images,
                base_labels,
                base_ids,
                load_images(ep_ids),
                np.array([label_of[s] for s in ep_ids]),
                ep_ids,
                config["seed"],
                bank_path(model_id),
            )
            result["memory_bank"] = rel_path(bank_path(model_id))
        return result

    return work


@ns_models.route("/train")
class ModelTrain(Resource):
    @ns_models.doc("M0 학습 요청")
    @ns_models.expect(train_input, validate=True)
    @ns_models.response(400, "분할이나 삭제 요청이 없습니다")
    @ns_models.marshal_with(model_model, code=202)
    def post(self):
        """학습을 시작하고 바로 202 와 job_id 를 돌려준다 (삭제 요청을 주면 Memory Bank 도 만든다)"""
        lock_job_records()
        split, req = check_split_and_deletion(ns_models, api.payload)
        config = {
            **DEFAULT_TRAIN_CONFIG,
            **(api.payload.get("config") or {}),
            "seed": split.seed,
        }
        try:  # Step 4: 구조·Optimizer·정규화·증강·조기 종료 설정을 확인하고 기본값을 채웁니다
            config = improve.normalize_config(config)
        except ValueError as e:
            ns_models.abort(400, str(e))

        m = TrainedModel(
            model_id=new_id("model"),
            job_id=new_id("job"),
            split_id=split.split_id,
            deletion_request_id=req.deletion_request_id if req else None,
            config=config,
        )
        db.session.add(m)
        db.session.add(
            Job(
                job_id=m.job_id,
                operation="train_base" if req else "train_full",
                target_id=m.model_id,
            )
        )
        db.session.commit()

        split_values = {"data_dir": split.data_dir, "dataset_id": split.dataset_id}
        start_job(
            m.job_id,
            train_work(m.model_id, split_values, m.deletion_request_id, config),
        )
        return model_view(m), 202, {"Location": f"/api/models/{m.model_id}"}


@ns_models.route("/<string:model_id>")
@ns_models.param("model_id", "모델 ID (model_...)")
@ns_models.response(404, "그 ID 의 모델이 없습니다")
class ModelItem(Resource):
    @ns_models.doc("모델 보기")
    @ns_models.marshal_with(model_model)
    def get(self, model_id):
        """모델 하나의 학습 상태·결과와 Memory Bank 상태를 돌려준다"""
        return model_view(get_model_or_abort(ns_models, model_id))

    @ns_models.doc("모델 기록 삭제")
    @ns_models.response(409, "실험에서 참조하거나 대기 또는 실행 중인 작업이 있습니다")
    def delete(self, model_id):
        lock_job_records()
        model = get_model_or_abort(ns_models, model_id)
        experiments = db.session.scalars(
            db.select(Experiment.experiment_id)
            .where(Experiment.config["model_id"].as_string() == model_id)
            .order_by(Experiment.experiment_id)
        ).all()
        if experiments:
            ns_models.abort(
                409,
                f"이 모델을 사용 중인 실험이 있습니다. {', '.join(experiments)}",
                experiment_ids=experiments,
            )
        runs = [
            (run, run.unlearning_id)
            for run in UnlearningRun.query.filter_by(model_id=model_id)
        ]
        return {
            **delete_run_records(ns_models, model, model_id, "models", runs),
            "model_id": model_id,
        }


def get_model_or_abort(namespace, model_id):
    m = db.session.get(TrainedModel, model_id)
    if m is None:
        namespace.abort(404, f"{model_id} 모델이 없습니다")
    return m


# ============================================================ experiments (#9, #10)
ns_experiments = api.namespace(
    "experiments",
    description="학습 이력 실험 (Early/Late/Reference) + M1~M3 비교 (Step 3)",
)

experiment_input = api.model(
    "ExperimentInput",
    {
        "split_id": fields.String(
            required=True, description="분할 ID", example="split_20835ba5092846d1"
        ),
        "deletion_request_id": fields.String(
            description="삭제 요청 ID (Step 3 에서는 꼭 필요)",
            example="cifar10_seed21_S1",
        ),
        "model_id": fields.String(
            description="Base Checkpoint 로 쓸 M0 모델 (Memory Bank 있는 것). "
            "비우면 실험 작업이 Base 를 먼저 학습합니다",
            example="model_3f2a...",
        ),
        "run_mode": fields.String(
            enum=["mock", "research"],
            description="mock: Base 를 1 에폭만 학습 (빠른 확인용). "
            "mock 결과는 정식 결과에 섞지 않습니다",
            example="mock",
        ),
        "config": fields.Raw(
            description="실험 설정. 비우면 명세서 7장 기본값", example={"seed": 21}
        ),
    },
)
experiment_model = api.model(
    "Experiment",
    {
        "schema_version": fields.String(example=SCHEMA_VERSION),
        "experiment_id": fields.String(readonly=True, example="exp_3f2a..."),
        "job_id": fields.String(readonly=True, example="job_9c21..."),
        "split_id": fields.String(),
        "deletion_request_id": fields.String(),
        "run_mode": fields.String(example="mock"),
        "model_id": fields.String(
            description="Base Checkpoint 모델 ID", example="model_3f2a..."
        ),
        "config": fields.Raw(),
        "status": fields.String(
            description="queued / running / succeeded / failed", example="queued"
        ),
        "result": fields.Raw(
            description="끝나면 프로토콜 확인 결과·비용·파일 위치. 그 전에는 null"
        ),
        "created_at": fields.DateTime(),
    },
)


def experiment_view(e):
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": e.experiment_id,
        "job_id": e.job_id,
        "split_id": e.split_id,
        "deletion_request_id": e.deletion_request_id,
        "run_mode": e.run_mode,
        "model_id": (e.config or {}).get("model_id"),
        "config": e.config,
        "status": job_status(e.job_id),
        "result": job.result if (job := db.session.get(Job, e.job_id)) else None,
        "created_at": e.created_at,
    }


@ns_experiments.route("/")
class ExperimentList(Resource):
    @ns_experiments.doc("실험 요청")
    @ns_experiments.expect(experiment_input, validate=True)
    @ns_experiments.response(400, "분할이나 삭제 요청이 없습니다")
    @ns_experiments.marshal_with(experiment_model, code=202)
    def post(self):
        """학습 이력 실험을 시작하고 바로 202 와 job_id 를 돌려준다

        같은 Base Checkpoint 에서 Early / Late / R_early / R_late 를 200 Step 씩 학습하고,
        Early·Late 각각에 M1 / M2 / M3 를 실행해 Accuracy·Prediction Gap·MIA·비용을 계산합니다.
        """
        lock_job_records()
        split, req = check_split_and_deletion(ns_experiments, api.payload)
        if req is None:
            ns_experiments.abort(
                400,
                "Step 3 실험에는 deletion_request_id 가 필요합니다 (Episode 를 알아야 함)",
            )
        run_mode = api.payload.get("run_mode", "mock")
        config = {**history.DEFAULT_CONFIG, **(api.payload.get("config") or {})}
        config.setdefault("seed", split.seed)
        try:  # Unlearning 방법(M4) ID 가 있으면 그 설정을 실험에 복사 (m4_api.py)
            m4_api.prepare_config(config)
        except ValueError as err:
            ns_experiments.abort(400, str(err))
        model_id = api.payload.get("model_id")
        base = (
            check_base_model(ns_experiments, model_id, req)
            if model_id
            else prepare_base_for_experiment(split, req, run_mode)
        )
        config["model_id"] = base.model_id

        e = Experiment(
            experiment_id=new_id("exp"),
            job_id=new_id("job"),
            split_id=split.split_id,
            deletion_request_id=req.deletion_request_id,
            run_mode=run_mode,
            config=config,
        )
        db.session.add(e)
        db.session.add(
            Job(job_id=e.job_id, operation="experiment", target_id=e.experiment_id)
        )
        db.session.commit()
        if not model_id:
            split_values = {"data_dir": split.data_dir, "dataset_id": split.dataset_id}
            start_job(
                base.job_id,
                train_work(
                    base.model_id, split_values, base.deletion_request_id, base.config
                ),
            )
        start_job(
            e.job_id, experiment_work(e.experiment_id, experiment_context_values(e))
        )
        return (
            experiment_view(e),
            202,
            {"Location": f"/api/experiments/{e.experiment_id}"},
        )


@ns_experiments.route("/<string:experiment_id>")
@ns_experiments.param("experiment_id", "실험 ID (exp_...)")
@ns_experiments.response(404, "그 ID 의 실험이 없습니다")
class ExperimentItem(Resource):
    @ns_experiments.doc("실험 보기")
    @ns_experiments.marshal_with(experiment_model)
    def get(self, experiment_id):
        """실험 하나를 돌려준다"""
        e = db.session.get(Experiment, experiment_id)
        if e is None:
            ns_experiments.abort(404, f"{experiment_id} 실험이 없습니다")
        return experiment_view(e)

    @ns_experiments.doc("실험 기록 삭제")
    @ns_experiments.response(409, "평가 또는 대기·실행 중인 작업에서 사용 중입니다")
    def delete(self, experiment_id):
        lock_job_records()
        experiment = db.session.get(Experiment, experiment_id)
        if experiment is None:
            ns_experiments.abort(404, f"{experiment_id} 실험이 없습니다")
        check_evaluation_references(experiment_id)
        runs = [
            (run, run.run_id)
            for run in ExperimentRun.query.filter_by(experiment_id=experiment_id)
        ]
        return {
            **delete_run_records(
                ns_experiments, experiment, experiment_id, "experiments", runs
            ),
            "experiment_id": experiment_id,
        }


@ns_experiments.route("/<string:experiment_id>/runs/<string:run_id>")
@ns_experiments.param("experiment_id", "실험 ID (exp_...)")
@ns_experiments.param("run_id", "Unlearning 재실행 ID (unl_...)")
class ExperimentRunItem(Resource):
    @ns_experiments.doc("Unlearning 재실행 기록 삭제")
    @ns_experiments.response(404, "이 실험에 해당 Unlearning 재실행이 없습니다")
    @ns_experiments.response(409, "평가 또는 대기·실행 중인 작업에서 사용 중입니다")
    def delete(self, experiment_id, run_id):
        lock_job_records()
        run = ExperimentRun.query.filter_by(
            run_id=run_id, experiment_id=experiment_id
        ).one_or_none()
        if run is None:
            ns_experiments.abort(
                404, f"{experiment_id} 실험에 {run_id} Unlearning 재실행이 없습니다"
            )
        check_evaluation_references(experiment_id, run_id)
        result = delete_run_records(ns_experiments, run, run_id, "unlearning", [])
        return {**result, "experiment_id": experiment_id, "run_id": run_id}


# ===================================================================== jobs (#11)
ns_jobs = api.namespace(
    "jobs", description="오래 걸리는 작업(학습, Unlearning)의 진행 상태"
)

job_model = api.model(
    "Job",
    {
        "schema_version": fields.String(example=SCHEMA_VERSION),
        "job_id": fields.String(example="job_9c21..."),
        "operation": fields.String(
            description="train_base / train_full / experiment / unlearning",
            example="train_base",
        ),
        "target_id": fields.String(
            description="model_... / exp_... / unl_...", example="model_3f2a..."
        ),
        "status": fields.String(
            description="queued / running / succeeded / failed", example="running"
        ),
        "progress": fields.Raw(
            description="{stage, percent, message}. 시작 전에는 null",
            example={
                "stage": "training",
                "percent": 36,
                "message": "epoch 2/5 - val_acc 0.41",
            },
        ),
        "result": fields.Raw(description="성공하면 결과. 그 전에는 null"),
        "error": fields.Raw(description="실패하면 {code, message}. 그 전에는 null"),
        "created_at": fields.DateTime(),
        "updated_at": fields.DateTime(),
    },
)


@ns_jobs.route("/<string:job_id>")
@ns_jobs.param("job_id", "작업 ID (job_...)")
@ns_jobs.response(404, "그 ID 의 작업이 없습니다")
class JobItem(Resource):
    @ns_jobs.doc("작업 상태 보기")
    @ns_jobs.marshal_with(job_model)
    def get(self, job_id):
        """작업 하나의 상태·진행·결과를 돌려준다. 화면은 1~2초마다 이걸 부릅니다"""
        job = db.session.get(Job, job_id)
        if job is None:
            ns_jobs.abort(404, f"{job_id} 작업이 없습니다")
        return {
            "schema_version": SCHEMA_VERSION,
            **{
                k: getattr(job, k)
                for k in (
                    "job_id",
                    "operation",
                    "target_id",
                    "status",
                    "progress",
                    "result",
                    "error",
                    "created_at",
                    "updated_at",
                )
            },
        }


@ns_jobs.route("/<string:job_id>/cancel")
@ns_jobs.param("job_id", "작업 ID (job_...)")
@ns_jobs.response(404, "그 ID 의 작업이 없습니다")
class JobCancel(Resource):
    @ns_jobs.doc("실행 중인 작업 취소")
    def post(self, job_id):
        """실행 중이거나 대기 중인 백그라운드 작업을 취소합니다."""
        job = db.session.get(Job, job_id)
        if job is None:
            ns_jobs.abort(404, f"{job_id} 작업이 없습니다")
        if job.status in ("succeeded", "failed", "cancelled"):
            return {"schema_version": SCHEMA_VERSION, "job_id": job_id, "status": job.status}
        _cancelled_jobs.add(job_id)
        job.status = "cancelled"
        job.error = {"code": "JobCancelled", "message": "사용자가 작업을 취소했습니다"}
        job.updated_at = utc_now()
        db.session.commit()
        return {"schema_version": SCHEMA_VERSION, "job_id": job_id, "status": "cancelled"}


# =============================================================== unlearning (#12)
ns_unlearning = api.namespace(
    "unlearning", description="Unlearning 실행 (model_id: M1 / experiment_id: M1·M2·M3)"
)

unlearning_input = api.model(
    "UnlearningInput",
    {
        "model_id": fields.String(
            description="Step 2 방식: Memory Bank 가 있는 M0 모델 ID (M1 만)",
            example="model_3f2a...",
        ),
        "experiment_id": fields.String(
            description="Step 3 방식: 끝난 실험 ID. M1/M2/M3 를 다시(설정을 바꿔) 실행",
            example="exp_3f2a...",
        ),
        "history": fields.String(
            enum=["early", "late"],
            description="experiment_id 와 함께: 어느 학습 이력에 적용",
            example="early",
        ),
        "method": fields.String(
            required=True,
            enum=["M1", "M2", "M3", "M4"],
            description="model_id 는 M1 만. M4 는 config.unlearning_method_id 필요",
            example="M1",
        ),
        "config": fields.Raw(
            description="experiment_id 와 함께: 바꿀 설정 (예: ft_steps, ft_lr). Step 4 M2 개선: "
            "ft_layers(all/last/classifier), ft_retain(random/class_balanced/"
            "episode_classes), ft_early_stopping{check_every, patience}",
            example={
                "ft_steps": 50,
                "ft_lr": 0.0001,
                "ft_layers": "last",
                "ft_early_stopping": {"check_every": 10, "patience": 2},
            },
        ),
    },
)
unlearning_model = api.model(
    "Unlearning",
    {
        "schema_version": fields.String(example=SCHEMA_VERSION),
        "unlearning_id": fields.String(readonly=True, example="unl_7c1e..."),
        "job_id": fields.String(readonly=True, example="job_51ab..."),
        "model_id": fields.String(example="model_3f2a..."),
        "experiment_id": fields.String(
            description="실험 기반 실행이면 실험 ID, 아니면 null"
        ),
        "history": fields.String(description="실험 기반 실행이면 early / late"),
        "method": fields.String(example="M1"),
        "status": fields.String(example="queued"),
        "created_at": fields.DateTime(),
    },
)


def m1_work(unlearning_id, model_id, data_dir, dataset_id, deletion_request_id):
    """M1: Memory Bank 에서 Episode 를 지우고, 삭제 전후 예측을 저장합니다. CNN 은 그대로입니다."""

    def work(report):
        checkpoint = model_dir(model_id) / "base.pt"
        sha_before = sha256_file(checkpoint)
        net = cnn.load(checkpoint)

        # 평가할 이미지: Episode 500장(지워야 할 것) + Public Test 2,000장(성능 유지 확인)
        train_ids, train_labels = split_samples(data_dir, dataset_id, "train")
        label_of = dict(zip(train_ids, train_labels.tolist()))
        ep_ids = episode_ids(data_dir, deletion_request_id)
        test_ids, test_labels = split_samples(data_dir, dataset_id, "public_test")
        eval_sets = {
            "episode": (ep_ids, np.array([label_of[s] for s in ep_ids])),
            "public_test": (test_ids, test_labels),
        }

        report("delete", 0.3, "Memory Bank 에서 Episode 삭제")
        before_bank = memory_bank.load(bank_path(model_id))
        _, checks = memory_bank.delete_episode(
            bank_path(model_id), bank_path(model_id, after_m1=True)
        )
        after_bank = memory_bank.load(bank_path(model_id, after_m1=True))

        report("predict", 0.6, "삭제 전후 예측")
        accuracy, saved = {}, {}
        for name, (ids, labels) in eval_sets.items():
            cnn_probs, feats = cnn.predict(net, load_images(ids))
            before = memory_bank.predict_many(cnn_probs, feats, ids, before_bank)
            after = memory_bank.predict_many(cnn_probs, feats, ids, after_bank)
            accuracy[name] = {
                "before": {
                    k: memory_bank.accuracy(v, labels) for k, v in before.items()
                },
                "after": {k: memory_bank.accuracy(v, labels) for k, v in after.items()},
            }
            saved[f"{name}_ids"] = np.array(ids)
            saved[f"{name}_labels"] = labels
            for k in before:
                saved[f"{name}_before_{k}"] = before[k]
                saved[f"{name}_after_{k}"] = after[k]
        out = ARTIFACTS_DIR / "unlearning" / unlearning_id
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "predictions.npz", **saved)  # 삭제 전후 예측 저장 (명세서 M1)

        checks["cnn_unchanged"] = (
            sha256_file(checkpoint) == sha_before
        )  # CNN 파라미터가 그대로인가
        return {
            "unlearning_id": unlearning_id,
            "model_id": model_id,
            "method": "M1",
            "memory_bank": memory_bank.summary(after_bank),
            "checks": checks,
            "accuracy": accuracy,
            "predictions_file": rel_path(out / "predictions.npz"),
        }

    return work


@ns_unlearning.route("")
class UnlearningStart(Resource):
    @ns_unlearning.doc("Unlearning 실행")
    @ns_unlearning.expect(unlearning_input, validate=True)
    @ns_unlearning.response(400, "모델이 없습니다")
    @ns_unlearning.response(
        409, "Memory Bank 가 없거나, 학습이 끝나지 않았거나, 이미 M1 을 했습니다"
    )
    @ns_unlearning.marshal_with(unlearning_model, code=202)
    def post(self):
        """Unlearning 을 시작하고 바로 202 와 job_id 를 돌려준다

        model_id 를 주면 Step 2 의 M1 (모델의 Memory Bank 에서 Episode 삭제),
        experiment_id 를 주면 Step 3 실험의 Early/Late 모델에 M1/M2/M3 를 (설정을 바꿔) 다시 실행합니다.
        """
        lock_job_records()
        if api.payload.get("experiment_id"):
            return start_experiment_unlearning(api.payload), 202
        if not api.payload.get("model_id") or api.payload["method"] != "M1":
            ns_unlearning.abort(
                400,
                "model_id 로는 M1 만 됩니다. M2·M3 는 experiment_id 와 history 를 주십시오",
            )
        m = db.session.get(TrainedModel, api.payload["model_id"])
        if m is None:
            ns_unlearning.abort(400, f"{api.payload['model_id']} 모델이 없습니다")
        if m.deletion_request_id is None or job_status(m.job_id) != "succeeded":
            ns_unlearning.abort(
                409,
                "학습이 끝나고 Memory Bank 가 있는 모델만 가능합니다 (deletion_request_id 를 넣어 학습)",
            )
        if bank_path(m.model_id, after_m1=True).is_file():
            ns_unlearning.abort(409, f"{m.model_id} 는 이미 M1 을 실행했습니다")

        split = db.session.get(Split, m.split_id)
        run = UnlearningRun(
            unlearning_id=new_id("unl"),
            job_id=new_id("job"),
            model_id=m.model_id,
            method="M1",
        )
        db.session.add(run)
        db.session.add(
            Job(job_id=run.job_id, operation="unlearning", target_id=run.unlearning_id)
        )
        db.session.commit()
        start_job(
            run.job_id,
            m1_work(
                run.unlearning_id,
                m.model_id,
                PROJECT_ROOT / split.data_dir,
                split.dataset_id,
                m.deletion_request_id,
            ),
        )
        return {
            "schema_version": SCHEMA_VERSION,
            "unlearning_id": run.unlearning_id,
            "job_id": run.job_id,
            "model_id": run.model_id,
            "method": run.method,
            "status": job_status(run.job_id),
            "created_at": run.created_at,
        }, 202


# ============================================================== predictions (#16)
ns_predictions = api.namespace(
    "predictions", description="이미지 하나의 CNN / Memory Bank / 결합 예측"
)

prediction_model = api.model(
    "Prediction",
    {
        "schema_version": fields.String(example=SCHEMA_VERSION),
        "sample_id": fields.String(example="cifar10_train_000123"),
        "model_id": fields.String(example="model_3f2a..."),
        "label": fields.Integer(
            description="정답. Holdout 이면 null (정답 가림)", example=3
        ),
        "label_name": fields.String(example="cat"),
        "role": fields.String(
            description="Memory Bank 안이면 base / episode, 아니면 null",
            example="episode",
        ),
        "class_names": fields.List(fields.String),
        "before": fields.Raw(
            description="M1 전: {cnn, knn(+neighbors), combined} 각각 {probs, pred}"
        ),
        "after": fields.Raw(description="M1 후 같은 모양. M1 전이면 null"),
    },
)


@ns_predictions.route("/<string:sample_id>")
@ns_predictions.param("sample_id", "샘플 ID. 예: cifar10_train_000123")
@ns_predictions.param("model_id", "모델 ID (model_...)", _in="query", required=True)
@ns_predictions.response(400, "model_id 가 없거나 틀렸습니다")
@ns_predictions.response(404, "그 ID 의 이미지가 없습니다")
@ns_predictions.response(409, "Memory Bank 가 있는 학습 완료 모델이 아닙니다")
class PredictionItem(Resource):
    @ns_predictions.doc("예측 보기")
    @ns_predictions.marshal_with(prediction_model)
    def get(self, sample_id):
        """CNN / Memory Bank(k-NN) / 결합 예측을 M1 전(before)과 후(after)로 돌려준다"""
        m = db.session.get(TrainedModel, request.args.get("model_id", ""))
        if m is None:
            ns_predictions.abort(400, "?model_id= 가 없거나 존재하지 않는 모델입니다")
        if m.deletion_request_id is None or job_status(m.job_id) != "succeeded":
            ns_predictions.abort(
                409, "학습이 끝나고 Memory Bank 가 있는 모델만 예측할 수 있습니다"
            )
        parsed = parse_sample_id(sample_id)
        try:
            exists = parsed is not None and 0 <= parsed[2] < len(
                load_source(parsed[0], parsed[1])
            )
        except PipelineError as e:
            abort_pipeline(ns_predictions, e)
        split = db.session.get(Split, m.split_id)
        if not exists or parsed[0] != split.dataset_id:
            ns_predictions.abort(
                404,
                f"{sample_id} 이미지가 없습니다 (이 모델의 데이터셋: {split.dataset_id})",
            )

        net = cnn.load(model_dir(m.model_id) / "base.pt")
        cnn_probs, feats = cnn.predict(net, load_images([sample_id]))
        original = memory_bank.load(bank_path(m.model_id))
        role = dict(zip(original["ids"], original["roles"])).get(sample_id)

        def pack(p):
            return {"probs": [round(float(v), 4) for v in p], "pred": int(np.argmax(p))}

        def state(bank):
            knn_probs, neighbors = memory_bank.knn(bank, feats[0], sample_id)
            return {
                "cnn": pack(cnn_probs[0]),
                "knn": {
                    **pack(knn_probs),
                    "neighbors": [
                        {
                            "sample_id": n["image_id"],
                            "label": n["label"],
                            "role": n["role"],
                            "distance": n["distance"],
                        }
                        for n in neighbors
                    ],
                },
                "combined": pack(memory_bank.combine(cnn_probs[0], knn_probs)),
            }

        after_path = bank_path(m.model_id, after_m1=True)
        label = known_labels(PROJECT_ROOT / split.data_dir, split.dataset_id).get(
            sample_id
        )
        class_names = DATASETS[split.dataset_id]["class_names"]
        return {
            "schema_version": SCHEMA_VERSION,
            "sample_id": sample_id,
            "model_id": m.model_id,
            "label": label,
            "label_name": class_names[label] if label is not None else None,
            "role": role,
            "class_names": class_names,
            "before": state(original),
            "after": (
                state(memory_bank.load(after_path)) if after_path.is_file() else None
            ),
        }


# ======================================================= Step 3: 학습 이력 실험 (#9, #10, #13~#15)
# 계산은 history.py (Flask 없음), 여기서는 데이터를 모아 넘기고 결과 파일을 읽어 응답합니다.
# artifacts/experiments/<experiment_id>/
#   checkpoints/<조건>_step<NNN>.pt  모델 + Optimizer + 난수 상태 (Step 0, 40, 100, 160, 200)
#   batches.npz                       B_core / B_fill / E / retain 배치 (sample_id)
#   exposure_log.csv                  조건·Step 마다 학습한 sample_id 와 순서 (노출 로그)
#   predictions.npz                   샘플별 클래스 확률 (CNN, Memory Bank, 조건·Step·방법별)
#   history.json / metrics.json       GET .../history, GET .../metrics 응답 내용
FINAL_STEP = history.CHECKPOINT_STEPS[-1]
MIA_CAP_PER_CLASS = {
    "S1": None,
    "S2": 200,
}  # 명세서 10.3: S2 는 Episode 200 + Public Test 200


def experiment_dir(experiment_id):
    return ARTIFACTS_DIR / "experiments" / experiment_id


def prepare_base_for_experiment(split, req, run_mode):
    """Base 모델과 작업을 준비합니다. 호출자가 실험 기록과 함께 커밋합니다."""
    config = {**DEFAULT_TRAIN_CONFIG, "seed": split.seed}
    if run_mode == "mock":
        config["epochs"] = 1  # 빠른 확인용
    m = TrainedModel(
        model_id=new_id("model"),
        job_id=new_id("job"),
        split_id=split.split_id,
        deletion_request_id=req.deletion_request_id,
        config=config,
    )
    db.session.add(m)
    db.session.add(Job(job_id=m.job_id, operation="train_base", target_id=m.model_id))
    return m


def check_base_model(namespace, model_id, req):
    m = db.session.get(TrainedModel, model_id)
    if m is None:
        namespace.abort(400, f"{model_id} 모델이 없습니다")
    if m.deletion_request_id != req.deletion_request_id:
        namespace.abort(
            400, f"{model_id} 는 {req.deletion_request_id} 로 학습한 모델이 아닙니다"
        )
    if job_status(m.job_id) == "failed":
        namespace.abort(409, f"{model_id} 학습이 실패했습니다")
    return m


def experiment_context_values(e):
    """백그라운드 작업에 넘길 값 (DB 행이 아니라 값만)."""
    split = db.session.get(Split, e.split_id)
    req = db.session.get(DeletionRequest, e.deletion_request_id)
    return {
        "model_id": e.config["model_id"],
        "data_dir": split.data_dir,
        "dataset_id": split.dataset_id,
        "deletion_request_id": req.deletion_request_id,
        "scenario": req.scenario,
        "config": e.config,
    }


def build_context(v):
    """실험에 필요한 이미지, 평가 집합, Memory Bank(k-NN) 확률을 준비합니다.

    평가 집합 (모든 조건·방법에 같은 집합, 명세서 Step 3 프로토콜)
      forget: Episode 500장 / retain: Memory Bank 의 Base 1,000장 / test: Public Test 2,000장
    k-NN 은 Base Checkpoint 특징으로 계산하므로 (6.2: 특징 추출기 고정) 학습 중에 바뀌지 않습니다.
    """
    data_dir = PROJECT_ROOT / v["data_dir"]
    train_ids, train_labels = split_samples(data_dir, v["dataset_id"], "train")
    label_of = dict(zip(train_ids, train_labels.tolist()))
    ep_ids = episode_ids(data_dir, v["deletion_request_id"])
    ep_set = set(ep_ids)
    base_ids = [s for s in train_ids if s not in ep_set]
    images = load_images(train_ids)
    index = {s: i for i, s in enumerate(train_ids)}

    bank = memory_bank.load(bank_path(v["model_id"]))
    keep = bank["roles"] == "base"
    bank_del = {
        k: bank[k][keep] for k in ("ids", "labels", "roles", "features")
    }  # M1 뒤의 Bank
    retain_ids = [str(i) for i in bank_del["ids"]]
    test_ids, test_labels = split_samples(data_dir, v["dataset_id"], "public_test")
    val_ids, val_labels = split_samples(
        data_dir, v["dataset_id"], "validation"
    )  # Step 4

    subsets = {}
    for name, ids in (("forget", ep_ids), ("retain", retain_ids)):
        subsets[name] = (
            ids,
            np.array([label_of[s] for s in ids]),
            images[[index[s] for s in ids]],
        )
    subsets["test"] = (test_ids, test_labels, load_images(test_ids))

    base_path = model_dir(v["model_id"]) / "base.pt"
    started = time.perf_counter()
    base_net = cnn.load(base_path)
    knn = {"orig": {}, "del": {}}
    for name, (ids, _, imgs) in subsets.items():
        _, feats = cnn.predict(base_net, imgs)
        knn["orig"][name] = np.stack(
            [memory_bank.knn(bank, feats[i], ids[i])[0] for i in range(len(ids))]
        )
        knn["del"][name] = np.stack(
            [memory_bank.knn(bank_del, feats[i], ids[i])[0] for i in range(len(ids))]
        )
    return {
        "base_path": base_path,
        "base_ids": base_ids,
        "episode_ids": ep_ids,
        "store": history.ImageStore(train_ids, images, train_labels),
        "subsets": subsets,
        "knn": knn,
        "bank_seconds": round(time.perf_counter() - started, 3),
        # Step 4: Fine-tuning 조기 종료는 Validation 으로만 판단합니다 (improve.fine_tune)
        "validation": (val_ids, val_labels, load_images(val_ids)),
        "mia_pairs": history.mia_pairs(
            subsets["forget"][1],
            subsets["test"][1],
            v["config"]["seed"],
            MIA_CAP_PER_CLASS.get(v["scenario"]),
        ),
    }


def cnn_probs(model, ctx):
    return {
        name: cnn.predict(model, imgs)[0]
        for name, (_, _, imgs) in ctx["subsets"].items()
    }


def evaluate_state(ctx, cnn_p, bank_kind, ref_cnn=None):
    """한 상태(모델 + Memory Bank)의 지표. 기본값은 결합 예측, cnn 에는 CNN 만의 값.

    Reference 의 결합 예측은 Episode 가 없는 Memory Bank(del)로 계산합니다 (Reference 는 Episode 를 본 적 없음).
    """
    out = {"accuracy": {}, "loss": {}, "gap": {}, "cnn": {"accuracy": {}, "gap": {}}}
    comb = {}
    for s in history.SUBSETS:
        labels = ctx["subsets"][s][1]
        comb[s] = memory_bank.combine(cnn_p[s], ctx["knn"][bank_kind][s])
        out["accuracy"][s] = history.accuracy(comb[s], labels)
        out["loss"][s] = history.mean_loss(comb[s], labels)
        out["cnn"]["accuracy"][s] = history.accuracy(cnn_p[s], labels)
        if ref_cnn is None:
            out["gap"][s] = out["cnn"]["gap"][s] = None
        else:
            ref = memory_bank.combine(ref_cnn[s], ctx["knn"]["del"][s])
            out["gap"][s] = history.mean_gap(comb[s], ref)
            out["cnn"]["gap"][s] = history.mean_gap(cnn_p[s], ref_cnn[s])
    test_labels = ctx["subsets"]["test"][1]
    forget_labels = ctx["subsets"]["forget"][1]
    out["class_accuracy"] = history.class_accuracy(comb["test"], test_labels)
    out["mia"] = history.mia(
        comb["forget"], forget_labels, comb["test"], test_labels, ctx["mia_pairs"]
    )
    out["cnn"]["mia_auc"] = history.mia(
        cnn_p["forget"], forget_labels, cnn_p["test"], test_labels, ctx["mia_pairs"]
    )["auc"]
    return out


def history_point(step, state):
    """GET .../history 의 points 한 개. loss 는 retain(Base) 집합의 CNN Cross-Entropy 입니다."""
    return {
        "step": step,
        "loss": state["cnn_loss_retain"],
        "forget_acc": state["accuracy"]["forget"],
        "retain_acc": state["accuracy"]["retain"],
        "test_acc": state["accuracy"]["test"],
        "gap_forget": state["gap"]["forget"],
        "gap_retain": state["gap"]["retain"],
        "gap_test": state["gap"]["test"],
        "cnn": {
            "forget_acc": state["cnn"]["accuracy"]["forget"],
            "retain_acc": state["cnn"]["accuracy"]["retain"],
            "test_acc": state["cnn"]["accuracy"]["test"],
            "gap_forget": state["cnn"]["gap"]["forget"],
            "gap_retain": state["cnn"]["gap"]["retain"],
            "gap_test": state["cnn"]["gap"]["test"],
        },
    }


def make_row(
    ctx, hist, method, state, m0_gap, cost, rollback_check=None, run_id=None, extra=None
):
    """GET .../metrics 의 rows 한 줄. gap_reduction = Gap(M0) − Gap(방법) (양수면 Reference 에 가까워짐)."""
    return {
        "run_id": run_id,
        "history": hist,
        "method": method,
        "reference": history.REFERENCE_OF[hist],
        "accuracy": state["accuracy"],
        "loss": state["loss"],
        "class_accuracy": state["class_accuracy"],
        "gap": state["gap"],
        "gap_reduction": {
            s: round(m0_gap[s] - state["gap"][s], 4) for s in history.SUBSETS
        },
        "mia": state["mia"],
        "cnn": state["cnn"],
        "cost": cost,
        "rollback_check": rollback_check,
        **(extra or {}),
    }


def run_method(ctx, exp_out, hist, method, config, final_probs):
    """Early 또는 Late 모델에 M1 / M2 / M3 를 실행합니다. (CNN 확률, 비용, rollback_check, 추가 값, 저장할 확률)."""
    ckpt_dir = exp_out / "checkpoints"
    ref = history.REFERENCE_OF[hist]
    seed = config["seed"]
    batches = dict(np.load(exp_out / "batches.npz"))
    saved, extra, rollback_check = {}, {}, None
    if method == "M1":  # CNN 은 그대로, Memory Bank 에서 Episode 만 삭제
        probs = final_probs[hist]
        cost = {
            "seconds": ctx["bank_seconds"],
            "gradient_updates": 0,
            "checkpoint_bytes": 0,
        }
    elif method == "M2":  # Retain Fine-tuning (Reference 도 같은 추가 학습)
        # Step 4: 개선 설정(ft_layers, ft_retain, ft_early_stopping)이 없으면 history.fine_tune 과 같습니다
        model, c = improve.fine_tune(
            ckpt_dir / f"{hist}_step{FINAL_STEP:03d}.pt",
            batches,
            ctx["store"],
            config,
            seed,
            ctx.get("validation"),
        )
        ref_model, _ = improve.fine_tune(
            ckpt_dir / f"{ref}_step{FINAL_STEP:03d}.pt",
            batches,
            ctx["store"],
            config,
            seed,
            ctx.get("validation"),
        )
        probs, ref_probs = cnn_probs(model, ctx), cnn_probs(ref_model, ctx)
        saved.update({f"ref_ft_{s}": ref_probs[s] for s in history.SUBSETS})
        extra["gap_vs_reference_ft"] = evaluate_state(ctx, probs, "del", ref_probs)[
            "gap"
        ]
        cost = {**c, "checkpoint_bytes": 0}
    elif method == "M4":  # Unlearning 개선: 노출 시점별 Retain Fine-tuning (m4.py)
        return m4_api.run_m4_method(ctx, exp_out, hist, config, final_probs)
    else:  # M3 Rollback + Replay
        model, c = history.rollback_replay(
            hist, ckpt_dir, ctx["base_path"], batches, ctx["store"], config, seed
        )
        probs = cnn_probs(model, ctx)
        restored = ckpt_dir / f"{hist}_step{c['restored_step']:03d}.pt"
        diff = max(
            float(np.abs(probs[s] - final_probs[ref][s]).max()) for s in history.SUBSETS
        )
        tol = config["rollback_tolerance"]
        rollback_check = {
            "max_abs_diff": diff,
            "tolerance": tol,
            "passed": diff <= tol,
            "restored_step": c["restored_step"],
        }
        cost = {
            "seconds": c["seconds"],
            "gradient_updates": c["gradient_updates"],
            "checkpoint_bytes": restored.stat().st_size,
        }
    return probs, cost, rollback_check, extra, saved


def experiment_work(experiment_id, v):
    """백그라운드에서 실행할 실험 전체."""

    def work(report):
        model = db.session.get(TrainedModel, v["model_id"])
        if job_status(model.job_id) != "succeeded":
            raise RuntimeError(
                f"Base 모델 {v['model_id']} 학습이 끝나지 않았습니다 ({job_status(model.job_id)})"
            )
        config = v["config"]
        out = experiment_dir(experiment_id)
        ckpt_dir = out / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        report("loading_data", 0.02, "이미지와 Memory Bank 준비")
        ctx = build_context(v)
        batches = history.make_batches(
            ctx["base_ids"], ctx["episode_ids"], config["seed"], config
        )
        np.savez(out / "batches.npz", **batches)
        history.write_exposure_log(out / "exposure_log.csv", batches)

        # 1) Early / Late / R_early / R_late 학습 + Checkpoint 마다 평가용 확률 저장
        step_probs, run_info, step0_hash = {}, {}, {}
        for i, cond in enumerate(history.SCHEDULES):
            report("training", 0.05 + 0.6 * i / 4, f"{cond} 학습 ({FINAL_STEP} Step)")
            step_probs[cond] = {}
            eval_seconds = [0.0]

            def on_checkpoint(step, m, cond=cond, eval_seconds=eval_seconds):
                t = time.perf_counter()
                step_probs[cond][step] = cnn_probs(m, ctx)
                if step == 0:
                    step0_hash[cond] = history.state_hash(m)
                eval_seconds[0] += time.perf_counter() - t

            _, checkpoints, cost = history.run_condition(
                cond,
                ctx["base_path"],
                batches,
                ctx["store"],
                config,
                config["seed"],
                ckpt_dir,
                on_checkpoint,
            )
            cost["seconds"] = round(
                cost["seconds"] - eval_seconds[0], 3
            )  # 평가 시간은 빼고 학습 시간만
            run_info[cond] = {
                "checkpoints": checkpoints,
                "cost": cost,
                "eval_seconds": round(eval_seconds[0], 3),
            }

        # 2) Step 별 지표 (학습 타임라인)
        report("evaluate", 0.68, "Step 별 지표 계산")
        runs = []
        for cond in history.SCHEDULES:
            ref = history.REFERENCE_OF.get(cond)
            points = []
            for step in history.CHECKPOINT_STEPS:
                p = step_probs[cond][step]
                state = evaluate_state(
                    ctx,
                    p,
                    "orig" if ref else "del",
                    step_probs[ref][step] if ref else None,
                )
                state["cnn_loss_retain"] = history.mean_loss(
                    p["retain"], ctx["subsets"]["retain"][1]
                )
                points.append(history_point(step, state))
            runs.append(
                {
                    "run": cond,
                    "reference": ref,
                    "segments": history.segments(cond, batches),
                    "points": points,
                    "checkpoints": [
                        {
                            "step": c["step"],
                            "size_bytes": c["size_bytes"],
                            "path": rel_path(c["path"]),
                        }
                        for c in run_info[cond]["checkpoints"]
                    ],
                    "cost": run_info[cond]["cost"],
                    "episode_exposure": summarize_exposure(
                        cond, batches, ctx["episode_ids"]
                    ),
                }
            )

        # 3) Unlearning M0~M3 (Early, Late 각각)
        final = {cond: step_probs[cond][FINAL_STEP] for cond in history.SCHEDULES}
        rows, saved = [], {}
        methods = ("M1", "M2", "M3") + (
            ("M4",) if config.get("m4") else ()
        )  # M4 는 Unlearning 방법 ID 가 있을 때만
        for j, hist in enumerate(("early", "late")):
            ref_p = final[history.REFERENCE_OF[hist]]
            m0 = evaluate_state(ctx, final[hist], "orig", ref_p)
            rows.append(
                make_row(ctx, hist, "M0", m0, m0["gap"], run_info[hist]["cost"])
            )
            for k, method in enumerate(methods):
                report(
                    "unlearning",
                    0.7 + 0.28 * (j * len(methods) + k) / (2 * len(methods)),
                    f"{hist} · {method}",
                )
                probs, cost, rb, extra, more = run_method(
                    ctx, out, hist, method, config, final
                )
                state = evaluate_state(ctx, probs, "del", ref_p)
                rows.append(
                    make_row(ctx, hist, method, state, m0["gap"], cost, rb, extra=extra)
                )
                if method != "M1":
                    saved.update(
                        {f"cnn_{hist}_{method}_{s}": probs[s] for s in history.SUBSETS}
                    )
                saved.update({f"{hist}_{method}_{k2}": v2 for k2, v2 in more.items()})

        # 4) 샘플별 확률 저장 (명세서 Step 3: 샘플별 클래스 확률, 개별 이미지 예측 원자료)
        for s, (ids, labels, _) in ctx["subsets"].items():
            saved[f"{s}_ids"] = np.array(ids)
            saved[f"{s}_labels"] = labels
            saved[f"knn_orig_{s}"] = ctx["knn"]["orig"][s]
            saved[f"knn_del_{s}"] = ctx["knn"]["del"][s]
            for cond in history.SCHEDULES:
                for step in history.CHECKPOINT_STEPS:
                    saved[f"cnn_{cond}_step{step:03d}_{s}"] = step_probs[cond][step][s]
        np.savez_compressed(out / "predictions.npz", **saved)

        checks = history.protocol_checks(
            batches,
            ctx["episode_ids"],
            history.state_hash(history.load_model(ctx["base_path"])),
            step0_hash,
            [c["path"] for cond in run_info for c in run_info[cond]["checkpoints"]],
        )
        checks["same_eval_sets"] = True  # 모든 조건·방법을 ctx["subsets"] 하나로 평가
        checks["rollback_matches_reference"] = {
            r["history"]: r["rollback_check"]["passed"]
            for r in rows
            if r["rollback_check"]
        }

        (out / "history.json").write_text(
            json.dumps(
                {
                    "checkpoint_steps": list(history.CHECKPOINT_STEPS),
                    # recompute.py 가 MIA 쌍을 다시 뽑을 때 씁니다 (지표 재계산 검증)
                    "seed": config["seed"],
                    "scenario": v["scenario"],
                    "dataset_id": v["dataset_id"],
                    "runs": runs,
                },
                ensure_ascii=False,
            )
        )
        (out / "metrics.json").write_text(
            json.dumps({"rows": rows}, ensure_ascii=False)
        )
        return {
            "experiment_id": experiment_id,
            "checks": checks,
            "cost": {
                "memory_bank_seconds": ctx["bank_seconds"],
                "eval_seconds": round(
                    sum(r["eval_seconds"] for r in run_info.values()), 3
                ),
                "training": {c: r["cost"] for c, r in run_info.items()},
            },
            "eval_sets": {s: len(ctx["subsets"][s][0]) for s in history.SUBSETS},
            "mia_pairs": {
                "members": int(len(ctx["mia_pairs"][0])),
                "nonmembers": int(len(ctx["mia_pairs"][1])),
            },
            "files": {
                name: rel_path(out / name)
                for name in (
                    "checkpoints",
                    "batches.npz",
                    "exposure_log.csv",
                    "predictions.npz",
                    "history.json",
                    "metrics.json",
                )
            },
        }

    return work


def summarize_exposure(cond, batches, ep_ids):
    """Episode 이미지들이 몇 번째 Step 에 학습되었는지 요약."""
    exp = history.episode_exposure(cond, batches, ep_ids)
    used = [e for e in exp.values() if e["count"]]
    return {
        "episode_uses_total": sum(e["count"] for e in exp.values()),
        "uses_per_episode": sorted({e["count"] for e in exp.values()}),
        "first_step": min((e["first_step"] for e in used), default=None),
        "last_step": max((e["last_step"] for e in used), default=None),
    }


def experiment_method_work(run_id, experiment_id, v, hist, method):
    """(POST /api/unlearning + experiment_id) 끝난 실험에 M1~M3 를 다시(설정을 바꿔) 실행합니다."""

    def work(report):
        exp_out = experiment_dir(experiment_id)
        report("loading_data", 0.05, "이미지와 Memory Bank 준비")
        ctx = build_context(v)
        pred = np.load(exp_out / "predictions.npz")
        final = {
            c: {s: pred[f"cnn_{c}_step{FINAL_STEP:03d}_{s}"] for s in history.SUBSETS}
            for c in history.SCHEDULES
        }
        ref_p = final[history.REFERENCE_OF[hist]]
        report("unlearning", 0.3, f"{hist} · {method}")
        m0 = evaluate_state(ctx, final[hist], "orig", ref_p)
        probs, cost, rb, extra, more = run_method(
            ctx, exp_out, hist, method, v["config"], final
        )
        row = make_row(
            ctx,
            hist,
            method,
            evaluate_state(ctx, probs, "del", ref_p),
            m0["gap"],
            cost,
            rb,
            run_id=run_id,
            extra={**extra, "config": v["config"]},
        )
        out = ARTIFACTS_DIR / "unlearning" / run_id
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out / "predictions.npz",
            **{f"cnn_{s}": probs[s] for s in history.SUBSETS},
            **more,
        )
        (out / "row.json").write_text(json.dumps(row, ensure_ascii=False))
        return {
            "run_id": run_id,
            "experiment_id": experiment_id,
            "history": hist,
            "method": method,
            "row": {
                k: row[k]
                for k in ("accuracy", "gap", "gap_reduction", "cost", "rollback_check")
            },
            "files": {
                "row": rel_path(out / "row.json"),
                "predictions": rel_path(out / "predictions.npz"),
            },
        }

    return work


def start_experiment_unlearning(payload):
    e = db.session.get(Experiment, payload["experiment_id"])
    if e is None:
        ns_unlearning.abort(400, f"{payload['experiment_id']} 실험이 없습니다")
    if job_status(e.job_id) != "succeeded":
        ns_unlearning.abort(409, "실험이 끝난 뒤에 실행할 수 있습니다")
    if payload.get("history") not in ("early", "late"):
        ns_unlearning.abort(400, "history 에 early 또는 late 를 넣으십시오")
    config = {**e.config, **(payload.get("config") or {})}
    try:  # Step 4: Fine-tuning 개선 설정 확인
        improve.check_unlearning_config(config)
        if payload["method"] == "M4":  # Unlearning 개선: 방법 ID 의 설정을 복사
            m4_api.prepare_config(config, require=True)
    except ValueError as err:
        ns_unlearning.abort(400, str(err))
    run = ExperimentRun(
        run_id=new_id("unl"),
        job_id=new_id("job"),
        experiment_id=e.experiment_id,
        history=payload["history"],
        method=payload["method"],
        config=config,
    )
    db.session.add(run)
    db.session.add(Job(job_id=run.job_id, operation="unlearning", target_id=run.run_id))
    db.session.commit()
    v = {**experiment_context_values(e), "config": config}
    start_job(
        run.job_id,
        experiment_method_work(run.run_id, e.experiment_id, v, run.history, run.method),
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "unlearning_id": run.run_id,
        "job_id": run.job_id,
        "model_id": config["model_id"],
        "experiment_id": e.experiment_id,
        "history": run.history,
        "method": run.method,
        "status": job_status(run.job_id),
        "created_at": run.created_at,
    }


def get_finished_experiment_or_abort(experiment_id):
    e = db.session.get(Experiment, experiment_id)
    if e is None:
        ns_experiments.abort(404, f"{experiment_id} 실험이 없습니다")
    status = job_status(e.job_id)
    if (
        status != "succeeded"
        or not (experiment_dir(experiment_id) / "metrics.json").is_file()
    ):
        ns_experiments.abort(409, f"실험이 아직 끝나지 않았습니다 (status: {status})")
    return e


segment_model = api.model(
    "Segment",
    {
        "start": fields.Integer(description="시작 Step (포함)", example=0),
        "end": fields.Integer(description="끝 Step (미포함)", example=40),
        "batch_set": fields.String(description="E / B_core / B_fill", example="E"),
    },
)
point_model = api.model(
    "HistoryPoint",
    {
        "step": fields.Integer(example=40),
        "loss": fields.Float(
            description="retain(Base) 집합의 CNN Cross-Entropy", example=1.21
        ),
        "forget_acc": fields.Float(description="결합 예측 정확도 (0~1)", example=0.62),
        "retain_acc": fields.Float(example=0.58),
        "test_acc": fields.Float(example=0.51),
        "gap_forget": fields.Float(
            description="대응 Reference 와의 평균 Prediction Gap. Reference 자신은 null"
        ),
        "gap_retain": fields.Float(),
        "gap_test": fields.Float(),
        "cnn": fields.Raw(description="같은 값을 CNN 예측만으로 계산"),
    },
)
run_model = api.model(
    "HistoryRun",
    {
        "run": fields.String(
            description="early / late / r_early / r_late", example="early"
        ),
        "reference": fields.String(
            description="비교할 Reference. Reference 자신은 null", example="r_early"
        ),
        "segments": fields.List(
            fields.Nested(segment_model), description="학습 구간 (타임라인)"
        ),
        "points": fields.List(
            fields.Nested(point_model), description="Checkpoint Step 별 지표"
        ),
        "checkpoints": fields.Raw(description="[{step, size_bytes, path}]"),
        "cost": fields.Raw(description="{seconds, gradient_updates, checkpoint_bytes}"),
        "episode_exposure": fields.Raw(
            description="Episode 사용 횟수·처음/마지막 Step"
        ),
    },
)
history_model = api.model(
    "ExperimentHistory",
    {
        "schema_version": fields.String(example=SCHEMA_VERSION),
        "experiment_id": fields.String(example="exp_3f2a..."),
        "checkpoint_steps": fields.List(
            fields.Integer, example=list(history.CHECKPOINT_STEPS)
        ),
        "runs": fields.List(fields.Nested(run_model)),
        "exposure_log": fields.String(
            description="Step 별 학습 sample_id 전체 (CSV 파일 위치)"
        ),
    },
)
metrics_model = api.model(
    "ExperimentMetrics",
    {
        "schema_version": fields.String(example=SCHEMA_VERSION),
        "experiment_id": fields.String(example="exp_3f2a..."),
        "class_names": fields.List(fields.String),
        "model_tag": fields.String(
            description="Step 4: Base 모델 구분 B1(기본) / B2(개선)", example="B1"
        ),
        "rows": fields.Raw(
            description="[{run_id, history, method, reference, accuracy, loss, class_accuracy, gap, "
            "gap_reduction, mia{auc,fpr,tpr}, cnn, cost, rollback_check, "
            "model_tag(B1/B2, 개선 Fine-tuning 은 B3)}]"
        ),
    },
)
sample_item_model = api.model(
    "ExperimentSample",
    {
        "sample_id": fields.String(example="cifar10_train_000123"),
        "label": fields.Integer(example=3),
        "pred_before": fields.Integer(description="M0 결합 예측 클래스"),
        "pred_after": fields.Integer(description="방법 적용 후 결합 예측 클래스"),
        "gap_before": fields.Float(description="M0 와 Reference 의 Gap"),
        "gap_after": fields.Float(description="방법 적용 후 Reference 와의 Gap"),
        "gap_change": fields.Float(description="gap_after − gap_before (음수 = 개선)"),
        "probs_before": fields.List(fields.Float),
        "probs_after": fields.List(fields.Float),
        "probs_reference": fields.List(fields.Float),
    },
)
samples_page_model = api.model(
    "ExperimentSamplePage",
    {
        "schema_version": fields.String(example=SCHEMA_VERSION),
        "experiment_id": fields.String(),
        "history": fields.String(example="early"),
        "method": fields.String(example="M2"),
        "run_id": fields.String(
            description="POST /api/unlearning 로 다시 실행한 결과를 볼 때"
        ),
        "subset": fields.String(example="forget"),
        "items": fields.List(fields.Nested(sample_item_model)),
        "total": fields.Integer(example=500),
        "limit": fields.Integer(example=50),
        "offset": fields.Integer(example=0),
    },
)


@ns_experiments.route("/<string:experiment_id>/history")
@ns_experiments.param("experiment_id", "실험 ID (exp_...)")
@ns_experiments.response(404, "그 ID 의 실험이 없습니다")
@ns_experiments.response(409, "실험이 아직 끝나지 않았습니다")
class ExperimentHistory(Resource):
    @ns_experiments.doc("학습 이력 보기")
    @ns_experiments.marshal_with(history_model)
    def get(self, experiment_id):
        """Early/Late/Reference 의 학습 구간, Checkpoint, Step 별 Loss·Accuracy·Prediction Gap 을 돌려준다"""
        get_finished_experiment_or_abort(experiment_id)
        out = experiment_dir(experiment_id)
        data = json.loads((out / "history.json").read_text())
        return {
            "schema_version": SCHEMA_VERSION,
            "experiment_id": experiment_id,
            **data,
            "exposure_log": rel_path(out / "exposure_log.csv"),
        }


@ns_experiments.route("/<string:experiment_id>/metrics")
@ns_experiments.param("experiment_id", "실험 ID (exp_...)")
@ns_experiments.response(404, "그 ID 의 실험이 없습니다")
@ns_experiments.response(409, "실험이 아직 끝나지 않았습니다")
class ExperimentMetrics(Resource):
    @ns_experiments.doc("방법별 지표 보기")
    @ns_experiments.marshal_with(metrics_model)
    def get(self, experiment_id):
        """Early/Late × M0~M3 의 Accuracy, Loss, Prediction Gap, MIA, 비용을 돌려준다

        POST /api/unlearning 으로 다시 실행해 끝난 결과도 run_id 와 함께 뒤에 붙습니다.
        """
        e = get_finished_experiment_or_abort(experiment_id)
        rows = json.loads((experiment_dir(experiment_id) / "metrics.json").read_text())[
            "rows"
        ]
        for run in ExperimentRun.query.filter_by(experiment_id=experiment_id).order_by(
            ExperimentRun.created_at
        ):
            row_file = ARTIFACTS_DIR / "unlearning" / run.run_id / "row.json"
            if job_status(run.job_id) == "succeeded" and row_file.is_file():
                rows.append(json.loads(row_file.read_text()))
        split = db.session.get(Split, e.split_id)
        base = db.session.get(
            TrainedModel, e.config.get("model_id")
        )  # Step 4: B1/B2/B3 표시
        return {
            "schema_version": SCHEMA_VERSION,
            "experiment_id": experiment_id,
            "class_names": DATASETS[split.dataset_id]["class_names"],
            "model_tag": improve.model_tag(base.config if base else {}),
            "rows": improve.tag_rows(rows, base.config if base else {}),
        }


SAMPLE_SORTS = (
    "gap_change",
    "-gap_change",
    "gap_after",
    "-gap_after",
    "gap_before",
    "-gap_before",
    "sample_id",
)


@ns_experiments.route("/<string:experiment_id>/samples")
@ns_experiments.param("experiment_id", "실험 ID (exp_...)")
@ns_experiments.param("history", "early / late (기본 early)", _in="query")
@ns_experiments.param(
    "method",
    "M0 / M1 / M2 / M3 / M4 (기본 M0. M4 는 Unlearning 방법 ID 로 실험한 경우)",
    _in="query",
)
@ns_experiments.param(
    "run_id",
    "POST /api/unlearning 로 다시 실행한 결과 (unl_...). 주면 history·method 는 그 실행의 값",
    _in="query",
)
@ns_experiments.param("subset", "forget / retain / test (기본 forget)", _in="query")
@ns_experiments.param(
    "sort",
    "gap_change (Gap 이 많이 준 순) / -gap_change (많이 는 순) / gap_after / -gap_after "
    "(Reference 와 가장 다른 순) / gap_before / -gap_before / sample_id",
    _in="query",
)
@ns_experiments.param("limit", "한 번에 볼 개수 (기본 50, 최대 500)", _in="query")
@ns_experiments.param("offset", "건너뛸 개수 (기본 0)", _in="query")
@ns_experiments.response(400, "쿼리 값이 틀렸습니다")
@ns_experiments.response(404, "그 ID 의 실험이 없습니다")
@ns_experiments.response(409, "실험이 아직 끝나지 않았습니다")
class ExperimentSamples(Resource):
    @ns_experiments.doc("이미지별 예측 보기")
    @ns_experiments.marshal_with(samples_page_model)
    def get(self, experiment_id):
        """이미지별 방법 적용 전(M0)·후 예측과 Reference 와의 Prediction Gap 을 돌려준다 (정렬·페이지)"""
        get_finished_experiment_or_abort(experiment_id)
        args = request.args
        hist, method = args.get("history", "early"), args.get("method", "M0")
        subset, sort = args.get("subset", "forget"), args.get("sort", "gap_change")
        run_id = args.get("run_id") or None
        try:
            limit = min(max(int(args.get("limit", 50)), 1), 500)
            offset = max(int(args.get("offset", 0)), 0)
        except ValueError:
            ns_experiments.abort(400, "limit, offset 은 정수여야 합니다")
        run = None
        if run_id:
            run = db.session.get(ExperimentRun, run_id)
            if (
                run is None
                or run.experiment_id != experiment_id
                or job_status(run.job_id) != "succeeded"
            ):
                ns_experiments.abort(
                    400, f"{run_id} 는 이 실험에서 끝난 실행이 아닙니다"
                )
            hist, method = run.history, run.method
        if hist not in ("early", "late") or method not in (
            "M0",
            "M1",
            "M2",
            "M3",
            "M4",
        ):
            ns_experiments.abort(400, "history 는 early/late, method 는 M0~M4 입니다")
        if subset not in history.SUBSETS or sort not in SAMPLE_SORTS:
            ns_experiments.abort(
                400,
                f"subset 은 {history.SUBSETS}, sort 는 {SAMPLE_SORTS} 중 하나입니다",
            )

        pred = np.load(experiment_dir(experiment_id) / "predictions.npz")
        ids, labels = pred[f"{subset}_ids"].astype(str), pred[f"{subset}_labels"]
        knn_orig, knn_del = pred[f"knn_orig_{subset}"], pred[f"knn_del_{subset}"]
        before = memory_bank.combine(
            pred[f"cnn_{hist}_step{FINAL_STEP:03d}_{subset}"], knn_orig
        )
        ref = memory_bank.combine(
            pred[f"cnn_{history.REFERENCE_OF[hist]}_step{FINAL_STEP:03d}_{subset}"],
            knn_del,
        )
        if run is not None and method != "M1":
            cnn_after = np.load(
                ARTIFACTS_DIR / "unlearning" / run.run_id / "predictions.npz"
            )[f"cnn_{subset}"]
        elif method in ("M2", "M3", "M4"):
            cnn_after = pred[f"cnn_{hist}_{method}_{subset}"]
        else:
            cnn_after = pred[f"cnn_{hist}_step{FINAL_STEP:03d}_{subset}"]
        after = memory_bank.combine(cnn_after, knn_orig if method == "M0" else knn_del)

        gap_before = history.prediction_gap(before, ref)
        gap_after = history.prediction_gap(after, ref)
        change = gap_after - gap_before
        keys = {"gap_change": change, "gap_after": gap_after, "gap_before": gap_before}
        if sort == "sample_id":
            order = np.argsort(ids, kind="stable")
        else:
            order = np.argsort(keys[sort.lstrip("-")], kind="stable")
            if sort.startswith("-"):
                order = order[::-1]
        page = order[offset : offset + limit]

        def r4(a):
            return [round(float(x), 4) for x in a]

        items = [
            {
                "sample_id": ids[i],
                "label": int(labels[i]),
                "pred_before": int(before[i].argmax()),
                "pred_after": int(after[i].argmax()),
                "gap_before": round(float(gap_before[i]), 4),
                "gap_after": round(float(gap_after[i]), 4),
                "gap_change": round(float(change[i]), 4),
                "probs_before": r4(before[i]),
                "probs_after": r4(after[i]),
                "probs_reference": r4(ref[i]),
            }
            for i in page
        ]
        return {
            "schema_version": SCHEMA_VERSION,
            "experiment_id": experiment_id,
            "history": hist,
            "method": method,
            "run_id": run_id,
            "subset": subset,
            "items": items,
            "total": int(len(ids)),
            "limit": limit,
            "offset": offset,
        }


# ===================================================================== Step 4
# 모델 목록, B0 등록, B0~B3 비교 API 와 /improve 화면은 step4_api.py 에 있습니다.
import step4_api  # noqa: E402

step4_api.register(sys.modules[__name__])

# Unlearning 개선(M4 방법 만들기, /unlearning-improve)은 m4_api.py (+ m4.py) 에 있습니다.
import m4_api  # noqa: E402

m4_api.register(sys.modules[__name__])

# 저장소(닉네임 + 선택 목록)는 library_api.py 에 있습니다.
import library_api  # noqa: E402

LibraryItem, LibrarySplitNickname = library_api.register(sys.modules[__name__])

# 개별 이미지 및 실패 사례(V4, /cases)는 cases_api.py 에 있습니다.
import cases_api  # noqa: E402

cases_api.register(sys.modules[__name__])

# 최종 평가(V6, Holdout: 확정 → 정답 없이 예측 → 정답 대조, /holdout)는 holdout_api.py 에 있습니다.
import holdout_api  # noqa: E402

HoldoutFinalization = holdout_api.register(sys.modules[__name__])

# 내보내기(V6: 분할·정답·예측·설정 zip, /export)는 export_api.py 에 있습니다.
import export_api  # noqa: E402

export_api.register(sys.modules[__name__])

# 모델 → 그 모델로 돌린 실험 연결(읽기 전용, /improve 모델 비교)은 model_links_api.py 에 있습니다.
import model_links_api  # noqa: E402

model_links_api.register(sys.modules[__name__])

# Ablation(M4 의 요소별 효과 비교, /ablation)은 ablation_api.py (+ ablation.py) 에 있습니다.
import ablation_api  # noqa: E402

AblationRun = ablation_api.register(sys.modules[__name__])

# 실험 지표 내려받기(GET /api/experiments/{id}/export)는 experiment_export_api.py 에 있습니다.
import experiment_export_api  # noqa: E402

experiment_export_api.register(sys.modules[__name__])

# Holdout 정답 파일 올리기·교체(V6)와 Holdout 추가 평가(MIA)는 holdout_files_api.py / holdout_extra_api.py 에 있습니다.
import holdout_files_api  # noqa: E402

holdout_files_api.register(sys.modules[__name__])

import holdout_extra_api  # noqa: E402

holdout_extra_api.register(sys.modules[__name__])

# ===================================================================== endpoints
app.register_blueprint(api_bp)


with app.app_context():
    database_key = artifact_database_key()
    if artifact_cleanup.pending_directory(ARTIFACTS_DIR, database_key).is_dir():
        try:
            lock_job_records()
            recover_artifact_deletions(database_key)
        finally:
            db.session.rollback()


if __name__ == "__main__":
    app.run(debug=True)
