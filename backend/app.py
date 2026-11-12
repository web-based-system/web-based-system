@ -1,30 +1,91 @@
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
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, Blueprint, Response, render_template
from flask_sqlalchemy import SQLAlchemy
from flask_restx import Api, Resource, fields

# data_pipeline/ (A 담당 모듈)을 import 할 수 있게 경로에 추가합니다.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "data_pipeline"))
# data_pipeline 코드는 수정하지 않고, 이 파일이 그 코드와 산출물 형식에 맞춥니다.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "data_pipeline"))

import datasets  # noqa: E402
import deletions  # noqa: E402
import splits  # noqa: E402
import split_dataset  # noqa: E402  (분할 생성: python data_pipeline/split_dataset.py)
import create_episode  # noqa: E402  (삭제 요청 생성: python data_pipeline/create_episode.py)
from torchvision.datasets import CIFAR10, SVHN  # noqa: E402

SCHEMA_VERSION = "1.1"

app = Flask(__name__)
# ----------------------------------------------------------------- 데이터 파이프라인 규칙
# 아래 값들은 data_pipeline/ 코드에 고정되어 있는 규칙을 그대로 옮긴 것입니다.
DATA_DIR = Path(split_dataset.DATA_DIR)  # 프로젝트/data (파이프라인 기본 산출물 위치)
RAW_DIR = Path(split_dataset.RAW_DIR)  # 프로젝트/data/raw (load_dataset.py 가 내려받는 곳)
# 파이프라인 기본 산출물(data/)과 다른 시드를 API 로 만들 때 쓰는 위치
API_RUNS_DIR = DATA_DIR / "api_runs"

# 파이프라인에는 데이터 버전 개념이 없습니다. API 응답 형식 유지를 위해 v1 로 고정합니다.
DATASET_VERSION = "v1"
# create_episode.py / record_dataset.py 가 허용하는 시드
PIPELINE_SEEDS = (21, 42)
# create_episode.py 의 S2 는 클래스 3 에서 500장으로 고정입니다.
S2_TARGET_CLASS = 3
EPISODE_SIZE = 500

SPLIT_NAMES = ("train", "validation", "public_test", "holdout")
SPLIT_SIZES_PER_CLASS = {"train": 1000, "validation": 200, "public_test": 200, "holdout": 50}
SCENARIOS = {"S1": "Balanced Random", "S2": "Class-Concentrated"}

CIFAR10_CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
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
    "DATABASE_URL", "sqlite:///dataset_api.db"
    "DATABASE_URL", "sqlite:///pipeline_api.db"
)
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
# 404 에 "did you mean ...?" 라는 긴 안내가 따라붙는 것을 끕니다.
app.config["ERROR_404_HELP"] = False
# 한글을 우유 처럼 바꾸지 않고 그대로 내보냅니다.
# 한글을 그대로 내보냅니다.
app.config["RESTX_JSON"] = {"ensure_ascii": False}
db = SQLAlchemy(app)

@ -36,16 +97,337 @@ def utc_now():

def rel_path(path):
    """프로젝트 루트 기준 상대 경로 (응답에 절대 경로를 내보내지 않습니다)."""
    return os.path.relpath(path, PROJECT_ROOT).replace(os.sep, "/")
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
            return CIFAR10(root=str(RAW_DIR), train=(source_split == "train"), download=False)
        return SVHN(root=str(RAW_DIR), split=source_split, download=False)
    except RuntimeError as e:  # torchvision: Dataset not found or corrupted
        raise PipelineError(
            503, "data/raw 에 원본이 없습니다. 먼저 python data_pipeline/load_dataset.py 를 실행하십시오"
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
                {"class_id": c, "class_name": info["class_names"][c], "count": counts[c]}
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
    image, _ = ds[source_index]  # PIL 이미지 (split_dataset.py 의 Holdout 저장과 같은 방식)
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


def ensure_run(seed):
    """시드의 분할·삭제 요청 산출물이 있게 하고, 그 위치를 돌려줍니다."""
    if seed not in PIPELINE_SEEDS:
        raise PipelineError(
            400, f"데이터 파이프라인은 시드 {PIPELINE_SEEDS[0]} 또는 {PIPELINE_SEEDS[1]} 만 지원합니다"
        )
    data_dir = run_data_dir(seed)
    if data_dir == DATA_DIR:
        # 파이프라인 기본 산출물은 API 가 덮어쓰거나 추가하지 않습니다.
        if not (DATA_DIR / "forget_requests.csv").is_file():
            raise PipelineError(
                409, "data/forget_requests.csv 가 없습니다. 먼저 python data_pipeline/create_episode.py 를 실행하십시오"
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
            tmp.rename(data_dir)
        except RuntimeError as e:  # torchvision: 원본 없음
            raise PipelineError(
                503, "data/raw 에 원본이 없습니다. 먼저 python data_pipeline/load_dataset.py 를 실행하십시오"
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
    config = {"dataset_id": dataset_id, "seed": seed, "sizes_per_class": SPLIT_SIZES_PER_CLASS}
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
        "checks": {"duplicate_ids": len(ids) - len(set(ids)), "sizes_ok": bool(sizes_ok)},
    }


def train_rows(data_dir, dataset_id):
    """train_labels.csv 중 이 데이터셋의 행 (create_episode.py 가 쓰는 형태 그대로)."""
    return [
        r for r in read_csv(Path(data_dir) / "labeled" / "train_labels.csv")
        if r["dataset"] == dataset_id
    ]


def episode_ids(data_dir, request_id):
    """forget_requests.csv 에서 요청 하나의 Episode sample_id 목록."""
    return sorted(
        r["sample_id"]
        for r in read_csv(Path(data_dir) / "forget_requests.csv")
        if r["request_id"] == request_id
    )


def summarize_deletion(data_dir, dataset_id, seed, scenario, split_id):
    """forget_requests.csv 의 요청 하나를 Base/Episode 요약으로 만듭니다 (DB 에 저장할 값)."""
    num_classes = DATASETS[dataset_id]["num_classes"]
    # create_episode.py 의 요청 ID 규칙: {dataset}_seed{seed}_{scenario}
    request_id = f"{dataset_id}_seed{seed}_{scenario}"
    train = train_rows(data_dir, dataset_id)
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
    reproduced = create_episode.select_episode(train, scenario, seed) == episode_set

    config = {
        "dataset_id": dataset_id,
        "split_id": split_id,
        "scenario": scenario,
        "seed": seed,
        "target_class": S2_TARGET_CLASS if scenario == "S2" else None,
    }
    request_hash = sha256_json({"config": config, "episode_ids": episode})
    return {
        "deletion_request_id": request_id,
        "split_id": split_id,
        "scenario": scenario,
        "seed": seed,
        "target_class": config["target_class"],
        "request_hash": request_hash,
        "forget_requests_sha256": sha256_file(Path(data_dir) / "forget_requests.csv"),
        "base_count": len(base_set),
        "episode_count": len(episode_set),
        "base_class_counts": [base_counts[c] for c in range(num_classes)],
        "episode_class_counts": [episode_counts[c] for c in range(num_classes)],
        "checks": {
            "overlap_ids": len(base_set & episode_set),
            "union_equals_train": (base_set | episode_set) == train_ids,
            "episode_count_ok": len(episode) == EPISODE_SIZE and len(episode_set) == EPISODE_SIZE,
            "reproduced": reproduced,
        },
    }


# ----------------------------------------------------------------- DB
class Split(db.Model):
    """만든 분할 하나. sample_id 목록은 파일(data/{dataset_id}_{version}/splits/{split_id}/)에, 요약은 여기에 저장합니다."""
    """데이터셋 하나의 분할 요약. sample_id 목록은 파이프라인 산출물(data_dir)에 있습니다."""

    split_id = db.Column(db.String(40), primary_key=True)  # split_ + 해시 앞 16자
    dataset_id = db.Column(db.String(20), nullable=False)
    dataset_version = db.Column(db.String(20), nullable=False)
    seed = db.Column(db.Integer, nullable=False)
    data_dir = db.Column(db.String(200), nullable=False)  # 프로젝트 기준 산출물 폴더
    split_hash = db.Column(db.String(64), nullable=False)
    manifest_sha256 = db.Column(db.String(64), nullable=False)
    splits = db.Column(db.JSON, nullable=False)
@ -54,15 +436,15 @@ class Split(db.Model):


class DeletionRequest(db.Model):
    """삭제 요청 하나. Base/Episode sample_id 목록은 deletion_manifest.csv 에, 요약은 여기에 저장합니다."""
    """삭제 요청 하나. Episode sample_id 목록은 forget_requests.csv 에 있습니다."""

    deletion_request_id = db.Column(db.String(40), primary_key=True)  # del_ + 해시 앞 16자
    deletion_request_id = db.Column(db.String(40), primary_key=True)  # 예: cifar10_seed21_S1
    split_id = db.Column(db.String(40), db.ForeignKey("split.split_id"), nullable=False)
    scenario = db.Column(db.String(2), nullable=False)
    seed = db.Column(db.Integer, nullable=False)
    target_class = db.Column(db.Integer)  # S2 일 때만
    target_class = db.Column(db.Integer)  # S2 일 때만 (항상 3)
    request_hash = db.Column(db.String(64), nullable=False)
    deletion_manifest_sha256 = db.Column(db.String(64), nullable=False)
    forget_requests_sha256 = db.Column(db.String(64), nullable=False)
    base_count = db.Column(db.Integer, nullable=False)
    episode_count = db.Column(db.Integer, nullable=False)
    base_class_counts = db.Column(db.JSON, nullable=False)
@ -74,47 +456,42 @@ class DeletionRequest(db.Model):
with app.app_context():
    db.create_all()


# ----------------------------------------------------------------- 화면
@app.route("/")
def index():
    """Step 1 화면 (데이터 및 삭제 요청). 화면 안의 자바스크립트가 아래 /api 를 부릅니다."""
    return render_template("index.html")

# ----------------------------------------------------------------- API

# 전체 구조 설정
# Blueprint 로 한 번 감싸고 거기에 Api 를 붙입니다.
# ----------------------------------------------------------------- API
api_bp = Blueprint("api", __name__, url_prefix="/api")

api = Api(
    api_bp,
    version=SCHEMA_VERSION,
    title="Dataset API",
    description="CIFAR-10 / SVHN 데이터셋 정보, 분할, 삭제 요청 (팀 공통 개발 규격 v1.1)",
    description="CIFAR-10 / SVHN 데이터셋 정보, 분할, 삭제 요청 (data_pipeline 산출물 기반)",
    doc="/docs",  # 문서는 /api/docs 에 열립니다
)


#=====================================================================datasets
def abort_pipeline(namespace, error):
    namespace.abort(error.status, str(error))


# ===================================================================== datasets
ns = api.namespace("datasets", description="데이터셋 목록과 클래스별 개수")

"""주고받을 데이터의 모양들 : rest api에서 입력하거나 내보낼 때 사용되는 요소들을 정의한다."""
# 데이터셋을 나타내는 모델
dataset_model = api.model(
    "Dataset",
    {
        "dataset_id": fields.String(
            description="데이터셋 id. 주소에 씁니다", example="cifar10"
        ),
        "dataset_id": fields.String(description="데이터셋 id. 주소에 씁니다", example="cifar10"),
        "name": fields.String(description="데이터셋 이름", example="CIFAR-10"),
        "modality": fields.String(description="image / text", example="image"),
        "purpose": fields.String(
            description="사용 목적", example="기본 모델 및 Unlearning 검증"
        ),
        "purpose": fields.String(description="사용 목적", example="기본 모델 및 Unlearning 검증"),
        "image_shape": fields.List(
            fields.Integer,
            description="이미지 모양 (높이, 너비, 채널)",
            example=[32, 32, 3],
            fields.Integer, description="이미지 모양 (높이, 너비, 채널)", example=[32, 32, 3]
        ),
        "num_classes": fields.Integer(description="클래스 수", example=10),
        "class_names": fields.List(
@ -123,7 +500,6 @@ dataset_model = api.model(
        "source": fields.String(description="데이터 출처"),
    },
)
# 클래스 별 이미지 수 나타냄.
class_count_model = api.model(
    "ClassCount",
    {
@ -132,23 +508,19 @@ class_count_model = api.model(
        "count": fields.Integer(description="이미지 수", example=5000),
    },
)
# 공식 train/test(source_split)별 이미지 수와 클래스 별 이미지 수.
source_split_model = api.model(
    "SourceSplit",
    {
        "count": fields.Integer(description="이미지 수", example=50000),
        "class_counts": fields.List(
            fields.Nested(class_count_model), description="클래스별 이미지 수"
        ),
        "class_counts": fields.List(fields.Nested(class_count_model), description="클래스별 이미지 수"),
    },
)
# 요약 모델
summary_model = api.model(
    "DatasetSummary",
    {
        "schema_version": fields.String(example=SCHEMA_VERSION),
        "dataset_id": fields.String(description="데이터셋 id", example="cifar10"),
        "dataset_version": fields.String(description="팀 내부 데이터 버전", example="v1"),
        "dataset_version": fields.String(description="데이터 버전 (v1 고정)", example="v1"),
        "name": fields.String(description="데이터셋 이름", example="CIFAR-10"),
        "modality": fields.String(example="image"),
        "num_classes": fields.Integer(description="클래스 수", example=10),
@ -166,85 +538,62 @@ class DatasetList(Resource):
    @ns.marshal_list_with(dataset_model)
    def get(self):
        """사용할 수 있는 데이터셋을 전부 돌려준다"""
        return list(datasets.DATASETS.values())
        return list(DATASETS.values())


@ns.route("/<string:dataset_id>/summary")
@ns.param("dataset_id", "데이터셋 id (cifar10 또는 svhn)")
@ns.response(404, "그 id 의 데이터셋이 없습니다")
@ns.response(503, "data/raw 에 원본이 없습니다 (load_dataset.py 를 먼저 실행)")
class DatasetSummary(Resource):
    @ns.doc("요약 보기")
    @ns.marshal_with(summary_model)
    def get(self, dataset_id):
        """train/test 이미지 수와 클래스별 개수를 돌려준다"""
        get_dataset_or_abort(dataset_id)
        return {"schema_version": SCHEMA_VERSION, **datasets.summarize_dataset(dataset_id)}


# get_dataset_or_abort(dataset_id) : 해당하는 id의 데이터셋을 돌려줌
def get_dataset_or_abort(dataset_id):
    """없는 id 면 404 를 JSON 으로 돌려준다."""
    dataset = datasets.DATASETS.get(dataset_id)
    if dataset is None:
        # abort 에 넘긴 것이 그대로 JSON 의 message 가 됩니다.
        ns.abort(404, f"{dataset_id} 데이터셋이 없습니다")
    return dataset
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

"""split api에서 데이터를 post하거나 get 할 때 주고받는 데이터의 모양들을 정의합니다."""
ns_splits = api.namespace("splits", description="Train/Validation/Public Test/Holdout 분할")

# 만들 때 받을 것 (규격 §07.2: dataset_id, dataset_version, seed)
split_input = api.model(
    "SplitInput",
    {
        "dataset_id": fields.String(
            required=True,
            enum=list(datasets.DATASETS),
            description="데이터셋 id",
            example="cifar10",
            required=True, enum=list(DATASETS), description="데이터셋 id", example="cifar10"
        ),
        "dataset_version": fields.String(
            description="팀 내부 데이터 버전. 기본 v1",
            example=datasets.DEFAULT_DATASET_VERSION,
            enum=[DATASET_VERSION], description="데이터 버전. 파이프라인에는 버전이 없어 v1 만 받습니다",
            example=DATASET_VERSION,
        ),
        "seed": fields.Integer(
            description="분할 시드. 같으면 같은 분할이 나옵니다", example=21
            enum=list(PIPELINE_SEEDS), description="분할 시드 (파이프라인 규칙상 21 또는 42)", example=21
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
        "source_split": fields.String(description="어느 공식 데이터에서 뽑았나", example="train"),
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
            description="분할별 개수가 규격 §03.2 와 같은가", example=True
        ),
        "duplicate_ids": fields.Integer(description="분할 간 중복 sample_id 수. 0 이어야 합니다", example=0),
        "sizes_ok": fields.Boolean(description="분할별·클래스별 개수가 규격과 같은가", example=True),
    },
)

# 내보낼 것
split_model = api.model(
    "Split",
    {
@ -255,17 +604,13 @@ split_model = api.model(
        "dataset_id": fields.String(description="데이터셋 id", example="cifar10"),
        "dataset_version": fields.String(description="데이터 버전", example="v1"),
        "seed": fields.Integer(description="분할 시드", example=21),
        "sizes_per_class": fields.Raw(
            description="클래스당 이미지 수", example=splits.SPLIT_SIZES_PER_CLASS
        ),
        "sizes_per_class": fields.Raw(description="클래스당 이미지 수", example=SPLIT_SIZES_PER_CLASS),
        "splits": fields.List(fields.Nested(split_summary_model), description="분할별 개수"),
        "checks": fields.Nested(
            split_checks_model, description="필수 프로토콜 확인 결과"
        ),
        "files": fields.Raw(description="저장된 파일 위치"),
        "checks": fields.Nested(split_checks_model, description="필수 프로토콜 확인 결과"),
        "files": fields.Raw(description="저장된 파일 위치 (data_pipeline 산출물)"),
        "split_hash": fields.String(description="설정 + sample_id 목록의 전체 SHA-256"),
        "manifest_sha256": fields.String(
            description="split_manifest.csv 의 해시. 같은 시드면 같아야 합니다"
            description="split_manifest.csv (CIFAR-10·SVHN 공통 파일)의 해시. 같은 시드면 같아야 합니다"
        ),
        "created_at": fields.DateTime(description="만든 시각 (UTC)"),
    },
@ -274,24 +619,24 @@ split_model = api.model(

def split_view(split):
    """DB 의 Split 한 줄을 내보낼 모양으로 바꿉니다."""
    root = rel_path(splits.split_dir(split.dataset_id, split.dataset_version, split.split_id))
    root = split.data_dir
    return {
        "schema_version": SCHEMA_VERSION,
        "split_id": split.split_id,
        "dataset_id": split.dataset_id,
        "dataset_version": split.dataset_version,
        "seed": split.seed,
        "sizes_per_class": splits.SPLIT_SIZES_PER_CLASS,
        "sizes_per_class": SPLIT_SIZES_PER_CLASS,
        "splits": split.splits,
        "checks": split.checks,
        "files": {
            "split_manifest": f"{root}/manifests/split_manifest.csv",
            "labeled": [
                f"{root}/labeled/{n}_labels.csv"
                for n in ("train", "validation", "public_test")
                f"{root}/labeled/{n}_labels.csv" for n in ("train", "validation", "public_test")
            ],
            "holdout_inputs": f"{root}/holdout/holdout_inputs.csv",
            "holdout_labels": f"{root}/holdout/holdout_labels.csv",
            "forget_requests": f"{root}/forget_requests.csv",
        },
        "split_hash": split.split_hash,
        "manifest_sha256": split.manifest_sha256,
@ -303,31 +648,31 @@ def split_view(split):
class SplitGenerate(Resource):
    @ns_splits.doc("분할 만들기")
    @ns_splits.expect(split_input, validate=True)
    @ns_splits.response(
        200, "같은 데이터셋·버전·시드의 분할이 이미 있어 그것을 돌려줍니다", split_model
    )
    @ns_splits.response(200, "같은 데이터셋·시드의 분할이 이미 있어 그것을 돌려줍니다", split_model)
    @ns_splits.response(503, "data/raw 에 원본이 없습니다 (load_dataset.py 를 먼저 실행)")
    @ns_splits.marshal_with(split_model, code=201)
    def post(self):
        """데이터셋과 시드로 분할을 만든다"""
        """split_dataset.py · create_episode.py 로 분할(과 삭제 요청)을 만든다

        시드가 data/ 의 파이프라인 산출물과 같으면 그 파일을 그대로 쓰고,
        다르면 data/api_runs/seed{seed}/ 에 같은 형식으로 만듭니다.
        """
        dataset_id = api.payload["dataset_id"]
        dataset_version = api.payload.get("dataset_version") or datasets.DEFAULT_DATASET_VERSION
        seed = api.payload.get("seed", 21)
        seed = api.payload.get("seed", PIPELINE_SEEDS[0])

        # 같은 데이터셋 + 버전 + 시드는 한 번만 만듭니다.
        old = Split.query.filter_by(
            dataset_id=dataset_id, dataset_version=dataset_version, seed=seed
        ).first()
        # 같은 데이터셋 + 시드는 한 번만 만듭니다.
        old = Split.query.filter_by(dataset_id=dataset_id, seed=seed).first()
        if old is not None:
            return split_view(old), 200

        try:
            result = splits.generate_split(dataset_id, seed, dataset_version)
        except ValueError as e:
            ns_splits.abort(400, str(e))
            data_dir = ensure_run(seed)
            result = summarize_split(data_dir, dataset_id, seed)
        except PipelineError as e:
            abort_pipeline(ns_splits, e)
        split = Split(**result)
        db.session.add(split)
        db.session.commit()
        # 만들었으면 201 과 함께 그것이 어디 있는지 Location 에 적어 줍니다.
        return split_view(split), 201, {"Location": f"/api/splits/{split.split_id}"}


@ -343,7 +688,6 @@ class SplitItem(Resource):


def get_split_or_abort(split_id):
    """없는 ID 면 404 를 JSON 으로 돌려준다."""
    split = db.session.get(Split, split_id)
    if split is None:
        ns_splits.abort(404, f"{split_id} 분할이 없습니다")
@ -351,102 +695,74 @@ def get_split_or_abort(split_id):


# =================================================================== Deletions
ns_deletions = api.namespace(
    "deletion-requests", description="Base/Episode 삭제 요청 (S1/S2)"
)
ns_deletions = api.namespace("deletion-requests", description="Base/Episode 삭제 요청 (S1/S2)")

# POST /api/deletion-requests/ 로 만들 때 입력해야 할 요소들 (규격 §07.2: split_id, scenario, seed)
deletion_input = api.model(
    "DeletionRequestInput",
    {
        "split_id": fields.String(
            required=True,
            description="POST /api/splits/generate 로 만든 분할 ID",
            required=True, description="POST /api/splits/generate 로 만든 분할 ID",
            example="split_20835ba5092846d1",
        ),
        "scenario": fields.String(
            required=True,
            enum=list(deletions.SCENARIOS),
            description="S1: 클래스마다 50장 · S2: 클래스 3 에서 500장",
            example="S1",
            required=True, enum=list(SCENARIOS),
            description="S1: 클래스마다 50장 · S2: 클래스 3 에서 500장", example="S1",
        ),
        "seed": fields.Integer(
            description="삭제 대상을 뽑을 시드. 같으면 같은 Episode 가 나옵니다",
            description="삭제 시드. create_episode.py 는 분할 시드를 그대로 쓰므로 분할 시드와 같아야 합니다",
            example=21,
        ),
        "target_class": fields.Integer(
            min=0,
            max=9,
            description=f"S2 에서 500장을 뽑을 클래스. 기본 {deletions.DEFAULT_S2_TARGET_CLASS}",
            example=deletions.DEFAULT_S2_TARGET_CLASS,
            min=0, max=9,
            description=f"S2 의 대상 클래스. create_episode.py 규칙상 {S2_TARGET_CLASS} 만 가능",
            example=S2_TARGET_CLASS,
        ),
    },
)

# POST /api/deletion-requests/ 로 요청이 들어오면 내보내는 요소들의 목록. 아래 deletion_model에 합쳐짐.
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
        "overlap_ids": fields.Integer(description="Base 와 Episode 사이 중복 ID 수. 0 이어야 합니다", example=0),
        "union_equals_train": fields.Boolean(description="Base + Episode 가 Train 과 정확히 같은가", example=True),
        "episode_count_ok": fields.Boolean(description="Episode 가 500장인가", example=True),
        "reproduced": fields.Boolean(
            description="create_episode.select_episode 로 다시 뽑아도 같은가", example=True
        ),
    },
)
# 삭제 대상 샘플 하나.
episode_sample_model = api.model(
    "EpisodeSample",
    {
        "sample_id": fields.String(
            description="샘플 ID", example="cifar10_v1_train_000123"
        ),
        "sample_id": fields.String(description="샘플 ID", example="cifar10_train_000123"),
        "label": fields.Integer(description="정답 라벨", example=3),
    },
)

# POST /api/deletion-requests/ 로 요청이 들어오면 내보내는 요소들의 목록
deletion_model = api.model(
    "DeletionRequest",
    {
        "schema_version": fields.String(example=SCHEMA_VERSION),
        "deletion_request_id": fields.String(
            readonly=True, description="삭제 요청 ID (del_ + 해시 앞 16자)", example="del_b82078ff561eaf12"
            readonly=True, description="삭제 요청 ID (forget_requests.csv 의 request_id)",
            example="cifar10_seed21_S1",
        ),
        "split_id": fields.String(description="분할 ID", example="split_20835ba5092846d1"),
        "dataset_id": fields.String(description="데이터셋 id", example="cifar10"),
        "dataset_version": fields.String(description="데이터 버전", example="v1"),
        "scenario": fields.String(description="시나리오", example="S1"),
        "scenario_name": fields.String(
            description="시나리오 이름", example="Balanced Random"
        ),
        "scenario_name": fields.String(description="시나리오 이름", example="Balanced Random"),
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
        "files": fields.Raw(description="저장된 파일 위치"),
        "base_class_counts": fields.List(fields.Integer, description="Base 의 클래스 0~9 개수"),
        "episode_class_counts": fields.List(fields.Integer, description="Episode 의 클래스 0~9 개수"),
        "checks": fields.Nested(deletion_checks_model, description="필수 데이터 검증 결과"),
        "files": fields.Raw(description="저장된 파일 위치 (data_pipeline 산출물)"),
        "request_hash": fields.String(description="설정 + Episode sample_id 목록의 전체 SHA-256"),
        "deletion_manifest_sha256": fields.String(
            description="deletion_manifest.csv 의 해시. 같은 시드면 같아야 합니다"
        ),
        "forget_requests_sha256": fields.String(description="forget_requests.csv 의 해시"),
        "created_at": fields.DateTime(description="만든 시각 (UTC)"),
    },
)

# GET /api/deletion-requests/<id> 로 요청이 들어오면 내보내는 요소들의 목록. 위 deletion_model에 episode_samples 가 추가됨.
deletion_detail_model = api.inherit(
    "DeletionRequestDetail",
    deletion_model,
@ -457,11 +773,10 @@ deletion_detail_model = api.inherit(
    },
)

"""DB에서 꺼낸 삭제 요청 한 줄을 deletion_model 모양으로 바꿔서 돌려준다."""

def deletion_view(req):
    """DB 의 삭제 요청 한 줄을 deletion_model 모양으로 바꿉니다."""
    split = db.session.get(Split, req.split_id)
    base_dir = deletions.deletion_requests_dir(split.dataset_id, split.dataset_version)
    root = rel_path(os.path.join(base_dir, req.deletion_request_id))
    return {
        "schema_version": SCHEMA_VERSION,
        "deletion_request_id": req.deletion_request_id,
@ -469,7 +784,7 @@ def deletion_view(req):
        "dataset_id": split.dataset_id,
        "dataset_version": split.dataset_version,
        "scenario": req.scenario,
        "scenario_name": deletions.SCENARIOS[req.scenario],
        "scenario_name": SCENARIOS[req.scenario],
        "seed": req.seed,
        "target_class": req.target_class,
        "base_count": req.base_count,
@ -478,28 +793,24 @@ def deletion_view(req):
        "episode_class_counts": req.episode_class_counts,
        "checks": req.checks,
        "files": {
            "deletion_manifest": f"{root}/deletion_manifest.csv",
            "forget_requests": f"{rel_path(base_dir)}/forget_requests.csv",
            "forget_requests": f"{split.data_dir}/forget_requests.csv",
            "train_labels": f"{split.data_dir}/labeled/train_labels.csv",
        },
        "request_hash": req.request_hash,
        "deletion_manifest_sha256": req.deletion_manifest_sha256,
        "forget_requests_sha256": req.forget_requests_sha256,
        "created_at": req.created_at,
    }


@ns_deletions.route("/")
# 삭제 요청을 Post로 받아서 그걸 DB에 저장하고, 다시 view함수로 보여주는 클래스
class DeletionRequestList(Resource):
    @ns_deletions.doc("삭제 요청 만들기")
    @ns_deletions.expect(deletion_input, validate=True)
    @ns_deletions.response(
        200, "같은 설정의 삭제 요청이 이미 있어 그것을 돌려줍니다", deletion_model
    )
    @ns_deletions.response(400, "분할이 없거나 입력이 잘못되었습니다")
    @ns_deletions.response(200, "같은 삭제 요청이 이미 있어 그것을 돌려줍니다", deletion_model)
    @ns_deletions.response(400, "분할이 없거나 입력이 파이프라인 규칙과 다릅니다")
    @ns_deletions.marshal_with(deletion_model, code=201)
    # 누군가 post를 보내면 이 함수를 실행한다.
    def post(self):
        """분할의 Train 을 Base 9,500장과 Episode 500장으로 나눈다"""
        """create_episode.py 가 만든 삭제 요청(forget_requests.csv)을 등록한다"""
        split = db.session.get(Split, api.payload["split_id"])
        if split is None:
            ns_deletions.abort(
@ -507,30 +818,31 @@ class DeletionRequestList(Resource):
                f"{api.payload['split_id']} 분할이 없습니다. 먼저 POST /api/splits/generate 를 하십시오",
            )
        scenario = api.payload["scenario"]
        seed = api.payload.get("seed", 21)
        target_class = (
            api.payload.get("target_class", deletions.DEFAULT_S2_TARGET_CLASS)
            if scenario == "S2"
            else None
        )
        seed = api.payload.get("seed", split.seed)
        if seed != split.seed:
            ns_deletions.abort(
                400,
                f"create_episode.py 는 분할 시드로 Episode 를 뽑습니다. seed 는 {split.seed} 이어야 합니다",
            )
        if scenario == "S2" and api.payload.get("target_class", S2_TARGET_CLASS) != S2_TARGET_CLASS:
            ns_deletions.abort(
                400, f"create_episode.py 의 S2 는 클래스 {S2_TARGET_CLASS} 만 지원합니다"
            )

        # 같은 분할 + 시나리오 + 시드 (+ 대상 클래스) 는 한 번만 만듭니다.
        old = DeletionRequest.query.filter_by(
            split_id=split.split_id, scenario=scenario, seed=seed, target_class=target_class
        ).first()
        request_id = f"{split.dataset_id}_seed{seed}_{scenario}"
        old = db.session.get(DeletionRequest, request_id)
        if old is not None:
            return deletion_view(old), 200

        try:  # csv파일을 만들어 요약을 돌려준다.
            result = deletions.create_deletion_request(
                split.dataset_id, split.dataset_version, split.split_id, scenario, seed, target_class
        try:
            result = summarize_deletion(
                PROJECT_ROOT / split.data_dir, split.dataset_id, seed, scenario, split.split_id
            )
        except ValueError as e:
            ns_deletions.abort(400, str(e))
        req = DeletionRequest(**result)  # DB에 저장하기
        except PipelineError as e:
            abort_pipeline(ns_deletions, e)
        req = DeletionRequest(**result)
        db.session.add(req)
        db.session.commit()
        # 만들었으면 201 과 함께 그것이 어디 있는지 Location 에 적어 줍니다.
        return (
            deletion_view(req),
            201,
@ -539,7 +851,7 @@ class DeletionRequestList(Resource):


@ns_deletions.route("/<string:deletion_request_id>")
@ns_deletions.param("deletion_request_id", "삭제 요청 ID. 예: del_b82078ff561eaf12")
@ns_deletions.param("deletion_request_id", "삭제 요청 ID. 예: cifar10_seed21_S1")
@ns_deletions.response(404, "그 ID 의 삭제 요청이 없습니다")
class DeletionRequestItem(Resource):
    @ns_deletions.doc("삭제 요청 보기")
@ -548,15 +860,20 @@ class DeletionRequestItem(Resource):
        """삭제 요청 하나와 삭제 대상 샘플 목록을 돌려준다"""
        req = get_deletion_or_abort(deletion_request_id)
        split = db.session.get(Split, req.split_id)
        return {
            **deletion_view(req),
            "episode_samples": deletions.read_episode_samples(
                split.dataset_id, split.dataset_version, req.deletion_request_id
            ),
        }
        data_dir = PROJECT_ROOT / split.data_dir
        try:
            label_of = {
                r["sample_id"]: int(r["label"]) for r in train_rows(data_dir, split.dataset_id)
            }
            samples = [
                {"sample_id": s, "label": label_of[s]}
                for s in episode_ids(data_dir, req.deletion_request_id)
            ]
        except PipelineError as e:
            abort_pipeline(ns_deletions, e)
        return {**deletion_view(req), "episode_samples": samples}


"""DeletionRequest삭제 요청을 DB에서 꺼내주는 함수. 없으면 404 를 JSON 으로 돌려준다."""
def get_deletion_or_abort(deletion_request_id):
    req = db.session.get(DeletionRequest, deletion_request_id)
    if req is None:
@ -569,7 +886,7 @@ ns_samples = api.namespace("samples", description="sample_id 로 원본 이미


@ns_samples.route("/<string:sample_id>/image")
@ns_samples.param("sample_id", "샘플 ID. 예: cifar10_v1_train_000123")
@ns_samples.param("sample_id", "샘플 ID. 예: cifar10_train_000123")
@ns_samples.response(404, "그 ID 의 이미지가 없습니다")
class SampleImage(Resource):
    @ns_samples.doc("이미지 보기")
@ -577,22 +894,18 @@ class SampleImage(Resource):
    @ns_samples.response(200, "32x32 PNG 이미지")
    def get(self, sample_id):
        """이미지 한 장을 PNG 로 돌려준다"""
        png = get_image_or_abort(sample_id)
        parsed = parse_sample_id(sample_id)
        try:
            png = sample_image_png(*parsed) if parsed else None
        except PipelineError as e:
            abort_pipeline(ns_samples, e)
        if png is None:
            ns_samples.abort(404, f"{sample_id} 이미지가 없습니다")
        # 같은 ID 의 그림은 바뀌지 않으므로 브라우저가 하루 동안 저장해 두게 합니다.
        return Response(png, mimetype="image/png", headers={"Cache-Control": "max-age=86400"})


def get_image_or_abort(sample_id):
    """형식이 틀리거나 범위를 벗어난 ID 면 404 를 JSON 으로 돌려준다."""
    parsed = datasets.parse_sample_id(sample_id)
    png = datasets.sample_image_png(*parsed) if parsed else None
    if png is None:
        ns_samples.abort(404, f"{sample_id} 이미지가 없습니다")
    return png

#===================================================================== endpoints

# application 에 Blueprint 붙이기.
# ===================================================================== endpoints
app.register_blueprint(api_bp)


