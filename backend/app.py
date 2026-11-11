import os
import sys
from datetime import datetime, timezone

from flask import Flask, Blueprint, Response, render_template
from flask_sqlalchemy import SQLAlchemy
from flask_restx import Api, Resource, fields

# data_pipeline/ (A 담당 모듈)을 import 할 수 있게 경로에 추가합니다.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from data_pipeline import datasets, deletions, splits  # noqa: E402

SCHEMA_VERSION = "1.1"

app = Flask(__name__, template_folder=os.path.join(PROJECT_ROOT, "frontend", "templates"))
# 테스트할 때는 DATABASE_URL 로 다른 DB 를 쓸 수 있게 합니다.
app.config["SQLALCHEMY_DATABASE_URI"] = os.environ.get(
    "DATABASE_URL", "sqlite:///dataset_api.db"
)
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
# 404 에 "did you mean ...?" 라는 긴 안내가 따라붙는 것을 끕니다.
app.config["ERROR_404_HELP"] = False
# 한글을 우유 처럼 바꾸지 않고 그대로 내보냅니다.
app.config["RESTX_JSON"] = {"ensure_ascii": False}
db = SQLAlchemy(app)


def utc_now():
    """[팀규칙] 실행 시각은 UTC 로 저장합니다."""
    return datetime.now(timezone.utc)


def rel_path(path):
    """프로젝트 루트 기준 상대 경로 (응답에 절대 경로를 내보내지 않습니다)."""
    return os.path.relpath(path, PROJECT_ROOT).replace(os.sep, "/")


class Split(db.Model):
    """만든 분할 하나. sample_id 목록은 파일(data/{dataset_id}_{version}/splits/{split_id}/)에, 요약은 여기에 저장합니다."""

    split_id = db.Column(db.String(40), primary_key=True)  # split_ + 해시 앞 16자
    dataset_id = db.Column(db.String(20), nullable=False)
    dataset_version = db.Column(db.String(20), nullable=False)
    seed = db.Column(db.Integer, nullable=False)
    split_hash = db.Column(db.String(64), nullable=False)
    manifest_sha256 = db.Column(db.String(64), nullable=False)
    splits = db.Column(db.JSON, nullable=False)
    checks = db.Column(db.JSON, nullable=False)
    created_at = db.Column(db.DateTime(timezone=True), default=utc_now)


class DeletionRequest(db.Model):
    """삭제 요청 하나. Base/Episode sample_id 목록은 deletion_manifest.csv 에, 요약은 여기에 저장합니다."""

    deletion_request_id = db.Column(db.String(40), primary_key=True)  # del_ + 해시 앞 16자
    split_id = db.Column(db.String(40), db.ForeignKey("split.split_id"), nullable=False)
    scenario = db.Column(db.String(2), nullable=False)
    seed = db.Column(db.Integer, nullable=False)
    target_class = db.Column(db.Integer)  # S2 일 때만
    request_hash = db.Column(db.String(64), nullable=False)
    deletion_manifest_sha256 = db.Column(db.String(64), nullable=False)
    base_count = db.Column(db.Integer, nullable=False)
    episode_count = db.Column(db.Integer, nullable=False)
    base_class_counts = db.Column(db.JSON, nullable=False)
    episode_class_counts = db.Column(db.JSON, nullable=False)
    checks = db.Column(db.JSON, nullable=False)
    created_at = db.Column(db.DateTime(timezone=True), default=utc_now)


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
api_bp = Blueprint("api", __name__, url_prefix="/api")

api = Api(
    api_bp,
    version=SCHEMA_VERSION,
    title="Dataset API",
    description="CIFAR-10 / SVHN 데이터셋 정보, 분할, 삭제 요청 (팀 공통 개발 규격 v1.1)",
    doc="/docs",  # 문서는 /api/docs 에 열립니다
)


#=====================================================================datasets
ns = api.namespace("datasets", description="데이터셋 목록과 클래스별 개수")

"""주고받을 데이터의 모양들 : rest api에서 입력하거나 내보낼 때 사용되는 요소들을 정의한다."""
# 데이터셋을 나타내는 모델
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
            fields.String, description="클래스 이름 (순서 = 라벨)", example=["airplane", "automobile"]
        ),
        "source": fields.String(description="데이터 출처"),
    },
)
# 클래스 별 이미지 수 나타냄.
class_count_model = api.model(
    "ClassCount",
    {
        "class_id": fields.Integer(description="클래스 번호", example=0),
        "class_name": fields.String(description="클래스 이름", example="airplane"),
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
    },
)
# 요약 모델
summary_model = api.model(
    "DatasetSummary",
    {
        "schema_version": fields.String(example=SCHEMA_VERSION),
        "dataset_id": fields.String(description="데이터셋 id", example="cifar10"),
        "dataset_version": fields.String(description="팀 내부 데이터 버전", example="v1"),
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
        return list(datasets.DATASETS.values())


@ns.route("/<string:dataset_id>/summary")
@ns.param("dataset_id", "데이터셋 id (cifar10 또는 svhn)")
@ns.response(404, "그 id 의 데이터셋이 없습니다")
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


# ================================================================= splits
ns_splits = api.namespace(
    "splits", description="Train/Validation/Public Test/Holdout 분할"
)

"""split api에서 데이터를 post하거나 get 할 때 주고받는 데이터의 모양들을 정의합니다."""

# 만들 때 받을 것 (규격 §07.2: dataset_id, dataset_version, seed)
split_input = api.model(
    "SplitInput",
    {
        "dataset_id": fields.String(
            required=True,
            enum=list(datasets.DATASETS),
            description="데이터셋 id",
            example="cifar10",
        ),
        "dataset_version": fields.String(
            description="팀 내부 데이터 버전. 기본 v1",
            example=datasets.DEFAULT_DATASET_VERSION,
        ),
        "seed": fields.Integer(
            description="분할 시드. 같으면 같은 분할이 나옵니다", example=21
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
            description="분할별 개수가 규격 §03.2 와 같은가", example=True
        ),
    },
)

# 내보낼 것
split_model = api.model(
    "Split",
    {
        "schema_version": fields.String(example=SCHEMA_VERSION),
        "split_id": fields.String(
            readonly=True, description="분할 ID (split_ + 해시 앞 16자)", example="split_20835ba5092846d1"
        ),
        "dataset_id": fields.String(description="데이터셋 id", example="cifar10"),
        "dataset_version": fields.String(description="데이터 버전", example="v1"),
        "seed": fields.Integer(description="분할 시드", example=21),
        "sizes_per_class": fields.Raw(
            description="클래스당 이미지 수", example=splits.SPLIT_SIZES_PER_CLASS
        ),
        "splits": fields.List(fields.Nested(split_summary_model), description="분할별 개수"),
        "checks": fields.Nested(
            split_checks_model, description="필수 프로토콜 확인 결과"
        ),
        "files": fields.Raw(description="저장된 파일 위치"),
        "split_hash": fields.String(description="설정 + sample_id 목록의 전체 SHA-256"),
        "manifest_sha256": fields.String(
            description="split_manifest.csv 의 해시. 같은 시드면 같아야 합니다"
        ),
        "created_at": fields.DateTime(description="만든 시각 (UTC)"),
    },
)


def split_view(split):
    """DB 의 Split 한 줄을 내보낼 모양으로 바꿉니다."""
    root = rel_path(splits.split_dir(split.dataset_id, split.dataset_version, split.split_id))
    return {
        "schema_version": SCHEMA_VERSION,
        "split_id": split.split_id,
        "dataset_id": split.dataset_id,
        "dataset_version": split.dataset_version,
        "seed": split.seed,
        "sizes_per_class": splits.SPLIT_SIZES_PER_CLASS,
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
        200, "같은 데이터셋·버전·시드의 분할이 이미 있어 그것을 돌려줍니다", split_model
    )
    @ns_splits.marshal_with(split_model, code=201)
    def post(self):
        """데이터셋과 시드로 분할을 만든다"""
        dataset_id = api.payload["dataset_id"]
        dataset_version = api.payload.get("dataset_version") or datasets.DEFAULT_DATASET_VERSION
        seed = api.payload.get("seed", 21)
        if type(seed) is not int or not 0 <= seed < 2**63:
            ns_splits.abort(400, "seed must be a nonnegative JSON integer below 2**63")
        try:
            datasets.dataset_dir(dataset_id, dataset_version)
        except ValueError as exc:
            ns_splits.abort(400, str(exc))

        # 같은 데이터셋 + 버전 + 시드는 한 번만 만듭니다.
        old = Split.query.filter_by(
            dataset_id=dataset_id, dataset_version=dataset_version, seed=seed
        ).first()
        if old is not None:
            return split_view(old), 200

        try:
            result = splits.generate_split(dataset_id, seed, dataset_version)
        except ValueError as e:
            ns_splits.abort(400, str(e))
        split = Split(**result)
        db.session.add(split)
        db.session.commit()
        # 만들었으면 201 과 함께 그것이 어디 있는지 Location 에 적어 줍니다.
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


def get_split_or_abort(split_id):
    """없는 ID 면 404 를 JSON 으로 돌려준다."""
    split = db.session.get(Split, split_id)
    if split is None:
        ns_splits.abort(404, f"{split_id} 분할이 없습니다")
    return split


# =================================================================== Deletions
ns_deletions = api.namespace(
    "deletion-requests", description="Base/Episode 삭제 요청 (S1/S2)"
)

# POST /api/deletion-requests/ 로 만들 때 입력해야 할 요소들 (규격 §07.2: split_id, scenario, seed)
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
            enum=list(deletions.SCENARIOS),
            description="S1: 클래스마다 50장 · S2: 클래스 3 에서 500장",
            example="S1",
        ),
        "seed": fields.Integer(
            description="삭제 대상을 뽑을 시드. 같으면 같은 Episode 가 나옵니다",
            example=21,
        ),
        "target_class": fields.Integer(
            min=0,
            max=9,
            description=f"S2 에서 500장을 뽑을 클래스. 기본 {deletions.DEFAULT_S2_TARGET_CLASS}",
            example=deletions.DEFAULT_S2_TARGET_CLASS,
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
        ),
        "split_id": fields.String(description="분할 ID", example="split_20835ba5092846d1"),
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
        "files": fields.Raw(description="저장된 파일 위치"),
        "request_hash": fields.String(description="설정 + Episode sample_id 목록의 전체 SHA-256"),
        "deletion_manifest_sha256": fields.String(
            description="deletion_manifest.csv 의 해시. 같은 시드면 같아야 합니다"
        ),
        "created_at": fields.DateTime(description="만든 시각 (UTC)"),
    },
)

# GET /api/deletion-requests/<id> 로 요청이 들어오면 내보내는 요소들의 목록. 위 deletion_model에 episode_samples 가 추가됨.
deletion_detail_model = api.inherit(
    "DeletionRequestDetail",
    deletion_model,
    {
        "episode_samples": fields.List(
            fields.Nested(episode_sample_model), description="삭제 대상 샘플 500개"
        ),
    },
)

"""DB에서 꺼낸 삭제 요청 한 줄을 deletion_model 모양으로 바꿔서 돌려준다."""
def deletion_view(req):
    split = db.session.get(Split, req.split_id)
    base_dir = deletions.deletion_requests_dir(split.dataset_id, split.dataset_version)
    root = rel_path(os.path.join(base_dir, req.deletion_request_id))
    return {
        "schema_version": SCHEMA_VERSION,
        "deletion_request_id": req.deletion_request_id,
        "split_id": req.split_id,
        "dataset_id": split.dataset_id,
        "dataset_version": split.dataset_version,
        "scenario": req.scenario,
        "scenario_name": deletions.SCENARIOS[req.scenario],
        "seed": req.seed,
        "target_class": req.target_class,
        "base_count": req.base_count,
        "episode_count": req.episode_count,
        "base_class_counts": req.base_class_counts,
        "episode_class_counts": req.episode_class_counts,
        "checks": req.checks,
        "files": {
            "deletion_manifest": f"{root}/deletion_manifest.csv",
            "forget_requests": f"{rel_path(base_dir)}/forget_requests.csv",
        },
        "request_hash": req.request_hash,
        "deletion_manifest_sha256": req.deletion_manifest_sha256,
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
    @ns_deletions.marshal_with(deletion_model, code=201)
    # 누군가 post를 보내면 이 함수를 실행한다.
    def post(self):
        """분할의 Train 을 Base 9,500장과 Episode 500장으로 나눈다"""
        split = db.session.get(Split, api.payload["split_id"])
        if split is None:
            ns_deletions.abort(
                400,
                f"{api.payload['split_id']} 분할이 없습니다. 먼저 POST /api/splits/generate 를 하십시오",
            )
        scenario = api.payload["scenario"]
        seed = api.payload.get("seed", 21)
        target_class = (
            api.payload.get("target_class", deletions.DEFAULT_S2_TARGET_CLASS)
            if scenario == "S2"
            else None
        )
        if type(seed) is not int or not 0 <= seed < 2**63:
            ns_deletions.abort(400, "seed must be a nonnegative JSON integer below 2**63")
        if scenario == "S2" and (type(target_class) is not int or target_class != 3):
            ns_deletions.abort(400, "S2 requires fixed target class 3")

        # 같은 분할 + 시나리오 + 시드 (+ 대상 클래스) 는 한 번만 만듭니다.
        old = DeletionRequest.query.filter_by(
            split_id=split.split_id, scenario=scenario, seed=seed, target_class=target_class
        ).first()
        if old is not None:
            return deletion_view(old), 200

        try:  # csv파일을 만들어 요약을 돌려준다.
            result = deletions.create_deletion_request(
                split.dataset_id, split.dataset_version, split.split_id, scenario, seed, target_class
            )
        except ValueError as e:
            ns_deletions.abort(400, str(e))
        req = DeletionRequest(**result)  # DB에 저장하기
        db.session.add(req)
        db.session.commit()
        # 만들었으면 201 과 함께 그것이 어디 있는지 Location 에 적어 줍니다.
        return (
            deletion_view(req),
            201,
            {"Location": f"/api/deletion-requests/{req.deletion_request_id}"},
        )


@ns_deletions.route("/<string:deletion_request_id>")
@ns_deletions.param("deletion_request_id", "삭제 요청 ID. 예: del_b82078ff561eaf12")
@ns_deletions.response(404, "그 ID 의 삭제 요청이 없습니다")
class DeletionRequestItem(Resource):
    @ns_deletions.doc("삭제 요청 보기")
    @ns_deletions.marshal_with(deletion_detail_model)
    def get(self, deletion_request_id):
        """삭제 요청 하나와 삭제 대상 샘플 목록을 돌려준다"""
        req = get_deletion_or_abort(deletion_request_id)
        split = db.session.get(Split, req.split_id)
        return {
            **deletion_view(req),
            "episode_samples": deletions.read_episode_samples(
                split.dataset_id, split.dataset_version, req.deletion_request_id
            ),
        }


"""DeletionRequest삭제 요청을 DB에서 꺼내주는 함수. 없으면 404 를 JSON 으로 돌려준다."""
def get_deletion_or_abort(deletion_request_id):
    req = db.session.get(DeletionRequest, deletion_request_id)
    if req is None:
        ns_deletions.abort(404, f"{deletion_request_id} 삭제 요청이 없습니다")
    return req


# ================================================================= samples
ns_samples = api.namespace("samples", description="sample_id 로 원본 이미지(PNG) 보기")


@ns_samples.route("/<string:sample_id>/image")
@ns_samples.param("sample_id", "샘플 ID. 예: cifar10_v1_train_000123")
@ns_samples.response(404, "그 ID 의 이미지가 없습니다")
class SampleImage(Resource):
    @ns_samples.doc("이미지 보기")
    @ns_samples.produces(["image/png"])
    @ns_samples.response(200, "32x32 PNG 이미지")
    def get(self, sample_id):
        """이미지 한 장을 PNG 로 돌려준다"""
        png = get_image_or_abort(sample_id)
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
app.register_blueprint(api_bp)


if __name__ == "__main__":
    app.run(debug=True)
