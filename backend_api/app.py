import os
from datetime import datetime

from flask import Flask, Blueprint
import click
from flask_sqlalchemy import SQLAlchemy
from flask_restx import Api, Resource, fields

import datasets
import deletions
import splits

app = Flask(__name__)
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


@app.cli.command("init-db")
def init_db_command():
    """Create missing tables for a fresh database; preserve existing rows."""
    db.create_all()
    click.echo("Database tables initialized.")


class Split(db.Model):
    """만든 분할 하나. 이미지 ID 목록은 파일(data/splits/<folder>/)에, 요약은 여기에 저장합니다."""

    id = db.Column(db.Integer, primary_key=True)
    dataset = db.Column(db.String(20), nullable=False)
    seed = db.Column(db.Integer, nullable=False)
    folder = db.Column(db.String(100), nullable=False)
    manifest_sha256 = db.Column(db.String(64), nullable=False)
    sets = db.Column(db.JSON, nullable=False)
    checks = db.Column(db.JSON, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.now)


class DeletionRequest(db.Model):
    """삭제 요청 하나. Base/Episode 이미지 ID 목록은 파일에, 요약은 여기에 저장합니다."""

    id = db.Column(db.Integer, primary_key=True)
    split_id = db.Column(db.Integer, db.ForeignKey("split.id"), nullable=False)
    scenario = db.Column(db.String(2), nullable=False)
    seed = db.Column(db.Integer, nullable=False)
    target_class = db.Column(db.Integer)  # S2 일 때만
    folder = db.Column(db.String(200), nullable=False)
    episode_sha256 = db.Column(db.String(64), nullable=False)
    base_count = db.Column(db.Integer, nullable=False)
    episode_count = db.Column(db.Integer, nullable=False)
    base_class_counts = db.Column(db.JSON, nullable=False)
    episode_class_counts = db.Column(db.JSON, nullable=False)
    checks = db.Column(db.JSON, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.now)


# ----------------------------------------------------------------- API

# 전체 구조 설정
# Blueprint 로 한 번 감싸고 거기에 Api 를 붙입니다.
api_bp = Blueprint("api", __name__, url_prefix="/api")

api = Api(
    api_bp,
    version="1.0",
    title="Dataset API",
    description="CIFAR-10 / SVHN 데이터셋 정보와 요약",
    doc="/docs",  # 문서는 /api/docs 에 열립니다
)
ns = api.namespace("datasets", description="데이터셋 목록과 클래스별 개수")


"""주고받을 데이터의 모양들"""

# 데이터셋을 나타내는 모델
dataset_model = api.model(
    "Dataset",
    {
        "id": fields.String(
            description="데이터셋 id. 주소에 씁니다", example="cifar10"
        ),
        "spec_id": fields.String(description="명세서 2.1 의 ID", example="D1"),
        "name": fields.String(description="데이터셋 이름", example="CIFAR-10"),
        "purpose": fields.String(
            description="사용 목적", example="기본 모델 및 Unlearning 검증"
        ),
        "image_shape": fields.List(
            fields.Integer,
            description="이미지 모양 (높이, 너비, 채널)",
            example=[32, 32, 3],
        ),
        "num_classes": fields.Integer(description="클래스 수", example=10),
        "classes": fields.List(
            fields.String, description="클래스 이름", example=["airplane", "automobile"]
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
# train/test별 이미지 수 나타내고 클래스 별 이미지 수를 나타냄.
part_model = api.model(
    "Part",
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
        "id": fields.String(description="데이터셋 id", example="cifar10"),
        "name": fields.String(description="데이터셋 이름", example="CIFAR-10"),
        "num_classes": fields.Integer(description="클래스 수", example=10),
        "total": fields.Integer(description="train + test 이미지 수", example=60000),
        "train": fields.Nested(part_model, description="공식 학습 데이터"),
        "test": fields.Nested(part_model, description="공식 테스트 데이터"),
    },
)


@ns.route("/")
class DatasetList(Resource):
    @ns.doc("목록 보기")
    @ns.marshal_list_with(dataset_model)
    def get(self):
        """사용할 수 있는 데이터셋을 전부 돌려준다"""
        return list(datasets.DATASETS.values())


@ns.route("/<string:id>/summary")
@ns.param("id", "데이터셋 id (cifar10 또는 svhn)")
@ns.response(404, "그 id 의 데이터셋이 없습니다")
class DatasetSummary(Resource):
    @ns.doc("요약 보기")
    @ns.marshal_with(summary_model)
    def get(self, id):
        """train/test 이미지 수와 클래스별 개수를 돌려준다"""
        get_or_abort(id)
        return datasets.summarize(id)


# get_or_abort(id) : 해당하는 id의 데이터셋을 돌려줌
def get_or_abort(id):
    """없는 id 면 404 를 JSON 으로 돌려준다."""
    dataset = datasets.DATASETS.get(id)
    if dataset is None:
        # abort 에 넘긴 것이 그대로 JSON 의 message 가 됩니다.
        ns.abort(404, f"{id} 데이터셋이 없습니다")
    return dataset


# --------------------------------------------------------------- Flask

# ================================================================= splits
ns_splits = api.namespace(
    "splits", description="Train/Validation/Public Test/Holdout 분할"
)

# 만들 때 받을 것
split_input = api.model(
    "SplitInput",
    {
        "dataset": fields.String(
            required=True,
            enum=list(datasets.DATASETS),
            description="데이터셋 id",
            example="cifar10",
        ),
        "seed": fields.Integer(
            description="분할 시드. 같으면 같은 분할이 나옵니다", example=42
        ),
    },
)

split_set_model = api.model(
    "SplitSet",
    {
        "name": fields.String(description="집합 이름", example="train"),
        "source_part": fields.String(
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
            description="분할 간 중복 이미지 ID 수. 0 이어야 합니다", example=0
        ),
        "sizes_ok": fields.Boolean(
            description="집합별 개수가 명세서 3.1 과 같은가", example=True
        ),
    },
)

# 내보낼 것
split_model = api.model(
    "Split",
    {
        "id": fields.Integer(readonly=True, description="분할 번호. 서버가 붙입니다"),
        "dataset": fields.String(description="데이터셋 id", example="cifar10"),
        "seed": fields.Integer(description="분할 시드", example=42),
        "sizes_per_class": fields.Raw(
            description="클래스당 이미지 수", example=splits.SIZES_PER_CLASS
        ),
        "sets": fields.List(fields.Nested(split_set_model), description="집합별 개수"),
        "checks": fields.Nested(
            split_checks_model, description="필수 프로토콜 확인 결과"
        ),
        "files": fields.Raw(description="저장된 파일 위치"),
        "manifest_sha256": fields.String(
            description="split_manifest.csv 의 해시. 같은 시드면 같아야 합니다"
        ),
        "created_at": fields.DateTime(description="만든 시각"),
    },
)


def split_view(split):
    """DB 의 Split 한 줄을 내보낼 모양으로 바꿉니다."""
    root = f"data/splits/{split.folder}"
    return {
        "id": split.id,
        "dataset": split.dataset,
        "seed": split.seed,
        "sizes_per_class": splits.SIZES_PER_CLASS,
        "sets": split.sets,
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
    @ns_splits.marshal_with(split_model, code=201)
    def post(self):
        """데이터셋과 시드로 분할을 만든다"""
        dataset = api.payload["dataset"]
        seed = api.payload.get("seed", 42)

        # 같은 데이터셋 + 시드는 한 번만 만듭니다.
        old = Split.query.filter_by(dataset=dataset, seed=seed).first()
        if old is not None:
            return split_view(old), 200

        try:
            result = splits.generate(dataset, seed)
        except ValueError as e:
            ns_splits.abort(400, str(e))
        split = Split(dataset=dataset, seed=seed, **result)
        db.session.add(split)
        db.session.commit()
        # 만들었으면 201 과 함께 그것이 어디 있는지 Location 에 적어 줍니다.
        return split_view(split), 201, {"Location": f"/api/splits/{split.id}"}


@ns_splits.route("/<int:id>")
@ns_splits.param("id", "분할 번호")
@ns_splits.response(404, "그 번호의 분할이 없습니다")
class SplitItem(Resource):
    @ns_splits.doc("분할 보기")
    @ns_splits.marshal_with(split_model)
    def get(self, id):
        """분할 하나를 돌려준다"""
        return split_view(get_split_or_abort(id))


def get_split_or_abort(id):
    """없는 번호면 404 를 JSON 으로 돌려준다."""
    split = db.session.get(Split, id)
    if split is None:
        ns_splits.abort(404, f"{id} 번 분할이 없습니다")
    return split


# ================================================================= Splits

# =================================================================== Deletions
ns_deletions = api.namespace(
    "deletion-requests", description="Base/Episode 삭제 요청 (S1/S2)"
)

# POST /api/deletion-requests/ 로 만들 때 입력해야 할 요소들
deletion_input = api.model(
    "DeletionRequestInput",
    {
        "split_id": fields.Integer(
            required=True,
            description="POST /api/splits/generate 로 만든 분할 번호",
            example=1,
        ),
        "scenario": fields.String(
            required=True,
            enum=list(deletions.SCENARIOS),
            description="S1: 클래스마다 50장 · S2: 한 클래스에서 500장",
            example="S1",
        ),
        "seed": fields.Integer(
            description="삭제 대상을 뽑을 시드. 같으면 같은 Episode 가 나옵니다",
            example=42,
        ),
        "target_class": fields.Integer(
            min=0, max=9, description="S2 에서 500장을 뽑을 클래스. 기본 3", example=3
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
        "episode_is_500": fields.Boolean(
            description="Episode 가 500장인가", example=True
        ),
    },
)
# 삭제 대상 이미지가 어떻게 생겼는지 보여주는 모델.
episode_image_model = api.model(
    "EpisodeImage",
    {
        "image_id": fields.String(
            description="이미지 ID", example="cifar10-train-01234"
        ),
        "label": fields.Integer(description="정답 라벨", example=3),
    },
)

# POST /api/deletion-requests/ 로 요청이 들어오면 내보내는 요소들의 목록
deletion_model = api.model(
    "DeletionRequest",
    {
        "id": fields.Integer(
            readonly=True, description="삭제 요청 번호. 서버가 붙입니다"
        ),
        "split_id": fields.Integer(description="분할 번호", example=1),
        "dataset": fields.String(description="데이터셋 id", example="cifar10"),
        "scenario": fields.String(description="시나리오", example="S1"),
        "scenario_name": fields.String(
            description="시나리오 이름", example="Balanced Random"
        ),
        "seed": fields.Integer(description="시드", example=42),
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
        "episode_sha256": fields.String(
            description="episode.csv 의 해시. 같은 시드면 같아야 합니다"
        ),
        "created_at": fields.DateTime(description="만든 시각"),
    },
)

# get /api/deletion-requests/<id> 로 요청이 들어오면 내보내는 요소들의 목록. 위 deletion_model에 episode_images 가 추가됨.
deletion_detail_model = api.inherit(
    "DeletionRequestDetail",
    deletion_model,
    {
        "episode_images": fields.List(
            fields.Nested(episode_image_model), description="삭제 대상 이미지 500장"
        ),
    },
)

"""DB에서 꺼낸 삭제 요청 한 줄을 deletion_mode 모양으로 바꿔서 돌려준다."""


def deletion_view(req):
    root = f"data/splits/{req.folder}"
    return {
        "id": req.id,
        "split_id": req.split_id,
        "dataset": db.session.get(Split, req.split_id).dataset,
        "scenario": req.scenario,
        "scenario_name": deletions.SCENARIOS[req.scenario],
        "seed": req.seed,
        "target_class": req.target_class,
        "base_count": req.base_count,
        "episode_count": req.episode_count,
        "base_class_counts": req.base_class_counts,
        "episode_class_counts": req.episode_class_counts,
        "checks": req.checks,
        "files": {"episode": f"{root}/episode.csv", "base": f"{root}/base.csv"},
        "episode_sha256": req.episode_sha256,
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
                f"{api.payload['split_id']} 번 분할이 없습니다. 먼저 POST /api/splits/generate 를 하십시오",
            )
        scenario = api.payload["scenario"]
        seed = api.payload.get("seed", 42)
        target_class = api.payload.get("target_class", 3) if scenario == "S2" else None

        # 같은 분할 + 시나리오 + 시드 (+ 대상 클래스) 는 한 번만 만듭니다.
        old = DeletionRequest.query.filter_by(
            split_id=split.id, scenario=scenario, seed=seed, target_class=target_class
        ).first()
        if old is not None:
            return deletion_view(old), 200

        try:  # csv파일을 만들어 요약을 돌려준다.
            result = deletions.generate(split.folder, scenario, seed, target_class)
        except ValueError as e:
            ns_deletions.abort(400, str(e))
        req = DeletionRequest(  # DB에 저장하기
            split_id=split.id,
            scenario=scenario,
            seed=seed,
            target_class=target_class,
            **result,
        )
        db.session.add(req)
        db.session.commit()
        # 만들었으면 201 과 함께 그것이 어디 있는지 Location 에 적어 줍니다.
        return deletion_view(req), 201, {"Location": f"/api/deletion-requests/{req.id}"}


@ns_deletions.route("/<int:id>")
@ns_deletions.param("id", "삭제 요청 번호")
@ns_deletions.response(404, "그 번호의 삭제 요청이 없습니다")
class DeletionRequestItem(Resource):
    @ns_deletions.doc("삭제 요청 보기")
    @ns_deletions.marshal_with(deletion_detail_model)
    def get(self, id):
        """삭제 요청 하나와 삭제 대상 이미지 목록을 돌려준다"""
        req = get_deletion_or_abort(id)
        return {
            **deletion_view(req),
            "episode_images": deletions.read_episode(req.folder),
        }


"""DeletionRequest삭제 요청을 DB에서 꺼내주는 함수. 없으면 404 를 JSON 으로 돌려준다."""


def get_deletion_or_abort(id):
    req = db.session.get(DeletionRequest, id)
    if req is None:
        ns_deletions.abort(404, f"{id} 번 삭제 요청이 없습니다")
    return req


# ================================================================= Deletions


# application 에 Blueprint 붙이기.
app.register_blueprint(api_bp)


if __name__ == "__main__":
    app.run(debug=True)
