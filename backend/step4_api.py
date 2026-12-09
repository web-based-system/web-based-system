"""Step 4 API (명세서 11장 Step 4, 13장, 14장 V5) — flask-restx Namespace / Resource.

app.py 의 기존 코드를 고치지 않으려고 따로 둔 파일입니다. app.py 맨 아래에서
    import step4_api
    step4_api.register(sys.modules[__name__])
로 app.py 의 api·db·테이블·도우미 함수를 넘겨받아 아래 API 와 /improve 화면을 붙입니다.
(app.py 를 python app.py 로 실행하면 모듈 이름이 __main__ 이라, 여기서 import app 을 하면 두 번 실행됩니다.)

  GET  /api/models/                   학습한 모델 목록 (B1/B2, 학습 시간, Validation 정확도)
  GET  /api/improvements/options      학습·Fine-tuning 설정의 기본값과 고를 수 있는 값
  GET  /api/improvements/compare      여러 실험의 B0~B3 비교 (V3 여러 실험 비교, V5)
  POST /api/baselines/                공개 Baseline(B0) 결과 등록 (팀원의 Starting Kit 결과)
  GET  /api/baselines/                B0 목록
  GET  /api/baselines/{baseline_id}   B0 하나
  GET  /improve                       V5 모델 개선 실험 화면
"""
import json

from flask import render_template, request
from flask_restx import Resource, fields

import improve

PublicBaseline = None  # register() 에서 만드는 DB 테이블 (학생 모델과 구분 저장)


def register(A):
    """A = app.py 모듈. 이 함수 안에서 Namespace·Resource 를 만들어 A.api 에 붙입니다."""
    global PublicBaseline
    api, db = A.api, A.db
    V = A.SCHEMA_VERSION

    class PublicBaselineTable(db.Model):
        """B0: 공개 Baseline(NeurIPS Starting Kit) 결과. 학생이 직접 학습한 모델(TrainedModel)과 따로 저장합니다."""

        __tablename__ = "public_baseline"
        baseline_id = db.Column(db.String(40), primary_key=True)  # b0_ + UUID
        name = db.Column(db.String(100), nullable=False)
        dataset_id = db.Column(db.String(20), nullable=False)
        scenario = db.Column(db.String(2))
        history = db.Column(db.String(10))  # early / late / null
        source_url = db.Column(db.String(300))
        commit_hash = db.Column(db.String(64))
        metrics = db.Column(db.JSON, nullable=False)  # {accuracy{forget,retain,test}, gap{...}, mia_auc}
        cost = db.Column(db.JSON)  # {seconds, gradient_updates}
        training_seconds = db.Column(db.Float)
        notes = db.Column(db.Text)
        created_at = db.Column(db.DateTime(timezone=True), default=A.utc_now)

    PublicBaseline = PublicBaselineTable
    with A.app.app_context():
        db.create_all()  # 새 테이블만 만듭니다 (기존 테이블은 그대로)

    # ------------------------------------------------------------- 화면 (V5)
    def improve_page():
        """Step 4 화면 (모델 개선 실험). /api/models, /api/improvements, /api/baselines 를 부릅니다."""
        return render_template("improve.html")

    A.app.add_url_rule("/improve", "improve_page", improve_page)

    # ============================================================ models 목록
    ns_models = A.ns_models

    model_brief = api.model("ModelBrief", {
        "model_id": fields.String(example="model_3f2a..."),
        "job_id": fields.String(example="job_9c21..."),
        "split_id": fields.String(example="split_20835ba5092846d1"),
        "deletion_request_id": fields.String(description="없으면 null (Train 전체로 학습, Memory Bank 없음)"),
        "model_tag": fields.String(description="B1 기본 / B2 개선", example="B2"),
        "config": fields.Raw(description="학습 설정 (구조, Optimizer, 정규화, 증강, 조기 종료, 시드)"),
        "status": fields.String(example="succeeded"),
        "training_seconds": fields.Float(description="학습 시간 (초). 끝나기 전·Step 4 이전 모델은 null"),
        "epochs_run": fields.Integer(description="실제로 학습한 에폭 수 (조기 종료 포함)"),
        "best_epoch": fields.Integer(),
        "stopped_early": fields.Boolean(),
        "val_accuracy": fields.Float(description="최종 Validation 정확도 (설정 선택 기준)"),
        "test_accuracy": fields.Float(description="최종 Public Test 정확도 (기록용, 설정 선택에 쓰지 않음)"),
        "num_parameters": fields.Integer(),
        "created_at": fields.DateTime(),
    })
    model_list = api.model("ModelList", {
        "schema_version": fields.String(example=V),
        "items": fields.List(fields.Nested(model_brief)),
        "total": fields.Integer(),
    })

    def brief(m):
        job = db.session.get(A.Job, m.job_id)
        result = (job.result if job else None) or {}
        final = result.get("final") or {}
        return {
            "model_id": m.model_id, "job_id": m.job_id, "split_id": m.split_id,
            "deletion_request_id": m.deletion_request_id,
            "model_tag": improve.model_tag(m.config), "config": m.config,
            "status": job.status if job else None,
            "training_seconds": result.get("training_seconds"),
            "epochs_run": result.get("epochs_run", len(result.get("history") or []) or None),
            "best_epoch": result.get("best_epoch"),
            "stopped_early": result.get("stopped_early"),
            "val_accuracy": (final.get("validation") or {}).get("accuracy"),
            "test_accuracy": (final.get("public_test") or {}).get("accuracy"),
            "num_parameters": result.get("num_parameters"),
            "created_at": m.created_at,
        }

    @ns_models.route("/")
    @ns_models.param("split_id", "이 분할로 학습한 모델만", _in="query")
    @ns_models.param("deletion_request_id", "이 삭제 요청으로 학습한 모델만", _in="query")
    @ns_models.param("model_tag", "B1 / B2", _in="query")
    @ns_models.param("limit", "최대 개수 (기본 50)", _in="query")
    class ModelList(Resource):
        @ns_models.doc("모델 목록")
        @ns_models.marshal_with(model_list)
        def get(self):
            """학습한 모델 목록 (최근 것부터). Step 4 화면의 B1/B2 비교·학습 곡선에 씁니다"""
            q = A.TrainedModel.query
            if request.args.get("split_id"):
                q = q.filter_by(split_id=request.args["split_id"])
            if request.args.get("deletion_request_id"):
                q = q.filter_by(deletion_request_id=request.args["deletion_request_id"])
            try:
                limit = min(max(int(request.args.get("limit", 50)), 1), 500)
            except ValueError:
                ns_models.abort(400, "limit 은 정수여야 합니다")
            items = [brief(m) for m in q.order_by(A.TrainedModel.created_at.desc()).all()]
            tag = request.args.get("model_tag")
            if tag:
                items = [i for i in items if i["model_tag"] == tag]
            return {"schema_version": V, "items": items[:limit], "total": len(items)}

    # ============================================================ improvements
    ns = api.namespace("improvements", description="Step 4 모델 개선: 설정 목록, B0~B3 비교")

    @ns.route("/options")
    class ImprovementOptions(Resource):
        @ns.doc("설정 목록")
        def get(self):
            """POST /api/models/train 과 POST /api/unlearning(M2) 에 넣을 수 있는 설정의 기본값과 범위"""
            return {
                "schema_version": V,
                "train": {
                    "defaults": improve.DEFAULT_CONFIG,
                    "choices": {k: [c for c in v if c] for k, v in improve.CHOICES.items()},
                    "ranges": {k: {"min": lo, "max": hi, "integer": i}
                               for k, (lo, hi, i) in improve.NUMBER_RANGES.items()},
                    "architectures": improve.ARCHITECTURES,
                },
                "fine_tuning": {
                    "defaults": {"ft_steps": A.history.DEFAULT_CONFIG["ft_steps"],
                                 "ft_lr": A.history.DEFAULT_CONFIG["ft_lr"], **improve.FT_DEFAULTS},
                    "choices": {k: list(v) for k, v in improve.FT_CHOICES.items()},
                    "early_stopping_example": {"check_every": 10, "patience": 2},
                },
                "model_tags": {
                    "B0": "공개 Baseline (Starting Kit 결과, /api/baselines 에 등록)",
                    "B1": "직접 학습한 기본 CNN (명세서 7장 기본 설정)",
                    "B2": "학습 설정을 바꾼 개선 CNN",
                    "B3": "개선한 Fine-tuning(M2) 설정을 적용한 결과",
                },
            }

    def experiment_rows(e):
        """끝난 실험의 metrics.json + 다시 실행한 결과 (GET .../metrics 와 같은 내용) + model_tag."""
        rows = json.loads((A.experiment_dir(e.experiment_id) / "metrics.json").read_text())["rows"]
        for run in A.ExperimentRun.query.filter_by(experiment_id=e.experiment_id).order_by(A.ExperimentRun.created_at):
            row_file = A.ARTIFACTS_DIR / "unlearning" / run.run_id / "row.json"
            if A.job_status(run.job_id) == "succeeded" and row_file.is_file():
                rows.append(json.loads(row_file.read_text()))
        base = db.session.get(A.TrainedModel, (e.config or {}).get("model_id"))
        return improve.tag_rows(rows, base.config if base else {})

    def baseline_view(b):
        return {"schema_version": V, "baseline_id": b.baseline_id, "model_tag": "B0", "name": b.name,
                "dataset_id": b.dataset_id, "scenario": b.scenario, "history": b.history,
                "source_url": b.source_url, "commit_hash": b.commit_hash, "metrics": b.metrics,
                "cost": b.cost, "training_seconds": b.training_seconds, "notes": b.notes,
                "created_at": b.created_at}

    def jsonable(d):
        return {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in d.items()}

    compare_model = api.model("ImprovementCompare", {
        "schema_version": fields.String(example=V),
        "experiments": fields.Raw(description="[{experiment_id, status, dataset_id, scenario, run_mode, "
                                              "model_tag, base_model{...학습 설정·시간·정확도}, rows[...metrics 행 + model_tag]}]"),
        "baselines": fields.Raw(description="이 실험들과 같은 데이터셋의 B0 결과"),
        "class_names": fields.Raw(description="데이터셋별 클래스 이름"),
    })

    @ns.route("/compare")
    @ns.param("experiment_ids", "쉼표로 구분한 실험 ID (최대 12개). 예: exp_a,exp_b", _in="query", required=True)
    @ns.response(400, "실험 ID 가 없거나 너무 많습니다")
    class ImprovementCompare(Resource):
        @ns.doc("B0~B3 비교")
        @ns.marshal_with(compare_model)
        def get(self):
            """여러 실험(B1/B2 Base)과 다시 실행한 Fine-tuning(B3), 등록된 B0 를 한 번에 돌려준다

            끝나지 않은 실험은 rows 가 빈 목록이고 status 로 알 수 있습니다. 없는 ID 는 status 가 not_found 입니다.
            """
            ids = [s.strip() for s in request.args.get("experiment_ids", "").split(",") if s.strip()]
            ids = list(dict.fromkeys(ids))
            if not ids or len(ids) > 12:
                ns.abort(400, "experiment_ids 에 실험 ID 를 1~12개 넣으십시오 (쉼표로 구분)")
            out, datasets = [], set()
            for eid in ids:
                e = db.session.get(A.Experiment, eid)
                if e is None:
                    out.append({"experiment_id": eid, "status": "not_found", "rows": []})
                    continue
                split = db.session.get(A.Split, e.split_id)
                req = db.session.get(A.DeletionRequest, e.deletion_request_id)
                base = db.session.get(A.TrainedModel, (e.config or {}).get("model_id"))
                status = A.job_status(e.job_id)
                done = status == "succeeded" and (A.experiment_dir(eid) / "metrics.json").is_file()
                datasets.add(split.dataset_id)
                out.append({
                    "experiment_id": eid, "status": status, "dataset_id": split.dataset_id,
                    "split_id": e.split_id, "deletion_request_id": e.deletion_request_id,
                    "scenario": req.scenario if req else None, "run_mode": e.run_mode,
                    "model_tag": improve.model_tag(base.config if base else {}),
                    "base_model": jsonable(brief(base)) if base else None,
                    "rows": experiment_rows(e) if done else [],
                    "created_at": e.created_at.isoformat() if e.created_at else None,
                })
            baselines = [jsonable(baseline_view(b)) for b in PublicBaseline.query.filter(
                PublicBaseline.dataset_id.in_(sorted(datasets))).order_by(PublicBaseline.created_at)]
            return {"schema_version": V, "experiments": out, "baselines": baselines,
                    "class_names": {d: A.DATASETS[d]["class_names"] for d in datasets}}

    # ============================================================ baselines (B0)
    ns_b = api.namespace("baselines", description="B0 공개 Baseline 결과 (학생 모델과 구분 저장)")

    subset_values = api.model("SubsetValues", {
        "forget": fields.Float(example=0.62), "retain": fields.Float(example=0.71), "test": fields.Float(example=0.58),
    })
    baseline_metrics = api.model("BaselineMetrics", {
        "accuracy": fields.Nested(subset_values, required=True, description="Forget / Retain / Public Test 정확도 (0~1)"),
        "gap": fields.Nested(subset_values, allow_null=True, description="Reference 와의 Prediction Gap (있으면)"),
        "mia_auc": fields.Float(description="MIA ROC-AUC (있으면)", example=0.55),
    })
    baseline_input = api.model("BaselineInput", {
        "name": fields.String(required=True, description="결과 이름", example="Starting Kit fine-tune baseline"),
        "dataset_id": fields.String(required=True, enum=["cifar10", "svhn"], example="cifar10"),
        "scenario": fields.String(enum=["S1", "S2"], description="삭제 시나리오 (있으면)", example="S1"),
        "history": fields.String(enum=["early", "late"], description="학습 이력 조건 (있으면)"),
        "source_url": fields.String(description="공개 코드 주소"),
        "commit_hash": fields.String(description="실행한 commit hash (명세서 Step 1 필수 기록)"),
        "metrics": fields.Nested(baseline_metrics, required=True),
        "cost": fields.Raw(description="{seconds, gradient_updates}", example={"seconds": 12.3}),
        "training_seconds": fields.Float(description="Baseline 모델 학습 시간 (초)"),
        "notes": fields.String(),
    })
    baseline_model = api.inherit("Baseline", baseline_input, {
        "schema_version": fields.String(example=V),
        "baseline_id": fields.String(readonly=True, example="b0_3f2a..."),
        "model_tag": fields.String(example="B0"),
        "created_at": fields.DateTime(),
    })

    @ns_b.route("/")
    class BaselineList(Resource):
        @ns_b.doc("B0 목록", params={"dataset_id": {"description": "이 데이터셋의 결과만", "in": "query"}})
        @ns_b.marshal_list_with(baseline_model)
        def get(self):
            """등록된 B0 결과 목록"""
            q = PublicBaseline.query
            if request.args.get("dataset_id"):
                q = q.filter_by(dataset_id=request.args["dataset_id"])
            return [baseline_view(b) for b in q.order_by(PublicBaseline.created_at)]

        @ns_b.doc("B0 등록")
        @ns_b.expect(baseline_input, validate=True)
        @ns_b.response(400, "값이 0~1 범위가 아닙니다")
        @ns_b.marshal_with(baseline_model, code=201)
        def post(self):
            """팀원이 Starting Kit 로 얻은 공개 Baseline 결과를 B0 로 등록한다 (학습은 하지 않음)"""
            p = api.payload
            metrics = p["metrics"]
            for group in ("accuracy", "gap"):
                for k, v in (metrics.get(group) or {}).items():
                    if v is not None and not 0 <= v <= 1:
                        ns_b.abort(400, f"metrics.{group}.{k} 는 0~1 사이여야 합니다")
            if metrics.get("mia_auc") is not None and not 0 <= metrics["mia_auc"] <= 1:
                ns_b.abort(400, "metrics.mia_auc 는 0~1 사이여야 합니다")
            b = PublicBaseline(
                baseline_id=A.new_id("b0"), name=p["name"], dataset_id=p["dataset_id"],
                scenario=p.get("scenario"), history=p.get("history"), source_url=p.get("source_url"),
                commit_hash=p.get("commit_hash"), metrics=metrics, cost=p.get("cost"),
                training_seconds=p.get("training_seconds"), notes=p.get("notes"))
            db.session.add(b)
            db.session.commit()
            return baseline_view(b), 201, {"Location": f"/api/baselines/{b.baseline_id}"}

    @ns_b.route("/<string:baseline_id>")
    @ns_b.param("baseline_id", "B0 ID (b0_...)")
    @ns_b.response(404, "그 ID 의 B0 가 없습니다")
    class BaselineItem(Resource):
        @ns_b.doc("B0 보기")
        @ns_b.marshal_with(baseline_model)
        def get(self, baseline_id):
            """B0 하나를 돌려준다"""
            b = db.session.get(PublicBaseline, baseline_id)
            if b is None:
                ns_b.abort(404, f"{baseline_id} 가 없습니다")
            return baseline_view(b)
