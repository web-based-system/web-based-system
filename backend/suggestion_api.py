"""제안 기능 API: 삭제 후보 지정 + 후보 삭제 + 가중치 빼기 (flask-restx Namespace / Resource).

app.py 의 기존 코드를 고치지 않으려고 따로 둔 파일입니다 (step4_api.py 와 같은 방식). app.py 맨 아래에서
    import suggestion_api
    suggestion_api.register(sys.modules[__name__])
로 app.py 의 api·db·테이블·도우미 함수를 넘겨받습니다. 학습·삭제 계산은 candidate_unlearning.py 에 있습니다.

  GET  /api/candidate-runs/options                     기본 설정, 판단 기준(임시값)
  POST /api/candidate-runs/                            삭제 후보 지정 + 후보를 맨 뒤에 몰아 학습 (가중치 변화 저장)
  GET  /api/candidate-runs/                            학습 목록
  GET  /api/candidate-runs/{run_id}                    학습 하나 (상태, 일정, 저장 용량)
  GET  /api/candidate-runs/{run_id}/candidates         후보 목록 (맨 뒤 조각부터 = 후보 삭제 순서)
  POST /api/candidate-runs/{run_id}/deletions          삭제 요청 (후보 삭제 / 일반 삭제, 삭제 사진 개수)
  GET  /api/candidate-runs/{run_id}/deletions          이 학습의 삭제 요청 목록 (방법·비용 비교)
  GET  /api/candidate-deletions/{deletion_id}          삭제 요청 하나 (고른 방법, 이유, 결과)

  POST /api/candidate-sets/                            ① 데이터셋을 고르고 삭제 후보 지정 (클래스·개수·시드)
  GET  /api/candidate-sets/                            지정한 후보 목록 (?dataset_id=)
  GET  /api/candidate-sets/{candidate_set_id}          후보 지정 하나
  POST /api/deletion-requests/candidate                ③ 후보 삭제 요청: 기존 삭제 요청과 같고, Episode 만 후보 사진
                                                       (deletion_request.is_candidate = True, scenario "C")

화면: / (Step 1) 의 ① 에서 삭제 후보 지정, ③ 의 "후보 삭제 요청" 버튼.
후보 삭제 요청을 불러오면 ③ 아래에 후보 학습(맨 뒤에 몰아 학습) · 후보 삭제 칸이 나옵니다.

후보 삭제 요청의 Episode 목록은 forget_requests.csv 가 아니라 DB(candidate_request 테이블)에 있습니다.
app.py 의 episode_ids() 를 아래 register() 에서 감싸서, 후보 삭제 요청이면 DB 의 목록을 돌려주게 합니다
(M0 학습, Memory Bank, 실험 등 기존 흐름을 그대로 쓸 수 있음).

S3 커스텀: 삭제 요청(S1/S2) 없이 분할의 Train 에서 후보(클래스·개수)를 직접 고릅니다.
  Base 모델은 후보를 뺀 Train 으로 이 작업 안에서 먼저 학습합니다 (후보를 본 적 없는 Base).
"""
import numpy as np
from flask import request
from flask_restx import Resource, fields

import candidate_unlearning as cu
import cnn
import history
import improve

SELF_BASE = "self"  # model_id 자리에 이 값이면: 후보 학습 작업 안에서 Base 를 직접 학습 (S3 커스텀)


def register(A):
    """A = app.py 모듈."""
    api, db = A.api, A.db
    V = A.SCHEMA_VERSION

    class CandidateRun(db.Model):
        """삭제 후보를 맨 뒤에 몰아 학습한 실행 하나. 파일은 artifacts/candidate_runs/<run_id>/"""

        __tablename__ = "candidate_run"
        run_id = db.Column(db.String(40), primary_key=True)  # crun_ + UUID
        job_id = db.Column(db.String(40), nullable=False, unique=True)
        split_id = db.Column(db.String(40), nullable=False)
        deletion_request_id = db.Column(db.String(40), nullable=False)
        model_id = db.Column(db.String(40), nullable=False)
        candidate_source = db.Column(db.JSON, nullable=False)  # {"from", "class", "count"}
        candidate_ids = db.Column(db.JSON, nullable=False)
        run_mode = db.Column(db.String(10), nullable=False)
        config = db.Column(db.JSON, nullable=False)
        created_at = db.Column(db.DateTime(timezone=True), default=A.utc_now)

    class CandidateDeletion(db.Model):
        """CandidateRun 에 대한 삭제 요청 하나. 매번 학습이 끝난 원래 상태에서 따로 계산합니다."""

        __tablename__ = "candidate_deletion"
        deletion_id = db.Column(db.String(40), primary_key=True)  # cdel_ + UUID
        job_id = db.Column(db.String(40), nullable=False, unique=True)
        run_id = db.Column(db.String(40), nullable=False)
        mode = db.Column(db.String(10), nullable=False)  # candidate / general
        count = db.Column(db.Integer, nullable=False)
        method_requested = db.Column(db.String(10), nullable=False)  # auto / subtract / rollback
        deleted_ids = db.Column(db.JSON, nullable=False)
        decision = db.Column(db.JSON, nullable=False)
        created_at = db.Column(db.DateTime(timezone=True), default=A.utc_now)

    class CandidateSet(db.Model):
        """① 에서 지정한 삭제 후보 규칙. 실제 sample_id 는 분할의 Train 에서 고릅니다 (후보 삭제 요청을 만들 때)."""

        __tablename__ = "candidate_set"
        candidate_set_id = db.Column(db.String(40), primary_key=True)  # cset_ + UUID
        dataset_id = db.Column(db.String(20), nullable=False)
        candidate_class = db.Column(db.Integer)  # 없으면 모든 클래스
        count = db.Column(db.Integer, nullable=False)
        seed = db.Column(db.Integer, nullable=False)
        created_at = db.Column(db.DateTime(timezone=True), default=A.utc_now)

    class CandidateRequest(db.Model):
        """후보 삭제 요청의 Episode(= 후보 사진) 목록."""

        __tablename__ = "candidate_request"
        deletion_request_id = db.Column(db.String(40), primary_key=True)
        candidate_set_id = db.Column(db.String(40), nullable=False)
        sample_ids = db.Column(db.JSON, nullable=False)

    with A.app.app_context():
        db.create_all()
        # 이미 있던 DB 에는 deletion_request.is_candidate 칸이 없으므로 추가합니다 (기존 요청은 False)
        cols = {c["name"] for c in db.inspect(db.engine).get_columns("deletion_request")}
        if "is_candidate" not in cols:
            with db.engine.begin() as conn:
                conn.execute(db.text(
                    "ALTER TABLE deletion_request ADD COLUMN is_candidate BOOLEAN NOT NULL DEFAULT 0"))

    A.SCENARIOS.setdefault("C", "Candidate (삭제 후보)")
    original_episode_ids = A.episode_ids

    def episode_ids(data_dir, request_id):
        """후보 삭제 요청이면 DB 의 후보 목록, 아니면 원래대로 forget_requests.csv."""
        row = db.session.get(CandidateRequest, request_id)
        return sorted(row.sample_ids) if row else original_episode_ids(data_dir, request_id)

    A.episode_ids = episode_ids

    ns = api.namespace("candidate-runs", description="제안 기능: 삭제 후보를 맨 뒤에 몰아 학습 · 후보 삭제 · 가중치 빼기")
    ns_del = api.namespace("candidate-deletions", description="제안 기능: 삭제 요청 결과 (고른 방법과 이유)")

    def run_dir(run_id):
        return A.ARTIFACTS_DIR / "candidate_runs" / run_id

    def base_path(run_id, model_id):
        return run_dir(run_id) / "base.pt" if model_id == SELF_BASE else A.model_dir(model_id) / "base.pt"

    # ------------------------------------------------------------ 모델(스키마)
    options_model = api.model("CandidateOptions", {
        "schema_version": fields.String(example=V),
        "config": fields.Raw(description="학습 설정 기본값", example=cu.DEFAULT_CONFIG),
        "mock_overrides": fields.Raw(description="run_mode=mock 일 때 바뀌는 값", example=cu.MOCK_OVERRIDES),
        "subtract_rule": fields.Raw(description="가중치 빼기 판단 기준", example=cu.SUBTRACT_RULE),
        "rule_is_placeholder": fields.Boolean(example=False),
        "rule_source": fields.String(description="기준의 근거"),
        "modes": fields.List(fields.String, example=list(cu.MODES)),
        "methods": fields.List(fields.String, example=list(cu.METHODS)),
    })
    run_input = api.model("CandidateRunInput", {
        "split_id": fields.String(required=True, example="split_20835ba5092846d1"),
        "deletion_request_id": fields.String(
            description="주면 후보를 이 삭제 요청(S1/S2)의 Episode 에서 고릅니다. 비우면 S3 커스텀: Train 전체에서 고르고 "
                        "Base 도 후보를 뺀 Train 으로 새로 학습합니다", example="cifar10_seed21_S1"),
        "model_id": fields.String(description="(삭제 요청이 있을 때) Base 모델 M0. 비우면 먼저 학습합니다"),
        "candidate_class": fields.Integer(min=0, max=9, description="이 클래스에서만 후보를 고름 (비우면 전체)"),
        "candidate_count": fields.Integer(min=1, description="후보 수 (S3 는 필수, S1/S2 는 비우면 Episode 전부)",
                                          example=500),
        "run_mode": fields.String(enum=["mock", "research"], example="research"),
        "config": fields.Raw(description="학습 설정 (GET /options 의 config 키)", example={"slice_size": 50}),
    })
    run_model = api.model("CandidateRun", {
        "schema_version": fields.String(example=V),
        "run_id": fields.String(example="crun_3f2a..."),
        "job_id": fields.String(example="job_9c21..."),
        "split_id": fields.String(),
        "deletion_request_id": fields.String(),
        "model_id": fields.String(),
        "candidate_source": fields.Raw(example={"from": "cifar10_seed21_S1", "class": None, "count": 500}),
        "candidate_count": fields.Integer(example=500),
        "run_mode": fields.String(),
        "config": fields.Raw(),
        "status": fields.String(example="succeeded"),
        "progress": fields.Raw(),
        "result": fields.Raw(description="일정 요약, 저장 용량(Checkpoint·가중치 변화), 학습 시간, 정확도"),
        "error": fields.Raw(),
        "created_at": fields.DateTime(),
    })
    candidate_item = api.model("CandidateItem", {
        "order": fields.Integer(description="후보 삭제 순서 (0 = 가장 먼저 지움)"),
        "sample_id": fields.String(example="cifar10_train_000123"),
        "label": fields.Integer(),
        "slice": fields.Integer(description="조각 번호 (클수록 뒤)"),
        "first_step": fields.Integer(),
        "last_step": fields.Integer(),
        "count": fields.Integer(description="학습한 횟수"),
    })
    candidate_list = api.model("CandidateList", {
        "schema_version": fields.String(example=V),
        "run_id": fields.String(),
        "total": fields.Integer(),
        "slices": fields.Raw(description="조각별 {slice, start_step, end_step, count}"),
        "items": fields.List(fields.Nested(candidate_item)),
        "limit": fields.Integer(), "offset": fields.Integer(),
    })
    deletion_input = api.model("CandidateDeletionInput", {
        "mode": fields.String(required=True, enum=list(cu.MODES), example="candidate",
                              description="candidate: 후보 삭제 (맨 뒤 후보부터 자동) · general: 일반 삭제 (core 의 Base 사진)"),
        "count": fields.Integer(min=1, description="삭제 사진 개수", example=20),
        "sample_ids": fields.List(fields.String, description="general 에서 지울 사진을 직접 줄 때 (count 대신)"),
        "method": fields.String(enum=list(cu.METHODS), example="auto",
                                description="auto: 기준대로 자동 선택 · subtract / rollback: 직접 고름 (비교용)"),
        "rule": fields.Raw(description="이번 요청에만 쓸 판단 기준", example=cu.SUBTRACT_RULE),
        "compute_reference": fields.Boolean(example=True,
                                            description="처음부터 그 사진 없이 학습한 Reference 와 비교 (Gap)"),
    })
    deletion_model = api.model("CandidateDeletion", {
        "schema_version": fields.String(example=V),
        "deletion_id": fields.String(example="cdel_..."),
        "job_id": fields.String(),
        "run_id": fields.String(),
        "mode": fields.String(example="candidate"),
        "count": fields.Integer(example=20),
        "method_requested": fields.String(example="auto"),
        "decision": fields.Raw(description="{method: subtract|rollback, reason, rule, checks, stats}"),
        "deleted_ids": fields.List(fields.String),
        "status": fields.String(),
        "progress": fields.Raw(),
        "result": fields.Raw(description="비용(시간·재학습 Step·읽은 용량) + 지표(정확도, Reference 와의 Gap)"),
        "error": fields.Raw(),
        "created_at": fields.DateTime(),
    })

    def job_parts(job_id):
        job = db.session.get(A.Job, job_id)
        return {"status": job.status, "progress": job.progress, "result": job.result, "error": job.error}

    def run_view(r):
        return {"schema_version": V, "run_id": r.run_id, "job_id": r.job_id, "split_id": r.split_id,
                "deletion_request_id": r.deletion_request_id, "model_id": r.model_id,
                "candidate_source": r.candidate_source, "candidate_count": len(r.candidate_ids),
                "run_mode": r.run_mode, "config": r.config, "created_at": r.created_at, **job_parts(r.job_id)}

    def deletion_view(d):
        return {"schema_version": V, "deletion_id": d.deletion_id, "job_id": d.job_id, "run_id": d.run_id,
                "mode": d.mode, "count": d.count, "method_requested": d.method_requested,
                "decision": d.decision, "deleted_ids": d.deleted_ids, "created_at": d.created_at,
                **job_parts(d.job_id)}

    def get_run_or_abort(namespace, run_id):
        r = db.session.get(CandidateRun, run_id)
        if r is None:
            namespace.abort(404, f"{run_id} 후보 학습이 없습니다")
        return r

    # ------------------------------------------------------------ 백그라운드 작업
    def load_train(v):
        data_dir = A.PROJECT_ROOT / v["data_dir"]
        train_ids, train_labels = A.split_samples(data_dir, v["dataset_id"], "train")
        images = A.load_images(train_ids)
        test_ids, test_labels = A.split_samples(data_dir, v["dataset_id"], "public_test")
        return (history.ImageStore(train_ids, images, train_labels), dict(zip(train_ids, train_labels.tolist())),
                (A.load_images(test_ids), test_labels))

    def run_work(run_id, v):
        def work(report):
            cfg = v["config"]
            out = run_dir(run_id)
            out.mkdir(parents=True, exist_ok=True)
            report("loading_data", 0.02, "이미지 읽는 중")
            store, label_of, (test_x, test_y) = load_train(v)
            if v["model_id"] == SELF_BASE:  # S3 커스텀: 후보를 뺀 Train 으로 Base 학습
                hidden = set(v["candidate_ids"])
                base_ids = [s for s in label_of if s not in hidden]
                data_dir = A.PROJECT_ROOT / v["data_dir"]
                val_ids, val_y = A.split_samples(data_dir, v["dataset_id"], "validation")
                bx, by = store.images[[store.index[s] for s in base_ids]], np.array([label_of[s] for s in base_ids])
                base_cfg = {**A.DEFAULT_TRAIN_CONFIG, "seed": cfg["seed"], **({"epochs": 1} if v["mock"] else {})}
                improve.train_model(bx, by, A.load_images(val_ids), val_y, test_x, test_y, base_cfg,
                                    save_path=out / "base.pt",
                                    report=lambda f, msg: report("base_training", 0.05 + 0.45 * f, f"Base {msg}"))
                start = 0.5
            else:
                m = db.session.get(A.TrainedModel, v["model_id"])
                if A.job_status(m.job_id) != "succeeded":
                    raise RuntimeError(f"Base 모델 {v['model_id']} 학습이 끝나지 않았습니다 ({A.job_status(m.job_id)})")
                ep = set(A.episode_ids(A.PROJECT_ROOT / v["data_dir"], v["deletion_request_id"]))
                base_ids = [s for s in label_of if s not in ep]
                start = 0.05
            steps = cu.make_schedule(base_ids, v["candidate_ids"], cfg["seed"], cfg)
            model, cost = cu.train_run(base_path(run_id, v["model_id"]), steps, store, cfg, cfg["seed"], out,
                                       lambda f, msg: report("training", start + (0.95 - start) * f, msg))
            n_core = sum(1 for s in steps if s["stage"] == "core")
            return {
                "run_id": run_id,
                "schedule": {"total_steps": len(steps), "core_steps": n_core, "candidate_steps": len(steps) - n_core,
                             "slices": len({s["slice"] for s in steps if s["stage"] == "candidate"}),
                             "trained_count": len({sid for s in steps for sid in s["ids"]})},
                "storage": {"checkpoint_bytes": cost["checkpoint_bytes"], "update_bytes": cost["update_bytes"],
                            "update_steps": cost["update_steps"], "update_scope": cfg["update_scope"],
                            "update_bytes_if_all_float32": cost["update_bytes_if_all_float32"],
                            "num_checkpoints": len(cost["checkpoint_steps"]), "num_weights": cost["num_weights"],
                            "update_dtype": cfg["update_dtype"]},
                "checkpoint_steps": cost["checkpoint_steps"],
                "cost": {"seconds": cost["seconds"], "gradient_updates": cost["gradient_updates"]},
                "test_accuracy": history.accuracy(cnn.predict(model, test_x)[0], test_y),
                "files": {"dir": A.rel_path(out)},
            }
        return work

    def deletion_work(deletion_id, v, deleted, decision, compute_reference):
        def work(report):
            out = run_dir(v["run_id"])
            cfg = v["config"]
            report("loading_data", 0.05, "이미지 읽는 중")
            store, label_of, (test_x, test_y) = load_train(v)
            steps = cu.load_steps(out)
            deleted_set = set(deleted)
            core = sorted({sid for s in steps if s["stage"] == "core" for sid in s["ids"]} - deleted_set)
            rng = np.random.default_rng(cfg["seed"])
            retain = sorted(rng.choice(core, min(cfg["eval_retain"], len(core)), replace=False).tolist())

            def images(ids):
                return store.images[[store.index[s] for s in ids]], np.array([label_of[s] for s in ids])

            subsets = {"forget": images(deleted), "retain": images(retain), "test": (test_x, test_y)}

            def probs(model):
                return {k: cnn.predict(model, x)[0] for k, (x, _) in subsets.items()}

            report("unlearning", 0.2, f"{decision['method']} 실행")
            if decision["method"] == "subtract":
                model, cost = cu.subtract_updates(out, steps, deleted)
            else:
                model, cost = cu.rollback_retrain(out, steps, deleted, store, cfg)
            after = probs(model)
            before = probs(cu.load_final(out))

            def acc(p):
                return {k: history.accuracy(p[k], subsets[k][1]) for k in subsets}

            metrics = {"accuracy": {"before": acc(before), "after": acc(after)}}
            if compute_reference:
                report("reference", 0.55, "Reference (처음부터 그 사진 없이) 학습")
                ref_model, ref_cost = cu.reference_retrain(base_path(v["run_id"], v["model_id"]), steps, deleted,
                                                           store, cfg, cfg["seed"])
                ref = probs(ref_model)
                metrics["accuracy"]["reference"] = acc(ref)
                metrics["gap"] = {
                    "before": {k: history.mean_gap(before[k], ref[k]) for k in subsets},
                    "after": {k: history.mean_gap(after[k], ref[k]) for k in subsets},
                }
                metrics["max_abs_diff"] = round(max(float(np.abs(after[k] - ref[k]).max()) for k in subsets), 8)
                metrics["matches_reference"] = metrics["max_abs_diff"] <= 1e-4
                metrics["reference_cost"] = ref_cost
                cost["speedup_vs_reference"] = round(ref_cost["seconds"] / max(cost["seconds"], 1e-6), 2)
            return {"deletion_id": deletion_id, "method": decision["method"], "cost": cost, "metrics": metrics,
                    "eval_sets": {k: int(len(subsets[k][1])) for k in subsets}}
        return work

    # ------------------------------------------------------------ ① 삭제 후보 지정 / ③ 후보 삭제 요청
    ns_sets = api.namespace("candidate-sets", description="① 데이터셋을 고르고 삭제 후보 지정")
    set_input = api.model("CandidateSetInput", {
        "dataset_id": fields.String(required=True, example="cifar10"),
        "candidate_class": fields.Integer(min=0, max=9, description="이 클래스에서만 후보를 고름 (비우면 모든 클래스)"),
        "count": fields.Integer(required=True, min=1, description="후보 사진 수", example=500),
        "seed": fields.Integer(description="후보를 고르는 시드 (기본 21)", example=21),
    })
    set_model = api.model("CandidateSet", {
        "schema_version": fields.String(example=V),
        "candidate_set_id": fields.String(example="cset_3f2a..."),
        "dataset_id": fields.String(example="cifar10"),
        "candidate_class": fields.Integer(description="null 이면 모든 클래스"),
        "count": fields.Integer(example=500),
        "seed": fields.Integer(example=21),
        "created_at": fields.DateTime(),
    })
    cand_request_input = api.model("CandidateDeletionRequestInput", {
        "split_id": fields.String(required=True, example="split_20835ba5092846d1"),
        "candidate_set_id": fields.String(required=True, description="① 에서 지정한 삭제 후보", example="cset_3f2a..."),
    })

    def set_view(c):
        return {"schema_version": V, "candidate_set_id": c.candidate_set_id, "dataset_id": c.dataset_id,
                "candidate_class": c.candidate_class, "count": c.count, "seed": c.seed, "created_at": c.created_at}

    @ns_sets.route("/")
    class CandidateSetList(Resource):
        @ns_sets.doc("삭제 후보 목록")
        @ns_sets.param("dataset_id", "이 데이터셋의 후보 지정만", _in="query")
        @ns_sets.marshal_list_with(set_model)
        def get(self):
            """지정한 삭제 후보 목록 (최근 것부터)"""
            q = CandidateSet.query
            if request.args.get("dataset_id"):
                q = q.filter_by(dataset_id=request.args["dataset_id"])
            return [set_view(c) for c in q.order_by(CandidateSet.created_at.desc())]

        @ns_sets.doc("삭제 후보 지정")
        @ns_sets.expect(set_input, validate=True)
        @ns_sets.response(400, "데이터셋이 없거나 개수가 너무 많습니다")
        @ns_sets.marshal_with(set_model, code=201)
        def post(self):
            """데이터셋을 고르고 삭제 후보(클래스·개수·시드)를 지정합니다. 사진은 분할의 Train 에서 고릅니다"""
            p = api.payload
            if p["dataset_id"] not in A.DATASETS:
                ns_sets.abort(400, f"{p['dataset_id']} 데이터셋이 없습니다")
            per_class = A.SPLIT_SIZES_PER_CLASS["train"]
            limit = per_class if p.get("candidate_class") is not None else per_class * 10
            if p["count"] > limit:
                ns_sets.abort(400, f"후보는 {limit}장까지 지정할 수 있습니다 (분할 Train 의 크기)")
            c = CandidateSet(candidate_set_id=A.new_id("cset"), dataset_id=p["dataset_id"],
                             candidate_class=p.get("candidate_class"), count=p["count"], seed=p.get("seed", 21))
            db.session.add(c)
            db.session.commit()
            return set_view(c), 201

    @ns_sets.route("/<string:candidate_set_id>")
    @ns_sets.response(404, "그 ID 의 후보 지정이 없습니다")
    class CandidateSetItem(Resource):
        @ns_sets.doc("삭제 후보 보기")
        @ns_sets.marshal_with(set_model)
        def get(self, candidate_set_id):
            """후보 지정 하나"""
            c = db.session.get(CandidateSet, candidate_set_id)
            if c is None:
                ns_sets.abort(404, f"{candidate_set_id} 후보 지정이 없습니다")
            return set_view(c)

    ns_dels = A.ns_deletions

    @ns_dels.route("/candidate")
    class CandidateDeletionRequestCreate(Resource):
        @ns_dels.doc("후보 삭제 요청 만들기")
        @ns_dels.expect(cand_request_input, validate=True)
        @ns_dels.response(200, "같은 후보 삭제 요청이 이미 있어 그것을 돌려줍니다", A.deletion_model)
        @ns_dels.response(400, "분할이나 후보 지정이 없습니다")
        @ns_dels.marshal_with(A.deletion_model, code=201)
        def post(self):
            """기존 삭제 요청과 같지만, 삭제할 사진(Episode)이 ① 에서 지정한 후보 사진입니다 (is_candidate = True)"""
            p = api.payload
            split = db.session.get(A.Split, p["split_id"])
            if split is None:
                ns_dels.abort(400, f"{p['split_id']} 분할이 없습니다. 먼저 분할을 만드십시오")
            c = db.session.get(CandidateSet, p["candidate_set_id"])
            if c is None:
                ns_dels.abort(400, f"{p['candidate_set_id']} 후보 지정이 없습니다. ① 에서 먼저 지정하십시오")
            if c.dataset_id != split.dataset_id:
                ns_dels.abort(400, f"후보는 {c.dataset_id}, 분할은 {split.dataset_id} 입니다")
            request_id = f"{split.dataset_id}_seed{split.seed}_C_{c.candidate_set_id[5:13]}"
            old = db.session.get(A.DeletionRequest, request_id)
            if old is not None:
                return A.deletion_view(old), 200

            data_dir = A.PROJECT_ROOT / split.data_dir
            try:
                label_of = {r["sample_id"]: int(r["label"]) for r in A.train_rows(data_dir, split.dataset_id)}
            except A.PipelineError as e:
                A.abort_pipeline(ns_dels, e)

            def pick():
                pool = sorted(s for s, y in label_of.items() if c.candidate_class is None or y == c.candidate_class)
                if c.count > len(pool):
                    ns_dels.abort(400, f"이 분할의 Train 에서 고를 수 있는 후보는 {len(pool)}장입니다")
                return sorted(np.random.default_rng(c.seed).choice(pool, c.count, replace=False).tolist())

            episode = pick()
            ep_set = set(episode)
            base = [s for s in label_of if s not in ep_set]
            n = A.DATASETS[split.dataset_id]["num_classes"]
            config = {"dataset_id": split.dataset_id, "split_id": split.split_id, "scenario": "C",
                      "candidate_set_id": c.candidate_set_id, "candidate_class": c.candidate_class,
                      "count": c.count, "seed": c.seed}
            req = A.DeletionRequest(
                deletion_request_id=request_id, split_id=split.split_id, scenario="C", seed=split.seed,
                target_class=c.candidate_class,
                request_hash=A.sha256_json({"config": config, "episode_ids": episode}),
                forget_requests_sha256=A.sha256_json(episode),  # CSV 가 아니라 DB 에 있으므로 목록의 해시
                base_count=len(base), episode_count=len(episode),
                base_class_counts=[sum(1 for s in base if label_of[s] == k) for k in range(n)],
                episode_class_counts=[sum(1 for s in episode if label_of[s] == k) for k in range(n)],
                checks={"overlap_ids": 0, "union_equals_train": len(base) + len(episode) == len(label_of),
                        "episode_count_ok": len(episode) == c.count, "reproduced": pick() == episode},
                is_candidate=True)
            db.session.add(req)
            db.session.add(CandidateRequest(deletion_request_id=request_id, candidate_set_id=c.candidate_set_id,
                                            sample_ids=episode))
            db.session.commit()
            return A.deletion_view(req), 201, {"Location": f"/api/deletion-requests/{request_id}"}

    # ------------------------------------------------------------ Resource
    @ns.route("/options")
    class CandidateOptions(Resource):
        @ns.doc("기본 설정과 판단 기준")
        @ns.marshal_with(options_model)
        def get(self):
            """후보 학습 설정 기본값과 가중치 빼기 판단 기준 (지금은 임시값)"""
            return {"schema_version": V, "config": cu.DEFAULT_CONFIG, "mock_overrides": cu.MOCK_OVERRIDES,
                    "subtract_rule": cu.SUBTRACT_RULE, "rule_is_placeholder": False,
                    "rule_source": cu.RULE_SOURCE,
                    "modes": list(cu.MODES), "methods": list(cu.METHODS)}

    @ns.route("/")
    class CandidateRunList(Resource):
        @ns.doc("후보 학습 목록")
        @ns.marshal_list_with(run_model)
        def get(self):
            """후보 학습 목록 (최근 것부터)"""
            return [run_view(r) for r in CandidateRun.query.order_by(CandidateRun.created_at.desc())]

        @ns.doc("삭제 후보 지정 + 후보를 맨 뒤에 몰아 학습")
        @ns.expect(run_input, validate=True)
        @ns.response(400, "분할·삭제 요청·모델·설정이 틀렸습니다")
        @ns.marshal_with(run_model, code=202)
        def post(self):
            """삭제 후보를 정하고, Base 배치 → 후보 배치(맨 뒤) 순서로 학습합니다. Step 마다 가중치 변화를 저장합니다"""
            p = api.payload
            split, req = A.check_split_and_deletion(ns, p)
            run_mode = p.get("run_mode", "research")
            try:
                cfg = cu.make_config({"seed": split.seed, **(p.get("config") or {})}, run_mode)
            except ValueError as e:
                ns.abort(400, str(e))
            data_dir = A.PROJECT_ROOT / split.data_dir
            label_of = {r["sample_id"]: int(r["label"]) for r in A.train_rows(data_dir, split.dataset_id)}
            ep = A.episode_ids(data_dir, req.deletion_request_id) if req else sorted(label_of)
            cls = p.get("candidate_class")
            pool = [s for s in ep if cls is None or label_of[s] == cls]
            if not pool:
                ns.abort(400, f"클래스 {cls} 의 사진이 없습니다")
            if req is None and not p.get("candidate_count"):
                ns.abort(400, "S3 커스텀은 후보 수(candidate_count)를 넣으십시오")
            count = p.get("candidate_count") or len(pool)
            if count > len(pool):
                ns.abort(400, f"고를 수 있는 후보는 {len(pool)}장입니다")
            rng = np.random.default_rng(cfg["seed"])
            cands = sorted(rng.choice(pool, count, replace=False).tolist())

            if req is None:
                model_id = SELF_BASE
            elif p.get("model_id"):
                model_id = A.check_base_model(ns, p["model_id"], req).model_id
            else:
                model_id = A.start_base_for_experiment(split, req, run_mode)
            source = req.deletion_request_id if req else "S3"
            r = CandidateRun(run_id=A.new_id("crun"), job_id=A.new_id("job"), split_id=split.split_id,
                             deletion_request_id=source, model_id=model_id,
                             candidate_source={"from": source, "class": cls, "count": count},
                             candidate_ids=cands, run_mode=run_mode, config=cfg)
            db.session.add(r)
            db.session.add(A.Job(job_id=r.job_id, operation="candidate_run", target_id=r.run_id))
            db.session.commit()
            v = {"model_id": model_id, "data_dir": split.data_dir, "dataset_id": split.dataset_id,
                 "deletion_request_id": source, "candidate_ids": cands, "config": cfg, "mock": run_mode == "mock"}
            A.start_job(r.job_id, run_work(r.run_id, v))
            return run_view(r), 202, {"Location": f"/api/candidate-runs/{r.run_id}"}

    @ns.route("/<string:run_id>")
    @ns.param("run_id", "후보 학습 ID (crun_...)")
    @ns.response(404, "그 ID 의 후보 학습이 없습니다")
    class CandidateRunItem(Resource):
        @ns.doc("후보 학습 보기")
        @ns.marshal_with(run_model)
        def get(self, run_id):
            """후보 학습 하나 (상태, 일정, 저장 용량)"""
            return run_view(get_run_or_abort(ns, run_id))

    def finished_run(run_id):
        r = get_run_or_abort(ns, run_id)
        if A.job_status(r.job_id) != "succeeded":
            ns.abort(409, "후보 학습이 끝난 뒤에 할 수 있습니다")
        return r

    @ns.route("/<string:run_id>/candidates")
    @ns.param("run_id", "후보 학습 ID (crun_...)")
    @ns.param("limit", "한 번에 볼 개수 (기본 50, 최대 500)", _in="query")
    @ns.param("offset", "건너뛸 개수 (기본 0)", _in="query")
    @ns.response(404, "그 ID 의 후보 학습이 없습니다")
    @ns.response(409, "학습이 아직 끝나지 않았습니다")
    class CandidateList(Resource):
        @ns.doc("후보 목록")
        @ns.marshal_with(candidate_list)
        def get(self, run_id):
            """후보를 '후보 삭제 순서'(맨 뒤 조각부터)로 돌려줍니다"""
            r = finished_run(run_id)
            try:
                limit = min(max(int(request.args.get("limit", 50)), 1), 500)
                offset = max(int(request.args.get("offset", 0)), 0)
            except ValueError:
                ns.abort(400, "limit, offset 은 정수입니다")
            steps = cu.load_steps(run_dir(run_id))
            order = cu.candidates_latest_first(steps)
            split = db.session.get(A.Split, r.split_id)
            label_of = {x["sample_id"]: int(x["label"])
                        for x in A.train_rows(A.PROJECT_ROOT / split.data_dir, split.dataset_id)}
            slices = {}
            for i, s in enumerate(steps):
                if s["stage"] == "candidate":
                    d = slices.setdefault(s["slice"], {"slice": s["slice"], "start_step": i, "end_step": i + 1,
                                                       "count": 0})
                    d["end_step"] = i + 1
            for c in order:
                slices[c["slice"]]["count"] += 1
            items = [{"order": offset + i, "label": label_of.get(c["sample_id"]), **c}
                     for i, c in enumerate(order[offset:offset + limit])]
            return {"schema_version": V, "run_id": run_id, "total": len(order),
                    "slices": sorted(slices.values(), key=lambda d: d["slice"]), "items": items,
                    "limit": limit, "offset": offset}

    @ns.route("/<string:run_id>/deletions")
    @ns.param("run_id", "후보 학습 ID (crun_...)")
    @ns.response(404, "그 ID 의 후보 학습이 없습니다")
    class CandidateDeletionList(Resource):
        @ns.doc("삭제 요청 목록")
        @ns.marshal_list_with(deletion_model)
        def get(self, run_id):
            """이 후보 학습에 한 삭제 요청들 (방법·비용 비교용)"""
            get_run_or_abort(ns, run_id)
            q = CandidateDeletion.query.filter_by(run_id=run_id).order_by(CandidateDeletion.created_at.desc())
            return [deletion_view(d) for d in q]

        @ns.doc("삭제 요청")
        @ns.expect(deletion_input, validate=True)
        @ns.response(400, "입력이 틀렸습니다")
        @ns.response(409, "학습이 아직 끝나지 않았습니다")
        @ns.marshal_with(deletion_model, code=202)
        def post(self, run_id):
            """후보 삭제(맨 뒤 후보부터 자동) 또는 일반 삭제. 가중치 빼기 / rollback + 재학습 중 하나를 골라 실행합니다"""
            r = finished_run(run_id)
            p = api.payload
            mode, method = p["mode"], p.get("method", "auto")
            steps = cu.load_steps(run_dir(run_id))
            try:
                rule = cu.make_rule(p.get("rule"))
                if p.get("sample_ids"):
                    if mode != "general":
                        raise ValueError("sample_ids 는 일반 삭제(general)에서만 씁니다")
                    trained = {sid for s in steps for sid in s["ids"]}
                    unknown = [s for s in p["sample_ids"] if s not in trained]
                    if unknown:
                        raise ValueError(f"이 학습에 쓰지 않은 사진입니다: {unknown[:5]}")
                    deleted = sorted(set(p["sample_ids"]))
                else:
                    count = p.get("count")
                    if not count:
                        raise ValueError("삭제 사진 개수(count)를 넣으십시오")
                    deleted = (cu.pick_candidates(steps, count) if mode == "candidate"
                               else cu.pick_general(steps, count, r.config["seed"] + count))
                split = db.session.get(A.Split, r.split_id)
                total = len(A.train_rows(A.PROJECT_ROOT / split.data_dir, split.dataset_id))
                decision = cu.decide(steps, deleted, mode, method, rule, r.config, total_count=total)
            except ValueError as e:
                ns.abort(400, str(e))
            d = CandidateDeletion(deletion_id=A.new_id("cdel"), job_id=A.new_id("job"), run_id=run_id, mode=mode,
                                  count=len(deleted), method_requested=method, deleted_ids=deleted,
                                  decision=decision)
            db.session.add(d)
            db.session.add(A.Job(job_id=d.job_id, operation="candidate_delete", target_id=d.deletion_id))
            db.session.commit()
            split = db.session.get(A.Split, r.split_id)
            v = {"run_id": run_id, "model_id": r.model_id, "data_dir": split.data_dir,
                 "dataset_id": split.dataset_id, "config": r.config}
            A.start_job(d.job_id, deletion_work(d.deletion_id, v, deleted, decision,
                                                p.get("compute_reference", True)))
            return deletion_view(d), 202, {"Location": f"/api/candidate-deletions/{d.deletion_id}"}

    @ns_del.route("/<string:deletion_id>")
    @ns_del.param("deletion_id", "삭제 요청 ID (cdel_...)")
    @ns_del.response(404, "그 ID 의 삭제 요청이 없습니다")
    class CandidateDeletionItem(Resource):
        @ns_del.doc("삭제 요청 보기")
        @ns_del.marshal_with(deletion_model)
        def get(self, deletion_id):
            """고른 방법(가중치 빼기 / rollback + 재학습)과 이유, 비용, Reference 와의 Gap"""
            d = db.session.get(CandidateDeletion, deletion_id)
            if d is None:
                ns_del.abort(404, f"{deletion_id} 삭제 요청이 없습니다")
            return deletion_view(d)

    A.CandidateRun, A.CandidateDeletion = CandidateRun, CandidateDeletion
