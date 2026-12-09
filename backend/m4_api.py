"""Unlearning 방법(M4) API — flask-restx Namespace / Resource (강의노트 L7-2 방식).

app.py 의 기존 코드는 거의 고치지 않으려고 따로 둔 파일입니다 (step4_api.py, library_api.py 와 같은 방식).
app.py 맨 아래에서
    import m4_api
    m4_api.register(sys.modules[__name__])
로 api·db·도우미 함수를 넘겨받아 아래 API 와 /unlearning-improve 화면을 붙입니다.

  GET  /api/unlearning-methods/          만들어 둔 Unlearning 방법 목록
  GET  /api/unlearning-methods/presets   Baseline(= M2) · M4 v1 · M4 v2 설정값
  POST /api/unlearning-methods/          방법 만들기 → unlearning_method_id (um_...)
  GET  /api/unlearning-methods/{id}      방법 하나
  DELETE /api/unlearning-methods/{id}    방법과 전용 재실행·Ablation 결과 삭제
  GET  /unlearning-improve               Unlearning 개선 화면

만든 방법의 ID 는 두 곳에서 씁니다.
  POST /api/experiments  config.unlearning_method_id  → 실험이 Early/Late 모두에 M4 를 더 실행 (M0~M4)
  POST /api/unlearning   method "M4" + experiment_id + config.unlearning_method_id → 끝난 실험에 M4 만 다시 실행

계산은 m4.py (Flask 없음) 가 합니다. app.py 의 run_method 가 M4 일 때 run_m4_method 를 부릅니다.
"""
import numpy as np
from flask import render_template
from flask_restx import Resource, fields

import history
import m4

UnlearningMethod = None  # register() 에서 만드는 DB 테이블
_A = None


def register(A):
    global UnlearningMethod, _A
    _A = A
    api, db = A.api, A.db
    V = A.SCHEMA_VERSION

    class UnlearningMethodTable(db.Model):
        """저장한 Unlearning 방법 설정. 만든 뒤에는 바꾸지 않습니다 (실험이 그 시점의 설정을 복사해 둡니다)."""

        __tablename__ = "unlearning_method"
        method_id = db.Column(db.String(40), primary_key=True)  # um_ + UUID
        name = db.Column(db.String(80))
        preset = db.Column(db.String(20))  # baseline / v1 / v2 / custom
        params = db.Column(db.JSON, nullable=False)  # {older: {lr, steps, restore_best}, recent: {...}}
        created_at = db.Column(db.DateTime(timezone=True), default=A.utc_now)

    UnlearningMethod = UnlearningMethodTable
    with A.app.app_context():
        db.create_all()  # 새 테이블만 만듭니다

    ns = api.namespace("unlearning-methods", description="Unlearning 개선: M4(이력 기반 Retain Fine-tuning) 방법 만들기")

    side_model = api.model("M4Setting", {
        "lr": fields.Float(description="Fine-tuning 학습률 (0.000001 ~ 0.01). 기본 0.0001 = M2", example=0.0001),
        "steps": fields.Integer(description="Gradient Update 횟수 (1 ~ 200). 기본 50 = M2", example=50),
        "restore_best": fields.Boolean(description="10 Update 마다 Validation CE 를 재서 가장 낮았던 때로 되돌림 "
                                                   "(연속 2번 나아지지 않으면 중단). 기본 false = M2", example=False),
    })
    params_model = api.model("M4Params", {
        "older": fields.Nested(side_model, description="Episode 노출이 학습 이력 앞쪽 절반(≤100 Step)에 끝난 경우 (Early)"),
        "recent": fields.Nested(side_model, description="Episode 노출이 학습 이력 뒤쪽 절반에 끝난 경우 (Late)"),
    })
    method_input = api.model("UnlearningMethodInput", {
        "name": fields.String(description="이름 (선택, 80자). 저장소 닉네임으로도 쓰입니다", example="v2 복사본"),
        "preset": fields.String(enum=list(m4.PRESETS), description="시작 값. params 로 일부를 덮어쓸 수 있습니다 "
                                                                    "(비우면 baseline)", example="v2"),
        "params": fields.Nested(params_model, description="바꿀 값 (일부만 줘도 됨)"),
    })
    method_model = api.model("UnlearningMethod", {
        "schema_version": fields.String(example=V),
        "unlearning_method_id": fields.String(example="um_3f2a..."),
        "name": fields.String(),
        "preset": fields.String(description="baseline / v1 / v2 / custom (설정이 어느 프리셋과 같은지)"),
        "equals_m2": fields.Boolean(description="true 면 기존 M2 와 완전히 같은 계산"),
        "params": fields.Raw(example={"older": {"lr": 2.5e-05, "steps": 20, "restore_best": True},
                                     "recent": {"lr": 0.0003, "steps": 100, "restore_best": False}}),
        "created_at": fields.DateTime(),
    })
    list_model = api.model("UnlearningMethodList", {
        "schema_version": fields.String(example=V),
        "items": fields.List(fields.Nested(method_model)),
        "total": fields.Integer(),
    })
    preset_model = api.model("UnlearningMethodPreset", {
        "preset": fields.String(example="v2"),
        "label": fields.String(),
        "description": fields.String(),
        "params": fields.Raw(),
    })
    presets_model = api.model("UnlearningMethodPresets", {
        "schema_version": fields.String(example=V),
        "items": fields.List(fields.Nested(preset_model)),
        "limits": fields.Raw(description="입력 범위", example={"lr": [1e-06, 0.01], "steps": [1, 200]}),
        "rule": fields.String(description="older / recent 를 가르는 규칙 설명"),
    })

    def kind_of(params):
        for key, p in m4.PRESETS.items():
            if m4.normalize(p["params"]) == params:
                return key
        return "custom"

    def view(r):
        return {"schema_version": V, "unlearning_method_id": r.method_id, "name": r.name,
                "preset": r.preset, "equals_m2": r.params == m4.BASELINE, "params": r.params,
                "created_at": r.created_at}

    @ns.route("/")
    class MethodList(Resource):
        @ns.doc("Unlearning 방법 목록")
        @ns.marshal_with(list_model)
        def get(self):
            """만들어 둔 방법 (최근 것부터)"""
            rows = UnlearningMethod.query.order_by(UnlearningMethod.created_at.desc()).all()
            return {"schema_version": V, "items": [view(r) for r in rows], "total": len(rows)}

        @ns.doc("Unlearning 방법 만들기")
        @ns.expect(method_input, validate=True)
        @ns.response(400, "설정 값이 범위를 벗어났습니다")
        @ns.marshal_with(method_model, code=201)
        def post(self):
            """preset(기본 baseline = M2) 에서 시작해 params 로 바꾼 방법을 저장하고 ID 를 돌려준다"""
            body = api.payload
            preset = body.get("preset") or "baseline"
            if preset not in m4.PRESETS:
                ns.abort(400, f"preset 은 {', '.join(m4.PRESETS)} 중 하나입니다")
            base = m4.normalize(m4.PRESETS[preset]["params"])
            patch = body.get("params") or {}
            merged = {b: {**base[b], **(patch.get(b) or {})} for b in m4.BINS}
            try:
                params = m4.normalize(merged)
            except ValueError as e:
                ns.abort(400, str(e))
            name = (body.get("name") or "").strip()
            if len(name) > 80:
                ns.abort(400, "이름은 80자까지입니다")
            row = UnlearningMethod(method_id=A.new_id("um"), name=name or None, preset=kind_of(params),
                                   params=params)
            db.session.add(row)
            db.session.commit()
            return view(row), 201

    @ns.route("/presets")
    class MethodPresets(Resource):
        @ns.doc("프리셋")
        @ns.marshal_with(presets_model)
        def get(self):
            """Baseline(= M2) · M4 v1 · M4 v2 의 설정값과 입력 범위"""
            return {"schema_version": V,
                    "items": [{"preset": k, **{kk: p[kk] for kk in ("label", "description")},
                               "params": m4.normalize(p["params"])} for k, p in m4.PRESETS.items()],
                    "limits": {"lr": list(m4.LR_RANGE), "steps": list(m4.STEPS_RANGE)},
                    "rule": "Episode 이미지가 학습 이력에서 마지막으로 나온 Step 이 전체(200 Step)의 앞쪽 절반이면 older, "
                            "뒤쪽 절반이면 recent. 이 노출 시점만 보고 설정을 고릅니다."}

    @ns.route("/<string:method_id>")
    @ns.param("method_id", "Unlearning 방법 ID (um_...)")
    @ns.response(404, "그 ID 의 방법이 없습니다")
    class MethodItem(Resource):
        @ns.doc("Unlearning 방법 보기")
        @ns.marshal_with(method_model)
        def get(self, method_id):
            """방법 하나"""
            r = db.session.get(UnlearningMethod, method_id)
            if r is None:
                ns.abort(404, f"{method_id} 방법이 없습니다")
            return view(r)

        @ns.doc("Unlearning 방법과 연결된 실행 결과 삭제")
        @ns.response(409, "원본 실험 또는 Holdout이 참조하거나 작업이 대기 및 실행 중입니다")
        def delete(self, method_id):
            """등록된 방법, 단독 M4 재실행과 Ablation 기록 및 전용 파일을 정리합니다."""
            A.lock_job_records()
            method = db.session.get(UnlearningMethod, method_id)
            if method is None:
                ns.abort(404, f"{method_id} 방법이 없습니다")

            exp_config = A.Experiment.config
            experiments = db.session.scalars(
                db.select(A.Experiment.experiment_id)
                .where((exp_config["unlearning_method_id"].as_string() == method_id)
                       | (exp_config["m4"]["method_id"].as_string() == method_id))
                .order_by(A.Experiment.experiment_id)
            ).all()
            if experiments:
                ns.abort(409, f"이 방법을 참조하는 원본 실험이 있습니다. {', '.join(experiments)}",
                         experiment_ids=experiments)

            run_config = A.ExperimentRun.config
            applied_method = db.func.coalesce(
                run_config["m4"]["method_id"].as_string(), run_config["unlearning_method_id"].as_string(),
            )
            runs = db.session.scalars(
                db.select(A.ExperimentRun).filter_by(method="M4")
                .where(applied_method == method_id).order_by(A.ExperimentRun.run_id)
            ).all()
            if runs:
                finalizations = db.session.scalars(
                    db.select(A.HoldoutFinalization.finalization_id)
                    .where(A.HoldoutFinalization.run_id.in_([run.run_id for run in runs]))
                    .order_by(A.HoldoutFinalization.finalization_id)
                ).all()
                if finalizations:
                    ns.abort(409, f"이 방법의 재실행을 사용하는 Holdout이 있습니다. {', '.join(finalizations)}",
                             finalization_ids=finalizations)

            # 이전 버전은 방법 ID 양쪽에 입력된 공백도 DB에 저장했습니다.
            ablation_candidates = db.session.scalars(
                db.select(A.AblationRun).where(A.AblationRun.method_id.contains(method_id, autoescape=True))
                .order_by(A.AblationRun.ablation_id)
            ).all()
            ablations = [run for run in ablation_candidates if run.method_id.strip() == method_id]
            owners = [("unlearning", run.run_id) for run in runs]
            owners.extend(("ablation", run.ablation_id) for run in ablations)
            job_targets = {run.job_id: run.run_id for run in runs}
            job_targets.update({run.job_id: run.ablation_id for run in ablations})
            item_ids = [f"method:{method_id}", *(f"unlearning:{run.run_id}" for run in runs)]
            result = A.delete_record_with_artifacts(
                ns, method, owners=owners, dependent_records=[*runs, *ablations],
                job_targets=job_targets, item_ids=item_ids,
            )
            return {**result, "unlearning_method_id": method_id, "deleted_runs": len(runs),
                    "deleted_ablations": len(ablations)}

    def unlearning_improve_page():
        """Unlearning 개선 화면 (M4 방법 만들기). /api/unlearning-methods 를 부릅니다."""
        return render_template("unlearning_improve.html")

    A.app.add_url_rule("/unlearning-improve", "unlearning_improve_page", unlearning_improve_page)


# --------------------------------------------------------------------------- app.py 에서 부르는 도우미
def prepare_config(config, require=False):
    """config.unlearning_method_id 를 찾아 config["m4"] = {method_id, name, params} 로 복사해 둡니다.

    실험에 방법 설정을 복사해 두므로, 나중에 불러와도 그때의 M4 설정 그대로 보입니다.
    ID 가 없으면 config 에서 m4 를 지웁니다 (require=True 면 ID 가 꼭 있어야 함). 틀리면 ValueError.
    """
    raw = config.get("unlearning_method_id")
    if raw is not None and not isinstance(raw, str):
        raise ValueError("unlearning_method_id 는 문자열이어야 합니다")
    mid = (raw or "").strip()
    if not mid:
        config.pop("unlearning_method_id", None)
        if require and not config.get("m4"):
            raise ValueError("M4 에는 config.unlearning_method_id 가 필요합니다")
        if not require:
            config.pop("m4", None)
        return config
    row = _A.db.session.get(UnlearningMethod, mid)
    if row is None:
        raise ValueError(f"{mid} Unlearning 방법이 없습니다 (Unlearning 개선 화면에서 먼저 만드세요)")
    config["unlearning_method_id"] = mid
    config["m4"] = {"method_id": mid, "name": row.name, "params": row.params}
    return config


def run_m4_method(ctx, exp_out, hist, config, final_probs):
    """app.run_method 의 M4 분기. M2 와 같은 모양으로 (CNN 확률, 비용, rollback_check, 추가 값, 저장할 확률) 를 돌려줍니다."""
    A = _A
    m4cfg = config.get("m4")
    if not m4cfg:
        raise RuntimeError("M4 설정(config.m4)이 없습니다")
    batches = dict(np.load(exp_out / "batches.npz"))
    model, ref_model, cost, policy = m4.run(
        hist, exp_out / "checkpoints", batches, ctx["store"], config, config["seed"], m4cfg["params"],
        ctx.get("validation"), A.FINAL_STEP)
    probs, ref_probs = A.cnn_probs(model, ctx), A.cnn_probs(ref_model, ctx)
    saved = {f"ref_ft_{s}": ref_probs[s] for s in history.SUBSETS}
    extra = {
        "gap_vs_reference_ft": A.evaluate_state(ctx, probs, "del", ref_probs)["gap"],
        "unlearning_method_id": m4cfg["method_id"],
        "m4": {"name": m4cfg.get("name"), "bin": policy["bin"], "timing": policy["timing"],
               "applied": policy["applied"], "params": policy["params"],
               "equals_m2": policy["params"] == m4.BASELINE},
    }
    return probs, {**cost, "checkpoint_bytes": 0}, None, extra, saved
