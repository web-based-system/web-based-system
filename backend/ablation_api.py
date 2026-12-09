"""Ablation API — flask-restx Namespace / Resource (강의노트 L7-2 방식).

app.py 의 기존 코드는 고치지 않으려고 따로 둔 파일입니다 (m4_api.py, library_api.py 와 같은 방식).
app.py 맨 아래에서
    import ablation_api
    ablation_api.register(sys.modules[__name__])
로 api·db·도우미 함수를 넘겨받아 아래 API 와 /ablation 화면을 붙입니다.

  POST /api/ablations/                 끝난 실험 + Unlearning 방법 ID(M4) + 이력(early/late) 으로 Ablation 시작 (202, job_id)
  GET  /api/ablations/                 실행 목록 (?experiment_id= &unlearning_method_id= &history=)
  GET  /api/ablations/latest           같은 조건에서 가장 최근에 끝난 결과 (없으면 404)
  GET  /api/ablations/{ablation_id}    실행 하나 (끝났으면 변형별 지표·차이·결론 포함)
  GET  /api/ablations/{ablation_id}/csv  변형별 비교표 CSV (UTF-8 BOM)
  GET  /ablation                       Ablation 화면

변형 정의와 STEP 5 오프라인 Ablation 과의 대응은 ablation.py 맨 위 설명을 보세요.
계산은 ablation.py (Flask 없음) 와 m4.py / app.py 의 기존 M4 도구(run_m4_method, evaluate_state, make_row)가 합니다.
실험의 run_mode(mock / research) · 데이터셋(CIFAR-10 / SVHN) 설정은 실험 것을 그대로 따릅니다.
"""
import csv
import io
import json

import numpy as np
from flask import Response, render_template, request
from flask_restx import Resource, fields

import ablation
import history
import m4


def register(A):
    api, db = A.api, A.db
    V = A.SCHEMA_VERSION

    class AblationRunTable(db.Model):
        """Ablation 실행 하나. 결과는 artifacts/ablation/<ablation_id>/result.json"""

        __tablename__ = "ablation_run"
        ablation_id = db.Column(db.String(40), primary_key=True)  # abl_ + UUID
        job_id = db.Column(db.String(40), nullable=False, unique=True)
        experiment_id = db.Column(db.String(40), db.ForeignKey("experiment.experiment_id"), nullable=False)
        method_id = db.Column(db.String(40), nullable=False)  # unlearning_method_id (um_...)
        history = db.Column(db.String(10), nullable=False)  # early / late
        created_at = db.Column(db.DateTime(timezone=True), default=A.utc_now)

    Run = AblationRunTable
    with A.app.app_context():
        db.create_all()  # 새 테이블만 만듭니다

    ns = api.namespace("ablations", description="Ablation: M4 의 어떤 요소가 효과를 냈는지 변형별 비교 (이력 제거 · 배정 뒤집기 · Update 균등 · 복원 끔)")

    start_input = api.model("AblationInput", {
        "experiment_id": fields.String(required=True, description="끝난 실험 ID", example="exp_3f2a..."),
        "unlearning_method_id": fields.String(required=True, description="Ablation 할 M4 방법 ID (um_...)", example="um_3f2a..."),
        "history": fields.String(required=True, enum=["early", "late"], description="어느 학습 이력에 적용", example="early"),
    })
    run_model = api.model("AblationRun", {
        "schema_version": fields.String(example=V),
        "ablation_id": fields.String(example="abl_3f2a..."),
        "job_id": fields.String(example="job_3f2a..."),
        "experiment_id": fields.String(),
        "unlearning_method_id": fields.String(),
        "history": fields.String(example="early"),
        "status": fields.String(description="queued / running / succeeded / failed"),
        "created_at": fields.DateTime(),
    })
    list_model = api.model("AblationList", {
        "schema_version": fields.String(example=V),
        "items": fields.List(fields.Nested(run_model)),
        "total": fields.Integer(),
    })
    result_model = api.model("AblationResult", {
        "schema_version": fields.String(example=V),
        "ablation_id": fields.String(),
        "experiment_id": fields.String(),
        "unlearning_method_id": fields.String(),
        "history": fields.String(),
        "status": fields.String(),
        "applied_bin": fields.String(description="Episode 노출 시점으로 정해진 쪽 (older / recent). 변형은 이쪽 설정만 바꿉니다"),
        "timing": fields.Raw(description="{first, last, age, bin}: Episode 가 학습 이력에 나온 Step"),
        "run_mode": fields.String(description="실험의 run_mode (mock / research)"),
        "dataset_id": fields.String(),
        "variants": fields.Raw(description="[{id, label, short, description, applied, same_as, row, delta, conclusion}]. row 는 /metrics 의 한 줄과 같은 모양"),
        "reference": fields.Raw(description="같은 실험의 M0 · M2 row (있으면)"),
        "error": fields.Raw(),
    })

    def run_view(r):
        return {"schema_version": V, "ablation_id": r.ablation_id, "job_id": r.job_id,
                "experiment_id": r.experiment_id, "unlearning_method_id": r.method_id, "history": r.history,
                "status": A.job_status(r.job_id), "created_at": r.created_at}

    def result_file(ablation_id):
        return A.ARTIFACTS_DIR / "ablation" / ablation_id / "result.json"

    def full_view(r):
        out = run_view(r)
        f = result_file(r.ablation_id)
        if out["status"] == "succeeded" and f.is_file():
            return {**json.loads(f.read_text()), **{k: out[k] for k in ("schema_version", "status")}}
        job = db.session.get(A.Job, r.job_id)
        return {**out, "error": job.error if job else None}

    # ------------------------------------------------------------------ 계산 (백그라운드 작업)
    def ablation_work(ablation_id, v, hist, method_id, experiment_id):
        def work(report):
            exp_out = A.experiment_dir(experiment_id)
            report("loading_data", 0.04, "이미지와 Memory Bank 준비")
            ctx = A.build_context(v)
            pred = np.load(exp_out / "predictions.npz")
            final = {c: {s: pred[f"cnn_{c}_step{A.FINAL_STEP:03d}_{s}"] for s in history.SUBSETS}
                     for c in history.SCHEDULES}
            ref_p = final[history.REFERENCE_OF[hist]]
            m0 = A.evaluate_state(ctx, final[hist], "orig", ref_p)
            batches = dict(np.load(exp_out / "batches.npz"))
            timing = m4.exposure_timing(hist, batches)
            base_cfg = v["config"]
            variants = ablation.derive(base_cfg["m4"]["params"], timing["bin"])

            done, rows = {}, []
            n = len(variants)
            for i, var in enumerate(variants):
                if var["same_as"]:
                    row = done[var["same_as"]]
                else:
                    report("ablation", 0.1 + 0.85 * i / n, f"{hist} · {var['label']} ({i + 1}/{n})")
                    cfg = {**base_cfg, "m4": {**base_cfg["m4"], "params": var["params"]}}
                    probs, cost, rb, extra, _ = A.m4_api.run_m4_method(ctx, exp_out, hist, cfg, final)
                    row = A.make_row(ctx, hist, "M4", A.evaluate_state(ctx, probs, "del", ref_p), m0["gap"], cost,
                                     rb, extra=extra)
                    done[var["id"]] = row
                rows.append({k: var[k] for k in ("id", "label", "short", "description", "applied", "same_as")} | {"row": row})

            ref_rows = {}
            for r in json.loads((exp_out / "metrics.json").read_text())["rows"]:
                if r["history"] == hist and r["method"] in ("M0", "M2") and not r.get("run_id"):
                    ref_rows[r["method"]] = r
            result = {
                "schema_version": V, "ablation_id": ablation_id, "experiment_id": experiment_id,
                "unlearning_method_id": method_id, "history": hist, "status": "succeeded",
                "applied_bin": timing["bin"], "timing": timing, "run_mode": v.get("run_mode"),
                "dataset_id": v["dataset_id"], "variants": ablation.summarize(rows), "reference": ref_rows,
            }
            f = result_file(ablation_id)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(result, ensure_ascii=False))
            return {"ablation_id": ablation_id, "experiment_id": experiment_id, "history": hist,
                    "variants": [x["id"] for x in result["variants"]], "file": A.rel_path(f)}

        return work

    # ------------------------------------------------------------------ API
    @ns.route("/")
    class AblationList(Resource):
        @ns.doc("Ablation 목록")
        @ns.param("experiment_id", "실험 ID로 거르기", _in="query")
        @ns.param("unlearning_method_id", "방법 ID로 거르기", _in="query")
        @ns.param("history", "early / late", _in="query")
        @ns.marshal_with(list_model)
        def get(self):
            """Ablation 실행 목록 (최근 것부터)"""
            q = Run.query
            for arg, col in (("experiment_id", Run.experiment_id), ("unlearning_method_id", Run.method_id),
                             ("history", Run.history)):
                if request.args.get(arg):
                    q = q.filter(col == request.args[arg])
            rows = q.order_by(Run.created_at.desc()).all()
            return {"schema_version": V, "items": [run_view(r) for r in rows], "total": len(rows)}

        @ns.doc("Ablation 시작")
        @ns.expect(start_input, validate=True)
        @ns.response(400, "실험·방법·이력 값이 틀렸습니다")
        @ns.response(409, "실험이 아직 끝나지 않았습니다")
        @ns.marshal_with(run_model, code=202)
        def post(self):
            """끝난 실험의 Early/Late 이력에 M4 방법을 변형별로 다시 실행하고 바로 202 와 job_id 를 돌려준다"""
            b = api.payload
            A.lock_job_records()
            e = db.session.get(A.Experiment, b["experiment_id"])
            if e is None:
                ns.abort(400, f"{b['experiment_id']} 실험이 없습니다")
            if A.job_status(e.job_id) != "succeeded":
                ns.abort(409, "실험이 끝난 뒤에 실행할 수 있습니다")
            if b["history"] not in ("early", "late"):
                ns.abort(400, "history 에 early 또는 late 를 넣으십시오")
            config = {**e.config, "unlearning_method_id": b["unlearning_method_id"]}
            try:
                A.m4_api.prepare_config(config, require=True)
            except ValueError as err:
                ns.abort(400, str(err))
            r = Run(ablation_id=A.new_id("abl"), job_id=A.new_id("job"), experiment_id=e.experiment_id,
                    method_id=b["unlearning_method_id"], history=b["history"])
            db.session.add(r)
            db.session.add(A.Job(job_id=r.job_id, operation="ablation", target_id=r.ablation_id))
            db.session.commit()
            v = {**A.experiment_context_values(e), "config": config, "run_mode": e.run_mode}
            A.start_job(r.job_id, ablation_work(r.ablation_id, v, r.history, r.method_id, e.experiment_id))
            return run_view(r), 202

    @ns.route("/latest")
    @ns.param("experiment_id", "실험 ID", _in="query", required=True)
    @ns.param("unlearning_method_id", "방법 ID", _in="query", required=True)
    @ns.param("history", "early / late", _in="query", required=True)
    @ns.response(404, "그 조건으로 끝난 Ablation 이 아직 없습니다")
    class AblationLatest(Resource):
        @ns.doc("가장 최근 Ablation 결과")
        @ns.marshal_with(result_model)
        def get(self):
            """같은 (실험, 방법, 이력) 으로 가장 최근에 끝난 결과. 없으면 404 (그때 화면은 '실행' 버튼을 보여 줍니다)"""
            a = request.args
            q = Run.query.filter_by(experiment_id=a.get("experiment_id", ""), method_id=a.get("unlearning_method_id", ""),
                                    history=a.get("history", "")).order_by(Run.created_at.desc())
            for r in q:
                if A.job_status(r.job_id) == "succeeded" and result_file(r.ablation_id).is_file():
                    return full_view(r)
            ns.abort(404, "아직 끝난 Ablation 이 없습니다")

    def get_or_abort(ablation_id):
        r = db.session.get(Run, ablation_id)
        if r is None:
            ns.abort(404, f"{ablation_id} Ablation 이 없습니다")
        return r

    @ns.route("/<string:ablation_id>")
    @ns.param("ablation_id", "Ablation ID (abl_...)")
    @ns.response(404, "그 ID 의 Ablation 이 없습니다")
    class AblationItem(Resource):
        @ns.doc("Ablation 보기")
        @ns.marshal_with(result_model)
        def get(self, ablation_id):
            """끝났으면 변형별 지표·full 과의 차이·한 줄 결론, 아니면 상태"""
            return full_view(get_or_abort(ablation_id))

    @ns.route("/<string:ablation_id>/csv")
    @ns.param("ablation_id", "Ablation ID (abl_...)")
    @ns.response(404, "그 ID 의 Ablation 이 없거나 아직 끝나지 않았습니다")
    class AblationCsv(Resource):
        @ns.doc("Ablation 비교표 CSV")
        def get(self, ablation_id):
            """변형별 지표와 full 과의 차이 (UTF-8 BOM, Excel 에서 한글이 깨지지 않음)"""
            r = get_or_abort(ablation_id)
            res = full_view(r)
            if res.get("status") != "succeeded" or "variants" not in res:
                ns.abort(404, "아직 끝나지 않았습니다")
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(ablation.csv_header())
            w.writerows(ablation.csv_rows(res))
            name = f"ablation_{r.experiment_id}_{r.method_id}_{r.history}.csv"
            return Response("﻿" + buf.getvalue(), mimetype="text/csv; charset=utf-8",
                            headers={"Content-Disposition": f'attachment; filename="{name}"'})

    def ablation_page():
        """Ablation 화면. /api/ablations 를 부릅니다."""
        return render_template("ablation.html")

    A.app.add_url_rule("/ablation", "ablation_page", ablation_page)
    return Run
