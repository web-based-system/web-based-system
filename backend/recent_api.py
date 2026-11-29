"""최근 ID 목록 API — flask-restx Namespace / Resource.

화면의 ID 입력 칸(분할 ID, 삭제 요청 ID, 모델 ID, 실험 ID)을 누르면 최근 후보를 보여 주는 데 씁니다.
app.py 의 기존 코드를 고치지 않으려고 따로 둔 파일입니다 (step4_api.py 와 같은 방식).
app.py 맨 아래에서
    import recent_api
    recent_api.register(sys.modules[__name__])
로 app.py 의 api·db·테이블을 넘겨받아 붙입니다.

  GET /api/recent/{kind}?limit=8      kind = split / deletion / model / experiment, 최근에 만든 것부터
"""
from flask import request
from flask_restx import Resource, fields

import improve


def register(A):
    """A = app.py 모듈. 이 함수 안에서 Namespace·Resource 를 만들어 A.api 에 붙입니다."""
    api, db = A.api, A.db
    V = A.SCHEMA_VERSION

    def split_label(s):
        return f"{s.dataset_id} · 시드 {s.seed}"

    def deletion_label(d):
        return f"{d.scenario} · 시드 {d.seed} · {d.split_id}"

    def model_label(m):
        job = db.session.get(A.Job, m.job_id)
        return f"{improve.model_tag(m.config)} · {job.status if job else '?'} · {m.deletion_request_id or 'Train 전체'}"

    def experiment_label(e):
        return f"{e.run_mode} · {A.job_status(e.job_id) or '?'} · {e.deletion_request_id}"

    KINDS = {
        "split": (A.Split, "split_id", split_label),
        "deletion": (A.DeletionRequest, "deletion_request_id", deletion_label),
        "model": (A.TrainedModel, "model_id", model_label),
        "experiment": (A.Experiment, "experiment_id", experiment_label),
    }

    ns = api.namespace("recent", description="ID 입력 칸의 최근 후보 (최근에 만든 것부터)")

    item_model = api.model("RecentItem", {
        "id": fields.String(example="split_20835ba5092846d1"),
        "label": fields.String(description="짧은 설명", example="cifar10 · 시드 21"),
        "created_at": fields.DateTime(),
    })
    list_model = api.model("RecentList", {
        "schema_version": fields.String(example=V),
        "kind": fields.String(example="split"),
        "items": fields.List(fields.Nested(item_model)),
    })

    @ns.route("/<string:kind>")
    @ns.param("kind", "split / deletion / model / experiment")
    @ns.param("limit", "최대 개수 (기본 8, 최대 50)", _in="query")
    @ns.response(404, "모르는 kind 입니다")
    class RecentList(Resource):
        @ns.doc("최근 ID 목록")
        @ns.marshal_with(list_model)
        def get(self, kind):
            """최근에 만든 분할 · 삭제 요청 · 모델 · 실험 ID 를 최근 것부터 돌려준다"""
            if kind not in KINDS:
                ns.abort(404, f"kind 는 {list(KINDS)} 중 하나여야 합니다")
            try:
                limit = min(max(int(request.args.get("limit", 8)), 1), 50)
            except ValueError:
                ns.abort(400, "limit 은 정수여야 합니다")
            table, key, label = KINDS[kind]
            rows = table.query.order_by(table.created_at.desc()).limit(limit).all()
            return {"schema_version": V, "kind": kind,
                    "items": [{"id": getattr(r, key), "label": label(r), "created_at": r.created_at} for r in rows]}
