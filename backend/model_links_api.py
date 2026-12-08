"""모델 ↔ 실험 연결 API (읽기 전용).

/improve 의 '모델끼리 비교' 에서 고른 모델마다, 그 모델을 Base 모델로 쓴 실험이 있는지 알려 줍니다.
Prediction Gap · MIA AUC · 방법별 비용은 모델이 아니라 실험 결과에 있으므로, 이 목록이 비어 있지 않을 때만
화면의 'Gap · MIA 보기' 버튼을 켭니다.

app.py 의 기존 코드는 고치지 않고, 맨 아래에서
    import model_links_api
    model_links_api.register(sys.modules[__name__])
로 붙입니다 (library_api.py 와 같은 방식).

  GET /api/model-links/?model_ids=a,b   모델마다 {dataset_id, 이 모델로 돌린 실험 목록}
"""
from flask import request
from flask_restx import Resource, fields


def register(A):
    api, db = A.api, A.db
    V = A.SCHEMA_VERSION
    ns = api.namespace("model-links", description="모델 → 그 모델로 돌린 실험 (읽기 전용)")

    experiment_item = api.model("ModelLinkExperiment", {
        "experiment_id": fields.String(example="exp_3f2a..."),
        "status": fields.String(description="queued / running / succeeded / failed"),
        "has_results": fields.Boolean(description="끝났고 metrics 가 있어 지금 비교할 수 있음"),
        "run_mode": fields.String(enum=["mock", "research"]),
        "scenario": fields.String(description="S1 / S2"),
        "created_at": fields.DateTime(),
    })
    link_item = api.model("ModelLink", {
        "model_id": fields.String(),
        "found": fields.Boolean(description="없는 ID 면 false"),
        "dataset_id": fields.String(),
        "experiments": fields.List(fields.Nested(experiment_item), description="최근 것부터"),
    })
    link_list = api.model("ModelLinkList", {
        "schema_version": fields.String(example=V),
        "items": fields.List(fields.Nested(link_item)),
    })

    @ns.route("/")
    @ns.param("model_ids", "쉼표로 구분한 모델 ID (최대 30개)", _in="query", required=True)
    @ns.response(400, "모델 ID 가 없거나 너무 많습니다")
    class ModelLinks(Resource):
        @ns.doc("모델별 실험")
        @ns.marshal_with(link_list)
        def get(self):
            """모델마다, 그 모델을 Base 로 쓴 실험(Experiment.config.model_id)을 찾아 돌려준다"""
            ids = list(dict.fromkeys(s.strip() for s in request.args.get("model_ids", "").split(",") if s.strip()))
            if not ids or len(ids) > 30:
                ns.abort(400, "model_ids 에 모델 ID 를 1~30개 넣으십시오 (쉼표로 구분)")
            by_model = {i: [] for i in ids}
            for e in A.Experiment.query.order_by(A.Experiment.created_at.desc()).all():
                mid = (e.config or {}).get("model_id")
                if mid in by_model:
                    by_model[mid].append(e)
            items = []
            for mid in ids:
                m = db.session.get(A.TrainedModel, mid)
                split = db.session.get(A.Split, m.split_id) if m else None
                exps = []
                for e in by_model[mid]:
                    status = A.job_status(e.job_id)
                    req = db.session.get(A.DeletionRequest, e.deletion_request_id) if e.deletion_request_id else None
                    exps.append({
                        "experiment_id": e.experiment_id, "status": status,
                        "has_results": status == "succeeded" and (A.experiment_dir(e.experiment_id) / "metrics.json").is_file(),
                        "run_mode": e.run_mode, "scenario": req.scenario if req else None,
                        "created_at": e.created_at,
                    })
                items.append({"model_id": mid, "found": m is not None,
                              "dataset_id": split.dataset_id if split else None, "experiments": exps})
            return {"schema_version": V, "items": items}
