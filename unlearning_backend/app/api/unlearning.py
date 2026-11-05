from flask import Blueprint

from .. import db, jobs
from ..errors import ApiError, not_found, require
from ..services import pipeline, unlearning_service
from . import body

bp = Blueprint("unlearning", __name__)


@bp.post("/unlearning")
def run():
    """POST /api/unlearning  {"experiment_id", "method": "M1"|"M2"|"M3"|"M4"|"M0", "params": {...}}"""
    b = body()
    require(b, "experiment_id", "method")
    exp = pipeline.get_experiment(b["experiment_id"])
    if exp["status"] != "succeeded":
        raise ApiError("학습 이력 실험이 끝난 뒤에 Unlearning을 실행할 수 있습니다.", 409, "not_ready")
    method = str(b["method"]).upper()
    if method not in unlearning_service.METHODS:
        raise ApiError(f"method는 {', '.join(unlearning_service.METHODS)} 중 하나입니다.", 400, "bad_method")
    run_id = pipeline.create_unlearning_run(exp, method, b.get("params"))
    r = db.get("unlearning_runs", run_id)
    return {"unlearning_run": _public(r), "job": jobs.public(db.get("jobs", r["job_id"]))}, 202


@bp.get("/unlearning/methods")
def methods():
    """(추가) GET /api/unlearning/methods"""
    return {"items": [{"id": k, **v, "default_params": unlearning_service.DEFAULT_PARAMS[k]}
                      for k, v in unlearning_service.METHODS.items()]}


@bp.get("/unlearning/<run_id>")
def get(run_id):
    """(추가) GET /api/unlearning/{id}"""
    r = db.get("unlearning_runs", run_id)
    if r is None:
        raise not_found("Unlearning 실행", run_id)
    return _public(r)


def _public(r):
    return {"id": r["id"], "experiment_id": r["experiment_id"], "method": r["method"],
            "method_name": unlearning_service.METHODS[r["method"]]["name"], "params": r["params"],
            "status": r["status"], "job_id": r["job_id"], "result": r["result"], "mock": r["mock"],
            "created_at": r["created_at"], "updated_at": r["updated_at"]}
