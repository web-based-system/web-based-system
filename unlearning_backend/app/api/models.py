from flask import Blueprint

from .. import db, jobs
from ..errors import ApiError, not_found
from ..services import data_service as ds
from ..services import model_service, pipeline
from . import body

bp = Blueprint("models", __name__)


@bp.post("/models/train")
def train():
    """POST /api/models/train
    {"deletion_request_id": "...", "name": "base-cnn", "kind": "base", "config": {"epochs": 5, "lr": 0.001, "seed": 21}}
    deletion_request_id가 있으면 Base 9,500장으로, 없으면 split_id의 Train 전체로 학습합니다.
    """
    b = body()
    req_id, split_id = b.get("deletion_request_id"), b.get("split_id")
    if req_id:
        split_id = ds.get_deletion_request(req_id)["split_id"]
    elif split_id:
        ds.get_split(split_id)
    else:
        raise ApiError("deletion_request_id 또는 split_id가 필요합니다.", 400, "missing_fields")
    config = {**model_service.DEFAULT_TRAIN_CONFIG, **(b.get("config") or {})}
    model_id = db.new_id("model")
    db.insert("models", {"id": model_id, "name": b.get("name") or model_id, "kind": b.get("kind", "base"),
                         "split_id": split_id, "deletion_request_id": req_id, "config": config,
                         "status": "queued", "mock": int(model_service.MOCK),
                         "created_at": db.now(), "updated_at": db.now()})
    job = jobs.submit("train", model_id, pipeline.train_job, model_id=model_id,
                      on_failure=lambda e: db.update("models", model_id, {"status": "failed", "metrics": {"error": e}}))
    db.update("models", model_id, {"job_id": job["id"]})
    return {"model": _public(db.get("models", model_id)), "job": jobs.public(job)}, 202


@bp.get("/models")
def list_models():
    """(추가) GET /api/models"""
    return {"items": [_public(m) for m in db.query("SELECT * FROM models ORDER BY created_at")]}


@bp.get("/models/<model_id>")
def get_model(model_id):
    """GET /api/models/{id}"""
    m = db.get("models", model_id)
    if m is None:
        raise not_found("모델", model_id)
    return _public(m)


def _public(m):
    return {k: m[k] for k in ("id", "name", "kind", "split_id", "deletion_request_id", "config", "status", "job_id",
                              "checkpoint_path", "config_hash", "metrics", "mock", "created_at", "updated_at")}
