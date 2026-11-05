import hashlib
import json
import os

from flask import Blueprint

from .. import db, jobs
from ..errors import ApiError, not_found, require
from ..services import data_service as ds
from ..services import model_service, pipeline
from . import body

bp = Blueprint("holdout", __name__)


@bp.post("/holdout/predict")
def predict():
    """POST /api/holdout/predict  {"split_id", "model_id": 선택, "unlearning_run_id": 선택}
    모델·설정 해시를 먼저 기록(확정)한 뒤 Holdout 입력만으로 예측합니다.
    """
    b = body()
    require(b, "split_id")
    split = ds.get_split(b["split_id"])
    model, run = None, None
    if b.get("model_id"):
        model = db.get("models", b["model_id"])
        if model is None:
            raise not_found("모델", b["model_id"])
    if b.get("unlearning_run_id"):
        run = db.get("unlearning_runs", b["unlearning_run_id"])
        if run is None:
            raise not_found("Unlearning 실행", b["unlearning_run_id"])
    ckpt = (run and (run["result"] or {}).get("checkpoint_path")) or (model and model["checkpoint_path"]) or "mock"
    if os.path.isfile(ckpt):
        model_hash = ds.file_sha256(ckpt)
    else:
        model_hash = hashlib.sha256(ckpt.encode()).hexdigest()
    cfg = {"model": model and model["config"], "unlearning": run and {"method": run["method"], "params": run["params"]}}
    hid = db.new_id("ho")
    db.insert("holdout_runs", {"id": hid, "split_id": split["id"], "model_id": b.get("model_id"),
                               "unlearning_run_id": b.get("unlearning_run_id"), "status": "frozen",
                               "model_hash": model_hash, "config_hash": model_service.config_hash(cfg),
                               "frozen_at": db.now(), "mock": int(model_service.MOCK), "created_at": db.now()})
    job = jobs.submit("holdout_predict", hid, pipeline.holdout_predict_job, holdout_id=hid,
                      on_failure=lambda e: db.update("holdout_runs", hid, {"status": "failed"}))
    db.update("holdout_runs", hid, {"job_id": job["id"]})
    return {"holdout_run": _public(db.get("holdout_runs", hid)), "job": jobs.public(job)}, 202


@bp.post("/holdout/evaluate")
def evaluate():
    """POST /api/holdout/evaluate  {"holdout_run_id"} — 저장된 예측 파일 ↔ 정답 파일 대조"""
    b = body()
    require(b, "holdout_run_id")
    return _public(pipeline.holdout_evaluate(b["holdout_run_id"]))


@bp.get("/holdout/<hid>")
def get(hid):
    """(추가) GET /api/holdout/{id}"""
    h = db.get("holdout_runs", hid)
    if h is None:
        raise not_found("Holdout 실행", hid)
    return _public(h)


def _public(h):
    return {k: h[k] for k in ("id", "split_id", "model_id", "unlearning_run_id", "status", "job_id", "model_hash",
                              "config_hash", "predictions_path", "frozen_at", "predicted_at", "evaluated_at",
                              "evaluation", "mock", "created_at")}
