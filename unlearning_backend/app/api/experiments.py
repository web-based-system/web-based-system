import numpy as np
from flask import Blueprint, request, send_file

from .. import db, jobs
from ..errors import ApiError, not_found, require
from ..services import data_service as ds
from ..services import export_service, model_service, pipeline, unlearning_service
from . import body, image_url, page_args

bp = Blueprint("experiments", __name__)


@bp.post("/experiments")
def create():
    """POST /api/experiments — 학습 이력 실험(Early 또는 Late + 대응 Reference) 실행
    {"deletion_request_id", "schedule": "early"|"late", "seed": 21, "base_model_id": 선택, "name": 선택, "config": 선택}
    """
    b = body()
    require(b, "deletion_request_id")
    req = ds.get_deletion_request(b["deletion_request_id"])
    schedule = str(b.get("schedule", "early")).lower()
    if schedule not in ("early", "late"):
        raise ApiError("schedule은 early 또는 late입니다.", 400, "bad_schedule")
    if b.get("base_model_id") and db.get("models", b["base_model_id"]) is None:
        raise not_found("모델", b["base_model_id"])
    exp_id = db.new_id("exp")
    db.insert("experiments", {
        "id": exp_id, "name": b.get("name") or f"{req['id']}-{schedule}", "split_id": req["split_id"],
        "deletion_request_id": req["id"], "base_model_id": b.get("base_model_id"), "schedule": schedule,
        "seed": int(b.get("seed", 21)), "config": {**model_service.DEFAULT_EXPERIMENT_CONFIG, **(b.get("config") or {})},
        "status": "queued", "mock": int(model_service.MOCK), "created_at": db.now(), "updated_at": db.now()})
    job = jobs.submit("experiment", exp_id, pipeline.experiment_job, exp_id=exp_id,
                      on_failure=lambda e: db.update("experiments", exp_id, {"status": "failed", "result": {"error": e}}))
    db.update("experiments", exp_id, {"job_id": job["id"]})
    return {"experiment": _public(db.get("experiments", exp_id)), "job": jobs.public(job)}, 202


@bp.get("/experiments")
def list_experiments():
    """(추가) GET /api/experiments"""
    return {"items": [_public(e) for e in db.query("SELECT * FROM experiments ORDER BY created_at")]}


@bp.get("/experiments/<exp_id>")
def get(exp_id):
    """GET /api/experiments/{id} — 실험 정보 + Unlearning 실행 목록"""
    exp = pipeline.get_experiment(exp_id)
    out = _public(exp)
    runs = db.query("SELECT * FROM unlearning_runs WHERE experiment_id = ? ORDER BY created_at", (exp_id,))
    out["unlearning_runs"] = [{"id": r["id"], "method": r["method"],
                               "method_name": unlearning_service.METHODS[r["method"]]["name"],
                               "params": r["params"], "status": r["status"], "job_id": r["job_id"],
                               "created_at": r["created_at"]} for r in runs]
    return out


@bp.get("/experiments/<exp_id>/metrics")
def metrics(exp_id):
    """GET /api/experiments/{id}/metrics — metrics.csv와 같은 열. ?method=M2 로 필터"""
    pipeline.get_experiment(exp_id)
    method = request.args.get("method")
    rows = db.query("SELECT * FROM metrics WHERE experiment_id = ?" + (" AND method = ?" if method else "") +
                    " ORDER BY created_at, rowid", (exp_id, method) if method else (exp_id,))
    include_roc = request.args.get("include_roc") == "1"
    items = []
    for r in rows:
        item = {c: r[c] for c in export_service.METRIC_COLS}
        item["method_name"] = unlearning_service.METHODS[r["method"]]["name"]
        if include_roc and r["unlearning_run_id"]:
            run = db.get("unlearning_runs", r["unlearning_run_id"])
            item["mia_roc"] = (run["result"] or {}).get("mia_roc")
        items.append(item)
    return {"experiment_id": exp_id, "items": items, "mock": any(i["mock"] for i in items)}


@bp.get("/experiments/<exp_id>/history")
def history(exp_id):
    """GET /api/experiments/{id}/history — Step별 Loss/Accuracy/Gap, 체크포인트 위치"""
    exp = pipeline.get_experiment(exp_id)
    rows = db.query("SELECT * FROM training_history WHERE experiment_id = ? ORDER BY run, step", (exp_id,))
    runs = {}
    for r in rows:
        runs.setdefault(r["run"], []).append({k: r[k] for k in export_service.HISTORY_COLS if k != "run"})
    reference = ds.REFERENCE_OF[exp["schedule"]]
    return {
        "experiment_id": exp_id, "schedule": exp["schedule"], "reference_run": reference,
        "status": exp["status"],
        "timeline": {run: _segments(ds.ORDERS[run]) for run in (exp["schedule"], reference)},
        "checkpoint_steps": ds.CHECKPOINT_STEPS,
        "runs": runs,
        "schedule_checks": (exp["result"] or {}).get("schedule_checks"),
        "mock": bool(exp["mock"]),
    }


def _segments(order):
    out, start = [], 0
    for phase in order:
        n = {"E": ds.N_EPISODE, "B_core": ds.N_CORE, "B_fill": ds.N_FILL}[phase]
        out.append({"phase": phase, "start_step": start + 1, "end_step": start + n, "uses_episode": phase == "E"})
        start += n
    return out


SORTS = {
    "gap_desc": ("gap_to_reference", True), "gap_asc": ("gap_to_reference", False),
    "change_desc": ("change_from_original", True), "change_asc": ("change_from_original", False),
    "confidence_asc": ("prob_true_after", False), "confidence_desc": ("prob_true_after", True),
}


@bp.get("/experiments/<exp_id>/samples")
def samples(exp_id):
    """GET /api/experiments/{id}/samples — 이미지별 예측 비교·정렬 (V4 화면)
    ?subset=forget|retain|test &method=M2 (또는 run_id=) &sort=gap_desc &limit=50 &offset=0
    """
    pipeline.get_experiment(exp_id)
    subset = request.args.get("subset", "forget")
    if subset not in ("forget", "retain", "test"):
        raise ApiError("subset은 forget, retain, test 중 하나입니다.", 400, "bad_subset")
    sort = request.args.get("sort", "gap_desc")
    if sort not in SORTS and sort != "image_id":
        raise ApiError(f"sort는 {', '.join(list(SORTS) + ['image_id'])} 중 하나입니다.", 400, "bad_sort")
    limit, offset = page_args(50, 500)
    run = pipeline.latest_run(exp_id, request.args.get("method"), request.args.get("run_id"))
    after = pipeline.load_preds(pipeline.preds_path(exp_id, run["id"]))
    original = pipeline.load_preds(pipeline.preds_path(exp_id, pipeline.latest_run(exp_id, "M0")["id"]))
    ref = pipeline.load_preds(pipeline.preds_path(exp_id, "reference"))
    if after is None or ref is None or original is None:
        raise ApiError("예측 파일이 아직 없습니다.", 409, "not_ready")
    a, o, r = after[subset], original[subset], ref[subset]
    y = a["labels"]
    idx = np.arange(len(y))
    gap = 0.5 * np.abs(a["final"] - r["final"]).sum(1)
    change = 0.5 * np.abs(a["final"] - o["final"]).sum(1)
    p_true_after = a["final"][idx, y]
    p_true_before = o["final"][idx, y]
    key = {"gap_to_reference": gap, "change_from_original": change, "prob_true_after": p_true_after}
    if sort == "image_id":
        order = idx
    else:
        col, desc = SORTS[sort]
        order = np.argsort(-key[col] if desc else key[col], kind="stable")
    page = order[offset:offset + limit]
    items = [{
        "image_id": str(a["ids"][i]), "label": int(y[i]), "image_url": image_url(str(a["ids"][i])),
        "pred_original": int(o["final"][i].argmax()), "pred_after": int(a["final"][i].argmax()),
        "pred_reference": int(r["final"][i].argmax()),
        "prob_true_original": round(float(p_true_before[i]), 4), "prob_true_after": round(float(p_true_after[i]), 4),
        "gap_to_reference": round(float(gap[i]), 4), "change_from_original": round(float(change[i]), 4),
        "improved": bool(gap[i] < 0.5 * np.abs(o["final"][i] - r["final"][i]).sum()),
    } for i in page]
    return {"experiment_id": exp_id, "unlearning_run_id": run["id"], "method": run["method"], "subset": subset,
            "sort": sort, "total": int(len(y)), "limit": limit, "offset": offset,
            "mean_gap_to_reference": round(float(gap.mean()), 4), "items": items, "mock": bool(run["mock"])}


@bp.get("/experiments/<exp_id>/export")
def export(exp_id):
    """GET /api/experiments/{id}/export — 분할·정답·삭제 요청·배치·이력·지표·예측·설정 ZIP"""
    exp = pipeline.get_experiment(exp_id)
    if exp["status"] != "succeeded":
        raise ApiError("실험이 끝난 뒤에 내보낼 수 있습니다.", 409, "not_ready")
    return send_file(export_service.build_zip(exp), mimetype="application/zip", as_attachment=True,
                     download_name=f"{exp_id}_export.zip")


def _public(e):
    return {k: e[k] for k in ("id", "name", "split_id", "deletion_request_id", "base_model_id", "schedule", "seed",
                              "config", "status", "job_id", "result", "mock", "created_at", "updated_at")}
