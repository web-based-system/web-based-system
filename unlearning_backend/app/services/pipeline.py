"""(C) 작업 흐름 — 데이터·모델·지표 서비스를 묶어 백그라운드 작업으로 실행합니다.

여기 있는 *_job 함수들이 jobs.submit()으로 실행됩니다. 결과 파일은 RUNS_DIR 아래에 저장됩니다.
"""
import csv
import json
import os

import numpy as np
from flask import current_app

from .. import db
from ..errors import ApiError, not_found
from . import data_service as ds
from . import metrics_service, model_service, unlearning_service


def runs_path(*parts):
    p = os.path.join(current_app.config["RUNS_DIR"], *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def exp_dir(exp_id, *parts):
    return runs_path("experiments", exp_id, *parts)


# ------------------------------------------------------------------ 모델 학습
def train_job(ctx, model_id):
    m = db.get("models", model_id)
    db.update("models", model_id, {"status": "running", "updated_at": db.now()})
    if m["deletion_request_id"]:
        rows = ds.deletion_rows(ds.get_deletion_request(m["deletion_request_id"]))
        base_ids = [(r["image_id"], r["label"]) for r in rows if r["role"] == "base"]
    else:
        base_ids = ds.split_ids(ds.get_split(m["split_id"]), "train")
    res = model_service.train_model(ctx, model_id, m["config"], runs_path("models", model_id, "x"), base_ids)
    db.update("models", model_id, {"status": "succeeded", "checkpoint_path": res["checkpoint_path"],
                                   "config_hash": res["config_hash"], "metrics": res["metrics"],
                                   "mock": int(model_service.MOCK), "updated_at": db.now()})
    return {"model_id": model_id, "checkpoint_path": res["checkpoint_path"]}


# ------------------------------------------------------------------ 예측 저장/로딩
def _eval_sets(exp):
    req = ds.get_deletion_request(exp["deletion_request_id"])
    rows = ds.deletion_rows(req)
    split = ds.get_split(req["split_id"])
    return req, rows, {
        "forget": [(r["image_id"], r["label"]) for r in rows if r["role"] == "episode"],
        "retain": [(r["image_id"], r["label"]) for r in rows if r["role"] == "base"],
        "test": ds.split_ids(split, "public_test"),
    }


def _save_preds(path, preds):
    flat = {}
    for name, d in preds.items():
        for k, v in d.items():
            flat[f"{name}__{k}"] = v
    np.savez_compressed(path, **flat)


def load_preds(path):
    if not os.path.exists(path):
        return None
    z = np.load(path, allow_pickle=False)
    out = {}
    for key in z.files:
        name, k = key.split("__")
        out.setdefault(name, {})[k] = z[key]
    return out


def preds_path(exp_id, key):
    return exp_dir(exp_id, "predictions", f"{key}.npz")


# ------------------------------------------------------------------ 학습 이력 실험 (Early/Late + Reference)
def experiment_job(ctx, exp_id):
    exp = db.get("experiments", exp_id)
    db.update("experiments", exp_id, {"status": "running", "updated_at": db.now()})
    req = ds.get_deletion_request(exp["deletion_request_id"])

    # 1) 배치 일정 생성 및 검증 (실제 구현)
    schedule = ds.build_batch_schedule(req, exp["seed"])
    check = ds.validate_schedule(schedule, req)
    with open(exp_dir(exp_id, "batch_schedule.json"), "w") as f:
        json.dump(schedule, f)

    base_model = db.get("models", exp["base_model_id"]) if exp["base_model_id"] else None
    base_ckpt = base_model["checkpoint_path"] if base_model else f"mock://base/{exp['deletion_request_id']}"

    runs = [exp["schedule"], ds.REFERENCE_OF[exp["schedule"]]]
    exposure, ckpt_rows, hist_rows, summary = [], [], [], {}
    for i, run in enumerate(runs):
        batches = ds.ordered_batches(schedule, run)
        for step, phase, ids in batches:
            exposure.extend((run, step, phase, pos, img) for pos, img in enumerate(ids))
        res = model_service.run_schedule(ctx, exp_id, run, batches, exp["config"], base_ckpt,
                                         progress_range=(0.4 * i, 0.4 * (i + 1)))
        for h in res["history"]:
            hist_rows.append({"experiment_id": exp_id, "run": run, **h,
                              "checkpoint": int(h["checkpoint"])})
        for c in res["checkpoints"]:
            ckpt_rows.append([exp_id, run, c["step"], c["path"], c["size_mb"]])
        summary[run] = {"steps": len(batches),
                        "episode_exposures": sum(len(b) for _, p, b in batches if p == "E")}
    db.insert_many("training_history", hist_rows)

    with open(exp_dir(exp_id, "exposure_log.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "step", "phase", "position", "image_id"])
        w.writerows(exposure)
    with open(exp_dir(exp_id, "checkpoint_manifest.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment_id", "run", "step", "path", "size_mb"])
        w.writerows(ckpt_rows)
    check["reference_episode_exposures_0"] = summary[ds.REFERENCE_OF[exp["schedule"]]]["episode_exposures"] == 0

    # 2) Reference / M0(Original) 예측과 지표 계산
    ctx.report(0.8, "Reference·Original 예측 계산")
    _, rows, sets = _eval_sets(exp)
    mem = unlearning_service.memory_bank(rows, exp["seed"])
    ref = unlearning_service.predict_all(ctx, exp_id, "reference", sets,
                                         [m for m in mem if m[2] == "base"], (0.8, 0.85))
    _save_preds(preds_path(exp_id, "reference"), ref)

    result = {"runs": summary, "schedule_checks": check, "checkpoint_steps": ds.CHECKPOINT_STEPS}
    db.update("experiments", exp_id, {"status": "succeeded", "result": result,
                                      "mock": int(model_service.MOCK), "updated_at": db.now()})
    # M0는 자동으로 하나 만들어 둠 (비교 기준)
    run_id = create_unlearning_run(exp, "M0", {}, submit=False)
    unlearning_job(ctx, run_id, progress_range=(0.85, 1.0))
    return {"experiment_id": exp_id, **result, "original_run_id": run_id}


# ------------------------------------------------------------------ Unlearning
def create_unlearning_run(exp, method, params, submit=True):
    from .. import jobs
    run_id = db.new_id("ul")
    params = {**unlearning_service.DEFAULT_PARAMS[method], **(params or {})}
    db.insert("unlearning_runs", {"id": run_id, "experiment_id": exp["id"], "method": method, "params": params,
                                  "status": "queued", "mock": int(model_service.MOCK),
                                  "created_at": db.now(), "updated_at": db.now()})
    if submit:
        job = jobs.submit("unlearning", run_id, unlearning_job, run_id=run_id,
                          on_failure=lambda e: db.update("unlearning_runs", run_id,
                                                         {"status": "failed", "result": {"error": e}}))
        db.update("unlearning_runs", run_id, {"job_id": job["id"]})
    return run_id


class _ScaledCtx:
    """진행률을 [lo, hi] 구간으로 바꿔 기록 (작업 안에서 다른 작업 함수를 부를 때 사용)."""

    def __init__(self, ctx, lo, hi):
        self.ctx, self.lo, self.hi, self.config = ctx, lo, hi, ctx.config

    def report(self, progress, message=None):
        self.ctx.report(self.lo + (self.hi - self.lo) * progress, message)


def unlearning_job(ctx, run_id, progress_range=(0.0, 1.0)):
    if progress_range != (0.0, 1.0):
        ctx = _ScaledCtx(ctx, *progress_range)
    run = db.get("unlearning_runs", run_id)
    exp = db.get("experiments", run["experiment_id"])
    db.update("unlearning_runs", run_id, {"status": "running", "updated_at": db.now()})
    req, rows, sets = _eval_sets(exp)
    method = run["method"]
    info = unlearning_service.apply(ctx, run_id, exp, method, run["params"], runs_path("unlearning", run_id, "x"))

    mem = unlearning_service.memory_bank(rows, exp["seed"])
    if method != "M0":  # M1 이상: Memory Bank에서 Episode 제거
        mem = [m for m in mem if m[2] == "base"]
    preds = unlearning_service.predict_all(ctx, exp["id"], method, sets, mem, (0.5, 0.9))
    _save_preds(preds_path(exp["id"], run_id), preds)
    ref = load_preds(preds_path(exp["id"], "reference"))

    m, roc = metrics_service.evaluate(preds, ref, req["scenario"], req["target_class"], exp["seed"])
    m.update({"runtime_sec": info["runtime_sec"], "grad_updates": info["grad_updates"],
              "checkpoint_mb": info["checkpoint_mb"]})
    db.insert("metrics", {"experiment_id": exp["id"], "unlearning_run_id": run_id, "method": method,
                          "schedule": exp["schedule"], "dataset": req["split_id"].split("-")[0],
                          "seed": exp["seed"], **m, "mock": int(model_service.MOCK), "created_at": db.now()})
    result = {**info, "memory_bank_episode_count": sum(1 for x in mem if x[2] == "episode"),
              "metrics": m, "mia_roc": roc}
    db.update("unlearning_runs", run_id, {"status": "succeeded", "result": result, "updated_at": db.now()})
    return {"unlearning_run_id": run_id, "method": method, "metrics": m}


def get_experiment(exp_id):
    exp = db.get("experiments", exp_id)
    if exp is None:
        raise not_found("실험", exp_id)
    return exp


def latest_run(exp_id, method=None, run_id=None):
    if run_id:
        run = db.get("unlearning_runs", run_id)
        if run is None or run["experiment_id"] != exp_id:
            raise not_found("Unlearning 실행", run_id)
        return run
    run = db.query("SELECT * FROM unlearning_runs WHERE experiment_id = ? AND method = ? AND status = 'succeeded' "
                   "ORDER BY created_at DESC, rowid DESC LIMIT 1", (exp_id, method or "M0"), one=True)
    if run is None:
        raise ApiError(f"실험 {exp_id}에 완료된 {method or 'M0'} 결과가 없습니다.", 404, "no_result")
    return run


# ------------------------------------------------------------------ Holdout
def holdout_predict_job(ctx, holdout_id):
    h = db.get("holdout_runs", holdout_id)
    split = ds.get_split(h["split_id"])
    root = os.path.dirname(os.path.dirname(ds.abs_data_path(split["files"]["holdout_inputs"])))
    # 입력 파일만 읽음 (정답 파일 접근 금지)
    inputs = ds.read_csv(ds.abs_data_path(split["files"]["holdout_inputs"]))
    model_ref = h["unlearning_run_id"] or h["model_id"] or "mock-model"
    preds = model_service.predict_holdout(ctx, model_ref, [r["image_id"] for r in inputs])
    pdir = os.path.join(root, "predictions")
    os.makedirs(pdir, exist_ok=True)
    path = os.path.join(pdir, f"holdout_predictions_{holdout_id}.csv")
    for p in (path, os.path.join(pdir, "holdout_predictions.csv")):
        with open(p, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "pred"] + [f"p{c}" for c in range(10)])
            for r in preds:
                w.writerow([r["image_id"], r["pred"], *r["probs"]])
    db.update("holdout_runs", holdout_id, {"status": "predicted", "predictions_path": ds._rel(path),
                                           "predicted_at": db.now()})
    _holdout_log(root, holdout_id, "predicted", {"predictions": ds._rel(path)})
    return {"holdout_run_id": holdout_id, "n_predictions": len(preds), "predictions_path": ds._rel(path)}


def holdout_evaluate(holdout_id):
    """저장된 예측 파일과 별도 정답 파일을 대조 (실제 구현)."""
    h = db.get("holdout_runs", holdout_id)
    if h is None:
        raise not_found("Holdout 실행", holdout_id)
    if not h["predictions_path"]:
        raise ApiError("아직 예측이 끝나지 않았습니다. /api/jobs/{job_id}로 상태를 확인하세요.", 409, "not_ready")
    split = ds.get_split(h["split_id"])
    inputs = [r["image_id"] for r in ds.read_csv(ds.abs_data_path(split["files"]["holdout_inputs"]))]
    labels = {r["image_id"]: int(r["label"]) for r in ds.read_csv(ds.abs_data_path(split["files"]["holdout_labels"]))}
    preds = {r["image_id"]: int(r["pred"]) for r in ds.read_csv(ds.abs_data_path(h["predictions_path"]))}
    id_check = {"inputs_match_labels": set(inputs) == set(labels),
                "predictions_match_inputs": set(preds) == set(inputs)}
    if not all(id_check.values()):
        raise ApiError("Holdout 입력·정답·예측 파일의 이미지 ID가 일치하지 않습니다.", 409, "id_mismatch", id_check)
    y = np.array([labels[i] for i in inputs])
    p = np.array([preds[i] for i in inputs])
    conf = np.zeros((10, 10), int)
    for a, b in zip(y, p):
        conf[a, b] += 1
    ev = {"n": int(len(y)), "accuracy": round(float((y == p).mean()), 4),
          "class_acc": [round(float((p[y == c] == c).mean()), 4) if (y == c).any() else None for c in range(10)],
          "confusion_matrix": conf.tolist(), "id_check": id_check, "mock_predictions": bool(h["mock"])}
    db.update("holdout_runs", holdout_id, {"status": "evaluated", "evaluation": ev, "evaluated_at": db.now()})
    root = os.path.dirname(os.path.dirname(ds.abs_data_path(split["files"]["holdout_inputs"])))
    _holdout_log(root, holdout_id, "evaluated", {"accuracy": ev["accuracy"]})
    return db.get("holdout_runs", holdout_id)


def _holdout_log(root, holdout_id, event, data):
    with open(os.path.join(root, "holdout", "holdout_log.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": db.now(), "holdout_run_id": holdout_id, "event": event, **data},
                           ensure_ascii=False) + "\n")
