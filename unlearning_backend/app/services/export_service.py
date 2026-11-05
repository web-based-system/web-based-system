"""(C) 실험 결과 내보내기 (명세서 16장 필수 파일) — 실제 구현."""
import csv
import io
import json
import os
import platform
import sys
import zipfile

import numpy as np
from flask import current_app

from .. import db
from . import data_service as ds
from . import model_service, unlearning_service
from .pipeline import exp_dir, load_preds, preds_path

METRIC_COLS = ["experiment_id", "unlearning_run_id", "method", "schedule", "dataset", "seed",
               "forget_acc", "retain_acc", "test_acc", "forget_loss", "retain_loss", "test_loss",
               "gap_forget", "gap_retain", "gap_test", "mia_auc", "runtime_sec", "grad_updates",
               "checkpoint_mb", "class_acc", "mock", "created_at"]
HISTORY_COLS = ["run", "step", "phase", "loss", "train_acc", "val_acc", "prediction_gap",
                "episode_images", "checkpoint"]


def _csv_bytes(header, rows):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def metrics_csv(exp_id):
    rows = db.query("SELECT * FROM metrics WHERE experiment_id = ? ORDER BY created_at", (exp_id,))
    return _csv_bytes(METRIC_COLS, [[json.dumps(r[c]) if c == "class_acc" else r[c] for c in METRIC_COLS]
                                    for r in rows])


def environment():
    env = {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
           "dataset_source": ds.resolve_source(), "mock_model": model_service.MOCK}
    for mod in ("flask", "torch", "torchvision", "sklearn", "pandas"):
        try:
            from importlib.metadata import version
            env[mod] = version({"sklearn": "scikit-learn"}.get(mod, mod))
        except Exception:  # noqa: BLE001
            env[mod] = None
    return env


def build_zip(exp):
    exp_id = exp["id"]
    req = ds.get_deletion_request(exp["deletion_request_id"])
    split = ds.get_split(req["split_id"])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        # 데이터 분할·정답 (holdout 정답 포함: 최종 제출용)
        for key, rel in split["files"].items():
            z.write(ds.abs_data_path(rel), f"data/{rel.split('/', 2)[-1]}")
        ho_dir = os.path.dirname(ds.abs_data_path(split["files"]["holdout_inputs"]))
        pred_dir = os.path.join(os.path.dirname(ho_dir), "predictions")
        for d, prefix in ((pred_dir, "data/predictions"), (ho_dir, "data/holdout")):
            for name in os.listdir(d) if os.path.isdir(d) else []:
                full = os.path.join(d, name)
                if os.path.isfile(full) and name not in ("holdout_inputs.csv", "holdout_labels.csv"):
                    z.write(full, f"{prefix}/{name}")
        for rel in req["files"].values():
            z.write(ds.abs_data_path(rel), f"experiment/{os.path.basename(rel)}")
        for name in ("batch_schedule.json", "exposure_log.csv", "checkpoint_manifest.csv"):
            p = exp_dir(exp_id, name)
            if os.path.exists(p):
                z.write(p, f"experiment/{name}")
        hist = db.query("SELECT * FROM training_history WHERE experiment_id = ? ORDER BY run, step", (exp_id,))
        z.writestr("experiment/training_history.csv",
                   _csv_bytes(HISTORY_COLS, [[h[c] for c in HISTORY_COLS] for h in hist]))
        z.writestr("experiment/metrics.csv", metrics_csv(exp_id))
        runs = db.query("SELECT * FROM unlearning_runs WHERE experiment_id = ?", (exp_id,))
        method_config = {"experiment": {k: exp[k] for k in ("id", "schedule", "seed", "config", "base_model_id")},
                         "runs": [{"id": r["id"], "method": r["method"],
                                   "name": unlearning_service.METHODS[r["method"]]["name"],
                                   "params": r["params"], "status": r["status"]} for r in runs]}
        z.writestr("experiment/method_config.json", json.dumps(method_config, ensure_ascii=False, indent=2))
        # 샘플별 예측 확률 (명세서의 model_predictions.parquet 대신 CSV, pandas 의존성 없음)
        pred_rows = []
        for key in ["reference"] + [r["id"] for r in runs if r["status"] == "succeeded"]:
            p = load_preds(preds_path(exp_id, key))
            if p is None:
                continue
            method = "reference" if key == "reference" else next(r["method"] for r in runs if r["id"] == key)
            for subset, d in p.items():
                for i in range(len(d["ids"])):
                    pred_rows.append([key, method, subset, d["ids"][i], int(d["labels"][i]),
                                      *np.round(d["final"][i], 5).tolist()])
        z.writestr("experiment/model_predictions.csv",
                   _csv_bytes(["run_id", "method", "subset", "image_id", "label"] + [f"p{c}" for c in range(10)],
                              pred_rows))
        z.writestr("environment.json", json.dumps(environment(), ensure_ascii=False, indent=2))
    buf.seek(0)
    return buf
