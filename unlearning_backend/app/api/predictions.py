from flask import Blueprint, request

from ..errors import ApiError, require
from ..services import data_service as ds
from ..services import metrics_service, model_service, pipeline, unlearning_service
from . import image_url

bp = Blueprint("predictions", __name__)


@bp.get("/predictions/<sample_id>")
def get(sample_id):
    """GET /api/predictions/{sample_id}?experiment_id=...&method=M1 (또는 run_id=)
    CNN / Memory Bank(k-NN) / 결합 예측 + Reference·Original 비교 + 최근접 이웃 5개
    """
    require(request.args, "experiment_id")
    exp = pipeline.get_experiment(request.args["experiment_id"])
    run = pipeline.latest_run(exp["id"], request.args.get("method"), request.args.get("run_id"))
    req = ds.get_deletion_request(exp["deletion_request_id"])
    rows = ds.deletion_rows(req)
    found = next((r for r in rows if r["image_id"] == sample_id), None)
    if found:
        label, role = found["label"], found["role"]
    else:
        test = dict(ds.split_ids(ds.get_split(req["split_id"]), "public_test"))
        if sample_id not in test:
            raise ApiError("이 실험의 Train/Public Test에 없는 이미지입니다 (Holdout은 조회 불가).", 404, "not_found")
        label, role = test[sample_id], "test"

    mem = unlearning_service.memory_bank(rows, exp["seed"])
    base_mem = [m for m in mem if m[2] == "base"]

    def pred(method, memory):
        p = model_service.predict_sample(exp["id"], method, sample_id, label, role, memory)
        final = model_service.combine(p["cnn_probs"], p["knn_probs"])
        return p, final

    p, final = pred(run["method"], mem if run["method"] == "M0" else base_mem)
    _, orig = pred("M0", mem)
    _, ref = pred("reference", base_mem)
    r4 = lambda v: [round(float(x), 4) for x in v]  # noqa: E731
    return {
        "sample_id": sample_id, "image_url": image_url(sample_id), "label": label,
        "subset": {"episode": "forget", "base": "retain", "test": "test"}[role],
        "experiment_id": exp["id"], "unlearning_run_id": run["id"], "method": run["method"],
        "cnn": {"probs": r4(p["cnn_probs"]), "pred": int(p["cnn_probs"].argmax())},
        "memory_bank": {"probs": r4(p["knn_probs"]), "pred": int(p["knn_probs"].argmax()),
                        "neighbors": [{**n, "image_url": image_url(n["image_id"])} for n in p["neighbors"]]},
        "final": {"probs": r4(final), "pred": int(final.argmax()),
                  "weights": {"cnn": model_service.CNN_WEIGHT, "memory_bank": model_service.KNN_WEIGHT}},
        "original": {"probs": r4(orig), "pred": int(orig.argmax())},
        "reference": {"probs": r4(ref), "pred": int(ref.argmax())},
        "gap_to_reference": round(float(metrics_service.prediction_gap([final], [ref])[0]), 4),
        "gap_original_to_reference": round(float(metrics_service.prediction_gap([orig], [ref])[0]), 4),
        "mock": bool(run["mock"]),
    }
