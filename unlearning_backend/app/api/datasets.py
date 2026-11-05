from flask import Blueprint, Response

from .. import db
from ..services import data_service as ds

bp = Blueprint("datasets", __name__)


@bp.get("/datasets")
def list_datasets():
    """GET /api/datasets — 데이터셋 목록"""
    return {"items": list(ds.DATASETS.values()), "source": ds.resolve_source()}


@bp.get("/datasets/<dataset_id>/summary")
def dataset_summary(dataset_id):
    """GET /api/datasets/{id}/summary — 원본 클래스 분포, 생성된 분할·삭제 요청 요약"""
    info = ds.get_dataset_info(dataset_id)
    splits = db.query("SELECT id, seed, source, counts, validation, created_at FROM splits WHERE dataset = ? "
                      "ORDER BY created_at", (dataset_id,))
    reqs = db.query("SELECT d.id, d.split_id, d.scenario, d.seed, d.target_class, d.counts, d.validation "
                    "FROM deletion_requests d JOIN splits s ON s.id = d.split_id WHERE s.dataset = ?", (dataset_id,))
    return {
        "dataset": info,
        "source": ds.resolve_source(),
        "official": ds.official_summary(dataset_id),
        "splits": [{"id": s["id"], "seed": s["seed"], "source": s["source"],
                    "counts": {k: v["count"] for k, v in s["counts"].items()},
                    "class_counts": {k: v["class_counts"] for k, v in s["counts"].items()},
                    "validation_passed": s["validation"]["passed"], "created_at": s["created_at"]} for s in splits],
        "deletion_requests": [{"id": r["id"], "split_id": r["split_id"], "scenario": r["scenario"],
                               "seed": r["seed"], "target_class": r["target_class"],
                               "episode": r["counts"]["episode"], "base": r["counts"]["base"],
                               "validation_passed": r["validation"]["passed"]} for r in reqs],
    }


@bp.get("/images/<image_id>.png")
def image(image_id):
    """(추가) GET /api/images/{image_id}.png — 이미지 그리드용 32×32 PNG"""
    return Response(ds.get_image_png(image_id), mimetype="image/png",
                    headers={"Cache-Control": "public, max-age=86400"})
