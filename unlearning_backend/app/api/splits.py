from flask import Blueprint, request

from .. import db
from ..errors import ApiError
from ..services import data_service as ds
from . import body, image_url, page_args

bp = Blueprint("splits", __name__)


@bp.post("/splits/generate")
def generate():
    """POST /api/splits/generate  {"dataset": "cifar10", "seed": 21, "config": {...선택}}"""
    b = body()
    dataset = b.get("dataset", "cifar10")
    seed = b.get("seed", 21)
    if not str(seed).lstrip("-").isdigit():
        raise ApiError("seed는 정수여야 합니다.", 400, "bad_seed")
    split = ds.generate_split(dataset, int(seed), b.get("config"))
    return _public(split), 201


@bp.get("/splits")
def list_splits():
    """(추가) GET /api/splits"""
    return {"items": [_public(s) for s in db.query("SELECT * FROM splits ORDER BY created_at")]}


@bp.get("/splits/<split_id>")
def get_split(split_id):
    """GET /api/splits/{id}  — ?set=train|validation|public_test 로 이미지 ID 목록(페이지) 조회"""
    split = ds.get_split(split_id)
    out = _public(split)
    name = request.args.get("set")
    if name:
        if name not in ("train", "validation", "public_test"):
            raise ApiError("set은 train, validation, public_test 중 하나입니다 (holdout 정답은 API로 제공하지 않음).",
                           400, "bad_set")
        limit, offset = page_args(100, 1000)
        rows = ds.split_ids(split, name)
        out["images"] = {"set": name, "total": len(rows), "limit": limit, "offset": offset,
                         "items": [{"image_id": i, "label": l, "image_url": image_url(i)}
                                   for i, l in rows[offset:offset + limit]]}
    return out


def _public(s):
    return {"id": s["id"], "dataset": s["dataset"], "seed": s["seed"], "source": s["source"],
            "config": s["config"], "counts": s["counts"], "files": s["files"],
            "content_hash": s["content_hash"], "validation": s["validation"], "created_at": s["created_at"],
            "synthetic": s["source"] == "synthetic"}
