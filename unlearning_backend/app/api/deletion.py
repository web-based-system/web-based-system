from flask import Blueprint, request

from .. import db
from ..errors import ApiError, require
from ..services import data_service as ds
from . import body, image_url, page_args

bp = Blueprint("deletion", __name__)


@bp.post("/deletion-requests")
def create():
    """POST /api/deletion-requests  {"split_id", "scenario": "S1"|"S2", "seed": 21, "target_class": 3}"""
    b = body()
    require(b, "split_id", "scenario")
    req = ds.create_deletion_request(b["split_id"], b["scenario"], b.get("seed", 21), b.get("target_class", 3))
    return _public(req), 201


@bp.get("/deletion-requests")
def list_requests():
    """(추가) GET /api/deletion-requests?split_id="""
    sid = request.args.get("split_id")
    rows = db.query("SELECT * FROM deletion_requests" + (" WHERE split_id = ?" if sid else "") + " ORDER BY created_at",
                    (sid,) if sid else ())
    return {"items": [_public(r) for r in rows]}


@bp.get("/deletion-requests/<req_id>")
def get(req_id):
    """GET /api/deletion-requests/{id}  — ?role=episode|base &limit &offset 로 이미지 목록"""
    req = ds.get_deletion_request(req_id)
    out = _public(req)
    role = request.args.get("role", "episode")
    if role not in ("episode", "base"):
        raise ApiError("role은 episode 또는 base입니다.", 400, "bad_role")
    limit, offset = page_args(100, 1000)
    rows = [r for r in ds.deletion_rows(req) if r["role"] == role]
    out["images"] = {"role": role, "total": len(rows), "limit": limit, "offset": offset,
                     "items": [{**r, "image_url": image_url(r["image_id"])} for r in rows[offset:offset + limit]]}
    return out


def _public(r):
    return {"id": r["id"], "split_id": r["split_id"], "scenario": r["scenario"],
            "scenario_name": "Balanced Random" if r["scenario"] == "S1" else "Class-Concentrated",
            "seed": r["seed"], "target_class": r["target_class"], "counts": r["counts"], "files": r["files"],
            "content_hash": r["content_hash"], "validation": r["validation"], "created_at": r["created_at"]}
