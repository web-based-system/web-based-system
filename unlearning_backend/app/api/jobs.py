from flask import Blueprint, request

from .. import db
from .. import jobs as job_runner
from ..errors import not_found
from . import page_args

bp = Blueprint("jobs", __name__)


@bp.get("/jobs/<job_id>")
def get_job(job_id):
    """GET /api/jobs/{id} — status: queued | running | succeeded | failed"""
    job = db.get("jobs", job_id)
    if job is None:
        raise not_found("작업", job_id)
    return job_runner.public(job)


@bp.get("/jobs")
def list_jobs():
    """(추가) GET /api/jobs?status=running"""
    limit, offset = page_args(50, 200)
    st = request.args.get("status")
    rows = db.query("SELECT * FROM jobs" + (" WHERE status = ?" if st else "") +
                    " ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?", ((st,) if st else ()) + (limit, offset))
    return {"items": [job_runner.public(j) for j in rows]}
