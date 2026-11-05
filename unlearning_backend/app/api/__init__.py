from flask import request

from ..errors import ApiError


def register_blueprints(app):
    from . import datasets, deletion, experiments, holdout, jobs, models, predictions, splits, unlearning
    for mod in (datasets, splits, deletion, models, experiments, jobs, unlearning, predictions, holdout):
        app.register_blueprint(mod.bp, url_prefix="/api")


def body():
    data = request.get_json(silent=True)
    if data is None:
        if request.data:
            raise ApiError("요청 본문이 올바른 JSON이 아닙니다.", 400, "bad_json")
        data = {}
    if not isinstance(data, dict):
        raise ApiError("요청 본문은 JSON 객체여야 합니다.", 400, "bad_json")
    return data


def page_args(default_limit=50, max_limit=500):
    try:
        limit = min(int(request.args.get("limit", default_limit)), max_limit)
        offset = max(int(request.args.get("offset", 0)), 0)
    except ValueError:
        raise ApiError("limit/offset은 정수여야 합니다.", 400, "bad_paging")
    return limit, offset


def image_url(img_id):
    return f"/api/images/{img_id}.png"
