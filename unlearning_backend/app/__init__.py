"""Flask 앱 팩토리."""
import os

from flask import Flask, jsonify

from config import Config


def create_app(overrides=None):
    app = Flask(__name__)
    app.config.from_object(Config)
    if overrides:
        app.config.update(overrides)
    app.json.ensure_ascii = False
    app.json.sort_keys = False

    for key in ("DATA_DIR", "RUNS_DIR"):
        os.makedirs(app.config[key], exist_ok=True)
    os.makedirs(os.path.dirname(app.config["DATABASE"]), exist_ok=True)

    from . import db, jobs
    db.init_app(app)
    jobs.init_app(app)

    from .api import register_blueprints
    register_blueprints(app)

    from .errors import ApiError

    @app.errorhandler(ApiError)
    def _api_error(e):
        return jsonify({"error": {"code": e.code, "message": e.message, "details": e.details}}), e.status

    @app.errorhandler(404)
    def _not_found(e):
        return jsonify({"error": {"code": "not_found", "message": "요청한 경로가 없습니다."}}), 404

    @app.errorhandler(405)
    def _method(e):
        return jsonify({"error": {"code": "method_not_allowed", "message": str(e)}}), 405

    # 프론트엔드(D)가 다른 포트(예: Vite 5173)에서 호출할 수 있도록 CORS 허용
    @app.after_request
    def _cors(resp):
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
        resp.headers["Access-Control-Allow-Methods"] = "GET,POST,DELETE,OPTIONS"
        return resp

    @app.get("/api/health")
    def health():
        from .services import data_service
        return {"status": "ok", "dataset_source": data_service.resolve_source()}

    return app
