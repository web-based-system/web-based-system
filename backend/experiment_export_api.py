"""실험 지표 내려받기 API — 명세서 §13 의 GET /api/experiments/{id}/export (V3 결과 다운로드).

app.py 의 기존 코드는 고치지 않고, 맨 아래에서
    import experiment_export_api
    experiment_export_api.register(sys.modules[__name__])
로 api·db·모델 클래스를 넘겨받아 아래 API 를 `experiments` 이름공간에 붙입니다 (holdout_api.py 와 같은 방식).

  GET /api/experiments/{experiment_id}/export?format=csv|json
      끝난 실험의 방법별 지표(Early/Late × M0~M4 + 다시 실행한 결과)를 파일로 내려받습니다. 읽기만 하며 학습·계산은 하지 않습니다.
      csv  /export 의 zip 안 experiment/metrics/metrics.csv 와 같은 열 (class_accuracy 는 제외, 모델 구분 model_tag 열 추가)
      json GET /api/experiments/{id}/metrics 와 같은 rows (class_accuracy 포함)
      zip  분할·정답(Holdout 정답 제외)·dataset_manifest·설정·일정·이력·지표·parquet 예측·Ablation·Holdout 예측·재현 스크립트
           전체 (export_api.py 의 A.experiment_export_zip, /export 화면의 zip 과 같은 내용)
"""
import json

from flask import Response, request
from flask_restx import Resource

from export_api import _csv, _flat
import improve


def register(A):
    ns = A.ns_experiments

    def rows_of(experiment_id):
        e = A.get_finished_experiment_or_abort(experiment_id)
        rows = json.loads((A.experiment_dir(experiment_id) / "metrics.json").read_text())["rows"]
        for run in A.ExperimentRun.query.filter_by(experiment_id=experiment_id).order_by(A.ExperimentRun.created_at):
            row_file = A.ARTIFACTS_DIR / "unlearning" / run.run_id / "row.json"
            if A.job_status(run.job_id) == "succeeded" and row_file.is_file():
                rows.append(json.loads(row_file.read_text()))
        base = A.db.session.get(A.TrainedModel, e.config.get("model_id"))
        return e, improve.tag_rows(rows, base.config if base else {})

    @ns.route("/<string:experiment_id>/export")
    @ns.param("experiment_id", "실험 ID (exp_...)")
    @ns.param("format", "csv (기본) / json / zip (분할·정답·예측·설정·재현 스크립트 전체, export_api.py)", _in="query")
    @ns.param("evaluation_id", "format=zip 일 때 넣을 최종 평가 ID (비우면 이 실험의 가장 최근 것)", _in="query")
    @ns.response(400, "format 은 csv, json, zip 중 하나여야 합니다")
    @ns.response(404, "그 ID 의 실험이 없습니다")
    @ns.response(409, "실험이 아직 끝나지 않았습니다")
    class ExperimentExport(Resource):
        @ns.doc("방법별 지표 내려받기")
        @ns.produces(["text/csv", "application/json", "application/zip"])
        def get(self, experiment_id):
            """끝난 실험의 방법별 지표를 CSV/JSON 으로, 또는 (format=zip) 실험 전체 자료를 zip 으로 내려받는다"""
            fmt = request.args.get("format", "csv").lower()
            if fmt not in ("csv", "json", "zip"):
                ns.abort(400, "format 에는 csv, json, zip 중 하나를 넣어 주세요")
            if fmt == "zip":  # 명세서 V6 "분할·정답·예측·설정 내보내기" — export_api.py 의 zip 과 같은 내용
                A.get_finished_experiment_or_abort(experiment_id)
                return A.experiment_export_zip(experiment_id, request.args.get("evaluation_id"))
            e, rows = rows_of(experiment_id)
            if fmt == "json":
                body = json.dumps({"schema_version": A.SCHEMA_VERSION, "experiment_id": experiment_id,
                                   "rows": rows}, ensure_ascii=False, indent=2, default=str).encode("utf-8")
                return Response(body, mimetype="application/json", headers={
                    "Content-Disposition": f'attachment; filename="{experiment_id}_metrics.json"'})
            flats = []
            for r in rows:
                f = {}
                _flat("", {k: v for k, v in r.items() if k != "class_accuracy"}, f)
                flats.append(f)
            cols = sorted({k for f in flats for k in f})
            body = _csv(cols, [[f.get(c, "") for c in cols] for f in flats])
            return Response(body, mimetype="text/csv", headers={
                "Content-Disposition": f'attachment; filename="{experiment_id}_metrics.csv"'})
