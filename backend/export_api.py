"""내보내기 API — 분할·정답·예측·설정을 zip 하나로 묶어 내려받습니다 (명세서 14장 V6, 팀 규격 v1.1 8장).

app.py 의 기존 코드는 고치지 않고, 맨 아래에서
    import export_api
    export_api.register(sys.modules[__name__])
로 api·db·모델 클래스를 넘겨받아 아래 API 와 /export 화면을 붙입니다 (holdout_api.py 와 같은 방식).
이 파일은 torch 를 쓰지 않습니다 (저장된 파일만 읽어 묶습니다).

  GET  /api/export/options              고를 수 있는 분할+삭제 요청, 실험, 최종 평가 (저장소와 같은 이름)
  POST /api/export/                     zip 만들기 → export_id, manifest, 내려받기 주소
  GET  /api/export/{export_id}          manifest (파일 목록·해시·주의 사항)
  GET  /api/export/{export_id}/download zip 내려받기
  GET  /export                          내보내기 화면

zip 안 구조 (팀 규격 8.1, 데이터셋·시드·시나리오·실험별 하위 폴더)
  <dataset>_seed<seed>_<S1|S2>[_<experiment_id>]/
    data/        manifests/split_manifest.csv, labeled/{train,validation,public_test}_labels.csv,
                 holdout/holdout_inputs.csv, [holdout/holdout_labels.csv — 아래 규칙],
                 deletion_requests/<id>/{forget_requests.csv, deletion_manifest.csv}
    config/      split_config.json, deletion_config.json, config.json, method_config.json, environment.json
    experiment/  batch_schedule.json, exposure_log.csv, checkpoint_manifest.csv, training_history.csv,
                 metrics/metrics.csv, predictions/model_predictions.csv
    holdout/     holdout_predictions.csv (정답 열 없음, 최종 평가를 한 경우), holdout_evaluation.json
    export_manifest.json   모든 파일의 상대 경로·SHA-256·실험 ID

Holdout 정답(holdout_labels.csv) 규칙
  · 그 분할로 최종 평가(POST /api/holdout/evaluate)를 이미 한 적이 있을 때만 넣을 수 있고,
  · "정답이 들어갑니다" 확인 칸을 직접 체크해야 넣습니다. 둘 중 하나라도 아니면 빼고, manifest 에 이유를 적습니다.
  · 예측 파일 어디에도 정답은 들어가지 않습니다 (열 이름을 검사해서 정답 열이 있으면 내보내기를 중단).
"""
import csv
import hashlib
import io
import json
import platform
import sys
import zipfile

import numpy as np
from flask import Response, render_template, request
from flask_restx import Resource, fields
from sqlalchemy import text

import s2_classes

HOLDOUT_PRED_COLS = {"sample_id", "model_id", "prediction_type", "predicted_label", "probabilities_json"}
LABEL_COLS = {"label", "labels", "true_label", "answer", "y", "y_true"}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _csv(header, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str).encode("utf-8")


def _flat(prefix, obj, out):
    """중첩된 dict 를 '가.나.다' 열 이름으로 펼칩니다 (리스트는 JSON 문자열)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flat(f"{prefix}.{k}" if prefix else str(k), v, out)
    elif isinstance(obj, (list, tuple)):
        out[prefix] = json.dumps(obj, ensure_ascii=False)
    else:
        out[prefix] = obj


def register(A):
    api, db = A.api, A.db
    V = A.SCHEMA_VERSION
    ns = api.namespace("export", description="V6 내보내기: 분할·정답·예측·설정을 zip 으로 묶기")

    def export_root():
        return A.ARTIFACTS_DIR / "exports"

    def sql(query, **params):
        try:
            return [dict(r._mapping) for r in db.session.execute(text(query), params)]
        except Exception:  # noqa: BLE001  (최종 평가 표가 아직 없을 수 있음)
            db.session.rollback()
            return []

    def holdout_evaluations(split_id=None):
        """최종 평가 기록 + 확정 기록 (분할 ID 는 확정 → 실험 으로 찾음)."""
        rows = sql("SELECT e.evaluation_id, e.finalization_id, e.predictions_id, e.result, e.created_at, "
                   "f.experiment_id, f.run_id, f.history, f.method, f.model_tag "
                   "FROM holdout_evaluation e JOIN holdout_finalization f "
                   "ON f.finalization_id = e.finalization_id ORDER BY e.created_at DESC")
        out = []
        for r in rows:
            res = r["result"]
            if isinstance(res, str):
                res = json.loads(res)
            r["result"] = res
            r["split_id"] = (res.get("target") or {}).get("split_id")
            if split_id is None or r["split_id"] == split_id:
                out.append(r)
        return out

    def read(path):
        return (A.PROJECT_ROOT / path).read_bytes() if not hasattr(path, "read_bytes") else path.read_bytes()

    def name_of(kind, ref):
        row = sql("SELECT nickname, auto_name FROM library_item WHERE item_id = :i", i=f"{kind}:{ref}")
        return (row[0]["nickname"] or row[0]["auto_name"]) if row else ref

    # ------------------------------------------------------------ zip 만들기
    def build(split, req, exp, ev, include_labels, confirmed):
        root = A.PROJECT_ROOT / split.data_dir
        did = split.dataset_id
        top = f"{did}_seed{split.seed}_{req.scenario if req else 'nodel'}" + (f"_{exp.experiment_id}" if exp else "")
        files, notes = {}, []  # 경로 → bytes

        def add(rel, data, kind):
            files[f"{top}/{rel}"] = (data, kind)

        # 1) 분할 파일 (이 데이터셋 행만 거름)
        def filtered(rel, key, col):
            p = root / rel
            rows = A.read_csv(p)
            header = list(rows[0].keys()) if rows else []
            keep = [r for r in rows if r[col].startswith(f"{did}_")] if key == "prefix" else \
                [r for r in rows if r.get("dataset") == did]
            return _csv(header, [[r[h] for h in header] for r in keep])

        add("data/manifests/split_manifest.csv", filtered("manifests/split_manifest.csv", "dataset", None), "split")
        for n in ("train", "validation", "public_test"):
            add(f"data/labeled/{n}_labels.csv", filtered(f"labeled/{n}_labels.csv", "dataset", None), "answer")
        add("data/holdout/holdout_inputs.csv", filtered("holdout/holdout_inputs.csv", "prefix", "sample_id"), "split")

        # 2) Holdout 정답: 최종 평가 + 확인 칸
        evaluated = bool(holdout_evaluations(split.split_id))
        label_status = {"included": False, "evaluated_before": evaluated, "confirmed": bool(confirmed)}
        if include_labels and evaluated and confirmed:
            add("data/holdout/holdout_labels.csv", filtered("holdout/holdout_labels.csv", "prefix", "sample_id"),
                "answer_sensitive")
            label_status["included"] = True
            notes.append("holdout_labels.csv 는 최종 평가 전용 정답입니다. 모델 선택·튜닝에 쓰지 마세요.")
        elif include_labels:
            why = "이 분할로 최종 평가를 한 적이 없어서" if not evaluated else "확인 칸이 체크되지 않아서"
            label_status["reason"] = why
            notes.append(f"Holdout 정답은 {why} 넣지 않았습니다.")
        else:
            label_status["reason"] = "넣지 않기로 함"

        # 3) 삭제 요청
        if req:
            if s2_classes.is_extra_id(req.deletion_request_id):  # 클래스 3 이 아닌 S2 는 따로 저장됨
                fr = [r for r in A.read_csv(s2_classes.csv_path(req.deletion_request_id))
                      if r["request_id"] == req.deletion_request_id]
            else:
                fr = [r for r in A.read_csv(root / "forget_requests.csv") if r["request_id"] == req.deletion_request_id]
            base = f"data/deletion_requests/{req.deletion_request_id}"
            add(f"{base}/forget_requests.csv", _csv(["request_id", "dataset", "seed", "scenario", "sample_id"],
                                                    [[r[k] for k in ("request_id", "dataset", "seed", "scenario",
                                                                     "sample_id")] for r in fr]), "split")
            add(f"{base}/deletion_manifest.csv", _csv(["sample_id", "role"],
                [[r["sample_id"], "episode"] for r in fr] +
                [[r["sample_id"], "base"] for r in A.train_rows(root, did)
                 if r["sample_id"] not in {x["sample_id"] for x in fr}]), "split")
            add("config/deletion_config.json", _json({
                "schema_version": V, "deletion_request_id": req.deletion_request_id, "scenario": req.scenario,
                "scenario_name": A.SCENARIOS[req.scenario], "seed": req.seed, "target_class": req.target_class,
                "base_count": req.base_count, "episode_count": req.episode_count,
                "request_hash": req.request_hash, "forget_requests_sha256": req.forget_requests_sha256}), "config")
        add("config/split_config.json", _json({
            "schema_version": V, "split_id": split.split_id, "dataset_id": did,
            "dataset_version": split.dataset_version, "seed": split.seed,
            "sizes_per_class": A.SPLIT_SIZES_PER_CLASS, "split_hash": split.split_hash,
            "manifest_sha256": split.manifest_sha256, "splits": split.splits}), "config")

        # 4) 실험: 설정·일정·이력·지표·예측
        exp_info = None
        if exp:
            out = A.experiment_dir(exp.experiment_id)
            runs = []
            for r in A.ExperimentRun.query.filter_by(experiment_id=exp.experiment_id).order_by(
                    A.ExperimentRun.created_at):
                if A.job_status(r.job_id) == "succeeded":
                    runs.append({"run_id": r.run_id, "history": r.history, "method": r.method, "config": r.config})
            add("config/config.json", _json({"schema_version": V, "experiment_id": exp.experiment_id,
                                             "run_mode": exp.run_mode, "seed": exp.config.get("seed"),
                                             "config": exp.config,
                                             "config_sha256": A.sha256_json(exp.config),
                                             "created_at": exp.created_at}), "config")
            add("config/method_config.json", _json({
                "schema_version": V, "experiment_id": exp.experiment_id,
                "methods": {"M0": "원래 모델", "M1": "메모리에서만 삭제", "M2": "남길 데이터로 재학습",
                            "M3": "되돌린 뒤 다시 학습"},
                "histories": ["early", "late"], "references": {"early": "R_early", "late": "R_late"},
                "combine": "0.8*CNN + 0.2*kNN(5)", "deletion_mode": req.scenario if req else None,
                "reruns": runs}), "config")
            hist = json.loads((out / "history.json").read_text())
            ck_rows, th_rows = [], []
            for run in hist["runs"]:
                for c in run["checkpoints"]:
                    p = A.PROJECT_ROOT / c["path"]
                    ck_rows.append([run["run"], c["step"], c["path"], c["size_bytes"],
                                    A.sha256_file(p) if p.is_file() else ""])
                for pt in run["points"]:
                    flat = {}
                    _flat("", pt, flat)
                    th_rows.append((run["run"], flat))
            add("experiment/checkpoint_manifest.csv",
                _csv(["run", "step", "path", "size_bytes", "sha256"], ck_rows), "experiment")
            cols = sorted({k for _, f in th_rows for k in f})
            add("experiment/training_history.csv", _csv(["run"] + cols, [[r] + [f.get(c, "") for c in cols]
                                                                         for r, f in th_rows]), "experiment")
            b = np.load(out / "batches.npz")
            add("experiment/batch_schedule.json",
                _json({k: [str(x) for x in b[k].ravel().tolist()] for k in b.files}), "experiment")
            add("experiment/exposure_log.csv", (out / "exposure_log.csv").read_bytes(), "experiment")
            rows = json.loads((out / "metrics.json").read_text())["rows"]
            for r in runs:  # 다시 실행한 결과도 지표에 포함
                p = A.ARTIFACTS_DIR / "unlearning" / r["run_id"] / "row.json"
                if p.is_file():
                    rows.append(json.loads(p.read_text()))
            flats = []
            for r in rows:
                f = {}
                _flat("", {k: v for k, v in r.items() if k != "class_accuracy"}, f)
                flats.append(f)
            cols = sorted({k for f in flats for k in f})
            add("experiment/metrics/metrics.csv", _csv(cols, [[f.get(c, "") for c in cols] for f in flats]),
                "experiment")
            # 샘플별 예측 (forget/retain/test 만. 정답은 이미 공개된 분할의 것. Holdout 은 들어 있지 않음)
            pred = np.load(out / "predictions.npz")
            pr = []
            for s in ("forget", "retain", "test"):
                ids, labels = pred[f"{s}_ids"], pred[f"{s}_labels"]
                for key in pred.files:
                    if not key.endswith(f"_{s}") or not key.startswith(("cnn_", "knn_")):
                        continue
                    arr = pred[key]
                    if arr.ndim != 2 or arr.shape[0] != len(ids):
                        continue
                    for i in range(len(ids)):
                        pr.append([key[: -len(s) - 1], s, str(ids[i]), int(labels[i]),
                                   *[round(float(x), 5) for x in arr[i]]])
            add("experiment/predictions/model_predictions.csv",
                _csv(["source", "subset", "sample_id", "label"] + [f"p{c}" for c in range(10)], pr), "prediction")
            exp_info = {"experiment_id": exp.experiment_id, "run_mode": exp.run_mode,
                        "rows": len(rows), "prediction_rows": len(pr)}
            if exp.run_mode == "mock":
                notes.append("빠른 미리보기(mock)로 만든 실험이라 정식 결과로 쓰면 안 됩니다.")

        # 5) Holdout 예측 (정답 열 없음) + 평가
        ev_info = None
        if ev:
            res = ev["result"]
            prow = sql("SELECT path, sha256 FROM holdout_prediction WHERE predictions_id = :i", i=ev["predictions_id"])
            if not prow:
                raise ValueError("최종 평가의 예측 파일 기록이 없습니다")
            data = (A.PROJECT_ROOT / prow[0]["path"]).read_bytes()
            if _sha(data) != prow[0]["sha256"]:
                raise ValueError("Holdout 예측 파일이 저장한 뒤 바뀌었습니다")
            header = set(next(csv.reader(io.StringIO(data.decode("utf-8")))))
            if header != HOLDOUT_PRED_COLS or header & LABEL_COLS:
                raise ValueError("Holdout 예측 파일의 열이 규격과 다릅니다 (정답 열 의심) — 내보내기를 중단했습니다")
            add("holdout/holdout_predictions.csv", data, "prediction")
            add("holdout/holdout_evaluation.json", _json(res), "evaluation")
            ev_info = {"evaluation_id": ev["evaluation_id"], "finalization_id": ev["finalization_id"],
                       "predictions_id": ev["predictions_id"], "predictions_sha256": _sha(data),
                       "evaluation_number": res.get("evaluation_number")}

        add("config/environment.json", _json({
            "python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
            "schema_version": V, "dataset_source": "data/raw (torchvision 원본)",
            "exported_at": A.utc_now().isoformat()}), "config")

        manifest = {
            "schema_version": V, "export_id": None, "exported_at": A.utc_now().isoformat(),
            "folder": top, "dataset_id": did, "seed": split.seed, "scenario": req.scenario if req else None,
            "split_id": split.split_id, "deletion_request_id": req.deletion_request_id if req else None,
            "experiment": exp_info, "holdout_evaluation": ev_info, "holdout_labels": label_status,
            "notes": notes,
            "files": [{"path": p, "kind": k, "bytes": len(d), "sha256": _sha(d)} for p, (d, k) in files.items()],
        }
        return top, files, manifest

    # ------------------------------------------------------------ 응답 모델
    export_input = api.model("ExportInput", {
        "split_id": fields.String(required=True, description="분할 ID", example="split_20835ba5092846d1"),
        "deletion_request_id": fields.String(description="삭제 요청 ID (없으면 분할 파일만)",
                                             example="cifar10_seed21_S1"),
        "experiment_id": fields.String(description="끝난 실험 ID. 주면 설정·일정·이력·지표·예측도 넣음"),
        "evaluation_id": fields.String(description="최종 평가 ID(heval_...). 주면 Holdout 예측 CSV 도 넣음"),
        "include_holdout_labels": fields.Boolean(
            description="Holdout 정답 파일도 넣기. 이 분할로 최종 평가를 한 적이 있고 confirm_sensitive 가 true 일 때만 들어감",
            default=False),
        "confirm_sensitive": fields.Boolean(description="'Holdout 정답이 들어간다' 는 것을 확인함", default=False),
        "background": fields.Boolean(description="ZIP 생성을 작업으로 등록하고 job_id 를 받습니다", default=False),
    })
    export_model = api.model("Export", {
        "schema_version": fields.String(example=V),
        "export_id": fields.String(example="exp_3f2a..."),
        "download_url": fields.String(example="/api/export/export_3f2a.../download"),
        "manifest": fields.Raw(description="export_manifest.json 내용"),
        "job_id": fields.String(description="백그라운드 ZIP 작업 ID"),
    })
    options_model = api.model("ExportOptions", {
        "schema_version": fields.String(example=V),
        "pairs": fields.Raw(), "experiments": fields.Raw(), "evaluations": fields.Raw(),
    })

    def get_export_or_abort(export_id):
        d = export_root() / export_id
        if not export_id.startswith("export_") or not (d / "export_manifest.json").is_file():
            ns.abort(404, f"{export_id} 내보내기가 없습니다")
        return d

    def make_export(export_id, split, req, exp, ev, include_labels, confirm_labels):
        top, files, manifest = build(split, req, exp, ev, include_labels, confirm_labels)
        manifest["export_id"] = export_id
        directory = export_root() / export_id
        directory.mkdir(parents=True, exist_ok=True)
        mbytes = _json(manifest)
        with zipfile.ZipFile(directory / f"{top}.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for path, (data, _) in files.items():
                archive.writestr(path, data)
            archive.writestr(f"{top}/export_manifest.json", mbytes)
        (directory / "export_manifest.json").write_bytes(mbytes)
        return {"schema_version": V, "export_id": export_id,
                "download_url": f"/api/export/{export_id}/download", "manifest": manifest}

    def export_work(export_id, split_id, request_id, experiment_id, evaluation_id, include_labels, confirm_labels):
        def work(report):
            report("export", 0.1, "ZIP 파일을 만드는 중입니다")
            split = db.session.get(A.Split, split_id)
            req = db.session.get(A.DeletionRequest, request_id) if request_id else None
            exp = db.session.get(A.Experiment, experiment_id) if experiment_id else None
            ev = next((row for row in holdout_evaluations(split_id)
                       if row["evaluation_id"] == evaluation_id), None) if evaluation_id else None
            if not split or (request_id and not req) or (experiment_id and not exp) or (evaluation_id and not ev):
                raise ValueError("ZIP 생성에 필요한 분할·실험·평가 기록을 찾을 수 없습니다")
            result = make_export(export_id, split, req, exp, ev, include_labels, confirm_labels)
            return {"export_id": export_id, "download_url": result["download_url"]}
        return work

    # ------------------------------------------------------------ API
    @ns.route("/options")
    class ExportOptions(Resource):
        @ns.doc("내보낼 수 있는 항목")
        @ns.marshal_with(options_model)
        def get(self):
            """분할+삭제 요청, 끝난 실험, 최종 평가 목록 (저장소 이름과 같이)"""
            pairs, exps = [], []
            for d in A.DeletionRequest.query.order_by(A.DeletionRequest.created_at.desc()):
                s = db.session.get(A.Split, d.split_id)
                pairs.append({"split_id": d.split_id, "deletion_request_id": d.deletion_request_id,
                              "dataset_id": s.dataset_id, "seed": s.seed, "scenario": d.scenario,
                              "name": name_of("pair", d.deletion_request_id),
                              "evaluated": bool(holdout_evaluations(d.split_id))})
            for e in A.Experiment.query.order_by(A.Experiment.created_at.desc()):
                if A.job_status(e.job_id) == "succeeded":
                    exps.append({"experiment_id": e.experiment_id, "split_id": e.split_id,
                                 "deletion_request_id": e.deletion_request_id, "run_mode": e.run_mode,
                                 "name": name_of("experiment", e.experiment_id)})
            evals = [{"evaluation_id": r["evaluation_id"], "split_id": r["split_id"],
                      "experiment_id": r["experiment_id"], "history": r["history"], "method": r["method"],
                      "model_tag": r["model_tag"], "created_at": str(r["created_at"])}
                     for r in holdout_evaluations()]
            return {"schema_version": V, "pairs": pairs, "experiments": exps, "evaluations": evals}

    @ns.route("/")
    class ExportCreate(Resource):
        @ns.doc("내보내기 zip 만들기")
        @ns.expect(export_input, validate=True)
        @ns.marshal_with(export_model, code=201, skip_none=True)
        @ns.response(202, "백그라운드 ZIP 작업 등록")
        @ns.response(400, "입력이 맞지 않습니다")
        @ns.response(404, "그 ID 가 없습니다")
        @ns.response(409, "실험이 아직 끝나지 않았거나 파일이 맞지 않습니다")
        def post(self):
            """고른 분할(+삭제 요청, 실험, 최종 평가)의 분할·정답·예측·설정 파일을 zip 으로 묶고 manifest 를 돌려준다"""
            p = request.get_json()
            split = db.session.get(A.Split, p["split_id"])
            if split is None:
                ns.abort(404, f"{p['split_id']} 분할이 없습니다")
            req = None
            if p.get("deletion_request_id"):
                req = db.session.get(A.DeletionRequest, p["deletion_request_id"])
                if req is None or req.split_id != split.split_id:
                    ns.abort(400, f"{p['deletion_request_id']} 는 이 분할의 삭제 요청이 아닙니다")
            exp = None
            if p.get("experiment_id"):
                exp = db.session.get(A.Experiment, p["experiment_id"])
                if exp is None:
                    ns.abort(404, f"{p['experiment_id']} 실험이 없습니다")
                if exp.split_id != split.split_id or (req and exp.deletion_request_id != req.deletion_request_id):
                    ns.abort(400, "이 실험은 고른 분할·삭제 요청으로 만든 것이 아닙니다")
                if A.job_status(exp.job_id) != "succeeded":
                    ns.abort(409, f"실험이 아직 끝나지 않았습니다 ({A.job_status(exp.job_id)})")
                req = req or db.session.get(A.DeletionRequest, exp.deletion_request_id)
            ev = None
            if p.get("evaluation_id"):
                ev = next((r for r in holdout_evaluations() if r["evaluation_id"] == p["evaluation_id"]), None)
                if ev is None:
                    ns.abort(404, f"{p['evaluation_id']} 최종 평가가 없습니다")
                if ev["split_id"] != split.split_id:
                    ns.abort(400, "이 최종 평가는 고른 분할의 것이 아닙니다")
            export_id = A.new_id("export")
            include_labels, confirm_labels = bool(p.get("include_holdout_labels")), bool(p.get("confirm_sensitive"))
            if p.get("background"):
                job_id = A.new_id("job")
                work = export_work(export_id, split.split_id, req.deletion_request_id if req else None,
                                   exp.experiment_id if exp else None, ev["evaluation_id"] if ev else None,
                                   include_labels, confirm_labels)
                db.session.add(A.Job(job_id=job_id, operation="export", target_id=export_id))
                db.session.commit()
                A.start_job(job_id, work)
                return {"schema_version": V, "export_id": export_id, "job_id": job_id}, 202
            try:
                return make_export(export_id, split, req, exp, ev, include_labels, confirm_labels), 201
            except ValueError as e:
                ns.abort(409, str(e))
            except FileNotFoundError as e:
                ns.abort(409, f"필요한 파일이 없습니다: {e.filename}")

    @ns.route("/<string:export_id>")
    @ns.param("export_id", "내보내기 ID (export_...)")
    @ns.response(404, "그 ID 의 내보내기가 없습니다")
    class ExportItem(Resource):
        @ns.doc("manifest 보기")
        def get(self, export_id):
            """내보내기 manifest (파일 목록·해시·주의 사항)"""
            d = get_export_or_abort(export_id)
            return json.loads((d / "export_manifest.json").read_text(encoding="utf-8"))

    @ns.route("/<string:export_id>/download")
    @ns.param("export_id", "내보내기 ID (export_...)")
    @ns.response(404, "그 ID 의 내보내기가 없습니다")
    class ExportDownload(Resource):
        @ns.doc("zip 내려받기")
        @ns.produces(["application/zip"])
        def get(self, export_id):
            """만들어 둔 zip 을 내려받는다"""
            d = get_export_or_abort(export_id)
            z = next(d.glob("*.zip"))
            return Response(z.read_bytes(), mimetype="application/zip",
                            headers={"Content-Disposition": f'attachment; filename="{z.name}"'})

    A.app.add_url_rule("/export", "export_page", lambda: render_template("export.html"))
