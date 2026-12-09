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
    data/        manifests/{split_manifest.csv, dataset_manifest.json},
                 labeled/{train,validation,public_test}_labels.csv,
                 holdout/holdout_inputs.csv, [holdout/holdout_labels.csv — 아래 규칙],
                 deletion_requests/<id>/{forget_requests.csv, deletion_manifest.csv}
    config/      split_config.json, deletion_config.json, config.json, method_config.json (M4 설정 포함),
                 environment.json (패키지 버전·git commit·장치)
    experiment/  batch_schedule.json, exposure_log.csv, checkpoint_manifest.csv, training_history.csv,
                 metrics/metrics.csv, ablation_results.csv,
                 predictions/model_predictions.parquet (+ 같은 내용의 .csv)
    holdout/     holdout_predictions.csv (정답 열 없음, 최종 평가를 한 경우), holdout_evaluation.json
    reproduce/   reproduce.py (scripts/reproduce.py 사본), run_config.json, README.md (다시 만드는 명령)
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
import subprocess
import sys
import zipfile
from importlib import metadata

import numpy as np
from flask import Response, render_template, request
from flask_restx import Resource, fields
from sqlalchemy import text

import ablation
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


def _parquet(header, rows):
    """명세서 16장 model_predictions.parquet (pandas + pyarrow)."""
    import pandas as pd

    buf = io.BytesIO()
    pd.DataFrame(rows, columns=header).to_parquet(buf, index=False)
    return buf.getvalue()


def _git_commit(root):
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True,
                               timeout=10).stdout.strip()
        return {"commit": out.stdout.strip() or None, "uncommitted_changes": bool(dirty)}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "uncommitted_changes": None}


def _pkg(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def environment(A, V):
    """실행 설정과 소프트웨어 환경 (명세서 16장 environment.json)."""
    import torch

    req = A.PROJECT_ROOT / "requirements.txt"
    return {
        "schema_version": V,
        "python": sys.version, "platform": platform.platform(),
        "packages": {p: _pkg(p) for p in ("torch", "torchvision", "numpy", "scipy", "scikit-learn", "pandas",
                                          "pyarrow", "pillow", "Flask", "flask-restx", "Flask-SQLAlchemy")},
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "torch_threads": torch.get_num_threads(),
        "git": _git_commit(A.PROJECT_ROOT),
        "requirements_sha256": _sha(req.read_bytes()) if req.is_file() else None,
        "dataset_source": "data/raw (torchvision 원본: CIFAR10, SVHN)",
        "exported_at": A.utc_now().isoformat(),
    }


def _reproduce_readme(cfg):
    scen = cfg["scenario"] or "S1"
    m4 = ""
    if cfg["m4_params"]:
        m4 = f" --m4-params '{json.dumps(cfg['m4_params'])}'"
    mode = cfg["run_mode"] or "research"
    return f"""# 이 묶음 다시 만들기

1. 저장소를 `{(cfg['git_commit'] or {}).get('commit') or '(commit 기록 없음)'}` 로 checkout 하고
   `pip install -r requirements.txt` 를 실행합니다.
2. 저장소 최상위에서 아래 명령을 실행합니다 (원본 다운로드 → 분할 → 삭제 요청 → 학습·Unlearning →
   지표 재계산 → Holdout 예측·채점 → 보고서 표).

```
python scripts/reproduce.py --datasets {cfg['dataset']} --seeds {cfg['seed']} --scenarios {scen} --mode {mode}{m4}
```

3. `reports/<이름>/` 에 생긴 `report_tables.md`, `results.csv` 와 이 묶음의 `experiment/metrics/metrics.csv` 를 비교합니다.
   분할은 `run_config.json` 의 `expected.split_hash` 와 같아야 합니다 (스크립트가 확인).

`reproduce.py` 는 이 묶음을 만들 때의 스크립트 사본입니다. 저장소의 `scripts/reproduce.py` 와 같습니다.
"""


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
        # 출처·시드·원본/분할/정답/코드 파일 해시 (없으면 record_dataset.py 로 만듦, 명세서 3.2·16장)
        add("data/manifests/dataset_manifest.json", A.ensure_dataset_manifest(root).read_bytes(), "manifest")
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
            methods = {"M0": "원래 모델", "M1": "메모리에서만 삭제", "M2": "남길 데이터로 재학습",
                       "M3": "되돌린 뒤 다시 학습"}
            m4cfg = exp.config.get("m4")
            if m4cfg:
                methods["M4"] = "학생 개선 방법 (History-aware Retain Fine-tuning)"
            add("config/method_config.json", _json({
                "schema_version": V, "experiment_id": exp.experiment_id,
                "methods": methods,
                "fine_tuning": {k: exp.config.get(k) for k in ("ft_steps", "ft_lr", "ft_layers", "ft_retain",
                                                               "ft_early_stopping") if k in exp.config},
                "m4": None if not m4cfg else {
                    "unlearning_method_id": m4cfg.get("method_id"), "name": m4cfg.get("name"),
                    "params": m4cfg.get("params"),
                    "rule": "Episode 가 학습 이력(200 Step)에서 마지막으로 나온 Step 이 앞쪽 절반이면 older, "
                            "뒤쪽 절반이면 recent 설정(lr · Update 수 · 최적 Step 복원)을 적용"},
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
            pcols = ["source", "subset", "sample_id", "label"] + [f"p{c}" for c in range(10)]
            add("experiment/predictions/model_predictions.parquet", _parquet(pcols, pr), "prediction")
            add("experiment/predictions/model_predictions.csv", _csv(pcols, pr), "prediction")

            # Ablation: 이 실험으로 끝낸 Ablation 실행을 한 표로 (명세서 16장 ablation_results.csv)
            abl_rows = []
            for a in sql("SELECT ablation_id, job_id FROM ablation_run WHERE experiment_id = :e "
                         "ORDER BY created_at", e=exp.experiment_id):
                f = A.ARTIFACTS_DIR / "ablation" / a["ablation_id"] / "result.json"
                if A.job_status(a["job_id"]) == "succeeded" and f.is_file():
                    abl_rows += [[a["ablation_id"], *r] for r in ablation.csv_rows(json.loads(f.read_text()))]
            add("experiment/ablation_results.csv", _csv(["ablation_id"] + ablation.csv_header(), abl_rows),
                "experiment")
            if not abl_rows:
                notes.append("이 실험으로 끝낸 Ablation 이 없어 ablation_results.csv 는 머리글만 있습니다.")
            exp_info = {"experiment_id": exp.experiment_id, "run_mode": exp.run_mode,
                        "rows": len(rows), "prediction_rows": len(pr), "ablation_rows": len(abl_rows)}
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

        add("config/environment.json", _json(environment(A, V)), "config")

        # 재현 스크립트 (명세서 16장 최종 재현성 제출, 20장 시연 16): 이 묶음을 다시 만드는 명령과 설정
        run_cfg = {
            "schema_version": V, "git_commit": _git_commit(A.PROJECT_ROOT),
            "dataset": did, "seed": split.seed, "scenario": req.scenario if req else None,
            "target_class": req.target_class if req else None,
            "run_mode": exp.run_mode if exp else None,
            "experiment_config": ({k: v for k, v in exp.config.items() if k not in ("model_id", "m4")}
                                  if exp else None),
            "m4_params": ((exp.config.get("m4") or {}).get("params") if exp else None),
            "expected": {"split_hash": split.split_hash, "manifest_sha256": split.manifest_sha256,
                         "forget_requests_sha256": req.forget_requests_sha256 if req else None},
        }
        add("reproduce/run_config.json", _json(run_cfg), "reproduce")
        script = A.PROJECT_ROOT / "scripts" / "reproduce.py"
        if script.is_file():
            add("reproduce/reproduce.py", script.read_bytes(), "reproduce")
        add("reproduce/README.md", _reproduce_readme(run_cfg).encode("utf-8"), "reproduce")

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

    # ------------------------------------------------------------ API
    def create_export(p):
        """POST /api/export/ 와 GET /api/experiments/{id}/export 가 함께 쓰는 zip 만들기. (export_id, zip 경로, manifest)"""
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
        try:
            top, files, manifest = build(split, req, exp, ev, bool(p.get("include_holdout_labels")),
                                         bool(p.get("confirm_sensitive")))
        except ValueError as e:
            ns.abort(409, str(e))
        except FileNotFoundError as e:
            ns.abort(409, f"필요한 파일이 없습니다: {e.filename}")
        except A.PipelineError as e:  # dataset_manifest.json 을 만들지 못함
            ns.abort(e.status, str(e))
        export_id = A.new_id("export")
        manifest["export_id"] = export_id
        d = export_root() / export_id
        d.mkdir(parents=True, exist_ok=True)
        mbytes = _json(manifest)
        with zipfile.ZipFile(d / f"{top}.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for path, (data, _) in files.items():
                z.writestr(path, data)
            z.writestr(f"{top}/export_manifest.json", mbytes)
        (d / "export_manifest.json").write_bytes(mbytes)
        return export_id, d / f"{top}.zip", manifest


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

    def export_work(export_id, payload):
        def work(report):
            report("export", 0.1, "ZIP 파일을 만드는 중입니다")
            split = db.session.get(A.Split, payload["split_id"])
            req = db.session.get(A.DeletionRequest, payload["deletion_request_id"]) if payload.get("deletion_request_id") else None
            exp = db.session.get(A.Experiment, payload["experiment_id"]) if payload.get("experiment_id") else None
            ev = next((row for row in holdout_evaluations(payload["split_id"])
                       if row["evaluation_id"] == payload.get("evaluation_id")), None) if payload.get("evaluation_id") else None
            if not split or (payload.get("deletion_request_id") and not req) or (payload.get("experiment_id") and not exp) or (payload.get("evaluation_id") and not ev):
                raise ValueError("ZIP 생성에 필요한 분할·실험·평가 기록을 찾을 수 없습니다")
            top, files, manifest = build(split, req, exp, ev, bool(payload.get("include_holdout_labels")),
                                         bool(payload.get("confirm_sensitive")))
            manifest["export_id"] = export_id
            d = export_root() / export_id
            d.mkdir(parents=True, exist_ok=True)
            mbytes = _json(manifest)
            with zipfile.ZipFile(d / f"{top}.zip", "w", zipfile.ZIP_DEFLATED) as z:
                for path, (data, _) in files.items():
                    z.writestr(path, data)
                z.writestr(f"{top}/export_manifest.json", mbytes)
            (d / "export_manifest.json").write_bytes(mbytes)
            return {"export_id": export_id, "download_url": f"/api/export/{export_id}/download"}
        return work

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
            if p.get("background"):
                split = db.session.get(A.Split, p["split_id"])
                if split is None:
                    ns.abort(404, f"{p['split_id']} 분할이 없습니다")
                export_id = A.new_id("export")
                job_id = A.new_id("job")
                db.session.add(A.Job(job_id=job_id, operation="export", target_id=export_id))
                db.session.commit()
                A.start_job(job_id, export_work(export_id, dict(p)))
                return {"schema_version": V, "export_id": export_id, "job_id": job_id}, 202
            export_id, _, manifest = create_export(p)
            return {"schema_version": V, "export_id": export_id,
                    "download_url": f"/api/export/{export_id}/download", "manifest": manifest}, 201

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

    def experiment_zip(experiment_id, evaluation_id=None):
        """GET /api/experiments/{id}/export?format=zip (experiment_export_api.py) 가 부릅니다.

        실험의 분할·정답(Holdout 정답 제외)·삭제 요청·설정·일정·이력·지표·예측·Ablation·Holdout 예측·재현 스크립트를
        zip 으로 묶어 바로 돌려줍니다 (POST /api/export/ 와 같은 내용, X-Export-Id 헤더로 manifest 조회 가능).
        evaluation_id 를 비우면 이 실험의 가장 최근 최종 평가를 넣습니다 (없으면 넣지 않음).
        """
        e = db.session.get(A.Experiment, experiment_id)
        if e is None:
            ns.abort(404, f"{experiment_id} 실험이 없습니다")
        if not evaluation_id:
            mine = [r for r in holdout_evaluations(e.split_id) if r["experiment_id"] == experiment_id]
            evaluation_id = mine[0]["evaluation_id"] if mine else None
        export_id, zpath, _ = create_export({"split_id": e.split_id, "deletion_request_id": e.deletion_request_id,
                                             "experiment_id": experiment_id, "evaluation_id": evaluation_id})
        return Response(zpath.read_bytes(), mimetype="application/zip", headers={
            "Content-Disposition": f'attachment; filename="{zpath.name}"', "X-Export-Id": export_id})

    A.experiment_export_zip = experiment_zip

    A.app.add_url_rule("/export", "export_page", lambda: render_template("export.html"))
