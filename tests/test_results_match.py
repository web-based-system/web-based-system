"""명세서 16장 "지표 재계산 검증" · "웹에 표시된 결과와 저장된 평가 파일의 일치 검사".

저장된 실험(artifacts/experiments/*)마다
  1. predictions.npz 로 지표를 다시 계산하면 metrics.json 과 같다 (recompute.py)
  2. 웹 화면이 읽는 API 응답(GET /api/experiments/{id}/metrics, /history)이 저장 파일과 같다
최종 평가(Holdout)마다
  3. GET /api/holdout/evaluations 의 요약이 저장된 evaluation_*.json 과 같고, 예측 파일 해시가 기록과 같다
내보내기
  4. 끝난 실험 하나로 zip 을 만들면 명세서 16장 필수 파일이 들어 있다
"""
import hashlib
import io
import json
import shutil
import zipfile

import pytest

import recompute
from conftest import ROOT

EXP_DIR = ROOT / "artifacts" / "experiments"


def finished_experiments(app_module):
    with app_module.app.app_context():
        out = []
        for e in app_module.Experiment.query.all():
            if app_module.job_status(e.job_id) == "succeeded" and (EXP_DIR / e.experiment_id / "metrics.json").is_file():
                out.append((e.experiment_id, e.config.get("seed")))
        return out


@pytest.fixture(scope="module")
def experiments(app_module):
    exps = finished_experiments(app_module)
    if not exps:
        pytest.skip("끝난 실험이 없습니다")
    return exps


def test_metrics_recompute_from_predictions(experiments):
    for eid, seed in experiments:
        res = recompute.verify_experiment(eid, seed)
        assert res["passed"], (eid, res["problems"][:5])


def test_web_metrics_equal_saved_file(client, experiments):
    for eid, seed in experiments:
        shown = client.get(f"/api/experiments/{eid}/metrics").get_json()
        saved = json.loads((EXP_DIR / eid / "metrics.json").read_text(encoding="utf-8"))["rows"]
        base = [r for r in shown["rows"] if not r.get("run_id")]
        assert len(base) == len(saved)
        res = recompute.verify_rows(shown["rows"], EXP_DIR / eid, seed)
        assert res["passed"], (eid, res["problems"][:5])


def test_web_history_equal_saved_file(client, experiments):
    for eid, _ in experiments:
        shown = client.get(f"/api/experiments/{eid}/history").get_json()
        saved = json.loads((EXP_DIR / eid / "history.json").read_text(encoding="utf-8"))
        s_points = {r["run"]: r["points"] for r in saved["runs"]}
        for run in shown["runs"]:
            for a, b in zip(run["points"], s_points[run["run"]]):
                for k in ("step", "loss", "forget_acc", "retain_acc", "test_acc", "gap_forget"):
                    assert a[k] == b[k], (eid, run["run"], k)


def test_holdout_web_summary_equals_saved_evaluation(client, app_module):
    items = client.get("/api/holdout/evaluations").get_json()["items"]
    if not items:
        pytest.skip("최종 평가 기록이 없습니다")
    for it in items:
        f = ROOT / "artifacts" / "holdout" / it["finalization_id"] / f"evaluation_{it['evaluation_id']}.json"
        saved = json.loads(f.read_text(encoding="utf-8"))
        fin = saved["holdout"]["models"]["final"]["combined"]
        assert it["summary"]["accuracy"] == fin["accuracy"]
        assert it["summary"]["macro_f1"] == fin["macro_f1"]
        assert it["summary"]["gap"] == saved["holdout"]["gap"]["combined"]["final_vs_reference"]
        ev =client.get(f"/api/holdout/evaluations/{it['evaluation_id']}").get_json()
        with app_module.app.app_context():
            from sqlalchemy import text

            row = app_module.db.session.execute(text("SELECT path, sha256 FROM holdout_prediction WHERE "
                                                     "predictions_id = :i"), {"i": ev["predictions_id"]}).first()
        assert hashlib.sha256((ROOT / row.path).read_bytes()).hexdigest() == row.sha256


REQUIRED_IN_EXPORT = [
    "data/manifests/dataset_manifest.json", "data/manifests/split_manifest.csv",
    "data/labeled/train_labels.csv", "data/labeled/validation_labels.csv", "data/labeled/public_test_labels.csv",
    "data/holdout/holdout_inputs.csv", "forget_requests.csv",
    "experiment/batch_schedule.json", "experiment/exposure_log.csv", "experiment/checkpoint_manifest.csv",
    "experiment/training_history.csv", "experiment/predictions/model_predictions.parquet",
    "experiment/metrics/metrics.csv", "config/method_config.json", "experiment/ablation_results.csv",
    "config/environment.json", "reproduce/reproduce.py", "reproduce/run_config.json",
]


def test_export_contains_required_files(client, app_module, experiments):
    import pandas as pd

    eid = experiments[0][0]
    with app_module.app.app_context():
        e = app_module.db.session.get(app_module.Experiment, eid)
        body = {"split_id": e.split_id, "deletion_request_id": e.deletion_request_id, "experiment_id": eid}
    r = client.post("/api/export/", json=body)
    assert r.status_code == 201, r.get_json()
    data = client.get(r.get_json()["download_url"]).data
    shutil.rmtree(ROOT / "artifacts" / "exports" / r.get_json()["export_id"], ignore_errors=True)  # 테스트 흔적 정리
    z = zipfile.ZipFile(io.BytesIO(data))
    names = z.namelist()
    for req in REQUIRED_IN_EXPORT:
        assert any(n.endswith(req) for n in names), req
    pq = next(n for n in names if n.endswith("model_predictions.parquet"))
    df = pd.read_parquet(io.BytesIO(z.read(pq)))
    assert {"source", "subset", "sample_id", "label", "p0", "p9"} <= set(df.columns) and len(df) > 0
    env = json.loads(z.read(next(n for n in names if n.endswith("environment.json"))))
    assert env["packages"]["torch"] and "git" in env
    assert not any(n.endswith("holdout_labels.csv") for n in names)  # 확인 없이는 정답이 들어가지 않음


def test_spec_experiment_export_route(client, experiments):
    """명세서 13장 핵심 API: GET /api/experiments/{id}/export (기본 csv, format=zip 이면 전체 zip)."""
    eid = experiments[0][0]
    r = client.get(f"/api/experiments/{eid}/export?format=zip")
    assert r.status_code == 200 and r.mimetype == "application/zip"
    names = zipfile.ZipFile(io.BytesIO(r.data)).namelist()
    assert any(n.endswith("export_manifest.json") for n in names)
    assert r.headers.get("X-Export-Id", "").startswith("export_")
    shutil.rmtree(ROOT / "artifacts" / "exports" / r.headers["X-Export-Id"], ignore_errors=True)


def test_spec_experiment_export_csv(client, experiments):
    r = client.get(f"/api/experiments/{experiments[0][0]}/export")
    assert r.status_code == 200 and r.mimetype == "text/csv"
