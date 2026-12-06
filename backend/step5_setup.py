"""Step 5 실험 환경 준비 (기존 API 를 Flask test client 로 그대로 호출합니다).

  python backend/step5_setup.py            # 분할 · 삭제 요청 · Base 모델 (8조건) 준비
  python backend/step5_setup.py --smoke    # 위 준비 + 한 조건(CIFAR-10 seed 21 S1)으로 M0~M4 실험 1회 (동작 확인용)

조건: 데이터셋 2개(cifar10, svhn) × 시드 2개(21, 42) × 삭제 요청 2개(S1, S2) = 8개.
각 조건마다 Base 9,500장으로 STEP4 "채널 확대 + 가중치 감쇠" 설정(unlearn_m4.BASE_MODEL_CONFIG)의 CNN 을 학습하고
Memory Bank 를 만듭니다. 결과 ID 는 artifacts/step5/setup.json 에 저장되고, 이미 준비된 조건은 건너뜁니다.
Unlearning 기본 방법은 M4 v2 (unlearn_m4.DEFAULT_M4) 이며 실험(POST /api/experiments/)에서 M1~M3 와 함께 실행됩니다.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app as A  # noqa: E402
import unlearn_m4  # noqa: E402

DATASETS = ("cifar10", "svhn")
SEEDS = (21, 42)
SCENARIOS = ("S1", "S2")
SETUP_FILE = A.ARTIFACTS_DIR / "step5" / "setup.json"


def call(client, method, url, **kw):
    r = getattr(client, method)(url, **kw)
    if r.status_code >= 400:
        raise RuntimeError(f"{method.upper()} {url} → {r.status_code}: {r.get_json()}")
    return r.get_json()


def wait(client, job_id, label):
    last = None
    while True:
        j = call(client, "get", f"/api/jobs/{job_id}")
        msg = (j.get("progress") or {}).get("message")
        if msg != last:
            print(f"    [{label}] {j['status']} {msg or ''}", flush=True)
            last = msg
        if j["status"] in ("succeeded", "failed"):
            if j["status"] == "failed":
                raise RuntimeError(f"{label} 실패: {j['error']}")
            return j["result"]
        time.sleep(1)


def load_setup():
    return json.loads(SETUP_FILE.read_text()) if SETUP_FILE.is_file() else {"conditions": {}}


def save_setup(setup):
    SETUP_FILE.parent.mkdir(parents=True, exist_ok=True)
    SETUP_FILE.write_text(json.dumps(setup, ensure_ascii=False, indent=2))


def prepare(client):
    setup = load_setup()
    setup["base_model_config"] = unlearn_m4.BASE_MODEL_CONFIG
    setup["base_model_name"] = unlearn_m4.BASE_MODEL_NAME
    setup["unlearning_default"] = {"method": "M4", "m4": unlearn_m4.DEFAULT_M4}
    for ds in DATASETS:
        for seed in SEEDS:
            split = call(client, "post", "/api/splits/generate", json={"dataset_id": ds, "seed": seed})
            for sc in SCENARIOS:
                key = f"{ds}_seed{seed}_{sc}"
                cond = setup["conditions"].get(key, {})
                req = call(client, "post", "/api/deletion-requests/",
                           json={"split_id": split["split_id"], "scenario": sc})
                assert req["checks"]["overlap_ids"] == 0 and req["episode_count"] == 500, req["checks"]
                cond.update({"dataset_id": ds, "seed": seed, "scenario": sc, "split_id": split["split_id"],
                             "deletion_request_id": req["deletion_request_id"], "deletion_checks": req["checks"]})
                model_id = cond.get("model_id")
                ok = model_id and A.db.session.get(A.TrainedModel, model_id) is not None \
                    and A.job_status(A.db.session.get(A.TrainedModel, model_id).job_id) == "succeeded" \
                    and cond.get("base_model_config") == unlearn_m4.BASE_MODEL_CONFIG
                if not ok:
                    print(f"[{key}] Base 학습 ({unlearn_m4.BASE_MODEL_NAME})", flush=True)
                    m = call(client, "post", "/api/models/train", json={
                        "split_id": split["split_id"], "deletion_request_id": req["deletion_request_id"],
                        "config": {**unlearn_m4.BASE_MODEL_CONFIG, "seed": seed}})
                    res = wait(client, m["job_id"], key)
                    cond.update({"model_id": m["model_id"], "base_model_config": unlearn_m4.BASE_MODEL_CONFIG,
                                 "base_model_name": unlearn_m4.BASE_MODEL_NAME, "checkpoint": res["checkpoint"],
                                 "checkpoint_sha256": res["checkpoint_sha256"],
                                 "val_accuracy": res["final"]["validation"]["accuracy"],
                                 "val_loss": res["final"]["validation"]["loss"],
                                 "test_accuracy": res["final"]["public_test"]["accuracy"],
                                 "training_seconds": res["training_seconds"], "model_tag": res["model_tag"]})
                else:
                    print(f"[{key}] 이미 준비됨 ({model_id})")
                setup["conditions"][key] = cond
                save_setup(setup)
    return setup


def smoke(client, setup, key="cifar10_seed21_S1"):
    c = setup["conditions"][key]
    print(f"[smoke] {key} 실험 (Early/Late/Reference + M1~M4)", flush=True)
    e = call(client, "post", "/api/experiments/", json={
        "split_id": c["split_id"], "deletion_request_id": c["deletion_request_id"],
        "model_id": c["model_id"], "run_mode": "research", "config": {"seed": c["seed"]}})
    res = wait(client, e["job_id"], "smoke")
    rows = call(client, "get", f"/api/experiments/{e['experiment_id']}/metrics")["rows"]
    print("\n  history method  upd  forgetGap(cnn)  retainAcc(cnn)  testAcc(cnn)  MIA(cnn)")
    for r in rows:
        print(f"  {r['history']:7} {r['method']:6} {r['cost']['gradient_updates']:4}  "
              f"{r['cnn']['gap']['forget'] if r['cnn']['gap']['forget'] is not None else '-':>14}  "
              f"{r['cnn']['accuracy']['retain']:>14}  {r['cnn']['accuracy']['test']:>12}  {r['cnn']['mia_auc']:>8}")
        if r["method"] == "M4":
            print("          M4:", json.dumps({k: r["m4"][k] for k in ("history", "selected_step", "loss_checks")},
                                             ensure_ascii=False))
    setup["smoke"] = {"condition": key, "experiment_id": e["experiment_id"], "checks": res["checks"]}
    save_setup(setup)
    print("\n  checks:", json.dumps(res["checks"], ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="준비 후 한 조건으로 M0~M4 실험 1회")
    args = ap.parse_args()
    print("device:", A.cnn.DEVICE)
    with A.app.app_context():
        client = A.app.test_client()
        s = prepare(client)
        if args.smoke:
            smoke(client, s)
    print(f"\n저장: {A.rel_path(SETUP_FILE)}")
