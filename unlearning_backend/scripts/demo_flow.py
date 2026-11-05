"""실행 중인 서버에 전체 흐름(분할 → 삭제 요청 → 실험 → Unlearning → 지표 → Holdout)을 요청해 봅니다.
실행: python run.py  (다른 터미널에서)  python scripts/demo_flow.py
"""
import json
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5000"


def call(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def wait(job):
    while True:
        j = call("GET", f"/api/jobs/{job['id']}")
        print(f"  job {j['id']} {j['status']} {j['progress']:.0%} {j['message'] or ''}")
        if j["status"] in ("succeeded", "failed"):
            return j
        time.sleep(1)


split = call("POST", "/api/splits/generate", {"dataset": "cifar10", "seed": 21})
print("split:", split["id"], "검증 통과:", split["validation"]["passed"])
req = call("POST", "/api/deletion-requests", {"split_id": split["id"], "scenario": "S1", "seed": 21})
print("deletion request:", req["id"], req["counts"]["episode"], "장")
exp = call("POST", "/api/experiments", {"deletion_request_id": req["id"], "schedule": "early", "seed": 21})
wait(exp["job"])
exp_id = exp["experiment"]["id"]
for m in ("M1", "M2", "M3"):
    wait(call("POST", "/api/unlearning", {"experiment_id": exp_id, "method": m})["job"])
for row in call("GET", f"/api/experiments/{exp_id}/metrics")["items"]:
    print(f"  {row['method']:3} forget_acc={row['forget_acc']} gap_forget={row['gap_forget']} mia={row['mia_auc']}")
ho = call("POST", "/api/holdout/predict", {"split_id": split["id"]})
wait(ho["job"])
print("holdout:", call("POST", "/api/holdout/evaluate", {"holdout_run_id": ho["holdout_run"]["id"]})["evaluation"]["accuracy"])
print("export:", f"{BASE}/api/experiments/{exp_id}/export")
