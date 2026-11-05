"""전체 API 흐름 테스트 (synthetic 데이터 + mock 모델). 실행: pytest -q"""
import io
import zipfile

from .conftest import wait_job


def test_datasets(client):
    r = client.get("/api/datasets").get_json()
    assert {d["id"] for d in r["items"]} >= {"cifar10", "svhn"}
    s = client.get("/api/datasets/cifar10/summary").get_json()
    assert s["official"]["train"]["count"] == 50000
    assert client.get("/api/datasets/nope/summary").status_code == 404


def test_split_reproducible(client):
    a = client.post("/api/splits/generate", json={"dataset": "cifar10", "seed": 21}).get_json()
    assert a["validation"]["passed"] and a["validation"]["no_overlap"]
    assert a["counts"]["train"]["count"] == 10000
    assert a["counts"]["validation"]["count"] == 2000
    assert a["counts"]["public_test"]["count"] == 2000
    assert a["counts"]["holdout"]["count"] == 500
    b = client.post("/api/splits/generate", json={"dataset": "cifar10", "seed": 21}).get_json()
    assert b["content_hash"] == a["content_hash"] and b["validation"]["reproducible"] is True
    c = client.post("/api/splits/generate", json={"dataset": "cifar10", "seed": 42}).get_json()
    assert c["content_hash"] != a["content_hash"]
    page = client.get(f"/api/splits/{a['id']}?set=train&limit=5").get_json()
    assert page["images"]["total"] == 10000 and len(page["images"]["items"]) == 5
    assert client.get(f"/api/splits/{a['id']}?set=holdout").status_code == 400
    img = client.get(page["images"]["items"][0]["image_url"])
    assert img.status_code == 200 and img.data[:4] == b"\x89PNG"


def test_deletion_requests(client):
    for scen, tc in (("S1", None), ("S2", 3)):
        r = client.post("/api/deletion-requests", json={"split_id": "cifar10-seed21", "scenario": scen,
                                                        "seed": 21, "target_class": tc or 3})
        assert r.status_code == 201
        d = r.get_json()
        assert d["validation"]["passed"]
        assert d["counts"]["episode"] == 500 and d["counts"]["base"] == 9500
        if scen == "S1":
            assert d["counts"]["class_counts"]["episode"] == [50] * 10
        else:
            assert d["counts"]["class_counts"]["episode"][3] == 500
            assert d["counts"]["class_counts"]["base"][3] == 500
    g = client.get("/api/deletion-requests/cifar10-seed21-S1-seed21?limit=10").get_json()
    assert g["images"]["total"] == 500 and len(g["images"]["items"]) == 10
    assert client.post("/api/deletion-requests", json={"split_id": "x", "scenario": "S1"}).status_code == 404
    assert client.post("/api/deletion-requests", json={"split_id": "cifar10-seed21"}).status_code == 400


def test_train_model(client):
    r = client.post("/api/models/train", json={"deletion_request_id": "cifar10-seed21-S1-seed21"})
    assert r.status_code == 202
    body = r.get_json()
    job = wait_job(client, body["job"]["id"])
    assert job["status"] == "succeeded", job
    m = client.get(f"/api/models/{body['model']['id']}").get_json()
    assert m["status"] == "succeeded" and m["metrics"]["n_train"] == 9500 and m["mock"] is True


def test_full_experiment_flow(client):
    r = client.post("/api/experiments", json={"deletion_request_id": "cifar10-seed21-S2-seed21-c3",
                                              "schedule": "late", "seed": 21})
    assert r.status_code == 202
    exp_id = r.get_json()["experiment"]["id"]
    job = wait_job(client, r.get_json()["job"]["id"])
    assert job["status"] == "succeeded", job
    exp = client.get(f"/api/experiments/{exp_id}").get_json()
    assert all(exp["result"]["schedule_checks"].values())
    assert exp["unlearning_runs"][0]["method"] == "M0"

    h = client.get(f"/api/experiments/{exp_id}/history").get_json()
    assert set(h["runs"]) == {"late", "r_late"}
    assert len(h["runs"]["late"]) == 201
    assert sum(x["episode_images"] for x in h["runs"]["late"]) == 2000
    assert sum(x["episode_images"] for x in h["runs"]["r_late"]) == 0

    for method in ("M1", "M2", "M3", "M4"):
        u = client.post("/api/unlearning", json={"experiment_id": exp_id, "method": method})
        assert u.status_code == 202
        assert wait_job(client, u.get_json()["job"]["id"])["status"] == "succeeded"
    run = client.get(f"/api/unlearning/{u.get_json()['unlearning_run']['id']}").get_json()
    assert run["result"]["memory_bank_episode_count"] == 0

    m = client.get(f"/api/experiments/{exp_id}/metrics?include_roc=1").get_json()
    assert [x["method"] for x in m["items"]] == ["M0", "M1", "M2", "M3", "M4"]
    assert 0 <= m["items"][0]["mia_auc"] <= 1 and m["items"][0]["mia_roc"]

    s = client.get(f"/api/experiments/{exp_id}/samples?method=M2&subset=forget&sort=gap_desc&limit=5").get_json()
    assert s["total"] == 500 and len(s["items"]) == 5
    gaps = [x["gap_to_reference"] for x in s["items"]]
    assert gaps == sorted(gaps, reverse=True)

    sid = s["items"][0]["image_id"]
    p = client.get(f"/api/predictions/{sid}?experiment_id={exp_id}&method=M2").get_json()
    assert abs(sum(p["final"]["probs"]) - 1) < 1e-3
    assert len(p["memory_bank"]["neighbors"]) == 5
    assert all(n["role"] == "base" and n["image_id"] != sid for n in p["memory_bank"]["neighbors"])
    assert abs(p["gap_to_reference"] - s["items"][0]["gap_to_reference"]) < 1e-3

    z = client.get(f"/api/experiments/{exp_id}/export")
    assert z.status_code == 200
    names = zipfile.ZipFile(io.BytesIO(z.data)).namelist()
    for f in ("data/manifests/split_manifest.csv", "data/holdout/holdout_labels.csv", "experiment/metrics.csv",
              "experiment/batch_schedule.json", "experiment/exposure_log.csv", "experiment/training_history.csv",
              "experiment/forget_requests.csv", "environment.json"):
        assert f in names, f


def test_holdout(client):
    r = client.post("/api/holdout/predict", json={"split_id": "cifar10-seed21"})
    assert r.status_code == 202
    hid = r.get_json()["holdout_run"]["id"]
    assert wait_job(client, r.get_json()["job"]["id"])["status"] == "succeeded"
    e = client.post("/api/holdout/evaluate", json={"holdout_run_id": hid}).get_json()
    assert e["status"] == "evaluated" and e["evaluation"]["n"] == 500
    assert all(e["evaluation"]["id_check"].values())


def test_errors(client):
    assert client.get("/api/jobs/job_nope").status_code == 404
    assert client.post("/api/unlearning", json={"experiment_id": "exp_nope", "method": "M1"}).status_code == 404
    assert client.post("/api/splits/generate", data="{bad", content_type="application/json").status_code == 400
    assert client.post("/api/splits/generate", json={"dataset": "aegis2"}).status_code == 400
