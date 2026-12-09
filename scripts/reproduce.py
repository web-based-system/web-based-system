"""최종 재현 스크립트 (명세서 16장 "최종 재현성 제출", 20장 시연 16).

저장소 최상위에서 실행합니다. 웹 화면과 같은 Flask API·DB·작업(job) 코드를 같은 프로세스 안에서 부르므로,
여기서 만든 분할·실험·최종 평가는 웹 화면(/experiments, /compare, /holdout, /export)에도 그대로 보입니다.

  1. 원본 데이터 다운로드          data_pipeline/load_dataset.py (CIFAR-10, SVHN)
  2. 데이터 분할 재생성            POST /api/splits/generate  + 임시 폴더에 같은 시드로 다시 만들어 해시 비교
                                   + dataset_manifest.json 기록
  3. 학습·삭제 요청 재생성         POST /api/deletion-requests (S1/S2), 학습 배치 일정은 실험이 시드로 다시 만듦
  4. 모델 학습 및 Unlearning 실행  POST /api/unlearning-methods (M4) → POST /api/experiments (Base 학습 →
                                   Early/Late/Reference 200 Step → M1~M4) → [--ablation] POST /api/ablations
  5. 정량 결과 재계산              backend/recompute.py: predictions.npz 로 지표를 다시 계산해 metrics.json·
                                   GET /api/experiments/{id}/metrics(웹에 보이는 값)와 비교
  6. Holdout 예측·정답 대조        POST /api/holdout/finalize → /predict → /evaluate (같은 조합은 한 번만 평가)
  7. 보고서 표 출력                reports/<이름>/{results.csv, results_mean.csv, ablation.csv, holdout.csv,
                                   report_tables.md, runs.json} 저장 + 화면 출력

예 (보고서 전체 표: 2 데이터셋 × 2 시나리오 × 2 시드, M4 v2, Ablation, Holdout M4):
    python scripts/reproduce.py --name final --datasets cifar10 svhn --scenarios S1 S2 --seeds 21 42 \
        --m4-preset v2 --ablation --holdout-method M4
빠른 확인 (Base 1 에폭):
    python scripts/reproduce.py --name smoke --datasets cifar10 --scenarios S1 --seeds 21 --mode mock
이미 만든 실험으로 표만 다시 만들기 (4·6단계 건너뜀, runs.json 사용):
    python scripts/reproduce.py --name final --stages 5 7

주의: 실행 중인 웹 서버와 같은 DB 를 쓰면 서버 쪽 작업이 '서버 재시작' 으로 실패 처리될 수 있습니다.
      서버를 끄고 실행하거나 --db 로 다른 DB 파일을 주세요. 같은 이름(--name)으로 다시 실행하면 끝난 실험은 다시 쓰고
      없는 조합만 새로 실행합니다.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
DEFAULT_DB = BACKEND / "instance" / "pipeline_api.db"
POLL_SECONDS = 5


def log(msg):
    print(msg, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ 준비
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Project 6 최종 재현 스크립트 (7단계)")
    p.add_argument("--name", default="reproduce", help="reports/<name>/ 에 결과를 저장 (같은 이름이면 이어서)")
    p.add_argument("--datasets", nargs="+", default=["cifar10", "svhn"], choices=["cifar10", "svhn"])
    p.add_argument("--scenarios", nargs="+", default=["S1", "S2"], choices=["S1", "S2"])
    p.add_argument("--seeds", nargs="+", type=int, default=[21, 42], choices=[21, 42])
    p.add_argument("--mode", default="research", choices=["research", "mock"],
                   help="research: 명세서 7장 그대로 (Base 5 에폭) / mock: Base 1 에폭 빠른 확인")
    p.add_argument("--m4-preset", default="v2", choices=["baseline", "v1", "v2", "none"],
                   help="M4 방법 설정 (none 이면 M4 를 돌리지 않음)")
    p.add_argument("--m4-params", help='M4 설정 JSON (preset 을 덮어씀). 예: \'{"older":{"lr":2.5e-5,"steps":20,'
                                       '"restore_best":true},"recent":{"lr":3e-4,"steps":100,"restore_best":false}}\'')
    p.add_argument("--ablation", action="store_true", help="4단계에서 Early·Late 각각 M4 Ablation 도 실행")
    p.add_argument("--aegis", action="store_true", help="4단계에서 Aegis 2.0 응용 실험도 실행 (--seeds 사용)")
    p.add_argument("--holdout-method", default="M4", choices=["M0", "M1", "M2", "M3", "M4"],
                   help="6단계 최종 평가에 쓸 방법 (M4 가 없으면 M2)")
    p.add_argument("--holdout-histories", nargs="+", default=["early", "late"], choices=["early", "late"])
    p.add_argument("--stages", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6, 7], choices=range(1, 8),
                   help="실행할 단계 번호 (예: --stages 5 7)")
    p.add_argument("--db", help=f"DB 파일 경로 (기본 {DEFAULT_DB.relative_to(ROOT)})")
    p.add_argument("--force", action="store_true", help="DB 에 실행 중 작업이 있어도 진행")
    return p.parse_args(argv)


def check_db_idle(db_path, force):
    """앱을 import 하면 queued/running 작업을 '서버 재시작' 실패로 바꾸므로, 먼저 확인합니다."""
    if not db_path.is_file():
        return
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        n = con.execute("SELECT count(*) FROM job WHERE status IN ('queued','running')").fetchone()[0]
    except sqlite3.Error:
        n = 0
    finally:
        con.close()
    if n and not force:
        sys.exit(f"DB 에 실행 중인 작업이 {n}개 있습니다 (웹 서버가 켜져 있나요?). 끝난 뒤 실행하거나 --force / --db 를 쓰세요.")
    try:  # debug 서버(python backend/app.py)는 backend/*.py 가 바뀌면 다시 켜지면서 이 스크립트의 작업을 실패 처리합니다
        import urllib.request

        urllib.request.urlopen("http://127.0.0.1:5000/api/swagger.json", timeout=2)
        log("※ 웹 서버(127.0.0.1:5000)가 같은 DB 로 켜져 있습니다. 실행 중에 backend/*.py 를 고치면 서버가 다시 켜지며 "
            "작업이 server_restarted 로 실패합니다.")
    except OSError:
        pass


class Client:
    """Flask test client 로 API 를 부르고, 작업이 끝날 때까지 기다립니다."""

    def __init__(self, app_module):
        self.A = app_module
        self.c = app_module.app.test_client()

    def call(self, method, url, body=None, ok=(200, 201, 202)):
        r = self.c.open(url, method=method, json=body, follow_redirects=True)
        data = r.get_json(silent=True)
        if r.status_code not in ok:
            raise RuntimeError(f"{method} {url} → {r.status_code}: {data}")
        return data

    def wait(self, job_id, label):
        last = None
        while True:
            j = self.call("GET", f"/api/jobs/{job_id}")
            msg = (j.get("progress") or {}).get("message")
            pct = (j.get("progress") or {}).get("percent")
            if j["status"] in ("succeeded", "failed"):
                if j["status"] == "failed":
                    raise RuntimeError(f"{label} 실패: {j.get('error')}")
                log(f"    ✓ {label} 완료")
                return j
            if (pct, msg) != last:
                log(f"    … {label}: {pct}% {msg or ''}")
                last = (pct, msg)
            time.sleep(POLL_SECONDS)


# ------------------------------------------------------------------ 단계
def stage1_download():
    log("\n[1/7] 원본 데이터 다운로드 (data_pipeline/load_dataset.py)")
    subprocess.run([sys.executable, str(ROOT / "data_pipeline" / "load_dataset.py")], cwd=ROOT, check=True)


def stage2_splits(cl, runs, args):
    log("\n[2/7] 데이터 분할 재생성 + 같은 시드 재현 확인")
    A = cl.A
    for seed in args.seeds:
        for ds in args.datasets:
            s = cl.call("POST", "/api/splits/generate", {"dataset_id": ds, "dataset_version": "v1", "seed": seed})
            bad = {k: v for k, v in (s.get("checks") or {}).items() if v is False or (k == "duplicate_ids" and v)}
            if bad:
                raise RuntimeError(f"{ds} seed {seed} 분할 검사 실패: {bad}")
            runs["splits"][f"{ds}|{seed}"] = {"split_id": s["split_id"], "split_hash": s["split_hash"]}
            log(f"    {ds} seed {seed}: {s['split_id']} (hash {s['split_hash'][:12]}…) 중복 0")
        # 같은 시드로 임시 폴더에 다시 만들어 파일 해시를 비교합니다 (명세서 16장 "동일 시드의 데이터 분할 재현")
        split = A.db.session.get(A.Split, runs["splits"][f"{args.datasets[0]}|{seed}"]["split_id"])
        data_dir = ROOT / split.data_dir
        tmp = Path(tempfile.mkdtemp(prefix=f"repro_seed{seed}_"))
        try:
            A.run_pipeline(tmp, seed)
            names = ["manifests/split_manifest.csv", "labeled/train_labels.csv", "labeled/validation_labels.csv",
                     "labeled/public_test_labels.csv", "holdout/holdout_inputs.csv", "holdout/holdout_labels.csv",
                     "forget_requests.csv"]
            diff = [n for n in names if sha256(tmp / n) != sha256(data_dir / n)]
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if diff:
            raise RuntimeError(f"seed {seed}: 다시 만든 분할이 저장된 파일과 다릅니다: {diff}")
        manifest = A.ensure_dataset_manifest(data_dir)
        runs["seed_dirs"][str(seed)] = {"data_dir": split.data_dir,
                                         "dataset_manifest_sha256": sha256(manifest)}
        log(f"    seed {seed}: 다시 만든 분할·정답·삭제 요청 7개 파일 해시 일치 · dataset_manifest.json 기록")


def stage3_deletions(cl, runs, args):
    log("\n[3/7] 삭제 요청 재생성 (S1/S2)")
    for seed in args.seeds:
        for ds in args.datasets:
            sid = runs["splits"][f"{ds}|{seed}"]["split_id"]
            for sc in args.scenarios:
                d = cl.call("POST", "/api/deletion-requests/", {"split_id": sid, "scenario": sc, "seed": seed})
                checks = d.get("checks") or {}
                bad = {k: v for k, v in checks.items() if v is False or (k == "overlap_ids" and v)}
                if bad:
                    raise RuntimeError(f"{d['deletion_request_id']} 검사 실패: {bad}")
                runs["deletions"][f"{ds}|{seed}|{sc}"] = d["deletion_request_id"]
                log(f"    {d['deletion_request_id']}: Episode {d.get('episode_count')} · Base {d.get('base_count')} "
                    f"· 검사 통과")


def m4_method(cl, runs, args):
    if args.m4_preset == "none" and not args.m4_params:
        return None
    body = {"preset": "baseline" if args.m4_preset == "none" else args.m4_preset,
            "name": f"reproduce:{args.name}"}
    if args.m4_params:
        body["params"] = json.loads(args.m4_params)
    key = json.dumps(body, sort_keys=True)
    if runs.get("m4_method", {}).get("key") == key:
        return runs["m4_method"]["id"]
    m = cl.call("POST", "/api/unlearning-methods/", body)
    runs["m4_method"] = {"key": key, "id": m["unlearning_method_id"], "params": m["params"]}
    log(f"    M4 방법 {m['unlearning_method_id']} ({m['preset']}): {json.dumps(m['params'])}")
    return m["unlearning_method_id"]


def combos(args):
    return [(ds, seed, sc) for seed in args.seeds for ds in args.datasets for sc in args.scenarios]


def stage4_experiments(cl, runs, args, save):
    log("\n[4/7] 모델 학습 및 Unlearning (Base → Early/Late/Reference → M1~M4)")
    mid = m4_method(cl, runs, args)
    for ds, seed, sc in combos(args):
        key = f"{ds}|{seed}|{sc}"
        prev = runs["experiments"].get(key)
        if prev and prev.get("status") == "succeeded" and prev.get("mode") == args.mode \
                and prev.get("m4_method") == mid:
            log(f"    {key}: 이미 끝난 실험 {prev['experiment_id']} 사용")
            continue
        body = {"split_id": runs["splits"][f"{ds}|{seed}"]["split_id"],
                "deletion_request_id": runs["deletions"][key], "run_mode": args.mode,
                "config": {"seed": seed, **({"unlearning_method_id": mid} if mid else {})}}
        e = cl.call("POST", "/api/experiments/", body)
        log(f"    {key}: 실험 {e['experiment_id']} 시작 (Base {e['model_id']})")
        model = cl.call("GET", f"/api/models/{e['model_id']}")
        cl.wait(model["job_id"], f"{key} Base 학습")
        cl.wait(e["job_id"], f"{key} 학습 이력·Unlearning")
        runs["experiments"][key] = {"experiment_id": e["experiment_id"], "model_id": e["model_id"],
                                    "status": "succeeded", "mode": args.mode, "m4_method": mid}
        save()
    if args.ablation and mid:
        for ds, seed, sc in combos(args):
            key = f"{ds}|{seed}|{sc}"
            eid = runs["experiments"][key]["experiment_id"]
            for hist in ("early", "late"):
                akey = f"{key}|{hist}"
                if runs["ablations"].get(akey, {}).get("experiment_id") == eid:
                    continue
                a = cl.call("POST", "/api/ablations/", {"experiment_id": eid, "unlearning_method_id": mid,
                                                        "history": hist})
                cl.wait(a["job_id"], f"{akey} Ablation")
                runs["ablations"][akey] = {"ablation_id": a["ablation_id"], "experiment_id": eid}
                save()
    if args.aegis:
        import aegis

        for seed in args.seeds:
            log(f"    Aegis 2.0 seed {seed}")
            res = aegis.run(seed, log=log)
            runs["aegis"][str(seed)] = {"result": res["files"]["metrics"], "data_checks": res["data_checks"]}
            save()


def stage5_recompute(cl, runs):
    log("\n[5/7] 정량 결과 재계산 (predictions.npz → 지표) · 웹 표시값과 저장 파일 비교")
    sys.path.insert(0, str(BACKEND))
    import recompute

    all_ok = True
    for key, e in runs["experiments"].items():
        eid, seed = e["experiment_id"], int(key.split("|")[1])
        saved = recompute.verify_experiment(eid, seed)
        shown = cl.call("GET", f"/api/experiments/{eid}/metrics")  # 웹 화면이 읽는 응답
        web = recompute.verify_rows(shown["rows"], recompute.EXPERIMENTS_DIR / eid, seed)
        e["recompute"] = {"metrics_json": saved["passed"], "web_api": web["passed"], "rows": saved["checked"],
                          "problems": (saved["problems"] + web["problems"])[:10]}
        all_ok &= saved["passed"] and web["passed"]
        log(f"    {key} {eid}: 저장 파일 {'일치' if saved['passed'] else '불일치'} · "
            f"웹 API {'일치' if web['passed'] else '불일치'} ({saved['checked']}개 행)")
    if not all_ok:
        raise RuntimeError("재계산 값이 저장 값과 다릅니다 (runs.json 의 recompute.problems 참고)")


def stage6_holdout(cl, runs, args, save):
    log("\n[6/7] Holdout 최종 평가 (확정 → 정답 없이 예측 → 정답 대조)")
    opts = {e["experiment_id"]: e for e in cl.call("GET", "/api/holdout/options")["experiments"]}
    for key, e in runs["experiments"].items():
        eid = e["experiment_id"]
        method = args.holdout_method
        if method == "M4" and not opts.get(eid, {}).get("has_m4"):
            method = "M2"
        for hist in args.holdout_histories:
            hkey = f"{key}|{hist}|{method}"
            if runs["holdout"].get(hkey, {}).get("experiment_id") == eid:
                continue  # 같은 조합은 한 번만 평가 (Holdout 으로 고르지 않기, 명세서 19장)
            f = cl.call("POST", "/api/holdout/finalize", {"experiment_id": eid, "history": hist, "method": method})
            cl.wait(f["job_id"], f"{hkey} 모델 확정")
            p = cl.call("POST", "/api/holdout/predict", {"finalization_id": f["finalization_id"]})
            ev = cl.call("POST", "/api/holdout/evaluate", {"finalization_id": f["finalization_id"],
                                                           "predictions_id": p["predictions_id"]})
            runs["holdout"][hkey] = {"experiment_id": eid, "evaluation_id": ev["evaluation_id"],
                                     "finalization_id": f["finalization_id"],
                                     "predictions_sha256": p["sha256"]}
            save()
            fin = ev["result"]["holdout"]["models"]["final"]["combined"]
            log(f"    {hkey}: Holdout Acc {fin['accuracy']} · Macro-F1 {fin['macro_f1']}")


def _row_out(ds, seed, sc, eid, mode, r):
    c = r.get("cost") or {}
    return {"dataset": ds, "scenario": sc, "seed": seed, "experiment_id": eid, "run_mode": mode,
            "history": r["history"], "method": r["method"],
            "forget_acc": r["accuracy"]["forget"], "retain_acc": r["accuracy"]["retain"],
            "test_acc": r["accuracy"]["test"], "gap_forget": r["gap"]["forget"], "gap_retain": r["gap"]["retain"],
            "gap_test": r["gap"]["test"], "gap_reduction_forget": r["gap_reduction"]["forget"],
            "mia_auc": (r.get("mia") or {}).get("auc"), "seconds": c.get("seconds"),
            "gradient_updates": c.get("gradient_updates"),
            "rollback_passed": (r.get("rollback_check") or {}).get("passed")}


def _write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _md_table(rows, cols):
    if not rows:
        return "_(없음)_\n"
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |")
    return "\n".join(out) + "\n"


def stage7_report(cl, runs, out_dir):
    log("\n[7/7] 보고서 표 출력")
    rows = []
    for key, e in runs["experiments"].items():
        ds, seed, sc = key.split("|")
        m = cl.call("GET", f"/api/experiments/{e['experiment_id']}/metrics")
        rows += [_row_out(ds, int(seed), sc, e["experiment_id"], e["mode"], r) for r in m["rows"] if not r.get("run_id")]
    _write_csv(out_dir / "results.csv", rows)

    # 시드 평균 (± 표준편차)
    groups = {}
    for r in rows:
        groups.setdefault((r["dataset"], r["scenario"], r["history"], r["method"]), []).append(r)
    mean_rows = []
    for (ds, sc, hist, method), rs in sorted(groups.items()):
        out = {"dataset": ds, "scenario": sc, "history": hist, "method": method, "n_seeds": len(rs)}
        for k in ("forget_acc", "retain_acc", "test_acc", "gap_forget", "gap_reduction_forget", "mia_auc",
                  "seconds", "gradient_updates"):
            vals = [float(r[k]) for r in rs if r[k] is not None]
            if vals:
                sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
                out[k] = f"{statistics.mean(vals):.4f}" + (f" ± {sd:.4f}" if len(vals) > 1 else "")
        mean_rows.append(out)
    _write_csv(out_dir / "results_mean.csv", mean_rows)

    abl = []
    for akey, a in runs["ablations"].items():
        res = cl.call("GET", f"/api/ablations/{a['ablation_id']}")
        for v in res.get("variants") or []:
            r = v["row"]
            abl.append({"combo": akey, "variant": v["id"], "label": v["label"], "applied_bin": res["applied_bin"],
                        "lr": v["applied"]["lr"], "steps": v["applied"]["steps"],
                        "restore_best": v["applied"]["restore_best"], "gap_forget": r["gap"]["forget"],
                        "d_gap_forget": v["delta"]["gap_forget"], "test_acc": r["accuracy"]["test"],
                        "mia_auc": (r.get("mia") or {}).get("auc"),
                        "gradient_updates": (r.get("cost") or {}).get("gradient_updates"),
                        "conclusion": v["conclusion"]})
    _write_csv(out_dir / "ablation.csv", abl)

    hold = []
    for hkey, h in runs["holdout"].items():
        ev = cl.call("GET", f"/api/holdout/evaluations/{h['evaluation_id']}")["result"]
        fin = ev["holdout"]["models"]["final"]["combined"]
        g = ev["holdout"]["gap"]["combined"]
        hold.append({"combo": hkey, "evaluation_id": h["evaluation_id"], "n": ev["holdout"]["n_samples"],
                     "accuracy": fin["accuracy"], "macro_f1": fin["macro_f1"],
                     "cross_entropy": fin["cross_entropy"], "gap_vs_reference": g["final_vs_reference"],
                     "gap_reduction": g.get("gap_reduction"),
                     "reproduction_check": ev["checks"]["reproduction"]["passed"],
                     "warnings": " / ".join(ev.get("warnings") or [])})
    _write_csv(out_dir / "holdout.csv", hold)

    aeg = []
    for seed in sorted(runs["aegis"]):
        with open(ROOT / runs["aegis"][seed]["result"], newline="", encoding="utf-8") as f:
            aeg += list(csv.DictReader(f))
    _write_csv(out_dir / "aegis.csv", aeg)
    ag = {}
    for r in aeg:
        ag.setdefault((r["history"], r["method"]), []).append(r)
    aeg_mean = []
    for (hist, method), rs in sorted(ag.items()):
        o = {"history": hist, "method": method, "n_seeds": len(rs)}
        for k in ("test_macro_f1", "test_unsafe_recall", "test_safe_fpr", "forget_accuracy", "gap_forget",
                  "gap_reduction_forget", "mia_auc", "gradient_updates"):
            vals = [float(r[k]) for r in rs if r.get(k) not in (None, "")]
            if vals:
                o[k] = f"{statistics.mean(vals):.4f}" + (f" ± {statistics.stdev(vals):.4f}" if len(vals) > 1 else "")
        aeg_mean.append(o)

    main_cols = ["dataset", "scenario", "history", "method", "n_seeds", "forget_acc", "retain_acc", "test_acc",
                 "gap_forget", "gap_reduction_forget", "mia_auc", "seconds", "gradient_updates"]
    md = [f"# 재현 결과 — {runs['name']}\n",
          f"- 실행: {runs.get('started_at')} ~ {time.strftime('%Y-%m-%d %H:%M:%S')}",
          f"- 실행 방식: {', '.join(sorted({e['mode'] for e in runs['experiments'].values()})) or '-'}",
          f"- M4 방법: {json.dumps((runs.get('m4_method') or {}).get('params'))}",
          f"- 지표 재계산: " + ", ".join(f"{k} {'✅' if (e.get('recompute') or {}).get('metrics_json') else '—'}"
                                       for k, e in runs["experiments"].items()),
          "\n## 1. Unlearning 결과 (시드 평균 ± 표준편차, 결합 예측 기준)\n",
          "Gap = Reference(R_early/R_late) 와의 Prediction Gap, Gap 감소 = Gap(M0) − Gap(방법). "
          "MIA AUC 는 0.5 에 가까울수록 삭제가 잘 됨.\n",
          _md_table(mean_rows, main_cols),
          "\n## 2. Ablation (M4 요소 제거)\n", _md_table(abl, ["combo", "variant", "label", "applied_bin", "lr",
                                                             "steps", "restore_best", "gap_forget", "d_gap_forget",
                                                             "test_acc", "mia_auc", "conclusion"]),
          "\n## 3. Holdout 최종 평가 (정답 가림 500장, 결합 예측)\n",
          _md_table(hold, ["combo", "accuracy", "macro_f1", "gap_vs_reference", "gap_reduction",
                           "reproduction_check", "warnings"]),
          "\n## 4. Aegis 2.0 응용 (TF-IDF+SVD128+MLP, Test 400, 시드 평균)\n",
          _md_table(aeg_mean, ["history", "method", "n_seeds", "test_macro_f1", "test_unsafe_recall",
                               "test_safe_fpr", "forget_accuracy", "gap_forget", "gap_reduction_forget",
                               "mia_auc", "gradient_updates"]),
          "\n## 5. 시드별 원자료\n`results.csv`, `aegis.csv` 참고 (실험 ID 포함).\n"]
    (out_dir / "report_tables.md").write_text("\n".join(md), encoding="utf-8")
    log("\n" + "\n".join(md[5:9]))
    log(f"\n저장: {out_dir.relative_to(ROOT)}/ (results.csv, results_mean.csv, ablation.csv, holdout.csv, "
        "aegis.csv, report_tables.md, runs.json)")


# ------------------------------------------------------------------ main
def main(argv=None):
    args = parse_args(argv)
    os.chdir(ROOT)
    out_dir = ROOT / "reports" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_path = out_dir / "runs.json"
    runs = json.loads(runs_path.read_text(encoding="utf-8")) if runs_path.is_file() else {}
    for k in ("splits", "seed_dirs", "deletions", "experiments", "ablations", "holdout", "aegis"):
        runs.setdefault(k, {})
    runs.setdefault("started_at", time.strftime("%Y-%m-%d %H:%M:%S"))
    runs["name"] = args.name
    runs["args"] = vars(args)

    def save():
        runs_path.write_text(json.dumps(runs, ensure_ascii=False, indent=1), encoding="utf-8")

    if 1 in args.stages:
        stage1_download()

    db_path = Path(args.db).resolve() if args.db else DEFAULT_DB
    if args.db:
        os.environ["DATABASE_URL"] = "sqlite:///" + db_path.as_posix()
    check_db_idle(db_path, args.force)
    sys.path.insert(0, str(BACKEND))
    import app as A  # noqa: E402  (Flask 앱, DB, 작업 실행기)

    cl = Client(A)
    with A.app.app_context():
        try:
            if 2 in args.stages or 3 in args.stages or 4 in args.stages:
                stage2_splits(cl, runs, args)
                save()
            if 3 in args.stages or 4 in args.stages:
                stage3_deletions(cl, runs, args)
                save()
            if 4 in args.stages:
                stage4_experiments(cl, runs, args, save)
            if 5 in args.stages:
                stage5_recompute(cl, runs)
                save()
            if 6 in args.stages:
                stage6_holdout(cl, runs, args, save)
            if 7 in args.stages:
                stage7_report(cl, runs, out_dir)
        finally:
            save()
    log("\n완료")
    return 0


if __name__ == "__main__":
    sys.exit(main())
