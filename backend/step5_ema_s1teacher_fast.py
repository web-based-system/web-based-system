"""STEP5_19 (EMA S1 Early + S1 Late 교사) 의 시간 줄이기: 삭제 대상 배치 2 Step 마다, Step 수 줄이기.

  python backend/step5_ema_s1teacher_fast.py → artifacts/step5/ema_s1teacher_fast_results.json,
                                               STEP5_20_EMA_S1교사_시간줄이기.xlsx

결과를 보기 전에 정한 설정
  EMA 방식 S1 Early 4개 실행. teacher = 같은 데이터셋·시드 S1 의 late_step160.pt. 평균 0.98, lr 3e-4, T 4.
  Step {20, 40, 60, 80, 100} × 삭제 대상 배치 {매 Step β 1, 2 Step 마다 β 1, 2 Step 마다 β 2} × {이미지 가중치, 균일} = 30.
  선정: 시드 21 검증. 두 데이터셋 모두 정확도가 EMA용 M4 v2 이상이고, 검증 Gap 이 STEP5_19 선정 설정
        (100 Step, 매 Step, 가중, β 1) 의 1.1 배 이하인 후보 중 갱신 시간(실행마다 5회, 중앙값)이 가장 짧은 것.
  시간: M3 (EMA Ref 순서 200 Step 재학습), 부분 재학습 160 도 같은 반복에서 번갈아 측정.
  확인: 100 Step 매 Step 가중 β 1 은 STEP5_19 선정 결과와 같아야 함.
"""
import json
import sys
from pathlib import Path

import numpy as np
from openpyxl import Workbook

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app as A  # noqa: E402
import step5_ema as E  # noqa: E402
import step5_ga as G  # noqa: E402
import step5_setup  # noqa: E402
import unlearn_m4  # noqa: E402
from step5_ema_kd import kd_config, run_kd  # noqa: E402
from step5_ema_partial import replay  # noqa: E402
from step5_ema_unlearn import Context  # noqa: E402
from step5_ref_floor import train as floor_train  # noqa: E402
from step5_report import DS_NAME, F4, F6, I0, ROOT, S3, Sheet, avg  # noqa: E402
from step5_s2_retain import shuffled_plan  # noqa: E402

history = A.history
RESULTS = G.OUT / "ema_s1teacher_fast_results.json"
OUT_XLSX = ROOT / "STEP5_20_EMA_S1교사_시간줄이기.xlsx"
STEPS = (20, 40, 60, 80, 100)
FREQ = {"매": (1, 1.0), "2a": (2, 1.0), "2b": (2, 2.0)}
FNAME = {"매": "매 스텝 β1", "2a": "2스텝마다 β1", "2b": "2스텝마다 β2"}
WEIGHT = {"가중": "histw", "균일": "base"}
REPEATS, BASELINE = 5, "100|매|가중"


def label(name):
    n, f, w = name.split("|")
    return f"{n}스텝, {FNAME[f]}, {w}"


def main():
    rows, checks = [], []
    times = {}
    m = unlearn_m4.m4_config({})
    prev = {(r["condition"], r["method"]): r
            for r in json.loads((G.OUT / "ema_results.json").read_text())["rows"] if r["history"] == "early"}
    tune = json.loads((G.OUT / "ema_tune_results.json").read_text())
    cur = {r["condition"]: r for r in tune["rows"] if r["history"] == "early" and r["method"] == tune["chosen"]["early"]}
    old = json.loads((G.OUT / "ema_s1teacher_results.json").read_text())
    before = {r["condition"]: r for r in old["rows"] if r["method"] == old["chosen"]}
    assert old["chosen"] == "강|가중|1|4"
    teacher_rows = [r for r in old["rows"] if r["method"] == "teacher"]
    names = [f"{n}|{f}|{w}" for n in STEPS for f in FREQ for w in WEIGHT]
    with A.app.app_context():
        for key, c in step5_setup.load_setup()["conditions"].items():
            if c["scenario"] != "S1":
                continue
            x = Context(c, key, m)
            teacher_file = x.folder / "late_step160.pt"
            m0 = x.ev(history.load_model(x.path("early")))
            ref = x.ev(history.load_model(x.path("r_early")))
            refs = [ref] + [x.ev(floor_train(x.ctx["base_path"],
                                             shuffled_plan("r_early", x.batches,
                                                           np.random.default_rng(x.seed + 100 + k)),
                                             x.store, x.config, x.seed, "ema")) for k in range(E.N_ALT)]
            pool = [(s, ids) for s in ("B_core", "B_fill") for ids in x.batches[s]]
            order = np.random.default_rng(x.seed + 500).permutation(len(pool))

            def kd_run(name):
                n, f, w = name.split("|")
                every, beta = FREQ[f]
                kd = {**kd_config(WEIGHT[w], beta, 4.0), "every": every}
                return run_kd(x, "early", kd, 0.98, 3e-4, int(n), teacher_file=teacher_file, setting_name="late")

            def m3():
                model, sec = replay(x, history.plan("r_early", x.batches))
                return model, {"seconds": sec, "updates": 200, "batch_passes": 200}

            def partial():
                model, sec = replay(x, [pool[i] for i in order[:160]])
                return model, {"seconds": sec, "updates": 160, "batch_passes": 160}

            runs = {**{name: (lambda name=name: kd_run(name)) for name in names}, "M3": m3, "partial": partial}
            kd_run(BASELINE), m3()  # 준비 실행
            keys = list(runs)
            measured = {k: [] for k in keys}
            for rep in range(REPEATS):
                for k in keys[rep:] + keys[:rep]:  # 시작 위치를 바꿔 가며 번갈아 실행
                    model, cost = runs[k]()
                    measured[k].append(cost["seconds"])
                    if rep:
                        continue
                    p = x.ev(model)
                    if k in ("M3", "partial"):
                        continue
                    row = G.metrics(x.ctx, p, ref, m0, "del", x.val_labels, ref["val"])
                    row.update({"condition": key, "dataset_id": c["dataset_id"], "seed": c["seed"], "method": k,
                                "updates": cost["updates"], "batch_passes": cost["batch_passes"],
                                "gap9": float(np.mean([history.mean_gap(p["forget"], r["forget"]) for r in refs])),
                                "test_gap": history.mean_gap(p["test"], ref["test"])})
                    rows.append(row)
                    if k == BASELINE:
                        checks.append(abs(row["cnn"]["gap"]["forget"] - before[key]["cnn"]["gap"]["forget"]))
            for k in keys:
                times.setdefault(k, {})[key] = measured[k]
            for r in rows:
                if r["condition"] == key:
                    r["seconds"] = float(np.median(measured[r["method"]]))
            print(key, "완료", flush=True)

    def score(rs):
        return {"val_gap": avg(rs, lambda r: r["cnn"]["val_gap"]),
                "acc_ds": {d: avg([r for r in rs if r["dataset_id"] == d], lambda r: r["cnn"]["val_acc"])
                           for d in step5_setup.DATASETS}}

    seconds = {k: float(np.mean([np.median(v) for v in per.values()])) for k, per in times.items()}
    base = score([r for k, r in cur.items() if k.endswith("S1") and r["seed"] == 21])
    limit = 1.1 * score([r for r in rows if r["method"] == BASELINE and r["seed"] == 21])["val_gap"]
    ranking = []
    for name in names:
        mine = [r for r in rows if r["method"] == name]
        s = score([r for r in mine if r["seed"] == 21])
        diff = {d: (s["acc_ds"][d] - base["acc_ds"][d]) * 100 for d in step5_setup.DATASETS}
        acc_ok = all(v >= -1e-9 for v in diff.values())
        ranking.append({"method": name, "acc_ok": acc_ok, "gap_ok": s["val_gap"] <= limit, "diff": diff,
                        "val_gap": s["val_gap"], "val_gap42": score([r for r in mine if r["seed"] == 42])["val_gap"],
                        "forget": avg(mine, lambda r: r["cnn"]["gap"]["forget"]), "seconds": seconds[name]})
    ok = [r for r in ranking if r["acc_ok"] and r["gap_ok"]]
    chosen = min(ok, key=lambda r: r["seconds"])["method"] if ok else None
    check = max(checks)
    RESULTS.write_text(json.dumps({"rows": rows, "ranking": ranking, "chosen": chosen, "limit": limit,
                                   "times": times, "check": check}, ensure_ascii=False,
                                  default=lambda o: o.item() if hasattr(o, "item") else str(o)))

    keys = {r["condition"] for r in rows}
    mine = lambda name: [r for r in rows if r["method"] == name]
    other = lambda mt: [prev[k, mt] for k in keys]
    wb = Workbook()
    wb.remove(wb.active)
    header = ["방법", "Forget Gap", "Ref 9개 평균 Gap", "Test 정확도", "삭제 대상 정확도", "MIA AUC", "시드21 Gap",
              "시드42 Gap", "갱신", "처리 배치", "초 (중앙값)"]

    def line(name, rs, sec=None, upd=None, passes=None):
        part = lambda s: avg([r for r in rs if r["seed"] == s], lambda r: r["cnn"]["gap"]["forget"])
        return [name, avg(rs, lambda r: r["cnn"]["gap"]["forget"]), avg(rs, lambda r: r.get("gap9")),
                avg(rs, lambda r: r["cnn"]["acc"]["test"]), avg(rs, lambda r: r["cnn"]["acc"]["forget"]),
                avg(rs, lambda r: r["cnn"]["mia_auc"]), part(21), part(42),
                upd if upd is not None else avg(rs, lambda r: r.get("updates")),
                passes if passes is not None else avg(rs, lambda r: r.get("batch_passes")),
                sec if sec is not None else avg(rs, lambda r: r.get("seconds"))]

    partial_rows = [r for r in json.loads((G.OUT / "ema_partial_results.json").read_text())["rows"]
                    if r["n"] == 160 and r["condition"] in keys]
    fmts = [None] + [F4] * 7 + ["0.0", "0.0", S3]
    s = Sheet(wb, "핵심 비교", "S1 Late 교사 증류의 시간 줄이기", "핵심 비교", [46] + [13] * 10)
    s.note("선정: " + (label(chosen) if chosen else "조건을 만족하는 후보 없음"))
    s.note("시간은 실행마다 5회 측정한 중앙값의 4개 실행 평균. 교사를 만드는 160 Step 비용은 넣지 않았습니다.")
    s.r += 1
    table = [line("M0 삭제 전", other("M0"), sec=0.0, upd=0, passes=0),
             line("STEP5_19 선정: " + label(BASELINE), mine(BASELINE))]
    if chosen and chosen != BASELINE:
        table.append(line("이번 선정: " + label(chosen), mine(chosen)))
    table += [line("교사 그대로", teacher_rows, sec=0.0, upd=0, passes=0),
              line("부분 재학습 160 (정확도: 순서 3개 평균)", partial_rows, sec=seconds["partial"], passes=160),
              line("M3", other("M3"), sec=seconds["M3"], passes=200)]
    s.section("S1 Early 4개 평균", 11)
    s.table(header, table, fmts)
    s.section("전체 30개 설정", 11)
    s.table(header, [line(label(n), mine(n)) for n in names], fmts)
    s = Sheet(wb, "선정", "시드 21 선정", "선정", [40, 10, 10, 14, 14, 14, 14, 14, 12])
    s.note(f"검증 Gap 상한 {limit:.6f}")
    s.table(["후보", "정확도", "Gap 상한", "21 검증 Gap", "CIFAR 차이 %p", "SVHN 차이 %p", "42 검증 Gap",
             "Forget Gap", "초"],
            [[label(r["method"]), "통과" if r["acc_ok"] else "미달", "통과" if r["gap_ok"] else "초과", r["val_gap"],
              r["diff"]["cifar10"], r["diff"]["svhn"], r["val_gap42"], r["forget"], r["seconds"]]
             for r in sorted(ranking, key=lambda r: (not (r["acc_ok"] and r["gap_ok"]), r["seconds"]))],
            [None, None, None, F6, "0.00", "0.00", F6, F6, S3])
    s = Sheet(wb, "조건별", "4개 실행", "조건별", [10, 8, 40, 14, 14, 14, 12])
    s.note(f"확인: STEP5_19 선정 결과와의 Gap 최대 차이 {check:.2e}")
    s.table(["데이터셋", "시드", "방법", "Forget Gap", "Test 정확도", "MIA AUC", "초"],
            [[DS_NAME[r["dataset_id"]], r["seed"], label(r["method"]), r["cnn"]["gap"]["forget"],
              r["cnn"]["acc"]["test"], r["cnn"]["mia_auc"], r["seconds"]] for r in rows],
            [None, I0, None, F6, F6, F6, S3])
    wb.save(OUT_XLSX)

    print("check", check, "limit", limit, "chosen", chosen)
    for row in wb["핵심 비교"].iter_rows():
        v = [f"{c.value:.4f}" if isinstance(c.value, float) else str(c.value) for c in row if c.value is not None]
        if v:
            print(" | ".join(v)[:200])
    for r in sorted(ranking, key=lambda r: (not (r["acc_ok"] and r["gap_ok"]), r["seconds"]))[:8]:
        print(label(r["method"]), r["acc_ok"], r["gap_ok"], round(r["val_gap"], 4), round(r["val_gap42"], 4),
              round(r["forget"], 4), round(r["seconds"], 3), {k: round(v, 2) for k, v in r["diff"].items()})


if __name__ == "__main__":
    main()
