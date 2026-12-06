"""EMA 방식 S1 Early 에 S1 Late 의 저장 Checkpoint(EMA Step 160)를 teacher 로 쓰는 증류.

  python backend/step5_ema_s1teacher.py → artifacts/step5/ema_s1teacher_results.json, STEP5_19_EMA_S1Early_S1Late교사.xlsx

결과를 보기 전에 정한 설정
  대상: EMA 방식 S1 Early 4개 실행. teacher = 같은 데이터셋·시드 S1 의 late_step160.pt (새로 학습하지 않음).
  재학습(평균 0.98, 삭제 전 EMA 에서 시작): 약 lr 2.5e-5/50 (검증 손실 점검), 중 lr 1e-4/100, 강 lr 3e-4/100.
  증류: β {0.1, 0.3, 1, 3} × T {1, 4} × {균일, 이미지 가중치(delta_rec α 0.5)} = 설정당 16, 총 48. β = 0 은 대조.
  선정: 시드 21 검증 채점용 1,000장. 두 데이터셋 모두 검증 정확도가 EMA용 M4 v2 이상이며 검증 Gap 최소.
        없으면 EMA용 M4 v2 유지. 시드 42 는 확인만.
  확인: β = 0 약 설정은 STEP5_15 의 Early 재학습 EMA 와 같아야 함. teacher 는 삭제 대상을 학습하지 않아야 함.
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
from step5_ema_unlearn import Context  # noqa: E402
from step5_ref_floor import train as floor_train  # noqa: E402
from step5_report import DS_NAME, F4, F6, I0, ROOT, S3, Sheet, avg  # noqa: E402
from step5_s2_retain import shuffled_plan  # noqa: E402

history = A.history
RESULTS = G.OUT / "ema_s1teacher_results.json"
OUT_XLSX = ROOT / "STEP5_19_EMA_S1Early_S1Late교사.xlsx"
SETS = {"약": (2.5e-5, 50, "early"), "중": (1e-4, 100, "late"), "강": (3e-4, 100, "late")}
BETAS, TEMPS, WEIGHT = (0.1, 0.3, 1.0, 3.0), (1.0, 4.0), {"균일": "base", "가중": "histw"}
DECAY = 0.98


def label(name):
    st, w, b, t = name.split("|")
    lr, n, _ = SETS[st]
    if b == "0":
        return f"{st}(lr {lr:g}, {n}스텝), 증류 없음"
    return f"{st}(lr {lr:g}, {n}스텝), {w} β {b}, T {t}"


def load_json(name):
    return json.loads((G.OUT / name).read_text())["rows"]


def main():
    rows, checks = [], {"plain": []}
    m = unlearn_m4.m4_config({})
    prev = {(r["condition"], r["method"]): r for r in load_json("ema_results.json") if r["history"] == "early"}
    tune = json.loads((G.OUT / "ema_tune_results.json").read_text())
    cur = {r["condition"]: r for r in tune["rows"] if r["history"] == "early" and r["method"] == tune["chosen"]["early"]}
    unl = json.loads((G.OUT / "ema_unlearn_results.json").read_text())
    plain = {r["condition"]: r for r in unl["rows"] if r["history"] == "early" and r["method"] == unl["chosen"]["early"]}
    kdj = json.loads((G.OUT / "ema_kd_results.json").read_text())
    basekd = {r["condition"]: r for r in kdj["rows"] if r["history"] == "early" and r["method"] == kdj["chosen"]["early"]}
    partial = [r for r in load_json("ema_partial_results.json") if r["n"] == 160]
    with A.app.app_context():
        for key, c in step5_setup.load_setup()["conditions"].items():
            if c["scenario"] != "S1":
                continue
            x = Context(c, key, m)
            teacher_file = x.folder / "late_step160.pt"
            used = {str(i) for _, ids in history.plan("late", x.batches)[:160] for i in ids}
            assert not used & {str(i) for i in x.ctx["episode_ids"]}
            m0 = x.ev(history.load_model(x.path("early")))
            ref = x.ev(history.load_model(x.path("r_early")))
            refs = [ref] + [x.ev(floor_train(x.ctx["base_path"],
                                             shuffled_plan("r_early", x.batches,
                                                           np.random.default_rng(x.seed + 100 + k)),
                                             x.store, x.config, x.seed, "ema")) for k in range(E.N_ALT)]

            def add(name, probs, cost):
                row = G.metrics(x.ctx, probs, ref, m0, "del", x.val_labels, ref["val"])
                row.update({"condition": key, "dataset_id": c["dataset_id"], "seed": c["seed"], "method": name, **cost,
                            "gap9": float(np.mean([history.mean_gap(probs["forget"], r["forget"]) for r in refs])),
                            "test_gap": history.mean_gap(probs["test"], ref["test"])})
                rows.append(row)

            add("teacher", x.ev(history.load_model(teacher_file)), {"updates": 0, "batch_passes": 0, "seconds": 0.0})
            for st, (lr, n, setting) in SETS.items():
                grid = [("균일", 0.0, 1.0)] + [(w, b, t) for w in WEIGHT for b in BETAS for t in TEMPS]
                for w, beta, temp in grid:
                    model, cost = run_kd(x, "early", kd_config(WEIGHT[w], beta, temp), DECAY, lr, n,
                                         teacher_file=teacher_file, setting_name=setting)
                    p = x.ev(model)
                    add(f"{st}|{w}|{beta:g}|{temp:g}", p, cost)
                    if st == "약" and beta == 0:
                        checks["plain"].append(abs(history.mean_gap(p["forget"], ref["forget"])
                                                   - plain[key]["cnn"]["gap"]["forget"]))
            print(key, "완료", flush=True)

    def score(rs):
        return {"val_gap": avg(rs, lambda r: r["cnn"]["val_gap"]), "val_acc": avg(rs, lambda r: r["cnn"]["val_acc"]),
                "acc_ds": {d: avg([r for r in rs if r["dataset_id"] == d], lambda r: r["cnn"]["val_acc"])
                           for d in step5_setup.DATASETS}}

    s1 = [r for k, r in cur.items() if k.endswith("S1")]
    base = score([r for r in s1 if r["seed"] == 21])
    ranking = []
    for name in dict.fromkeys(r["method"] for r in rows if r["method"] != "teacher"):
        if name.split("|")[2] == "0":
            continue
        mine = [r for r in rows if r["method"] == name]
        s = score([r for r in mine if r["seed"] == 21])
        diff = {d: (s["acc_ds"][d] - base["acc_ds"][d]) * 100 for d in step5_setup.DATASETS}
        ranking.append({"method": name, "passed": all(v >= -1e-9 for v in diff.values()), "diff": diff, **s,
                        "seed42": score([r for r in mine if r["seed"] == 42]),
                        "forget_all": avg(mine, lambda r: r["cnn"]["gap"]["forget"]),
                        "base_val_gap": base["val_gap"]})
    ranking.sort(key=lambda r: (not r["passed"], r["val_gap"], -r["val_acc"]))
    chosen = ranking[0]["method"]
    passed = ranking[0]["passed"] and ranking[0]["val_gap"] < base["val_gap"]
    check = max(checks["plain"])
    RESULTS.write_text(json.dumps({"rows": rows, "ranking": ranking, "chosen": chosen, "passed": passed,
                                   "check": check}, ensure_ascii=False,
                                  default=lambda o: o.item() if hasattr(o, "item") else str(o)))

    keys = {r["condition"] for r in rows}
    mine = lambda name: [r for r in rows if r["method"] == name]
    other = lambda mt: [prev[k, mt] for k in keys]
    wb = Workbook()
    wb.remove(wb.active)
    header = ["방법", "Forget Gap", "Ref 9개 평균 Gap", "Test Gap", "Test 정확도", "삭제 대상 정확도", "MIA AUC",
              "시드21 Gap", "시드42 Gap", "갱신", "평균 초"]

    def line(name, rs):
        part = lambda s: avg([r for r in rs if r["seed"] == s], lambda r: r["cnn"]["gap"]["forget"])
        return [name, avg(rs, lambda r: r["cnn"]["gap"]["forget"]), avg(rs, lambda r: r.get("gap9")),
                avg(rs, lambda r: r.get("test_gap", r["cnn"]["gap"]["test"])), avg(rs, lambda r: r["cnn"]["acc"]["test"]),
                avg(rs, lambda r: r["cnn"]["acc"]["forget"]), avg(rs, lambda r: r["cnn"]["mia_auc"]), part(21), part(42),
                avg(rs, lambda r: r.get("updates")), avg(rs, lambda r: r.get("seconds"))]

    s = Sheet(wb, "핵심 비교", "EMA S1 Early + S1 Late 교사", "핵심 비교", [58] + [13] * 10)
    s.note(("규칙상 선정: " if passed else "규칙을 만족하는 후보 없음 (EMA용 M4 v2 유지). 참고 후보: ") + label(chosen))
    s.note("teacher 는 이미 저장된 S1 Late EMA Step 160. 만드는 비용(160 스텝)은 초에 넣지 않았습니다. 초는 한 번 측정.")
    s.r += 1
    table = [line("M0 삭제 전", other("M0")), line("M2", other("M2")),
             line("EMA용 M4 v2", [cur[k] for k in keys]), line("EMA 재학습 + Base 교사 (STEP5_16)", [basekd[k] for k in keys]),
             line("교사 그대로 (S1 Late Step 160)", mine("teacher")),
             line("S1 Late 교사: " + label(chosen) + (" (선정)" if passed else " (참고)"), mine(chosen))]
    table += [line("대조: " + label(f"{st}|균일|0|1"), mine(f"{st}|균일|0|1")) for st in SETS]
    for st in SETS:
        best = min((r for r in ranking if r["method"].startswith(st + "|")), key=lambda r: r["forget_all"])
        table.append(line(f"사후 최저 Gap: {label(best['method'])}" + ("" if best["passed"] else " [정확도 미달]"),
                          mine(best["method"])))
    table += [line("부분 재학습 160 (순서 3개 평균)", [r for r in partial if r["condition"] in keys]),
              line("M3", other("M3"))]
    s.section(f"S1 Early 4개 평균    하한 {avg(other('M0'), lambda r: r['floor']):.4f}", 11)
    s.table(header, table, [None] + [F4] * 8 + ["0.0", S3])
    s = Sheet(wb, "선정", "시드 21 선정", "선정", [48, 8, 14, 15, 14, 14, 14, 18])
    s.table(["후보", "정확도", "21 검증 Gap", "21 검증 정확도", "CIFAR 차이 %p", "SVHN 차이 %p", "42 검증 Gap",
             "Forget Gap (4개 평균)"],
            [[label(r["method"]), "통과" if r["passed"] else "미달", r["val_gap"], r["val_acc"], r["diff"]["cifar10"],
              r["diff"]["svhn"], r["seed42"]["val_gap"], r["forget_all"]] for r in ranking],
            [None, None, F6, F6, "0.00", "0.00", F6, F6])
    s = Sheet(wb, "조건별", "4개 실행", "조건별", [10, 8, 48, 14, 14, 14, 14])
    s.note(f"확인: 증류 없는 약 설정과 STEP5_15 Early 의 Gap 최대 차이 {check:.2e}")
    s.table(["데이터셋", "시드", "방법", "Forget Gap", "Test 정확도", "MIA AUC", "검증 Gap"],
            [[DS_NAME[r["dataset_id"]], r["seed"], "teacher" if r["method"] == "teacher" else label(r["method"]),
              r["cnn"]["gap"]["forget"], r["cnn"]["acc"]["test"], r["cnn"]["mia_auc"], r["cnn"]["val_gap"]]
             for r in rows], [None, I0, None, F6, F6, F6, F6])
    wb.save(OUT_XLSX)

    print("check", check, "passed", passed, sum(r["passed"] for r in ranking), "/", len(ranking),
          "base val gap", base["val_gap"], "base acc", base["acc_ds"])
    for row in wb["핵심 비교"].iter_rows():
        v = [f"{c.value:.4f}" if isinstance(c.value, float) else str(c.value) for c in row if c.value is not None]
        if v:
            print(" | ".join(v)[:250])
    for r in ranking[:5]:
        print(label(r["method"]), r["passed"], round(r["val_gap"], 4), "42", round(r["seed42"]["val_gap"], 4),
              "forget", round(r["forget_all"], 4), {k: round(v, 2) for k, v in r["diff"].items()})


if __name__ == "__main__":
    main()
