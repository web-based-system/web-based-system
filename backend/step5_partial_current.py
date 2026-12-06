"""기존 학습 방식(EMA 없음) Early: Base 로 되돌린 뒤 유지 데이터로 부분 재학습.

  python backend/step5_partial_current.py → artifacts/step5/partial_current_results.json, STEP5_18_기존방식_Early_부분재학습.xlsx

결과를 보기 전에 정한 설정
  Early 8개 실행. Base 에서 시작, B_core + B_fill 200배치를 Ref 와 다른 순서(seed+500+k, k=0,1,2)로 섞어 앞의 N개를 학습.
  lr = 원 학습과 같음(3e-4), 마지막 가중치. N = 20, 40, 50, 80, 120, 160, 200. 결과는 순서 3개의 평균.
  선정: 시드 21 검증 채점용 1,000장. N < 200 중 두 데이터셋 모두 검증 정확도가 기존 M4 v2 이상이며 검증 Gap 최소.
        없으면 선정 없음. 시드 42 는 확인만.
  유용 기준: 선정 N 의 Forget Gap 이 S1, S2 모두에서 삭제 전, M2, 기존 M4 v2 보다 작음.
  확인: R_early 순서 200 Step 은 저장된 Ref 와 같아야 함.
"""
import copy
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
from step5_ema_unlearn import Context  # noqa: E402
from step5_report import DS_NAME, F4, F6, I0, ROOT, S3, Sheet, avg  # noqa: E402
from step5_s2_retain import train_ref  # noqa: E402

history = A.history
RESULTS = G.OUT / "partial_current_results.json"
OUT_XLSX = ROOT / "STEP5_18_기존방식_Early_부분재학습.xlsx"
STEPS, ORDERS = (20, 40, 50, 80, 120, 160, 200), 3


def replay(x, steps):
    E.sync()
    started = E.time.perf_counter()
    model, opt = history.start_from_base(x.ctx["base_path"], x.config["lr"], x.seed)
    history.train_steps(model, opt, steps, x.store)
    E.sync()
    return model, E.time.perf_counter() - started


class Current(Context):
    """저장된 기존 방식 Checkpoint 를 쓰는 조건."""

    def __init__(self, c, key, m):
        super().__init__(c, key, m)
        self.folder = A.experiment_dir(c["experiment_id"]) / "checkpoints"

    def path(self, name, raw=False):
        return self.folder / f"{name}_step{G.FINAL:03d}.pt"


def load_previous():
    prev = {(r["condition"], r["history"], r["method"]): r
            for r in json.loads((G.OUT / "hwkd_results.json").read_text())["rows"]
            if r["method"] in ("M0", "M2", "M3", "M4 v2")}
    floor = {(r["condition"], r["history"]): r["forget"]["floor"]
             for r in json.loads((G.OUT / "ref_floor_results.json").read_text())["rows"] if r["variant"] == "current"}
    for (key, h, _), r in prev.items():
        r["floor"] = floor[key, h]
    cur = {key: r for (key, h, mt), r in prev.items() if h == "early" and mt == "M4 v2"}
    return prev, cur


def main():
    rows, checks, baseline_gap9 = [], [], []
    m = unlearn_m4.m4_config({})
    prev, cur = load_previous()
    with A.app.app_context():
        for key, c in step5_setup.load_setup()["conditions"].items():
            x = Current(c, key, m)
            m0 = x.ev(history.load_model(x.path("early")))
            ref = x.ev(history.load_model(x.path("r_early")))
            same = x.ev(replay(x, history.plan("r_early", x.batches))[0])
            checks.append(max(float(np.abs(same[s] - ref[s]).max()) for s in ref))
            refs = [ref] + [x.ev(train_ref(x.ctx["base_path"], "r_early", x.batches, x.store, x.config, x.seed,
                                           np.random.default_rng(x.seed + 100 + k))) for k in range(E.N_ALT)]

            def add(n, k, probs, seconds):
                row = G.metrics(x.ctx, probs, ref, m0, "del", x.val_labels, ref["val"])
                row.update({"condition": key, "dataset_id": c["dataset_id"], "seed": c["seed"],
                            "scenario": c["scenario"], "n": n, "order": k, "updates": n, "seconds": seconds,
                            "gap9": float(np.mean([history.mean_gap(probs["forget"], r["forget"]) for r in refs])),
                            "test_gap": history.mean_gap(probs["test"], ref["test"])})
                rows.append(row)

            start = x.path("early")
            baselines = {"M0": history.load_model(start),
                         "M2": A.improve.fine_tune(start, x.batches, x.store, x.config, x.seed, x.ctx["validation"])[0],
                         "M4 v2": unlearn_m4.run(start, "early", x.batches, x.store, x.ctx["episode_ids"],
                                                 x.ctx["validation"], x.config, x.seed,
                                                 teacher_path=x.ctx["base_path"])[0],
                         "M3": replay(x, history.plan("r_early", x.batches))[0]}
            for name, model in baselines.items():
                p, old = x.ev(model), prev[key, "early", name]
                assert abs(history.mean_gap(p["forget"], ref["forget"]) - old["cnn"]["gap"]["forget"]) < 1e-9
                old["gap9"] = float(np.mean([history.mean_gap(p["forget"], r["forget"]) for r in refs]))
                baseline_gap9.append({"condition": key, "method": name, "gap9": old["gap9"]})
            add(0, 0, x.ev(history.load_model(x.ctx["base_path"])), 0.0)
            pool = [(s, ids) for s in ("B_core", "B_fill") for ids in x.batches[s]]
            assert not {str(i) for _, ids in pool for i in ids} & {str(i) for i in x.ctx["episode_ids"]}
            for k in range(ORDERS):
                order = np.random.default_rng(x.seed + 500 + k).permutation(len(pool))
                for n in STEPS:
                    model, seconds = replay(x, [pool[i] for i in order[:n]])
                    add(n, k, x.ev(model), seconds)
            print(key, "완료", flush=True)

    def score(rs):
        return {"val_gap": avg(rs, lambda r: r["cnn"]["val_gap"]), "val_acc": avg(rs, lambda r: r["cnn"]["val_acc"]),
                "acc_ds": {d: avg([r for r in rs if r["dataset_id"] == d], lambda r: r["cnn"]["val_acc"])
                           for d in step5_setup.DATASETS}}

    base = score([r for r in cur.values() if r["seed"] == 21])
    ranking = []
    for n in STEPS[:-1] + (200,):
        s = score([r for r in rows if r["n"] == n and r["seed"] == 21])
        diff = {d: (s["acc_ds"][d] - base["acc_ds"][d]) * 100 for d in step5_setup.DATASETS}
        ranking.append({"n": n, "passed": all(v >= -1e-9 for v in diff.values()), "diff": diff, **s,
                        "base_val_gap": base["val_gap"],
                        "seed42": score([r for r in rows if r["n"] == n and r["seed"] == 42])})
    ok = [r for r in ranking if r["passed"] and r["n"] < 200]
    chosen = min(ok, key=lambda r: r["val_gap"])["n"] if ok else None
    RESULTS.write_text(json.dumps({"rows": rows, "baseline_gap9": baseline_gap9, "ranking": ranking, "chosen": chosen, "check": max(checks)},
                                  ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    report(rows, prev, cur, ranking, chosen, max(checks))


def report(rows, prev, cur, ranking, chosen, check):
    wb = Workbook()
    wb.remove(wb.active)
    pick = lambda rs, sc=None, d=None: [r for r in rs if sc in (None, r["scenario"]) and d in (None, r["dataset_id"])]
    header = ["방법", "Forget Gap", "Ref 9개 평균 Gap", "Test Gap", "Test 정확도", "삭제 대상 정확도", "Retain 정확도",
              "MIA AUC", "시드21 Gap", "시드42 Gap", "갱신", "평균 초"]
    fmts = [None] + [F4] * 9 + ["0.0", S3]

    def line(name, rs):
        part = lambda s: avg([r for r in rs if r["seed"] == s], lambda r: r["cnn"]["gap"]["forget"])
        return [name, avg(rs, lambda r: r["cnn"]["gap"]["forget"]), avg(rs, lambda r: r.get("gap9")),
                avg(rs, lambda r: r.get("test_gap", r["cnn"]["gap"]["test"])), avg(rs, lambda r: r["cnn"]["acc"]["test"]),
                avg(rs, lambda r: r["cnn"]["acc"]["forget"]), avg(rs, lambda r: r["cnn"]["acc"]["retain"]),
                avg(rs, lambda r: r["cnn"]["mia_auc"]), part(21), part(42), avg(rs, lambda r: r["updates"]),
                avg(rs, lambda r: r["seconds"])]

    s = Sheet(wb, "핵심 비교", "기존 학습 방식 Early: 부분 재학습", "핵심 비교", [30] + [13] * 11)
    s.note("선정: " + (f"{chosen} Step" if chosen else "200 Step 미만에서 정확도 기준을 통과한 것이 없음"))
    s.note("부분 재학습은 Ref와 다른 배치 순서 3가지의 평균입니다. M3는 Ref와 같은 순서라 Gap 0입니다. 초는 한 번 측정한 값입니다.")
    s.r += 1
    for title, sc, d in (("① Early 전체 8개", None, None), ("② S1", "S1", None), ("③ S2", "S2", None),
                         ("④ CIFAR-10", None, "cifar10"), ("⑤ SVHN", None, "svhn")):
        keys = {r["condition"] for r in pick(rows, sc, d)}
        other = lambda name: [r for (k, h, mt), r in prev.items() if h == "early" and mt == name and k in keys]
        floor = avg(other("M0"), lambda r: r["floor"])
        table = [line("M0 삭제 전", other("M0")), line("M2", other("M2")),
                 line("기존 M4 v2", [r for r in cur.values() if r["condition"] in keys]),
                 line("Base (재학습 0)", pick([r for r in rows if r["n"] == 0], sc, d))]
        table += [line(f"부분 재학습 {n} Step" + (" (선정)" if n == chosen else ""),
                       pick([r for r in rows if r["n"] == n], sc, d)) for n in STEPS]
        table.append(line("M3 (Ref 순서 200 Step)", other("M3")))
        s.section(f"{title}    하한 {floor:.4f}", 12)
        s.table(header, table, fmts)
    s = Sheet(wb, "선정", "시드 21 선정", "선정", [12, 8, 14, 15, 14, 14, 14, 14])
    s.table(["Step", "정확도", "21 검증 Gap", "21 검증 정확도", "CIFAR 차이 %p", "SVHN 차이 %p", "42 검증 Gap",
             "42 검증 정확도"],
            [[r["n"], "통과" if r["passed"] else "미달", r["val_gap"], r["val_acc"], r["diff"]["cifar10"],
              r["diff"]["svhn"], r["seed42"]["val_gap"], r["seed42"]["val_acc"]] for r in ranking],
            [I0, None, F6, F6, "0.00", "0.00", F6, F6])
    s = Sheet(wb, "조건별", "8개 실행 × 순서", "조건별", [10, 8, 8, 8, 8] + [14] * 5)
    s.note(f"R_early 순서 200 Step 과 저장된 Ref 의 최대 확률 차이: {check:.2e}")
    s.table(["데이터셋", "시드", "요청", "Step", "순서", "Forget Gap", "Test 정확도", "삭제 대상 정확도", "MIA AUC", "초"],
            [[DS_NAME[r["dataset_id"]], r["seed"], r["scenario"], r["n"], r["order"], r["cnn"]["gap"]["forget"],
              r["cnn"]["acc"]["test"], r["cnn"]["acc"]["forget"], r["cnn"]["mia_auc"], r["seconds"]] for r in rows],
            [None, I0, None, I0, I0, F6, F6, F6, F6, S3])
    wb.save(OUT_XLSX)

    print("check", check, "chosen", chosen)
    for row in wb["핵심 비교"].iter_rows():
        vals = [f"{c.value:.4f}" if isinstance(c.value, float) else str(c.value) for c in row if c.value is not None]
        if vals:
            print(" | ".join(vals)[:230])
    for r in ranking:
        print(r["n"], r["passed"], round(r["val_gap"], 4), "base", round(r["base_val_gap"], 4),
              {k: round(v, 2) for k, v in r["diff"].items()})


if __name__ == "__main__":
    main()
