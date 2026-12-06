"""EMA 학습 방식에 맞춰 M4 v2 의 학습률·Step 다시 고르기.

  python backend/step5_ema_tune.py → artifacts/step5/ema_tune_results.json, STEP5_14_EMA_M4v2_설정재선정.xlsx
  (step5_ema.py 가 만든 EMA Checkpoint 를 씁니다)

결과를 보기 전에 정한 설정
  후보: early / late 각각 lr 7개 × 최대 Step 3개 = 21개. 나머지 구조는 M4 v2 그대로
        (early: 10 Step 마다 검증 손실 점검, 최저 손실 가중치 / late: 마지막 가중치). 시작 = EMA Original.
  선정: early / late 따로, 시드 21 의 4개 실행, 검증 채점용 1,000장. 두 데이터셋 모두 평균 검증 정확도가
        현재 설정 이상인 후보 중 EMA Ref 와의 검증 Gap 최소. 시드 42 는 확인만.
  확인: 현재 설정의 결과는 STEP5_13 의 M4 v2 와 같아야 함.
"""
import json
import sys
from pathlib import Path

import numpy as np
from openpyxl import Workbook

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app as A  # noqa: E402
import step5_ga as G  # noqa: E402
import step5_setup  # noqa: E402
import unlearn_m4  # noqa: E402
from step5_ema import CKPT, N_ALT  # noqa: E402
from step5_ref_floor import train as floor_train  # noqa: E402
from step5_report import DS_NAME, F4, F6, HIST_NAME, I0, ROOT, S3, Sheet, avg  # noqa: E402
from step5_s2_retain import shuffled_plan  # noqa: E402

history, cnn = A.history, A.cnn
RESULTS = G.OUT / "ema_tune_results.json"
OUT_XLSX = ROOT / "STEP5_14_EMA_M4v2_설정재선정.xlsx"
LRS = (5e-6, 1e-5, 2.5e-5, 5e-5, 1e-4, 2e-4, 3e-4)
STEPS = (20, 50, 100)
CURRENT = {h: (unlearn_m4.DEFAULT_M4[h]["lr"], unlearn_m4.DEFAULT_M4[h]["max_steps"]) for h in ("early", "late")}


def key_of(lr, n):
    return f"{lr:g}|{n}"


def main():
    rows, checks = [], []
    prev = {(r["condition"], r["history"], r["method"]): r
            for r in json.loads((G.OUT / "ema_results.json").read_text())["rows"]}
    with A.app.app_context():
        for key, c in step5_setup.load_setup()["conditions"].items():
            e = A.db.session.get(A.Experiment, c["experiment_id"])
            v = A.experiment_context_values(e)
            config, out = v["config"], A.experiment_dir(e.experiment_id)
            folder = CKPT / key
            ctx = A.build_context(v)
            batches = dict(np.load(out / "batches.npz"))
            store, seed = ctx["store"], config["seed"]
            val_ids, val_labels_all, val_imgs_all = ctx["validation"]
            _, score = unlearn_m4.split_validation(val_ids, val_labels_all, seed)
            val_imgs, val_labels = val_imgs_all[score], np.asarray(val_labels_all)[score]
            ev = lambda model: G.cnn_eval_probs(model, ctx, val_imgs)
            for h in ("early", "late"):
                ref_name = history.REFERENCE_OF[h]
                orig_path = folder / f"{h}_step{G.FINAL:03d}.pt"
                m0 = ev(history.load_model(orig_path))
                ref = ev(history.load_model(folder / f"{ref_name}_step{G.FINAL:03d}.pt"))
                refs = [ref] + [ev(floor_train(ctx["base_path"],
                                               shuffled_plan(ref_name, batches, np.random.default_rng(seed + 100 + k)),
                                               store, config, seed, "ema")) for k in range(N_ALT)]
                for lr in LRS:
                    for n in STEPS:
                        m4 = {h: {"lr": lr, "max_steps": n}}
                        model, cst = unlearn_m4.run(orig_path, h, batches, store, ctx["episode_ids"],
                                                    ctx["validation"], {**config, "m4": m4}, seed)
                        assert cst["history"]["setting"] == h
                        probs = ev(model)
                        row = G.metrics(ctx, probs, ref, m0, "del", val_labels, ref["val"])
                        row.update({"condition": key, "dataset_id": c["dataset_id"], "seed": c["seed"],
                                    "scenario": c["scenario"], "history": h, "method": key_of(lr, n),
                                    "lr": lr, "max_steps": n, "updates": cst["gradient_updates"],
                                    "seconds": cst["seconds"],
                                    "gap9": float(np.mean([history.mean_gap(probs["forget"], r["forget"]) for r in refs])),
                                    "test_gap": history.mean_gap(probs["test"], ref["test"])})
                        rows.append(row)
                        if (lr, n) == CURRENT[h]:
                            checks.append(abs(row["cnn"]["gap"]["forget"] - prev[key, h, "M4 v2"]["cnn"]["gap"]["forget"]))
            print(key, "완료", flush=True)
    chosen, ranking = select(rows)
    RESULTS.write_text(json.dumps({"rows": rows, "chosen": chosen, "ranking": ranking, "check": max(checks)},
                                  ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    report(rows, prev, chosen, ranking, max(checks))


def select(rows):
    chosen, ranking = {}, {}
    for h in ("early", "late"):
        def score(name, seed):
            rs = [r for r in rows if r["method"] == name and r["history"] == h and r["seed"] == seed]
            return {"val_gap": avg(rs, lambda r: r["cnn"]["val_gap"]), "val_acc": avg(rs, lambda r: r["cnn"]["val_acc"]),
                    "acc_ds": {d: avg([r for r in rs if r["dataset_id"] == d], lambda r: r["cnn"]["val_acc"])
                               for d in step5_setup.DATASETS}}

        base = score(key_of(*CURRENT[h]), 21)
        out = []
        for lr in LRS:
            for n in STEPS:
                s = score(key_of(lr, n), 21)
                diff = {d: (s["acc_ds"][d] - base["acc_ds"][d]) * 100 for d in step5_setup.DATASETS}
                out.append({"method": key_of(lr, n), "lr": lr, "max_steps": n,
                            "passed": all(x >= -1e-9 for x in diff.values()), "diff": diff, **s,
                            "seed42": score(key_of(lr, n), 42)})
        out.sort(key=lambda r: (not r["passed"], r["val_gap"], -r["val_acc"], r["max_steps"]))
        chosen[h], ranking[h] = out[0]["method"], out
    return chosen, ranking


def report(rows, prev, chosen, ranking, check):
    wb = Workbook()
    wb.remove(wb.active)
    groups = [("① 전체 16조건", None, None), ("② S1 Early", "S1", "early"), ("③ S1 Late", "S1", "late"),
              ("④ S2 Early", "S2", "early"), ("⑤ S2 Late", "S2", "late"), ("⑥ S1 전체", "S1", None),
              ("⑦ S2 전체", "S2", None)]

    def mine(kind, sc, h):
        names = {x: (key_of(*CURRENT[x]) if kind == "current" else chosen[x]) for x in CURRENT}
        return [r for r in rows if r["method"] == names[r["history"]] and sc in (None, r["scenario"])
                and h in (None, r["history"])]

    def other(method, sc, h):
        return [r for r in prev.values() if r["method"] == method and sc in (None, r["scenario"])
                and h in (None, r["history"])]

    header = ["방법", "Forget Gap", "Ref 9개 평균 Gap", "Test Gap", "Test 정확도", "삭제 대상 정확도", "0.5와 거리",
              "시드21 Gap", "시드42 Gap", "평균 갱신", "평균 초"]
    fmts = [None] + [F4] * 8 + ["0.0", S3]

    def line(label, rs):
        part = lambda s: avg([r for r in rs if r["seed"] == s], lambda r: r["cnn"]["gap"]["forget"])
        return [label, avg(rs, lambda r: r["cnn"]["gap"]["forget"]), avg(rs, lambda r: r["gap9"]),
                avg(rs, lambda r: r["test_gap"]), avg(rs, lambda r: r["cnn"]["acc"]["test"]),
                avg(rs, lambda r: r["cnn"]["acc"]["forget"]), avg(rs, lambda r: abs(r["cnn"]["mia_auc"] - 0.5)),
                part(21), part(42), avg(rs, lambda r: r["updates"]), avg(rs, lambda r: r["seconds"])]

    def setting(name):
        lr, n = name.split("|")
        return f"lr {lr}, 최대 {n} Step"

    s = Sheet(wb, "핵심 비교", "EMA 방식에 맞춘 M4 v2 재설정", "핵심 비교", [30] + [14] * 10)
    s.note(f"선정 (시드 21 검증): Early {setting(chosen['early'])} / Late {setting(chosen['late'])}")
    s.note(f"기존 설정: Early {setting(key_of(*CURRENT['early']))} / Late {setting(key_of(*CURRENT['late']))}")
    s.note("하한 = 순서만 다른 EMA Ref끼리의 Gap. 'Ref 9개 평균 Gap'과 비교합니다. 초는 한 번 측정한 값입니다.")
    s.r += 1
    for title, sc, h in groups:
        floor = avg(other("M0", sc, h), lambda r: r["floor"])
        s.section(f"{title}    하한 {floor:.4f}", 11)
        s.table(header, [line("M0 삭제 전", other("M0", sc, h)), line("M2", other("M2", sc, h)),
                         line("M4 v2 기존 설정", mine("current", sc, h)), line("M4 v2 새 설정", mine("new", sc, h)),
                         line("M3 되돌려 재학습", other("M3", sc, h))], fmts)
    s = Sheet(wb, "선정", "시드 21 선정과 시드 42 확인", "선정", [8, 12, 10, 8, 14, 15, 14, 14, 14, 15, 16])
    s.table(["이력", "lr", "최대 Step", "판정", "21 검증 Gap", "21 검증 정확도", "CIFAR 차이 %p", "SVHN 차이 %p",
             "42 검증 Gap", "42 검증 정확도", "16조건 아닌 8개 평균 Forget Gap"],
            [[HIST_NAME[h], f"{r['lr']:g}", r["max_steps"], "통과" if r["passed"] else "미달", r["val_gap"], r["val_acc"],
              r["diff"]["cifar10"], r["diff"]["svhn"], r["seed42"]["val_gap"], r["seed42"]["val_acc"],
              avg([x for x in rows if x["history"] == h and x["method"] == r["method"]],
                  lambda x: x["cnn"]["gap"]["forget"])] for h in ranking for r in ranking[h]],
            [None, None, I0, None, F6, F6, "0.00", "0.00", F6, F6, F6])
    s = Sheet(wb, "조건별", "새 설정의 16조건", "조건별", [10, 8, 8, 8] + [15] * 8)
    s.note(f"기존 설정의 재실행과 STEP5_13의 최대 Forget Gap 차이: {check:.2e}")
    s.table(["데이터셋", "시드", "요청", "이력", "삭제 전 Gap", "M2 Gap", "기존 설정 Gap", "새 설정 Gap", "새 설정 Test 정확도",
             "새 설정 갱신"],
            [[DS_NAME[r["dataset_id"]], r["seed"], r["scenario"], HIST_NAME[r["history"]],
              prev[r["condition"], r["history"], "M0"]["cnn"]["gap"]["forget"],
              prev[r["condition"], r["history"], "M2"]["cnn"]["gap"]["forget"],
              prev[r["condition"], r["history"], "M4 v2"]["cnn"]["gap"]["forget"], r["cnn"]["gap"]["forget"],
              r["cnn"]["acc"]["test"], r["updates"]] for r in mine("new", None, None)],
            [None, I0, None, None] + [F6] * 5 + [I0])
    wb.save(OUT_XLSX)

    print("check", check, "chosen", chosen)
    for row in wb["핵심 비교"].iter_rows():
        vals = [f"{x.value:.4f}" if isinstance(x.value, float) else str(x.value) for x in row if x.value is not None]
        if vals:
            print(" | ".join(vals)[:230])
    for h in ("early", "late"):
        print("=====", h, "ranking: method passed valgap valacc diff42gap | forgetgap(8)")
        for r in ranking[h][:8] + [x for x in ranking[h] if x["method"] == key_of(*CURRENT[h])]:
            fg = avg([x for x in rows if x["history"] == h and x["method"] == r["method"]], lambda x: x["cnn"]["gap"]["forget"])
            print(r["method"], r["passed"], round(r["val_gap"], 5), round(r["val_acc"], 5),
                  {k: round(v, 3) for k, v in r["diff"].items()}, round(r["seed42"]["val_gap"], 5), "|", round(fg, 4))
        print("passed", sum(r["passed"] for r in ranking[h]), "/ 21; best forget gap candidate (post-hoc)",
              min(((avg([x for x in rows if x["history"] == h and x["method"] == r["method"]],
                        lambda x: x["cnn"]["gap"]["forget"]), r["method"]) for r in ranking[h])))
    new = mine("new", None, None)
    for ref_name in ("M0", "M2", "M4 v2"):
        print("새 설정이", ref_name, "보다 Gap 작은 조건",
              sum(r["cnn"]["gap"]["forget"] < prev[r["condition"], r["history"], ref_name]["cnn"]["gap"]["forget"] - 1e-9
                  for r in new), "/ 16")


if __name__ == "__main__":
    main()
