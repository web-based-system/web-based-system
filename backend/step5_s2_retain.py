"""S2 실험: M4 v2 의 유지 배치 구성 3가지 + Ref 하한 측정.

  python backend/step5_s2_retain.py  → artifacts/step5/s2_retain_results.json, STEP5_10_S2_유지배치_하한측정.xlsx

결과를 보기 전에 정한 설정
  대상: S2 의 8개 실행 (데이터셋 2 × 시드 2 × early/late). M4 v2 의 학습률·스텝은 그대로, 유지 배치만 바꿈.
  하한: Ref(R_early / R_late)를 Base 부터 다시 학습하되 각 구간(B_fill, B_core) 안의 배치 순서만 섞음, 8회.
        섞지 않고 다시 학습하면 Ref 와 Gap 0 이어야 합니다 (확인).
  선정: 시드 21, 검증 채점용 1,000장. 두 데이터셋 모두 평균 검증 정확도가 random 이상인 옵션 중 검증 Gap 최소.
        시드 42 는 확인만. 클래스 3 검증 지표는 참고.
"""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
from openpyxl import Workbook

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app as A  # noqa: E402
import step5_ga as G  # noqa: E402
import step5_setup  # noqa: E402
import unlearn_m4  # noqa: E402
from step5_report import DS_NAME, F4, F6, HIST_NAME, I0, ROOT, S3, Sheet, avg  # noqa: E402

history, cnn = A.history, A.cnn
RESULTS = G.OUT / "s2_retain_results.json"
OUT_XLSX = ROOT / "STEP5_10_S2_유지배치_하한측정.xlsx"
OPTIONS = ("random", "class_balanced", "episode_classes")
NAME = {"random": "M4 v2 random (현재)", "class_balanced": "M4 v2 class_balanced",
        "episode_classes": "M4 v2 episode_classes"}
N_ALT, TARGET = 8, 3


def shuffled_plan(condition, batches, rng):
    out = []
    for seg in history.SCHEDULES[condition]:
        order = np.arange(len(batches[seg])) if rng is None else rng.permutation(len(batches[seg]))
        out += [(seg, batches[seg][i]) for i in order]
    return out


def train_ref(base_path, condition, batches, store, config, seed, rng):
    model, opt = history.start_from_base(base_path, config["lr"], seed)
    history.train_steps(model, opt, shuffled_plan(condition, batches, rng), store)
    return model


def main():
    started = time.perf_counter()
    rows, floors = [], []
    with A.app.app_context():
        for key, c in step5_setup.load_setup()["conditions"].items():
            if c["scenario"] != "S2":
                continue
            e = A.db.session.get(A.Experiment, c["experiment_id"])
            v = A.experiment_context_values(e)
            config, out = v["config"], A.experiment_dir(e.experiment_id)
            ckpt = out / "checkpoints"
            ctx = A.build_context(v)
            batches = dict(np.load(out / "batches.npz"))
            store = ctx["store"]
            val_ids, val_labels_all, val_imgs_all = ctx["validation"]
            _, score = unlearn_m4.split_validation(val_ids, val_labels_all, config["seed"])
            val_imgs, val_labels = val_imgs_all[score], np.asarray(val_labels_all)[score]
            v3 = val_labels == TARGET
            test_labels = np.asarray(ctx["subsets"]["test"][1])
            t3 = test_labels == TARGET
            for h in ("early", "late"):
                ref_name = history.REFERENCE_OF[h]
                orig_path = ckpt / f"{h}_step{G.FINAL:03d}.pt"
                ev = lambda m: G.cnn_eval_probs(m, ctx, val_imgs)
                m0 = ev(history.load_model(orig_path))
                ref = ev(history.load_model(ckpt / f"{ref_name}_step{G.FINAL:03d}.pt"))
                again = ev(train_ref(ctx["base_path"], ref_name, batches, store, config, config["seed"], None))
                check = max(float(np.abs(again[s] - ref[s]).max()) for s in ("forget", "test"))
                alts = [ev(train_ref(ctx["base_path"], ref_name, batches, store, config, config["seed"],
                                     np.random.default_rng(config["seed"] + 100 + k))) for k in range(N_ALT)]
                refs = [ref] + alts

                def gaps(p, q):
                    return {"forget": history.mean_gap(p["forget"], q["forget"]),
                            "test": history.mean_gap(p["test"], q["test"]),
                            "test3": history.mean_gap(p["test"][t3], q["test"][t3])}

                pair = [gaps(a, b) for a, b in itertools.combinations(refs, 2)]
                to_ref = [gaps(a, ref) for a in alts]
                acc = lambda p, s: history.accuracy(p[s], ctx["subsets"][s][1])
                floors.append({"condition": key, "dataset_id": c["dataset_id"], "seed": c["seed"], "history": h,
                               "rerun_max_diff": check,
                               "to_ref": {k: [g[k] for g in to_ref] for k in ("forget", "test", "test3")},
                               "pair": {k: float(np.mean([g[k] for g in pair])) for k in ("forget", "test", "test3")},
                               "ref_acc": {"forget": acc(ref, "forget"), "test": acc(ref, "test")},
                               "alt_acc": {s: [acc(a, s) for a in alts] for s in ("forget", "test")}})

                def add(name, probs, bank, info):
                    row = G.metrics(ctx, probs, ref, m0, bank, val_labels, ref["val"])
                    each = [gaps(probs, q) for q in refs]
                    row.update({"condition": key, "dataset_id": c["dataset_id"], "seed": c["seed"], "history": h,
                                "method": name, **info,
                                "gap_refs": {k: float(np.mean([g[k] for g in each])) for k in ("forget", "test", "test3")},
                                "test3_gap": gaps(probs, ref)["test3"],
                                "test3_acc": history.accuracy(probs["test"][t3], test_labels[t3]),
                                "val3_gap": history.mean_gap(probs["val"][v3], ref["val"][v3]),
                                "val3_acc": history.accuracy(probs["val"][v3], val_labels[v3])})
                    rows.append(row)

                zero = {"updates": 0, "batch_passes": 0, "seconds": 0.0, "class3_share": None}
                add("M0", m0, "orig", zero)
                model, cst = A.improve.fine_tune(orig_path, batches, store, config, config["seed"], ctx["validation"])
                add("M2", ev(model), "del", {"updates": cst["gradient_updates"], "batch_passes": cst["gradient_updates"],
                                             "seconds": cst["seconds"], "class3_share": None})
                model, cst = history.rollback_replay(h, ckpt, ctx["base_path"], batches, store, config, config["seed"])
                add("M3", ev(model), "del", {"updates": cst["gradient_updates"], "batch_passes": cst["gradient_updates"],
                                             "seconds": cst["seconds"], "class3_share": None})
                for how in OPTIONS:
                    m4 = {"retain": how}
                    model, cst = unlearn_m4.run(orig_path, h, batches, store, ctx["episode_ids"], ctx["validation"],
                                                {**config, "m4": m4}, config["seed"])
                    used = A.improve.retain_batches(batches, store, {"batch_size": int(config["batch_size"]),
                                                                     "ft_steps": cst["gradient_updates"]},
                                                    config["seed"], how) if how == "random" else \
                        A.improve.retain_batches(batches, store, {"batch_size": int(config["batch_size"]),
                                                                  "ft_steps": cst["applied"]["max_steps"]},
                                                 config["seed"], how)[:cst["gradient_updates"]]
                    ids = [str(x) for x in used.ravel()]
                    assert not set(ids) & {str(x) for x in ctx["episode_ids"]}, "삭제 대상이 유지 배치에 들어감"
                    share = float(np.mean([store.labels[store.index[x]] == TARGET for x in ids]))
                    add(NAME[how], ev(model), "del",
                        {"updates": cst["gradient_updates"], "batch_passes": cst["batch_passes"],
                         "seconds": cst["seconds"], "class3_share": share})
            print(key, "완료", flush=True)
    chosen, ranking = select(rows)
    RESULTS.write_text(json.dumps({"rows": rows, "floors": floors, "chosen": chosen, "ranking": ranking,
                                   "seconds": time.perf_counter() - started}, ensure_ascii=False,
                                  default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    report(rows, floors, chosen, ranking)


def select(rows):
    def score(name, seed):
        rs = [r for r in rows if r["method"] == name and r["seed"] == seed]
        return {"val_gap": avg(rs, lambda r: r["cnn"]["val_gap"]), "val_acc": avg(rs, lambda r: r["cnn"]["val_acc"]),
                "val3_gap": avg(rs, lambda r: r["val3_gap"]), "val3_acc": avg(rs, lambda r: r["val3_acc"]),
                "acc_ds": {d: avg([r for r in rs if r["dataset_id"] == d], lambda r: r["cnn"]["val_acc"])
                           for d in step5_setup.DATASETS}}
    base = score(NAME["random"], 21)
    ranking = []
    for how in OPTIONS:
        s = score(NAME[how], 21)
        diff = {d: (s["acc_ds"][d] - base["acc_ds"][d]) * 100 for d in step5_setup.DATASETS}
        ranking.append({"method": NAME[how], "passed": all(x >= -1e-9 for x in diff.values()), "diff": diff, **s,
                        "seed42": score(NAME[how], 42)})
    ranking.sort(key=lambda r: (not r["passed"], r["val_gap"], -r["val_acc"]))
    return ranking[0]["method"], ranking


def report(rows, floors, chosen, ranking):
    wb = Workbook()
    wb.remove(wb.active)
    methods = ["M0", "M2", "M3"] + [NAME[o] for o in OPTIONS]
    pick = lambda n, h=None: [r for r in rows if r["method"] == n and h in (None, r["history"])]
    fl = lambda h=None: [f for f in floors if h in (None, f["history"])]

    s = Sheet(wb, "핵심 비교", "S2: 유지 배치 구성별 삭제 효과와 비용", "핵심 비교", [40] + [14] * 11)
    s.note(f"규칙상 선정: {chosen}. 시드 21 검증 자료로 골랐습니다.")
    s.r += 1
    for h, title in ((None, "① S2 전체 (8개 실행 평균)"), ("early", "② S2 Early (4개)"), ("late", "③ S2 Late (4개)")):
        s.section(title + "    Gap은 작을수록 좋습니다.", 12)
        s.table(["방법", "Forget Gap", "Test 정확도", "클래스 3 정확도", "삭제 대상 정확도", "0.5와 거리", "클래스 3 Test Gap",
                 "평균 갱신", "배치 처리", "평균 초", "유지 배치 중 클래스 3"],
                [[n, avg(pick(n, h), lambda r: r["cnn"]["gap"]["forget"]), avg(pick(n, h), lambda r: r["cnn"]["acc"]["test"]),
                  avg(pick(n, h), lambda r: r["test3_acc"]), avg(pick(n, h), lambda r: r["cnn"]["acc"]["forget"]),
                  avg(pick(n, h), lambda r: abs(r["cnn"]["mia_auc"] - 0.5)), avg(pick(n, h), lambda r: r["test3_gap"]),
                  avg(pick(n, h), lambda r: r["updates"]), avg(pick(n, h), lambda r: r["batch_passes"]),
                  avg(pick(n, h), lambda r: r["seconds"]), avg(pick(n, h), lambda r: r["class3_share"])] for n in methods]
                + [["Ref (참고)", 0.0, avg(fl(h), lambda f: f["ref_acc"]["test"]), None,
                    avg(fl(h), lambda f: f["ref_acc"]["forget"]), None, 0.0, None, None, None, None]],
                [None, F4, F4, F4, F4, F4, F4, "0.0", "0.0", S3, "0.0%"])

    s = Sheet(wb, "하한 측정", "배치 순서만 다른 Ref 사이의 차이", "하한 측정", [40] + [16] * 6)
    s.note(f"Ref의 각 구간 안 배치 순서만 섞어 {N_ALT}번 다시 학습했습니다. 섞지 않은 재학습과 Ref의 최대 확률 차이: "
           f"{max(f['rerun_max_diff'] for f in floors):.2e}")
    s.r += 1
    for h in ("early", "late"):
        s.section(f"{HIST_NAME[h]}: 순서를 섞은 Ref와 원래 Ref의 Gap (4개 실행 평균)", 6)
        s.table(["항목", "삭제 대상", "Test 전체", "Test 클래스 3"],
                [[label] + [avg(fl(h), lambda f, k=k: fn(f["to_ref"][k])) for k in ("forget", "test", "test3")]
                 for label, fn in (("평균", np.mean), ("최소 (8회 중)", np.min), ("최대 (8회 중)", np.max))],
                [None, F4, F4, F4])
        s.section(f"{HIST_NAME[h]}: 같은 잣대 비교    Ref 9개(원래 + 섞은 8개)에 대한 평균 Gap", 6)
        s.table(["모델", "삭제 대상", "Test 전체", "Test 클래스 3"],
                [["Ref끼리 (모든 쌍) = 하한"] + [avg(fl(h), lambda f, k=k: f["pair"][k]) for k in ("forget", "test", "test3")]]
                + [[n] + [avg(pick(n, h), lambda r, k=k: r["gap_refs"][k]) for k in ("forget", "test", "test3")]
                   for n in methods[1:]], [None, F4, F4, F4])
    s.section("실행별 삭제 대상 Gap", 6)
    s.table(["실행", "Ref끼리(하한)", "M4 v2 random", "class_balanced", "episode_classes"],
            [[f"{f['condition']} {HIST_NAME[f['history']]}", f["pair"]["forget"]]
             + [next(r["gap_refs"]["forget"] for r in pick(NAME[o], f["history"]) if r["condition"] == f["condition"])
                for o in OPTIONS] for f in floors], [None, F4, F4, F4, F4])

    s = Sheet(wb, "선정", "시드 21 선정", "선정", [30, 8, 14, 14, 16, 16, 15, 15, 14, 14])
    s.table(["옵션", "판정", "21 검증 Gap", "21 검증 정확도", "21 클래스3 Gap", "21 클래스3 정확도", "CIFAR 차이 %p",
             "SVHN 차이 %p", "42 검증 Gap", "42 검증 정확도"],
            [[r["method"], "통과" if r["passed"] else "미달", r["val_gap"], r["val_acc"], r["val3_gap"], r["val3_acc"],
              r["diff"]["cifar10"], r["diff"]["svhn"], r["seed42"]["val_gap"], r["seed42"]["val_acc"]] for r in ranking],
            [None, None, F6, F6, F6, F6, "0.00", "0.00", F6, F6])

    s = Sheet(wb, "조건별", "S2 8개 실행", "조건별", [10, 8, 8, 28] + [14] * 6)
    s.table(["데이터셋", "시드", "이력", "방법", "Forget Gap", "Test 정확도", "클래스3 정확도", "F 정확도", "갱신", "초"],
            [[DS_NAME[r["dataset_id"]], r["seed"], HIST_NAME[r["history"]], r["method"], r["cnn"]["gap"]["forget"],
              r["cnn"]["acc"]["test"], r["test3_acc"], r["cnn"]["acc"]["forget"], r["updates"], r["seconds"]] for r in rows],
            [None, I0, None, None, F6, F6, F6, F6, I0, S3])
    wb.save(OUT_XLSX)

    print("선정", chosen)
    for ws in wb:
        if ws.title in ("핵심 비교", "하한 측정", "선정"):
            print("=====", ws.title)
            for r in ws.iter_rows():
                vals = [f"{x.value:.4f}" if isinstance(x.value, float) else str(x.value) for x in r if x.value is not None]
                if vals:
                    print(" | ".join(vals)[:220])
    prev = {(r["condition"], r["history"], r["method"]): r
            for r in json.loads((G.OUT / "hwkd_results.json").read_text())["rows"]}
    d = [abs(r["cnn"]["gap"]["forget"] - prev[(r["condition"], r["history"], m)]["cnn"]["gap"]["forget"])
         for r in rows for m in [{NAME["random"]: "M4 v2", "M2": "M2", "M3": "M3", "M0": "M0"}.get(r["method"])] if m]
    print("repro", len(d), max(d))


if __name__ == "__main__":
    main()
