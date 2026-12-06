"""진단 실험: 증류 teacher 를 바꿔 봅니다.

  python backend/step5_teacher_swap.py  → artifacts/step5/swap_results.json, STEP5_09_교사교체_실험결과.xlsx

  S1 early, S2 early, S2 late : teacher = 같은 데이터셋·시드의 S1 late Step 160 모델
  S2 late                     : teacher = 그 조건의 M4 v2 결과 모델 (추가)
  S1 late                     : S1 late teacher 가 원래 teacher 와 같으므로 재현 확인용

설정은 결과를 보기 전에 고정 (선정 실험이 아닙니다): T 4, 삭제 대상 배치 매 Step,
균일 증류 β {0.1, 0.3, 1} 와 이력 가중 증류(delta_rec α 0.5, β 0.3). 가중치 w_i 는 각 조건 자신의 이력으로 계산합니다.
M4 v2 teacher 의 갱신 시간·배치 처리에는 teacher 를 만드는 M4 v2 비용을 더합니다.
주의: S2 의 삭제 대상 일부는 S1 teacher 가 학습했을 수 있어 겹침을 함께 기록합니다.
"""
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from openpyxl import Workbook

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app as A  # noqa: E402
import step5_ga as G  # noqa: E402
import step5_setup  # noqa: E402
import unlearn_m4  # noqa: E402
from step5_report import DS_NAME, F4, F6, HIST_NAME, I0, ROOT, S3, Sheet, avg  # noqa: E402

history = A.history
RESULTS = G.OUT / "swap_results.json"
OUT_XLSX = ROOT / "STEP5_09_교사교체_실험결과.xlsx"
SETTINGS = [("균일 β=0.1", {"weight": 0.1}), ("균일 β=0.3", {"weight": 0.3}), ("균일 β=1", {"weight": 1.0}),
            ("이력 가중 β=0.3", {"weight": 0.3, "weighting": "delta_rec", "alpha": 0.5})]
OWN, SWAP, V2T = "원래 teacher", "S1 Late teacher", "M4 v2 teacher"
GROUPS = [("S1", "early"), ("S1", "late"), ("S2", "early"), ("S2", "late")]


def experiment(c):
    e = A.db.session.get(A.Experiment, c["experiment_id"])
    return A.experiment_context_values(e), A.experiment_dir(e.experiment_id)


def main():
    started = time.perf_counter()
    rows, teachers = [], []
    with A.app.app_context(), tempfile.TemporaryDirectory() as tmp:
        conds = step5_setup.load_setup()["conditions"]
        for key, c in conds.items():
            v, out = experiment(c)
            config, ckpt = v["config"], out / "checkpoints"
            ctx = A.build_context(v)
            batches = dict(np.load(out / "batches.npz"))
            val_ids, val_labels_all, val_imgs_all = ctx["validation"]
            _, score = unlearn_m4.split_validation(val_ids, val_labels_all, config["seed"])
            val_imgs, val_labels = val_imgs_all[score], np.asarray(val_labels_all)[score]
            v1, out1 = experiment(conds[key[:-2] + "S1"])  # 같은 데이터셋·시드의 S1 실험
            swap_path = out1 / "checkpoints" / "late_step160.pt"
            core = {str(x) for x in np.load(out1 / "batches.npz")["B_core"].ravel()}
            base = {str(x) for x in A.build_context(v1)["base_ids"]}
            ep = {str(x) for x in ctx["episode_ids"]}
            overlap = {"base": len(ep & base), "core": len(ep & core), "any": len(ep & (base | core))}
            for h in ("early", "late"):
                orig_path = ckpt / f"{h}_step{G.FINAL:03d}.pt"
                m0 = G.cnn_eval_probs(history.load_model(orig_path), ctx, val_imgs)
                ref = G.cnn_eval_probs(history.load_model(ckpt / f"{history.REFERENCE_OF[h]}_step{G.FINAL:03d}.pt"),
                                       ctx, val_imgs)

                def add(name, probs, bank, info):
                    row = G.metrics(ctx, probs, ref, m0, bank, val_labels, ref["val"])
                    row.update({"condition": key, "dataset_id": c["dataset_id"], "seed": c["seed"],
                                "scenario": c["scenario"], "history": h, "method": name, **info})
                    rows.append(row)
                    return row

                def run(name, m4cfg, teacher_path, extra=None):
                    model, cst = unlearn_m4.run(orig_path, h, batches, ctx["store"], ctx["episode_ids"],
                                                ctx["validation"], {**config, "m4": m4cfg}, config["seed"],
                                                teacher_path=teacher_path)
                    info = {k: cst[k] for k in ("batch_passes", "seconds")}
                    info["updates"] = cst["gradient_updates"]
                    if extra:  # teacher 를 만드는 비용
                        for k in info:
                            info[k] += extra[k]
                    add(name, G.cnn_eval_probs(model, ctx, val_imgs), "del", info)
                    return model, info

                add("M0", m0, "orig", {"updates": 0, "batch_passes": 0, "seconds": 0.0})
                add("Ref", ref, "del", {"updates": 0, "batch_passes": 0, "seconds": 0.0})
                v2_model, v2_cost = run("M4 v2", {}, None)
                v2_path = Path(tmp) / "m4v2.pt"
                torch.save({"model": v2_model.state_dict()}, v2_path)
                own_step = unlearn_m4.pre_exposure_step(h, batches, ctx["episode_ids"])
                paths = {OWN: ckpt / f"{h}_step{own_step:03d}.pt", SWAP: swap_path}
                if c["scenario"] == "S2" and h == "late":
                    paths[V2T] = v2_path
                for tag, path in paths.items():
                    t = G.metrics(ctx, G.cnn_eval_probs(history.load_model(path), ctx, val_imgs), ref, m0, "del",
                                  val_labels, ref["val"])["cnn"]
                    teachers.append({"condition": key, "scenario": c["scenario"], "history": h, "tag": tag,
                                     "gap": t["gap"]["forget"], "gap_test": t["gap"]["test"],
                                     "acc": t["acc"]["forget"], "overlap": overlap})
                for label, s in SETTINGS:
                    kd = {"temperature": 4.0, "scope": "all", **s}
                    run(f"{OWN} / {label}", {"kd": {**kd, "teacher": "pre_exposure"}}, ctx["base_path"])
                    # teacher="base" 는 넘겨준 teacher_path 를 그대로 씁니다
                    run(f"{SWAP} / {label}", {"kd": {**kd, "teacher": "base"}}, swap_path)
                    if V2T in paths:
                        run(f"{V2T} / {label}", {"kd": {**kd, "teacher": "base"}}, v2_path, v2_cost)
            print(key, "완료", overlap, flush=True)
    RESULTS.write_text(json.dumps({"rows": rows, "teachers": teachers, "seconds": time.perf_counter() - started},
                                  ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    report(rows, teachers)


def report(rows, teachers):
    wb = Workbook()
    wb.remove(wb.active)
    pick = lambda n, sc, h=None: [r for r in rows if r["method"] == n and r["scenario"] == sc and h in (None, r["history"])]
    gap = lambda r: r["cnn"]["gap"]["forget"]
    cell = lambda n, sc, h, f: avg(pick(n, sc, h), f)
    tags = (OWN, SWAP, V2T)
    names = ["M0", "M4 v2"] + [f"{t} / {l}" for l, _ in SETTINGS for t in tags]
    gname = [f"{sc} {HIST_NAME[h]}" for sc, h in GROUPS]

    def table(s, ns, f):
        s.table(["방법"] + gname, [[n] + [cell(n, sc, h, f) for sc, h in GROUPS] for n in ns], [None] + [F4] * 4)

    s = Sheet(wb, "핵심 비교", "증류 teacher 를 바꾼 결과 (S1 Late teacher, M4 v2 teacher)", "핵심 비교",
              [40, 14, 14, 14, 14, 12, 12, 12])
    s.section("① Forget Gap    각 칸은 데이터셋 2개 × 시드 2개 평균입니다. 빈칸은 실행하지 않은 조합입니다.", 8)
    table(s, names, gap)
    s.note("S1 Late의 S1 Late teacher는 원래 teacher와 같아 재현 확인용입니다. M4 v2 teacher는 S2 Late에서만 실행했습니다.")
    s.r += 1
    s.section("② teacher 자체    Ref와의 거리와 삭제 대상 정확도", 8)
    tv = lambda tag, k, sc, h: avg([x for x in teachers if (x["tag"], x["scenario"], x["history"]) == (tag, sc, h)],
                                   lambda x: x[k])
    s.table(["항목"] + gname,
            [[f"{t} {title}"] + [tv(t, k, sc, h) for sc, h in GROUPS] for t in tags
             for k, title in (("gap", "Forget Gap"), ("gap_test", "Test Gap"), ("acc", "삭제 대상 정확도"))]
            + [["Ref 삭제 대상 정확도"] + [cell("Ref", sc, h, lambda r: r["cnn"]["acc"]["forget"]) for sc, h in GROUPS]],
            [None] + [F4] * 4)
    for title, ns, f in [("③ 공개 Test 정확도", names + ["Ref"], lambda r: r["cnn"]["acc"]["test"]),
                         ("④ 삭제 대상 정확도    Ref에 가까울수록 좋습니다.", names + ["Ref"], lambda r: r["cnn"]["acc"]["forget"]),
                         ("⑤ MIA 0.5와 거리", names + ["Ref"], lambda r: abs(r["cnn"]["mia_auc"] - 0.5))]:
        s.section(title, 8)
        table(s, ns, f)
    for sc, desc in (("S1", "클래스마다 50장"), ("S2", "클래스 3에서 500장")):
        for h in ("early", "late"):
            s.section(f"■ {sc} {HIST_NAME[h]} ({desc}, 4조건 평균): 효과와 비용", 8)
            s.table(["방법", "Forget Gap", "Test 정확도", "0.5와 거리", "평균 갱신", "배치 처리", "평균 초"],
                    [[n, cell(n, sc, h, gap), cell(n, sc, h, lambda r: r["cnn"]["acc"]["test"]),
                      cell(n, sc, h, lambda r: abs(r["cnn"]["mia_auc"] - 0.5)), cell(n, sc, h, lambda r: r["updates"]),
                      cell(n, sc, h, lambda r: r["batch_passes"]), cell(n, sc, h, lambda r: r["seconds"])]
                     for n in names if pick(n, sc, h)], [None, F4, F4, F4, "0.0", "0.0", S3])
    s.note("M4 v2 teacher의 갱신 수·배치 처리·초에는 teacher를 만드는 M4 v2 비용이 포함됩니다.")

    s = Sheet(wb, "teacher 겹침", "S1 Late teacher 가 각 조건의 삭제 대상을 학습했는지", "teacher 겹침", [28, 18, 18, 18])
    s.note("삭제 대상 500장 중 S1 teacher의 Base 학습 데이터, 추가 학습(B_core), 둘 중 하나에 들어 있는 장수입니다.")
    s.r += 1
    ov = {x["condition"]: x["overlap"] for x in teachers}
    s.table(["조건", "Base 학습에 포함", "B_core에 포함", "하나라도 포함"],
            [[k, o["base"], o["core"], o["any"]] for k, o in ov.items()], [None, I0, I0, I0])
    s = Sheet(wb, "조건별", "16조건 각각의 결과", "조건별", [10, 8, 8, 8, 40, 14, 14, 14])
    s.table(["데이터셋", "시드", "요청", "이력", "방법", "Forget Gap", "Test 정확도", "F 정확도"],
            [[DS_NAME[r["dataset_id"]], r["seed"], r["scenario"], HIST_NAME[r["history"]], r["method"], gap(r),
              r["cnn"]["acc"]["test"], r["cnn"]["acc"]["forget"]] for r in rows],
            [None, I0, None, None, None, F6, F6, F6])
    wb.save(OUT_XLSX)
    print("저장:", OUT_XLSX)
    fm = lambda x: "  -   " if x is None else f"{x:.4f}"
    for n in names:
        print(f"{n:34s} gap", *[fm(cell(n, sc, h, gap)) for sc, h in GROUPS],
              "| test", *[fm(cell(n, sc, h, lambda r: r["cnn"]["acc"]["test"])) for sc, h in GROUPS],
              "| facc", *[fm(cell(n, sc, h, lambda r: r["cnn"]["acc"]["forget"])) for sc, h in GROUPS])
        if n.startswith((SWAP, V2T)):
            w = []
            for sc, h in GROUPS:
                rs = pick(n, sc, h)
                w.append(f"{sum(gap(r) < next(gap(x) for x in pick('M4 v2', sc, h) if x['condition'] == r['condition']) for r in rs)}/{len(rs)}")
            print("    wins vs v2", w, "sec", [fm(cell(n, sc, h, lambda r: r["seconds"])) for sc, h in GROUPS])
    for t in tags:
        for k in ("gap", "gap_test", "acc"):
            print("teacher", t, k, *[fm(tv(t, k, sc, h)) for sc, h in GROUPS])
    print("ref facc", *[fm(cell("Ref", sc, h, lambda r: r["cnn"]["acc"]["forget"])) for sc, h in GROUPS])
    print("overlap", ov)
    prev = {(r["condition"], r["history"], r["method"]): r
            for r in json.loads((G.OUT / "hwkd_results.json").read_text())["rows"]}
    m = {"M4 v2": "M4 v2", f"{OWN} / 균일 β=0.3": "HKD_T4_0.3", f"{OWN} / 이력 가중 β=0.3": "KD_deltarec_a0.5_T4_0.3"}
    d = [abs(gap(r) - gap(prev[(r["condition"], r["history"], m[r["method"]])])) for r in rows if r["method"] in m]
    s1 = [abs(gap(r) - gap(next(x for x in pick(r["method"].replace(SWAP, OWN), "S1", "late")
                               if x["condition"] == r["condition"])))
          for r in rows if r["method"].startswith(SWAP) and r["scenario"] == "S1" and r["history"] == "late"]
    print("repro", len(d), max(d), "S1late swap==own", len(s1), max(s1))


if __name__ == "__main__":
    main()
