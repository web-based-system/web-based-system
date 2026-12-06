"""Ref 하한 측정: 학습 방식 4가지.

  python backend/step5_ref_floor.py  → artifacts/step5/ref_floor_results.json, STEP5_11_Ref하한_학습방식비교.xlsx

결과를 보기 전에 정한 설정
  방식: current  학습률 3e-4 고정, 마지막 가중치 (지금까지의 방식)
        ema      매 Step 지수이동평균(0.98, Base 가중치에서 시작)한 가중치
        cosine   학습률 3e-4 × 0.5(1 + cos(π (t−1) / 200)), 마지막 가중치
        both     cosine + ema
  16조건(데이터셋 2 × 시드 2 × S1/S2 × early/late)마다, 방식별로 Base 에서
        Ref 9개 (원래 순서 1 + 각 구간 안 배치 순서를 섞은 8개) 와 삭제 전 모델(early / late) 1개를 학습.
  하한 = Ref 9개의 모든 쌍 평균 Gap. 삭제 전 Gap = 삭제 전 모델과 Ref 9개의 평균 Gap. 구분 폭 = 삭제 전 Gap − 하한.
  선정: 시드 21 의 8조건, Validation 채점용 1,000장만 사용. 데이터셋별 Ref 평균 검증 정확도가 current 이상인 방식 중
        Ref 끼리의 검증 Gap 이 가장 작은 것. 시드 42 는 확인만. 삭제 대상·Test 지표는 선정에 쓰지 않음.
  확인: current 방식의 원래 순서 Ref 와 삭제 전 모델은 저장된 Step 200 Checkpoint 와 Gap 0 이어야 함.
"""
import copy
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from openpyxl import Workbook

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app as A  # noqa: E402
import step5_ga as G  # noqa: E402
import step5_setup  # noqa: E402
import unlearn_m4  # noqa: E402
from step5_report import DS_NAME, F4, F6, HIST_NAME, I0, ROOT, S3, Sheet, avg  # noqa: E402
from step5_s2_retain import shuffled_plan  # noqa: E402

history, cnn = A.history, A.cnn
RESULTS = G.OUT / "ref_floor_results.json"
OUT_XLSX = ROOT / "STEP5_11_Ref하한_학습방식비교.xlsx"
VARIANTS = {"current": (False, False), "ema": (True, False), "cosine": (False, True), "both": (True, True)}
NAME = {"current": "현재 (고정 학습률, 마지막)", "ema": "가중치 평균 (EMA 0.98)", "cosine": "학습률 낮추기 (cosine)",
        "both": "둘 다"}
EMA_DECAY, N_ALT = 0.98, 8


def train(base_path, steps, store, config, seed, variant):
    use_ema, use_cos = VARIANTS[variant]
    model, opt = history.start_from_base(base_path, config["lr"], seed)
    shadow = copy.deepcopy(model) if use_ema else None
    loss_fn, total = nn.CrossEntropyLoss(), len(steps)
    model.train()
    for t, (_, ids) in enumerate(steps):
        if use_cos:
            for group in opt.param_groups:
                group["lr"] = config["lr"] * 0.5 * (1 + math.cos(math.pi * t / total))
        x, y = store.batch(ids)
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()
        if use_ema:
            with torch.no_grad():
                for s, p in zip(shadow.parameters(), model.parameters()):
                    s.mul_(EMA_DECAY).add_(p, alpha=1 - EMA_DECAY)
    out = shadow if use_ema else model
    out.eval()
    return out


def main():
    started = time.perf_counter()
    rows = []
    with A.app.app_context():
        for key, c in step5_setup.load_setup()["conditions"].items():
            e = A.db.session.get(A.Experiment, c["experiment_id"])
            v = A.experiment_context_values(e)
            config, out = v["config"], A.experiment_dir(e.experiment_id)
            ckpt = out / "checkpoints"
            ctx = A.build_context(v)
            batches = dict(np.load(out / "batches.npz"))
            val_ids, val_labels_all, val_imgs_all = ctx["validation"]
            _, score = unlearn_m4.split_validation(val_ids, val_labels_all, config["seed"])
            val_imgs, val_labels = val_imgs_all[score], np.asarray(val_labels_all)[score]
            labels = {s: np.asarray(ctx["subsets"][s][1]) for s in ("forget", "test")}
            labels["val"] = val_labels

            def probs(model):
                p = {s: cnn.predict(model, ctx["subsets"][s][2])[0] for s in ("forget", "test")}
                p["val"] = cnn.predict(model, val_imgs)[0]
                return p

            for h in ("early", "late"):
                ref_name = history.REFERENCE_OF[h]
                for variant in VARIANTS:
                    def fit(steps):
                        return train(ctx["base_path"], steps, ctx["store"], config, config["seed"], variant)
                    t0 = time.perf_counter()
                    ref = probs(fit(shuffled_plan(ref_name, batches, None)))
                    seconds = time.perf_counter() - t0
                    refs = [ref] + [probs(fit(shuffled_plan(ref_name, batches,
                                                            np.random.default_rng(config["seed"] + 100 + k))))
                                    for k in range(N_ALT)]
                    orig = probs(fit(shuffled_plan(h, batches, None)))
                    row = {"condition": key, "dataset_id": c["dataset_id"], "seed": c["seed"],
                           "scenario": c["scenario"], "history": h, "variant": variant, "seconds": seconds}
                    for s in ("forget", "test", "val"):
                        pair = [history.mean_gap(a[s], b[s]) for a, b in itertools.combinations(refs, 2)]
                        m0 = [history.mean_gap(orig[s], r[s]) for r in refs]
                        row[s] = {"floor": float(np.mean(pair)), "floor_min": float(np.min(pair)),
                                  "floor_max": float(np.max(pair)), "m0_gap": float(np.mean(m0)),
                                  "ref_acc": float(np.mean([history.accuracy(r[s], labels[s]) for r in refs])),
                                  "orig_acc": history.accuracy(orig[s], labels[s])}
                    if variant == "current":
                        saved = [probs(history.load_model(ckpt / f"{n}_step{G.FINAL:03d}.pt")) for n in (ref_name, h)]
                        row["check"] = max(float(np.abs(a[s] - b[s]).max())
                                           for a, b in zip((ref, orig), saved) for s in ("forget", "test"))
                    rows.append(row)
            print(key, "완료", f"{time.perf_counter() - started:.0f}s", flush=True)
    chosen, ranking = select(rows)
    RESULTS.write_text(json.dumps({"rows": rows, "chosen": chosen, "ranking": ranking,
                                   "seconds": time.perf_counter() - started}, ensure_ascii=False))
    report(rows, chosen, ranking)


def select(rows):
    def score(variant, seed):
        rs = [r for r in rows if r["variant"] == variant and r["seed"] == seed]
        return {"val_floor": avg(rs, lambda r: r["val"]["floor"]), "val_acc": avg(rs, lambda r: r["val"]["ref_acc"]),
                "acc_ds": {d: avg([r for r in rs if r["dataset_id"] == d], lambda r: r["val"]["ref_acc"])
                           for d in step5_setup.DATASETS}}
    base = score("current", 21)
    ranking = []
    for variant in VARIANTS:
        s = score(variant, 21)
        diff = {d: (s["acc_ds"][d] - base["acc_ds"][d]) * 100 for d in step5_setup.DATASETS}
        ranking.append({"variant": variant, "passed": all(x >= -1e-9 for x in diff.values()), "diff": diff, **s,
                        "seed42": score(variant, 42)})
    ranking.sort(key=lambda r: (not r["passed"], r["val_floor"], -r["val_acc"]))
    return ranking[0]["variant"], ranking


def report(rows, chosen, ranking):
    wb = Workbook()
    wb.remove(wb.active)

    def pick(variant, sc=None, h=None):
        return [r for r in rows if r["variant"] == variant and sc in (None, r["scenario"]) and h in (None, r["history"])]

    s = Sheet(wb, "핵심 비교", "학습 방식에 따른 Ref 하한", "핵심 비교", [34] + [15] * 9)
    s.note(f"규칙상 선정: {NAME[chosen]}. 하한 = 같은 방식으로 순서만 바꿔 학습한 Ref끼리의 평균 Gap (작을수록 정답지가 안정적).")
    s.note("구분 폭 = 삭제 전 Gap − 하한. 클수록 삭제 흔적과 학습 순서의 흔들림을 구별하기 쉽습니다.")
    s.r += 1
    header = ["학습 방식", "삭제 대상 하한", "삭제 전 Gap", "구분 폭", "Test 하한", "Test 삭제 전 Gap", "Ref Test 정확도",
              "삭제 전 Test 정확도", "Ref 삭제 대상 정확도", "Ref 학습 초"]

    def line(variant, rs):
        f = lambda a, b: avg(rs, lambda r: r[a][b])
        return [NAME[variant], f("forget", "floor"), f("forget", "m0_gap"), f("forget", "m0_gap") - f("forget", "floor"),
                f("test", "floor"), f("test", "m0_gap"), f("test", "ref_acc"), f("test", "orig_acc"),
                f("forget", "ref_acc"), avg(rs, lambda r: r["seconds"])]

    fmts = [None] + [F4] * 8 + [S3]
    s.section("① 전체 16조건 평균", 10)
    s.table(header, [line(v, pick(v)) for v in VARIANTS], fmts)
    n = 2
    for sc in ("S1", "S2"):
        for h in ("early", "late"):
            s.section(f"{'②③④⑤'[n - 2]} {sc} {HIST_NAME[h]} (4조건 평균, 기준 R_{h})", 10)
            s.table(header, [line(v, pick(v, sc, h)) for v in VARIANTS], fmts)
            n += 1

    s = Sheet(wb, "선정", "시드 21 선정 (검증 이미지만)", "선정", [34, 8, 15, 15, 14, 14, 15, 15])
    s.table(["학습 방식", "판정", "21 검증 하한", "21 Ref 검증 정확도", "CIFAR 차이 %p", "SVHN 차이 %p", "42 검증 하한",
             "42 Ref 검증 정확도"],
            [[NAME[r["variant"]], "통과" if r["passed"] else "미달", r["val_floor"], r["val_acc"], r["diff"]["cifar10"],
              r["diff"]["svhn"], r["seed42"]["val_floor"], r["seed42"]["val_acc"]] for r in ranking],
            [None, None, F6, F6, "0.00", "0.00", F6, F6])
    s = Sheet(wb, "조건별", "16조건 × 방식", "조건별", [10, 8, 8, 8, 30] + [14] * 7)
    s.note(f"current 방식의 재학습과 저장된 Step 200 Checkpoint의 최대 확률 차이: "
           f"{max(r['check'] for r in rows if 'check' in r):.2e}")
    s.table(["데이터셋", "시드", "요청", "이력", "학습 방식", "삭제 대상 하한", "하한 최소", "하한 최대", "삭제 전 Gap",
             "Test 하한", "Ref Test 정확도", "삭제 전 Test 정확도"],
            [[DS_NAME[r["dataset_id"]], r["seed"], r["scenario"], HIST_NAME[r["history"]], NAME[r["variant"]],
              r["forget"]["floor"], r["forget"]["floor_min"], r["forget"]["floor_max"], r["forget"]["m0_gap"],
              r["test"]["floor"], r["test"]["ref_acc"], r["test"]["orig_acc"]] for r in rows],
            [None, I0, None, None, None] + [F6] * 7)
    wb.save(OUT_XLSX)
    print("저장:", OUT_XLSX, "| 선정", chosen, "| check", max(r["check"] for r in rows if "check" in r))
    for ws in wb.worksheets[:2]:
        for row in ws.iter_rows():
            vals = [f"{x.value:.4f}" if isinstance(x.value, float) else str(x.value) for x in row if x.value is not None]
            if vals:
                print(" | ".join(vals)[:220])
    for v in list(VARIANTS)[1:]:
        less = sum(r["forget"]["floor"] < next(b["forget"]["floor"] for b in pick("current")
                   if (b["condition"], b["history"]) == (r["condition"], r["history"])) for r in pick(v))
        wide = sum((r["forget"]["m0_gap"] - r["forget"]["floor"]) > next(
            b["forget"]["m0_gap"] - b["forget"]["floor"] for b in pick("current")
            if (b["condition"], b["history"]) == (r["condition"], r["history"])) for r in pick(v))
        print(v, "하한 감소 조건", less, "/16", "구분 폭 증가", wide, "/16")


if __name__ == "__main__":
    main()
