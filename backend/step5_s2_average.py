"""S2 실험: 언러닝 모델의 흔들림을 평균으로 줄이기.

  python backend/step5_s2_average.py → artifacts/step5/s2_average_results.json, STEP5_12_S2_평균화_실험결과.xlsx

결과를 보기 전에 정한 설정
  대상: S2 8개 실행 (데이터셋 2 × 시드 2 × early/late). Original 과 Ref 는 그대로, 언러닝 단계만 바꿈.
  강도: A = M4 v2 그대로, B = lr 3e-4 × 100 Step (late 는 A 와 같아 생략), C = lr 1e-3 × 100 Step
  합치기: single / ema (매 Step 지수이동평균 0.95, 시작 = Original, 최저손실 선택 없음) / cosine (학습률 cosine 감소)
          / wavg4, wavg8 (유지 배치 추첨이 다른 언러닝 모델의 가중치 평균) / ens4, ens8 (같은 모델들의 예측 확률 평균)
  선정: early / late 따로, 시드 21 검증 채점용 1,000장. 두 데이터셋 모두 검증 정확도가 M4 v2 이상인 후보 중
        저장된 Ref 와의 검증 Gap 최소. 시드 42 는 확인만.
  유지 배치: 첫 모델은 M4 v2 의 고정 배치, 나머지 모델은 B_core 에서 모델마다 새로 뽑음.
        (첫 실행은 seed 만 바꿔 모델들이 같거나 절반만 달랐음 → artifacts/step5/backup_s2_average_bug)
  확인: A single 은 unlearn_m4.run (M4 v2) 과 확률이 같아야 함.
"""
import copy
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
from step5_s2_retain import train_ref  # noqa: E402

history, cnn, improve = A.history, A.cnn, A.improve
RESULTS = G.OUT / "s2_average_results.json"
OUT_XLSX = ROOT / "STEP5_12_S2_평균화_실험결과.xlsx"
STRENGTH = {"A": None, "B": (3e-4, 100), "C": (1e-3, 100)}
S_NAME = {"A": "M4 v2 강도", "B": "3e-4×100", "C": "1e-3×100"}
COMBINE = ("single", "ema", "cosine", "wavg4", "wavg8", "ens4", "ens8")
C_NAME = {"single": "단일", "ema": "가중치 이동평균", "cosine": "학습률 낮추기", "wavg4": "4개 가중치 평균",
          "wavg8": "8개 가중치 평균", "ens4": "4개 예측 평균", "ens8": "8개 예측 평균"}
BASE, EMA, N_ALT = "A|single", 0.95, 8
SUBSETS = ("forget", "test", "val")


def label(name):
    if name in ("M0", "M3"):
        return {"M0": "M0 (삭제 전)", "M3": "M3 (되돌려 재학습)"}[name]
    if name == BASE:
        return "M4 v2 (현재)"
    s, c = name.split("|")
    return f"{S_NAME[s]}, {C_NAME[c]}"


def member(orig_path, setting, m, batches, store, episode, check, config, k, mode):
    """unlearn_m4.run 의 증류 없는 경로와 같은 절차. k 는 유지 배치 추첨만 바꿉니다 (k=0 이 원래 추첨)."""
    seed = config["seed"]
    bseed = seed if k == 0 else seed + 1000 + k
    model, _ = history.start_from_base(orig_path, setting["lr"], seed)
    opt = torch.optim.Adam(improve.trainable_parameters(model, m["layers"]), lr=setting["lr"],
                           weight_decay=m["weight_decay"])
    n = setting["max_steps"]
    size = int(config["batch_size"])
    if k == 0:
        steps = improve.retain_batches(batches, store, {"batch_size": size, "ft_steps": n}, bseed, "random")
    else:  # "random" 은 고정된 순서라 seed 를 바꿔도 같음 → B_core 에서 모델마다 새로 뽑음
        pool = np.array(sorted({str(x) for x in batches["B_core"].ravel()} - episode))
        steps = np.random.default_rng(bseed).choice(pool, n * size, replace=False).reshape(n, size)
    assert not {str(x) for x in steps.ravel()} & episode, "삭제 대상이 유지 배치에 들어감"
    shadow = copy.deepcopy(model) if mode == "ema" else None
    best, waited, done = {"loss": None, "state": None}, 0, 0
    loss_fn = nn.CrossEntropyLoss()
    for i, ids in enumerate(steps, start=1):
        model.train()
        if mode == "cosine":
            for g in opt.param_groups:
                g["lr"] = setting["lr"] * 0.5 * (1 + math.cos(math.pi * (i - 1) / n))
        x, y = store.batch(ids)
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()
        done = i
        if shadow is not None:
            with torch.no_grad():
                for a, b in zip(shadow.parameters(), model.parameters()):
                    a.mul_(EMA).add_(b, alpha=1 - EMA)
        elif setting["loss_check"] and (i % m["check_every"] == 0 or i == n):
            vl = unlearn_m4._val_loss(model, *check)
            if best["loss"] is None or vl < best["loss"]:
                best, waited = {"loss": vl, "state": copy.deepcopy(model.state_dict())}, 0
            else:
                waited += 1
            if waited >= m["patience"]:
                break
    if shadow is not None:
        model = shadow
    elif setting["select"] == "min_loss" and best["state"] is not None:
        model.load_state_dict(best["state"])
    model.eval()
    return model, done


def sync():
    if cnn.DEVICE == "cuda":
        torch.cuda.synchronize()


def main():
    started = time.perf_counter()
    rows, ideals, checks = [], [], []
    m = unlearn_m4.m4_config({})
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
            episode = {str(x) for x in ctx["episode_ids"]}
            val_ids, val_labels_all, val_imgs_all = ctx["validation"]
            check_idx, score = unlearn_m4.split_validation(val_ids, val_labels_all, config["seed"],
                                                           m["val_check_size"])
            val_imgs, val_labels = val_imgs_all[score], np.asarray(val_labels_all)[score]
            check = (cnn.to_tensor(val_imgs_all[check_idx]).to(cnn.DEVICE),
                     torch.tensor(np.asarray(val_labels_all)[check_idx], dtype=torch.long).to(cnn.DEVICE))
            labels = {"forget": np.asarray(ctx["subsets"]["forget"][1]),
                      "test": np.asarray(ctx["subsets"]["test"][1]), "val": val_labels}
            for h in ("early", "late"):
                ref_name = history.REFERENCE_OF[h]
                orig_path = ckpt / f"{h}_step{G.FINAL:03d}.pt"
                ev = lambda model: G.cnn_eval_probs(model, ctx, val_imgs)
                m0 = ev(history.load_model(orig_path))
                ref = ev(history.load_model(ckpt / f"{ref_name}_step{G.FINAL:03d}.pt"))
                alts = [ev(train_ref(ctx["base_path"], ref_name, batches, store, config, config["seed"],
                                     np.random.default_rng(config["seed"] + 100 + k))) for k in range(N_ALT)]
                refs = [ref] + alts
                center = {s: np.mean([a[s] for a in alts], axis=0) for s in SUBSETS}
                ideals.append({"condition": key, "history": h, "seed": c["seed"],
                               **{s: {"pair": float(np.mean([history.mean_gap(a[s], b[s]) for i, a in enumerate(refs)
                                                            for b in refs[i + 1:]])),
                                      "single": float(np.mean([history.mean_gap(a[s], ref[s]) for a in alts])),
                                      "center": history.mean_gap(center[s], ref[s])} for s in ("forget", "test")}})

                def add(name, probs, updates, seconds, models):
                    row = {"condition": key, "dataset_id": c["dataset_id"], "seed": c["seed"], "history": h,
                           "method": name, "updates": updates, "seconds": seconds, "models": models}
                    for s in SUBSETS:
                        row[s] = {"gap": history.mean_gap(probs[s], ref[s]),
                                  "gap_refs": float(np.mean([history.mean_gap(probs[s], r[s]) for r in refs])),
                                  "acc": history.accuracy(probs[s], labels[s])}
                    bank = "orig" if name == "M0" else "del"
                    full = G.metrics(ctx, probs, ref, m0, bank, val_labels, ref["val"])
                    row["mia"] = full["cnn"]["mia_auc"]
                    assert abs(full["cnn"]["gap"]["forget"] - row["forget"]["gap"]) < 1e-9
                    rows.append(row)

                add("M0", m0, 0, 0.0, 1)
                model, cst = history.rollback_replay(h, ckpt, ctx["base_path"], batches, store, config, config["seed"])
                add("M3", ev(model), cst["gradient_updates"], cst["seconds"], 1)
                for sname, strong in STRENGTH.items():
                    if h == "late" and sname == "B":
                        continue
                    setting = m[h] if strong is None else \
                        {"lr": strong[0], "max_steps": strong[1], "loss_check": False, "select": "last"}

                    def run_one(k, mode):
                        sync()
                        t = time.perf_counter()
                        model, done = member(orig_path, setting, m, batches, store, episode, check, config, k, mode)
                        sync()
                        return model, done, time.perf_counter() - t

                    members = [run_one(k, "single") for k in range(8)]
                    probs = [ev(x[0]) for x in members]
                    for other in probs[1:]:  # 평균할 모델들은 실제로 서로 달라야 함
                        assert np.abs(other["forget"] - probs[0]["forget"]).max() > 0
                    if sname == "A":
                        model, _ = unlearn_m4.run(orig_path, h, batches, store, ctx["episode_ids"], ctx["validation"],
                                                  config, config["seed"])
                        real = ev(model)
                        checks.append(max(float(np.abs(real[s] - probs[0][s]).max()) for s in SUBSETS))
                    add(f"{sname}|single", probs[0], members[0][1], members[0][2], 1)
                    for mode in ("ema", "cosine"):
                        model, done, sec = run_one(0, mode)
                        add(f"{sname}|{mode}", ev(model), done, sec, 1)
                    for k in (4, 8):
                        ups, sec = sum(x[1] for x in members[:k]), sum(x[2] for x in members[:k])
                        avg_model = copy.deepcopy(members[0][0])
                        states = [x[0].state_dict() for x in members[:k]]
                        merged = {}
                        for n, first in states[0].items():
                            if first.is_floating_point():
                                merged[n] = torch.stack([s[n] for s in states]).mean(0)
                            else:  # 학습되지 않는 정수 버퍼는 모두 같아야 함
                                assert all(torch.equal(s[n], first) for s in states), n
                                merged[n] = first
                        avg_model.load_state_dict(merged)
                        avg_model.eval()
                        add(f"{sname}|wavg{k}", ev(avg_model), ups, sec, 1)
                        add(f"{sname}|ens{k}", {s: np.mean([p[s] for p in probs[:k]], axis=0) for s in probs[0]},
                            ups, sec, k)
            print(key, "완료", f"{time.perf_counter() - started:.0f}s", flush=True)
    chosen, ranking = select(rows)
    RESULTS.write_text(json.dumps({"rows": rows, "ideals": ideals, "chosen": chosen, "ranking": ranking,
                                   "check": max(checks)}, ensure_ascii=False,
                                  default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    report(rows, ideals, chosen, ranking, max(checks))


def select(rows):
    chosen, ranking = {}, {}
    for h in ("early", "late"):
        names = list(dict.fromkeys(r["method"] for r in rows if r["history"] == h and "|" in r["method"]))

        def score(name, seed):
            rs = [r for r in rows if r["method"] == name and r["history"] == h and r["seed"] == seed]
            return {"val_gap": avg(rs, lambda r: r["val"]["gap"]), "val_acc": avg(rs, lambda r: r["val"]["acc"]),
                    "acc_ds": {d: avg([r for r in rs if r["dataset_id"] == d], lambda r: r["val"]["acc"])
                               for d in step5_setup.DATASETS}}

        base = score(BASE, 21)
        out = []
        for name in names:
            s = score(name, 21)
            diff = {d: (s["acc_ds"][d] - base["acc_ds"][d]) * 100 for d in step5_setup.DATASETS}
            out.append({"method": name, "passed": all(x >= -1e-9 for x in diff.values()), "diff": diff, **s,
                        "seed42": score(name, 42)})
        out.sort(key=lambda r: (not r["passed"], r["val_gap"], -r["val_acc"]))
        chosen[h], ranking[h] = out[0]["method"], out
    return chosen, ranking


def report(rows, ideals, chosen, ranking, check):
    wb = Workbook()
    wb.remove(wb.active)

    def pick(name, h, seed=None):
        return [r for r in rows if r["method"] == name and r["history"] == h and seed in (None, r["seed"])]

    header = ["방법", "Forget Gap", "Ref 9개 평균 Gap", "Test Gap", "Test 정확도", "삭제 대상 정확도", "0.5와 거리",
              "시드21 Gap", "시드42 Gap", "총 갱신", "총 초", "추론에 쓰는 모델 수"]
    fmts = [None] + [F4] * 8 + ["0", S3, "0"]

    def line(name, h):
        rs = pick(name, h)
        return [label(name), avg(rs, lambda r: r["forget"]["gap"]), avg(rs, lambda r: r["forget"]["gap_refs"]),
                avg(rs, lambda r: r["test"]["gap"]), avg(rs, lambda r: r["test"]["acc"]),
                avg(rs, lambda r: r["forget"]["acc"]), avg(rs, lambda r: abs(r["mia"] - 0.5)),
                avg(pick(name, h, 21), lambda r: r["forget"]["gap"]),
                avg(pick(name, h, 42), lambda r: r["forget"]["gap"]), avg(rs, lambda r: r["updates"]),
                avg(rs, lambda r: r["seconds"]), rs[0]["models"]]

    s = Sheet(wb, "핵심 비교", "S2: 평균으로 흔들림 줄이기", "핵심 비교", [36] + [13] * 11)
    s.note(f"시드 21 검증 자료로 선정: Early = {label(chosen['early'])} / Late = {label(chosen['late'])}")
    s.note("첫 실행에서 평균할 모델들의 유지 배치가 같았던 오류를 고쳐 다시 실행한 결과입니다. 후보와 선정 규칙은 같습니다.")
    s.note("Gap은 작을수록 좋습니다. 초는 가중치·예측을 합치는 시간을 뺀 언러닝 갱신 시간입니다.")
    s.r += 1
    for h in ("early", "late"):
        names = ["M0", BASE] + ([chosen[h]] if chosen[h] != BASE else []) + ["M3"]
        s.section(f"{HIST_NAME[h]}: 요약 (S2 4개 실행 평균)", 12)
        s.table(header, [line(n, h) for n in names], fmts)
        ideal = [i for i in ideals if i["history"] == h]
        s.section(f"{HIST_NAME[h]}: 기준선 (삭제 대상 Gap)", 12)
        s.table(["기준", "원래 Ref와의 Gap", "원래 Ref와의 Test Gap"],
                [["순서만 다른 Ref 1개", avg(ideal, lambda i: i["forget"]["single"]), avg(ideal, lambda i: i["test"]["single"])],
                 ["순서만 다른 Ref 8개의 예측 평균 (참고용 이상값)", avg(ideal, lambda i: i["forget"]["center"]),
                  avg(ideal, lambda i: i["test"]["center"])]], [None, F4, F4])
        s.section(f"{HIST_NAME[h]}: 전체 후보", 12)
        s.table(header, [line(r["method"], h) for r in ranking[h]], fmts)
    s = Sheet(wb, "선정", "시드 21 선정 (검증 자료)", "선정", [8, 36, 8, 14, 15, 14, 14, 14])
    s.table(["이력", "방법", "판정", "21 검증 Gap", "21 검증 정확도", "CIFAR 차이 %p", "SVHN 차이 %p", "42 검증 Gap"],
            [[HIST_NAME[h], label(r["method"]), "통과" if r["passed"] else "미달", r["val_gap"], r["val_acc"],
              r["diff"]["cifar10"], r["diff"]["svhn"], r["seed42"]["val_gap"]] for h in ranking for r in ranking[h]],
            [None, None, None, F6, F6, "0.00", "0.00", F6])
    s = Sheet(wb, "조건별", "S2 8개 실행", "조건별", [10, 8, 8, 36] + [14] * 5)
    s.note(f"A 단일과 unlearn_m4.run (M4 v2)의 최대 확률 차이: {check:.2e}")
    s.table(["데이터셋", "시드", "이력", "방법", "Forget Gap", "Ref 9개 평균 Gap", "Test Gap", "Test 정확도", "총 갱신"],
            [[DS_NAME[r["dataset_id"]], r["seed"], HIST_NAME[r["history"]], label(r["method"]), r["forget"]["gap"],
              r["forget"]["gap_refs"], r["test"]["gap"], r["test"]["acc"], r["updates"]] for r in rows],
            [None, I0, None, None, F6, F6, F6, F6, I0])
    wb.save(OUT_XLSX)
    print("저장:", OUT_XLSX, "| check", check, "| 선정", {h: label(n) for h, n in chosen.items()})
    for h in ("early", "late"):
        ideal = [i for i in ideals if i["history"] == h]
        print("=====", h, "기준선 forget pair/single/center",
              [round(avg(ideal, lambda i: i["forget"][k]), 4) for k in ("pair", "single", "center")])
        print("방법 | gap | gap9 | testgap | testacc | Facc | mia | g21 | g42 | upd | sec | models | passed")
        passed = {r["method"]: r["passed"] for r in ranking[h]}
        for n in ["M0", "M3"] + [r["method"] for r in ranking[h]]:
            x = line(n, h)
            print(" | ".join(f"{a:.4f}" if isinstance(a, float) else str(a) for a in x), "|", passed.get(n, ""))
        names = chosen[h]
        better = sum(a["forget"]["gap"] < b["forget"]["gap"] for a, b in zip(pick(names, h), pick(BASE, h)))
        print("선정이 M4 v2보다 나은 실행", better, "/ 4")


if __name__ == "__main__":
    main()
