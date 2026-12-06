"""EMA 학습 방식으로 16개 조건 재실험.

  python backend/step5_ema.py → artifacts/step5/ema_results.json, artifacts/step5/ema/<조건>/*.pt,
                                STEP5_13_EMA학습방식_16조건_재실험.xlsx

결과를 보기 전에 정한 설정
  학습: Original(early/late) 과 Ref(r_early/r_late) 모두 기존과 같은 200 Step 에 EMA 0.98 (시작 = Base). 평가는 EMA 가중치.
  M0: EMA Original. M3: 학습 가중치·EMA·Optimizer 를 되돌려 Reference 일정으로 재학습.
  M2, M4 v2 (기본, "EMA 시작"): EMA Original 에서 시작, 기존 절차·설정 그대로, 추가 평균 없음.
  M2, M4 v2 (보조, "평균 이어가기"): Original 의 학습 가중치를 고치며 EMA 를 계속 갱신, EMA 를 출력.
  M4 v2 의 학습률·Step 은 다시 고르지 않음. 기본/보조를 결과로 고르지 않고 둘 다 보고.
  확인: 학습 가중치의 Step 200 = 저장된 기존 Checkpoint, M3 = EMA Ref, 평균 없는 M4 반복문 = unlearn_m4.run,
        삭제 전 모델의 Ref 9개 평균 Gap = STEP5_11 의 값.
"""
import copy
import json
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
from step5_ref_floor import train as floor_train  # noqa: E402
from step5_report import DS_NAME, F4, F6, HIST_NAME, I0, ROOT, S3, Sheet, avg  # noqa: E402
from step5_s2_retain import shuffled_plan  # noqa: E402

history, cnn, improve = A.history, A.cnn, A.improve
RESULTS = G.OUT / "ema_results.json"
CKPT = G.OUT / "ema"
OUT_XLSX = ROOT / "STEP5_13_EMA학습방식_16조건_재실험.xlsx"
DECAY, N_ALT = 0.98, 8
METHODS = ("M0", "M2", "M4 v2", "M3", "M2 이어", "M4 v2 이어")
NAME = {"M0": "M0 삭제 전", "M2": "M2 (EMA 시작)", "M4 v2": "M4 v2 (EMA 시작, 기본)", "M3": "M3 되돌려 재학습",
        "M2 이어": "M2 (평균 이어가기, 보조)", "M4 v2 이어": "M4 v2 (평균 이어가기, 보조)"}


def sync():
    if cnn.DEVICE == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def update(shadow, model):
    for s, p in zip(shadow.parameters(), model.parameters()):
        s.mul_(DECAY).add_(p, alpha=1 - DECAY)


def ema_steps(model, opt, shadow, steps, store):
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for _, ids in steps:
        x, y = store.batch(ids)
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()
        update(shadow, model)
    model.eval()
    shadow.eval()


def train_saved(condition, base_path, batches, store, config, seed, folder):
    """{조건}_step.pt = EMA 가중치, raw_{조건}_step.pt = 학습 가중치 + Optimizer + 난수."""
    steps = history.plan(condition, batches)
    model, opt = history.start_from_base(base_path, config["lr"], seed)
    shadow, done = copy.deepcopy(model), 0
    for stop in history.CHECKPOINT_STEPS:
        ema_steps(model, opt, shadow, steps[done:stop], store)
        done = stop
        history.save_checkpoint(folder / f"raw_{condition}_step{stop:03d}.pt", model, opt, condition, stop, steps[:stop])
        torch.save({"model": shadow.state_dict()}, folder / f"{condition}_step{stop:03d}.pt")
    return model, shadow


def replay(h, folder, base_path, batches, store, config, seed):
    sync()
    started = time.perf_counter()
    if h == "early":
        model, opt = history.start_from_base(base_path, config["lr"], seed)
        shadow, steps, restored = copy.deepcopy(model), history.plan("r_early", batches), 0
    else:
        restored = len(batches["B_core"])
        model, opt, _ = history.load_checkpoint(folder / f"raw_late_step{restored:03d}.pt", config["lr"])
        shadow = history.load_model(folder / f"late_step{restored:03d}.pt")
        steps = history.plan("r_late", batches)[restored:]
    ema_steps(model, opt, shadow, steps, store)
    sync()
    return shadow, {"updates": len(steps), "seconds": time.perf_counter() - started}


def continued(raw_path, ema_path, steps, lr, wd, layers, seed, store, check, setting, m, averaging=True):
    """학습 가중치를 고치며 EMA 를 이어감. averaging=False 면 unlearn_m4 의 증류 없는 경로와 같음(확인용)."""
    sync()
    started = time.perf_counter()
    model, _ = history.start_from_base(raw_path, lr, seed)
    opt = torch.optim.Adam(improve.trainable_parameters(model, layers), lr=lr, weight_decay=wd)
    out = history.load_model(ema_path) if averaging else model
    loss_fn = nn.CrossEntropyLoss()
    best, waited, done = {"loss": None, "state": None}, 0, 0
    for i, ids in enumerate(steps, start=1):
        model.train()
        x, y = store.batch(ids)
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()
        done = i
        if averaging:
            update(out, model)
        if setting and setting["loss_check"] and (i % m["check_every"] == 0 or i == len(steps)):
            vl = unlearn_m4._val_loss(out, *check)
            if best["loss"] is None or vl < best["loss"]:
                best, waited = {"loss": vl, "state": copy.deepcopy(out.state_dict())}, 0
            else:
                waited += 1
            if waited >= m["patience"]:
                break
    if setting and setting["select"] == "min_loss" and best["state"] is not None:
        out.load_state_dict(best["state"])
    out.eval()
    for p in out.parameters():
        p.requires_grad_(True)
    sync()
    return out, {"updates": done, "seconds": time.perf_counter() - started}


def main():
    started = time.perf_counter()
    rows, checks = [], {"raw": [], "m3": [], "loop": [], "floor": []}
    floor = {(r["condition"], r["history"], r["variant"]): r
             for r in json.loads((G.OUT / "ref_floor_results.json").read_text())["rows"]}
    m = unlearn_m4.m4_config({})
    with A.app.app_context():
        for key, c in step5_setup.load_setup()["conditions"].items():
            e = A.db.session.get(A.Experiment, c["experiment_id"])
            v = A.experiment_context_values(e)
            config, out = v["config"], A.experiment_dir(e.experiment_id)
            old = out / "checkpoints"
            folder = CKPT / key
            folder.mkdir(parents=True, exist_ok=True)
            ctx = A.build_context(v)
            batches = dict(np.load(out / "batches.npz"))
            store, seed = ctx["store"], config["seed"]
            val_ids, val_labels_all, val_imgs_all = ctx["validation"]
            check_idx, score = unlearn_m4.split_validation(val_ids, val_labels_all, seed, m["val_check_size"])
            val_imgs, val_labels = val_imgs_all[score], np.asarray(val_labels_all)[score]
            check = (cnn.to_tensor(val_imgs_all[check_idx]).to(cnn.DEVICE),
                     torch.tensor(np.asarray(val_labels_all)[check_idx], dtype=torch.long).to(cnn.DEVICE))
            ev = lambda model: G.cnn_eval_probs(model, ctx, val_imgs)
            ema, seconds = {}, {}
            for name in ("early", "late", "r_early", "r_late"):
                sync()
                t = time.perf_counter()
                raw, shadow = train_saved(name, ctx["base_path"], batches, store, config, seed, folder)
                sync()
                seconds[name] = time.perf_counter() - t
                a, b = ev(raw), ev(history.load_model(old / f"{name}_step{G.FINAL:03d}.pt"))
                checks["raw"].append(max(float(np.abs(a[s] - b[s]).max()) for s in a))
                ema[name] = ev(shadow)
            for h in ("early", "late"):
                ref_name = history.REFERENCE_OF[h]
                ref, m0 = ema[ref_name], ema[h]
                refs = [ref] + [ev(floor_train(ctx["base_path"],
                                               shuffled_plan(ref_name, batches, np.random.default_rng(seed + 100 + k)),
                                               store, config, seed, "ema")) for k in range(N_ALT)]
                ema_path = folder / f"{h}_step{G.FINAL:03d}.pt"
                raw_path = folder / f"raw_{h}_step{G.FINAL:03d}.pt"
                setting = m[h]

                def add(name, probs, cost):
                    row = G.metrics(ctx, probs, ref, m0, "orig" if name == "M0" else "del", val_labels, ref["val"])
                    row.update({"condition": key, "dataset_id": c["dataset_id"], "seed": c["seed"],
                                "scenario": c["scenario"], "history": h, "method": name, **cost,
                                "gap9": float(np.mean([history.mean_gap(probs["forget"], r["forget"]) for r in refs])),
                                "test_gap": history.mean_gap(probs["test"], ref["test"]),
                                "floor": floor[key, h, "ema"]["forget"]["floor"]})
                    rows.append(row)

                add("M0", m0, {"updates": 0, "seconds": 0.0})
                checks["floor"].append(abs(rows[-1]["gap9"] - floor[key, h, "ema"]["forget"]["m0_gap"]))
                sync()
                t = time.perf_counter()
                model, cst = improve.fine_tune(ema_path, batches, store, config, seed, ctx["validation"])
                sync()
                add("M2", ev(model), {"updates": cst["gradient_updates"], "seconds": time.perf_counter() - t})
                model, cst = unlearn_m4.run(ema_path, h, batches, store, ctx["episode_ids"], ctx["validation"], config, seed)
                add("M4 v2", ev(model), {"updates": cst["gradient_updates"], "seconds": cst["seconds"]})
                model, cost = replay(h, folder, ctx["base_path"], batches, store, config, seed)
                p = ev(model)
                checks["m3"].append(max(float(np.abs(p[s] - ref[s]).max()) for s in p))
                add("M3", p, cost)
                size = int(config["batch_size"])
                m2_steps = improve.retain_batches(batches, store, {"batch_size": size, "ft_steps": int(config["ft_steps"])},
                                                  seed, "random")
                model, cost = continued(raw_path, ema_path, m2_steps, config["ft_lr"], 0.0, "all", seed, store, None, None, m)
                add("M2 이어", ev(model), cost)
                m4_steps = improve.retain_batches(batches, store, {"batch_size": size, "ft_steps": setting["max_steps"]},
                                                  seed, m["retain"])
                args = (m4_steps, setting["lr"], m["weight_decay"], m["layers"], seed, store, check, setting, m)
                model, cost = continued(raw_path, ema_path, *args)
                add("M4 v2 이어", ev(model), cost)
                plain, _ = continued(ema_path, ema_path, *args, averaging=False)
                same, _ = unlearn_m4.run(ema_path, h, batches, store, ctx["episode_ids"], ctx["validation"], config, seed)
                a, b = ev(plain), ev(same)
                checks["loop"].append(max(float(np.abs(a[s] - b[s]).max()) for s in a))
            print(key, "완료", f"{time.perf_counter() - started:.0f}s", flush=True)
    worst = {k: max(x) for k, x in checks.items()}
    RESULTS.write_text(json.dumps({"rows": rows, "checks": worst}, ensure_ascii=False,
                                  default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    report(rows, worst, floor)


def report(rows, worst, floor):
    old = {(r["condition"], r["history"], r["method"]): r
           for r in json.loads((G.OUT / "hwkd_results.json").read_text())["rows"]}
    wb = Workbook()
    wb.remove(wb.active)

    def pick(method, sc=None, h=None, seed=None):
        return [r for r in rows if r["method"] == method and sc in (None, r["scenario"]) and h in (None, r["history"])
                and seed in (None, r["seed"])]

    groups = [("① 전체 16조건", None, None), ("② S1 Early", "S1", "early"), ("③ S1 Late", "S1", "late"),
              ("④ S2 Early", "S2", "early"), ("⑤ S2 Late", "S2", "late"), ("⑥ S1 전체", "S1", None),
              ("⑦ S2 전체", "S2", None)]
    header = ["방법", "Forget Gap", "Ref 9개 평균 Gap", "Test Gap", "Test 정확도", "삭제 대상 정확도", "0.5와 거리",
              "시드21 Gap", "시드42 Gap", "평균 갱신", "평균 초"]
    fmts = [None] + [F4] * 8 + ["0.0", S3]

    def line(method, sc, h):
        rs = pick(method, sc, h)
        return [NAME[method], avg(rs, lambda r: r["cnn"]["gap"]["forget"]), avg(rs, lambda r: r["gap9"]),
                avg(rs, lambda r: r["test_gap"]), avg(rs, lambda r: r["cnn"]["acc"]["test"]),
                avg(rs, lambda r: r["cnn"]["acc"]["forget"]), avg(rs, lambda r: abs(r["cnn"]["mia_auc"] - 0.5)),
                avg(pick(method, sc, h, 21), lambda r: r["cnn"]["gap"]["forget"]),
                avg(pick(method, sc, h, 42), lambda r: r["cnn"]["gap"]["forget"]),
                avg(rs, lambda r: r["updates"]), avg(rs, lambda r: r["seconds"])]

    s = Sheet(wb, "핵심 비교", "EMA 학습 방식: 16조건 재실험", "핵심 비교", [34] + [14] * 10)
    s.note("Original과 Ref를 모두 EMA 0.98로 학습했습니다. 기존 방식 결과와는 Ref가 다릅니다. Gap은 작을수록 좋습니다.")
    s.note("초는 한 번 측정한 값입니다. '하한'은 순서만 다른 EMA Ref끼리의 Gap(STEP5_11)이며 'Ref 9개 평균 Gap'과 비교합니다.")
    s.r += 1
    for title, sc, h in groups:
        rs = pick("M0", sc, h)
        s.section(f"{title}    하한 {avg(rs, lambda r: r['floor']):.4f}", 11)
        s.table(header, [line(x, sc, h) for x in METHODS], fmts)

    s = Sheet(wb, "기존 방식 비교", "같은 방법의 기존 방식 vs EMA 방식", "기존 방식 비교", [22] + [15] * 10)
    s.note("두 방식은 각자의 Ref와 비교한 값입니다. '삭제 전 대비 감소' = 1 − 방법 Gap / 삭제 전 Gap.")
    s.r += 1
    for title, sc, h in groups:
        s.section(title, 11)
        out = []
        for method in ("M0", "M2", "M4 v2", "M3"):
            a = [old[r["condition"], r["history"], method] for r in pick(method, sc, h)]
            b = pick(method, sc, h)
            m0a = avg([old[r["condition"], r["history"], "M0"] for r in b], lambda r: r["cnn"]["gap"]["forget"])
            m0b = avg(pick("M0", sc, h), lambda r: r["cnn"]["gap"]["forget"])
            ga, gb = avg(a, lambda r: r["cnn"]["gap"]["forget"]), avg(b, lambda r: r["cnn"]["gap"]["forget"])
            out.append([method, ga, gb, 1 - ga / m0a, 1 - gb / m0b, avg(a, lambda r: r["cnn"]["acc"]["test"]),
                        avg(b, lambda r: r["cnn"]["acc"]["test"]),
                        avg(a, lambda r: abs(r["cnn"]["mia_auc"] - 0.5)), avg(b, lambda r: abs(r["cnn"]["mia_auc"] - 0.5)),
                        avg([floor[r["condition"], r["history"], "current"] for r in b], lambda r: r["forget"]["floor"]),
                        avg(b, lambda r: r["floor"])])
        s.table(["방법", "Gap 기존", "Gap EMA", "삭제 전 대비 감소 기존", "삭제 전 대비 감소 EMA", "Test 정확도 기존",
                 "Test 정확도 EMA", "0.5와 거리 기존", "0.5와 거리 EMA", "하한 기존", "하한 EMA"], out,
                [None, F4, F4, "0.0%", "0.0%", F4, F4, F4, F4, F4, F4])

    s = Sheet(wb, "조건별", "16조건 × 방법", "조건별", [10, 8, 8, 8, 30] + [14] * 8)
    s.note("확인(최대 차이): " + ", ".join(f"{k} {v:.2e}" for k, v in worst.items()))
    s.table(["데이터셋", "시드", "요청", "이력", "방법", "Forget Gap", "Ref 9개 평균 Gap", "하한", "Test 정확도",
             "검증 Gap", "검증 정확도", "갱신", "초"],
            [[DS_NAME[r["dataset_id"]], r["seed"], r["scenario"], HIST_NAME[r["history"]], NAME[r["method"]],
              r["cnn"]["gap"]["forget"], r["gap9"], r["floor"], r["cnn"]["acc"]["test"], r["cnn"]["val_gap"],
              r["cnn"]["val_acc"], r["updates"], r["seconds"]] for r in rows],
            [None, I0, None, None, None] + [F6] * 6 + [I0, S3])
    wb.save(OUT_XLSX)

    print("checks", worst)
    for ws in wb.worksheets[:2]:
        print("=====", ws.title)
        for row in ws.iter_rows():
            vals = [f"{x.value:.4f}" if isinstance(x.value, float) else str(x.value) for x in row if x.value is not None]
            if vals:
                print(" | ".join(vals)[:230])
    base = pick("M0")
    for method in METHODS[1:]:
        rs = pick(method)
        k = lambda r: (r["condition"], r["history"])
        b0 = {k(r): r for r in base}
        print(method, "삭제 전보다 Gap 작은 조건", sum(r["cnn"]["gap"]["forget"] < b0[k(r)]["cnn"]["gap"]["forget"] for r in rs), "/ 16")


if __name__ == "__main__":
    main()
