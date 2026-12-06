"""EMA 학습 + 재학습 EMA 에 Base / 이력 teacher 증류를 더함.

  python backend/step5_ema_kd.py → artifacts/step5/ema_kd_results.json, STEP5_16_EMA_증류_실험결과.xlsx

결과를 보기 전에 정한 설정
  바탕: STEP5_15 의 재학습 EMA 설정 (Early 0.98 / lr 2.5e-5 / 50, Late 0.95 / lr 1e-4 / 100, EMA 에서 시작).
        Late 설정은 STEP5_15 에서 정확도 기준 미달이었음.
  증류: loss = CE(retain) + β T² KL(teacher^T ‖ model^T) (삭제 대상 배치, 매 Step). 출력은 평균 가중치.
  후보: teacher {hist: 삭제 대상 첫 학습 직전 EMA Checkpoint, histw: hist + 이미지별 가중치(delta_rec, α 0.5),
        base} × β {0.03, 0.1, 0.3, 0.6, 1} × T {1, 4} = early / late 각 30개.
  선정: early / late 따로, 시드 21 검증 채점용 1,000장. 두 데이터셋 모두 평균 검증 정확도가 EMA용 M4 v2(STEP5_14)
        이상인 후보 중 검증 Gap 최소. 통과 후보가 없으면 EMA용 M4 v2 유지 (검증 Gap 최소 후보는 참고로만 표시).
  확인: 평균 비율 0 이면 unlearn_m4.run 의 증류와 같아야 함. β = 0 은 STEP5_15 의 재학습 EMA 와 같아야 함.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from openpyxl import Workbook

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app as A  # noqa: E402
import step5_ema as E  # noqa: E402
import step5_ga as G  # noqa: E402
import step5_setup  # noqa: E402
import unlearn_m4  # noqa: E402
from step5_ema_unlearn import Context  # noqa: E402
from step5_ref_floor import train as floor_train  # noqa: E402
from step5_report import DS_NAME, F4, F6, HIST_NAME, I0, ROOT, S3, Sheet, avg  # noqa: E402
from step5_s2_retain import shuffled_plan  # noqa: E402

history, cnn, improve = A.history, A.cnn, A.improve
RESULTS = G.OUT / "ema_kd_results.json"
OUT_XLSX = ROOT / "STEP5_16_EMA_증류_실험결과.xlsx"
BASE = {"early": (0.98, 2.5e-5, 50), "late": (0.95, 1e-4, 100)}
TEACHERS, BETAS, TEMPS = ("hist", "histw", "base"), (0.03, 0.1, 0.3, 0.6, 1.0), (1.0, 4.0)
T_NAME = {"hist": "이력 선생님", "histw": "이력 선생님 + 이미지 가중치", "base": "Base 선생님"}


def label(name):
    t, b, temp = name.split("|")
    return f"{T_NAME[t]}, β {b}, T {temp}"


def kd_config(t, beta, temp):
    return {"weight": beta, "temperature": temp, "scope": "all", "batch_size": 50, "every": 1, "alpha": 0.5,
            "teacher": "base" if t == "base" else "pre_exposure",
            "weighting": "delta_rec" if t == "histw" else "none"}


def run_kd(x, h, kd, decay, lr, n, source="orig", teacher_file=None, setting_name=None):
    """EMA Original(또는 Ref)에서 시작해 증류를 더한 재학습. 선생님과 가중치는 항상 h 의 학습 이력으로 정합니다."""
    E.sync()
    started = E.time.perf_counter()
    orig_path = x.path(h)
    start_path = orig_path if source == "orig" else x.path(history.REFERENCE_OF[h])
    model, _ = history.start_from_base(start_path, lr, x.seed)
    out = history.load_model(start_path)
    opt = torch.optim.Adam(improve.trainable_parameters(model, x.m["layers"]), lr=lr, weight_decay=x.m["weight_decay"])
    steps = improve.retain_batches(x.batches, x.store, {"batch_size": int(x.config["batch_size"]), "ft_steps": n},
                                   x.seed, "random")
    ep = np.array(sorted(str(s) for s in x.ctx["episode_ids"]))
    size, temp = kd["batch_size"], float(kd["temperature"])
    if kd["weight"] > 0:
        rng = np.random.default_rng(x.seed + 11)
        every = int(kd.get("every", 1))
        used = len(range(0, n, every))  # 삭제 대상 배치를 쓰는 Step 수
        order = np.concatenate([rng.permutation(ep) for _ in range(-(-used * size // len(ep)))])[:used * size]
        forget_steps = order.reshape(-1, size)
        teacher_step = 0
        if kd["teacher"] == "pre_exposure":
            teacher_step = unlearn_m4.pre_exposure_step(h, x.batches, x.ctx["episode_ids"])
            path = orig_path.parent / f"{h}_step{teacher_step:03d}.pt"
        else:
            path = x.ctx["base_path"]
        if teacher_file is not None:  # 다른 이력의 Checkpoint 를 teacher 로
            path, teacher_step = teacher_file, None
        teacher, raw = history.load_model(path), []
        with torch.no_grad():
            for j in range(0, len(ep), size):
                raw.append(teacher(x.store.batch(ep[j:j + size])[0]))
            target = torch.cat([nn.functional.log_softmax(r / temp, dim=1) for r in raw])
        weights = None
        if kd["weighting"] != "none":
            w, _ = unlearn_m4.history_weights(orig_path, h, x.batches, x.store, ep, kd,
                                              pre_logits=raw if teacher_file is None else None,
                                              pre_step_known=teacher_step, start_model=history.load_model(orig_path))
            weights = torch.tensor(w, dtype=torch.float32).to(cnn.DEVICE)
        row_of = {s: j for j, s in enumerate(ep)}
    E.DECAY = decay
    setting = x.m[setting_name or h]
    loss_fn = nn.CrossEntropyLoss()
    best, waited, done = {"loss": None, "state": None}, 0, 0
    for i, ids in enumerate(steps, start=1):
        model.train()
        xb, y = x.store.batch(ids)
        opt.zero_grad()
        loss = loss_fn(model(xb), y)
        if kd["weight"] > 0 and (i - 1) % every == 0:
            ids_f = forget_steps[(i - 1) // every]
            logp = nn.functional.log_softmax(model(x.store.batch(ids_f)[0]) / temp, dim=1)
            t = target[[row_of[s] for s in ids_f]]
            if weights is None:
                kl = nn.functional.kl_div(logp, t, reduction="batchmean", log_target=True)
            else:
                each = nn.functional.kl_div(logp, t, reduction="none", log_target=True).sum(dim=1)
                kl = (weights[[row_of[s] for s in ids_f]] * each).mean()
            loss = loss + kd["weight"] * temp ** 2 * kl
        loss.backward()
        opt.step()
        done = i
        E.update(out, model)
        if setting["loss_check"] and (i % x.m["check_every"] == 0 or i == len(steps)):
            vl = unlearn_m4._val_loss(out, *x.check)
            if best["loss"] is None or vl < best["loss"]:
                best, waited = {"loss": vl, "state": copy.deepcopy(out.state_dict())}, 0
            else:
                waited += 1
            if waited >= x.m["patience"]:
                break
    if setting["select"] == "min_loss" and best["state"] is not None:
        out.load_state_dict(best["state"])
    out.eval()
    E.sync()
    passes = done + (len(range(0, done, every)) if kd["weight"] > 0 else 0)
    return out, {"updates": done, "batch_passes": passes, "seconds": E.time.perf_counter() - started}


def load_json(name):
    return json.loads((G.OUT / name).read_text())


def references():
    prev = {(r["condition"], r["history"], r["method"]): r for r in load_json("ema_results.json")["rows"]}
    tune, unl = load_json("ema_tune_results.json"), load_json("ema_unlearn_results.json")
    cur = {(r["condition"], r["history"]): r for r in tune["rows"] if r["method"] == tune["chosen"][r["history"]]}
    avg_un = {(r["condition"], r["history"]): r for r in unl["rows"] if r["method"] == unl["chosen"][r["history"]]}
    for h, (d, lr, n) in BASE.items():
        assert unl["chosen"][h] == f"{d}|ema|{lr:g}|{n}"
    return prev, cur, avg_un


def main():
    rows, teachers, checks = [], [], {"plain": [], "old_kd": []}
    m = unlearn_m4.m4_config({})
    prev, cur, avg_un = references()
    with A.app.app_context():
        conditions = step5_setup.load_setup()["conditions"]
        for key, c in conditions.items():
            x = Context(c, key, m)
            for h in ("early", "late"):
                ref_name = history.REFERENCE_OF[h]
                m0 = x.ev(history.load_model(x.path(h)))
                ref = x.ev(history.load_model(x.path(ref_name)))
                decay, lr, n = BASE[h]
                plain, _ = run_kd(x, h, kd_config("base", 0.0, 1.0), decay, lr, n)
                checks["plain"].append(abs(history.mean_gap(x.ev(plain)["forget"], ref["forget"])
                                           - avg_un[key, h]["cnn"]["gap"]["forget"]))
                kd = kd_config("histw", 0.3, 4.0)
                mine = x.ev(run_kd(x, h, kd, 0.0, lr, n)[0])
                theirs = x.ev(unlearn_m4.run(x.path(h), h, x.batches, x.store, x.ctx["episode_ids"],
                                             x.ctx["validation"],
                                             {**x.config, "m4": {h: {"lr": lr, "max_steps": n}, "kd": kd}},
                                             x.seed, teacher_path=x.ctx["base_path"])[0])
                checks["old_kd"].append(max(float(np.abs(mine[s] - theirs[s]).max()) for s in mine))
                step = unlearn_m4.pre_exposure_step(h, x.batches, x.ctx["episode_ids"])
                for tname, path in (("hist", x.folder / f"{h}_step{step:03d}.pt"), ("base", x.ctx["base_path"])):
                    p = x.ev(history.load_model(path))
                    teachers.append({"condition": key, "scenario": c["scenario"], "history": h, "teacher": tname,
                                     "step": step if tname == "hist" else 0,
                                     "forget": history.mean_gap(p["forget"], ref["forget"]),
                                     "test": history.mean_gap(p["test"], ref["test"])})
                refs = [ref] + [x.ev(floor_train(x.ctx["base_path"],
                                                 shuffled_plan(ref_name, x.batches,
                                                               np.random.default_rng(x.seed + 100 + k)),
                                                 x.store, x.config, x.seed, "ema")) for k in range(E.N_ALT)]
                for t in TEACHERS:
                    for beta in BETAS:
                        for temp in TEMPS:
                            model, cost = run_kd(x, h, kd_config(t, beta, temp), decay, lr, n)
                            p = x.ev(model)
                            row = G.metrics(x.ctx, p, ref, m0, "del", x.val_labels, ref["val"])
                            row.update({"condition": key, "dataset_id": c["dataset_id"], "seed": c["seed"],
                                        "scenario": c["scenario"], "history": h,
                                        "method": f"{t}|{beta:g}|{temp:g}", **cost,
                                        "gap9": float(np.mean([history.mean_gap(p["forget"], r["forget"])
                                                               for r in refs])),
                                        "test_gap": history.mean_gap(p["test"], ref["test"])})
                            rows.append(row)
            print(key, "완료", flush=True)
        chosen, ranking = select(rows, cur)
        control = []
        for key, c in conditions.items():
            x = Context(c, key, m)
            for h in ("early", "late"):
                ref = x.ev(history.load_model(x.path(history.REFERENCE_OF[h])))
                t, beta, temp = chosen[h].split("|")
                p = x.ev(run_kd(x, h, kd_config(t, float(beta), float(temp)), *BASE[h], source="ref")[0])
                control.append({"condition": key, "scenario": c["scenario"], "history": h,
                                "forget": history.mean_gap(p["forget"], ref["forget"]),
                                "test": history.mean_gap(p["test"], ref["test"])})
    worst = {k: max(v) for k, v in checks.items()}
    RESULTS.write_text(json.dumps({"rows": rows, "chosen": chosen, "ranking": ranking, "teachers": teachers,
                                   "control": control, "checks": worst}, ensure_ascii=False,
                                  default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    report(rows, chosen, ranking, teachers, control, worst)


def select(rows, cur):
    chosen, ranking = {}, {}
    for h in ("early", "late"):
        def score(rs):
            return {"val_gap": avg(rs, lambda r: r["cnn"]["val_gap"]), "val_acc": avg(rs, lambda r: r["cnn"]["val_acc"]),
                    "acc_ds": {d: avg([r for r in rs if r["dataset_id"] == d], lambda r: r["cnn"]["val_acc"])
                               for d in step5_setup.DATASETS}}

        base = score([r for r in cur.values() if r["history"] == h and r["seed"] == 21])
        out = []
        for name in dict.fromkeys(r["method"] for r in rows if r["history"] == h):
            mine = [r for r in rows if r["method"] == name and r["history"] == h]
            s = score([r for r in mine if r["seed"] == 21])
            diff = {d: (s["acc_ds"][d] - base["acc_ds"][d]) * 100 for d in step5_setup.DATASETS}
            out.append({"method": name, "passed": all(v >= -1e-9 for v in diff.values()), "diff": diff, **s,
                        "seed42": score([r for r in mine if r["seed"] == 42]),
                        "forget_all": avg(mine, lambda r: r["cnn"]["gap"]["forget"]),
                        "base_val_gap": base["val_gap"]})
        out.sort(key=lambda r: (not r["passed"], r["val_gap"], -r["val_acc"]))
        chosen[h], ranking[h] = out[0]["method"], out
    return chosen, ranking


def report(rows, chosen, ranking, teachers, control, worst):
    prev, cur, avg_un = references()
    wb = Workbook()
    wb.remove(wb.active)
    groups = [("① 전체 16조건", None, None), ("② S1 Early", "S1", "early"), ("③ S1 Late", "S1", "late"),
              ("④ S2 Early", "S2", "early"), ("⑤ S2 Late", "S2", "late"), ("⑥ S1 전체", "S1", None),
              ("⑦ S2 전체", "S2", None)]
    pick = lambda rs, sc, h: [r for r in rs if sc in (None, r["scenario"]) and h in (None, r["history"])]
    # 이력(early/late)마다 규칙상 결과: 통과 후보가 있으면 그것, 없으면 EMA용 M4 v2
    passed = {h: ranking[h][0]["passed"] and ranking[h][0]["val_gap"] < ranking[h][0]["base_val_gap"]
              for h in ("early", "late")}
    new_rows = [r for r in rows if r["method"] == chosen[r["history"]]]
    ruled = [r for r in new_rows if passed[r["history"]]] + [r for r in cur.values() if not passed[r["history"]]]
    header = ["방법", "Forget Gap", "Ref 9개 평균 Gap", "Test Gap", "Test 정확도", "삭제 대상 정확도", "MIA AUC",
              "0.5와 거리", "시드21 Gap", "시드42 Gap", "평균 갱신", "평균 초"]
    fmts = [None] + [F4] * 9 + ["0.0", S3]

    def line(name, rs):
        part = lambda s: avg([r for r in rs if r["seed"] == s], lambda r: r["cnn"]["gap"]["forget"])
        return [name, avg(rs, lambda r: r["cnn"]["gap"]["forget"]), avg(rs, lambda r: r.get("gap9")),
                avg(rs, lambda r: r["test_gap"]), avg(rs, lambda r: r["cnn"]["acc"]["test"]),
                avg(rs, lambda r: r["cnn"]["acc"]["forget"]), avg(rs, lambda r: r["cnn"]["mia_auc"]),
                avg(rs, lambda r: abs(r["cnn"]["mia_auc"] - 0.5)), part(21), part(42), avg(rs, lambda r: r["updates"]),
                avg(rs, lambda r: r["seconds"])]

    s = Sheet(wb, "핵심 비교", "EMA 학습 + 재학습 EMA + 증류", "핵심 비교", [40] + [13] * 11)
    for h in ("early", "late"):
        s.note(f"{HIST_NAME[h]}: " + (f"규칙상 선정 = {label(chosen[h])}" if passed[h] else
               f"규칙을 만족하는 증류 후보 없음 → EMA용 M4 v2 유지. 참고 후보 = {label(chosen[h])}"))
    s.note("'재학습 EMA + 증류'의 값은 위의 선정 또는 참고 후보입니다. 초는 한 번 측정한 값입니다.")
    s.r += 1
    for title, sc, h in groups:
        other = lambda name: pick([r for r in prev.values() if r["method"] == name], sc, h)
        s.section(f"{title}    하한 {avg(other('M0'), lambda r: r['floor']):.4f}", 12)
        mark = "선정" if (h and passed[h]) or (not h and all(passed.values())) else "참고 포함" if not h else "참고"
        s.table(header, [line("M0 삭제 전", other("M0")), line("M2", other("M2")),
                         line("EMA용 M4 v2", pick(list(cur.values()), sc, h)),
                         line("재학습 EMA (증류 없음)", pick(list(avg_un.values()), sc, h)),
                         line(f"재학습 EMA + 증류 ({mark})", pick(new_rows, sc, h)),
                         line("규칙대로 적용한 결과", pick(ruled, sc, h)),
                         line("M3 되돌려 재학습", other("M3"))], fmts)
    s = Sheet(wb, "선생님", "선생님 모델 자체와 Ref의 Gap", "선생님", [30] + [18] * 4)
    s.table(["상황", "이력 선생님: 삭제 대상", "Base 선생님: 삭제 대상", "이력 선생님: Test", "Base 선생님: Test"],
            [[title] + [avg([t for t in pick(teachers, sc, h) if t["teacher"] == n], lambda t: t[k])
                        for k, n in (("forget", "hist"), ("forget", "base"), ("test", "hist"), ("test", "base"))]
             for title, sc, h in groups], [None] + [F4] * 4)
    s.section("대조: 선정(참고) 방법을 Ref에 적용했을 때 원래 Ref와의 Gap", 5)
    s.table(["상황", "삭제 대상", "Test"],
            [[title, avg(pick(control, sc, h), lambda r: r["forget"]), avg(pick(control, sc, h), lambda r: r["test"])]
             for title, sc, h in groups], [None, F4, F4])
    s = Sheet(wb, "선정", "시드 21 선정", "선정", [8, 44, 8, 14, 15, 14, 14, 14, 18])
    s.table(["이력", "후보", "정확도", "21 검증 Gap", "21 검증 정확도", "CIFAR 차이 %p", "SVHN 차이 %p", "42 검증 Gap",
             "Forget Gap (8개 평균)"],
            [[HIST_NAME[h], label(r["method"]), "통과" if r["passed"] else "미달", r["val_gap"], r["val_acc"],
              r["diff"]["cifar10"], r["diff"]["svhn"], r["seed42"]["val_gap"], r["forget_all"]]
             for h in ("early", "late") for r in ranking[h]],
            [None, None, None, F6, F6, "0.00", "0.00", F6, F6])
    s = Sheet(wb, "조건별", "선정(참고) 설정의 16조건", "조건별", [10, 8, 8, 8] + [16] * 6)
    s.note("확인(최대 차이): " + ", ".join(f"{k} {v:.2e}" for k, v in worst.items()))
    s.table(["데이터셋", "시드", "요청", "이력", "삭제 전 Gap", "EMA용 M4 v2 Gap", "재학습 EMA Gap", "증류 추가 Gap",
             "Test 정확도", "MIA AUC"],
            [[DS_NAME[r["dataset_id"]], r["seed"], r["scenario"], HIST_NAME[r["history"]],
              prev[r["condition"], r["history"], "M0"]["cnn"]["gap"]["forget"],
              cur[r["condition"], r["history"]]["cnn"]["gap"]["forget"],
              avg_un[r["condition"], r["history"]]["cnn"]["gap"]["forget"], r["cnn"]["gap"]["forget"],
              r["cnn"]["acc"]["test"], r["cnn"]["mia_auc"]] for r in new_rows], [None, I0, None, None] + [F6] * 6)
    wb.save(OUT_XLSX)

    print("checks", worst, "passed", passed, {h: label(chosen[h]) for h in chosen})
    for name in ("핵심 비교", "선생님"):
        for row in wb[name].iter_rows():
            vals = [f"{c.value:.4f}" if isinstance(c.value, float) else str(c.value) for c in row if c.value is not None]
            if vals:
                print(" | ".join(vals)[:240])
    for h in ("early", "late"):
        r = ranking[h]
        print("=====", h, "passed", sum(c["passed"] for c in r), "/", len(r), "base val gap", r[0]["base_val_gap"])
        for c in r[:4]:
            print(label(c["method"]), c["passed"], round(c["val_gap"], 5), "forget8", round(c["forget_all"], 4),
                  {k: round(v, 2) for k, v in c["diff"].items()})
        b = min(r, key=lambda c: c["forget_all"])
        print("post-hoc lowest forget:", label(b["method"]), round(b["forget_all"], 4), b["passed"])
    better = sum(r["cnn"]["gap"]["forget"] < avg_un[r["condition"], r["history"]]["cnn"]["gap"]["forget"] - 1e-9 for r in new_rows)
    print("증류 추가가 증류 없는 재학습 EMA 보다 나은 조건", better, "/ 16")


if __name__ == "__main__":
    main()
