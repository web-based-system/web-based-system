"""EMA 학습 모델의 M4 v2 재학습에도 EMA 를 적용.

  python backend/step5_ema_unlearn.py → artifacts/step5/ema_unlearn_results.json, STEP5_15_EMA_언러닝평균_실험결과.xlsx

결과를 보기 전에 정한 설정
  후보: early / late 각각  평균 비율 {0.9, 0.95, 0.98} × 시작 {pair: 학습 가중치와 EMA 를 이어감, ema: 둘 다 EMA 에서}
        × lr 6개 × 최대 Step {50, 100} = 72개. 출력은 평균 가중치. early 의 손실 점검·최저 손실 선택은 평균 가중치로.
  선정: early / late 따로, 시드 21 검증 채점용 1,000장. 두 데이터셋 모두 평균 검증 정확도가 현재 EMA용 M4 v2
        (EMA_M4, 평균 없음) 이상인 후보 중 검증 Gap 최소. 시드 42 는 확인만.
  성공 기준: S1 Late Forget Gap < 삭제 전, 그리고 나머지 세 상황이 EMA_M4 보다 나빠지지 않음.
  대조: 선정 설정과 EMA_M4 를 EMA Ref 에도 적용해 원래 Ref 와의 Gap.
  확인: pair, 0.98, 기존 M4 v2 설정은 STEP5_13 의 "M4 v2 이어" 와 같아야 함.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from openpyxl import Workbook

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app as A  # noqa: E402
import step5_ema as E  # noqa: E402
import step5_ga as G  # noqa: E402
import step5_setup  # noqa: E402
import unlearn_m4  # noqa: E402
from step5_ref_floor import train as floor_train  # noqa: E402
from step5_report import DS_NAME, F4, F6, HIST_NAME, I0, ROOT, S3, Sheet, avg  # noqa: E402
from step5_s2_retain import shuffled_plan  # noqa: E402

history, cnn, improve = A.history, A.cnn, A.improve
RESULTS = G.OUT / "ema_unlearn_results.json"
OUT_XLSX = ROOT / "STEP5_15_EMA_언러닝평균_실험결과.xlsx"
DECAYS, STARTS = (0.9, 0.95, 0.98), ("pair", "ema")
LRS, STEPS = (5e-6, 2.5e-5, 1e-4, 2e-4, 3e-4, 1e-3), (50, 100)
S_NAME = {"pair": "이어가기", "ema": "평균 모델에서"}


def key_of(d, start, lr, n):
    return f"{d}|{start}|{lr:g}|{n}"


def label(name):
    d, start, lr, n = name.split("|")
    return f"평균 {d}, {S_NAME[start]}, lr {lr}, {n} Step"


class Context:
    """한 조건의 데이터와 도구."""

    def __init__(self, c, key, m):
        e = A.db.session.get(A.Experiment, c["experiment_id"])
        v = A.experiment_context_values(e)
        self.config, out = v["config"], A.experiment_dir(e.experiment_id)
        self.folder = E.CKPT / key
        self.ctx = A.build_context(v)
        self.batches = dict(np.load(out / "batches.npz"))
        self.store, self.seed, self.m = self.ctx["store"], self.config["seed"], m
        ids, labels, images = self.ctx["validation"]
        check, score = unlearn_m4.split_validation(ids, labels, self.seed, m["val_check_size"])
        self.val_imgs, self.val_labels = images[score], np.asarray(labels)[score]
        self.check = (cnn.to_tensor(images[check]).to(cnn.DEVICE),
                      torch.tensor(np.asarray(labels)[check], dtype=torch.long).to(cnn.DEVICE))

    def ev(self, model):
        return G.cnn_eval_probs(model, self.ctx, self.val_imgs)

    def path(self, name, raw=False):
        return self.folder / f"{'raw_' if raw else ''}{name}_step{G.FINAL:03d}.pt"

    def averaged(self, h, source, name, lr=None, n=None, decay=None, start=None):
        """source = 'orig' 또는 'ref'. name 이 있으면 후보 문자열을 풀어 씀."""
        if name is not None:
            decay, start, lr, n = name.split("|")
            decay, lr, n = float(decay), float(lr), int(n)
        base = h if source == "orig" else history.REFERENCE_OF[h]
        steps = improve.retain_batches(self.batches, self.store,
                                       {"batch_size": int(self.config["batch_size"]), "ft_steps": n}, self.seed, "random")
        setting = {**self.m[h], "lr": lr, "max_steps": n}
        E.DECAY = decay
        return E.continued(self.path(base, raw=start == "pair"), self.path(base), steps, lr, self.m["weight_decay"],
                           self.m["layers"], self.seed, self.store, self.check, setting, self.m)

    def current(self, h, source):
        base = h if source == "orig" else history.REFERENCE_OF[h]
        return unlearn_m4.run(self.path(base), h, self.batches, self.store, self.ctx["episode_ids"],
                              self.ctx["validation"], {**self.config, "m4": unlearn_m4.EMA_M4}, self.seed)


def rebuild():
    """저장한 JSON 으로 표만 다시 만듭니다."""
    d = json.loads(RESULTS.read_text())
    prev = {(r["condition"], r["history"], r["method"]): r
            for r in json.loads((G.OUT / "ema_results.json").read_text())["rows"]}
    tune = json.loads((G.OUT / "ema_tune_results.json").read_text())
    cur = {(r["condition"], r["history"]): r for r in tune["rows"] if r["method"] == tune["chosen"][r["history"]]}
    for r in cur.values():
        r.setdefault("gap9", None)
    report(d["rows"], prev, cur, d["chosen"], d["ranking"], d["control"], d["check"])


def main():
    rows, checks = [], []
    m = unlearn_m4.m4_config({})
    prev = {(r["condition"], r["history"], r["method"]): r
            for r in json.loads((G.OUT / "ema_results.json").read_text())["rows"]}
    tune = json.loads((G.OUT / "ema_tune_results.json").read_text())
    cur = {(r["condition"], r["history"]): r for r in tune["rows"] if r["method"] == tune["chosen"][r["history"]]}
    with A.app.app_context():
        conditions = step5_setup.load_setup()["conditions"]
        for key, c in conditions.items():
            x = Context(c, key, m)
            for h in ("early", "late"):
                ref_name = history.REFERENCE_OF[h]
                m0 = x.ev(history.load_model(x.path(h)))
                ref = x.ev(history.load_model(x.path(ref_name)))
                old = m[h]
                model, _ = x.averaged(h, "orig", None, old["lr"], old["max_steps"], 0.98, "pair")
                checks.append(abs(history.mean_gap(x.ev(model)["forget"], ref["forget"])
                                  - prev[key, h, "M4 v2 이어"]["cnn"]["gap"]["forget"]))
                refs = [ref] + [x.ev(floor_train(x.ctx["base_path"],
                                                 shuffled_plan(ref_name, x.batches,
                                                               np.random.default_rng(x.seed + 100 + k)),
                                                 x.store, x.config, x.seed, "ema")) for k in range(E.N_ALT)]
                for d in DECAYS:
                    for start in STARTS:
                        for lr in LRS:
                            for n in STEPS:
                                name = key_of(d, start, lr, n)
                                model, cost = x.averaged(h, "orig", name)
                                p = x.ev(model)
                                row = G.metrics(x.ctx, p, ref, m0, "del", x.val_labels, ref["val"])
                                row.update({"condition": key, "dataset_id": c["dataset_id"], "seed": c["seed"],
                                            "scenario": c["scenario"], "history": h, "method": name, **cost,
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
                for what, model in (("current", x.current(h, "ref")[0]), ("new", x.averaged(h, "ref", chosen[h])[0])):
                    p = x.ev(model)
                    control.append({"condition": key, "scenario": c["scenario"], "history": h, "what": what,
                                    "forget": history.mean_gap(p["forget"], ref["forget"]),
                                    "test": history.mean_gap(p["test"], ref["test"])})
    RESULTS.write_text(json.dumps({"rows": rows, "chosen": chosen, "ranking": ranking, "control": control,
                                   "check": max(checks)}, ensure_ascii=False,
                                  default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    report(rows, prev, cur, chosen, ranking, control, max(checks))


def select(rows, cur):
    chosen, ranking = {}, {}
    for h in ("early", "late"):
        def score(rs):
            return {"val_gap": avg(rs, lambda r: r["cnn"]["val_gap"]), "val_acc": avg(rs, lambda r: r["cnn"]["val_acc"]),
                    "acc_ds": {d: avg([r for r in rs if r["dataset_id"] == d], lambda r: r["cnn"]["val_acc"])
                               for d in step5_setup.DATASETS}}

        base = score([r for r in cur.values() if r["history"] == h and r["seed"] == 21])
        names = list(dict.fromkeys(r["method"] for r in rows if r["history"] == h))
        out = []
        for name in names:
            mine = [r for r in rows if r["method"] == name and r["history"] == h]
            s = score([r for r in mine if r["seed"] == 21])
            diff = {d: (s["acc_ds"][d] - base["acc_ds"][d]) * 100 for d in step5_setup.DATASETS}
            out.append({"method": name, "passed": all(v >= -1e-9 for v in diff.values()), "diff": diff, **s,
                        "seed42": score([r for r in mine if r["seed"] == 42]),
                        "forget_all": avg(mine, lambda r: r["cnn"]["gap"]["forget"])})
        out.sort(key=lambda r: (not r["passed"], r["val_gap"], -r["val_acc"]))
        chosen[h], ranking[h] = out[0]["method"], out
        ranking[h + "_base"] = {"val_gap": base["val_gap"], "val_acc": base["val_acc"]}
    return chosen, ranking


def report(rows, prev, cur, chosen, ranking, control, check):
    wb = Workbook()
    wb.remove(wb.active)
    groups = [("① 전체 16조건", None, None), ("② S1 Early", "S1", "early"), ("③ S1 Late", "S1", "late"),
              ("④ S2 Early", "S2", "early"), ("⑤ S2 Late", "S2", "late"), ("⑥ S1 전체", "S1", None),
              ("⑦ S2 전체", "S2", None)]
    pick = lambda rs, sc, h: [r for r in rs if sc in (None, r["scenario"]) and h in (None, r["history"])]
    new_rows = [r for r in rows if r["method"] == chosen[r["history"]]]
    header = ["방법", "Forget Gap", "Ref 9개 평균 Gap", "Test Gap", "Test 정확도", "삭제 대상 정확도", "0.5와 거리",
              "시드21 Gap", "시드42 Gap", "평균 갱신", "평균 초"]

    def line(name, rs):
        part = lambda s: avg([r for r in rs if r["seed"] == s], lambda r: r["cnn"]["gap"]["forget"])
        return [name, avg(rs, lambda r: r["cnn"]["gap"]["forget"]), avg(rs, lambda r: r["gap9"]),
                avg(rs, lambda r: r["test_gap"]), avg(rs, lambda r: r["cnn"]["acc"]["test"]),
                avg(rs, lambda r: r["cnn"]["acc"]["forget"]), avg(rs, lambda r: abs(r["cnn"]["mia_auc"] - 0.5)),
                part(21), part(42), avg(rs, lambda r: r["updates"]), avg(rs, lambda r: r["seconds"])]

    s = Sheet(wb, "핵심 비교", "EMA 모델의 재학습에도 EMA 적용", "핵심 비교", [36] + [14] * 10)
    passed = {h: ranking[h][0]["passed"] for h in ("early", "late")}
    for h in ("early", "late"):
        s.note(f"{HIST_NAME[h]}: " + (f"규칙상 선정 = {label(chosen[h])}" if passed[h] else
               f"정확도 기준 통과 후보 없음 → 규칙상 EMA용 M4 v2 유지. 아래 '재학습 EMA'의 {HIST_NAME[h]} 값은 "
               f"기준 미달 참고 후보 ({label(chosen[h])})"))
    s.note("비교 대상 'EMA용 M4 v2'는 평균 없이 재학습하는 STEP5_14 설정입니다. 초는 한 번 측정한 값입니다.")
    s.r += 1
    for title, sc, h in groups:
        other = lambda name: pick([r for r in prev.values() if r["method"] == name], sc, h)
        s.section(f"{title}    하한 {avg(other('M0'), lambda r: r['floor']):.4f}", 11)
        s.table(header, [line("M0 삭제 전", other("M0")), line("M2", other("M2")),
                         line("EMA용 M4 v2 (평균 없음)", pick(list(cur.values()), sc, h)),
                         line("M4 v2 + 재학습 EMA (" + ("선정" if all(passed.values()) else "Early만 선정" if h == "early" else
                              "Late는 기준 미달 참고") + ")" if h != "late" or passed["late"] else
                              "M4 v2 + 재학습 EMA (기준 미달, 참고)", pick(new_rows, sc, h)),
                         line("규칙대로 적용한 결과", pick([r for r in rows if passed[r["history"]]
                              and r["method"] == chosen[r["history"]]] + [r for r in cur.values()
                              if not passed[r["history"]]], sc, h)),
                         line("M3 되돌려 재학습", other("M3"))], [None] + [F4] * 8 + ["0.0", S3])
    s.section("대조: 같은 방법을 Ref에 적용했을 때 원래 Ref와의 Gap (삭제 대상 / Test)", 11)
    out = []
    for title, sc, h in groups:
        c = lambda what, k: avg([r for r in pick(control, sc, h) if r["what"] == what], lambda r: r[k])
        out.append([title, c("current", "forget"), c("new", "forget"), c("current", "test"), c("new", "test")])
    s.table(["상황", "평균 없음: 삭제 대상", "재학습 EMA: 삭제 대상", "평균 없음: Test", "재학습 EMA: Test"], out,
            [None] + [F4] * 4)
    s = Sheet(wb, "선정", "시드 21 선정", "선정", [8, 44, 8, 14, 15, 14, 14, 14, 18])
    s.table(["이력", "후보", "판정", "21 검증 Gap", "21 검증 정확도", "CIFAR 차이 %p", "SVHN 차이 %p", "42 검증 Gap",
             "Forget Gap (8개 평균)"],
            [[HIST_NAME[h], label(r["method"]), "통과" if r["passed"] else "미달", r["val_gap"], r["val_acc"],
              r["diff"]["cifar10"], r["diff"]["svhn"], r["seed42"]["val_gap"], r["forget_all"]]
             for h in ("early", "late") for r in ranking[h]],
            [None, None, None, F6, F6, "0.00", "0.00", F6, F6])
    s = Sheet(wb, "조건별", "선정 설정의 16조건", "조건별", [10, 8, 8, 8] + [16] * 6)
    s.note(f"pair·0.98·기존 설정의 재실행과 STEP5_13의 최대 Forget Gap 차이: {check:.2e}")
    s.table(["데이터셋", "시드", "요청", "이력", "삭제 전 Gap", "M2 Gap", "평균 없는 M4 v2 Gap", "재학습 EMA Gap",
             "Test 정확도", "갱신"],
            [[DS_NAME[r["dataset_id"]], r["seed"], r["scenario"], HIST_NAME[r["history"]],
              prev[r["condition"], r["history"], "M0"]["cnn"]["gap"]["forget"],
              prev[r["condition"], r["history"], "M2"]["cnn"]["gap"]["forget"],
              cur[r["condition"], r["history"]]["cnn"]["gap"]["forget"], r["cnn"]["gap"]["forget"],
              r["cnn"]["acc"]["test"], r["updates"]] for r in new_rows], [None, I0, None, None] + [F6] * 5 + [I0])
    wb.save(OUT_XLSX)

    print("check", check)
    for row in wb["핵심 비교"].iter_rows():
        vals = [f"{c.value:.4f}" if isinstance(c.value, float) else str(c.value) for c in row if c.value is not None]
        if vals:
            print(" | ".join(vals)[:230])
    for h in ("early", "late"):
        r = ranking[h]
        print("=====", h, "passed", sum(c["passed"] for c in r), "/", len(r), "base", ranking[h + "_base"])
        for c in r[:5]:
            print(label(c["method"]), c["passed"], round(c["val_gap"], 5), round(c["seed42"]["val_gap"], 5),
                  "forget8", round(c["forget_all"], 4))
        best = min(r, key=lambda c: c["forget_all"])
        print("post-hoc lowest forget:", label(best["method"]), round(best["forget_all"], 4), best["passed"],
              {k: round(v, 2) for k, v in best["diff"].items()})
    for ref_name, base in (("M0", {k[:2]: v for k, v in prev.items() if k[2] == "M0"}), ("EMA_M4", cur)):
        print("선정이", ref_name, "보다 Gap 작은 조건",
              sum(r["cnn"]["gap"]["forget"] < base[r["condition"], r["history"]]["cnn"]["gap"]["forget"] - 1e-9
                  for r in new_rows), "/ 16")
    get = lambda rs, sc, h: avg(pick(rs, sc, h), lambda r: r["cnn"]["gap"]["forget"])
    m0 = [r for r in prev.values() if r["method"] == "M0"]
    ok = get(new_rows, "S1", "late") < get(m0, "S1", "late")
    others = {f"{sc} {h}": get(new_rows, sc, h) <= get(list(cur.values()), sc, h) + 1e-9
              for sc, h in (("S1", "early"), ("S2", "early"), ("S2", "late"))}
    print("성공 기준: S1 Late < M0", ok, "| 나머지", others)


if __name__ == "__main__":
    rebuild() if "--report" in sys.argv else main()
