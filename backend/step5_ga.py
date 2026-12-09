"""Step 5 실험: M4 v2 + Gradient Ascent 수치 비교 (결과는 step5_report.py 가 엑셀로 만듭니다).

  python backend/step5_ga.py

1) step5_setup.prepare: 8조건(데이터셋 2 × 시드 2 × S1/S2) 분할·삭제 요청·Base("채널 확대 + 가중치 감쇠") 학습
2) 조건마다 POST /api/experiments/ (기존 API): Early/Late/R_early/R_late 200 Step, Checkpoint, M1~M4
3) 같은 Original(Step 200) Checkpoint 에서 방법·후보를 실행하고 CNN/결합 지표를 계산
     기준 방법: M0, M1, M2, M3, M4 v1, M4 v2, 이력 제거 60회
     GA 후보 44개 (M4 v2 + GA): λ {0.001, 0.003, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0} × mode {plain, bounded} × scope {all, first_half}
4) 선정 (결과를 보기 전에 정한 규칙, STEP5 와 같은 방식)
     시드 21 의 8조건, Validation 채점용 1,000장만 사용.
     데이터셋별 평균 검증 정확도가 M4 v2 이상인 후보 중 두 데이터셋 평균 검증 Gap 이 가장 작은 것.
     동점은 검증 정확도 → 검증 손실 → λ 작은 순. 시드 42 는 확인만 합니다 (재선정하지 않음).
5) 선정된 GA 설정으로 Ablation: 이력 제거(+GA), 기본 미세조정(+GA), 같은 계산 예산의 M4 v2(스텝 2배)
결과: artifacts/step5/ga_results.json
"""
import copy
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app as A  # noqa: E402
import step5_setup  # noqa: E402
import unlearn_m4  # noqa: E402
import unlearn_scrub  # noqa: E402

history, improve, cnn, memory_bank = A.history, A.improve, A.cnn, A.memory_bank
OUT = A.ARTIFACTS_DIR / "step5"
RESULTS = OUT / "ga_results.json"
FINAL = A.FINAL_STEP

GA_WEIGHTS = (0.001, 0.003, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
GA_MODES = ("plain", "bounded")
GA_SCOPES = ("all", "first_half")
M4_V1 = {"early": {"lr": 2.5e-5, "max_steps": 50, "loss_check": False, "select": "last"},
         "late": {"lr": 3e-4, "max_steps": 50, "loss_check": False, "select": "last"}}


def ga_id(w, mode, scope):
    return f"GA_{mode}_{scope}_{w:g}"


def candidates():
    """(method 이름, 종류, m4 설정 또는 None). 기준 방법 + GA 44개."""
    out = [("M0", "base", None), ("M1", "base", None), ("M2", "base", None), ("M3", "base", None),
           ("M4 v1", "base", M4_V1), ("M4 v2", "base", {}), ("이력 제거 60회", "base", {"use_history": False})]
    for w, mode, scope in itertools.product(GA_WEIGHTS, GA_MODES, GA_SCOPES):
        out.append((ga_id(w, mode, scope), "ga", {"ga": {"weight": w, "mode": mode, "scope": scope}}))
    return out


def ablations(ga):
    """선정된 GA 설정의 구성 요소를 하나씩 빼거나 예산을 맞춘 비교."""
    return [
        ("선정 GA + 이력 제거", "ablation", {"use_history": False, "ga": ga}),
        ("선정 GA + 기본 미세조정", "ablation",
         {"use_history": False, "no_history": {"lr": 1e-4, "max_steps": 50, "loss_check": False, "select": "last"},
          "ga": ga}),
        ("M4 v2 스텝 2배 (같은 예산)", "ablation",
         {"early": {"max_steps": 40}, "late": {"max_steps": 200}}),
    ]


# ----------------------------------------------------------------- 실험 준비
def ensure_experiments(client, setup):
    for key, c in setup["conditions"].items():
        eid = c.get("experiment_id")
        e = A.db.session.get(A.Experiment, eid) if eid else None
        if e is not None and A.job_status(e.job_id) == "succeeded" and e.config.get("model_id") == c["model_id"]:
            print(f"[{key}] 실험 있음 {eid}")
            continue
        print(f"[{key}] 실험 실행 (Early/Late/Reference + M1~M4)", flush=True)
        r = step5_setup.call(client, "post", "/api/experiments/", json={
            "split_id": c["split_id"], "deletion_request_id": c["deletion_request_id"],
            "model_id": c["model_id"], "run_mode": "research", "config": {"seed": c["seed"]}})
        res = step5_setup.wait(client, r["job_id"], key)
        c["experiment_id"] = r["experiment_id"]
        c["experiment_checks"] = res["checks"]
        c["experiment_cost"] = res["cost"]
        step5_setup.save_setup(setup)


# ----------------------------------------------------------------- 지표
def cnn_eval_probs(model, ctx, val_imgs):
    p = A.cnn_probs(model, ctx)
    p["val"] = cnn.predict(model, val_imgs)[0]
    return p


def class_acc(probs, labels):
    return history.class_accuracy(probs, labels)


def metrics(ctx, probs, ref, m0_cnn, bank, val_labels, ref_val):
    st = A.evaluate_state(ctx, {s: probs[s] for s in history.SUBSETS}, bank, {s: ref[s] for s in history.SUBSETS})
    lab = {s: ctx["subsets"][s][1] for s in history.SUBSETS}
    cnn_gap = st["cnn"]["gap"]
    row = {
        "updates": None,
        "cnn": {
            "gap": cnn_gap,
            "acc": st["cnn"]["accuracy"],
            "loss": {s: history.mean_loss(probs[s], lab[s]) for s in history.SUBSETS},
            "mia_auc": st["cnn"]["mia_auc"],
            "val_gap": history.mean_gap(probs["val"], ref_val),
            "val_acc": history.accuracy(probs["val"], val_labels),
            "val_loss": history.mean_loss(probs["val"], val_labels),
            "class_acc_test": class_acc(probs["test"], lab["test"]),
            "class_acc_forget": class_acc(probs["forget"], lab["forget"]),
            "gap_reduction_forget": round(history.mean_gap(m0_cnn["forget"], ref["forget"]) - cnn_gap["forget"], 6),
        },
        "combined": {"gap": st["gap"], "acc": st["accuracy"], "mia_auc": st["mia"]["auc"],
                     "class_acc_test": st["class_accuracy"]},
        "memory": {"gap_forget": history.mean_gap(ctx["knn"][bank]["forget"], ctx["knn"]["del"]["forget"]),
                   "acc_test": history.accuracy(ctx["knn"][bank]["test"], lab["test"])},
    }
    return row


def run_condition(key, c, cand_list):
    """한 조건(데이터셋·시드·요청)의 Early/Late 에 cand_list 를 실행해 행 목록을 돌려줍니다."""
    e = A.db.session.get(A.Experiment, c["experiment_id"])
    v = A.experiment_context_values(e)
    config = v["config"]
    exp_out = A.experiment_dir(e.experiment_id)
    ckpt = exp_out / "checkpoints"
    t0 = time.perf_counter()
    ctx = A.build_context(v)
    batches = dict(np.load(exp_out / "batches.npz"))
    val_ids, val_labels_all, val_imgs_all = ctx["validation"]
    _, score_idx = unlearn_m4.split_validation(val_ids, val_labels_all, config["seed"])
    val_imgs, val_labels = val_imgs_all[score_idx], np.asarray(val_labels_all)[score_idx]
    print(f"  [{key}] context {time.perf_counter() - t0:.1f}s", flush=True)

    rows = []
    for hist in ("early", "late"):
        ref_name = history.REFERENCE_OF[hist]
        orig = history.load_model(ckpt / f"{hist}_step{FINAL:03d}.pt")
        refm = history.load_model(ckpt / f"{ref_name}_step{FINAL:03d}.pt")
        m0 = cnn_eval_probs(orig, ctx, val_imgs)
        ref = cnn_eval_probs(refm, ctx, val_imgs)
        last = unlearn_m4.last_exposure_step(hist, batches, ctx["episode_ids"])
        for name, kind, m4cfg in cand_list:
            info = {"updates": 0, "batch_passes": 0, "seconds": 0.0}
            if name in ("M0", "M1"):
                probs, bank = m0, ("orig" if name == "M0" else "del")
            elif name == "M2":
                model, cst = improve.fine_tune(ckpt / f"{hist}_step{FINAL:03d}.pt", batches, ctx["store"], config,
                                               config["seed"], ctx["validation"])
                probs, bank = cnn_eval_probs(model, ctx, val_imgs), "del"
                info = {"updates": cst["gradient_updates"], "batch_passes": cst["gradient_updates"],
                        "seconds": cst["seconds"]}
            elif name == "M3":
                model, cst = history.rollback_replay(hist, ckpt, ctx["base_path"], batches, ctx["store"], config,
                                                     config["seed"])
                probs, bank = cnn_eval_probs(model, ctx, val_imgs), "del"
                info = {"updates": cst["gradient_updates"], "batch_passes": cst["gradient_updates"],
                        "seconds": cst["seconds"], "restored_step": cst["restored_step"]}
            elif m4cfg and "eval_ckpt" in m4cfg:  # 저장된 Checkpoint 를 그대로 평가 (예: 선생님 late_step160)
                probs, bank = cnn_eval_probs(history.load_model(ckpt / m4cfg["eval_ckpt"]), ctx, val_imgs), "del"
            elif m4cfg and "scrub" in m4cfg:  # SCRUB (unlearn_scrub.py, step5_scrub.py)
                mt = unlearn_scrub.scrub_config({"scrub": m4cfg["scrub"]})["min_teacher"]
                mt_path = None
                if mt == "late160":
                    first = min(e["first_step"] or 10 ** 9 for e in history.episode_exposure(
                        "late", batches, [str(i) for i in ctx["episode_ids"]]).values())
                    assert first > 160, f"late_step160 이 삭제 대상을 학습함 (first_step {first})"
                    mt_path = ckpt / "late_step160.pt"
                model, cst = unlearn_scrub.run(ckpt / f"{hist}_step{FINAL:03d}.pt", batches, ctx["store"],
                                               ctx["episode_ids"], {**config, "scrub": m4cfg["scrub"]}, config["seed"],
                                               min_teacher_path=mt_path, validation=ctx["validation"],
                                               ref_path=ckpt / f"{ref_name}_step{FINAL:03d}.pt")
                probs, bank = cnn_eval_probs(model, ctx, val_imgs), "del"
                info = {"updates": cst["gradient_updates"], "batch_passes": cst["batch_passes"],
                        "seconds": cst["seconds"], "max_steps": cst["max_steps"], "min_steps": cst["min_steps"],
                        "teacher_forwards": cst["teacher_forwards"], "scrub_log": cst["log"],
                        "rewinds": cst.get("rewinds"),
                        "applied": cst["applied"]}
            else:
                cfg = {**config, "m4": m4cfg}
                model, cst = unlearn_m4.run(ckpt / f"{hist}_step{FINAL:03d}.pt", hist, batches, ctx["store"],
                                            ctx["episode_ids"], ctx["validation"], cfg, config["seed"],
                                            teacher_path=ctx["base_path"])
                probs, bank = cnn_eval_probs(model, ctx, val_imgs), "del"
                info = {"updates": cst["gradient_updates"], "batch_passes": cst["batch_passes"],
                        "seconds": cst["seconds"], "check_seconds": cst["check_seconds"],
                        "selected_step": cst["selected_step"], "restored": cst["restored_earlier_weights"],
                        "stopped_before_limit": cst["stopped_before_limit"], "loss_checks": cst["loss_checks"],
                        "applied": cst["applied"], "ga": cst["ga"], "kd": cst["kd"]}
            row = metrics(ctx, probs, ref, m0, bank, val_labels, ref["val"])
            row.update({"condition": key, "dataset_id": c["dataset_id"], "seed": c["seed"],
                        "scenario": c["scenario"], "history": hist, "last_exposure": int(last),
                        "method": name, "kind": kind, "m4_config": m4cfg, "experiment_id": e.experiment_id,
                        **info})
            rows.append(row)
        print(f"  [{key}] {hist} 완료 ({len(cand_list)}개)", flush=True)
    return rows


# ----------------------------------------------------------------- 선정
def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def score_table(rows, seed):
    """seed 의 조건 평균 검증 지표 (데이터셋별 정확도 포함). method → dict."""
    out = {}
    for name in dict.fromkeys(r["method"] for r in rows):
        rs = [r for r in rows if r["method"] == name and r["seed"] == seed]
        if not rs:
            continue
        out[name] = {
            "val_gap": mean([r["cnn"]["val_gap"] for r in rs]),
            "val_acc": mean([r["cnn"]["val_acc"] for r in rs]),
            "val_loss": mean([r["cnn"]["val_loss"] for r in rs]),
            "val_acc_by_ds": {ds: mean([r["cnn"]["val_acc"] for r in rs if r["dataset_id"] == ds])
                              for ds in step5_setup.DATASETS},
            "val_gap_by_ds": {ds: mean([r["cnn"]["val_gap"] for r in rs if r["dataset_id"] == ds])
                              for ds in step5_setup.DATASETS},
            "updates": mean([r["updates"] for r in rs]),
        }
    return out


def select(rows):
    t21 = score_table(rows, 21)
    t42 = score_table(rows, 42)
    base = t21["M4 v2"]
    pool = ["M4 v2"] + [n for n in t21 if n.startswith("GA_")]
    ranked = []
    for n in pool:
        s = t21[n]
        short = {ds: round((s["val_acc_by_ds"][ds] - base["val_acc_by_ds"][ds]) * 100, 4)
                 for ds in step5_setup.DATASETS}
        passed = all(s["val_acc_by_ds"][ds] >= base["val_acc_by_ds"][ds] - 1e-12 for ds in step5_setup.DATASETS)
        lam = next((c[2]["ga"]["weight"] for c in candidates() if c[0] == n and c[2] and "ga" in c[2]), 0.0)
        ranked.append({"method": n, "passed": passed, "acc_diff_pp": short, "lambda": lam, **s,
                       "seed42": t42.get(n)})
    ranked.sort(key=lambda r: (not r["passed"], r["val_gap"], -r["val_acc"], r["val_loss"], r["lambda"]))
    for i, r in enumerate(ranked, 1):
        r["rank"] = i
    order42 = sorted(pool, key=lambda n: (t42[n]["val_gap"],))
    for r in ranked:
        r["rank42_by_gap"] = order42.index(r["method"]) + 1
    return ranked[0]["method"], ranked


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with A.app.app_context():
        client = A.app.test_client()
        setup = step5_setup.prepare(client)
        ensure_experiments(client, setup)
        rows = []
        for key, c in setup["conditions"].items():
            rows += run_condition(key, c, candidates())
        chosen, ranked = select(rows)
        print(f"\n선정: {chosen}", flush=True)
        chosen_cfg = next(c[2] for c in candidates() if c[0] == chosen)
        abl = []
        if chosen != "M4 v2":
            for key, c in setup["conditions"].items():
                abl += run_condition(key, c, ablations(chosen_cfg["ga"]))
        rows += abl
        env = {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               "torch": torch.__version__, "python": sys.version.split()[0]}
        RESULTS.write_text(json.dumps({
            "base_model_name": unlearn_m4.BASE_MODEL_NAME, "base_model_config": unlearn_m4.BASE_MODEL_CONFIG,
            "m4_default": unlearn_m4.DEFAULT_M4, "ga_grid": {"weight": GA_WEIGHTS, "mode": GA_MODES, "scope": GA_SCOPES},
            "chosen": chosen, "chosen_config": chosen_cfg, "ranking": ranked, "setup": setup,
            "rows": rows, "environment": env, "total_seconds": round(time.perf_counter() - started, 1),
        }, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(f"저장: {A.rel_path(RESULTS)}  ({time.perf_counter() - started:.0f}s)")


if __name__ == "__main__":
    main()
