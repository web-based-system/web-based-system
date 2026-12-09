"""Step 5 실험: M4 v2 와 SCRUB (선생님-학생, 삭제 대상 KL 키우기 / 유지 KL 줄이기) 비교.

  python backend/step5_scrub.py           → artifacts/step5/scrub_results.json
  python backend/step5_scrub_report.py    → STEP5_21_SCRUB_비교결과.xlsx

step5_ga.py 와 같은 8조건 실험(Early/Late/R_early/R_late 200 Step, 같은 Checkpoint)·지표를 씁니다.
SCRUB 의 선생님 = 그 이력의 Step 200 모델, 학생 = 같은 모델에서 시작 (unlearn_scrub.py).

결과를 보기 전에 정한 설정
  후보 36개: lr {5e-5, 1e-4, 3e-4} × 전체 에폭 {3, 5} × 멀어지기 에폭 {1, 2} × α {0.001, 0.1, 1}
             (에폭 = 멀어지기 10 Step(삭제 대상 500장) + 가까워지기 10 Step, γ 0.99, T 4, Early·Late 같은 설정)
  선정: 시드 21 의 8조건, Validation 채점용 1,000장만 사용. 데이터셋별 평균 검증 정확도가 M4 v2 이상인
        후보 중 두 데이터셋 평균 검증 Gap 이 가장 작은 것. 동점은 검증 정확도 → 검증 손실 → lr 작은 순.
        시드 42 는 확인만 합니다. 통과 후보가 없으면 M4 v2 를 유지합니다.
  Ablation (검증 순위 1위 SCRUB 에 대해, 선정 여부와 관계없이):
        멀어지기 없음(max 0, 유지 증류만), 매 에폭 멀어지기(max = 전체 에폭)
"""
import itertools
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app as A  # noqa: E402
import step5_ga as G  # noqa: E402
import step5_setup  # noqa: E402
import unlearn_m4  # noqa: E402
import unlearn_scrub  # noqa: E402

RESULTS = G.OUT / "scrub_results.json"
LRS = (5e-5, 1e-4, 3e-4)
EPOCHS = (3, 5)
MAX_EPOCHS = (1, 2)
ALPHAS = (0.001, 0.1, 1.0)


def scrub_id(lr, ep, mx, a):
    return f"SCRUB_lr{lr:g}_E{ep}_M{mx}_a{a:g}"


def candidates():
    out = [(n, "base", cfg) for n, kind, cfg in G.candidates() if kind == "base"]
    for lr, ep, mx, a in itertools.product(LRS, EPOCHS, MAX_EPOCHS, ALPHAS):
        out.append((scrub_id(lr, ep, mx, a), "scrub",
                    {"scrub": {"lr": lr, "epochs": ep, "max_epochs": mx, "alpha": a}}))
    return out


def ablations(name, scfg):
    return [
        (f"{name} 멀어지기 없음", "ablation", {"scrub": {**scfg, "max_epochs": 0}}),
        (f"{name} 매 에폭 멀어지기", "ablation", {"scrub": {**scfg, "max_epochs": scfg["epochs"]}}),
    ]


def select(rows):
    t21, t42 = G.score_table(rows, 21), G.score_table(rows, 42)
    base = t21["M4 v2"]
    cfg = {c[0]: c[2] for c in candidates()}
    pool = ["M4 v2"] + [n for n in t21 if n.startswith("SCRUB_")]
    ranked = []
    for n in pool:
        s = t21[n]
        diff = {ds: round((s["val_acc_by_ds"][ds] - base["val_acc_by_ds"][ds]) * 100, 4) for ds in step5_setup.DATASETS}
        passed = all(s["val_acc_by_ds"][ds] >= base["val_acc_by_ds"][ds] - 1e-12 for ds in step5_setup.DATASETS)
        lr = cfg[n]["scrub"]["lr"] if n.startswith("SCRUB_") else 0.0
        ranked.append({"method": n, "passed": passed, "acc_diff_pp": diff, "lr": lr, **s, "seed42": t42[n]})
    ranked.sort(key=lambda r: (not r["passed"], r["val_gap"], -r["val_acc"], r["val_loss"], r["lr"]))
    order42 = sorted(pool, key=lambda n: t42[n]["val_gap"])
    for i, r in enumerate(ranked, 1):
        r["rank"], r["rank42_by_gap"] = i, order42.index(r["method"]) + 1
    top_scrub = sorted((r for r in ranked if r["method"].startswith("SCRUB_")),
                       key=lambda r: (r["val_gap"], -r["val_acc"], r["val_loss"], r["lr"]))[0]["method"]
    return ranked[0]["method"], top_scrub, ranked


def main():
    started = time.perf_counter()
    with A.app.app_context():
        client = A.app.test_client()
        setup = step5_setup.prepare(client)
        G.ensure_experiments(client, setup)
        rows = []
        for key, c in setup["conditions"].items():
            rows += G.run_condition(key, c, candidates())
        chosen, top_scrub, ranked = select(rows)
        print(f"\n선정: {chosen}  /  검증 Gap 1위 SCRUB: {top_scrub}", flush=True)
        cfg = {c[0]: c[2] for c in candidates()}
        abl = ablations(top_scrub, cfg[top_scrub]["scrub"])
        for key, c in setup["conditions"].items():
            rows += G.run_condition(key, c, abl)
        env = {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               "torch": torch.__version__, "python": sys.version.split()[0]}
        RESULTS.write_text(json.dumps({
            "base_model_name": unlearn_m4.BASE_MODEL_NAME, "base_model_config": unlearn_m4.BASE_MODEL_CONFIG,
            "m4_default": unlearn_m4.DEFAULT_M4, "scrub_default": unlearn_scrub.DEFAULT_SCRUB,
            "scrub_grid": {"lr": LRS, "epochs": EPOCHS, "max_epochs": MAX_EPOCHS, "alpha": ALPHAS},
            "chosen": chosen, "top_scrub": top_scrub, "chosen_config": cfg[chosen],
            "ablations": [a[0] for a in abl], "ranking": ranked, "setup": setup,
            "rows": rows, "environment": env, "total_seconds": round(time.perf_counter() - started, 1),
        }, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(f"저장: {A.rel_path(RESULTS)}  ({time.perf_counter() - started:.0f}s)")


if __name__ == "__main__":
    main()
