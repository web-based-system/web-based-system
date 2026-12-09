"""Step 5 실험: SCRUB 멀어지기 1에폭 후, 가까워지기 단계의 선생님을 Late Step 160 으로 바꾸기.

  python backend/step5_scrub_swap.py          → artifacts/step5/scrub_swap_results.json
  python backend/step5_scrub_table.py --swap  → STEP5_22_SCRUB_Late160교사_지표표.xlsx

멀어지기 (1에폭)  : 선생님 = 그 이력의 Step 200 (원래 SCRUB 과 같음), 삭제 대상 KL 을 키움
가까워지기 (매 에폭): 선생님 = 같은 데이터셋·시드·요청 실험의 late_step160.pt
                    (Late 이력이 삭제 대상을 처음 학습하기 직전, 새로 학습하지 않음. 삭제 대상을 보지 않았는지 실행 때 확인)

결과를 보기 전에 정한 설정
  후보 32개: lr {1e-4, 3e-4} × 전체 에폭 {3, 5} × α {0.001, 0.1, 1, 3} × 멀어지기 에폭 {1, 0}
             (멀어지기 0 = Late 160 선생님 따라가기만, 대조), γ 0.99, T 4, Early·Late 같은 설정
  비교용: M0~M4 v2, STEP5_21 의 SCRUB 검증 1위(선생님 Step 200)와 그 멀어지기 없음, 선생님(late_step160) 그대로
  선정: STEP5_21 과 같음 (시드 21 검증, 데이터셋별 정확도 ≥ M4 v2, 검증 Gap 최소, 시드 42 는 확인만)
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

RESULTS = G.OUT / "scrub_swap_results.json"
REF_TOP = ("SCRUB_lr0.0003_E5_M1_a0.001", {"lr": 3e-4, "epochs": 5, "max_epochs": 1, "alpha": 0.001})
LRS, EPOCHS, ALPHAS, MAX_EPOCHS = (1e-4, 3e-4), (3, 5), (0.001, 0.1, 1.0, 3.0), (1, 0)


def swap_id(lr, ep, mx, a):
    return f"SWAP_lr{lr:g}_E{ep}_M{mx}_a{a:g}"


def candidates():
    out = [(n, "base", cfg) for n, kind, cfg in G.candidates() if kind == "base"]
    out += [(REF_TOP[0], "ref", {"scrub": REF_TOP[1]}),
            (f"{REF_TOP[0]} 멀어지기 없음", "ref", {"scrub": {**REF_TOP[1], "max_epochs": 0}}),
            ("선생님 Late 160 그대로", "ref", {"eval_ckpt": "late_step160.pt"})]
    for lr, ep, a, mx in itertools.product(LRS, EPOCHS, ALPHAS, MAX_EPOCHS):
        out.append((swap_id(lr, ep, mx, a), "swap",
                    {"scrub": {"lr": lr, "epochs": ep, "max_epochs": mx, "alpha": a, "min_teacher": "late160"}}))
    return out


def select(rows):
    t21, t42 = G.score_table(rows, 21), G.score_table(rows, 42)
    base = t21["M4 v2"]
    cfg = {c[0]: c[2] for c in candidates()}
    pool = ["M4 v2"] + [n for n in t21 if n.startswith("SWAP_")]
    ranked = []
    for n in pool:
        s = t21[n]
        diff = {ds: round((s["val_acc_by_ds"][ds] - base["val_acc_by_ds"][ds]) * 100, 4) for ds in step5_setup.DATASETS}
        passed = all(s["val_acc_by_ds"][ds] >= base["val_acc_by_ds"][ds] - 1e-12 for ds in step5_setup.DATASETS)
        lr = cfg[n]["scrub"]["lr"] if n.startswith("SWAP_") else 0.0
        ranked.append({"method": n, "passed": passed, "acc_diff_pp": diff, "lr": lr, **s, "seed42": t42[n]})
    ranked.sort(key=lambda r: (not r["passed"], r["val_gap"], -r["val_acc"], r["val_loss"], r["lr"]))
    order42 = sorted(pool, key=lambda n: t42[n]["val_gap"])
    for i, r in enumerate(ranked, 1):
        r["rank"], r["rank42_by_gap"] = i, order42.index(r["method"]) + 1
    top = min((r for r in ranked if r["method"].startswith("SWAP_")),
              key=lambda r: (r["val_gap"], -r["val_acc"], r["val_loss"], r["lr"]))["method"]
    return ranked[0]["method"], top, ranked


def main():
    started = time.perf_counter()
    with A.app.app_context():
        client = A.app.test_client()
        setup = step5_setup.prepare(client)
        G.ensure_experiments(client, setup)
        rows = []
        for key, c in setup["conditions"].items():
            rows += G.run_condition(key, c, candidates())
        chosen, top, ranked = select(rows)
        print(f"\n선정: {chosen}  /  검증 Gap 1위 SWAP: {top}", flush=True)
        env = {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               "torch": torch.__version__, "python": sys.version.split()[0]}
        RESULTS.write_text(json.dumps({
            "base_model_name": unlearn_m4.BASE_MODEL_NAME, "base_model_config": unlearn_m4.BASE_MODEL_CONFIG,
            "m4_default": unlearn_m4.DEFAULT_M4, "scrub_default": unlearn_scrub.DEFAULT_SCRUB,
            "grid": {"lr": LRS, "epochs": EPOCHS, "alpha": ALPHAS, "max_epochs": MAX_EPOCHS},
            "chosen": chosen, "top": top, "refs": [c[0] for c in candidates() if c[1] == "ref"],
            "ranking": ranked, "setup": setup, "rows": rows, "environment": env,
            "total_seconds": round(time.perf_counter() - started, 1),
        }, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(f"저장: {A.rel_path(RESULTS)}  ({time.perf_counter() - started:.0f}s)")


if __name__ == "__main__":
    main()
