"""Step 5 실험: SCRUB+Rewind (Kurmanji et al., 2023). 멀어지기가 지나치면 되돌립니다.

  python backend/step5_scrub_rewind.py          → artifacts/step5/scrub_rewind_results.json
  python backend/step5_scrub_table.py --rewind  → STEP5_23_SCRUB_Rewind_지표표.xlsx

Rewind (unlearn_scrub.py): 멀어지기 Step 마다 학생 상태를 저장하고, 그 에폭의 멀어지기가 끝나면 삭제 대상 정확도가
목표에 가장 가까운 Step(0 = 멀어지기 전 포함)으로 되돌린 뒤 가까워지기를 합니다.
  self = 그 시점 학생의 같은 분포 검증 정확도,  orig = 원래 모델(Step 200)의 같은 분포 검증 정확도
  같은 분포 검증 = Validation 점검용 1,000장 중 삭제 대상 클래스 (S1 전체 1,000장, S2 클래스 3 약 100장)
  채점용 1,000장(선정)은 쓰지 않습니다.

결과를 보기 전에 정한 설정
  A 선생님 Step 200 (STEP5_21): lr {1e-4, 3e-4} × 에폭 {3, 5} × 멀어지기 {1, 2} × α {0.001, 0.1, 1}
                                × rewind {없음, self, orig} = 72
  B 가까워지기 선생님 Late 160 (STEP5_22): lr 3e-4 × 에폭 {3, 5} × α {0.1, 1, 3} × 멀어지기 1 × rewind 3종 = 18
  비교용: M0~M4 v2, 선생님 Late 160 그대로
  선정 (주): 시드 21 검증, 데이터셋별 정확도 ≥ M4 v2 인 후보 중 검증 Gap 최소. 없으면 M4 v2 유지
  선정 (보조, 이번에 미리 정함): 같은 규칙에서 정확도 기준만 M4 v2 − 2%p
  시드 42 는 확인만.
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

RESULTS = G.OUT / "scrub_rewind_results.json"
REWINDS = (None, "self", "orig")
RW_NAME = {None: "none", "self": "self", "orig": "orig"}
GRID_A = {"lr": (1e-4, 3e-4), "epochs": (3, 5), "max_epochs": (1, 2), "alpha": (0.001, 0.1, 1.0)}
GRID_B = {"lr": (3e-4,), "epochs": (3, 5), "max_epochs": (1,), "alpha": (0.1, 1.0, 3.0)}
RELAX_PP = 2.0


def rw_id(t, rw, lr, ep, mx, a):
    return f"RW_{t}_{RW_NAME[rw]}_lr{lr:g}_E{ep}_M{mx}_a{a:g}"


def candidates():
    out = [(n, "base", cfg) for n, kind, cfg in G.candidates() if kind == "base"]
    out.append(("선생님 Late 160 그대로", "ref", {"eval_ckpt": "late_step160.pt"}))
    for t, grid, mt in (("S200", GRID_A, "step200"), ("L160", GRID_B, "late160")):
        for lr, ep, mx, a, rw in itertools.product(grid["lr"], grid["epochs"], grid["max_epochs"], grid["alpha"], REWINDS):
            out.append((rw_id(t, rw, lr, ep, mx, a), "rewind" if rw else "scrub",
                        {"scrub": {"lr": lr, "epochs": ep, "max_epochs": mx, "alpha": a, "min_teacher": mt, "rewind": rw}}))
    return out


def select(rows, relax_pp=0.0):
    t21, t42 = G.score_table(rows, 21), G.score_table(rows, 42)
    base = t21["M4 v2"]
    cfg = {c[0]: c[2] for c in candidates()}
    pool = ["M4 v2"] + [n for n in t21 if n.startswith("RW_")]
    ranked = []
    for n in pool:
        s = t21[n]
        diff = {ds: round((s["val_acc_by_ds"][ds] - base["val_acc_by_ds"][ds]) * 100, 4) for ds in step5_setup.DATASETS}
        passed = all(diff[ds] >= -relax_pp - 1e-9 for ds in step5_setup.DATASETS)
        lr = cfg[n]["scrub"]["lr"] if n.startswith("RW_") else 0.0
        ranked.append({"method": n, "passed": passed, "acc_diff_pp": diff, "lr": lr, **s, "seed42": t42[n]})
    ranked.sort(key=lambda r: (not r["passed"], r["val_gap"], -r["val_acc"], r["val_loss"], r["lr"]))
    order42 = sorted(pool, key=lambda n: t42[n]["val_gap"])
    for i, r in enumerate(ranked, 1):
        r["rank"], r["rank42_by_gap"] = i, order42.index(r["method"]) + 1
    return ranked[0]["method"], ranked


def main():
    started = time.perf_counter()
    with A.app.app_context():
        client = A.app.test_client()
        setup = step5_setup.prepare(client)
        G.ensure_experiments(client, setup)
        rows = []
        for key, c in setup["conditions"].items():
            rows += G.run_condition(key, c, candidates())
        chosen, ranked = select(rows)
        chosen_relax, ranked_relax = select(rows, RELAX_PP)
        top = min((r for r in ranked if r["method"].startswith("RW_")),
                  key=lambda r: (r["val_gap"], -r["val_acc"], r["val_loss"], r["lr"]))["method"]
        print(f"\n선정(주): {chosen}  /  선정(−{RELAX_PP:g}%p): {chosen_relax}  /  검증 Gap 1위: {top}", flush=True)
        env = {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               "torch": torch.__version__, "python": sys.version.split()[0]}
        RESULTS.write_text(json.dumps({
            "base_model_name": unlearn_m4.BASE_MODEL_NAME, "base_model_config": unlearn_m4.BASE_MODEL_CONFIG,
            "m4_default": unlearn_m4.DEFAULT_M4, "scrub_default": unlearn_scrub.DEFAULT_SCRUB,
            "grid_a": GRID_A, "grid_b": GRID_B, "relax_pp": RELAX_PP,
            "chosen": chosen, "chosen_relax": chosen_relax, "top": top,
            "refs": [c[0] for c in candidates() if c[1] == "ref"],
            "ranking": ranked, "ranking_relax": ranked_relax, "setup": setup, "rows": rows, "environment": env,
            "total_seconds": round(time.perf_counter() - started, 1),
        }, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(f"저장: {A.rel_path(RESULTS)}  ({time.perf_counter() - started:.0f}s)")


if __name__ == "__main__":
    main()
