"""Step 5 실험: M4 v2 + Base 모델 증류(KD). step5_ga.py 와 같은 8조건·이력·지표·선정 규칙을 씁니다.

  python backend/step5_kd.py              # teacher = Base  → artifacts/step5/kd_results.json
  python backend/step5_kd.py --history    # teacher = 삭제 대상 첫 학습 직전 Checkpoint → histkd_results.json
  python backend/step5_kd_report.py [--history]   # 엑셀

--mix (이력 KD + GA → mixkd_results.json) 후보 36개: λ {0.01, 0.03, 0.1} × GA mode {plain, bounded} × β {0.3, 1, 3}
× T {1, 4}, scope 는 all 만 (이력 KD 결과를 보고 정함). 같은 β·T 의 GA 없는 이력 KD 6개는 비교용입니다.

--hw (이력 KD + 이미지별 이력 가중치, GA 없음 → hwkd_results.json) 후보 24개, 결과를 보기 전에 정함:
가중치 {delta, delta_rec} × α {0.5, 1} × β {0.1, 0.3, 1} × T {1, 4}, scope all. 같은 β·T 의 균일 이력 KD 6개는 비교용.
수식은 unlearn_m4 의 설명을 보세요.

--every2 (이력 가중 KD, 삭제 대상 배치를 2 Step 마다 → e2kd_results.json) 후보 8개, 결과를 보기 전에 정함:
delta_rec α 0.5 × β {0.1, 0.3, 0.6, 1} × T {1, 4}. 비교용 E1 은 --hw 의 선정안(매 Step, T 4, β 0.3).

--every34 (3·4 Step 마다 → e34kd_results.json) 후보 20개, 결과를 보기 전에 정함:
every {3, 4} × β {0.1, 0.3, 0.6, 1, 2} × T {1, 4}. 비교용: 매 Step(T 4, β 0.3), 2 Step(T 4, β 0.3 / T 1, β 0.6).

--history 도 결과를 보기 전에 정했습니다: β 에 10 을 더한 36개 (teacher 가 더 가까워 큰 β 를 허용), 나머지 규칙 동일.

결과를 보기 전에 정한 설정
  후보 30개: β {0.03, 0.1, 0.3, 1, 3} × T {1, 2, 4} × scope {all, first_half}
  선정: 시드 21 의 8조건, Validation 채점용 1,000장만 사용. 데이터셋별 평균 검증 정확도가 M4 v2 이상인
        후보 중 두 데이터셋 평균 검증 Gap 이 가장 작은 것. 동점은 검증 정확도 → 검증 손실 → β 작은 순.
        시드 42 는 확인만 합니다. 통과 후보가 없으면 M4 v2 를 유지합니다.
  Ablation (KD 가 선정된 경우만): 이력 제거(+KD), 기본 미세조정(+KD). 같은 계산 예산 대조군은 M4 v2 스텝 2배.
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

RESULTS = G.OUT / "kd_results.json"
KD_WEIGHTS = (0.03, 0.1, 0.3, 1.0, 3.0)
KD_TEMPS = (1.0, 2.0, 4.0)
KD_SCOPES = ("all", "first_half")
GA_REF = "GA_bounded_first_half_0.3"  # 앞선 GA 실험의 검증 1위 GA (비교용)


HISTORY = "--history" in sys.argv
BASE_KD_REF = "KDBASE_all_T1_0.03"  # Base 증류 실험의 선정안 (--history 에서 비교용)
if HISTORY:
    RESULTS = G.OUT / "histkd_results.json"
    KD_WEIGHTS = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)


MIX = "--mix" in sys.argv
MIX_GA, MIX_MODES, MIX_BETAS, MIX_TEMPS = (0.01, 0.03, 0.1), ("plain", "bounded"), (0.3, 1.0, 3.0), (1.0, 4.0)
if MIX:
    RESULTS = G.OUT / "mixkd_results.json"


def mix_candidates():
    out = [(n, "base", cfg) for n, kind, cfg in G.candidates() if kind == "base" or n == GA_REF]

    def kd(t, w):
        return {"weight": w, "temperature": t, "scope": "all", "teacher": "pre_exposure"}

    out += [(f"HKD_T{t:g}_{w:g}", "base", {"kd": kd(t, w)}) for t, w in itertools.product(MIX_TEMPS, MIX_BETAS)]
    for mode, t, w, lam in itertools.product(MIX_MODES, MIX_TEMPS, MIX_BETAS, MIX_GA):
        out.append((f"KD_{mode}_g{lam:g}_T{t:g}_{w:g}", "kd",
                    {"kd": kd(t, w), "ga": {"weight": lam, "mode": mode, "scope": "all"}}))
    return out


HW = "--hw" in sys.argv
HW_MODES, HW_ALPHAS, HW_BETAS, HW_TEMPS = ("delta", "delta_rec"), (0.5, 1.0), (0.1, 0.3, 1.0), (1.0, 4.0)
if HW:
    RESULTS = G.OUT / "hwkd_results.json"


def hw_candidates():
    out = [(n, "base", cfg) for n, kind, cfg in G.candidates() if kind == "base"]

    def kd(t, w, **extra):
        return {"weight": w, "temperature": t, "scope": "all", "teacher": "pre_exposure", **extra}

    out += [(f"HKD_T{t:g}_{w:g}", "base", {"kd": kd(t, w)}) for t, w in itertools.product(HW_TEMPS, HW_BETAS)]
    for mode, a, t, w in itertools.product(HW_MODES, HW_ALPHAS, HW_TEMPS, HW_BETAS):
        out.append((f"KD_{mode.replace('_', '')}_a{a:g}_T{t:g}_{w:g}", "kd",
                    {"kd": kd(t, w, weighting=mode, alpha=a)}))
    return out


E2 = "--every2" in sys.argv
E2_BETAS, E2_TEMPS = (0.1, 0.3, 0.6, 1.0), (1.0, 4.0)
E1_REF = "E1_deltarec_a0.5_T4_0.3"
if E2:
    RESULTS = G.OUT / "e2kd_results.json"


def e2_candidates():
    out = [(n, "base", cfg) for n, kind, cfg in G.candidates() if kind == "base"]

    def kd(t, w, every):
        return {"weight": w, "temperature": t, "scope": "all", "teacher": "pre_exposure",
                "weighting": "delta_rec", "alpha": 0.5, "every": every}

    out.append((E1_REF, "base", {"kd": kd(4.0, 0.3, 1)}))
    out += [(f"KD_e2_T{t:g}_{w:g}", "kd", {"kd": kd(t, w, 2)}) for t, w in itertools.product(E2_TEMPS, E2_BETAS)]
    return out


E34 = "--every34" in sys.argv
E34_EVERY, E34_BETAS, E34_TEMPS = (3, 4), (0.1, 0.3, 0.6, 1.0, 2.0), (1.0, 4.0)
E2_REFS = (("E2_T4_0.3", 4.0, 0.3), ("E2_T1_0.6", 1.0, 0.6))
if E34:
    RESULTS = G.OUT / "e34kd_results.json"


def e34_candidates():
    out = [(n, "base", cfg) for n, kind, cfg in G.candidates() if kind == "base"]

    def kd(t, w, every):
        return {"weight": w, "temperature": t, "scope": "all", "teacher": "pre_exposure",
                "weighting": "delta_rec", "alpha": 0.5, "every": every}

    out.append((E1_REF, "base", {"kd": kd(4.0, 0.3, 1)}))
    out += [(n, "base", {"kd": kd(t, w, 2)}) for n, t, w in E2_REFS]
    out += [(f"KD_e{k}_T{t:g}_{w:g}", "kd", {"kd": kd(t, w, k)})
            for k, t, w in itertools.product(E34_EVERY, E34_TEMPS, E34_BETAS)]
    return out


def kd_id(w, t, scope):
    return f"KD_{scope}_T{t:g}_{w:g}"


def candidates():
    if E34:
        return e34_candidates()
    if E2:
        return e2_candidates()
    if HW:
        return hw_candidates()
    if MIX:
        return mix_candidates()
    out = [c for c in G.candidates() if c[1] == "base" or c[0] == GA_REF]
    out = [(n, "base", cfg) for n, _, cfg in out]
    if HISTORY:
        out.append((BASE_KD_REF, "base", {"kd": {"weight": 0.03, "temperature": 1.0, "scope": "all"}}))
    teacher = "pre_exposure" if HISTORY else "base"
    for scope, t, w in itertools.product(KD_SCOPES, KD_TEMPS, KD_WEIGHTS):
        out.append((kd_id(w, t, scope), "kd",
                    {"kd": {"weight": w, "temperature": t, "scope": scope, "teacher": teacher}}))
    return out


def ablations(kd):
    return [
        ("선정 KD + 이력 제거", "ablation", {"use_history": False, "kd": kd}),
        ("선정 KD + 기본 미세조정", "ablation",
         {"use_history": False, "no_history": {"lr": 1e-4, "max_steps": 50, "loss_check": False, "select": "last"},
          "kd": kd}),
        G.ablations(None)[2],
    ]


def select(rows):
    t21, t42 = G.score_table(rows, 21), G.score_table(rows, 42)
    base = t21["M4 v2"]
    cfg = {c[0]: c[2] for c in candidates()}
    pool = ["M4 v2"] + [n for n in t21 if n.startswith("KD_")]
    ranked = []
    for n in pool:
        s = t21[n]
        diff = {ds: round((s["val_acc_by_ds"][ds] - base["val_acc_by_ds"][ds]) * 100, 4) for ds in step5_setup.DATASETS}
        passed = all(s["val_acc_by_ds"][ds] >= base["val_acc_by_ds"][ds] - 1e-12 for ds in step5_setup.DATASETS)
        beta = cfg[n]["kd"]["weight"] if n.startswith("KD_") else 0.0
        ranked.append({"method": n, "passed": passed, "acc_diff_pp": diff, "beta": beta, **s, "seed42": t42[n]})
    ranked.sort(key=lambda r: (not r["passed"], r["val_gap"], -r["val_acc"], r["val_loss"], r["beta"]))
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
        print(f"\n선정: {chosen}", flush=True)
        chosen_cfg = next(c[2] for c in candidates() if c[0] == chosen)
        if chosen != "M4 v2" and not (MIX or HW or E2 or E34):
            for key, c in setup["conditions"].items():
                rows += G.run_condition(key, c, ablations(chosen_cfg["kd"]))
        env = {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               "torch": torch.__version__, "python": sys.version.split()[0]}
        RESULTS.write_text(json.dumps({
            "base_model_name": unlearn_m4.BASE_MODEL_NAME, "base_model_config": unlearn_m4.BASE_MODEL_CONFIG,
            "m4_default": unlearn_m4.DEFAULT_M4, "kd_grid": {"weight": KD_WEIGHTS, "temperature": KD_TEMPS,
                                                             "scope": KD_SCOPES},
            "ga_ref": None if HW or E2 or E34 else GA_REF, "teacher": "pre_exposure" if HISTORY or MIX or HW or E2 or E34 else "base",
            "e34_grid": {"every": E34_EVERY, "beta": E34_BETAS, "temperature": E34_TEMPS,
                         "e2_refs": [r[0] for r in E2_REFS]} if E34 else None,
            "e2_grid": {"beta": E2_BETAS, "temperature": E2_TEMPS} if E2 else None,
            "hw_grid": {"mode": HW_MODES, "alpha": HW_ALPHAS, "beta": HW_BETAS, "temperature": HW_TEMPS} if HW else None,
            "base_kd_ref": E1_REF if E2 or E34 else "HKD_T4_0.3" if MIX or HW else BASE_KD_REF if HISTORY else None,
            "mix_grid": {"ga": MIX_GA, "mode": MIX_MODES, "beta": MIX_BETAS, "temperature": MIX_TEMPS} if MIX else None, "chosen": chosen, "chosen_config": chosen_cfg, "ranking": ranked, "setup": setup,
            "rows": rows, "environment": env, "total_seconds": round(time.perf_counter() - started, 1),
        }, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(f"저장: {A.rel_path(RESULTS)}  ({time.perf_counter() - started:.0f}s)")


if __name__ == "__main__":
    main()
