"""Ablation 비교 — Flask 없이 쓰는 계산 모듈.

"M4 의 어떤 부분이 효과를 냈는가" 를 같은 실험·같은 Early/Late 이력에서 설정 하나씩만 바꿔 다시 실행해 확인합니다.
B-STEP5-results 브랜치의 STEP 5 Ablation (step5/design.json "3_ablation", followup_v2 의 M2·M3 대조 ablation_results.csv)
중 이 웹 앱의 M4 설정(older / recent 의 lr · steps · restore_best)으로 옮길 수 있는 것만 가져왔습니다.

변형(Variant)  — 모두 "이 실험에서 Episode 가 실제로 해당한 쪽(older 또는 recent)" 의 설정만 바꿉니다.
  full         M4 설정 그대로 (기준)
  no_history   이력 사용 안 함: older · recent 구분 없이 하나의 공통 설정 (lr 0.0001 = M2 의 lr, Update 횟수는 full 과 같게)
               → STEP 5 "이력 제거" (동일 Update 예산, 이력 없이 공통 학습률 하나)
  swapped      older ↔ recent 설정을 서로 뒤집음 → STEP 5 "반대 배정" (이력은 쓰되 방향이 반대)
  equal_steps  Update 횟수를 M2 와 같은 50 으로 맞춤 (lr · 복원 설정은 full 그대로)
               → STEP 5 v2 의 "Update 예산 20/100 vs 50/50" 비교
  no_restore   최적 Step 복원을 끔 (lr · steps 는 full 그대로) → v2 의 "복원 있음/없음"

full 과 설정이 완전히 같은 변형(예: 복원이 원래 꺼져 있는 M4 의 no_restore)은 다시 계산하지 않고 full 결과를 씁니다.
"""
from typing import Optional

import m4

OTHER = {"older": "recent", "recent": "older"}
LABELS = {
    "full": "M4 Full",
    "no_history": "No History",
    "swapped": "Swapped",
    "equal_steps": "Equal Steps",
    "no_restore": "No Restore",
}
SHORT = {"full": "M4", "no_history": "no-hist", "swapped": "swap", "equal_steps": "eq-50", "no_restore": "no-rest"}
DESCRIPTIONS = {
    "full": "저장된 M4의 노출 시점별 학습률·업데이트 횟수·복원 설정을 적용합니다.",
    "no_history": "노출 시점을 구분하지 않고 학습률 0.0001을 적용합니다. 업데이트 횟수는 M4와 동일하며 최적 Step 복원은 적용하지 않습니다.",
    "swapped": "Older와 Recent의 학습 설정을 교환합니다.",
    "equal_steps": f"업데이트 횟수를 M2와 동일한 {m4.BASELINE['older']['steps']}회로 설정합니다. 학습률과 복원 설정은 유지합니다.",
    "no_restore": "최적 Step 복원과 해당 조기 종료를 적용하지 않고 계획된 업데이트를 모두 수행합니다.",
}
ORDER = tuple(LABELS)


def derive(params, applied_bin):
    """M4 설정과 Episode 가 속한 쪽(older / recent)으로 변형 목록을 만듭니다.

    돌려주는 값: [{id, label, short, description, params, applied, same_as}]  (same_as: 앞 변형과 설정이 같으면 그 id)
    """
    params = m4.normalize(params)
    if applied_bin not in m4.BINS:
        raise ValueError("applied_bin 은 older 또는 recent 입니다")
    cur, other = params[applied_bin], params[OTHER[applied_bin]]

    def both(setting):
        return {b: dict(setting) for b in m4.BINS}

    def only_applied(setting):
        return {**{b: dict(params[b]) for b in m4.BINS}, applied_bin: dict(setting)}

    variants = {
        "full": params,
        "no_history": both({"lr": m4.BASELINE[applied_bin]["lr"], "steps": cur["steps"], "restore_best": False}),
        "swapped": {applied_bin: dict(other), OTHER[applied_bin]: dict(cur)},
        "equal_steps": only_applied({**cur, "steps": m4.BASELINE[applied_bin]["steps"]}),
        "no_restore": only_applied({**cur, "restore_best": False}),
    }
    out, seen = [], {}
    for vid in ORDER:
        p = m4.normalize(variants[vid])
        applied = p[applied_bin]
        key = tuple(sorted(applied.items()))
        out.append({"id": vid, "label": LABELS[vid], "short": SHORT[vid], "description": DESCRIPTIONS[vid],
                    "params": p, "applied": applied, "same_as": seen.get(key)})
        seen.setdefault(key, vid)
    return out


def _g(row, group, sub):
    v = (row.get(group) or {}).get(sub)
    return None if v is None else float(v)


def _diff(a, b):
    return None if a is None or b is None else round(a - b, 4)


def deltas(full, row):
    """변형 row 를 full row 와 비교한 차이 (변형 − full). Gap 은 낮을수록, Accuracy 는 높을수록 좋습니다."""
    cf, cr = full.get("cost") or {}, row.get("cost") or {}
    return {
        "gap_forget": _diff(_g(row, "gap", "forget"), _g(full, "gap", "forget")),
        "gap_retain": _diff(_g(row, "gap", "retain"), _g(full, "gap", "retain")),
        "gap_test": _diff(_g(row, "gap", "test"), _g(full, "gap", "test")),
        "gap_reduction_forget": _diff(_g(row, "gap_reduction", "forget"), _g(full, "gap_reduction", "forget")),
        "forget_acc": _diff(_g(row, "accuracy", "forget"), _g(full, "accuracy", "forget")),
        "retain_acc": _diff(_g(row, "accuracy", "retain"), _g(full, "accuracy", "retain")),
        "test_acc": _diff(_g(row, "accuracy", "test"), _g(full, "accuracy", "test")),
        "mia_auc": _diff((row.get("mia") or {}).get("auc"), (full.get("mia") or {}).get("auc")),
        "seconds": _diff(cr.get("seconds"), cf.get("seconds")),
        "gradient_updates": _diff(cr.get("gradient_updates"), cf.get("gradient_updates")),
    }


GAP_EPS = 0.005  # 이보다 작은 Gap 차이는 "차이 없음" 으로 봅니다
ACC_EPS = 0.01  # Accuracy 가 이보다 크게 달라지면 문장에 덧붙입니다
WHAT = {
    "no_history": "이력 제거 시",
    "swapped": "Older·Recent 설정 교환 시",
    "equal_steps": "업데이트 횟수 50회 적용 시",
    "no_restore": "최적 Step 복원 미적용 시",
}


def conclusion(vid, d, same_as=None):
    """변형 하나에 대한 한 줄 결론 (Forget Prediction Gap 기준)."""
    if vid == "full":
        return "비교 기준 (저장된 M4 설정 전체 적용)"
    if same_as:
        return f"{LABELS[vid]}: 적용 설정이 '{LABELS[same_as]}'와 동일하여 해당 결과를 사용합니다."
    g = d.get("gap_forget")
    what = WHAT[vid]
    if g is None:
        return f"{what} 비교할 Prediction Gap 결과가 없습니다."
    if abs(g) < GAP_EPS:
        text = f"{what} M4 Full 대비 Prediction Gap 차이가 기준 미만입니다 ({g:+.3f})."
    elif g > 0:
        text = f"{what} M4 Full 대비 Prediction Gap이 증가했습니다 ({g:+.3f})."
    else:
        text = f"{what} M4 Full 대비 Prediction Gap이 감소했습니다 ({g:+.3f})."
    extra = []
    for key, name in (("retain_acc", "Retain Accuracy"), ("test_acc", "Public Test Accuracy")):
        v = d.get(key)
        if v is not None and abs(v) >= ACC_EPS:
            extra.append(f"{name} {v * 100:+.1f}%p")
    cost = d.get("gradient_updates")
    if cost:
        extra.append(f"업데이트 횟수 {cost:+.0f}회")
    return text + (" · " + ", ".join(extra) if extra else "")


def summarize(variant_rows):
    """[{id, row, same_as, ...}] → 각 변형에 delta, conclusion 을 붙여 돌려줍니다 (full 이 첫 번째여야 함)."""
    full = next(v for v in variant_rows if v["id"] == "full")["row"]
    out = []
    for v in variant_rows:
        d = deltas(full, v["row"]) if v["id"] != "full" else {k: 0.0 for k in deltas(full, full)}
        out.append({**v, "delta": d, "conclusion": conclusion(v["id"], d, v.get("same_as"))})
    return out


def csv_header():
    return ["experiment_id", "unlearning_method_id", "history", "variant", "label", "applied_bin", "lr", "steps",
            "restore_best", "forget_acc", "retain_acc", "test_acc", "gap_forget", "gap_retain", "gap_test",
            "gap_reduction_forget", "mia_auc", "seconds", "gradient_updates", "d_gap_forget", "d_retain_acc",
            "d_test_acc", "d_seconds", "d_gradient_updates", "conclusion"]


def csv_rows(result):
    """저장된 결과(result dict)를 CSV 한 줄씩으로 풉니다 (서버·화면이 같은 열을 씁니다)."""
    rows = []
    for v in result["variants"]:
        r, d, a = v["row"], v["delta"], v["applied"]
        c = r.get("cost") or {}
        rows.append([result["experiment_id"], result["unlearning_method_id"], result["history"], v["id"], v["label"],
                     result["applied_bin"], a["lr"], a["steps"], a["restore_best"],
                     r["accuracy"]["forget"], r["accuracy"]["retain"], r["accuracy"]["test"],
                     r["gap"]["forget"], r["gap"]["retain"], r["gap"]["test"], r["gap_reduction"]["forget"],
                     (r.get("mia") or {}).get("auc"), c.get("seconds"), c.get("gradient_updates"),
                     d.get("gap_forget"), d.get("retain_acc"), d.get("test_acc"), d.get("seconds"),
                     d.get("gradient_updates"), v["conclusion"]])
    return rows


def applied_bin_of(hist: str, batches) -> Optional[str]:
    """Episode 노출 시점으로 이 이력이 older 인지 recent 인지 (m4.exposure_timing 과 같은 규칙)."""
    return m4.exposure_timing(hist, batches)["bin"]

