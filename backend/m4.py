"""M4 (History-aware Retain Fine-tuning) — Flask 없이 쓰는 계산 모듈.

B-STEP5-results 브랜치의 step5/method.py (M4 v1), step5/followup_v2/train.py (M4 v2) 와 같은 규칙을
이 웹 앱의 Early/Late 실험 구조(history.py)에 맞게 옮긴 것입니다.

규칙 (STEP 5 설계 · design.json "decisions_for_final_report")
  1. 이력 읽기   삭제 요청(Episode)의 이미지가 학습 이력(200 Step)에서 마지막으로 나온 Step 을 찾습니다.
                 전체의 앞쪽 절반(≤ 100 Step)에 끝났으면 older(오래된 노출), 뒤쪽이면 recent(최근 노출).
                 (이 규칙은 노출 Step 만 봅니다. 데이터셋·정답·성능·'Early/Late' 글자는 보지 않습니다.)
  2. 설정 배정   older / recent 각각에 Fine-tuning 학습률·Update 횟수(cap)·"최적 Step 복원"을 따로 정합니다.
  3. Fine-tuning M2 와 같습니다. Step 200 Checkpoint 에서 시작, 새 Adam, 전체 계층, Retain(Base) 배치만 사용
                 (Episode 는 절대 넣지 않음), 배치 크기 50. 배치는 앞에서부터 같은 순서로 씁니다.
  4. 최적 Step 복원(선택) 10 Update 마다 Validation Cross-Entropy 를 재서 가장 낮았던 시점의 가중치로 되돌립니다.
                 연속 2번 나아지지 않으면 거기서 멈춥니다 (step5/supplement_v1/common.py 의 Stopper 와 같은 규칙).

그래서 기본값(older = recent = lr 0.0001 · 50 Update · 복원 없음)은 기존 M2 와 완전히 같은 계산입니다.

이 파일의 PRESETS
  baseline  M2 와 같음 (lr 0.0001 · 50 Update)
  v1        STEP 5 M4 v1 — older lr 0.000025, recent lr 0.0003, 둘 다 50 Update (Update 예산을 M2 와 같게 유지)
  v2        STEP 5 M4 v2 — older lr 0.000025 · 20 Update + 최적 Step 복원, recent lr 0.0003 · 100 Update
"""
import copy
import time

import numpy as np
import torch

import cnn
import history
import improve

BINS = ("older", "recent")
MIDPOINT_FRACTION = 0.5  # step5/design.json
CHECK_EVERY = 10  # Validation CE 를 재는 간격 (step5/supplement_v1/design.json "interval")
PATIENCE = 2  # 연속으로 나아지지 않으면 멈추는 횟수 (같은 파일 "patience")
LR_RANGE = (1e-6, 1e-2)
STEPS_RANGE = (1, 200)

BASELINE = {b: {"lr": history.DEFAULT_CONFIG["ft_lr"], "steps": history.DEFAULT_CONFIG["ft_steps"],
                "restore_best": False} for b in BINS}
PRESETS = {
    "baseline": {
        "label": "Baseline (M2 기본 설정)",
        "description": "Older·Recent 모두 학습률 0.0001, 업데이트 50회, 최적 Step 복원 미적용입니다. M2와 동일한 학습 설정을 비교 기준으로 사용합니다.",
        "params": BASELINE,
    },
    "v1": {
        "label": "M4 v1 (50 / 50)",
        "description": "Older 학습률 0.000025, Recent 학습률 0.0003을 적용합니다. 업데이트 횟수는 모두 50회로 고정하여 노출 시점별 학습률 차이를 비교합니다.",
        "params": {"older": {"lr": 2.5e-5, "steps": 50, "restore_best": False},
                   "recent": {"lr": 3e-4, "steps": 50, "restore_best": False}},
    },
    "v2": {
        "label": "M4 v2 (20 / 100)",
        "description": "Older는 학습률 0.000025, 업데이트 20회와 최적 Step 복원을 적용합니다. Recent는 학습률 0.0003, 업데이트 100회를 적용하며 복원은 사용하지 않습니다. 설정별 성능과 계산 비용을 함께 비교합니다.",
        "params": {"older": {"lr": 2.5e-5, "steps": 20, "restore_best": True},
                   "recent": {"lr": 3e-4, "steps": 100, "restore_best": False}},
    },
}


def normalize(params):
    """M4 방법 설정을 확인해 {"older": {...}, "recent": {...}} 로 돌려줍니다. 틀리면 ValueError."""
    params = params or {}
    unknown = set(params) - set(BINS)
    if unknown:
        raise ValueError(f"older / recent 만 쓸 수 있습니다 ({sorted(unknown)})")
    out = {}
    for b in BINS:
        p = {**BASELINE[b], **(params.get(b) or {})}
        extra = set(p) - {"lr", "steps", "restore_best"}
        if extra:
            raise ValueError(f"{b}: 알 수 없는 설정 {sorted(extra)} (lr, steps, restore_best 만 가능)")
        lr, steps, rb = p["lr"], p["steps"], p["restore_best"]
        if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not LR_RANGE[0] <= lr <= LR_RANGE[1]:
            raise ValueError(f"{b}.lr 은 {LR_RANGE[0]} ~ {LR_RANGE[1]} 사이의 숫자여야 합니다")
        if isinstance(steps, bool) or not isinstance(steps, int) or not STEPS_RANGE[0] <= steps <= STEPS_RANGE[1]:
            raise ValueError(f"{b}.steps 는 {STEPS_RANGE[0]} ~ {STEPS_RANGE[1]} 의 정수여야 합니다")
        if not isinstance(rb, bool):
            raise ValueError(f"{b}.restore_best 는 true / false 여야 합니다")
        if rb and steps < CHECK_EVERY:
            raise ValueError(f"{b}: 최적 Step 복원은 steps 가 {CHECK_EVERY} 이상일 때만 쓸 수 있습니다")
        out[b] = {"lr": float(lr), "steps": steps, "restore_best": rb}
    return out


def matches_baseline(params):
    return normalize(params) == BASELINE


def exposure_timing(hist, batches, episode_ids=None):
    """Episode 이미지가 마지막으로 학습된 Step 으로 older / recent 를 정합니다 (실제 실행한 배치만 봅니다)."""
    plan = history.plan(hist, batches)
    ep = {str(s) for s in (episode_ids if episode_ids is not None else batches["E"].ravel())}
    seen = [i for i, (_, ids) in enumerate(plan, 1) if ep.intersection(str(s) for s in ids)]
    if not seen:
        raise ValueError("학습 이력에 Episode 가 한 번도 나오지 않아 노출 시점을 알 수 없습니다")
    last = seen[-1]
    return {"first": seen[0], "last": last, "age": len(plan) - last,
            "bin": "older" if last <= len(plan) * MIDPOINT_FRACTION else "recent"}


class _Stopper:
    """step5/supplement_v1/common.py 의 Stopper: 가장 낮은 CE 를 기억, 연속 PATIENCE 번 못 나아지면 멈춤."""

    def __init__(self):
        self.misses, self.best, self.selected = 0, float("inf"), None

    def check(self, step, loss):
        improved = loss < self.best
        self.misses = 0 if improved else self.misses + 1
        if improved:
            self.best, self.selected = loss, step
        return improved, self.misses >= PATIENCE


def _val_ce(model, validation):
    probs, _ = cnn.predict(model, validation[2])
    labels = np.asarray(validation[1])
    return float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, None)).mean())


def fine_tune(start_path, batches, store, config, seed, setting, validation=None):
    """older / recent 한 가지 설정으로 Retain Fine-tuning. 돌려주는 값: (모델, 비용 dict)."""
    steps = setting["steps"]
    ids = improve.retain_batches(batches, store, {**config, "ft_steps": steps}, seed, "random")
    model, optimizer = history.start_from_base(start_path, setting["lr"], seed)
    started = time.perf_counter()
    if not setting["restore_best"]:
        history.train_steps(model, optimizer, [("retain", b) for b in ids], store)
        return model, {"seconds": round(time.perf_counter() - started, 3), "gradient_updates": steps,
                       "eval_seconds": 0.0, "planned_steps": steps, "best_step": steps, "stopped_early": False}
    if validation is None:
        raise ValueError("최적 Step 복원에는 Validation 집합이 필요합니다")
    stopper, snap, done, eval_seconds = _Stopper(), None, 0, 0.0
    selected = steps
    for i in range(CHECK_EVERY, steps + 1, CHECK_EVERY):
        history.train_steps(model, optimizer, [("retain", b) for b in ids[i - CHECK_EVERY:i]], store)
        done = i
        t = time.perf_counter()
        improved, stop = stopper.check(i, _val_ce(model, validation))
        eval_seconds += time.perf_counter() - t
        if improved:
            snap = copy.deepcopy(model.state_dict())
        if stop:
            break
    if not stop and done < steps:  # steps 가 10 의 배수가 아닐 때 남은 Update
        history.train_steps(model, optimizer, [("retain", b) for b in ids[done:steps]], store)
        done = steps
        improved, _ = stopper.check(done, _val_ce(model, validation))
        if improved:
            snap = copy.deepcopy(model.state_dict())
    if snap is not None:
        model.load_state_dict(snap)
        selected = stopper.selected
    model.eval()
    return model, {"seconds": round(time.perf_counter() - started, 3), "gradient_updates": done,
                   "eval_seconds": round(eval_seconds, 3), "planned_steps": steps, "best_step": selected,
                   "stopped_early": done < steps}


def run(hist, ckpt_dir, batches, store, config, seed, params, validation=None, final_step=200):
    """한 이력(early / late)에 M4 를 적용합니다.

    돌려주는 값: (모델, 같은 설정으로 Fine-tuning 한 Reference 모델, 비용 dict, 정책 dict)
    Reference 도 같은 추가 학습을 받는 것은 M2 와 같은 방식입니다 (gap_vs_reference_ft 계산용).
    """
    params = normalize(params)
    timing = exposure_timing(hist, batches)
    setting = params[timing["bin"]]
    ref = history.REFERENCE_OF[hist]
    model, cost = fine_tune(ckpt_dir / f"{hist}_step{final_step:03d}.pt", batches, store, config, seed, setting, validation)
    ref_model, _ = fine_tune(ckpt_dir / f"{ref}_step{final_step:03d}.pt", batches, store, config, seed, setting, validation)
    policy = {"timing": timing, "bin": timing["bin"], "applied": setting, "params": params}
    return model, ref_model, cost, policy
