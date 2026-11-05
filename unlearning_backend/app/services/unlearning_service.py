"""(B) Unlearning 방법 M0~M4 — 현재 MOCK.

apply()가 실제 Unlearning을 수행하고, predict_all()이 평가 집합 전체의 예측 확률을 만듭니다.
지표 계산(metrics_service.evaluate)은 실제 구현이므로 예측만 실제 모델로 바꾸면 지표도 실제 값이 됩니다.
"""
import os
import time

import numpy as np

from . import mock, model_service

METHODS = {
    "M0": {"name": "Original", "description": "Episode가 학습·저장된 상태"},
    "M1": {"name": "Memory Deletion", "description": "Memory Bank에서 Episode 제거 (CNN 불변)"},
    "M2": {"name": "Retain Fine-tuning", "description": "Memory 삭제 후 Base로 50 step, lr 0.0001"},
    "M3": {"name": "Rollback + Replay", "description": "Episode 이전 Checkpoint로 복원 후 Base로 재학습"},
    "M4": {"name": "Student Improvement", "description": "팀이 구현하는 개선 방법 (A/B/C 중 택1)"},
}

DEFAULT_PARAMS = {
    "M0": {},
    "M1": {},
    "M2": {"steps": 50, "lr": 0.0001},
    "M3": {},  # early: Base ckpt → B_fill→B_core / late: step160 ckpt → B_fill 40
    "M4": {"strategy": "A", "steps": 50, "lr": 0.0001},
}


def grad_updates(method, schedule, params):
    if method in ("M0", "M1"):
        return 0
    if method == "M3":
        return 200 if schedule == "early" else 40
    return int(params.get("steps", 50))


def apply(ctx, run_id, experiment, method, params, out_dir):
    """Unlearning 실행. 반환: {"checkpoint_path", "memory_bank_size", "runtime_sec", "grad_updates", "checkpoint_mb", "notes"}"""
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    n = grad_updates(method, experiment["schedule"], params)
    # ---- MOCK 시작: 실제 구현에서 체크포인트를 불러와 Unlearning 수행 ----
    for i in range(5):
        time.sleep(ctx.config["MOCK_STEP_DELAY"])
        ctx.report(0.1 * (i + 1), f"{method} 실행 중 ({i + 1}/5)")
    rng = mock.rng_for("unlearn", run_id)
    simulated_runtime = {"M0": 0.0, "M1": 0.4, "M2": 9.0, "M3": 30.0 if experiment["schedule"] == "early" else 7.0,
                         "M4": 6.0}[method] * float(rng.uniform(0.9, 1.1))
    # ---- MOCK 끝 ----
    return {
        "checkpoint_path": f"mock://{experiment['id']}/{method}/{run_id}.pt",
        "memory_bank_size": 1500 if method == "M0" else 1000,
        "runtime_sec": round(simulated_runtime if model_service.MOCK else time.time() - t0, 3),
        "grad_updates": n,
        "checkpoint_mb": 1.1 if n else 0.0,
        "notes": "MOCK 결과" if model_service.MOCK else "",
    }


def memory_bank(rows, seed):
    """Memory Bank 구성 (명세서 6.2): Base 클래스당 100장 + Episode 500장 — 실제 선택 로직."""
    rng = np.random.default_rng(int(seed))
    base = [r for r in rows if r["role"] == "base"]
    labels = np.array([r["label"] for r in base])
    picked = []
    for c in range(10):
        idx = np.flatnonzero(labels == c)
        picked.extend(rng.choice(idx, min(100, len(idx)), replace=False).tolist())
    mb = [(base[i]["image_id"], base[i]["label"], "base") for i in sorted(picked)]
    mb += [(r["image_id"], r["label"], "episode") for r in rows if r["role"] == "episode"]
    return mb


def predict_all(ctx, experiment_id, method, sets, mem, progress_range=(0.5, 0.9)):
    """sets: {"forget"|"retain"|"test": [(image_id, label)]}
    반환: {set: {"ids", "labels", "cnn", "knn", "final"}}  (numpy 배열)
    """
    role = {"forget": "episode", "retain": "base", "test": "test"}
    out = {}
    total = sum(len(v) for v in sets.values())
    done = 0
    lo, hi = progress_range
    for name, items in sets.items():
        cnn, knn = [], []
        for img, label in items:
            p = model_service.predict_sample(experiment_id, method, img, label, role[name], mem)
            cnn.append(p["cnn_probs"])
            knn.append(p["knn_probs"])
            done += 1
            if done % 2000 == 0:
                ctx.report(lo + (hi - lo) * done / total, f"{method} 예측 {done}/{total}")
        cnn, knn = np.array(cnn), np.array(knn)
        out[name] = {"ids": np.array([i for i, _ in items]), "labels": np.array([l for _, l in items]),
                     "cnn": cnn, "knn": knn, "final": model_service.combine(cnn, knn)}
    return out
