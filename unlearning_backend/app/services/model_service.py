"""(B) CNN 학습 · 학습 이력 실험 · 예측 — 현재 MOCK.

API는 이 파일의 함수 시그니처와 반환 형식에만 의존합니다.
B가 실제 PyTorch 코드를 붙일 때는 각 함수 안의 `# MOCK` 블록을 실제 코드로 바꾸고,
반환 dict의 키는 그대로 유지해 주세요. 그러면 프론트엔드와 API는 수정할 필요가 없습니다.

참고 규격 (명세서 6~8장)
- CNN: Conv(3→32)-ReLU-Pool-Conv(32→64)-ReLU-Pool-FC(4096→128)-ReLU-FC(128→10)
- 128차원 특징 → Memory Bank (Base 1,000 + Episode 500, cosine k-NN, k=5)
- P_final = 0.8 × P_CNN + 0.2 × P_kNN
- Base 5 epoch, Adam lr 0.001 / 추가 학습 lr 0.0003, 200 step, batch 50
"""
import hashlib
import json
import os
import time

import numpy as np

from . import mock

MOCK = True  # 실제 구현으로 바꾸면 False로 변경 → API 응답의 "mock" 필드에 반영됨

CNN_WEIGHT, KNN_WEIGHT = 0.8, 0.2
K_NEIGHBORS = 5

DEFAULT_TRAIN_CONFIG = {"epochs": 5, "optimizer": "adam", "lr": 0.001, "batch_size": 50, "seed": 21,
                        "architecture": "cnn_baseline"}
DEFAULT_EXPERIMENT_CONFIG = {"lr": 0.0003, "steps": 200, "batch_size": 50, "optimizer": "adam"}


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def train_model(ctx, model_id, config, out_dir, base_ids):
    """Base 데이터로 CNN을 처음부터 학습합니다.

    인자: base_ids = [(image_id, label)] (삭제 요청의 Base 9,500장 또는 Train 전체)
    반환: {"checkpoint_path", "config_hash", "metrics": {...}}
    """
    os.makedirs(out_dir, exist_ok=True)
    # ---- MOCK 시작: 실제 구현에서는 torch로 학습하고 state_dict를 저장 ----
    rng = mock.rng_for("train", model_id)
    epochs = int(config["epochs"])
    history = []
    for e in range(1, epochs + 1):
        time.sleep(ctx.config["MOCK_STEP_DELAY"])
        history.append({"epoch": e, "train_loss": mock.r(2.0 / e + rng.normal(0, 0.03)),
                        "val_acc": mock.r(0.45 + 0.05 * e + rng.normal(0, 0.01))})
        ctx.report(e / epochs, f"epoch {e}/{epochs}")
    ckpt = os.path.join(out_dir, "checkpoint.json")  # 실제: checkpoint.pt
    with open(ckpt, "w") as f:
        json.dump({"mock": True, "model_id": model_id, "config": config, "n_train": len(base_ids)}, f)
    # ---- MOCK 끝 ----
    return {
        "checkpoint_path": ckpt,
        "config_hash": config_hash(config),
        "metrics": {"history": history, "final_val_acc": history[-1]["val_acc"],
                    "train_time_sec": mock.r(epochs * 12.5, 2), "n_train": len(base_ids)},
    }


def run_schedule(ctx, experiment_id, run, batches, config, base_checkpoint, progress_range=(0, 1)):
    """Base Checkpoint에서 시작해 batches 순서대로 추가 학습합니다 (Early/Late/Reference 공통).

    batches: [(step, phase, [image_ids])]  ← data_service.ordered_batches()
    반환: {"history": [{step, phase, loss, train_acc, val_acc, prediction_gap, episode_images, checkpoint}],
           "checkpoints": [{step, path, size_mb}]}
    실제 구현 시 Step 0/40/100/160/200에서 모델·Optimizer·난수 상태를 저장해야 합니다 (명세서 8.5, 9장 M3).
    """
    from .data_service import CHECKPOINT_STEPS
    rng = mock.rng_for("schedule", experiment_id, run)
    lo, hi = progress_range
    history, checkpoints = [], []
    loss, acc = 1.2, 0.55
    is_ref = run.startswith("r_")
    history.append({"step": 0, "phase": "base", "loss": loss, "train_acc": acc, "val_acc": acc,
                    "prediction_gap": 0.0, "episode_images": 0, "checkpoint": True})
    checkpoints.append({"step": 0, "path": base_checkpoint, "size_mb": 1.1})
    for step, phase, ids in batches:
        # ---- MOCK: 실제로는 여기서 optimizer.step() ----
        loss = max(0.3, loss * 0.995 + rng.normal(0, 0.01) + (0.004 if phase == "E" else 0))
        acc = min(0.9, acc + 0.0008 + rng.normal(0, 0.002))
        gap = 0.0 if is_ref else abs(0.05 + (0.08 if phase == "E" else -0.0003 * step) + rng.normal(0, 0.005))
        is_ckpt = step in CHECKPOINT_STEPS
        history.append({"step": step, "phase": phase, "loss": mock.r(loss), "train_acc": mock.r(acc),
                        "val_acc": mock.r(acc - 0.03), "prediction_gap": mock.r(gap),
                        "episode_images": len(ids) if phase == "E" else 0, "checkpoint": is_ckpt})
        if is_ckpt:
            checkpoints.append({"step": step, "path": f"mock://{experiment_id}/{run}/step{step}.pt",
                                "size_mb": 1.1})
        if step % 20 == 0:
            time.sleep(ctx.config["MOCK_STEP_DELAY"])
            ctx.report(lo + (hi - lo) * step / len(batches), f"{run} step {step}/{len(batches)}")
    return {"history": history, "checkpoints": checkpoints}


# 방법별 정답 확률 수준 (MOCK 전용)
_CONF = {
    # role: episode(forget) / base(retain) / test
    "reference": {"episode": 0.55, "base": 0.75, "test": 0.62},
    "M0": {"episode": 0.88, "base": 0.76, "test": 0.63},
    "M1": {"episode": 0.84, "base": 0.76, "test": 0.63},
    "M2": {"episode": 0.66, "base": 0.77, "test": 0.62},
    "M3": {"episode": 0.56, "base": 0.75, "test": 0.62},
    "M4": {"episode": 0.58, "base": 0.77, "test": 0.63},
}


def predict_sample(experiment_id, method, image_id, label, role, memory_ids):
    """한 이미지의 CNN / k-NN / 결합 예측.

    method: "reference" 또는 M0~M4 (해당 방법 적용 후 모델)
    memory_ids: Memory Bank 후보 [(image_id, label, role)] — M1 이상이면 Episode가 이미 제거된 상태
    반환: {"cnn_probs", "knn_probs", "neighbors": [{image_id, label, role, distance}]}
    """
    # ---- MOCK 시작 ----
    conf = _CONF.get(method, _CONF["M0"])[role]
    # 같은 이미지는 방법이 달라도 공통 성분을 공유 → 방법 간 Prediction Gap이 현실적인 크기가 됨
    shared = mock.rng_for("pred", experiment_id, image_id).normal(0, 1.0, 10)
    rng = mock.rng_for("pred", experiment_id, method, image_id)
    logits = shared + rng.normal(0, 0.25, 10)
    logits[label] += 1.0 + 6.0 * (conf - 0.5)
    cnn = np.exp(logits - logits.max())
    cnn = cnn / cnn.sum()
    cand = [m for m in memory_ids if m[0] != image_id]  # 자기 자신 검색 방지 (명세서 6.2)
    pick = rng.choice(len(cand), K_NEIGHBORS, replace=False) if cand else []
    neighbors = sorted(({"image_id": cand[i][0], "label": cand[i][1], "role": cand[i][2],
                         "distance": mock.r(rng.uniform(0.05, 0.6))} for i in pick), key=lambda n: n["distance"])
    # ---- MOCK 끝 ----
    knn = knn_probs_from_neighbors(neighbors)
    return {"cnn_probs": cnn, "knn_probs": knn, "neighbors": neighbors}


def knn_probs_from_neighbors(neighbors, num_classes=10):
    """k개 이웃의 라벨 투표로 k-NN 확률을 만듭니다 (실제 구현에서도 그대로 사용 가능)."""
    p = np.zeros(num_classes)
    for n in neighbors:
        p[n["label"]] += 1
    return p / p.sum() if p.sum() else np.full(num_classes, 1 / num_classes)


def combine(cnn_probs, knn_probs):
    """명세서 6.3: P_final = 0.8 × P_CNN + 0.2 × P_kNN"""
    return CNN_WEIGHT * np.asarray(cnn_probs) + KNN_WEIGHT * np.asarray(knn_probs)


def predict_holdout(ctx, model_ref, image_ids):
    """Holdout 입력(이미지 ID와 파일)만 보고 예측합니다. 정답 파일은 절대 읽지 않습니다.

    반환: [{"image_id", "pred", "probs"}]
    """
    out = []
    for n, img in enumerate(image_ids):
        # ---- MOCK: 실제로는 holdout/inputs/{img}.png를 열어 모델로 예측 ----
        rng = mock.rng_for("holdout", model_ref, img)
        p = rng.dirichlet(np.ones(10) * 0.3)
        out.append({"image_id": img, "pred": int(np.argmax(p)), "probs": [mock.r(x) for x in p]})
        if n % 100 == 0:
            ctx.report(n / len(image_ids), f"holdout {n}/{len(image_ids)}")
    return out
