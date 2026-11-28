"""학습 이력 실험 + 공개 Unlearning 방법 재현 (명세서 7장, 8장, 9장 M1~M3, 10장).

Flask 와 DB 를 import 하지 않습니다. app.py 가 이미지 배열과 sample_id 를 넘겨줍니다.

같은 Base Checkpoint 에서 4가지 추가 학습(각 200 Step, Batch 50)을 합니다.

  조건      학습 순서                       Episode 사용
  early     E 40배치 → B_core 160배치        500장 × 4회
  late      B_core 160배치 → E 40배치        500장 × 4회
  r_early   B_fill 40배치 → B_core 160배치   0회  (early 의 Reference)
  r_late    B_core 160배치 → B_fill 40배치   0회  (late 의 Reference)

Step 0, 40, 100, 160, 200 에서 Checkpoint(모델 + Optimizer + 난수 상태)를 저장합니다.

Unlearning (early, late 각각):
  M1 Memory Deletion   : Memory Bank 에서 Episode 제거. CNN 은 그대로
  M2 Retain Fine-tuning: M1 + Base 데이터로 50 Step 추가 학습 (lr 0.0001). Reference 도 같은 학습
  M3 Rollback + Replay : early → Base(Step 0)로 복원 후 B_fill → B_core 재학습
                         late  → Step 160 으로 복원 후 B_fill 40배치 재학습
                         결과가 Reference 와 같아야 합니다 (복원 구현 검증)
"""
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve

import cnn

# 명세서 7장 기본값
DEFAULT_CONFIG = {
    "batch_size": 50,
    "lr": 0.0003,           # 추가 학습률
    "episode_repeat": 4,    # Episode 사용 횟수 (이미지당)
    "core_batches": 160,    # B_core
    "fill_batches": 40,     # B_fill
    "ft_steps": 50,         # Retain Fine-tuning Step
    "ft_lr": 0.0001,        # Fine-tuning 학습률
    "rollback_tolerance": 1e-4,  # Rollback 과 Reference 의 확률 차이 허용치
}
CHECKPOINT_STEPS = (0, 40, 100, 160, 200)

# 조건별 배치 순서 (명세서 8.3, 8.4)
SCHEDULES = {
    "early": ("E", "B_core"),
    "late": ("B_core", "E"),
    "r_early": ("B_fill", "B_core"),
    "r_late": ("B_core", "B_fill"),
}
REFERENCE_OF = {"early": "r_early", "late": "r_late"}
SUBSETS = ("forget", "retain", "test")


# ----------------------------------------------------------------- 배치 만들기 (8.2)
def make_batches(base_ids, episode_ids, seed, config):
    """B_core / B_fill / E / Retain(Fine-tuning 용) 배치를 seed 로 만듭니다.

    - B_core: Base 를 섞은 뒤 앞에서 8,000장 (중복 없음) → 160배치
    - B_fill: 남은 Base 1,500장 + B_core 에서 500장 → 40배치
    - E     : Episode 500장을 4번 섞어 이어 붙임 → 40배치 (각 이미지 정확히 4회)
    - retain: Fine-tuning 용 Base 2,500장 → 50배치 (모든 방법·Reference 에 같은 배치)
    """
    bs = config["batch_size"]
    rng = np.random.default_rng(seed)
    base = np.array(sorted(base_ids))
    episode = np.array(sorted(episode_ids))

    perm = rng.permutation(base)
    n_core = config["core_batches"] * bs
    n_fill = config["fill_batches"] * bs
    core = perm[:n_core]
    rest = perm[n_core:]
    if len(rest) < n_fill:  # Base 가 모자라면 B_core 에서 겹치지 않게 더 뽑습니다
        rest = np.concatenate([rest, rng.choice(core, n_fill - len(rest), replace=False)])
    fill = rng.permutation(rest[:n_fill])

    e = np.concatenate([rng.permutation(episode) for _ in range(config["episode_repeat"])])
    retain = rng.choice(base, config["ft_steps"] * bs, replace=len(base) < config["ft_steps"] * bs)

    return {
        "B_core": core.reshape(-1, bs),
        "B_fill": fill.reshape(-1, bs),
        "E": e.reshape(-1, bs),
        "retain": retain.reshape(-1, bs),
    }


def plan(condition, batches):
    """조건 하나의 Step 순서: [(batch_set 이름, sample_id 배열), ...] 200개."""
    return [(name, ids) for name in SCHEDULES[condition] for ids in batches[name]]


def segments(condition, batches):
    """타임라인 그리기용 구간: [{start, end, batch_set}] (start 는 0부터, end 는 포함하지 않음)."""
    out, start = [], 0
    for name in SCHEDULES[condition]:
        end = start + len(batches[name])
        out.append({"start": start, "end": end, "batch_set": name})
        start = end
    return out


# ----------------------------------------------------------------- 학습 / Checkpoint
class ImageStore:
    """sample_id → 이미지·라벨. 학습 배치를 만들 때 씁니다."""

    def __init__(self, ids, images, labels):
        self.index = {s: i for i, s in enumerate(ids)}
        self.images = images
        self.labels = np.asarray(labels, dtype=np.int64)

    def batch(self, ids):
        idx = [self.index[s] for s in ids]
        x = cnn.to_tensor(self.images[idx]).to(cnn.DEVICE)
        y = torch.tensor(self.labels[idx], dtype=torch.long).to(cnn.DEVICE)
        return x, y


def train_steps(model, optimizer, steps, store):
    """steps = [(batch_set, ids), ...] 를 순서대로 1 Step 씩 학습합니다. 섞지 않습니다."""
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for _, ids in steps:
        x, y = store.batch(ids)
        optimizer.zero_grad()
        loss_fn(model(x), y).backward()
        optimizer.step()
    model.eval()


def save_checkpoint(path, model, optimizer, condition, step, steps_done):
    """모델 + Optimizer + 난수 상태 + Step + 지금까지의 배치 일정을 저장합니다 (명세서 M3)."""
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
        "condition": condition,
        "step": step,
        "batch_sets": [name for name, _ in steps_done],
    }, path)
    return Path(path).stat().st_size


def load_checkpoint(path, lr):
    """Checkpoint 를 읽어 (모델, Optimizer, step) 을 돌려줍니다. 난수 상태도 되돌립니다."""
    ckpt = torch.load(path, map_location=cnn.DEVICE, weights_only=False)
    model = cnn.SpecCNN().to(cnn.DEVICE)
    model.load_state_dict(ckpt["model"])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    optimizer.load_state_dict(ckpt["optimizer"])
    torch.set_rng_state(ckpt["torch_rng"])
    np.random.set_state(ckpt["numpy_rng"])
    return model, optimizer, ckpt["step"]


def load_model(path):
    """가중치만 읽습니다. base.pt(state_dict) 와 이 파일의 Checkpoint({"model": ...}) 둘 다 됩니다."""
    obj = torch.load(path, map_location=cnn.DEVICE, weights_only=False)
    model = cnn.SpecCNN().to(cnn.DEVICE)
    model.load_state_dict(obj["model"] if "model" in obj else obj)
    model.eval()
    return model


def start_from_base(base_path, lr, seed):
    """Checkpoint 에서 시작하는 모델과 새 Optimizer (명세서 8.1: Optimizer 를 같은 설정으로 초기화)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = load_model(base_path)
    return model, torch.optim.Adam(model.parameters(), lr=lr)


def run_condition(condition, base_path, batches, store, config, seed, ckpt_dir, on_checkpoint):
    """조건 하나를 200 Step 학습하며 CHECKPOINT_STEPS 마다 저장하고 on_checkpoint(step, model) 을 부릅니다."""
    steps = plan(condition, batches)
    model, optimizer = start_from_base(base_path, config["lr"], seed)
    checkpoints, done = [], 0
    started = time.perf_counter()
    for stop in CHECKPOINT_STEPS:
        train_steps(model, optimizer, steps[done:stop], store)
        done = stop
        path = Path(ckpt_dir) / f"{condition}_step{stop:03d}.pt"
        size = save_checkpoint(path, model, optimizer, condition, stop, steps[:stop])
        checkpoints.append({"step": stop, "path": path, "size_bytes": size})
        on_checkpoint(stop, model)
    return model, checkpoints, {
        "seconds": round(time.perf_counter() - started, 3),
        "gradient_updates": len(steps),
        "checkpoint_bytes": sum(c["size_bytes"] for c in checkpoints),
    }


def exposure_rows(condition, batches):
    """노출 로그: Step 마다 어떤 sample_id 를 어떤 순서로 학습했는지 (명세서 8.5)."""
    rows = []
    for step, (name, ids) in enumerate(plan(condition, batches), start=1):
        for pos, sample_id in enumerate(ids):
            rows.append({"condition": condition, "step": step, "batch_set": name,
                         "position": pos, "sample_id": str(sample_id)})
    return rows


def write_exposure_log(path, batches):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["condition", "step", "batch_set", "position", "sample_id"])
        writer.writeheader()
        for condition in SCHEDULES:
            writer.writerows(exposure_rows(condition, batches))


def episode_exposure(condition, batches, episode_ids):
    """Episode 이미지별 (처음 학습한 step, 마지막 step, 횟수)."""
    first, last, count = {}, {}, {}
    for step, (_, ids) in enumerate(plan(condition, batches), start=1):
        for s in ids:
            s = str(s)
            first.setdefault(s, step)
            last[s] = step
            count[s] = count.get(s, 0) + 1
    return {s: {"first_step": first.get(s), "last_step": last.get(s), "count": count.get(s, 0)}
            for s in episode_ids}


def protocol_checks(batches, episode_ids, base_hash, checkpoint_hashes, ckpt_paths):
    """Step 3 필수 프로토콜을 확인합니다."""
    def uses(condition, ids_filter):
        counts = {}
        for name, ids in plan(condition, batches):
            for s in ids:
                if s in ids_filter:
                    counts[s] = counts.get(s, 0) + 1
        return counts

    ep = set(episode_ids)
    early_ep, late_ep = uses("early", ep), uses("late", ep)
    core_of = {c: sorted(str(s) for n, ids in plan(c, batches) if n == "B_core" for s in ids)
               for c in ("early", "late")}
    ckpt_keys_ok = True
    for p in ckpt_paths:
        keys = torch.load(p, map_location="cpu", weights_only=False).keys()
        ckpt_keys_ok &= {"model", "optimizer", "torch_rng", "numpy_rng", "step"} <= set(keys)
    return {
        "same_base_checkpoint": all(h == base_hash for h in checkpoint_hashes.values()),
        "same_total_steps": len({len(plan(c, batches)) for c in SCHEDULES}) == 1,
        "episode_used_4_times_each": all(
            len(u) == len(ep) and set(u.values()) == {4} for u in (early_ep, late_ep)),
        "same_b_core_early_late": core_of["early"] == core_of["late"],
        "same_e_batches_early_late": True,  # 같은 batches["E"] 배열을 그대로 씀
        "reference_episode_uses": sum(uses("r_early", ep).values()) + sum(uses("r_late", ep).values()),
        "checkpoint_has_optimizer_rng": bool(ckpt_keys_ok),
    }


def state_hash(model):
    """모델 파라미터 해시 (같은 Base Checkpoint 에서 시작했는지 확인용)."""
    import hashlib
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


# ----------------------------------------------------------------- Unlearning M2, M3
def fine_tune(start_path, batches, store, config, seed):
    """M2: Step 200 Checkpoint 의 CNN 을 Base 로 50 Step 추가 학습 (lr 0.0001, Optimizer 새로)."""
    model, optimizer = start_from_base(start_path, config["ft_lr"], seed)
    started = time.perf_counter()
    train_steps(model, optimizer, [("retain", ids) for ids in batches["retain"]], store)
    return model, {"seconds": round(time.perf_counter() - started, 3),
                   "gradient_updates": len(batches["retain"])}


def rollback_replay(history, ckpt_dir, base_path, batches, store, config, seed):
    """M3: Episode 를 쓰기 전 상태로 되돌린 뒤 Base 로 다시 학습합니다.

    early: Base(Step 0) 로 복원 → B_fill → B_core (= r_early 일정)
    late : Step 160 Checkpoint 로 복원 (Optimizer·난수 포함) → B_fill 40배치 (= r_late 일정)
    """
    started = time.perf_counter()
    if history == "early":
        model, optimizer = start_from_base(base_path, config["lr"], seed)
        steps = plan("r_early", batches)
        restored = 0
    else:
        restored = len(batches["B_core"])
        model, optimizer, _ = load_checkpoint(Path(ckpt_dir) / f"late_step{restored:03d}.pt", config["lr"])
        steps = plan("r_late", batches)[restored:]
    train_steps(model, optimizer, steps, store)
    return model, {"seconds": round(time.perf_counter() - started, 3),
                   "gradient_updates": len(steps), "restored_step": restored}


# ----------------------------------------------------------------- 평가 (10장)
def per_sample_loss(probs, labels):
    return -np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, None))


def prediction_gap(p, q):
    """Gap(x) = 0.5 × Σ_c |P_model(c|x) − P_reference(c|x)| (샘플별)."""
    return 0.5 * np.abs(p - q).sum(axis=1)


def mia_pairs(forget_labels, test_labels, seed, cap_per_class=None):
    """MIA Non-member 후보: Public Test 에서 Episode 와 클래스 분포가 같게 고릅니다.

    S1: 클래스마다 50장 → 500 대 500 / S2: 클래스 3 의 Episode 200장 + Public Test 200장
    (클래스마다 min(Episode 수, Public Test 수) 장씩)
    """
    rng = np.random.default_rng(seed)
    members, nonmembers = [], []
    for c in np.unique(forget_labels):
        f_idx = np.flatnonzero(forget_labels == c)
        t_idx = np.flatnonzero(test_labels == c)
        n = min(len(f_idx), len(t_idx))
        if cap_per_class:
            n = min(n, cap_per_class)
        members.extend(sorted(rng.choice(f_idx, n, replace=False)))
        nonmembers.extend(sorted(rng.choice(t_idx, n, replace=False)))
    return np.array(members, dtype=int), np.array(nonmembers, dtype=int)


def mia(forget_probs, forget_labels, test_probs, test_labels, pairs):
    """Loss 기반 MIA: loss 가 작을수록 Member 로 봅니다. ROC-AUC 0.5 = 구분 못함(삭제가 잘 됨)."""
    m, n = pairs
    loss = np.concatenate([per_sample_loss(forget_probs[m], forget_labels[m]),
                           per_sample_loss(test_probs[n], test_labels[n])])
    y = np.concatenate([np.ones(len(m)), np.zeros(len(n))])
    fpr, tpr, _ = roc_curve(y, -loss)
    return {
        "auc": round(float(roc_auc_score(y, -loss)), 4),
        "fpr": [round(float(v), 4) for v in fpr],
        "tpr": [round(float(v), 4) for v in tpr],
        "members": int(len(m)), "nonmembers": int(len(n)),
    }


def accuracy(probs, labels):
    return round(float((probs.argmax(1) == labels).mean()), 4)


def class_accuracy(probs, labels, num_classes=10):
    pred = probs.argmax(1)
    return [round(float((pred[labels == c] == c).mean()), 4) if (labels == c).any() else None
            for c in range(num_classes)]


def mean_loss(probs, labels):
    return round(float(per_sample_loss(probs, labels).mean()), 4)


def mean_gap(p, q):
    return round(float(prediction_gap(p, q).mean()), 4)
