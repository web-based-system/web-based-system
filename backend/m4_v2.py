"""Final image unlearning rule M4_20on_100off for the Project 6 web backend."""
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import cnn
import history
import improve

POLICY_ID = "M4_20on_100off"
B2 = {"model_tag": "B2", "architecture": "wide", "epochs": 5, "batch_size": 50,
      "optimizer": "adam", "lr": 0.001, "weight_decay": 0.0001}


def check_base(config):
    """Confirm the Base training recipe before advertising a run as the final M4."""
    actual = improve.normalize_config(config)
    expected = improve.normalize_config(B2)
    for key in ("architecture", "epochs", "batch_size", "optimizer", "lr", "weight_decay",
                "batchnorm", "dropout", "augmentation", "lr_schedule", "label_smoothing"):
        if actual[key] != expected[key]:
            raise ValueError(f"M4 v2의 B2 Base 설정은 {key}={expected[key]}입니다.")
    if actual["early_stopping"]["enabled"]:
        raise ValueError("M4 v2에는 Base 조기 종료를 끄고 학습한 B2를 사용하세요.")


def validation_indices(ids, seed):
    """Look up the original ID-hash split in its original order, using training IDs only."""
    raw_ids = list(map(str, ids))
    if not raw_ids:
        raise ValueError("검증 이미지 ID가 비어 있습니다.")
    dataset = raw_ids[0].split("_")[0]
    index = {}
    for pos, sample_id in enumerate(raw_ids):
        raw_index = int(sample_id.rsplit("_", 1)[-1])
        if sample_id not in (f"{dataset}_train_{raw_index:06d}", f"{dataset}_v1_train_{raw_index:06d}"):
            raise ValueError(f"다른 데이터셋 또는 train 이외의 검증 ID: {sample_id}")
        index[raw_index] = pos
    with Path(__file__).with_name("m4_v2_validation.json").open(encoding="utf-8") as f:
        roles = json.load(f).get(f"{dataset}_seed{seed}")
    if (not roles or len(index) != len(raw_ids)
            or set(index) != set(roles["monitor"] + roles["score"])):
        raise ValueError("검증 ID가 확정 분할과 다릅니다. 이 데이터셋의 시드 21 또는 42 분할을 확인하세요.")
    return [index[n] for n in roles["monitor"]], [index[n] for n in roles["score"]]


def retain_batches(prefix, train_ids, episode, seed, steps):
    """Use the M2 prefix, then draw distinct unused retain IDs as in the STEP 4/5 study."""
    base = set(train_ids) - episode
    first = np.asarray(prefix)
    if first.ndim != 2 or first.shape[0] < 50 or first.shape[1] != 50:
        raise ValueError("M4 v2에는 50장씩 구성된 기본 유지 배치 50개가 필요합니다.")
    first = first[:50]
    used = set(first.ravel())
    if len(used) != first.size or not used <= base:
        raise ValueError("기본 유지 배치에 중복 ID 또는 삭제 대상이 있습니다.")
    if steps <= 50:
        return first[:steps]
    extra = np.random.default_rng(seed).choice(sorted(base - used), (steps - 50) * 50, replace=False)
    return np.concatenate([first, extra.reshape(-1, 50)])


@torch.no_grad()
def monitor_loss(model, x, labels):
    model.eval()
    probs = torch.cat([model(b).softmax(1) for b in x.split(256)]).cpu().numpy()
    target = probs[np.arange(len(labels)), labels].astype(np.float64)
    loss = float(-np.log(np.maximum(target, 1e-12)).mean())
    if not np.isfinite(loss):
        raise ValueError("검증 손실이 유한한 값이어야 합니다.")
    return loss


def run(start_path, condition, batches, store, episode_ids, validation, seed):
    """Return the selected CNN and a serializable log. Start from this run's Original."""
    episode = set(episode_ids)
    if condition not in ("early", "late"):
        raise ValueError("삭제 전 모델은 Early 또는 Late 이력에서 선택하세요.")
    exposure = history.episode_exposure(condition, batches, episode)
    if (len(history.plan(condition, batches)) != 200
            or len(episode) != 500 or any(e["count"] != 4 for e in exposure.values())):
        raise ValueError("M4 v2는 200스텝에서 삭제 대상 500장을 각 4회 사용한 학습 이력을 요구합니다.")
    last = max(e["last_step"] for e in exposure.values())
    older = last <= 100
    rate, steps = (0.000025, 20) if older else (0.0003, 100)
    steps_ids = retain_batches(batches["retain"], store.index, episode, seed, steps)
    model, optimizer = history.start_from_base(start_path, rate, seed)
    if not (hasattr(model, "arch_config") and tuple(model.features[3].weight.shape[:2]) == (128, 64)):
        raise ValueError("B2 채널 64·128 체크포인트를 선택하세요.")
    device = next(model.parameters()).device
    if older:
        ids, labels, images = validation
        pos, _ = validation_indices(ids, seed)
        monitor_x = cnn.to_tensor(images[pos]).contiguous().to(device)
        monitor_y = np.asarray(labels)[pos]
    # Contiguous NCHW is the layout used for the original research run.
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    checks = []
    best_loss = float("inf")
    selected = steps
    best = None
    model.train()
    for step, batch in enumerate(steps_ids, 1):
        x, y = store.batch(batch)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x.contiguous()), y)
        loss.backward()
        optimizer.step()
        if older and step in (10, 20):
            value = monitor_loss(model, monitor_x, monitor_y)
            checks.append({"step": step, "loss": value})
            if value < best_loss:
                best_loss, selected = value, step
                best = copy.deepcopy(model.state_dict())
            model.train()
    if best is not None:
        model.load_state_dict(best)
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return model, {"policy_id": POLICY_ID, "last_exposure_step": int(last),
                   "learning_rate": rate, "batch_size": 50, "weight_decay": 0.0,
                   "executed_steps": steps, "selected_step": selected, "validation_checks": checks,
                   "seconds": time.perf_counter() - started}


def save_weights(model, path):
    """Save a plain state dict loadable with main's cnn.load after improve.install()."""
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, path)
