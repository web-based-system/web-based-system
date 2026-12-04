"""제안 기능 두 가지: 삭제 후보를 뒤에 몰아 학습 + 배치별 가중치 변화 빼기.

Flask 와 DB 를 import 하지 않습니다 (history.py 와 같은 규칙). suggestion_api.py 가 이미지와 sample_id 를 넘겨줍니다.

1) 후보 삭제 (SISA 처럼 조각으로 나눠 학습)
   - 데이터셋을 고를 때 "삭제 후보"(나중에 지워 달라고 할 수 있는 사진)를 정합니다.
   - 추가 학습 순서: [core] Base 배치들  →  [candidate] 후보 배치들 (맨 뒤)
     후보는 slice_size 장씩 조각(slice)으로 나누고, 조각 하나의 반복(candidate_repeat 회)을 붙여서 학습합니다.
     그래서 마지막 조각에 있는 후보는 마지막 몇 Step 에만 나옵니다.
   - 조각이 시작할 때마다 Checkpoint(모델 + Optimizer + 난수 상태)를 저장합니다.
   - "후보 삭제" 요청 N장 → 맨 뒤 조각의 후보부터 N장을 고르고, 그중 가장 앞 조각의 시작 Checkpoint 로
     되돌린 뒤 남은 배치를 지운 사진만 빼고 다시 학습합니다 (rollback + 재학습).
     처음부터 그 사진 없이 학습한 모델(Reference)과 같은 결과가 나와야 합니다.

2) 가중치 빼기 (Amnesiac 처럼)
   - 학습하면서 Step 마다 가중치 변화량 Δ_t = θ_t − θ_(t−1) 을 따로 저장합니다 (updates.npy).
     용량을 줄이려고 기본은 후보가 든 Step 만(update_scope=candidates), Step 마다 최대값으로 나눈
     float16 으로 저장합니다 (모든 Step float32 대비 약 1/10). core 사진 삭제는 rollback 으로만 처리합니다.
   - 삭제 요청이 오면 지울 사진이 들어 있던 Step 들의 Δ_t 를 최종 가중치에서 뺍니다. 재학습 없음.
     같은 배치의 다른 사진 기여도 함께 빠지고, 뒤 Step 들이 그 Δ 위에서 계산된 영향은 남으므로 근사입니다.
   - 그래서 "지울 사진이 전체에 비해 적을 때"만 가중치 빼기를 쓰고, 아니면 rollback + 재학습을 합니다.
     기준은 SUBTRACT_RULE (아래) 입니다.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

import cnn
import history

# ----------------------------------------------------------------- 설정 기본값
DEFAULT_CONFIG = {
    "batch_size": 50,
    "lr": 0.0003,            # 추가 학습률 (history.py 와 같음)
    "core_batches": 160,     # Base 로 학습하는 배치 수 (B_core 와 같음)
    # core 구간 Checkpoint 간격 (Step). 후보 삭제에는 필요 없어서 기본은 Step 0 하나만 (용량 절약)
    "core_ckpt_every": 160,
    "slice_size": 50,        # 후보 조각 하나의 사진 수
    "candidate_repeat": 4,   # 후보 사진 하나를 몇 번 학습하는지 (Episode 와 같은 4회)
    # 가중치 변화 저장 용량 줄이기 (Step 하나 = 가중치 54만 개 ≈ float32 2.2MB)
    #  - update_scope "candidates": 후보가 든 Step 만 저장 (core Step 은 저장 안 함 → core 사진 삭제는 rollback)
    #    "all": 모든 Step 저장 (원래 Amnesiac 방식, 200 Step ≈ 440MB)
    #  - update_dtype "float16": Step 마다 최대값으로 나눠(-1~1) float16 으로 저장 → float32 의 절반, 오차 작음
    "update_scope": "candidates",
    "update_dtype": "float16",
    "eval_retain": 1000,     # 평가용 retain (core 에서 학습한 Base) 사진 수
}
MOCK_OVERRIDES = {"core_batches": 20, "core_ckpt_every": 20, "candidate_repeat": 2}

# 가중치 빼기 vs rollback + 재학습 판단 기준. 세 조건을 모두 만족하면 가중치 빼기, 하나라도 넘으면 rollback + 재학습.
# 근거 (2026-12-04 보조 실험, CIFAR-10, Adam, 시드 21/42): 섞어서 학습한 모델에서 삭제 사진이 든 배치의
# 가중치 변화를 빼면 1장 삭제 + 학습 10,000장(빼는 Step 0.5%)일 때만 Gap 이 줄고 정확도가 유지됐습니다.
# 1장이라도 학습 5,000장(0.02%) 이하면 Gap 이 오히려 커졌고, 50장(빼는 Step 23% 이상)부터는 Test 정확도가 무너졌습니다.
SUBTRACT_RULE = {
    "max_count": 1,           # 지울 사진 수 ≤ 1장
    "max_ratio": 0.0001,      # 지울 사진 수 / 이 학습에 쓴 사진 수 ≤ 0.01% (1 / 10,000)
    "max_step_ratio": 0.005,  # 빼야 하는 Step 수 / 전체 Step 수 ≤ 0.5%
}
RULE_SOURCE = "보조 실험 (CIFAR-10, 시드 21/42): 1장 / 10,000장, 빼는 Step 0.5% 에서만 Gap 감소"
METHODS = ("auto", "subtract", "rollback")
MODES = ("candidate", "general")


def make_config(overrides=None, run_mode="research"):
    cfg = {**DEFAULT_CONFIG, **(MOCK_OVERRIDES if run_mode == "mock" else {})}
    for k, v in (overrides or {}).items():
        if k not in DEFAULT_CONFIG and k != "seed":
            raise ValueError(f"모르는 설정입니다: {k}. 쓸 수 있는 키: {sorted(DEFAULT_CONFIG)}")
        cfg[k] = v
    for k in ("batch_size", "core_batches", "core_ckpt_every", "slice_size", "candidate_repeat", "eval_retain"):
        if not isinstance(cfg[k], int) or cfg[k] < 1:
            raise ValueError(f"{k} 는 1 이상의 정수여야 합니다")
    if cfg["update_dtype"] not in ("float32", "float16"):
        raise ValueError("update_dtype 는 float32 또는 float16 입니다")
    if cfg["update_scope"] not in ("candidates", "all"):
        raise ValueError("update_scope 는 candidates 또는 all 입니다")
    return cfg


def make_rule(overrides=None):
    rule = {**SUBTRACT_RULE}
    for k, v in (overrides or {}).items():
        if k not in SUBTRACT_RULE:
            raise ValueError(f"모르는 기준입니다: {k}. 쓸 수 있는 키: {sorted(SUBTRACT_RULE)}")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
            raise ValueError(f"{k} 는 0 이상의 숫자여야 합니다")
        rule[k] = v
    return rule


# ----------------------------------------------------------------- 학습 일정
def make_schedule(base_ids, candidate_ids, seed, config):
    """Step 일정을 만듭니다: [{"stage", "slice", "ids"}, ...]

    core      : Base 를 섞어 core_batches × batch_size 장 (중복 없음)
    candidate : 후보를 섞어 slice_size 장씩 조각으로 나눔. 조각마다 (후보 × candidate_repeat) 를 섞어 배치로 자름.
    """
    bs = config["batch_size"]
    rng = np.random.default_rng(seed)
    base = rng.permutation(np.array(sorted(base_ids)))
    n_core = min(config["core_batches"] * bs, len(base))
    steps = [{"stage": "core", "slice": None, "ids": [str(s) for s in base[i:i + bs]]}
             for i in range(0, n_core, bs)]
    cands = rng.permutation(np.array(sorted(candidate_ids)))
    size = config["slice_size"]
    for k, start in enumerate(range(0, len(cands), size)):
        piece = cands[start:start + size]
        rep = np.concatenate([rng.permutation(piece) for _ in range(config["candidate_repeat"])])
        steps += [{"stage": "candidate", "slice": k, "ids": [str(s) for s in rep[i:i + bs]]}
                  for i in range(0, len(rep), bs)]
    return steps


def checkpoint_steps(steps, config):
    """Checkpoint 를 저장할 Step 번호 (그 Step 을 학습하기 '전' 상태). 0, core 간격, 각 조각 시작, 끝."""
    out = {0}
    n_core = sum(1 for s in steps if s["stage"] == "core")
    out.update(range(0, n_core, config["core_ckpt_every"]))
    prev = None
    for i, s in enumerate(steps):
        if s["stage"] == "candidate" and s["slice"] != prev:
            out.add(i)
            prev = s["slice"]
    return sorted(out)


def exposure(steps):
    """sample_id → {first_step, last_step, count, slice} (Step 번호는 0부터, 그 Step 을 학습하기 전 인덱스)."""
    info = {}
    for i, s in enumerate(steps):
        for sid in s["ids"]:
            e = info.setdefault(sid, {"first_step": i, "last_step": i, "count": 0, "slice": s["slice"],
                                      "stage": s["stage"]})
            e["last_step"] = i
            e["count"] += 1
    return info


def candidates_latest_first(steps):
    """후보를 '맨 뒤 조각부터' 순서로. 같은 조각 안에서는 마지막으로 학습한 Step 이 늦은 것부터."""
    exp = exposure(steps)
    cands = [(sid, e) for sid, e in exp.items() if e["stage"] == "candidate"]
    cands.sort(key=lambda t: (-t[1]["slice"], -t[1]["last_step"], t[0]))
    return [{"sample_id": sid, **e} for sid, e in cands]


# ----------------------------------------------------------------- 가중치 벡터
def weight_keys(model):
    return [(k, tuple(v.shape)) for k, v in model.state_dict().items() if v.is_floating_point()]


def flat_weights(model):
    sd = model.state_dict()
    return torch.cat([sd[k].detach().reshape(-1).float().cpu() for k, _ in weight_keys(model)]).numpy()


def set_flat_weights(model, vec):
    sd = model.state_dict()
    pos = 0
    for k, shape in weight_keys(model):
        n = int(np.prod(shape)) if shape else 1
        sd[k].copy_(torch.from_numpy(np.asarray(vec[pos:pos + n], dtype=np.float32)).reshape(shape))
        pos += n


# ----------------------------------------------------------------- 학습 (후보를 맨 뒤 + Δ 저장)
def _save_ckpt(path, model, optimizer, step):
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(), "step": step}, path)
    return Path(path).stat().st_size


def _one_step(model, optimizer, ids, store, loss_fn):
    x, y = store.batch(ids)
    optimizer.zero_grad()
    loss_fn(model(x), y).backward()
    optimizer.step()


def stored_update_steps(steps, config):
    """가중치 변화를 저장할 Step 번호."""
    if config["update_scope"] == "all":
        return list(range(len(steps)))
    return [i for i, s in enumerate(steps) if s["stage"] == "candidate"]


def train_run(base_path, steps, store, config, seed, out_dir, report=lambda f, m: None):
    """Base Checkpoint 에서 steps 를 순서대로 학습합니다.

    - checkpoint_steps 마다 ckpt_stepXXXX.pt (모델 + Optimizer + 난수)
    - 저장 대상 Step(stored_update_steps) 의 가중치 변화량을 updates.npy (저장 Step 수 × 가중치 수) 에 저장.
      float16 이면 Step 마다 최대 절대값(update_scales.npy)으로 나눠 저장합니다.
    - 마지막 가중치는 final.pt
    """
    out = Path(out_dir)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    model, optimizer = history.start_from_base(base_path, config["lr"], seed)
    loss_fn = torch.nn.CrossEntropyLoss()
    ckpts = set(checkpoint_steps(steps, config))
    n_params = len(flat_weights(model))
    dtype = np.float16 if config["update_dtype"] == "float16" else np.float32
    keep = stored_update_steps(steps, config)
    row_of = {step: row for row, step in enumerate(keep)}
    updates = np.lib.format.open_memmap(out / "updates.npy", mode="w+", dtype=dtype,
                                        shape=(len(keep), n_params))
    scales = np.ones(len(keep), dtype=np.float32)
    ckpt_bytes, save_seconds = 0, 0.0
    started = time.perf_counter()
    prev = flat_weights(model)
    model.train()
    for i, s in enumerate(steps):
        if i in ckpts:
            t = time.perf_counter()
            ckpt_bytes += _save_ckpt(out / "checkpoints" / f"ckpt_step{i:04d}.pt", model, optimizer, i)
            save_seconds += time.perf_counter() - t
        _one_step(model, optimizer, s["ids"], store, loss_fn)
        now = flat_weights(model)
        if i in row_of:
            delta = now - prev
            if dtype == np.float16:
                scales[row_of[i]] = max(float(np.abs(delta).max()), 1e-30)
                delta = delta / scales[row_of[i]]
            updates[row_of[i]] = delta.astype(dtype)
        prev = now
        if i % 20 == 0:
            report(i / len(steps), f"Step {i}/{len(steps)} ({s['stage']})")
    model.eval()
    updates.flush()
    del updates
    np.save(out / "update_scales.npy", scales)
    (out / "update_steps.json").write_text(json.dumps(keep))
    torch.save(model.state_dict(), out / "final.pt")
    (out / "schedule.json").write_text(json.dumps(steps))
    return model, {
        "seconds": round(time.perf_counter() - started, 3),
        "gradient_updates": len(steps),
        "checkpoint_steps": sorted(ckpts),
        "checkpoint_bytes": ckpt_bytes,
        "update_bytes": (out / "updates.npy").stat().st_size,
        "update_steps": len(keep),
        "update_bytes_if_all_float32": len(steps) * n_params * 4,
        "num_weights": n_params,
    }


def load_steps(out_dir):
    return json.loads((Path(out_dir) / "schedule.json").read_text())


def load_final(out_dir):
    return history.load_model(Path(out_dir) / "final.pt")


# ----------------------------------------------------------------- 삭제할 사진 고르기
def pick_candidates(steps, count):
    """후보 삭제: 맨 뒤 조각의 후보부터 count 장."""
    order = candidates_latest_first(steps)
    if count > len(order):
        raise ValueError(f"후보가 {len(order)}장뿐입니다 (요청 {count}장)")
    return [c["sample_id"] for c in order[:count]]


def pick_general(steps, count, seed):
    """일반 삭제: core 에서 학습한 Base 사진 중 무작위 count 장 (후보가 아닌 사진)."""
    core = sorted({sid for s in steps if s["stage"] == "core" for sid in s["ids"]})
    if count > len(core):
        raise ValueError(f"core 사진이 {len(core)}장뿐입니다 (요청 {count}장)")
    rng = np.random.default_rng(seed)
    return sorted(str(s) for s in rng.choice(core, count, replace=False))


# ----------------------------------------------------------------- 판단 기준
def affected_steps(steps, deleted):
    d = set(deleted)
    return [i for i, s in enumerate(steps) if d.intersection(s["ids"])]


def rollback_point(steps, deleted, config):
    """지울 사진이 처음 나온 Step 이전의 가장 늦은 Checkpoint."""
    first = min(affected_steps(steps, deleted))
    return max(c for c in checkpoint_steps(steps, config) if c <= first), first


def decide(steps, deleted, mode, method, rule, config, total_count=None):
    """어떤 방법으로 지울지 정하고 그 이유를 돌려줍니다.

    후보 삭제·일반 삭제 모두 method=auto 이면 SUBTRACT_RULE 로 고릅니다.
    지울 사진이 든 Step 의 가중치 변화를 저장하지 않았으면(update_scope=candidates 인데 core 사진) rollback 만 됩니다.
    """
    # 전체 데이터 = 모델이 지금까지 배운 사진 수 (Base 학습 + 후보). 주지 않으면 추가 학습에 쓴 사진 수
    trained = total_count or len({sid for s in steps for sid in s["ids"]})
    aff = affected_steps(steps, deleted)
    stored = set(stored_update_steps(steps, config))
    can_subtract = all(i in stored for i in aff)
    restore, first = rollback_point(steps, deleted, config)
    stats = {
        "delete_count": len(deleted),
        "trained_count": trained,
        "delete_ratio": round(len(deleted) / trained, 6),
        "affected_steps": len(aff),
        "total_steps": len(steps),
        "affected_step_ratio": round(len(aff) / len(steps), 6),
        "first_affected_step": first,
        "rollback_from_step": restore,
        "replay_steps": len(steps) - restore,
        "updates_available": can_subtract,
    }
    checks = {
        "count_ok": len(deleted) <= rule["max_count"],
        "ratio_ok": stats["delete_ratio"] <= rule["max_ratio"],
        "step_ratio_ok": stats["affected_step_ratio"] <= rule["max_step_ratio"],
    }
    picked = (f"맨 뒤 조각의 후보부터 {len(deleted)}장을 골랐습니다 (가장 앞 사진은 Step {first} 에 처음 나옴). "
              if mode == "candidate" else "")
    if method == "subtract":
        if not can_subtract:
            raise ValueError("지울 사진 중 가중치 변화를 저장하지 않은 Step(core)에 든 사진이 있어 가중치 빼기를 할 수 "
                             "없습니다 (update_scope=candidates). rollback 을 고르십시오")
        chosen, reason = "subtract", picked + "요청에서 가중치 빼기를 직접 골랐습니다 (기준 판단 생략)"
    elif method == "rollback":
        chosen = "rollback"
        reason = (picked + f"요청에서 rollback + 재학습을 직접 골랐습니다. Step {restore} Checkpoint 로 되돌린 뒤 "
                  f"{stats['replay_steps']} Step 을 다시 학습합니다")
    elif not can_subtract:
        chosen = "rollback"
        reason = (picked + "지울 사진이 가중치 변화를 저장하지 않은 core Step 에 있어 가중치 빼기를 할 수 없습니다. "
                  f"Step {restore} 로 되돌려 {stats['replay_steps']} Step 을 다시 학습합니다")
    elif all(checks.values()):
        chosen = "subtract"
        reason = picked + (f"지울 사진 {len(deleted)}장(≤ {rule['max_count']}), 전체의 {stats['delete_ratio']:.3%}"
                  f"(≤ {rule['max_ratio']:.3%}), 빼야 할 Step {stats['affected_step_ratio']:.2%}"
                  f"(≤ {rule['max_step_ratio']:.2%}) 로 모두 기준 이하라 가중치 변화만 뺍니다 (재학습 없음)")
    else:
        failed = []
        if not checks["count_ok"]:
            failed.append(f"사진 수 {len(deleted)} > {rule['max_count']}")
        if not checks["ratio_ok"]:
            failed.append(f"비율 {stats['delete_ratio']:.3%} > {rule['max_ratio']:.3%}")
        if not checks["step_ratio_ok"]:
            failed.append(f"빼야 할 Step 비율 {stats['affected_step_ratio']:.2%} > {rule['max_step_ratio']:.2%}")
        chosen = "rollback"
        reason = picked + (f"{', '.join(failed)} 라서 가중치 빼기로는 근사가 크다고 보고 Step {restore} 로 되돌려 "
                  f"{stats['replay_steps']} Step 을 다시 학습합니다")
    return {"method": chosen, "reason": reason, "rule": rule, "checks": checks, "stats": stats}


# ----------------------------------------------------------------- 삭제 실행
def _filtered(steps, deleted):
    d = set(deleted)
    return [[sid for sid in s["ids"] if sid not in d] for s in steps]


def _replay(model, optimizer, batches, store):
    loss_fn = torch.nn.CrossEntropyLoss()
    model.train()
    n = 0
    for ids in batches:
        if ids:  # 지운 뒤 빈 배치는 건너뜀 (Reference 도 똑같이)
            _one_step(model, optimizer, ids, store, loss_fn)
            n += 1
    model.eval()
    return n


def rollback_retrain(out_dir, steps, deleted, store, config):
    """Checkpoint 로 되돌린 뒤 남은 Step 을 지운 사진만 빼고 다시 학습합니다."""
    started = time.perf_counter()
    restore, _ = rollback_point(steps, deleted, config)
    path = Path(out_dir) / "checkpoints" / f"ckpt_step{restore:04d}.pt"
    model, optimizer, _ = history.load_checkpoint(path, config["lr"])
    n = _replay(model, optimizer, _filtered(steps, deleted)[restore:], store)
    return model, {"seconds": round(time.perf_counter() - started, 3), "gradient_updates": n,
                   "restored_step": restore, "checkpoint_bytes": path.stat().st_size, "update_bytes_read": 0}


def subtract_updates(out_dir, steps, deleted):
    """지울 사진이 들어 있던 Step 의 가중치 변화량을 최종 가중치에서 뺍니다."""
    started = time.perf_counter()
    aff = affected_steps(steps, deleted)
    out = Path(out_dir)
    updates = np.load(out / "updates.npy", mmap_mode="r")
    scales = np.load(out / "update_scales.npy")
    row_of = {step: row for row, step in enumerate(json.loads((out / "update_steps.json").read_text()))}
    missing = [i for i in aff if i not in row_of]
    if missing:
        raise ValueError(f"가중치 변화를 저장하지 않은 Step 이 있습니다: {missing[:5]}")
    model = load_final(out_dir)
    vec = flat_weights(model).astype(np.float64)
    for i in aff:
        row = row_of[i]
        delta = updates[row].astype(np.float64)
        vec -= delta * scales[row] if updates.dtype == np.float16 else delta
    set_flat_weights(model, vec)
    model.eval()
    removed = {sid for i in aff for sid in steps[i]["ids"]} - set(deleted)
    return model, {"seconds": round(time.perf_counter() - started, 3), "gradient_updates": 0,
                   "removed_steps": len(aff), "collateral_samples": len(removed), "checkpoint_bytes": 0,
                   "update_bytes_read": int(len(aff) * updates.shape[1] * updates.dtype.itemsize)}


def reference_retrain(base_path, steps, deleted, store, config, seed):
    """정답(Reference): Base 에서 처음부터 같은 일정으로, 지울 사진만 빼고 학습한 모델."""
    started = time.perf_counter()
    model, optimizer = history.start_from_base(base_path, config["lr"], seed)
    n = _replay(model, optimizer, _filtered(steps, deleted), store)
    return model, {"seconds": round(time.perf_counter() - started, 3), "gradient_updates": n}
