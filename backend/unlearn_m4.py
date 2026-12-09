"""Step 5: M4 = History-aware Adaptive Fine-tuning (명세서 11장 Step 5, 개선 방향 A).

Flask 와 DB 를 import 하지 않습니다 (cnn.py, history.py, improve.py 와 같은 규칙).

기본값은 STEP5_01_M4_비교결과.xlsx 에서 가장 좋았던 "M4 v2" 입니다 (16조건 평균 CNN Forget Gap 0.090,
기본 M2 0.192, M4 v1 0.116). Base 는 원 실험과 같은 STEP4 "채널 확대 + 가중치 감쇠" 모델입니다 (BASE_MODEL_CONFIG).

Gradient Ascent (선택, m4.ga.weight > 0)
  매 Step 유지 배치 손실은 줄이고 삭제 대상(Episode) 배치 손실은 키웁니다:
      loss = CE(retain batch) − λ · CE(forget batch)
  mode  plain  : 삭제 대상 손실을 그대로 키움
        bounded: 손실이 ln(클래스 수) (= 찍기 수준) 미만인 삭제 대상 표본만 키움 (그 이상은 0)
  scope all       : 모든 Step 에서 함께 적용
        first_half: 앞 절반 Step 에만 적용, 뒤 절반은 유지 데이터만으로 복구

Base 증류 (선택, m4.kd.weight > 0)
  삭제 대상(Episode)은 Episode 를 학습하기 전의 Base 모델(teacher) 예측을 따라가게 합니다:
      loss = CE(retain batch) + β · T² · KL(p_base^T ‖ p_model^T) (forget batch)
  이미지별 이력 가중치 (kd.weighting != "none"):
      loss = CE(retain) + β · T² · mean_i [ w_i · KL(p_teacher^T(x_i) ‖ p_model^T(x_i)) ]
      Δ_i = max(0, CE_pre(x_i) − CE_post(x_i))   노출 구간 직전 / 직후 Checkpoint 의 손실 감소 (T=1)
      s_i = (c_i / c_max) · Δ_i                  "delta"      (c_i = 학습 횟수)
      s_i = (c_i / c_max) · Δ_i · t_last_i / N   "delta_rec"  (t_last_i = 마지막 노출 Step, N = 전체 Step)
      w_i = (1 − α) + α · s_i / mean_j(s_j)      평균 1 (β 의 크기가 균일 KD 와 같게)
  kd.every = k 이면 삭제 대상 배치를 1, 1+k, 1+2k … 번째 Step 에만 씁니다 (GA 를 함께 쓰면 같이 적용).
  teacher 가 노출 직전 Checkpoint 이면 teacher 순전파 결과를 CE_pre 에 다시 쓰고, 노출 직후 Checkpoint 가
  시작 모델과 같으면(late) 다시 읽지 않습니다.
  teacher 예측은 Episode 500장에 대해 한 번만 계산합니다 (순전파만, 갱신 시간에 포함).
  teacher "base"         : 항상 Base
          "pre_exposure" : 학습 이력에서 삭제 대상을 처음 학습한 Step 바로 이전의 Checkpoint
                           (early → Step 0, late → Step 160)
          "late120"      : Early·Late 모두 late_step120.pt (step5_make_late120.py 로 Step 100 에서 재생해 만듦)
          "late160"      : Early·Late 모두 같은 실험의 late_step160.pt (Late 가 삭제 대상을 처음 학습하기 직전.
                           이 실험 구조에서는 R_late Step 160 과 같은 가중치)
  scope 는 GA 와 같고, 삭제 대상 배치 순서도 GA 와 같습니다.
  GA 와 함께 쓰면 scope·batch_size 가 같아야 하며, 같은 삭제 대상 배치의 순전파 한 번으로 두 항을 계산합니다.

입력 정보 (학습 이력)
  - 삭제 대상(Episode)이 학습에 마지막으로 나온 Step (실제 배치 일정 batches 에서 계산)
판단 규칙
  - 마지막 노출 Step <= history_threshold(100, 전체 200 Step 의 절반) → Early 설정, 아니면 Late 설정
실행 절차 (이력별 설정)
  Early: 새 Adam lr 2.5e-5, 최대 20 Step, 10 Step 마다 점검용 Validation 손실 확인,
         최저 손실을 2번 연속 갱신하지 못하면 중단, 끝나면 손실이 가장 낮았던 (첫) 가중치를 사용
  Late : 새 Adam lr 3e-4, 100 Step, 손실 점검 없음, 마지막 가중치 사용
  공통 : 전체 계층, weight decay 0, Base(유지) 배치 50장. 유지 배치는 M2 와 같은 순서로 시작합니다
         (improve.retain_batches "random": 실험의 retain 50배치 뒤에 seed+7 로 더 뽑음). Episode 는 넣지 않습니다.
계산 비용
  gradient update 수 = 실제 실행 Step, 점검 횟수·점검 시간은 따로 기록합니다.

Validation 2,000장은 클래스마다 반씩 나눠 점검용(check) 1,000장 / 채점용(score) 1,000장으로 씁니다.
(원 실험 기록에 나누는 방법이 남아 있지 않아, 시드로 클래스별 층화해 나눕니다.)
"""
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import cnn
import history
import improve

# STEP4 전체실험기록 "채널 확대 + 가중치 감쇠" (조합 1위): Conv 64→128 + Adam weight decay 0 → 0.0001.
# 나머지(5 에폭, Batch 50, lr 0.001, 증강·조기 종료 없음)는 improve.DEFAULT_CONFIG 그대로입니다.
BASE_MODEL_NAME = "채널 확대 + 가중치 감쇠"
BASE_MODEL_CONFIG = {
    "model_tag": "B2",
    "architecture": "wide",
    "optimizer": "adam",
    "lr": 0.001,
    "weight_decay": 0.0001,
    "epochs": 5,
    "batch_size": 50,
}

# STEP5 M4 v2 (규칙 ID M4_20on_100off)
DEFAULT_M4 = {
    "version": "v2",
    "use_history": True,          # False 면 이력 정보를 쓰지 않음 (Ablation: 모든 조건에 no_history 설정)
    "history_threshold": 100,     # 마지막 노출 Step 이 이 값 이하면 Early
    "early": {"lr": 2.5e-5, "max_steps": 20, "loss_check": True, "select": "min_loss"},
    "late": {"lr": 3e-4, "max_steps": 100, "loss_check": False, "select": "last"},
    "no_history": {"lr": 2e-4, "max_steps": 60, "loss_check": False, "select": "last"},  # STEP5 "이력 제거 60회"
    "check_every": 10,
    "patience": 2,                # 최저 손실을 연속으로 갱신하지 못한 점검 횟수
    "weight_decay": 0.0,
    "layers": "all",
    "retain": "random",           # 유지 배치 구성: random / class_balanced / episode_classes (improve.retain_batches)
    "val_check_size": 1000,       # 점검용 Validation 장수 (나머지는 채점용)
    "ga": {"weight": 0.0, "mode": "plain", "scope": "all", "batch_size": 50},  # weight 0 = GA 없음 (M4 v2)
    "kd": {"weight": 0.0, "temperature": 1.0, "scope": "all", "batch_size": 50, "teacher": "base",
           "weighting": "none", "alpha": 1.0, "every": 1},  # weighting: 이미지별 이력 가중치  # weight 0 = 증류 없음
}


# EMA 0.98 로 학습한 모델용 학습률·Step (STEP5_14, 시드 21 검증으로 선정). 기본값이 아닙니다:
# 앱은 EMA 없이 학습하므로 DEFAULT_M4 를 씁니다. EMA 가중치에서 시작할 때만 config["m4"] = EMA_M4.
EMA_M4 = {
    "early": {"lr": 5e-6, "max_steps": 100},
    "late": {"lr": 2e-4, "max_steps": 100},
}

def m4_config(config):
    """실험 config 의 "m4" 키를 기본값에 덮어씁니다 (한 단계 아래 dict 도 합칩니다)."""
    out = copy.deepcopy(DEFAULT_M4)
    for k, v in ((config or {}).get("m4") or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = {**out[k], **v}
        else:
            out[k] = v
    return out


def check_config(config):
    """POST /api/unlearning 의 config["m4"] 확인. 틀리면 ValueError."""
    m = m4_config(config)
    for name in ("early", "late", "no_history"):
        s = m[name]
        if not (isinstance(s["max_steps"], int) and 1 <= s["max_steps"] <= 1000):
            raise ValueError(f"m4.{name}.max_steps 는 1 ~ 1000 의 정수입니다")
        if not (isinstance(s["lr"], (int, float)) and 1e-7 <= s["lr"] <= 1.0):
            raise ValueError(f"m4.{name}.lr 는 1e-7 ~ 1 사이입니다")
        if s["select"] not in ("min_loss", "last"):
            raise ValueError(f"m4.{name}.select 는 min_loss 또는 last 입니다")
    ga = m["ga"]
    if not (isinstance(ga["weight"], (int, float)) and 0 <= ga["weight"] <= 100):
        raise ValueError("m4.ga.weight 는 0 ~ 100 사이입니다")
    if ga["mode"] not in ("plain", "bounded") or ga["scope"] not in ("all", "first_half"):
        raise ValueError("m4.ga.mode 는 plain/bounded, m4.ga.scope 는 all/first_half 입니다")
    kd = m["kd"]
    if not (isinstance(kd["weight"], (int, float)) and 0 <= kd["weight"] <= 100):
        raise ValueError("m4.kd.weight 는 0 ~ 100 사이입니다")
    if not (isinstance(kd["temperature"], (int, float)) and 0.1 <= kd["temperature"] <= 100):
        raise ValueError("m4.kd.temperature 는 0.1 ~ 100 사이입니다")
    if kd["scope"] not in ("all", "first_half"):
        raise ValueError("m4.kd.scope 는 all/first_half 입니다")
    if kd["teacher"] not in ("base", "pre_exposure", "late160", "late120"):
        raise ValueError("m4.kd.teacher 는 base/pre_exposure/late160/late120 입니다")
    if not (isinstance(kd["every"], int) and 1 <= kd["every"] <= 100):
        raise ValueError("m4.kd.every 는 1 ~ 100 의 정수입니다")
    if kd["weighting"] not in ("none", "delta", "delta_rec"):
        raise ValueError("m4.kd.weighting 은 none/delta/delta_rec 입니다")
    if not (isinstance(kd["alpha"], (int, float)) and 0 <= kd["alpha"] <= 1):
        raise ValueError("m4.kd.alpha 는 0 ~ 1 사이입니다")
    if kd["weight"] > 0 and ga["weight"] > 0 and (kd["scope"], kd["batch_size"]) != (ga["scope"], ga["batch_size"]):
        raise ValueError("m4.ga 와 m4.kd 를 함께 쓸 때는 scope 와 batch_size 가 같아야 합니다")
    if m["retain"] not in ("random", "class_balanced", "episode_classes"):
        raise ValueError("m4.retain 은 random/class_balanced/episode_classes 입니다")
    if m["layers"] not in improve.FT_CHOICES["ft_layers"]:
        raise ValueError(f"m4.layers 는 {improve.FT_CHOICES['ft_layers']} 중 하나입니다")
    return m


# ----------------------------------------------------------------- 학습 이력
def last_exposure_step(condition, batches, episode_ids):
    """조건(early/late)의 실제 배치 일정에서 Episode 가 마지막으로 나온 Step (1부터). 없으면 0."""
    exp = history.episode_exposure(condition, batches, [str(s) for s in episode_ids])
    return max((e["last_step"] or 0) for e in exp.values())


def history_rule(condition, batches, episode_ids, m):
    """판단 규칙: 어떤 설정(early / late / no_history)을 쓸지와 그 근거."""
    last = last_exposure_step(condition, batches, episode_ids)
    total = sum(len(batches[n]) for n in history.SCHEDULES[condition])
    if not m["use_history"]:
        setting = "no_history"
    else:
        setting = "early" if last <= m["history_threshold"] else "late"
    return setting, {"last_exposure_step": int(last), "total_steps": int(total),
                     "steps_since_last_exposure": int(total - last), "setting": setting}


def split_validation(val_ids, val_labels, seed, check_size=1000):
    """Validation 을 클래스별로 층화해 점검용 / 채점용으로 나눕니다. 각각 인덱스 배열."""
    rng = np.random.default_rng(seed + 5)
    labels = np.asarray(val_labels)
    classes = np.unique(labels)
    per = check_size // len(classes)
    check = []
    for c in classes:
        idx = np.flatnonzero(labels == c)
        check.extend(rng.choice(idx, min(per, len(idx)), replace=False).tolist())
    check = np.array(sorted(check), dtype=int)
    score = np.setdiff1d(np.arange(len(labels)), check)
    return check, score


def pre_exposure_step(condition, batches, episode_ids):
    """Episode 를 처음 학습한 Step 보다 앞선 가장 가까운 Checkpoint Step."""
    exp = history.episode_exposure(condition, batches, [str(s) for s in episode_ids])
    first = min(e["first_step"] for e in exp.values() if e["first_step"])
    return max(s for s in history.CHECKPOINT_STEPS if s < first)


def history_weights(start_path, condition, batches, store, episode, m_kd, pre_logits=None, pre_step_known=None,
                    start_model=None):
    """이미지별 이력(학습 횟수, 마지막 노출 Step, 노출 전후 손실 변화)으로 KD 가중치 w_i (평균 1) 를 만듭니다."""
    exp = history.episode_exposure(condition, batches, list(episode))
    first = min(e["first_step"] for e in exp.values())
    last = max(e["last_step"] for e in exp.values())
    pre = pre_exposure_step(condition, batches, episode)
    post = min(s for s in history.CHECKPOINT_STEPS if s >= last)
    losses, forwards = [], 0
    for step in (pre, post):
        path = Path(start_path).parent / f"{condition}_step{step:03d}.pt"
        reuse = pre_logits is not None and step == pre == pre_step_known  # teacher 출력을 다시 씀
        model = None
        if not reuse:
            model = start_model if start_model is not None and path == Path(start_path) else history.load_model(path)
        with torch.no_grad():
            out = []
            for k, j in enumerate(range(0, len(episode), m_kd["batch_size"])):
                ids = episode[j:j + m_kd["batch_size"]]
                if reuse:
                    y = torch.tensor(store.labels[[store.index[s] for s in ids]], dtype=torch.long).to(cnn.DEVICE)
                    logits = pre_logits[k]
                else:
                    x, y = store.batch(ids)
                    logits = model(x)
                    forwards += 1
                out.append(nn.functional.cross_entropy(logits, y, reduction="none"))
        losses.append(torch.cat(out).cpu().numpy().astype(float))
    delta = np.maximum(losses[0] - losses[1], 0.0)
    count = np.array([exp[e]["count"] for e in episode], dtype=float)
    t_last = np.array([exp[e]["last_step"] for e in episode], dtype=float)
    total = sum(len(batches[n]) for n in history.SCHEDULES[condition])
    s = count / count.max() * delta
    if m_kd["weighting"] == "delta_rec":
        s = s * t_last / total
    if s.mean() <= 0:
        w = np.ones(len(episode))
    else:
        w = (1 - m_kd["alpha"]) + m_kd["alpha"] * s / s.mean()
    stats = {"pre_step": pre, "post_step": post, "first_step": first, "last_step": last,
             "count_min": int(count.min()), "count_max": int(count.max()),
             "loss_pre": round(float(losses[0].mean()), 5), "loss_post": round(float(losses[1].mean()), 5),
             "delta_mean": round(float(delta.mean()), 5), "delta_zero_share": round(float((delta == 0).mean()), 4),
             "w_min": round(float(w.min()), 4), "w_max": round(float(w.max()), 4),
             "forward_batches": forwards}
    return w, stats


# ----------------------------------------------------------------- 실행
@torch.no_grad()
def _val_loss(model, x, y):
    model.eval()
    loss = nn.functional.cross_entropy(model(x), y).item()
    return float(loss)


def run(start_path, condition, batches, store, episode_ids, validation, config, seed, teacher_path=None):
    """M4 를 실행해 (모델, 비용·이력 기록) 을 돌려줍니다.

    start_path : 조건(early/late)의 Step 200 Checkpoint (Original)
    validation : (sample_id 목록, 라벨, 이미지) — 점검용 절반만 손실 점검에 씁니다
    teacher_path : Base Checkpoint (m4.kd.weight > 0 일 때 필요)
    """
    m = check_config(config)
    setting, info = history_rule(condition, batches, episode_ids, m)
    s = m[setting]

    model, _ = history.start_from_base(start_path, s["lr"], seed)
    params = improve.trainable_parameters(model, m["layers"])
    optimizer = torch.optim.Adam(params, lr=s["lr"], weight_decay=m["weight_decay"])
    steps = improve.retain_batches(batches, store, {"batch_size": int(config["batch_size"]),
                                                    "ft_steps": s["max_steps"]}, seed, m["retain"])

    xv = yv = None
    check_idx, score_idx = split_validation(validation[0], validation[1], seed, m["val_check_size"])
    if s["loss_check"]:
        xv = cnn.to_tensor(validation[2][check_idx]).to(cnn.DEVICE)
        yv = torch.tensor(np.asarray(validation[1])[check_idx], dtype=torch.long).to(cnn.DEVICE)

    loss_fn = nn.CrossEntropyLoss()
    ga = m["ga"]
    use_ga = ga["weight"] > 0
    kd = m["kd"]
    use_kd = kd["weight"] > 0
    if use_kd and teacher_path is None:
        raise ValueError("m4.kd 에는 Base Checkpoint(teacher_path)가 필요합니다")
    forget = kd if use_kd else ga
    use_forget = use_ga or use_kd
    ga_until = len(steps) if forget["scope"] == "all" else (len(steps) + 1) // 2
    every = kd["every"] if use_kd else 1
    applied = [i for i in range(1, ga_until + 1) if (i - 1) % every == 0] if use_forget else []
    if use_forget:  # 삭제 대상 배치: Episode 를 섞어 차례로 (모자라면 다시 섞어 이어 붙임)
        g_rng = np.random.default_rng(seed + 11)
        ep = np.array(sorted(str(e) for e in episode_ids))
        n_need = len(applied) * forget["batch_size"]
        order = np.concatenate([g_rng.permutation(ep) for _ in range(-(-n_need // len(ep)))])[:n_need]
        forget_steps = order.reshape(-1, forget["batch_size"])
        chance = float(np.log(model.classifier.out_features))
    ga_log, kd_log, teacher_batches, teacher_step = [], [], 0, None
    sample_w, weight_stats = None, None
    if cnn.DEVICE == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    if use_kd:  # teacher 예측을 Episode 전체에 대해 한 번 계산해 둡니다
        teacher_step = 0
        if kd["teacher"] == "pre_exposure":  # 이력으로 teacher Checkpoint 를 고릅니다
            teacher_step = pre_exposure_step(condition, batches, episode_ids)
            teacher_path = Path(start_path).parent / f"{condition}_step{teacher_step:03d}.pt"
        elif kd["teacher"] in ("late160", "late120"):
            teacher_step = int(kd["teacher"][4:])
            teacher_path = Path(start_path).parent / f"late_step{teacher_step:03d}.pt"
            first = min(e["first_step"] or 10 ** 9 for e in history.episode_exposure("late", batches, list(ep)).values())
            assert first > teacher_step, f"{teacher_path.name} 이 삭제 대상을 학습함 (first_step {first})"
        teacher = history.load_model(teacher_path)
        temp = float(kd["temperature"])
        t_row = {e: j for j, e in enumerate(ep)}
        chunks, raw = [], []
        with torch.no_grad():
            for j in range(0, len(ep), kd["batch_size"]):
                logits = teacher(store.batch(ep[j:j + kd["batch_size"]])[0])
                raw.append(logits)
                chunks.append(nn.functional.log_softmax(logits / temp, dim=1))
        teacher_logp = torch.cat(chunks)
        teacher_batches = len(chunks)
        if kd["weighting"] != "none":  # 이미지별 이력 가중치 (순전파만, 갱신 시간에 포함)
            w, weight_stats = history_weights(
                start_path, condition, batches, store, ep, kd,
                pre_logits=raw if kd["teacher"] == "pre_exposure" else None, pre_step_known=teacher_step,
                start_model=model)
            sample_w = torch.tensor(w, dtype=torch.float32).to(cnn.DEVICE)
    check_seconds = 0.0
    best = {"loss": None, "step": 0, "state": None}
    checks, waited, done, stopped_early = [], 0, 0, False
    for i, ids in enumerate(steps, start=1):
        model.train()
        x, y = store.batch(ids)
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        if use_forget and i <= ga_until and (i - 1) % every == 0:
            ids_f = forget_steps[(i - 1) // every]
            xf, yf = store.batch(ids_f)
            logits_f = model(xf)  # GA 와 KD 가 같은 순전파를 씁니다
            logged = i in (1, ga_until) or i % 10 < every
            if use_ga:
                lf = nn.functional.cross_entropy(logits_f, yf, reduction="none")
                if ga["mode"] == "bounded":
                    lf = lf * (lf.detach() < chance)
                loss = loss - ga["weight"] * lf.mean()
                if logged:
                    ga_log.append({"step": i, "forget_batch_loss": round(float(lf.detach().mean()), 5)})
            if use_kd:
                target = teacher_logp[[t_row[e] for e in ids_f]]
                logp = nn.functional.log_softmax(logits_f / temp, dim=1)
                if sample_w is None:
                    kl = nn.functional.kl_div(logp, target, reduction="batchmean", log_target=True)
                else:
                    each = nn.functional.kl_div(logp, target, reduction="none", log_target=True).sum(dim=1)
                    kl = (sample_w[[t_row[e] for e in ids_f]] * each).mean()
                loss = loss + kd["weight"] * temp ** 2 * kl
                if logged:
                    kd_log.append({"step": i, "forget_batch_kl": round(float(kl.detach()), 6)})
        loss.backward()
        optimizer.step()
        done = i
        if s["loss_check"] and (i % m["check_every"] == 0 or i == len(steps)):
            t = time.perf_counter()
            vl = _val_loss(model, xv, yv)
            checks.append({"step": i, "val_check_loss": round(vl, 6)})
            if best["loss"] is None or vl < best["loss"]:  # 같으면 먼저 나온 가중치 유지
                best = {"loss": vl, "step": i, "state": copy.deepcopy(model.state_dict())}
                waited = 0
            else:
                waited += 1
            check_seconds += time.perf_counter() - t
            if waited >= m["patience"]:
                stopped_early = i < len(steps)
                break
    restored = False
    if s["select"] == "min_loss" and best["state"] is not None:
        restored = best["step"] != done
        model.load_state_dict(best["state"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(True)
    if cnn.DEVICE == "cuda":
        torch.cuda.synchronize()
    return model, {
        "seconds": round(time.perf_counter() - started, 4),
        "gradient_updates": done,
        "check_seconds": round(check_seconds, 4),
        "loss_checks": checks,
        "selected_step": best["step"] if (s["select"] == "min_loss" and best["state"] is not None) else done,
        "restored_earlier_weights": restored,
        "stopped_before_limit": stopped_early,
        "history": info,
        "applied": {"setting": setting, **s, "weight_decay": m["weight_decay"], "layers": m["layers"],
                    "check_every": m["check_every"], "patience": m["patience"], "version": m["version"]},
        "val_split": {"check": int(len(check_idx)), "score": int(len(score_idx))},
        "ga": {**ga, "applied_steps": sum(i <= done for i in applied) if use_ga else 0, "log": ga_log},
        "kd": {**kd, "applied_steps": sum(i <= done for i in applied) if use_kd else 0, "teacher_batches": teacher_batches,
               "teacher_step": teacher_step,
               "weight_stats": weight_stats,
               "log": kd_log},
        # 순전파·역전파한 배치 수 (유지 + 삭제 대상). 같은 계산 예산 비교에 씁니다.
        "batch_passes": done + sum(i <= done for i in applied),
    }
