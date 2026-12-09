"""Step 5 실험: SCRUB (Kurmanji et al., 2023, "Towards Unbounded Machine Unlearning") 방식 Unlearning.

Flask 와 DB 를 import 하지 않습니다 (unlearn_m4.py 와 같은 규칙).

  선생님(teacher): Early 또는 Late 의 Step 200 모델 (Original). 고정, 갱신하지 않음
  학생(student)  : 같은 모델에서 시작해 학습

  에폭 e = 1 .. epochs 마다 (같은 Adam 하나로)
    멀어지기 (max) : e <= max_epochs 일 때만. 삭제 대상 500장을 섞어 batch 50 씩 전부 (10 Step)
                     loss = − T² · KL(p_teacher^T ‖ p_student^T)          → 선생님과의 KL 을 키움
    가까워지기 (min): 유지(Base) 배치 retain_steps 개
                     loss = γ · CE(y) + α · T² · KL(p_teacher^T ‖ p_student^T) → 선생님과 같아지게

원 구현(github.com/meghdadk/SCRUB)과 같게 유지 단계에 CE 를 함께 쓰고 (γ 0.99), T 4 를 씁니다.
SCRUB+Rewind (rewind = self | orig): 멀어지기 Step 마다 학생 상태를 저장하고, 그 에폭의 멀어지기가 끝나면
  삭제 대상 정확도가 목표에 가장 가까운 Step(0 = 멀어지기 전 포함)으로 되돌린 뒤 가까워지기를 합니다.
  목표 self = 그 시점 학생의 같은 분포 검증 정확도 (삭제 대상이 처음 보는 이미지처럼 보이는 지점)
       orig = 원래 모델(Step 200)의 같은 분포 검증 정확도 (논문처럼 고정 목표)
       ref  = Ref 모델(R_early/R_late Step 200)의 삭제 대상 정확도. 실제로는 알 수 없는 값이라 오라클(상한) 비교용
  같은 분포 검증 = Validation 점검용 1,000장 중 삭제 대상에 있는 클래스 (S1 은 전체, S2 는 클래스 3).
  되돌린 뒤 버린 Step 도 계산했으므로 갱신 수(gradient_updates)에 넣습니다.
다른 점: 팀 코드에 맞춰 SGD 대신 Adam (weight decay 0), 유지 단계는 Base 전체가 아니라 retain_steps 배치.
유지 배치는 improve.retain_batches "random" (M2·M4 v2 와 같은 순서로 시작, Episode 없음).
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn

import cnn
import history
import improve

DEFAULT_SCRUB = {
    "lr": 1e-4,
    "epochs": 3,
    "max_epochs": 1,       # 멀어지기 단계를 하는 앞쪽 에폭 수 (0 이면 멀어지기 없음)
    "retain_steps": 10,    # 에폭마다 가까워지기 단계의 유지 배치 수
    "alpha": 0.001,        # 유지 단계 KL 가중치
    "gamma": 0.99,         # 유지 단계 CE 가중치
    "temperature": 4.0,
    "forget_batch_size": 50,
    "min_teacher": "step200",
    "rewind": None,            # None | "self" | "orig" | "ref"  (SCRUB+Rewind, 아래 설명. ref 는 오라클)  # 가까워지기 단계 선생님: step200 (원래 SCRUB) | late160 (Late Step 160, 삭제 대상 학습 전)
}


def scrub_config(config):
    out = dict(DEFAULT_SCRUB)
    out.update((config or {}).get("scrub") or {})
    if not (isinstance(out["epochs"], int) and 1 <= out["epochs"] <= 100):
        raise ValueError("scrub.epochs 는 1 ~ 100 의 정수입니다")
    if not (isinstance(out["max_epochs"], int) and 0 <= out["max_epochs"] <= out["epochs"]):
        raise ValueError("scrub.max_epochs 는 0 ~ epochs 의 정수입니다")
    return out


def kl_t(student_logits, teacher_logits, t):
    """T² · KL(p_teacher^T ‖ p_student^T), 배치 평균."""
    log_s = nn.functional.log_softmax(student_logits / t, dim=1)
    p_t = nn.functional.softmax(teacher_logits / t, dim=1)
    return nn.functional.kl_div(log_s, p_t, reduction="batchmean") * t * t


def rewind_sets(store, episode, validation, seed):
    """Rewind 용 텐서: 삭제 대상 전체, 같은 분포의 검증 이미지 (점검용 1,000장 중 삭제 대상 클래스만).
    채점용 1,000장(선정)은 쓰지 않습니다."""
    import unlearn_m4
    fx, fy = store.batch(list(episode))
    check_idx, _ = unlearn_m4.split_validation(validation[0], validation[1], seed, 1000)
    labels = np.asarray(validation[1])[check_idx]
    keep = np.isin(labels, np.unique(fy.cpu().numpy()))
    idx = check_idx[keep]
    vx = cnn.to_tensor(validation[2][idx]).to(cnn.DEVICE)
    vy = torch.tensor(np.asarray(validation[1])[idx], dtype=torch.long).to(cnn.DEVICE)
    return fx, fy, vx, vy


def _params(model):
    return [p.detach().clone() for p in model.parameters()]


@torch.no_grad()
def _acc(model, x, y):
    was = model.training
    model.eval()
    a = float((model(x).argmax(1) == y).float().mean())
    model.train(was)
    return a


def run(start_path, batches, store, episode_ids, config, seed, min_teacher_path=None, validation=None, ref_path=None):
    """SCRUB 을 실행해 (학생 모델, 비용·기록) 을 돌려줍니다. start_path = 선생님이자 학생의 시작점.
    min_teacher_path 를 주면 가까워지기 단계의 선생님만 그 Checkpoint 로 바꿉니다 (멀어지기는 start_path 그대로)."""
    s = scrub_config(config)
    t = float(s["temperature"])
    student, _ = history.start_from_base(start_path, s["lr"], seed)
    teacher = history.load_model(start_path)
    for p in teacher.parameters():
        p.requires_grad_(False)
    min_teacher = teacher
    if min_teacher_path is not None:
        min_teacher = history.load_model(min_teacher_path)
        for p in min_teacher.parameters():
            p.requires_grad_(False)
    optimizer = torch.optim.Adam(student.parameters(), lr=s["lr"], weight_decay=0.0)

    retain = improve.retain_batches(batches, store, {"batch_size": int(config["batch_size"]),
                                                     "ft_steps": s["retain_steps"] * s["epochs"]}, seed, "random")
    rng = np.random.default_rng(seed + 13)
    episode = np.array(sorted(str(e) for e in episode_ids))
    fb = s["forget_batch_size"]
    rw = s["rewind"]
    if rw not in (None, "self", "orig", "ref"):
        raise ValueError("scrub.rewind 는 None, self, orig, ref 중 하나입니다")
    if rw:
        fx, fy, vx, vy = rewind_sets(store, episode, validation, seed)
        target_orig = _acc(teacher, vx, vy)  # 원래 모델(Step 200)의 같은 분포 검증 정확도
        if rw == "ref":  # 오라클: Ref 의 삭제 대상 정확도
            target_orig = _acc(history.load_model(ref_path), fx, fy)
    rewinds = []

    if cnn.DEVICE == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    log, max_steps, min_steps, r_pos = [], 0, 0, 0
    for epoch in range(1, s["epochs"] + 1):
        rec = {"epoch": epoch}
        if epoch <= s["max_epochs"]:  # 멀어지기: 삭제 대상에서 선생님과의 KL 을 키움
            student.train()
            kls = []
            order = rng.permutation(episode)
            if rw:  # Step 0 (멀어지기 전) 상태도 후보
                cands = [(0, _params(student), copy.deepcopy(optimizer.state_dict()),
                          _acc(student, fx, fy), _acc(student, vx, vy))]
            for i in range(0, len(order) - fb + 1, fb):
                x, _ = store.batch(order[i:i + fb])
                with torch.no_grad():
                    tl = teacher(x)
                kl = kl_t(student(x), tl, t)
                optimizer.zero_grad()
                (-kl).backward()
                optimizer.step()
                kls.append(float(kl.detach()))
                max_steps += 1
                if rw:
                    cands.append((len(kls), _params(student), copy.deepcopy(optimizer.state_dict()),
                                  _acc(student, fx, fy), _acc(student, vx, vy)))
            if rw:  # 삭제 대상 정확도가 목표(같은 분포 검증 정확도)에 가장 가까운 Step 으로 되돌림
                dist = [abs(c[3] - (c[4] if rw == "self" else target_orig)) for c in cands]
                k = int(np.argmin(dist))
                with torch.no_grad():  # 제자리 복사: AutoCNN.load_state_dict 는 층을 새로 만들어 optimizer 와 끊깁니다
                    for prm, saved in zip(student.parameters(), cands[k][1]):
                        prm.copy_(saved)
                optimizer.load_state_dict(cands[k][2])
                rewinds.append({"epoch": epoch, "step": cands[k][0], "forget_acc": round(cands[k][3], 4),
                                "val_acc": round(cands[k][4], 4), "target": round(cands[k][4] if rw == "self" else target_orig, 4),
                                "forget_acc_at_end": round(cands[-1][3], 4), "val_n": int(len(vy))})
                rec["rewind_step"] = cands[k][0]
                del cands
            rec["forget_kl_first"], rec["forget_kl_last"] = round(kls[0], 5), round(kls[-1], 5)
        student.train()  # 가까워지기: 유지 데이터에서 CE + 선생님과의 KL 을 줄임
        ces, kls = [], []
        for ids in retain[r_pos:r_pos + s["retain_steps"]]:
            x, y = store.batch(ids)
            with torch.no_grad():
                tl = min_teacher(x)
            out = student(x)
            ce = nn.functional.cross_entropy(out, y)
            kl = kl_t(out, tl, t)
            loss = s["gamma"] * ce + s["alpha"] * kl
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            ces.append(float(ce.detach()))
            kls.append(float(kl.detach()))
            min_steps += 1
        r_pos += s["retain_steps"]
        rec["retain_ce_mean"], rec["retain_kl_mean"] = round(float(np.mean(ces)), 5), round(float(np.mean(kls)), 5)
        log.append(rec)
    student.eval()
    if cnn.DEVICE == "cuda":
        torch.cuda.synchronize()
    updates = max_steps + min_steps
    return student, {
        "seconds": round(time.perf_counter() - started, 4),
        "gradient_updates": updates,
        "batch_passes": updates,            # 학생 순전파·역전파 배치 수
        "teacher_forwards": updates,        # 선생님 순전파(갱신 없음) 배치 수
        "max_steps": max_steps, "min_steps": min_steps, "rewinds": rewinds,
        "log": log, "applied": copy.deepcopy(s),
    }
