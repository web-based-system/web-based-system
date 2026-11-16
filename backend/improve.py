"""Step 4: CNN 직접 학습 설정 넓히기 + Fine-tuning 개선 (명세서 11장 Step 4, 10.4 계산 비용).

Flask 와 DB 를 import 하지 않습니다 (cnn.py, history.py 와 같은 규칙). app.py 가 이미지 배열을 넘겨줍니다.

모델 구분 (명세서 Step 4 필수 비교)
  B0  공개 Baseline (NeurIPS Starting Kit 결과). 팀원이 만든 결과를 /api/baselines 에 등록만 합니다.
  B1  학생이 직접 학습한 기본 CNN (명세서 6.1 구조 + 7장 기본 설정)
  B2  학습 설정을 바꾼 개선 CNN (구조·채널, Optimizer·학습률, Regularization, 증강, 조기 종료)
  B3  B1/B2 실험에 개선한 Fine-tuning(M2) 설정을 적용한 결과 (조기 종료, 계층 범위, Retain 선택)

1) 학습 설정 (POST /api/models/train 의 config)
   기본값(DEFAULT_CONFIG)으로 학습하면 cnn.train_m0 과 같은 순서로 난수를 써서 같은 가중치가 나옵니다.
   구조가 spec 이 아니거나 BatchNorm·Dropout 을 쓰면 체크포인트에 arch_config 를 함께 저장하고,
   install() 뒤에는 cnn.load / history.load_model 이 그 구조로 다시 만들어 읽습니다.

2) Fine-tuning 개선 (POST /api/unlearning 의 config, method M2)
   ft_layers, ft_retain, ft_early_stopping 을 하나도 주지 않으면 history.fine_tune 을 그대로 씁니다.
"""
import copy
import json
import time

import numpy as np
import torch
import torch.nn as nn

import cnn
import history

# ----------------------------------------------------------------- 학습 설정 (B1 / B2)
DEFAULT_CONFIG = {
    "model_tag": None,          # B1 / B2. 비우면 기본 설정이면 B1, 하나라도 바꾸면 B2
    "architecture": "spec",     # spec / wide / deep
    "batchnorm": False,
    "dropout": 0.0,
    "epochs": 5,
    "batch_size": 50,
    "optimizer": "adam",        # adam / adamw / sgd
    "lr": 0.001,
    "weight_decay": 0.0,
    "label_smoothing": 0.0,
    "lr_schedule": "none",      # none / cosine
    "augmentation": "none",     # none / flip / crop / crop_flip
    "early_stopping": {"enabled": False, "monitor": "val_accuracy", "patience": 3},
}

# 합성곱 블록의 채널 수. 블록마다 Conv(3x3) → (BatchNorm) → ReLU → MaxPool(2)
ARCHITECTURES = {
    "spec": [32, 64],        # 명세서 6.1 권장 구조 (SpecCNN 과 같음)
    "wide": [64, 128],       # 채널 2배
    "deep": [32, 64, 128],   # 블록 하나 더
}
CHOICES = {
    "architecture": tuple(ARCHITECTURES),
    "optimizer": ("adam", "adamw", "sgd"),
    "lr_schedule": ("none", "cosine"),
    "augmentation": ("none", "flip", "crop", "crop_flip"),
    "model_tag": (None, "B1", "B2"),
}
NUMBER_RANGES = {  # 이름: (최소, 최대, 정수인가)
    "epochs": (1, 100, True),
    "batch_size": (8, 512, True),
    "lr": (1e-6, 1.0, False),
    "weight_decay": (0.0, 0.1, False),
    "dropout": (0.0, 0.8, False),
    "label_smoothing": (0.0, 0.3, False),
}
# 아래 키 중 하나라도 기본값과 다르면 "개선 설정"(B2)으로 봅니다.
# 에폭·Batch 크기만 바꾼 것은 학습 길이 조절이라 B1 로 둡니다 (예: mock 실험의 1 에폭 Base). model_tag 로 직접 정할 수도 있습니다.
TUNABLE_KEYS = [k for k in DEFAULT_CONFIG if k not in ("model_tag", "epochs", "batch_size")]


def normalize_config(config):
    """학습 설정을 기본값으로 채우고 확인합니다. 틀리면 ValueError (메시지는 화면에 그대로 보여 줌)."""
    config = dict(config or {})
    unknown = set(config) - set(DEFAULT_CONFIG) - {"seed"}
    if unknown:
        raise ValueError(f"모르는 학습 설정입니다: {sorted(unknown)}. 쓸 수 있는 키: {sorted(DEFAULT_CONFIG)}")
    out = {**copy.deepcopy(DEFAULT_CONFIG), **config}
    out["early_stopping"] = {**DEFAULT_CONFIG["early_stopping"], **(config.get("early_stopping") or {})}

    for key, allowed in CHOICES.items():
        if out[key] not in allowed:
            raise ValueError(f"{key} 는 {[a for a in allowed if a]} 중 하나여야 합니다")
    for key, (lo, hi, is_int) in NUMBER_RANGES.items():
        value = out[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or (is_int and int(value) != value):
            raise ValueError(f"{key} 는 {'정수' if is_int else '숫자'}여야 합니다")
        if not lo <= value <= hi:
            raise ValueError(f"{key} 는 {lo} ~ {hi} 사이여야 합니다")
        out[key] = int(value) if is_int else float(value)
    out["batchnorm"] = bool(out["batchnorm"])

    es = out["early_stopping"]
    if es["monitor"] not in ("val_accuracy", "val_loss"):
        raise ValueError("early_stopping.monitor 는 val_accuracy 또는 val_loss 입니다 (Validation 으로만 결정)")
    if not isinstance(es["patience"], int) or not 1 <= es["patience"] <= 50:
        raise ValueError("early_stopping.patience 는 1 ~ 50 의 정수입니다")
    es["enabled"] = bool(es["enabled"])

    if out["model_tag"] is None:
        out["model_tag"] = "B1" if is_default(out) else "B2"
    return out


def is_default(config):
    """명세서 7장 기본 학습 설정과 같은가 (B1 기준)."""
    full = {**DEFAULT_CONFIG, **config}
    for key in TUNABLE_KEYS:
        if key == "early_stopping":
            if bool((full.get(key) or {}).get("enabled")):
                return False
        elif full[key] != DEFAULT_CONFIG[key]:
            return False
    return True


# ----------------------------------------------------------------- 모델 구조
def _arch_tensor(arch):
    return torch.tensor(list(json.dumps(arch, sort_keys=True).encode("utf-8")), dtype=torch.uint8)


def _arch_from_tensor(t):
    return json.loads(bytes(t.cpu().tolist()).decode("utf-8"))


def arch_of(config):
    """학습 설정 중 모델 모양을 정하는 값만."""
    return {"architecture": config.get("architecture", "spec"), "batchnorm": bool(config.get("batchnorm")),
            "dropout": float(config.get("dropout") or 0.0)}


def is_spec_arch(arch):
    return arch["architecture"] == "spec" and not arch["batchnorm"] and not arch["dropout"]


class ImprovedCNN(nn.Module):
    """채널·깊이·BatchNorm·Dropout 을 고를 수 있는 CNN.

    SpecCNN 과 똑같이 features(→ 128차원 특징, Memory Bank 에 씀) 와 classifier(128 → 10) 로 나뉩니다.
    spec 구조 + BatchNorm·Dropout 없음이면 SpecCNN 과 같은 순서로 층을 만들어 같은 초기값이 나옵니다.
    """

    def __init__(self, arch, num_classes=10):
        super().__init__()
        channels = ARCHITECTURES[arch["architecture"]]
        layers, in_ch, size = [], 3, 32
        for out_ch in channels:
            layers.append(nn.Conv2d(in_ch, out_ch, 3, padding=1))
            if arch["batchnorm"]:
                layers.append(nn.BatchNorm2d(out_ch))
            layers += [nn.ReLU(), nn.MaxPool2d(2)]
            in_ch, size = out_ch, size // 2
        layers.append(nn.Flatten())
        if arch["dropout"]:
            layers.append(nn.Dropout(arch["dropout"]))
        layers += [nn.Linear(in_ch * size * size, cnn.FEATURE_DIM), nn.ReLU()]
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(cnn.FEATURE_DIM, num_classes)
        if not is_spec_arch(arch):
            # 체크포인트만 보고 구조를 다시 만들 수 있게 구조 설정을 함께 저장합니다.
            self.register_buffer("arch_config", _arch_tensor(arch))

    def forward(self, x):
        return self.classifier(self.features(x))


class AutoCNN(cnn.SpecCNN):
    """SpecCNN 처럼 만들어지고, 읽는 가중치에 arch_config 가 있으면 그 구조로 바뀌는 모델.

    cnn.load, history.load_model / load_checkpoint 는 cnn.SpecCNN() 을 만든 뒤 가중치를 읽습니다.
    install() 이 cnn.SpecCNN 을 이 클래스로 바꿔 두면, 그 코드를 고치지 않고도 B2 체크포인트를 읽을 수 있습니다.
    arch_config 가 없는 가중치(B1, Step 2·3 의 기존 체크포인트)는 SpecCNN 과 똑같이 동작합니다.
    """

    def load_state_dict(self, state_dict, *args, **kwargs):
        if "arch_config" in state_dict:
            device = next(self.parameters()).device
            built = ImprovedCNN(_arch_from_tensor(state_dict["arch_config"])).to(device)
            self.features, self.classifier = built.features, built.classifier
            self.register_buffer("arch_config", built.arch_config)
        return super().load_state_dict(state_dict, *args, **kwargs)


_ORIGINAL_SPEC_CNN = cnn.SpecCNN


def install():
    """cnn.SpecCNN 을 AutoCNN 으로 바꿉니다. app.py 가 시작할 때 한 번 부릅니다."""
    if cnn.SpecCNN is _ORIGINAL_SPEC_CNN:
        cnn.SpecCNN = AutoCNN


def build_model(config):
    arch = arch_of(config)
    return (_ORIGINAL_SPEC_CNN() if is_spec_arch(arch) else ImprovedCNN(arch)).to(cnn.DEVICE)


def count_parameters(model):
    return int(sum(p.numel() for p in model.parameters()))


# ----------------------------------------------------------------- 학습
def augment(x, mode, generator):
    """배치 하나에 데이터 증강. flip: 좌우 뒤집기 / crop: 4픽셀 덧대고 32x32 무작위 자르기.

    SVHN(숫자)은 좌우 뒤집기를 하면 다른 숫자처럼 보일 수 있으니 crop 만 권합니다.
    """
    if mode in ("flip", "crop_flip"):
        flip = torch.rand(len(x), generator=generator) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
    if mode in ("crop", "crop_flip"):
        padded = nn.functional.pad(x, (4, 4, 4, 4), mode="reflect")
        dx = torch.randint(0, 9, (len(x),), generator=generator)
        dy = torch.randint(0, 9, (len(x),), generator=generator)
        x = torch.stack([padded[i, :, dy[i]:dy[i] + 32, dx[i]:dx[i] + 32] for i in range(len(x))])
    return x


def make_optimizer(params, config, lr=None):
    lr = config["lr"] if lr is None else lr
    if config["optimizer"] == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True, weight_decay=config["weight_decay"])
    if config["optimizer"] == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=config["weight_decay"])
    return torch.optim.Adam(params, lr=lr, weight_decay=config["weight_decay"])


def train_model(train_images, train_labels, val_images, val_labels, test_images, test_labels,
                config, save_path, report):
    """B1/B2 CNN 을 처음부터 학습하고 결과(에폭별 기록 + 최종 정확도 + 학습 시간)를 돌려줍니다.

    cnn.train_m0 과 같은 자리에서 쓰입니다 (app.py 의 train_work). 기본 설정이면 결과도 같습니다.
    조기 종료는 Validation 지표로만 판단하고, 가장 좋았던 에폭의 가중치로 되돌려 저장합니다.
    Public Test 는 기록만 하고 설정 선택에는 쓰지 않습니다 (명세서 Step 4 필수 프로토콜).
    """
    config = normalize_config(config)
    seed = config["seed"]
    torch.manual_seed(seed)  # 같은 seed → 같은 초기 가중치 (cnn.train_m0 과 같은 순서)
    np.random.seed(seed)

    train_loader = cnn.to_loader(train_images, train_labels, config["batch_size"], shuffle=True)
    val_loader = cnn.to_loader(val_images, val_labels, 256, shuffle=False)
    test_loader = cnn.to_loader(test_images, test_labels, 256, shuffle=False)

    model = build_model(config)
    optimizer = make_optimizer(model.parameters(), config)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
                 if config["lr_schedule"] == "cosine" else None)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=config["label_smoothing"])
    aug_gen = torch.Generator().manual_seed(seed)  # 증강 난수는 따로 (섞는 순서에 영향 없음)

    es = config["early_stopping"]
    sign = 1 if es["monitor"] == "val_accuracy" else -1  # 클수록 좋게
    best = {"score": None, "epoch": 0, "state": None}
    waited, stopped_early = 0, False

    history_rows = []
    started = time.perf_counter()
    epochs = config["epochs"]
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        lr_now = optimizer.param_groups[0]["lr"]
        model.train()
        for x, y in train_loader:
            if config["augmentation"] != "none":
                x = augment(x, config["augmentation"], aug_gen)
            x, y = x.to(cnn.DEVICE), y.to(cnn.DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
        if scheduler:
            scheduler.step()

        train_m = cnn.evaluate(model, train_loader)
        val_m = cnn.evaluate(model, val_loader)
        history_rows.append({
            "epoch": epoch,
            "train_loss": train_m["loss"], "train_accuracy": train_m["accuracy"],
            "val_loss": val_m["loss"], "val_accuracy": val_m["accuracy"],
            "lr": round(lr_now, 8), "seconds": round(time.perf_counter() - t0, 3),
        })
        report(epoch / epochs * 0.9, f"epoch {epoch}/{epochs} - val_acc {val_m['accuracy']}")

        score = sign * val_m["accuracy" if sign == 1 else "loss"]
        if best["score"] is None or score > best["score"]:
            best = {"score": score, "epoch": epoch,
                    "state": copy.deepcopy(model.state_dict()) if es["enabled"] else None}
            waited = 0
        else:
            waited += 1
            if es["enabled"] and waited >= es["patience"] and epoch < epochs:
                stopped_early = True
                break
    training_seconds = round(time.perf_counter() - started, 3)

    if es["enabled"] and best["state"] is not None:
        model.load_state_dict(best["state"])  # 가장 좋았던 에폭으로 되돌리기
    torch.save(model.state_dict(), save_path)
    return model, {
        "num_train_images": int(len(train_labels)),
        "history": history_rows,
        "final": {
            "train": cnn.evaluate(model, train_loader),
            "validation": cnn.evaluate(model, val_loader),
            "public_test": cnn.evaluate(model, test_loader),
        },
        "model_tag": config["model_tag"],
        "training_seconds": training_seconds,  # 명세서 Step 4: Baseline 과 개선 모델의 학습 시간
        "seconds_per_epoch": round(training_seconds / len(history_rows), 3),
        "epochs_run": len(history_rows),
        "best_epoch": best["epoch"],
        "stopped_early": stopped_early,
        "restored_best": bool(es["enabled"]),
        "num_parameters": count_parameters(model),
        "device": cnn.DEVICE,
    }


# ----------------------------------------------------------------- Fine-tuning 개선 (B3)
FT_DEFAULTS = {
    "ft_layers": "all",          # all / last (마지막 특징 층 + 분류기) / classifier (분류기만)
    "ft_retain": "random",       # random / class_balanced / episode_classes
    "ft_early_stopping": None,   # {"check_every": 10, "patience": 2} → Validation 정확도로 조기 종료
}
FT_CHOICES = {
    "ft_layers": ("all", "last", "classifier"),
    "ft_retain": ("random", "class_balanced", "episode_classes"),
}


def ft_options(config):
    """config 에서 Fine-tuning 개선 설정만 꺼내 확인합니다. 틀리면 ValueError."""
    out = {k: config.get(k, v) for k, v in FT_DEFAULTS.items()}
    for key, allowed in FT_CHOICES.items():
        if out[key] not in allowed:
            raise ValueError(f"{key} 는 {list(allowed)} 중 하나여야 합니다")
    es = out["ft_early_stopping"]
    if es:
        es = {"check_every": 10, "patience": 2, **es}
        if not (isinstance(es["check_every"], int) and 1 <= es["check_every"] <= 100):
            raise ValueError("ft_early_stopping.check_every 는 1 ~ 100 의 정수입니다")
        if not (isinstance(es["patience"], int) and 1 <= es["patience"] <= 20):
            raise ValueError("ft_early_stopping.patience 는 1 ~ 20 의 정수입니다")
        out["ft_early_stopping"] = es
    return out


def uses_ft_options(config):
    """계층 범위·Retain 선택·조기 종료 중 하나라도 기본값과 다른가."""
    opts = ft_options(config)
    return any(opts[k] != v for k, v in FT_DEFAULTS.items())


def is_improved_ft(config):
    """Fine-tuning 설정을 명세서 7장 기본값(50 Step, lr 0.0001, 전체 층, 무작위 Retain)에서 바꿨는가 (= B3)."""
    d = history.DEFAULT_CONFIG
    return (uses_ft_options(config) or config.get("ft_steps", d["ft_steps"]) != d["ft_steps"]
            or config.get("ft_lr", d["ft_lr"]) != d["ft_lr"])


def check_unlearning_config(config):
    """POST /api/unlearning 의 config 를 미리 확인합니다. 틀리면 ValueError."""
    config = config or {}
    ft_options(config)
    for key, (lo, hi) in {"ft_steps": (1, 1000), "ft_lr": (1e-6, 1.0)}.items():
        if key in config:
            v = config[key]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
                raise ValueError(f"{key} 는 {lo} ~ {hi} 사이의 숫자여야 합니다")
    if "ft_steps" in config and int(config["ft_steps"]) != config["ft_steps"]:
        raise ValueError("ft_steps 는 정수여야 합니다")


def retain_batches(batches, store, config, seed, how):
    """Fine-tuning 에 쓸 Base 배치 (ft_steps 개). Episode 는 절대 넣지 않습니다.

    random         : 실험 때 만든 retain 배치 (모든 방법에 같은 배치, 기존 M2 와 같음)
    class_balanced : 클래스마다 같은 수
    episode_classes: 절반은 Episode 에 있는 클래스의 Base 이미지, 절반은 무작위 Base
                     (S2 처럼 한 클래스만 지울 때 그 클래스 성능이 무너지지 않게)
    """
    bs = config["batch_size"]
    steps = int(config["ft_steps"])
    n = steps * bs
    rng = np.random.default_rng(seed + 7)
    base = np.array(sorted({str(s) for name in ("B_core", "B_fill") for s in batches[name].ravel()}))
    episode = {str(s) for s in batches["E"].ravel()}
    base = np.array([s for s in base if s not in episode])

    if how == "random":
        ids = batches["retain"].ravel()
        if len(ids) < n:
            ids = np.concatenate([ids, rng.choice(base, n - len(ids), replace=len(base) < n - len(ids))])
        ids = ids[:n]
    else:
        labels = np.array([store.labels[store.index[s]] for s in base])
        if how == "class_balanced":
            classes = np.unique(labels)
            per = int(np.ceil(n / len(classes)))
            picked = [rng.choice(base[labels == c], per, replace=(labels == c).sum() < per) for c in classes]
            ids = rng.permutation(np.concatenate(picked))[:n]
        else:  # episode_classes
            ep_classes = np.unique([store.labels[store.index[s]] for s in episode])
            focus = base[np.isin(labels, ep_classes)]
            half = n // 2
            ids = rng.permutation(np.concatenate([
                rng.choice(focus, half, replace=len(focus) < half),
                rng.choice(base, n - half, replace=len(base) < n - half),
            ]))
    return ids.reshape(-1, bs)


def trainable_parameters(model, layers):
    """Fine-tuning 할 계층 범위만 학습하게 하고, 그 파라미터를 돌려줍니다."""
    if layers == "all":
        return list(model.parameters())
    for p in model.parameters():
        p.requires_grad_(False)
    chosen = [model.classifier]
    if layers == "last":
        chosen.append([m for m in model.features if isinstance(m, nn.Linear)][-1])
    params = [p for m in chosen for p in m.parameters()]
    for p in params:
        p.requires_grad_(True)
    return params


def fine_tune(start_path, batches, store, config, seed, validation=None):
    """M2 Retain Fine-tuning. 개선 설정이 없으면 history.fine_tune 과 같습니다.

    validation: (sample_id 목록, 라벨, 이미지) — 조기 종료는 Validation 정확도로만 판단합니다.
    """
    opts = ft_options(config)
    if not uses_ft_options(config) and int(config["ft_steps"]) == len(batches["retain"]):
        return history.fine_tune(start_path, batches, store, config, seed)  # 기존 M2 그대로 (ft_lr 만 바꾼 경우 포함)

    model, _ = history.start_from_base(start_path, config["ft_lr"], seed)
    params = trainable_parameters(model, opts["ft_layers"])
    optimizer = torch.optim.Adam(params, lr=config["ft_lr"])
    steps = retain_batches(batches, store, config, seed, opts["ft_retain"])
    es = opts["ft_early_stopping"]
    if es and validation is None:
        raise ValueError("조기 종료에는 Validation 집합이 필요합니다")

    loss_fn = nn.CrossEntropyLoss()
    started = time.perf_counter()
    eval_seconds = 0.0
    best = {"acc": None, "step": 0, "state": None}
    waited, done, stopped_early = 0, 0, False
    for i, ids in enumerate(steps, start=1):
        model.train()
        if opts["ft_layers"] != "all":  # 고정한 층의 BatchNorm 통계도 바꾸지 않습니다
            for m in model.features.modules():
                if isinstance(m, (nn.BatchNorm2d, nn.Dropout)):
                    m.eval()
        x, y = store.batch(ids)
        optimizer.zero_grad()
        loss_fn(model(x), y).backward()
        optimizer.step()
        done = i
        if es and (i % es["check_every"] == 0 or i == len(steps)):
            t = time.perf_counter()
            probs, _ = cnn.predict(model, validation[2])
            acc = float((probs.argmax(1) == np.asarray(validation[1])).mean())
            eval_seconds += time.perf_counter() - t
            if best["acc"] is None or acc > best["acc"]:
                best = {"acc": acc, "step": i, "state": copy.deepcopy(model.state_dict())}
                waited = 0
            else:
                waited += 1
                if waited >= es["patience"]:
                    stopped_early = i < len(steps)
                    break
    if es and best["state"] is not None:
        model.load_state_dict(best["state"])
    model.eval()
    return model, {
        "seconds": round(time.perf_counter() - started, 3),
        "gradient_updates": done,
        "eval_seconds": round(eval_seconds, 3),
        "planned_steps": len(steps),
        "stopped_early": stopped_early,
        "best_step": best["step"] if es else done,
        "best_val_accuracy": round(best["acc"], 4) if es and best["acc"] is not None else None,
        "trainable_parameters": int(sum(p.numel() for p in params)),
        "ft_options": opts,
    }


# ----------------------------------------------------------------- 모델 구분 표시
def model_tag(base_config):
    """Base 모델 설정의 B1 / B2."""
    base_config = base_config or {}
    return base_config.get("model_tag") or ("B1" if is_default(base_config) else "B2")


def tag_rows(rows, base_config):
    """GET .../metrics 의 rows 에 model_tag 를 붙입니다. 개선 Fine-tuning 으로 다시 실행한 행은 B3."""
    tag = model_tag(base_config)
    out = []
    for r in rows:
        improved = r.get("run_id") and r.get("method") == "M2" and is_improved_ft(r.get("config") or {})
        out.append({**r, "model_tag": "B3" if improved else tag, "base_model_tag": tag})
    return out
