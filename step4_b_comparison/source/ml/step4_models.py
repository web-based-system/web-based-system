"""STEP4 model choices and controlled Base/FT configuration."""

from torch import nn

from contracts.step2 import ProjectError
from .base_cnn import BaseCNN


STEP4_VARIANTS = ("B0", "B1", "B2", "B3")
WEIGHT_DECAY_CHOICES = (1e-4, 1e-3)
FT_RATE_CHOICES = (5e-5, 2e-4)

# Each recipe starts from B1. All history and unlearning settings stay common.
BASE_CANDIDATES = {
    "wide": {"architecture": "WideBaseCNN"},
    "lr": {"learning_rate": 0.0005},
    "augmentation": {"augmentation": "reflect_crop4_dataset_flip"},
    "stopping": {"stopping": "validation_loss_patience1_restore_best"},
}


class TutorialCNN128(nn.Module):
    """PyTorch CIFAR-10 tutorial CNN with a 128-unit feature layer."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 6, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(),
            nn.Linear(120, 128),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(128, 10)

    def extract_features(self, images):
        return self.features(images)

    def forward(self, images):
        return self.classifier(self.extract_features(images))


def build_model(model_config=None):
    """Select the network by the saved architecture; legacy checkpoints use BaseCNN."""
    architecture = (model_config or {}).get("architecture", "BaseCNN")
    if architecture == "BaseCNN":
        return BaseCNN()
    if architecture == "WideBaseCNN":
        return BaseCNN(channels=(64, 128))
    if architecture == "TutorialCNN128":
        return TutorialCNN128()
    raise ProjectError("INVALID_CONFIG", "지원하지 않는 CNN 구조입니다.", {"architecture": architecture})


def resolve_base_config(config, baseline):
    """Only the model architecture (B0) or Base weight decay (B2) may change."""
    overrides = config.get("model_config", {})
    if not isinstance(overrides, dict):
        raise ProjectError("INVALID_CONFIG", "model_config는 JSON 객체여야 합니다.")
    if config.get("step4") is not True:
        requested = {**baseline, **overrides}
        if requested != baseline:
            raise ProjectError("VALIDATION_FAILED", "Step 2 기본 CNN 학습 설정과 다릅니다.", {"expected": baseline})
        return dict(baseline)
    variant = config.get("model_variant")
    if "base_candidate" in config:
        candidate = config["base_candidate"]
        if variant != "B2" or candidate not in BASE_CANDIDATES:
            raise ProjectError("INVALID_CONFIG", "등록되지 않은 B2 비교 후보입니다.")
        expected = {**baseline, "weight_decay": 0.0, **BASE_CANDIDATES[candidate]}
        if {**expected, **overrides} != expected:
            raise ProjectError("INVALID_CONFIG", "한 항목만 바꾸는 B2 후보의 설정과 다릅니다.")
        return expected
    if variant not in ("B0", "B1", "B2"):
        raise ProjectError("INVALID_CONFIG", "STEP4 Base 학습은 B0, B1 또는 B2를 지정하세요. B3는 B2 Base를 공유합니다.")
    architecture = "TutorialCNN128" if variant == "B0" else "BaseCNN"
    weight_decay = WEIGHT_DECAY_CHOICES[0] if variant == "B2" else 0.0
    expected = {**baseline, "architecture": architecture, "weight_decay": weight_decay}
    requested = {**expected, **overrides}
    allowed_decay = WEIGHT_DECAY_CHOICES if variant == "B2" else (0.0,)
    decay = requested["weight_decay"]
    if (type(decay) not in (int, float) or decay not in allowed_decay
            or {**requested, "weight_decay": weight_decay} != expected):
        raise ProjectError("INVALID_CONFIG", "STEP4 Base 설정이 모델 변형의 고정 조건과 다릅니다.",
                           {"expected": expected, "allowed_weight_decay": list(allowed_decay)})
    return {**expected, "weight_decay": decay}


def resolve_ft_config(config, baseline):
    """Retain 50 updates and the same schedule; B3 may vary only the learning rate."""
    requested = dict(baseline)
    if config.get("step4") is True:
        variant = config.get("model_variant")
        if variant not in STEP4_VARIANTS:
            raise ProjectError("INVALID_CONFIG", "STEP4 FT에는 B0~B3 모델 변형이 필요합니다.")
        overrides = config.get("method_params", {})
        if not isinstance(overrides, dict) or set(overrides) - {"steps", "batch_size", "learning_rate"}:
            raise ProjectError("INVALID_CONFIG", "STEP4 FT method_params는 step 수, 배치 크기, 학습률을 받습니다.")
        requested.update(overrides)
        allowed_rates = FT_RATE_CHOICES if variant == "B3" else (baseline["learning_rate"],)
        if (type(requested["steps"]) is not int or requested["steps"] != baseline["steps"]
                or type(requested["batch_size"]) is not int or requested["batch_size"] != baseline["batch_size"]
                or requested["learning_rate"] not in allowed_rates):
            raise ProjectError("INVALID_CONFIG", "STEP4 FT 조건이 다릅니다. B3는 학습률만 바꿀 수 있습니다.",
                               {"expected": baseline, "allowed_learning_rates": list(allowed_rates)})
    if config.get("fine_tuning_config", requested) != requested:
        raise ProjectError("INVALID_CONFIG", "fine_tuning_config와 FT 실행 설정이 다릅니다.", {"expected": requested})
    return requested
