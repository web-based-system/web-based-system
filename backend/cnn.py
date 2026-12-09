"""CNN 모델 정의 + 학습 + 예측 (명세서 6.1, 7장, 8.1).

Flask 와 DB 를 import 하지 않습니다 (팀 규격: 모델 코드는 Flask 없이). app.py 가 이미지 배열을 넘겨줍니다.

M0 = Unlearning을 하기 전의 "기본 모델".
  - deletion_request 를 함께 주면: 명세서 8.1처럼 Base 9,500장으로 학습합니다 (Base Checkpoint).
    이때만 Memory Bank 를 만들 수 있습니다 (Base 1,000 + Episode 500).
  - 주지 않으면: 분할의 train 10,000장 전체로 학습합니다 (Memory Bank 없음).
나중에 M1~M4(Unlearning 방법)가 이 M0와 비교됩니다.
"""
import os

import numpy as np

# GPU(예: RTX 4060)에서도 같은 시드 → 같은 결과가 나오도록 결정적 연산을 씁니다.
# Rollback = Reference 검사(허용 오차 1e-4)와 최종 모델 확정 때의 재현 확인이 이 설정에 기대고 있습니다.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # 첫 CUDA 연산(cuBLAS 초기화) 전에만 설정하면 됨

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda":
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
FEATURE_DIM = 128  # Memory Bank 에 쓰는 특징 벡터 크기 (명세서 6.1)


class SpecCNN(nn.Module):
    """명세서 6.1 의 권장 구조.

    features   : Conv(3→32)-ReLU-Pool → Conv(32→64)-ReLU-Pool → Flatten → Linear(4096→128)-ReLU
                 여기서 나오는 128차원 벡터가 Memory Bank 의 "특징"입니다.
    classifier : Linear(128→10) → 클래스 10개의 점수
    """

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 32x32 → 16x16
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 16x16 → 8x8
            nn.Flatten(),                                                 # 64 x 8 x 8 = 4096
            nn.Linear(4096, FEATURE_DIM), nn.ReLU(),
        )
        self.classifier = nn.Linear(FEATURE_DIM, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x))


def to_tensor(images):
    """numpy 이미지(N,32,32,3, 0~255) → (N,3,32,32).
    명세서 7장: ToTensor()(0~1로 나누기) + 채널별 평균·표준편차 0.5 정규화 → 값 범위 -1~1
    """
    x = torch.tensor(images, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    return (x - 0.5) / 0.5


def to_loader(images, labels, batch_size, shuffle):
    """이미지와 라벨을 배치 단위로 잘라 주는 DataLoader."""
    y = torch.tensor(labels, dtype=torch.long)
    return DataLoader(TensorDataset(to_tensor(images), y), batch_size=batch_size, shuffle=shuffle)


def evaluate(model, loader):
    """평균 loss와 정확도(accuracy)를 계산합니다."""
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total_loss, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            total_loss += loss_fn(out, y).item()
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return {"loss": round(total_loss / n, 4), "accuracy": round(correct / n, 4)}


@torch.no_grad()
def predict(model, images, batch_size=500):
    """이미지 배열 → (CNN 확률 (N,10), 128차원 특징 (N,128)).

    model.features 로 특징을 뽑고, 그 특징을 classifier 에 넣어 확률을 냅니다.
    no_grad + eval 이라 모델 가중치는 절대 바뀌지 않습니다.
    """
    model.eval()
    probs, feats = [], []
    for i in range(0, len(images), batch_size):
        f = model.features(to_tensor(images[i:i + batch_size]).to(DEVICE))
        probs.append(torch.softmax(model.classifier(f), dim=1).cpu().numpy())
        feats.append(f.cpu().numpy())
    return np.concatenate(probs), np.concatenate(feats)


def load(path):
    """저장된 가중치(.pt)를 읽어 SpecCNN 모델로 돌려줍니다."""
    model = SpecCNN().to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()
    return model


def train_m0(train_images, train_labels, val_images, val_labels, test_images, test_labels,
             epochs, batch_size, lr, seed, save_path, report):
    """M0를 학습하고 결과(에폭별 기록 + 최종 정확도)를 돌려줍니다.

    어떤 이미지로 학습할지는 app.py 가 정해서 넘겨줍니다 (Train 전체 또는 Base 9,500장).
    report(progress, message): 진행 상황(0~1)을 작업(job)에 알려주는 함수
    """
    torch.manual_seed(seed)  # 같은 seed → 같은 초기 가중치
    np.random.seed(seed)

    train_loader = to_loader(train_images, train_labels, batch_size, shuffle=True)
    val_loader = to_loader(val_images, val_labels, 256, shuffle=False)
    test_loader = to_loader(test_images, test_labels, 256, shuffle=False)

    model = SpecCNN().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    history = []  # 에폭마다 train/validation 성능 기록 → 화면에서 그래프로 그리기
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()

        train_m = evaluate(model, train_loader)
        val_m = evaluate(model, val_loader)
        history.append({
            "epoch": epoch,
            "train_loss": train_m["loss"], "train_accuracy": train_m["accuracy"],
            "val_loss": val_m["loss"], "val_accuracy": val_m["accuracy"],
        })
        report(epoch / epochs * 0.9, f"epoch {epoch}/{epochs} - val_acc {val_m['accuracy']}")

    torch.save(model.state_dict(), save_path)  # 체크포인트 저장 (Memory Bank·Unlearning 에서 불러옴)
    return model, {
        "num_train_images": int(len(train_labels)),
        "history": history,
        "final": {
            "train": evaluate(model, train_loader),
            "validation": evaluate(model, val_loader),
            "public_test": evaluate(model, test_loader),
        },
    }
