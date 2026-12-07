"""프로젝트 권장 CNN 구조. 분류층 직전의 특징은 128차원이다."""

from torch import nn


class BaseCNN(nn.Module):
    def __init__(self, channels=(32, 64)):
        super().__init__()
        first, second = channels
        self.features = nn.Sequential(
            nn.Conv2d(3, first, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(first, second, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(second * 8 * 8, 128),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(128, 10)

    def extract_features(self, images):
        return self.features(images)

    def forward(self, images):
        return self.classifier(self.extract_features(images))
