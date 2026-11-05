"""CIFAR-10 / SVHN 원본을 미리 내려받습니다 (첫 API 호출이 오래 걸리지 않도록).
실행: python scripts/download_data.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import create_app  # noqa: E402
from app.services import data_service as ds  # noqa: E402

app = create_app({"DATASET_SOURCE": "torchvision"})
with app.app_context():
    for d in ("cifar10", "svhn"):
        for part in ("train", "test"):
            n = len(ds.load_official(d, part)["labels"])
            print(f"{d} {part}: {n}장")
