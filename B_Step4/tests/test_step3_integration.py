"""Full-shape mock CPU integration; never a CIFAR/SVHN research result.

RUN_STEP3_INTEGRATION=1 opts into the larger producer/consumer integration check.
The existing STEP2 prepared ID manifests are copied, never modified.
"""
import csv
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pytest
import torch
from torch import nn
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class TinyImageCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 128), nn.ReLU())
        self.classifier = nn.Linear(128, 10)

    def extract_features(self, inputs):
        return self.features(inputs)

    def forward(self, inputs):
        return self.classifier(self.features(inputs))


@pytest.mark.skipif(os.environ.get("RUN_STEP3_INTEGRATION") != "1", reason="explicit CPU integration opt-in")
def test_full_shape_mock_end_to_end(tmp_path, monkeypatch):
    from contracts.step2 import file_sha256
    from data_pipeline import step2_loaders
    from ml import step2, history_training, step3_prediction
    from scripts.reproduce import execute_condition
    from scripts import reproduce
    monkeypatch.setattr(reproduce, "progress", lambda event: None)

    candidates = [Path(os.environ["B_STEP2_ROOT"])] if os.environ.get("B_STEP2_ROOT") else [
        ROOT.parent / "B_STEP2_공유용/B_Step2", ROOT.parent / "B_Step2"]
    source = next((p for p in candidates if (p / "artifacts/prepared/cifar10_seed21_S1/data_preparation.json").is_file()), None)
    if source is None:
        pytest.skip("The previous STEP2 artifact ZIP is required for this integration check")
    prepared = tmp_path / "prepared"
    shutil.copytree(source / "artifacts/prepared/cifar10_seed21_S1", prepared)
    metadata = json.loads((prepared / "data_preparation.json").read_text(encoding="utf-8"))
    metadata["run_mode"] = "mock"
    (prepared / "data_preparation.json").write_text(json.dumps(metadata), encoding="utf-8")
    with (prepared / "evaluation_labels.csv").open(encoding="utf-8", newline="") as stream:
        labels = {row["sample_id"]: int(row["label"]) for row in csv.DictReader(stream)}

    class SyntheticDataset:
        def __init__(self, dataset, split, raw):
            self.dataset, self.split = dataset, split

        def __len__(self):
            return 50000 if self.split == "train" else 10000

        def __getitem__(self, index):
            sid = f"{self.dataset}_v1_{self.split}_{index:06d}"
            label = labels[sid]  # Holdout IDs have no labels and must never be accessed.
            color = [(label * 23 + channel * 47) % 256 for channel in range(3)]
            pixels = np.empty((32, 32, 3), dtype=np.uint8)
            pixels[:] = color
            return Image.fromarray(pixels), label

    real_loader = step2_loaders.ImageBatchLoader

    def loader_factory(prep, raw):
        return real_loader(prep, raw, dataset_factory=SyntheticDataset)

    monkeypatch.setattr(step2_loaders, "ImageBatchLoader", loader_factory)
    monkeypatch.setattr(step3_prediction, "ImageBatchLoader", loader_factory)
    monkeypatch.setattr(history_training, "_loader", loader_factory)
    monkeypatch.setattr(history_training, "build_model", lambda _: TinyImageCNN())
    monkeypatch.setattr(step2, "build_model", lambda _: TinyImageCNN())
    torch.set_num_threads(1)
    config = {key: metadata[key] for key in ("schema_version", "run_mode", "dataset_id", "dataset_version", "seed", "scenario", "class_names")}
    config["device"] = "cpu"
    training = tmp_path / "mock_base"
    (training / "checkpoints").mkdir(parents=True)
    torch.manual_seed(21)
    model = TinyImageCNN()
    # 합성 이미지와 작은 테스트 모델로도 Base의 950회 업데이트를 실제 수행한다.
    # 실제 CIFAR-10 이미지를 학습한 결과로 사용하지 않는다.
    loader = loader_factory(prepared, tmp_path / "synthetic_raw")
    base_ids = list(loader.eval_sets["retain"])
    data = loader.load(base_ids)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    generator = torch.Generator().manual_seed(21)
    started = time.perf_counter()
    updates = 0
    for epoch in range(5):
        order = torch.randperm(len(base_ids), generator=generator)
        for offset in range(0, len(order), 50):
            batch = order[offset:offset + 50]
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(data["inputs"][batch]), data["labels"][batch]).backward()
            optimizer.step()
            updates += 1
    assert updates == 950
    base_seconds = time.perf_counter() - started
    model.eval()
    del data
    base = {"schema_version": "1.1", "run_mode": "mock", "config": config,
            "phase": "base", "step": updates, "epoch": 5, "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(), "rng_state": history_training._rng_state(),
            "model_id": "model_mock_base", "experiment_id": "exp_mock_base", "checkpoint_id": "ckpt_mock_base",
            "feature_pipeline_id": "feat_mock_base", "model_config": {"architecture": "TinyImageCNN", "feature_dim": 128},
            "preparation_sha256": file_sha256(prepared / "data_preparation.json")}
    cp = training / "checkpoints/base.pt"
    torch.save(base, cp)
    bank = step2.build_memory_bank(model, base, loader_factory(prepared, tmp_path / "synthetic_raw"))
    bank["run_mode"] = "mock"
    bank["checkpoint_sha256"] = file_sha256(cp)
    (training / "memory_bank").mkdir()
    bank_path = training / "memory_bank/full_bank.json"
    bank_path.write_text(json.dumps(bank), encoding="utf-8")
    (training / "cost.json").write_text(json.dumps({"base_train_seconds": base_seconds, "gradient_updates": updates,
                                                   "checkpoint_bytes": cp.stat().st_size}), encoding="utf-8")
    with (training / "training_ids.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_id", "label"])
        writer.writeheader()
        writer.writerows({"sample_id": sid, "label": labels[sid]} for sid in base_ids)
    source = {"profile": "cifar10_seed21_S1", "preparation_dir": str(prepared), "training_dir": str(training),
              "base_checkpoint": str(cp), "bank": str(bank_path), "base_model_id": base["model_id"],
              "feature_pipeline_id": base["feature_pipeline_id"], "checkpoint_sha256": file_sha256(cp),
              "preparation_sha256": base["preparation_sha256"]}
    output = tmp_path / "mock_artifacts"
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        result = execute_condition(output, "cifar10_seed21_S1", config, source, tmp_path / "synthetic_raw")
    report = json.loads((output / result["verification_report"]).read_text(encoding="utf-8"))
    assert report["b_step3_status"] == "MOCK_VALIDATED", report
    assert result["research_verified"] is False
    assert all(row["status"] == "PASS" for row in report["checks"] if row["check_id"] != "S3-13")
