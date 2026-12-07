"""Base CNN, 고정 특징 Memory Bank와 M1의 파일 기반 실행 함수.

A의 준비 자료와 ImageBatchLoader를 사용하며 Flask/DB에 의존하지 않는다.
학습·예측·삭제 결과는 호출자가 지정한 새 작업 디렉터리에 보존한다.
"""

import copy
import csv
import json
import os
import platform
import random
import shutil
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from torch import nn

from contracts.step2 import (
    ProjectError, emit_progress, ensure_new_files, file_sha256, prepare_output_dir,
    sha256_json, validate_config, verify_artifact_hashes, write_csv, write_json,
)
from data_pipeline.step2_loaders import ImageBatchLoader

from .step4_models import build_model, resolve_base_config

EVAL_SETS = ("forget", "retain", "validation", "public_test")
MODEL_CONFIG = {
    "architecture": "BaseCNN", "feature_dim": 128, "num_classes": 10,
    "epochs": 5, "batch_size": 50, "optimizer": "Adam", "learning_rate": 0.001,
}


def _require(condition, message, **details):
    if not condition:
        raise ProjectError("VALIDATION_FAILED", message, details)


def _read_json(path):
    try:
        with Path(path).open(encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, ValueError) as error:
        raise ProjectError("NOT_FOUND", "입력 JSON을 읽을 수 없습니다.", {"path": str(path), "reason": str(error)}) from error


def _config(config):
    result = validate_config(config)
    if result["run_mode"] != "research":
        raise ProjectError("INVALID_CONFIG", "B STEP 2 실행에는 실제 research 입력을 사용하세요.")
    return result


def _identity(prefix):
    return prefix + "_" + str(uuid.uuid4())


def _device(config):
    requested = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    if str(requested).startswith("cuda") and not torch.cuda.is_available():
        raise ProjectError("DEPENDENCY_MISSING", "요청한 CUDA 실행 장치를 사용할 수 없습니다.")
    return torch.device(requested)


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _seed(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def _rng_state(generator):
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {"algorithm": numpy_state[0], "keys": numpy_state[1].tolist(),
                  "position": numpy_state[2], "has_gauss": numpy_state[3], "cached_gaussian": numpy_state[4]},
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "data_loader_generator": generator.get_state(),
    }


def _save_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        torch.save(value, stream)


def _prepared(config, inputs):
    if not isinstance(inputs, dict) or not inputs.get("preparation_dir") or not inputs.get("raw_dir"):
        raise ProjectError("INVALID_CONFIG", "inputs.preparation_dir와 inputs.raw_dir가 필요합니다.")
    loader = ImageBatchLoader(inputs["preparation_dir"], inputs["raw_dir"])
    metadata = loader.metadata
    for key in ("dataset_id", "dataset_version", "seed", "scenario", "run_mode"):
        _require(metadata.get(key) == config.get(key), "설정과 A 준비 자료가 다릅니다.", field=key)
    verify_artifact_hashes(loader.preparation_dir, metadata, [
        "sample_id_map.csv", "deletion_manifest.csv", "memory_selection.csv",
        "evaluation_labels.csv", "eval_sets.json",
    ])
    _require(len(loader.eval_sets["retain"]) == 9500 and len(loader.eval_sets["forget"]) == 500,
             "Base/Episode 수량이 잘못됐습니다.")
    return loader


def _config_file(root, config):
    path = root / "config.json"
    if path.exists():
        _require(_read_json(path) == config, "기존 작업 config가 실행 설정과 다릅니다.")
    else:
        write_json(path, config)


def _result(root, artifacts, started, updates=0, metadata=None):
    result = {
        "artifacts": [{"kind": kind, "path": path} for kind, path in artifacts],
        "cost": {"elapsed_seconds": time.perf_counter() - started, "gradient_updates": int(updates)},
        "metadata": metadata or {},
    }
    for artifact in result["artifacts"]:
        _require((root / artifact["path"]).is_file(), "성공 산출물이 없습니다.", path=artifact["path"])
    write_json(root / "run_result.json", result)
    return result


@torch.inference_mode()
def _evaluate(model, tensors, labels, device):
    model.eval()
    loss_sum, correct = 0.0, 0
    for start in range(0, len(labels), 256):
        x = tensors[start:start + 256].to(device)
        y = labels[start:start + 256].to(device)
        logits = model(x)
        loss_sum += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        correct += int((logits.argmax(1) == y).sum().item())
    return loss_sum / len(labels), correct / len(labels)


def load_model(path, device="cpu"):
    """안전한 체크포인트 로딩. 반환값은 (eval 모드 모델, 체크포인트 dict)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    _require(isinstance(checkpoint, dict) and "model_state_dict" in checkpoint,
             "B STEP 2 전체 체크포인트가 필요합니다.")
    model = build_model(checkpoint.get("model_config")).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, checkpoint


def load_bank(path):
    bank = _read_json(path)
    entries = bank.get("entries", [])
    ids = [row["sample_id"] for row in entries]
    _require(len(ids) == len(set(ids)) and len(ids) in (1000, 1500), "메모리 ID 수량·중복 오류입니다.")
    vectors = np.asarray([row["feature_vector"] for row in entries], dtype=np.float32)
    _require(vectors.shape == (len(entries), 128) and np.isfinite(vectors).all(), "메모리 특징 오류입니다.")
    _require(all(row["role"] in ("base", "episode") and type(row["class_id"]) is int
                 and row["class_id"] in range(10) for row in entries), "메모리 역할·라벨 오류입니다.")
    return bank


@torch.inference_mode()
def build_memory_bank(model, checkpoint, loader, on_progress=None):
    """A가 확정한 memory_selection.csv 순서로 1,500개 특징을 생성한다."""
    with (loader.preparation_dir / "memory_selection.csv").open(encoding="utf-8", newline="") as stream:
        selection = list(csv.DictReader(stream))
    _require(len(selection) == 1500, "A의 메모리 선정 수량이 1,500개여야 합니다.")
    model.eval()
    device = next(model.parameters()).device
    entries = []
    for start in range(0, len(selection), 256):
        rows = selection[start:start + 256]
        batch = loader.load([row["sample_id"] for row in rows])
        features = model.extract_features(batch["inputs"].to(device)).cpu().numpy()
        _require(features.shape == (len(rows), 128) and np.isfinite(features).all(), "특징 차원·유한값 오류입니다.")
        for row, feature, label in zip(rows, features, batch["labels"].tolist()):
            _require(int(row["class_id"]) == label, "선정 명단과 원본 정답이 다릅니다.")
            entries.append({"sample_id": row["sample_id"], "class_id": label,
                            "role": row["role"], "feature_vector": feature.tolist()})
        emit_progress(on_progress, "build_memory_bank", len(entries), len(selection))
    _require(sum(row["role"] == "base" for row in entries) == 1000
             and sum(row["role"] == "episode" for row in entries) == 500, "메모리 역할별 수량 오류입니다.")
    return {
        "schema_version": "1.1", "run_mode": "research", "bank_id": _identity("bank"),
        "feature_pipeline_id": checkpoint["feature_pipeline_id"], "class_names": checkpoint["config"]["class_names"],
        "dataset_id": checkpoint["config"]["dataset_id"], "dataset_version": "v1",
        "seed": checkpoint["config"]["seed"], "scenario": checkpoint["config"]["scenario"],
        "source_profile": loader.metadata.get("source_profile", "pipeline_v1"),
        "memory_selection_policy": loader.metadata.get("memory_selection_policy", "a_python_v1"),
        "model_id": checkpoint["model_id"], "checkpoint_id": checkpoint["checkpoint_id"],
        "neighbor_policy": "distance_sample_id_v1", "entries": entries,
    }


def _augment_base(images, generator, flip):
    """Sample an independent 32x32 crop per image. Never flip SVHN digits."""
    n = len(images)
    offsets = torch.randint(9, (2, n), generator=generator).to(images.device)
    axis = torch.arange(32, device=images.device)
    rows = offsets[0, :, None, None] + axis[None, :, None]
    cols = offsets[1, :, None, None] + axis[None, None, :]
    padded = nn.functional.pad(images, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1)
    cropped = padded[torch.arange(n, device=images.device)[:, None, None], rows, cols].permute(0, 3, 1, 2)
    if flip:
        mask = (torch.rand(n, generator=generator) < 0.5).to(images.device)
        cropped = torch.where(mask[:, None, None, None], cropped.flip((-1,)), cropped)
    return cropped.contiguous()


def train(config, inputs, output_dir, on_progress=None):
    """지정된 Base 9,500장으로 5 epoch를 학습하고 고정 메모리를 생성한다."""
    started = time.perf_counter()
    config = _config(config)
    _require(config.get("operation", "train_base") == "train_base", "Step 2 train_base만 지원합니다.")
    requested = resolve_base_config(config, MODEL_CONFIG)
    loader = _prepared(config, inputs)
    device = _device(config)
    _seed(config["seed"])
    model_id = config.get("model_id") or _identity("model")
    experiment_id = config.get("experiment_id") or _identity("exp")
    checkpoint_id = _identity("ckpt")
    feature_id = _identity("feat")
    config = {**config, "operation": "train_base", "model_config": requested,
              "model_id": model_id, "experiment_id": experiment_id, "device": str(device)}
    root = prepare_output_dir(output_dir)
    names = ["checkpoints/base.pt", "checkpoints/base_weights.pt", "checkpoint_manifest.csv",
             "training_ids.csv", "training_history.csv", "schedules/base_batches.json", "reload_check.json",
             "memory_bank/full_bank.json", "environment.json", "cost.json", "run_result.json"]
    ensure_new_files(root, names)
    _config_file(root, config)
    train_ids = list(loader.eval_sets["retain"])
    _require(set(train_ids).isdisjoint(loader.eval_sets["forget"]), "Episode가 Base 학습에 포함됐습니다.")
    data = loader.load(train_ids)
    validation = loader.load(loader.eval_sets["validation"])
    write_csv(root / "training_ids.csv", [{"sample_id": sid, "label": int(label)}
              for sid, label in zip(train_ids, data["labels"].tolist())], ["sample_id", "label"])
    generator = torch.Generator().manual_seed(config["seed"])
    model = build_model(requested).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=requested["learning_rate"],
                                 weight_decay=requested.get("weight_decay", 0.0))
    loss_fn = nn.CrossEntropyLoss()
    history, schedule, step = [], [], 0
    augmentation_rng = torch.Generator().manual_seed(config["seed"]) if requested.get("augmentation") else None
    use_stopping = bool(requested.get("stopping"))
    best_loss, selected = float("inf"), None
    train_started = time.perf_counter()
    for epoch in range(1, requested["epochs"] + 1):
        model.train()
        order = torch.randperm(len(train_ids), generator=generator)
        for start in range(0, len(order), requested["batch_size"]):
            positions = order[start:start + requested["batch_size"]]
            x, y = data["inputs"][positions].to(device), data["labels"][positions].to(device)
            if augmentation_rng is not None:
                x = _augment_base(x, augmentation_rng, config["dataset_id"] == "cifar10")
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            _require(bool(torch.isfinite(loss).item()), "학습 손실이 유한하지 않습니다.")
            loss.backward()
            optimizer.step()
            step += 1
            schedule.append({"step": step, "epoch": epoch,
                             "sample_ids": [train_ids[index] for index in positions.tolist()]})
            emit_progress(on_progress, "train_base", step, 950, "step")
        train_loss, train_accuracy = _evaluate(model, data["inputs"], data["labels"], device)
        val_loss, val_accuracy = _evaluate(model, validation["inputs"], validation["labels"], device)
        history.append({"epoch": epoch, "step": step, "train_loss": train_loss, "train_accuracy": train_accuracy,
                        "validation_loss": val_loss, "validation_accuracy": val_accuracy,
                        "elapsed_seconds": time.perf_counter() - train_started})
        emit_progress(on_progress, "validation", epoch, requested["epochs"], "epoch")
        if use_stopping:
            if val_loss >= best_loss:
                break
            best_loss = val_loss
            selected = (epoch, copy.deepcopy(model.state_dict()), copy.deepcopy(optimizer.state_dict()),
                        _rng_state(generator))
    selected_epoch = epoch
    rng = _rng_state(generator)
    if use_stopping:
        selected_epoch, weights, optimizer_state, rng = selected
        model.load_state_dict(weights)
        optimizer.load_state_dict(optimizer_state)
    if augmentation_rng is not None:
        rng["augmentation_generator"] = augmentation_rng.get_state()
    _synchronize(device)
    train_seconds = time.perf_counter() - train_started
    _require(step == epoch * 190 and (use_stopping or step == 950), "Base 학습 업데이트 횟수가 다릅니다.")
    selected_step = selected_epoch * 190
    model.eval()
    checkpoint = {
        "schema_version": "1.1", "run_mode": "research", "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(), "rng_state": rng,
        "step": selected_step, "phase": "base", "epoch": selected_epoch, "config": config, "model_config": requested,
        "model_id": model_id, "experiment_id": experiment_id, "checkpoint_id": checkpoint_id,
        "feature_pipeline_id": feature_id, "schedule_id": "schedule_" + sha256_json(schedule[:selected_step])[:16],
        "preparation_sha256": file_sha256(loader.preparation_dir / "data_preparation.json"),
        "training_ids_sha256": file_sha256(root / "training_ids.csv"),
    }
    _save_torch(root / "checkpoints/base.pt", checkpoint)
    _save_torch(root / "checkpoints/base_weights.pt", checkpoint["model_state_dict"])
    write_json(root / "schedules/base_batches.json", {"schedule_id": "schedule_" + sha256_json(schedule)[:16],
               "selected_step": selected_step, "checkpoint_schedule_id": checkpoint["schedule_id"], "batches": schedule})
    write_csv(root / "training_history.csv", history, list(history[0]))
    reloaded, _ = load_model(root / "checkpoints/base.pt", device)
    probe = validation["inputs"][:32].to(device)
    with torch.inference_mode():
        original_probs = model(probe).softmax(1)
        reloaded_probs = reloaded(probe).softmax(1)
        original_features = model.extract_features(probe)
        reloaded_features = reloaded.extract_features(probe)
        torch.testing.assert_close(original_probs, reloaded_probs, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(original_features, reloaded_features, atol=1e-6, rtol=1e-5)
        _require(tuple(reloaded_features.shape) == (len(probe), 128), "특징 차원 재검증 실패입니다.")
    write_json(root / "reload_check.json", {
        "status": "PASS", "atol": 1e-6, "rtol": 1e-5, "feature_dim": 128,
        "probe_ids": loader.eval_sets["validation"][:32],
        "before_probs": original_probs.cpu().tolist(), "after_probs": reloaded_probs.cpu().tolist(),
        "before_features": original_features.cpu().tolist(), "after_features": reloaded_features.cpu().tolist(),
        "max_probability_difference": float((original_probs - reloaded_probs).abs().max().item()),
        "checkpoint_sha256": file_sha256(root / "checkpoints/base.pt"),
    })
    for parameter in reloaded.parameters():
        parameter.requires_grad_(False)
    memory_started = time.perf_counter()
    bank = build_memory_bank(reloaded, checkpoint, loader, on_progress)
    bank["checkpoint_sha256"] = file_sha256(root / "checkpoints/base.pt")
    write_json(root / "memory_bank/full_bank.json", bank)
    _synchronize(device)
    memory_seconds = time.perf_counter() - memory_started
    write_csv(root / "checkpoint_manifest.csv", [{
        "checkpoint_id": checkpoint_id, "model_id": model_id, "experiment_id": experiment_id,
        "phase": "base", "step": selected_step, "path": "checkpoints/base.pt",
        "sha256": file_sha256(root / "checkpoints/base.pt"), "base_model_id": model_id,
        "schedule_id": checkpoint["schedule_id"], "config_hash": sha256_json(config),
    }], ["checkpoint_id", "model_id", "experiment_id", "phase", "step", "path", "sha256", "base_model_id", "schedule_id", "config_hash"])
    write_json(root / "environment.json", {
        "python": sys.version, "platform": platform.platform(), "torch": str(torch.__version__),
        "numpy": np.__version__, "device": str(device), "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda_version": torch.version.cuda, "seed": config["seed"], "num_workers": 0,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    })
    cost = {"base_train_seconds": train_seconds, "memory_seconds": memory_seconds,
            "trained_epochs": epoch, "selected_epoch": selected_epoch,
            "gradient_updates": step, "checkpoint_bytes": (root / "checkpoints/base.pt").stat().st_size}
    write_json(root / "cost.json", cost)
    artifacts = [("checkpoint", "checkpoints/base.pt"), ("weights", "checkpoints/base_weights.pt"),
                 ("checkpoint_manifest", "checkpoint_manifest.csv"), ("training_ids", "training_ids.csv"),
                 ("history", "training_history.csv"), ("schedule", "schedules/base_batches.json"),
                 ("verification", "reload_check.json"), ("memory_bank", "memory_bank/full_bank.json"),
                 ("environment", "environment.json"), ("config", "config.json"), ("cost", "cost.json")]
    return _result(root, artifacts, started, step, {
        "model_id": model_id, "checkpoint_id": checkpoint_id, "experiment_id": experiment_id,
        "feature_pipeline_id": feature_id, "memory_bank_id": bank["bank_id"],
        "checkpoint": "checkpoints/base.pt", "bank": "memory_bank/full_bank.json", **cost,
    })


class NeighborIndex:
    """float64 cosine 거리. 동률은 canonical sample_id 오름차순이다."""

    def __init__(self, bank):
        entries = bank["entries"]
        self.ids = np.asarray([entry["sample_id"] for entry in entries], dtype=str)
        self.labels = np.asarray([entry["class_id"] for entry in entries], dtype=np.int64)
        features = np.asarray([entry["feature_vector"] for entry in entries], dtype=np.float64)
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        self.normalized = np.divide(features, norms, out=np.zeros_like(features), where=norms != 0)

    def search(self, query_id, feature):
        vector = np.asarray(feature, dtype=np.float64)
        norm = np.linalg.norm(vector)
        normalized_query = np.divide(vector, norm, out=np.zeros_like(vector), where=norm != 0)
        distances = np.clip(1.0 - self.normalized @ normalized_query, 0.0, 2.0)
        candidates = np.flatnonzero(self.ids != query_id)
        _require(len(candidates) >= 5 and np.isfinite(distances[candidates]).all(), "최근접 후보가 부족하거나 거리가 유한하지 않습니다.")
        order = np.lexsort((self.ids[candidates], distances[candidates]))[:5]
        indices = candidates[order]
        votes = np.bincount(self.labels[indices], minlength=10).astype(np.float64) / 5.0
        return votes.tolist(), self.ids[indices].tolist(), distances[indices].tolist()


def _probabilities(values):
    array = np.asarray(values, dtype=np.float64)
    _require(array.shape == (10,) and np.isfinite(array).all() and (array >= 0).all()
             and (array <= 1).all() and abs(float(array.sum()) - 1.0) <= 1e-6,
             "클래스 확률이 규격과 다릅니다.")


@torch.inference_mode()
def predict_records(model, checkpoint, bank, loader, eval_sets=EVAL_SETS,
                    experiment_id=None, on_progress=None):
    """실제 평가 집합 전체의 예측과 A 검증용 쿼리 특징을 반환한다."""
    _require(bank["feature_pipeline_id"] == checkpoint["feature_pipeline_id"], "쿼리와 Bank 특징 추출기가 다릅니다.")
    _require(bank["model_id"] == checkpoint["model_id"], "Bank와 모델 출처가 다릅니다.")
    _require(bank["class_names"] == checkpoint["config"]["class_names"], "Bank와 모델 클래스 순서가 다릅니다.")
    _require(checkpoint["preparation_sha256"] == file_sha256(loader.preparation_dir / "data_preparation.json"),
             "학습 때의 A 준비 자료와 다릅니다.")
    _require(isinstance(eval_sets, (list, tuple)) and eval_sets and len(eval_sets) == len(set(eval_sets))
             and all(name in EVAL_SETS for name in eval_sets), "지원하는 비-Holdout 평가 집합을 지정하세요.")
    model.eval()
    device = next(model.parameters()).device
    index = NeighborIndex(bank)
    records, features_by_id = [], {}
    total = sum(len(loader.eval_sets[name]) for name in eval_sets)
    for eval_set in eval_sets:
        ids = loader.eval_sets[eval_set]
        for start in range(0, len(ids), 256):
            batch = loader.load(ids[start:start + 256])
            features = model.extract_features(batch["inputs"].to(device))
            probabilities = model.classifier(features).softmax(1).cpu().numpy()
            features = features.cpu().numpy()
            _require(features.shape == (len(batch["sample_ids"]), 128) and np.isfinite(features).all(), "쿼리 특징 오류입니다.")
            for sid, feature, model_probs in zip(batch["sample_ids"], features, probabilities):
                knn_probs, neighbor_ids, distances = index.search(sid, feature)
                combined = (0.8 * model_probs.astype(np.float64) + 0.2 * np.asarray(knn_probs)).tolist()
                for values in (model_probs, knn_probs, combined):
                    _probabilities(values)
                records.append({
                    "schema_version": "1.1", "run_mode": "research", "modality": "image",
                    "experiment_id": experiment_id or checkpoint["experiment_id"],
                    "model_id": checkpoint["model_id"], "checkpoint_id": checkpoint["checkpoint_id"],
                    "phase": checkpoint["phase"], "step": checkpoint["step"],
                    "sample_id": sid, "eval_set": eval_set, "class_names": bank["class_names"],
                    "memory_bank_id": bank["bank_id"], "feature_pipeline_id": bank["feature_pipeline_id"],
                    "model_probs": model_probs.tolist(), "knn_probs": knn_probs, "combined_probs": combined,
                    "neighbor_ids": neighbor_ids, "neighbor_distances": distances,
                })
                features_by_id[sid] = feature.tolist()
            emit_progress(on_progress, "predict_" + eval_set, len(records), total)
    return records, {"feature_pipeline_id": bank["feature_pipeline_id"], "features": features_by_id}


def _save_predictions(path, records):
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as error:
        raise ProjectError("DEPENDENCY_MISSING", "정식 Parquet 저장에는 pyarrow가 필요합니다.") from error
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        pq.write_table(pa.Table.from_pylist(records), stream, compression="snappy")
    readback = pq.read_table(path).to_pylist()
    _require(readback == records, "Parquet 저장 후 값이 달라졌습니다.")


def _prediction_inputs(config, inputs):
    loader = _prepared(config, inputs)
    if not inputs.get("checkpoint") or not inputs.get("bank"):
        raise ProjectError("INVALID_CONFIG", "inputs.checkpoint와 inputs.bank 경로가 필요합니다.")
    model, checkpoint = load_model(inputs["checkpoint"], _device(config))
    bank = load_bank(inputs["bank"])
    _require(bank.get("checkpoint_sha256") == file_sha256(inputs["checkpoint"]), "메모리의 체크포인트 해시가 다릅니다.")
    return loader, model, checkpoint, bank


def predict(config, inputs, output_dir, on_progress=None):
    """같은 Base 체크포인트와 고정 메모리로 세 종류 예측을 저장한다."""
    started = time.perf_counter()
    config = _config(config)
    loader, model, checkpoint, bank = _prediction_inputs(config, inputs)
    root = prepare_output_dir(output_dir)
    ensure_new_files(root, ["predictions/model_predictions.parquet", "query_features.json", "memory_bank/bank.json", "cost.json", "run_result.json"])
    experiment_id = config.get("experiment_id") or checkpoint["experiment_id"]
    config = {**config, "operation": "predict", "experiment_id": experiment_id}
    _config_file(root, config)
    records, queries = predict_records(model, checkpoint, bank, loader, config.get("eval_sets", EVAL_SETS),
                                       experiment_id, on_progress)
    _save_predictions(root / "predictions/model_predictions.parquet", records)
    write_json(root / "query_features.json", queries)
    write_json(root / "memory_bank/bank.json", bank)
    cost = {"evaluation_seconds": time.perf_counter() - started, "gradient_updates": 0}
    write_json(root / "cost.json", cost)
    return _result(root, [("predictions", "predictions/model_predictions.parquet"),
                         ("query_features", "query_features.json"), ("memory_bank", "memory_bank/bank.json"),
                         ("config", "config.json"), ("cost", "cost.json")], started, metadata={
        "experiment_id": experiment_id, "model_id": checkpoint["model_id"], "checkpoint_id": checkpoint["checkpoint_id"],
        "memory_bank_id": bank["bank_id"], "feature_pipeline_id": bank["feature_pipeline_id"],
        "prediction_count": len(records), **cost,
    })


def unlearn(config, inputs, output_dir, on_progress=None):
    """M1. 요청의 Episode만 새 메모리에서 제거하고 전후 예측을 보존한다."""
    started = time.perf_counter()
    config = _config(config)
    _require(config.get("method") == "M1", "Step 2 unlearn은 M1을 사용하세요.")
    loader, model, checkpoint, before_bank = _prediction_inputs(config, inputs)
    episode_ids = set(loader.eval_sets["forget"])
    bank_episode_ids = {row["sample_id"] for row in before_bank["entries"] if row["role"] == "episode"}
    _require(bank_episode_ids == episode_ids and len(before_bank["entries"]) == 1500, "삭제 요청과 full Bank가 다릅니다.")
    root = prepare_output_dir(output_dir)
    names = ["memory_bank/before_bank.json", "memory_bank/retain_bank.json", "predictions/before.parquet",
             "predictions/after.parquet", "predictions/model_predictions.parquet", "query_features.json",
             "checkpoints/after_m1.pt", "m1_check.json", "cost.json", "run_result.json"]
    ensure_new_files(root, names)
    experiment_id = config.get("experiment_id") or _identity("exp")
    config = {**config, "operation": "unlearn", "method": "M1", "experiment_id": experiment_id}
    _config_file(root, config)
    original_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    before, queries = predict_records(model, checkpoint, before_bank, loader, config.get("eval_sets", EVAL_SETS),
                                     checkpoint["experiment_id"], on_progress)
    memory_started = time.perf_counter()
    after_bank = {**before_bank, "bank_id": _identity("bank"), "parent_bank_id": before_bank["bank_id"],
                  "entries": [copy.deepcopy(row) for row in before_bank["entries"] if row["sample_id"] not in episode_ids]}
    _require(len(after_bank["entries"]) == 1000 and all(row["role"] == "base" for row in after_bank["entries"]),
             "M1 이후 메모리 역할·수량 오류입니다.")
    write_json(root / "memory_bank/before_bank.json", before_bank)
    write_json(root / "memory_bank/retain_bank.json", after_bank)
    memory_seconds = time.perf_counter() - memory_started
    after, after_queries = predict_records(model, checkpoint, after_bank, loader, config.get("eval_sets", EVAL_SETS),
                                           experiment_id, on_progress)
    _require(queries == after_queries, "M1 이후 쿼리 특징이 달라졌습니다.")
    _require(all(torch.equal(original_state[key], value.detach().cpu()) for key, value in model.state_dict().items()),
             "M1이 CNN 가중치를 변경했습니다.")
    _require(all(a["sample_id"] == b["sample_id"] and a["model_probs"] == b["model_probs"]
                 for a, b in zip(before, after)), "M1 이후 CNN 예측이 달라졌습니다.")
    _require(all(not episode_ids.intersection(row["neighbor_ids"]) for row in after), "삭제 ID가 이웃에 남았습니다.")
    _save_predictions(root / "predictions/before.parquet", before)
    _save_predictions(root / "predictions/after.parquet", after)
    _save_predictions(root / "predictions/model_predictions.parquet", after)
    _require(file_sha256(root / "predictions/after.parquet") == file_sha256(root / "predictions/model_predictions.parquet"),
             "표준 예측 파일과 M1 이후 예측 파일의 해시가 다릅니다.")
    write_json(root / "query_features.json", queries)
    (root / "checkpoints").mkdir(exist_ok=True)
    shutil.copyfile(inputs["checkpoint"], root / "checkpoints/after_m1.pt")
    _require(file_sha256(inputs["checkpoint"]) == file_sha256(root / "checkpoints/after_m1.pt"), "M1 체크포인트 사본이 다릅니다.")
    report = {
        "status": "PASS", "method": "M1", "before_bank_id": before_bank["bank_id"], "after_bank_id": after_bank["bank_id"],
        "before_total": 1500, "after_total": 1000, "episode_after": 0, "base_after": 1000,
        "cnn_state_dict_equal": True, "cnn_probabilities_equal": True, "query_features_equal": True,
        "base_entries_equal": after_bank["entries"] == [row for row in before_bank["entries"] if row["role"] == "base"],
        "removed_ids": sorted(episode_ids), "prediction_count": len(after),
        "before_checkpoint_sha256": file_sha256(inputs["checkpoint"]),
        "after_checkpoint_sha256": file_sha256(root / "checkpoints/after_m1.pt"),
    }
    _require(report["base_entries_equal"], "M1이 Base 메모리 내용을 변경했습니다.")
    write_json(root / "m1_check.json", report)
    cost = {"unlearn_seconds": memory_seconds, "memory_seconds": memory_seconds, "gradient_updates": 0,
            "evaluation_seconds": time.perf_counter() - started - memory_seconds}
    write_json(root / "cost.json", cost)
    return _result(root, [("memory_bank", "memory_bank/before_bank.json"), ("memory_bank", "memory_bank/retain_bank.json"),
                         ("predictions", "predictions/before.parquet"), ("predictions", "predictions/after.parquet"),
                         ("predictions", "predictions/model_predictions.parquet"),
                         ("query_features", "query_features.json"), ("checkpoint", "checkpoints/after_m1.pt"),
                         ("verification", "m1_check.json"), ("config", "config.json"), ("cost", "cost.json")], started, metadata={
        "experiment_id": experiment_id, "model_id": checkpoint["model_id"], "checkpoint_id": checkpoint["checkpoint_id"],
        "feature_pipeline_id": checkpoint["feature_pipeline_id"], "before_memory_bank_id": before_bank["bank_id"],
        "memory_bank_id": after_bank["bank_id"], "before_predictions": "predictions/before.parquet",
        "after_predictions": "predictions/after.parquet", "bank": "memory_bank/retain_bank.json", **cost,
    })
