"""추가 학습 CNN과 고정 Base 특징을 분리한 STEP 3 예측."""

import csv
import os
from pathlib import Path
import time

import numpy as np
import torch

from contracts.step2 import (
    ProjectError, emit_progress, ensure_new_files, file_sha256, make_result,
    prepare_output_dir, sha256_json, validate_config, write_json,
)
from data_pipeline.step2_loaders import ImageBatchLoader
from evaluation.step2_validation import validate_memory_bank, validate_prediction_records
from .step2 import NeighborIndex, _save_predictions, load_bank, load_model


EVAL_SETS = ("forget", "retain", "validation", "public_test")
COUNTS = {"forget": 500, "retain": 9500, "validation": 2000, "public_test": 2000}


def _require(condition, message, **details):
    if not condition:
        raise ProjectError("CONFLICT", message, details)


def _signature(preparation_dir, raw_dir, base_checkpoint, bank, device):
    return {
        "preparation_dir": str(Path(preparation_dir).resolve()),
        "raw_dir": str(Path(raw_dir).resolve()),
        "preparation_sha256": file_sha256(Path(preparation_dir) / "data_preparation.json"),
        "base_checkpoint_path": str(Path(base_checkpoint).resolve()),
        "base_checkpoint_sha256": file_sha256(base_checkpoint),
        "bank_path": str(Path(bank).resolve()), "bank_sha256": file_sha256(bank),
        "device": str(torch.device(device)),
    }


@torch.inference_mode()
def cache_context(preparation_dir, raw_dir, base_checkpoint, bank, device="cpu", on_progress=None,
                  *, eval_sets=EVAL_SETS):
    """같은 조건의 모델들이 사용할 실제 입력·Base 특징·이웃을 한 번 생성한다.

    캐시는 파일 경로·해시·장치에 고정된다. full/retain Bank는 각각 별도 캐시를
    사용하며, 쿼리 특징 계산에는 Base 모델만 사용한다. STEP4 후보 선택 시에는
    Validation 이미지만 캐시에 담아 Public Test 추론을 확정 이후로 분리한다.
    """
    _require(isinstance(eval_sets, (list, tuple)) and eval_sets
             and all(name in EVAL_SETS for name in eval_sets)
             and len(eval_sets) == len(set(eval_sets)),
             "지원하는 비-Holdout 평가 집합을 지정하세요.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    signature = _signature(preparation_dir, raw_dir, base_checkpoint, bank, device)
    loader = ImageBatchLoader(preparation_dir, raw_dir)
    base_model, base = load_model(base_checkpoint, device)
    memory = load_bank(bank)
    for parameter in base_model.parameters():
        parameter.requires_grad_(False)
    _require(base["phase"] == "base", "고정 특징 추출기의 Base 체크포인트가 필요합니다.")
    _require(base["preparation_sha256"] == signature["preparation_sha256"], "Base 학습의 데이터 준비 자료가 다릅니다.")
    _require(base["feature_pipeline_id"] == memory["feature_pipeline_id"], "Base와 메모리의 특징 추출기가 다릅니다.")
    _require(base["model_id"] == memory["model_id"], "메모리가 지정된 Base 모델에서 생성되지 않았습니다.")
    if memory.get("checkpoint_sha256") is not None:
        _require(memory["checkpoint_sha256"] == signature["base_checkpoint_sha256"], "메모리의 Base 체크포인트 해시가 다릅니다.")
    with (Path(preparation_dir) / "memory_selection.csv").open(encoding="utf-8", newline="") as stream:
        selection = list(csv.DictReader(stream))
    retained_only = all(entry["role"] == "base" for entry in memory["entries"])
    validate_memory_bank(memory, selection, config=loader.metadata, retained_only=retained_only)
    _require(memory["class_names"] == loader.metadata["class_names"] == base["config"]["class_names"],
             "클래스 순서가 Base·메모리·데이터 사이에서 다릅니다.")
    # 메모리 특징의 생성 때와 같은 순서·256장 경계를 재현한다.
    entries = {entry["sample_id"]: entry for entry in memory["entries"]}
    for start in range(0, len(selection), 256):
        group = selection[start:start + 256]
        batch = loader.load([entry["sample_id"] for entry in group])
        actual = base_model.extract_features(batch["inputs"].to(device)).cpu()
        positions = [index for index, row in enumerate(group) if row["sample_id"] in entries]
        if positions:
            expected = torch.tensor([
                entries[group[index]["sample_id"]]["feature_vector"] for index in positions
            ], dtype=actual.dtype)
            torch.testing.assert_close(actual[positions], expected, atol=1e-6, rtol=1e-5)
    cohorts = {}
    index = NeighborIndex(memory)
    for name in eval_sets:
        ids = loader.eval_sets[name]
        if loader.metadata["run_mode"] == "research":
            _require(len(ids) == COUNTS[name], "정식 평가 집합의 수량이 다릅니다.", eval_set=name)
        images, vectors, neighbors, distances, votes = [], [], [], [], []
        for start in range(0, len(ids), 256):
            batch = loader.load(ids[start:start + 256])
            features = base_model.extract_features(batch["inputs"].to(device)).cpu().numpy()
            _require(features.shape == (len(batch["sample_ids"]), 128) and np.isfinite(features).all(),
                     "고정 Base 쿼리 특징이 유효하지 않습니다.")
            images.append(batch["inputs"])
            vectors.append(features)
            for sample_id, feature in zip(batch["sample_ids"], features):
                probability, neighbor_ids, neighbor_distances = index.search(sample_id, feature)
                votes.append(probability)
                neighbors.append(neighbor_ids)
                distances.append(neighbor_distances)
            emit_progress(on_progress, "cache_" + name, min(start + 256, len(ids)), len(ids))
        cohorts[name] = {
            "sample_ids": list(ids), "inputs": torch.cat(images),
            "features": np.concatenate(vectors), "knn_probs": votes,
            "neighbor_ids": neighbors, "neighbor_distances": distances,
        }
    return {"signature": signature, "loader": loader, "base_checkpoint": base,
            "bank": memory, "cohorts": cohorts,
            "cache_seconds": time.perf_counter() - started}


@torch.inference_mode()
def predict_records(model, checkpoint, context, eval_sets=EVAL_SETS, experiment_id=None,
                    history=None, method=None, reference_policy=None, on_progress=None):
    """CNN 확률은 현재 모델, k-NN은 캐시의 고정 Base 특징으로 계산한다."""
    _require(isinstance(eval_sets, (list, tuple)) and eval_sets
             and all(name in EVAL_SETS for name in eval_sets)
             and len(eval_sets) == len(set(eval_sets)),
             "지원하는 비-Holdout 평가 집합을 지정하세요.")
    _require(set(eval_sets) <= set(context["cohorts"]),
             "캐시에 요청한 평가 집합이 없습니다.", requested=list(eval_sets))
    base, memory = context["base_checkpoint"], context["bank"]
    base_model_id = checkpoint.get("base_model_id", checkpoint["model_id"])
    _require(base_model_id == base["model_id"], "현재 CNN과 고정 특징 추출기의 Base가 다릅니다.")
    _require(checkpoint["feature_pipeline_id"] == base["feature_pipeline_id"], "CNN의 특징 추출기 출처가 다릅니다.")
    _require(checkpoint["preparation_sha256"] == context["signature"]["preparation_sha256"],
             "현재 CNN의 데이터 준비 자료가 다릅니다.")
    _require(checkpoint["config"]["class_names"] == memory["class_names"], "CNN 클래스 순서가 메모리와 다릅니다.")
    model.eval()
    device = next(model.parameters()).device
    records = []
    total = sum(len(context["cohorts"][name]["sample_ids"]) for name in eval_sets)
    for name in eval_sets:
        cohort = context["cohorts"][name]
        for start in range(0, len(cohort["sample_ids"]), 256):
            images = cohort["inputs"][start:start + 256].to(device)
            probabilities = model(images).softmax(1).cpu().numpy()
            for local_index, model_probs in enumerate(probabilities):
                index = start + local_index
                knn_probs = cohort["knn_probs"][index]
                records.append({
                    "schema_version": "1.1", "run_mode": base["config"]["run_mode"],
                    "experiment_id": experiment_id or checkpoint["experiment_id"],
                    "model_id": checkpoint["model_id"], "checkpoint_id": checkpoint["checkpoint_id"],
                    "phase": checkpoint["phase"], "step": checkpoint["step"],
                    "sample_id": cohort["sample_ids"][index], "eval_set": name,
                    "modality": "image", "class_names": memory["class_names"],
                    "memory_bank_id": memory["bank_id"], "feature_pipeline_id": memory["feature_pipeline_id"],
                    "model_probs": model_probs.tolist(), "knn_probs": knn_probs,
                    "combined_probs": (0.8 * model_probs.astype(np.float64)
                                       + 0.2 * np.asarray(knn_probs)).tolist(),
                    "neighbor_ids": cohort["neighbor_ids"][index],
                    "neighbor_distances": cohort["neighbor_distances"][index],
                    "base_model_id": base["model_id"],
                    "base_checkpoint_sha256": context["signature"]["base_checkpoint_sha256"],
                    "history": history or checkpoint.get("history"), "method": method,
                    "reference_policy": reference_policy,
                })
            emit_progress(on_progress, "predict_" + name, len(records), total)
    validate_prediction_records(records, memory, expected_sample_ids=[
        sid for name in eval_sets for sid in context["cohorts"][name]["sample_ids"]
    ])
    return records


def predict(config, inputs, output_dir, on_progress=None):
    """공통 worker 인터페이스. 산출물은 output_dir 기준 상대 경로로 반환한다."""
    started = time.perf_counter()
    config = validate_config(config)
    required = ("preparation_dir", "raw_dir", "checkpoint", "base_checkpoint", "bank")
    if not isinstance(inputs, dict) or not all(inputs.get(name) for name in required):
        raise ProjectError("INVALID_CONFIG", "STEP 3 예측 입력 경로가 누락됐습니다.", {"required": list(required)})
    device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    signature = _signature(inputs["preparation_dir"], inputs["raw_dir"], inputs["base_checkpoint"], inputs["bank"], device)
    eval_sets = config.get("eval_sets", EVAL_SETS)
    context = inputs.get("context")
    created_context = context is None
    if context is None:
        context = cache_context(inputs["preparation_dir"], inputs["raw_dir"],
                                inputs["base_checkpoint"], inputs["bank"], device, on_progress,
                                eval_sets=eval_sets)
    _require(context["signature"] == signature, "예측 캐시의 입력 파일·장치가 현재 요청과 다릅니다.")
    if config.get("step4_stage") == "validation":
        _require(list(eval_sets) == ["validation"] and set(context["cohorts"]) == {"validation"},
                 "후보 평가에는 Validation 전용 예측·캐시를 사용하세요.")
    for name in ("schema_version", "run_mode", "dataset_id", "dataset_version", "seed", "scenario"):
        _require(context["loader"].metadata[name] == config[name], "예측 설정과 데이터 준비가 다릅니다.", field=name)
    evaluation_started = time.perf_counter()
    model, checkpoint = load_model(inputs["checkpoint"], device)
    root = prepare_output_dir(output_dir)
    names = ("config.json", "predictions/model_predictions.parquet", "memory_bank/bank.json",
             "prediction_provenance.json", "cost.json", "run_result.json")
    ensure_new_files(root, names)
    records = predict_records(
        model, checkpoint, context, eval_sets,
        config.get("experiment_id"), config.get("history"), config.get("method"),
        config.get("reference_policy"), on_progress,
    )
    _save_predictions(root / names[1], records)
    write_json(root / "config.json", {**config, "operation": "predict"})
    write_json(root / "memory_bank/bank.json", context["bank"])
    provenance = {**signature, "checkpoint_sha256": file_sha256(inputs["checkpoint"]),
                  "model_id": checkpoint["model_id"], "checkpoint_id": checkpoint["checkpoint_id"],
                  "base_model_id": context["base_checkpoint"]["model_id"],
                  "feature_pipeline_id": checkpoint["feature_pipeline_id"],
                  "memory_bank_id": context["bank"]["bank_id"], "feature_dim": 128,
                  "query_feature_source": "frozen_base_checkpoint", "prediction_count": len(records),
                  "sample_ids_sha256": sha256_json([row["sample_id"] for row in records]),
                  "holdout_accessed": False, "cache_eval_sets": list(context["cohorts"]),
                  "cache_seconds": context["cache_seconds"]}
    write_json(root / "prediction_provenance.json", provenance)
    cost = {"evaluation_seconds": time.perf_counter() - evaluation_started,
            "memory_seconds": context["cache_seconds"] if created_context else None,
            "gradient_updates": 0}
    write_json(root / "cost.json", cost)
    result = make_result([
        {"kind": "config", "path": "config.json"},
        {"kind": "predictions", "path": names[1]},
        {"kind": "memory_bank", "path": "memory_bank/bank.json"},
        {"kind": "provenance", "path": "prediction_provenance.json"},
        {"kind": "cost", "path": "cost.json"},
    ], time.perf_counter() - started, metadata={
        "experiment_id": records[0]["experiment_id"], "model_id": checkpoint["model_id"],
        "checkpoint_id": checkpoint["checkpoint_id"], "prediction_count": len(records),
        "feature_pipeline_id": checkpoint["feature_pipeline_id"], "memory_bank_id": context["bank"]["bank_id"],
    })
    result["cost"].update(cost)
    write_json(root / "run_result.json", result)
    return result
