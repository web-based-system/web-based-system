"""v1.1 공통 함수: 학습·예측·Unlearning을 파일 경로로 호출한다."""
import copy
import json
import shutil
import time
import uuid
from pathlib import Path

from contracts.step2 import ProjectError, file_sha256, prepare_output_dir, validate_config, write_json


def train(config, inputs, output_dir, on_progress=None):
    """Base 학습 또는 이미 생성된 Base에서 Original/Reference 학습."""
    if config.get("operation") == "train_base":
        from .step2 import train as train_base
        return train_base(config, inputs, output_dir, on_progress)
    from .history_training import train as train_history
    return train_history(config, inputs, output_dir, on_progress)


def predict(config, inputs, output_dir, on_progress=None):
    from .step3_prediction import predict as predict_checkpoint
    return predict_checkpoint(config, inputs, output_dir, on_progress)


def _deletion_snapshot(config, inputs, root):
    """메모리 원본을 보존하고 모델 업데이트 전에 retain-only 파일을 확정한다."""
    from .step2 import load_bank
    from data_pipeline.step2_loaders import ImageBatchLoader
    required = ("bank", "preparation_dir", "raw_dir", "base_checkpoint", "checkpoint")
    if not isinstance(inputs, dict) or not all(inputs.get(field) for field in required):
        raise ProjectError("INVALID_CONFIG", "Unlearning 입력 경로가 누락됐습니다.", {"required": list(required)})
    started = time.perf_counter()
    loader = ImageBatchLoader(inputs["preparation_dir"], inputs["raw_dir"])
    for field in ("schema_version", "run_mode", "dataset_id", "dataset_version", "seed", "scenario"):
        if config.get(field) != loader.metadata.get(field):
            raise ProjectError("CONFLICT", "삭제 요청과 준비 자료의 조건이 다릅니다.", {"field": field})
    bank = load_bank(inputs["bank"])
    import torch
    base = torch.load(inputs["base_checkpoint"], map_location="cpu", weights_only=True)
    if bank.get("model_id") != base.get("model_id") or bank.get("feature_pipeline_id") != base.get("feature_pipeline_id"):
        raise ProjectError("CONFLICT", "삭제할 메모리와 Base 체크포인트의 계보가 다릅니다.")
    if bank.get("checkpoint_sha256") != file_sha256(inputs["base_checkpoint"]):
        raise ProjectError("CONFLICT", "메모리의 Base 체크포인트 해시가 다릅니다.")
    episode = set(loader.eval_sets["forget"])
    if len(bank["entries"]) != 1500 or {e["sample_id"] for e in bank["entries"] if e["role"] == "episode"} != episode:
        raise ProjectError("CONFLICT", "full Bank가 삭제 요청의 Episode와 다릅니다.")
    entries = [copy.deepcopy(e) for e in bank["entries"] if e["sample_id"] not in episode]
    if len(entries) != 1000 or any(e["role"] != "base" for e in entries):
        raise ProjectError("CONFLICT", "삭제 후 Base 메모리는 1,000개여야 합니다.")
    retained = {**bank, "bank_id": "bank_" + str(uuid.uuid4()), "parent_bank_id": bank["bank_id"], "entries": entries}
    if inputs.get("retain_bank"):
        retained = load_bank(inputs["retain_bank"])
        if retained["entries"] != entries or retained.get("feature_pipeline_id") != bank["feature_pipeline_id"]:
            raise ProjectError("CONFLICT", "공통 retain-only Bank가 실제 삭제 결과와 다릅니다.")
    (root / "memory_bank").mkdir(exist_ok=True)
    write_json(root / "memory_bank/full_bank.json", bank)
    write_json(root / "memory_bank/retain_bank.json", retained)
    return retained, time.perf_counter() - started


def unlearn(config, inputs, output_dir, on_progress=None):
    """M1의 CNN 보존 또는 M2/M3 모델 갱신. 예측은 predict로 별도 실행한다."""
    config = validate_config(config)
    method = config.get("method")
    if method in ("M2", "M3"):
        from .history_training import FT_CONFIG, unlearn_model
        from .step4_models import resolve_ft_config
        expected_steps = 50 if method == "M2" else (200 if config.get("history") == "early" else 40)
        expected = {"steps": expected_steps, "learning_rate": 0.0001 if method == "M2" else 0.0003, "batch_size": 50}
        params = config.get("method_params", {})
        if method == "M2" and config.get("step4") is True:
            resolve_ft_config(config, FT_CONFIG)
        elif not isinstance(params, dict) or any(key not in expected or value != expected[key] for key, value in params.items()):
            raise ProjectError("INVALID_CONFIG", "STEP 3 고정 방법 설정과 다릅니다.", {"expected": expected})
        root = prepare_output_dir(output_dir)
        if any(root.iterdir()):
            raise ProjectError("CONFLICT", "Unlearning 출력은 새 작업 폴더여야 합니다.")
        started = time.perf_counter()
        retained, seconds = _deletion_snapshot(config, inputs, root)
        result = unlearn_model(config, inputs, root, on_progress)
        result["metadata"].update({"bank": "memory_bank/retain_bank.json", "memory_bank_id": retained["bank_id"]})
        result["artifacts"].extend({"kind": "memory_bank", "path": name} for name in
                                  ("memory_bank/full_bank.json", "memory_bank/retain_bank.json"))
        result["cost"]["memory_seconds"] = seconds
        result["cost"]["elapsed_seconds"] = time.perf_counter() - started
        cost_path = root / "cost.json"
        cost = json.loads(cost_path.read_text(encoding="utf-8"))
        cost["memory_seconds"] = seconds
        if cost.get("unlearn_seconds") is not None:
            cost["unlearn_seconds"] += seconds
            result["cost"]["unlearn_seconds"] = cost["unlearn_seconds"]
        cost_path.write_text(json.dumps(cost, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (root / "run_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return result
    if method != "M1":
        raise ProjectError("INVALID_CONFIG", "STEP 3는 M1/M2/M3를 지원합니다.")
    from .step2 import load_bank
    from data_pipeline.step2_loaders import ImageBatchLoader
    from .history_training import load_checkpoint

    required = ("preparation_dir", "raw_dir", "checkpoint", "bank")
    if not isinstance(inputs, dict) or not all(inputs.get(name) for name in required):
        raise ProjectError("INVALID_CONFIG", "M1 입력 경로가 누락됐습니다.", {"required": list(required)})
    config = {**config, "experiment_id": config.get("experiment_id") or "exp_" + str(uuid.uuid4())}
    started = time.perf_counter()
    root = prepare_output_dir(output_dir)
    if any(root.iterdir()):
        raise ProjectError("CONFLICT", "M1 출력은 새 작업 폴더여야 합니다.")
    loader = ImageBatchLoader(inputs["preparation_dir"], inputs["raw_dir"])
    for name in ("schema_version", "run_mode", "dataset_id", "dataset_version", "seed", "scenario"):
        if loader.metadata.get(name) != config.get(name):
            raise ProjectError("INVALID_CONFIG", "M1 설정과 데이터 준비가 다릅니다.", {"field": name})
    bank = load_bank(inputs["bank"])
    episode = set(loader.eval_sets["forget"])
    if len(bank["entries"]) != 1500 or {e["sample_id"] for e in bank["entries"] if e["role"] == "episode"} != episode:
        raise ProjectError("INVALID_CONFIG", "삭제 요청과 full Memory Bank가 다릅니다.")
    _, _, checkpoint = load_checkpoint(inputs["checkpoint"], "cpu")
    if checkpoint.get("phase") != "original" or checkpoint.get("step") != 200:
        raise ProjectError("INVALID_CONFIG", "M1은 추가 학습 Step 200 Original에서 시작합니다.")
    if checkpoint.get("preparation_sha256") != file_sha256(loader.preparation_dir / "data_preparation.json"):
        raise ProjectError("CONFLICT", "Original과 M1 데이터 준비 자료가 다릅니다.")
    if checkpoint.get("base_model_id") != bank.get("model_id"):
        raise ProjectError("CONFLICT", "Original과 메모리의 Base 모델이 다릅니다.")
    if config.get("history") != checkpoint.get("history"):
        raise ProjectError("INVALID_CONFIG", "M1 Original의 Early/Late 조건이 다릅니다.")
    if checkpoint["feature_pipeline_id"] != bank["feature_pipeline_id"]:
        raise ProjectError("INVALID_CONFIG", "모델과 메모리의 Base 특징 파이프라인이 다릅니다.")
    retained = {**bank, "bank_id": "bank_" + str(uuid.uuid4()), "parent_bank_id": bank["bank_id"],
                "entries": [copy.deepcopy(e) for e in bank["entries"] if e["sample_id"] not in episode]}
    if len(retained["entries"]) != 1000 or any(e["role"] != "base" for e in retained["entries"]):
        raise ProjectError("VALIDATION_FAILED", "M1 메모리 수량이 잘못됐습니다.")
    # 동일 삭제 요청의 모든 방법이 참조할 공통 retain-only 스냅샷을 받을 수 있다.
    if inputs.get("retain_bank"):
        common = load_bank(inputs["retain_bank"])
        if common["entries"] != retained["entries"] or common.get("feature_pipeline_id") != retained["feature_pipeline_id"]:
            raise ProjectError("INVALID_CONFIG", "공통 retain-only 메모리가 삭제 결과와 다릅니다.")
        retained = common
    cp_dir = root / "checkpoints"
    cp_dir.mkdir()
    shutil.copyfile(inputs["checkpoint"], cp_dir / "final.pt")
    if file_sha256(inputs["checkpoint"]) != file_sha256(cp_dir / "final.pt"):
        raise ProjectError("VALIDATION_FAILED", "M1 체크포인트 사본이 다릅니다.")
    (root / "memory_bank").mkdir()
    write_json(root / "memory_bank/full_bank.json", bank)
    write_json(root / "memory_bank/retain_bank.json", retained)
    write_json(root / "config.json", config)
    write_json(root / "method_config.json", {"method": "M1", "history": config.get("history"), "method_params": {"gradient_updates": 0}})
    cost = {"base_train_seconds": None, "unlearn_seconds": time.perf_counter() - started,
            "replay_seconds": None, "gradient_updates": 0, "checkpoint_bytes": (cp_dir / "final.pt").stat().st_size,
            "memory_seconds": time.perf_counter() - started, "evaluation_seconds": None}
    write_json(root / "cost.json", cost)
    write_json(root / "m1_check.json", {"status": "PASS", "removed_ids": sorted(episode), "episode_after": 0,
                                        "base_after": 1000, "cnn_checkpoint_unchanged": True,
                                        "source_checkpoint_sha256": file_sha256(inputs["checkpoint"])})
    result = {"artifacts": [{"kind": kind, "path": name} for kind, name in (
        ("checkpoint", "checkpoints/final.pt"), ("memory_bank", "memory_bank/full_bank.json"),
        ("memory_bank", "memory_bank/retain_bank.json"), ("config", "config.json"),
        ("method_config", "method_config.json"), ("cost", "cost.json"), ("verification", "m1_check.json"))],
        "cost": {"elapsed_seconds": time.perf_counter() - started, "gradient_updates": 0},
        "metadata": {"checkpoint": "checkpoints/final.pt", "bank": "memory_bank/retain_bank.json",
                     "model_id": checkpoint["model_id"], "checkpoint_id": checkpoint["checkpoint_id"],
                     "feature_pipeline_id": checkpoint["feature_pipeline_id"], "method": "M1",
                     "experiment_id": config["experiment_id"], "memory_bank_id": retained["bank_id"]}}
    write_json(root / "run_result.json", result)
    if on_progress:
        on_progress({"stage": "memory_deletion", "current": 500, "total": 500, "unit": "item"})
    return result
