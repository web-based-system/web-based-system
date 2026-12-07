"""팀 B의 체크포인트를 A의 정식 평가 입력으로 내보내는 읽기 전용 연결 계층.

외부 ``backend/cnn.py``의 SpecCNN 정의와 tensor-only checkpoint를 읽는다.
모델을 학습하거나 API/DB를 실행하지 않는다. A가 정규화한 배치를 그대로
모델에 전달하므로 B의 uint8 전처리를 다시 적용하지 않는다.
"""

import importlib.util
import json
import sys
import time
from collections.abc import Mapping
from pathlib import Path

from contracts.step2 import (
    CLASS_NAMES, ProjectError, SCHEMA_VERSION, emit_progress, ensure_new_files,
    file_sha256, make_result, prepare_output_dir, validate_config, write_json,
)
from data_pipeline.step2_data import read_strict_csv
from data_pipeline.step2_loaders import ImageBatchLoader
from .step2_backend import read_backend_bank
from .step2_metrics import EVAL_SETS, _read_labels, _validate_coverage
from .step2_neighbors import BackendNeighborIndex
from .step2_validation import validate_memory_bank, validate_prediction_records


OUTPUTS = ["bank.json", "predictions.jsonl", "query_features.json", "export_report.json"]


def _fail(message, **details):
    raise ProjectError("INVALID_CONFIG", message, details)


def _load_model(code_path, checkpoint):
    """외부 클래스만 가져오고 checkpoint의 pickle 객체 생성은 허용하지 않는다."""
    try:
        import torch
    except ImportError as error:
        raise ProjectError("DEPENDENCY_MISSING", "체크포인트 추론에는 torch가 필요합니다.") from error
    name = "_a_step2_external_cnn_" + file_sha256(code_path)[:20]
    spec = importlib.util.spec_from_file_location(name, code_path)
    if spec is None or spec.loader is None:
        _fail("cnn.py를 Python 모듈로 불러올 수 없습니다.")
    module = importlib.util.module_from_spec(spec)
    # 외부 클래스의 __module__ 해석을 지원한다. 전역 cnn 이름은 덮어쓰지 않는다.
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        if not callable(getattr(module, "SpecCNN", None)):
            _fail("외부 cnn.py에는 SpecCNN 클래스가 필요합니다.")
        with torch.random.fork_rng(devices=[]):
            model = module.SpecCNN().to("cpu")
        if not isinstance(model, torch.nn.Module):
            _fail("SpecCNN은 torch.nn.Module이어야 합니다.")
        if not callable(getattr(model, "features", None)) or not callable(getattr(model, "classifier", None)):
            _fail("SpecCNN에 features와 classifier가 필요합니다.")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if isinstance(state, Mapping) and "state_dict" in state:
            state = state["state_dict"]
        elif isinstance(state, Mapping) and "model_state_dict" in state:
            state = state["model_state_dict"]
        if not isinstance(state, Mapping) or not state or any(not isinstance(key, str) or not isinstance(value, torch.Tensor) for key, value in state.items()):
            _fail("체크포인트는 tensor-only state_dict여야 합니다.")
        model.load_state_dict(state, strict=True)
        model.eval()
        return torch, model
    except ProjectError:
        raise
    except Exception as error:
        raise ProjectError("VALIDATION_FAILED", "외부 모델 정의와 체크포인트를 읽을 수 없습니다.", {"reason": str(error)}) from error
    finally:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous


def export_backend_predictions(config, inputs, output_dir, on_progress=None):
    """선택한 평가 cohort 전체의 full-precision 예측과 이웃을 새 폴더에 쓴다.

    inputs: preparation_dir, bank(NPZ), checkpoint, raw_dir, backend_dir.
    테스트/worker는 선택적으로 dataset_factory를 주입할 수 있다. CLI는 이
    객체를 받지 않으며 실제 실행은 다운로드 없는 공식 torchvision 로더다.
    외부 cnn.py는 사용자가 선택한 로컬 Python 코드이므로 import 시 실행된다.
    체크포인트는 weights_only=True로만 읽으며 학습 출처를 인증하지 않는다.
    """
    started = time.perf_counter()
    config = validate_config(config, operation="evaluate")
    if not isinstance(inputs, dict):
        _fail("inputs는 객체여야 합니다.")
    required = ("preparation_dir", "bank", "checkpoint", "raw_dir", "backend_dir")
    if any(not isinstance(inputs.get(key), (str, Path)) for key in required):
        _fail("preparation_dir, bank, checkpoint, raw_dir, backend_dir 경로가 필요합니다.")
    if inputs.get("dataset_factory") is not None and not callable(inputs["dataset_factory"]):
        _fail("dataset_factory는 worker에 주입하는 호출 가능한 객체여야 합니다.")
    for key in ("experiment_id", "model_id", "checkpoint_id", "phase"):
        if not isinstance(config.get(key), str) or not config[key].strip():
            _fail("명시적인 예측 컨텍스트가 필요합니다.", field=key)
    if type(config.get("step")) is not int or config["step"] < 0:
        _fail("step은 0 이상 정수여야 합니다.")
    batch_size = config.get("batch_size", 128)
    if type(batch_size) is not int or not 1 <= batch_size <= 1024:
        _fail("batch_size는 1~1024 정수여야 합니다.")
    requested = config.get("eval_sets", list(EVAL_SETS))
    if not isinstance(requested, list) or not requested or any(name not in EVAL_SETS for name in requested) or len(requested) != len(set(requested)):
        _fail("eval_sets는 중복 없는 forget/retain/validation/public_test 목록이어야 합니다.")
    ensure_new_files(output_dir, OUTPUTS)
    prepared = Path(inputs["preparation_dir"]).resolve()
    checkpoint = Path(inputs["checkpoint"]).resolve()
    code_path = Path(inputs["backend_dir"]).resolve() / "cnn.py"
    if not code_path.is_file() or not checkpoint.is_file():
        _fail("외부 backend/cnn.py와 checkpoint 파일이 필요합니다.")
    input_paths = {"bank": Path(inputs["bank"]), "checkpoint": checkpoint, "external_cnn_code": code_path,
                   "data_preparation": prepared / "data_preparation.json",
                   **{"preparation/" + name: prepared / name for name in ("sample_id_map.csv", "memory_selection.csv", "deletion_manifest.csv", "evaluation_labels.csv", "eval_sets.json")}}
    try:
        input_hashes = {name: file_sha256(path) for name, path in input_paths.items()}
    except OSError as error:
        raise ProjectError("INVALID_CONFIG", "필수 입력 파일을 읽을 수 없습니다.", {"reason": str(error)}) from error
    checkpoint_hash = input_hashes["checkpoint"]
    code_hash = input_hashes["external_cnn_code"]
    state = config.get("memory_state", "full")
    bank = read_backend_bank(config, prepared, inputs["bank"], checkpoint_path=checkpoint, retained_only=state == "retain_only")
    loader = ImageBatchLoader(prepared, inputs["raw_dir"], inputs.get("dataset_factory"))
    selection = read_strict_csv(prepared / "memory_selection.csv", ["sample_id", "class_id", "role"])
    bank_report = validate_memory_bank(bank, selection, config=config, retained_only=state == "retain_only")
    expected = []
    for name in requested:
        ids = loader.eval_sets.get(name)
        if not isinstance(ids, list) or not ids:
            _fail("선택한 평가 집합이 없거나 비어 있습니다.", eval_set=name)
        expected.extend(ids)
    torch, model = _load_model(code_path, checkpoint)
    neighbors_index = BackendNeighborIndex(bank)
    original_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    rows, features_by_id = [], {}
    with torch.inference_mode():
        for name in requested:
            ids = loader.eval_sets[name]
            for start in range(0, len(ids), batch_size):
                batch = loader.load(ids[start:start + batch_size])
                # inputs는 이미 float32 NCHW, [-1,1]이다. cnn.to_tensor를 재호출하지 않는다.
                features = model.features(batch["inputs"].to("cpu"))
                probabilities = torch.softmax(model.classifier(features), dim=1)
                if tuple(features.shape) != (len(batch["sample_ids"]), 128) or tuple(probabilities.shape) != (len(batch["sample_ids"]), 10):
                    _fail("모델 특징/확률의 크기가 계약과 다릅니다.")
                if not torch.isfinite(features).all().item() or not torch.isfinite(probabilities).all().item():
                    _fail("모델 출력에 NaN/Infinity가 있습니다.")
                for sample_id, feature, model_probs in zip(batch["sample_ids"], features.cpu().tolist(), probabilities.cpu().tolist()):
                    neighbor_ids, distances, knn_probs = neighbors_index.query(feature, sample_id)
                    features_by_id[sample_id] = feature
                    rows.append({
                        "schema_version": SCHEMA_VERSION, "run_mode": config["run_mode"],
                        "experiment_id": config["experiment_id"], "model_id": config["model_id"],
                        "checkpoint_id": config["checkpoint_id"], "phase": config["phase"], "step": config["step"],
                        "sample_id": sample_id, "eval_set": name, "modality": "image",
                        "class_names": list(CLASS_NAMES[config["dataset_id"]]),
                        "memory_bank_id": bank["bank_id"], "feature_pipeline_id": bank["feature_pipeline_id"],
                        "model_probs": model_probs, "knn_probs": knn_probs,
                        "combined_probs": [0.8 * left + 0.2 * right for left, right in zip(model_probs, knn_probs)],
                        "neighbor_ids": neighbor_ids, "neighbor_distances": distances,
                    })
                emit_progress(on_progress, "export_backend_predictions", len(rows), len(expected))
    current_state = model.state_dict()
    if any(not torch.equal(value, current_state[name].detach().cpu()) for name, value in original_state.items()):
        raise ProjectError("CONFLICT", "추론 중 모델 state_dict가 변경됐습니다.")
    if any(file_sha256(path) != input_hashes[name] for name, path in input_paths.items()):
        raise ProjectError("CONFLICT", "추론 중 입력 파일이 변경됐습니다.")
    labels = _read_labels(prepared / "evaluation_labels.csv", 10)
    _validate_coverage(rows, labels, loader.eval_sets, config)
    context = {key: config[key] for key in ("experiment_id", "model_id", "checkpoint_id", "phase", "step")}
    validation = validate_prediction_records(rows, bank, expected_context=context, expected_sample_ids=expected, query_features=features_by_id)
    output = prepare_output_dir(output_dir)
    ensure_new_files(output, OUTPUTS)
    write_json(output / "bank.json", bank)
    with (output / "predictions.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    write_json(output / "query_features.json", {"feature_pipeline_id": bank["feature_pipeline_id"], "features": features_by_id})
    report = {
        "schema_version": SCHEMA_VERSION, "run_mode": config["run_mode"], "context": context,
        "eval_sets": requested, "omitted_eval_sets": [name for name in EVAL_SETS if name not in requested],
        "coverage": {name: len(loader.eval_sets[name]) for name in requested}, "prediction_rows": len(rows),
        "memory_state": state, "memory_validation": bank_report, "prediction_validation": validation,
        "neighbor_policy": bank.get("neighbor_policy"), "nearest_neighbors_recomputed": True,
        "checkpoint_state_unchanged": True, "gradient_updates": 0, "device": "cpu",
        "holdout_accessed": False, "preprocessing": "A ImageBatchLoader normalization exactly once",
        "input_sha256": input_hashes,
        "source_model_metadata": "experiment/model/checkpoint IDs are caller declarations; checkpoint tensor shape is validated against supplied external SpecCNN",
        "training_provenance_verified": False, "bank_feature_training_provenance_verified": False,
        "scope": "untrained-or-trained checkpoint inference and artifact contract; no claim about training quality or ownership",
        "output_sha256": {name: file_sha256(output / name) for name in OUTPUTS if name != "export_report.json"},
    }
    write_json(output / "export_report.json", report)
    return make_result([{"kind": "memory_bank" if name == "bank.json" else "predictions" if name == "predictions.jsonl" else "query_features" if name == "query_features.json" else "export_report", "path": name} for name in OUTPUTS], time.perf_counter() - started,
                       metadata={"run_mode": config["run_mode"], "eval_sets": requested, "prediction_rows": len(rows), "nearest_neighbors_recomputed": True, "training_provenance_verified": False})
