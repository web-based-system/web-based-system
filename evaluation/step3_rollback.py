"""M3가 대응 Reference와 같은 예측을 내는지 검사한다. 복원을 실행하지 않는다."""

from pathlib import Path
import time

from contracts.step2 import ProjectError, file_sha256, make_result, prepare_output_dir, ensure_new_files, write_json
from contracts.step3 import load_preparation, validate_step3_config
from .step3_metrics import _contexts, _records, _requested_sets

ATOL = 1e-6
RTOL = 1e-5


def validate_rollback_predictions(config, inputs, output_dir, on_progress=None):
    """전체 ID의 모델/kNN/결합 확률을 고정 허용 오차로 pointwise 대조한다.

    체크포인트의 Optimizer·난수 복원이 실제로 수행됐는지는 예측 파일만으로
    증명하지 않는다. 같은 retain-only bank의 선언 ID도 함께 바인딩한다.
    """
    started = time.perf_counter()
    config = validate_step3_config(config, operation="evaluate")
    if config.get("method") != "M3" or config.get("reference_policy") != "paired_original":
        raise ProjectError("INVALID_CONFIG", "Rollback 비교는 M3와 paired_original Reference를 사용합니다.")
    required = ("preparation_dir", "after_predictions", "reference_predictions")
    if not isinstance(inputs, dict) or any(not isinstance(inputs.get(key), (str, Path)) for key in required):
        raise ProjectError("INVALID_CONFIG", "준비 폴더와 Rollback/Reference 예측 경로가 필요합니다.")
    contexts = _contexts(config)
    if contexts["after"]["memory_bank_id"] != contexts["reference"]["memory_bank_id"]:
        raise ProjectError("CONFLICT", "Rollback과 Reference는 같은 retain-only 메모리 스냅샷을 비교해야 합니다.")
    config = {**config, "eval_sets": _requested_sets(config)}
    prepared = load_preparation(config, inputs["preparation_dir"])
    paths = {name: Path(inputs[name + "_predictions"]) for name in ("after", "reference")}
    hashes = {name: file_sha256(path) for name, path in paths.items()}
    rows = {name: _records(config, prepared, path, name, contexts[name]) for name, path in paths.items()}
    indexed = {name: {row["sample_id"]: row for row in values} for name, values in rows.items()}
    if set(indexed["after"]) != set(indexed["reference"]):
        raise ProjectError("CONFLICT", "Rollback과 Reference 평가 ID가 다릅니다.")
    kinds = config.get("prediction_types", ["model", "knn", "combined"])
    maximum = {kind: 0.0 for kind in kinds}
    for sample_id, after in indexed["after"].items():
        reference = indexed["reference"][sample_id]
        for kind in kinds:
            for class_id, (actual, expected) in enumerate(zip(after[kind + "_probs"], reference[kind + "_probs"])):
                difference = abs(float(actual) - float(expected))
                maximum[kind] = max(maximum[kind], difference)
                if difference > ATOL + RTOL * abs(float(expected)):
                    raise ProjectError("VALIDATION_FAILED", "Rollback 예측이 대응 Reference 허용 오차를 넘었습니다.",
                                       {"sample_id": sample_id, "prediction_type": kind, "class_id": class_id,
                                        "absolute_difference": difference, "atol": ATOL, "rtol": RTOL})
    if any(file_sha256(path) != hashes[name] for name, path in paths.items()):
        raise ProjectError("CONFLICT", "검사 중 Rollback/Reference 예측이 변경됐습니다.")
    if load_preparation(config, inputs["preparation_dir"])["input_hashes"] != prepared["input_hashes"]:
        raise ProjectError("CONFLICT", "검사 중 A 준비 자료가 변경됐습니다.")
    report = {"schema_version": config["schema_version"], "run_mode": config["run_mode"], "status": "pass",
              "scope": "prediction_equivalence_only", "history": config["history"], "method": "M3",
              "contexts": {name: contexts[name] for name in paths}, "eval_sets": config["eval_sets"],
              "prediction_types": kinds, "n_samples": len(indexed["after"]), "max_absolute_difference": maximum,
              "atol": ATOL, "rtol": RTOL, "input_sha256": hashes,
              "checkpoint_state_restoration_verified": False, "training_execution_provenance_verified": False,
              "bank_contents_verified": False, "holdout_accessed": False}
    output = prepare_output_dir(output_dir)
    relative = "validation/rollback_reference_report.json"
    ensure_new_files(output, [relative])
    write_json(output / relative, report)
    if on_progress is not None:
        on_progress({"stage": "validate_rollback_predictions", "current": len(indexed["after"]),
                     "total": len(indexed["after"]), "unit": "sample"})
    return make_result([{"kind": "rollback_prediction_validation", "path": relative}],
                       time.perf_counter() - started, metadata={"run_mode": config["run_mode"], "scope": report["scope"]})
