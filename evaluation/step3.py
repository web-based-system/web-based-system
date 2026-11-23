"""기존 Step2와 별도인 A Step3 공개 함수. Flask/DB 객체를 만들지 않는다."""

from pathlib import Path
import time

from contracts.step2 import ProjectError, ensure_new_files, file_sha256, make_result, prepare_output_dir, write_json
from contracts.step3 import validate_step3_config
from .step3_mia import calculate_mia, load_mia_samples, prepare_mia_samples
from .step3_rollback import validate_rollback_predictions


def evaluate(config, inputs, output_dir, on_progress=None):
    """같은 before/after를 정책별로 고정한 서로 다른 Reference와 비교한다.

    기본 정책의 지표는 metrics/, 추가 정책은 references/<policy>/에 둔다.
    M2의 FT Reference와 공통 Original Reference를 같은 Gap 계산에 섞지 않는다.
    요청한 추가 정책의 파일·문맥이 없으면 자동 생략하지 않고 실패한다.
    """
    from .step3_metrics import evaluate as evaluate_one

    started = time.perf_counter()
    config = validate_step3_config(config, operation="evaluate")
    if not isinstance(inputs, dict):
        raise ProjectError("INVALID_CONFIG", "inputs는 파일 경로 객체여야 합니다.")
    policies = config.get("extra_reference_policies", [])
    references = inputs.get("extra_reference_predictions", {})
    contexts = config.get("extra_reference_contexts", {})
    costs = config.get("extra_reference_costs", {})
    for name, value in (("extra_reference_predictions", references), ("extra_reference_contexts", contexts), ("extra_reference_costs", costs)):
        if not isinstance(value, dict):
            raise ProjectError("INVALID_CONFIG", name + "는 정책별 객체여야 합니다.")
    if set(references) != set(policies) or set(contexts) != set(policies) or not set(costs) <= set(policies):
        raise ProjectError("CONFLICT", "요청한 추가 Reference 정책의 파일·문맥이 정확히 대응해야 합니다.")
    required_context = ("experiment_id", "model_id", "checkpoint_id", "phase", "step", "memory_bank_id", "feature_pipeline_id")
    for policy in policies:
        path, context = references[policy], contexts[policy]
        if not isinstance(path, (str, Path)) or not Path(path).is_file():
            raise ProjectError("NOT_FOUND", "추가 Reference 예측 파일이 없습니다.", {"reference_policy": policy})
        if not isinstance(context, dict) or any(key not in context for key in required_context):
            raise ProjectError("INVALID_CONFIG", "추가 Reference 문맥이 불완전합니다.", {"reference_policy": policy})
        if config.get("method") != "M2" and policy == "paired_finetuned":
            raise ProjectError("INVALID_CONFIG", "paired_finetuned 추가 비교는 M2에 적용합니다.")
    if policies:
        ensure_new_files(output_dir, ["reference_comparisons.json"])
    fixed_paths, fixed_hashes = {}, {}
    if policies:
        keys = ("before_predictions", "after_predictions", "mia_samples")
        if any(not isinstance(inputs.get(name), (str, Path)) for name in keys):
            raise ProjectError("INVALID_CONFIG", "공통 전후 예측과 MIA 명단 경로가 필요합니다.")
        fixed_paths = {name: Path(inputs[name]) for name in keys}
        try:
            fixed_hashes = {name: file_sha256(path) for name, path in fixed_paths.items()}
        except OSError as exc:
            raise ProjectError("NOT_FOUND", "공통 전후 예측 또는 MIA 명단을 읽을 수 없습니다.", {"reason": str(exc)}) from exc
    primary_config = dict(config)
    # 중첩 설정은 이미 충돌 검사를 거쳐 평평한 계약으로 확정됐다.
    primary_config.pop("evaluation", None)
    primary_config.pop("extra_reference_policies", None)
    primary_config.pop("extra_reference_contexts", None)
    primary_config.pop("extra_reference_costs", None)
    primary_inputs = dict(inputs)
    primary_inputs.pop("extra_reference_predictions", None)
    primary = evaluate_one(primary_config, primary_inputs, output_dir, on_progress)
    if not policies:
        return primary
    artifacts = list(primary["artifacts"])
    comparisons = [{"reference_policy": primary_config["reference_policy"],
                    "reference_context": primary_config["reference_context"],
                    "metrics": "metrics/metrics.csv", "report": "metrics/evaluation_report.json"}]
    for policy in policies:
        child_config = dict(primary_config, reference_policy=policy,
                            reference_model_id=contexts[policy]["model_id"], reference_context=contexts[policy])
        # 별도 정책의 Reference 생성 비용도 기본 정책의 비용을 물려받지 않는다.
        child_config["reference_cost"] = costs.get(policy, {})
        child_inputs = dict(primary_inputs, reference_predictions=references[policy])
        prefix = "references/" + policy
        child = evaluate_one(child_config, child_inputs, Path(output_dir) / prefix, on_progress)
        artifacts.extend({**artifact, "path": prefix + "/" + artifact["path"]} for artifact in child["artifacts"])
        comparisons.append({"reference_policy": policy, "reference_context": contexts[policy],
                            "metrics": prefix + "/metrics/metrics.csv", "report": prefix + "/metrics/evaluation_report.json"})
    if any(file_sha256(path) != fixed_hashes[name] for name, path in fixed_paths.items()):
        raise ProjectError("CONFLICT", "여러 Reference를 평가하는 동안 공통 예측·MIA 명단이 변경됐습니다.")
    output = prepare_output_dir(output_dir)
    write_json(output / "reference_comparisons.json", {
        "schema_version": config["schema_version"], "run_mode": config["run_mode"],
        "comparison_group_id": config["comparison_group_id"], "comparisons": comparisons,
        "same_before_after_inputs": True, "references_fixed_within_each_policy": True,
        "shared_input_sha256": fixed_hashes,
        "training_provenance_verified": False,
    })
    artifacts.append({"kind": "reference_comparisons", "path": "reference_comparisons.json"})
    return make_result(artifacts, time.perf_counter() - started, metadata={
        "run_mode": config["run_mode"], "reference_policies": [item["reference_policy"] for item in comparisons],
        "scope": "prediction_artifact_evaluation", "training_provenance_verified": False,
    })


def import_backend_experiment(config, inputs, output_dir, on_progress=None):
    """새 팀 API의 실험 NPZ를 명시적인 부분 코호트 자료로 변환한다."""
    from .step3_backend import import_backend_experiment as implementation
    return implementation(config, inputs, output_dir, on_progress)


def evaluate_backend_subset(config, inputs, output_dir, on_progress=None):
    """저장된 Retain1000 부분 결과를 전체9500과 구별해 평가한다."""
    from .step3_backend import evaluate_backend_subset as implementation
    return implementation(config, inputs, output_dir, on_progress)


def export_backend_step3(config, inputs, output_dir, on_progress=None):
    """실제 모델 상태가 있을 때 전체 A 코호트를 고정 Base 특징으로 추론한다."""
    from .step3_backend_export import export_backend_step3 as implementation
    return implementation(config, inputs, output_dir, on_progress)


__all__ = ["evaluate", "prepare_mia_samples", "load_mia_samples", "calculate_mia", "validate_rollback_predictions",
           "import_backend_experiment", "evaluate_backend_subset", "export_backend_step3"]
