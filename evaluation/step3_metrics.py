"""A Step3: 고정 Reference와 전후 예측을 ID로 결합해 비교한다.

학습·검색·메모리 삭제를 실행하지 않는다. 저장 확률만으로 계산할 수 있는
Accuracy/CE/Gap/MIA를 검증하고, 이웃·학습 출처 검증과 명확히 구분한다.
Step2의 16열 지표 계약은 유지하며 전·후·Reference는 별도 파일에 기록한다.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

from contracts.step2 import (
    CLASS_NAMES, PROBABILITY_ATOL, ProjectError, SCHEMA_VERSION, emit_progress, ensure_new_files,
    file_sha256, make_result, prepare_output_dir, write_csv, write_json,
)
from contracts.step3 import load_preparation, validate_step3_config
from .step2_metrics import (
    EVAL_SETS, LOSS_EPSILON, METRIC_FIELDS, PREDICTION_TYPES,
    _validate_coverage, calculate_metric_rows, read_prediction_file,
)
from .step2_validation import _close, _vector


CONTEXT_FIELDS = (
    "experiment_id", "model_id", "checkpoint_id", "phase", "step",
    "memory_bank_id", "feature_pipeline_id",
)
ROLES = ("before", "after", "reference")
DEFAULT_EVAL_SETS = ("forget", "retain", "public_test")
COST_FIELDS = (
    "base_train_seconds", "unlearn_seconds", "replay_seconds", "gradient_updates",
    "checkpoint_bytes", "memory_seconds", "evaluation_seconds",
)
SCORE_FIELDS = (
    "schema_version", "run_mode", "artifact_role", "experiment_id", "model_id",
    "checkpoint_id", "reference_policy", "prediction_type", "sample_id", "eval_set",
    "member", "label", "loss", "score",
)
ROC_FIELDS = (
    "schema_version", "run_mode", "artifact_role", "experiment_id", "model_id",
    "checkpoint_id", "reference_policy", "prediction_type", "threshold", "fpr", "tpr",
)
COMPARISON_FIELDS = (
    "schema_version", "run_mode", "comparison_group_id", "reference_policy",
    "history", "method", "model_variant", "eval_set", "prediction_type", "sample_id", "label",
    "before_experiment_id", "before_model_id", "before_checkpoint_id", "before_memory_bank_id",
    "after_experiment_id", "after_model_id", "after_checkpoint_id", "after_memory_bank_id",
    "reference_experiment_id", "reference_model_id", "reference_checkpoint_id", "reference_memory_bank_id",
    "before_predicted_label", "after_predicted_label", "reference_predicted_label",
    "before_true_probability", "after_true_probability", "reference_true_probability",
    "before_loss", "after_loss", "reference_loss", "before_gap", "after_gap", "gap_reduction", "gap_increase",
)
OUTPUTS = (
    "metrics/metrics.csv", "metrics/before_metrics.csv", "metrics/reference_metrics.csv",
    "metrics/per_sample_comparison.csv", "metrics/evaluation_report.json",
    *(f"mia/{role}_{name}.csv" for role in ROLES for name in ("scores", "roc")),
)


def _fail(message, *, code="INVALID_CONFIG", **details):
    raise ProjectError(code, message, details)


def _sha(path):
    try:
        return file_sha256(path)
    except OSError as error:
        _fail("평가 입력 파일을 읽을 수 없습니다.", code="NOT_FOUND", path=str(path), reason=str(error))


def _contexts(config):
    """서로 다른 자원 ID를 추측하지 않고 호출자가 지정한 세 문맥에 바인딩한다."""
    for field, choices in (("history", ("early", "late")), ("method", ("M1", "M2", "M3", "M4")),
                           ("model_variant", ("B0", "B1", "B2", "B3")),
                           ("reference_policy", ("paired_original", "paired_finetuned"))):
        if config.get(field) not in choices:
            _fail("Step3 비교의 명시적 실험 설정이 필요합니다.", field=field, allowed=list(choices))
    if not isinstance(config.get("comparison_group_id"), str) or not config["comparison_group_id"].strip():
        _fail("comparison_group_id는 비어 있지 않은 문자열이어야 합니다.")
    result = {}
    for role in ROLES:
        context = config.get(role + "_context")
        if not isinstance(context, dict) or not set(CONTEXT_FIELDS).issubset(context):
            _fail("전후·Reference의 명시적 context가 필요합니다.", field=role + "_context", required=list(CONTEXT_FIELDS))
        for name in CONTEXT_FIELDS:
            value = context[name]
            if name == "step":
                if type(value) is not int or value < 0:
                    _fail("context.step은 0 이상 정수여야 합니다.", role=role)
            elif not isinstance(value, str) or not value.strip():
                _fail("context 식별자는 비어 있지 않은 문자열이어야 합니다.", role=role, field=name)
        result[role] = dict(context)
    for role, key in (("before", "original_model_id"), ("after", "model_id"), ("reference", "reference_model_id")):
        if not isinstance(config.get(key), str) or not config[key].strip() or config[key] != result[role]["model_id"]:
            _fail("모델 ID와 명시적 context가 다릅니다.", code="CONFLICT", role=role, field=key)
    if len({context["feature_pipeline_id"] for context in result.values()}) != 1:
        _fail("전후·Reference의 고정 특징 파이프라인이 다릅니다.", code="CONFLICT")
    if config.get("feature_pipeline_id") is not None and config["feature_pipeline_id"] != result["reference"]["feature_pipeline_id"]:
        _fail("설정의 고정 특징 파이프라인과 예측 context가 다릅니다.", code="CONFLICT")
    if config.get("experiment_id") is not None and config["experiment_id"] != result["after"]["experiment_id"]:
        _fail("주 실험 ID와 삭제 후 context가 다릅니다.", code="CONFLICT")
    if config.get("reference_history", config["history"]) != config["history"]:
        _fail("Early/Late와 대응 Reference 이력이 다릅니다.", code="CONFLICT")
    if config["reference_policy"] == "paired_finetuned" and config["method"] != "M2":
        _fail("paired_finetuned는 M2의 대응 FT Reference 정책입니다.")
    return result


def _requested_sets(config):
    requested = config.get("eval_sets", list(DEFAULT_EVAL_SETS))
    if (not isinstance(requested, list) or not requested
            or any(not isinstance(name, str) or name not in EVAL_SETS for name in requested)
            or len(requested) != len(set(requested))):
        _fail("eval_sets는 중복 없는 Step3 비-Holdout 평가 집합이어야 합니다.")
    if config["run_mode"] == "research" and not set(DEFAULT_EVAL_SETS).issubset(requested):
        _fail("정식 Step3는 Forget/Retain/Public Test를 모두 평가해야 합니다.")
    if not {"forget", "public_test"}.issubset(requested):
        _fail("Step3 MIA에는 Forget과 Public Test 예측이 필요합니다.")
    return requested


def _records(config, prepared, path, role, context):
    """Gap/MIA에 필요한 확률을 검사한다. 이웃 검증 성공으로 승격하지 않는다."""
    records = read_prediction_file(path)
    expected_method = ("M0" if role == "before" else config["method"] if role == "after"
                       else "M2" if config["reference_policy"] == "paired_finetuned" else "M0")
    optional_metadata = {
        "history": config["history"], "method": expected_method,
        "model_variant": config["model_variant"],
        "dataset_id": config["dataset_id"], "dataset_version": config["dataset_version"],
        "seed": config["seed"], "scenario": config["scenario"],
        "source_profile": config.get("source_profile", "pipeline_v1"),
        "memory_selection_policy": config.get("memory_selection_policy", "a_python_v1"),
    }
    # Reference 정책은 평가의 차원이다. 같은 Original/삭제 결과 파일을 서로
    # 다른 Reference로 비교해도 그 모델의 문맥은 바뀌지 않는다. 반면 실제
    # Reference 입력의 정책 태그는 선택한 참조 결과와 일치해야 한다.
    if role == "reference":
        optional_metadata["reference_policy"] = config["reference_policy"]
    seen = set()
    for row in records:
        if (row.get("schema_version") != SCHEMA_VERSION or row.get("run_mode") != config["run_mode"]
                or row.get("modality") != "image" or row.get("class_names") != CLASS_NAMES[config["dataset_id"]]):
            _fail("예측의 schema/mode/modality/클래스 순서가 다릅니다.", code="CONFLICT", role=role)
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
            _fail("예측 sample_id가 비었거나 중복됐습니다.", role=role)
        seen.add(sample_id)
        for field in CONTEXT_FIELDS:
            value = row.get(field)
            if field == "step" and type(value) is not int:
                _fail("예측 step은 정수여야 합니다.", role=role)
            if value != context[field]:
                _fail("예측과 지정한 context가 다릅니다.", code="CONFLICT", role=role, field=field)
        # 호출자가 선택한 추가 문맥도 정확히 바인딩한다. 예: architecture_hash.
        for field, value in context.items():
            if row.get(field) != value:
                _fail("예측의 추가 context가 다릅니다.", code="CONFLICT", role=role, field=field)
        for field, expected in optional_metadata.items():
            if field in row and (row[field] != expected or type(row[field]) is not type(expected)):
                _fail("예측의 선택적 실험 metadata가 다릅니다.", code="CONFLICT", role=role, field=field)
        model = _vector(row.get("model_probs"), "model_probs", probability=True)
        knn = _vector(row.get("knn_probs"), "knn_probs", probability=True)
        combined = _vector(row.get("combined_probs"), "combined_probs", probability=True)
        if not _close(combined, [0.8 * a + 0.2 * b for a, b in zip(model, knn)]):
            _fail("결합 확률이 0.8 model + 0.2 knn과 다릅니다.", role=role, sample_id=sample_id)
        if "cnn_probs" in row and not _close(model, _vector(row["cnn_probs"], "cnn_probs", probability=True)):
            _fail("호환용 cnn_probs와 model_probs가 다릅니다.", role=role, sample_id=sample_id)
    _validate_coverage(records, prepared["labels"], prepared["sets"], config)
    return records


def _loss(vector, label):
    return -math.log(max(float(vector[label]), LOSS_EPSILON))


def _gap(left, right):
    value = 0.5 * math.fsum(abs(float(a) - float(b)) for a, b in zip(left, right))
    # 입력 합은 1e-6 오차까지 허용한다. 서로 겹치지 않는 확률의 합이
    # 미세하게 1을 넘을 때 지표만 경계로 제한하고 원본 배열은 바꾸지 않는다.
    if value > 1.0 + PROBABILITY_ATOL:
        _fail("Prediction Gap이 확률 허용 오차를 넘어서 1을 초과합니다.", code="VALIDATION_FAILED", gap=value)
    return min(1.0, value)


def _metric_prefix(config, context):
    return {
        "schema_version": SCHEMA_VERSION, "run_mode": config["run_mode"],
        "experiment_id": context["experiment_id"], "comparison_group_id": config["comparison_group_id"],
        "model_id": context["model_id"], "reference_model_id": config["reference_model_id"],
        "reference_policy": config["reference_policy"],
    }


def _basic_metrics(config, rows, labels, context):
    # Step2는 전역 config.model_id와 단일 예측 문맥을 바인딩한다. 세 모델을
    # 계산할 때는 해당 역할의 ID를 명시적으로 적용하며 원본 config는 바꾸지 않는다.
    current = {**config, **{key: context[key] for key in CONTEXT_FIELDS}}
    return [row for row in calculate_metric_rows(rows, labels, current)
            if row["metric_name"] not in ("prediction_gap", "gap_reduction", "mia_auc")
            and row["prediction_type"] in config["prediction_types"]]


def _comparisons(config, prepared, records, contexts):
    indexed = {role: {(row["eval_set"], row["sample_id"]): row for row in rows} for role, rows in records.items()}
    keys = set(indexed["before"])
    if any(set(value) != keys for value in indexed.values()):
        _fail("전후·Reference의 평가 ID 집합이 다릅니다.", code="CONFLICT")
    comparison, grouped = [], {}
    order = {name: i for i, name in enumerate(EVAL_SETS)}
    for eval_set, sample_id in sorted(keys, key=lambda key: (order[key[0]], key[1])):
        label = prepared["labels"][(eval_set, sample_id)]
        rows = {role: indexed[role][(eval_set, sample_id)] for role in ROLES}
        for kind in config["prediction_types"]:
            vectors = {role: rows[role][kind + "_probs"] for role in ROLES}
            before_gap = _gap(vectors["before"], vectors["reference"])
            after_gap = _gap(vectors["after"], vectors["reference"])
            reduction = before_gap - after_gap
            grouped.setdefault((eval_set, kind), []).append((before_gap, after_gap, reduction))
            row = {
                "schema_version": SCHEMA_VERSION, "run_mode": config["run_mode"],
                "comparison_group_id": config["comparison_group_id"], "reference_policy": config["reference_policy"],
                "history": config["history"], "method": config["method"], "model_variant": config["model_variant"],
                "eval_set": eval_set, "prediction_type": kind, "sample_id": sample_id, "label": label,
                "before_gap": before_gap, "after_gap": after_gap,
                "gap_reduction": reduction, "gap_increase": -reduction,
            }
            for role in ROLES:
                row.update({role + "_" + name: contexts[role][name] for name in ("experiment_id", "model_id", "checkpoint_id", "memory_bank_id")})
                row[role + "_predicted_label"] = max(range(10), key=vectors[role].__getitem__)
                row[role + "_true_probability"] = float(vectors[role][label])
                row[role + "_loss"] = _loss(vectors[role], label)
            comparison.append(row)
    before_metrics, after_metrics = [], []
    for (eval_set, kind), values in grouped.items():
        prefix = {"eval_set": eval_set, "prediction_type": kind, "class_id": None,
                  "n_samples": len(values), "unit": "ratio", "status": "ready"}
        for role, index, target in (("before", 0, before_metrics), ("after", 1, after_metrics)):
            target.append({**_metric_prefix(config, contexts[role]), **prefix, "metric_name": "prediction_gap",
                           "value": math.fsum(value[index] for value in values) / len(values)})
        after_metrics.append({**_metric_prefix(config, contexts["after"]), **prefix, "metric_name": "gap_reduction",
                              "value": math.fsum(value[2] for value in values) / len(values)})
    return comparison, before_metrics, after_metrics


def _cost(value, name):
    if value is None:
        value = {}
    if not isinstance(value, dict) or set(value) - set(COST_FIELDS):
        _fail("비용은 정의된 비용 키만 포함하는 객체여야 합니다.", field=name)
    result = {}
    for key in COST_FIELDS:
        number = value.get(key)
        if number is not None:
            try:
                finite = math.isfinite(number)
            except (TypeError, ValueError, OverflowError):
                finite = False
            if (isinstance(number, bool) or not isinstance(number, (int, float))
                    or not finite or number < 0):
                _fail("비용은 null 또는 0 이상 유한한 값이어야 합니다.", field=name + "." + key)
            if key in ("gradient_updates", "checkpoint_bytes") and type(number) is not int:
                _fail("업데이트 횟수와 byte 수는 정수여야 합니다.", field=name + "." + key)
        result[key] = number
    return result


def evaluate(config, inputs, output_dir, on_progress=None):
    """고정된 Reference 한 파일로 전후 전체 코호트를 비교하고 MIA를 평가한다.

    이 함수는 단일 Reference 정책을 계산하는 내부 진입점이다. 여러 정책은
    evaluation.step3.evaluate를 사용해 분리된 파일로 평가한다.
    inputs는 preparation_dir, before_predictions, after_predictions,
    reference_predictions, mia_samples 경로다. 실제 모델/체크포인트나 bank를
    실행·수정하지 않으며, 호출자가 선언한 context를 DB 등록 인증으로 간주하지 않는다.
    """
    started = time.perf_counter()
    config = validate_step3_config(config, operation="evaluate")
    paths_needed = ("preparation_dir", "before_predictions", "after_predictions", "reference_predictions", "mia_samples")
    if not isinstance(inputs, dict) or any(not isinstance(inputs.get(name), (str, Path)) for name in paths_needed):
        _fail("Step3 평가에는 준비 폴더, 전후·Reference 예측, 고정 MIA 표본 경로가 필요합니다.")
    contexts = _contexts(config)
    requested = _requested_sets(config)
    prediction_types = config.get("prediction_types", list(PREDICTION_TYPES))
    if (not isinstance(prediction_types, list) or not prediction_types
            or any(not isinstance(kind, str) or kind not in PREDICTION_TYPES for kind in prediction_types)
            or len(prediction_types) != len(set(prediction_types))):
        _fail("prediction_types는 중복 없는 model/knn/combined 목록이어야 합니다.")
    config = {**config, "eval_sets": requested, "prediction_types": prediction_types}
    mia_types = config.get("mia_prediction_types", ["model"])
    if (not isinstance(mia_types, list) or not mia_types
            or any(not isinstance(kind, str) or kind not in PREDICTION_TYPES for kind in mia_types)
            or len(mia_types) != len(set(mia_types))):
        _fail("mia_prediction_types는 중복 없는 model/knn/combined 목록이어야 합니다.")
    cost, reference_cost = _cost(config.get("cost"), "cost"), _cost(config.get("reference_cost"), "reference_cost")
    ensure_new_files(output_dir, OUTPUTS)
    prepared = load_preparation(config, inputs["preparation_dir"])
    paths = {role + "_predictions": Path(inputs[role + "_predictions"]) for role in ROLES}
    paths.update({"mia_samples": Path(inputs["mia_samples"]), "preparation_metadata": Path(inputs["preparation_dir"]) / "data_preparation.json"})
    input_hashes = {name: _sha(path) for name, path in paths.items()}
    records = {role: _records(config, prepared, paths[role + "_predictions"], role, contexts[role]) for role in ROLES}
    emit_progress(on_progress, "validate_step3_predictions", 1, 3, "stage")
    # 표본 명단은 예측 확률과 독립적으로 먼저 생성한 고정 파일을 읽는다.
    from .step3_mia import calculate_mia, load_mia_samples
    manifest = load_mia_samples(config, inputs["preparation_dir"], inputs["mia_samples"])
    comparison, gap_before, gap_after = _comparisons(config, prepared, records, contexts)
    metrics, mia, role_seconds = {}, {}, {}
    for role in ROLES:
        role_started = time.perf_counter()
        metrics[role] = _basic_metrics(config, records[role], prepared["labels"], contexts[role])
        mia[role] = calculate_mia(records[role], manifest, prediction_types=tuple(mia_types))
        for result in mia[role]["metrics"]:
            metrics[role].append({**_metric_prefix(config, contexts[role]), "eval_set": "forget_vs_public_test",
                "prediction_type": result["prediction_type"], "metric_name": "mia_auc", "class_id": None,
                "value": result["auc"], "n_samples": result["n_samples"], "unit": "ratio", "status": "ready"})
        role_seconds[role] = time.perf_counter() - role_started
    metrics["before"].extend(gap_before)
    metrics["after"].extend(gap_after)
    emit_progress(on_progress, "calculate_step3_metrics", 2, 3, "stage")
    for name, path in paths.items():
        if _sha(path) != input_hashes[name]:
            _fail("평가 중 입력 파일이 변경됐습니다.", code="CONFLICT", field=name)
    # 필수 준비 artifact도 다시 확인해 읽는 동안 CSV가 바뀌는 경우를 차단한다.
    reloaded = load_preparation(config, inputs["preparation_dir"])
    if reloaded["input_hashes"] != prepared["input_hashes"]:
        _fail("평가 중 준비 자료가 변경됐습니다.", code="CONFLICT")
    output = prepare_output_dir(output_dir)
    ensure_new_files(output, OUTPUTS)
    write_csv(output / "metrics/metrics.csv", metrics["after"], METRIC_FIELDS)
    write_csv(output / "metrics/before_metrics.csv", metrics["before"], METRIC_FIELDS)
    write_csv(output / "metrics/reference_metrics.csv", metrics["reference"], METRIC_FIELDS)
    write_csv(output / "metrics/per_sample_comparison.csv", comparison, COMPARISON_FIELDS)
    for role in ROLES:
        prefix = {"schema_version": SCHEMA_VERSION, "run_mode": config["run_mode"], "artifact_role": role,
                  "reference_policy": config["reference_policy"],
                  **{key: contexts[role][key] for key in ("experiment_id", "model_id", "checkpoint_id")}}
        write_csv(output / f"mia/{role}_scores.csv", [{**prefix, **row} for row in mia[role]["scores"]], SCORE_FIELDS)
        write_csv(output / f"mia/{role}_roc.csv", [{**prefix, **row} for row in mia[role]["roc"]], ROC_FIELDS)
    elapsed = time.perf_counter() - started
    cost["evaluation_seconds"] = elapsed
    report = {
        "schema_version": SCHEMA_VERSION, "run_mode": config["run_mode"],
        "scope": "saved_prediction_comparison", "history": config["history"], "method": config["method"],
        "model_variant": config["model_variant"], "comparison_group_id": config["comparison_group_id"],
        "reference_policy": config["reference_policy"], "contexts": contexts,
        "fixed_reference": {**contexts["reference"], "prediction_sha256": input_hashes["reference_predictions"]},
        "feature_pipeline_id": contexts["reference"]["feature_pipeline_id"],
        "dataset_id": config["dataset_id"], "dataset_version": config["dataset_version"],
        "seed": config["seed"], "scenario": config["scenario"], "eval_sets": requested,
        "prediction_types": prediction_types,
        "source_profile": config.get("source_profile", "pipeline_v1"),
        "memory_selection_policy": config.get("memory_selection_policy", "a_python_v1"),
        "coverage": {name: len(prepared["sets"][name]) for name in requested},
        "prediction_rows": {role: len(rows) for role, rows in records.items()},
        "metric_rows": {role: len(rows) for role, rows in metrics.items()},
        "gap_formula": "0.5 * sum(abs(P_model - P_reference))", "reduction_formula": "Gap_before - Gap_after",
        "gap_boundary_policy": "clip_metric_only_within_probability_atol_1e-6",
        "reference_comparison_invariants": "one immutable reference prediction file, checkpoint context, and bank context for both gaps",
        "loss": {"log_base": "e", "probability_floor": LOSS_EPSILON},
        "mia": {"prediction_types": mia_types, "score": "-cross_entropy", "member_label": 1,
                "nonmember_label": 0, "sample_manifest_sha256": input_hashes["mia_samples"]},
        "input_sha256": input_hashes, "preparation_input_sha256": prepared["input_hashes"],
        "probabilities_valid": True, "combination_valid": True, "coverage_valid": True,
        "holdout_accessed": False, "neighbor_votes_verified": False, "self_exclusion_verified": False,
        "nearest_neighbors_recomputed": False, "training_provenance_verified": False,
        "declared_context_provenance_verified": False, "checkpoint_or_bank_contents_verified": False,
        "cost": cost, "reference_cost": reference_cost,
        "calculation_seconds_by_artifact_role": role_seconds,
        "cost_provenance": "caller-reported model/reference costs; evaluation_seconds is this A worker's measured total; worker gradient updates=0",
        "sample_sort_fields": {"loss_desc": "after_loss descending", "gap_increase_desc": "gap_increase descending"},
        "formal_step3_completion": "not asserted: actual training, exposure logs, checkpoint restoration and UI require separate evidence",
    }
    write_json(output / "metrics/evaluation_report.json", report)
    emit_progress(on_progress, "evaluate_step3_complete", 3, 3, "stage")
    return make_result([{"kind": "evaluation_report" if name.endswith(".json") else "sample_comparison" if "per_sample" in name else "mia" if name.startswith("mia/") else "metrics", "path": name} for name in OUTPUTS],
                       time.perf_counter() - started, metadata={"run_mode": config["run_mode"], "scope": report["scope"],
                       "eval_sets": requested, "comparison_group_id": config["comparison_group_id"],
                       "reference_policy": config["reference_policy"], "nearest_neighbors_recomputed": False})
