"""STEP 3 확률 원자료의 Accuracy·CE·고정 Reference Gap·Loss MIA 평가."""

from collections import Counter
import math
from pathlib import Path
import random
import time

import numpy as np

from contracts.step2 import (
    ProjectError, emit_progress, ensure_new_files, file_sha256, make_result,
    prepare_output_dir, sha256_json, validate_config, verify_artifact_hashes,
    write_csv, write_json,
)
from .step2_metrics import (
    EVAL_SETS, LOSS_EPSILON, METRIC_FIELDS, _context, _load_json, _read_csv,
    _read_labels, _validate_coverage, calculate_metric_rows, read_prediction_file,
)
from .step2_validation import validate_memory_bank, validate_prediction_records


POLICIES = ("paired_original", "paired_finetuned")
MIA_FIELDS = ("schema_version", "run_mode", "experiment_id", "prediction_experiment_id", "model_id", "checkpoint_id",
              "sample_id", "eval_set", "label", "membership", "seed", "cross_entropy", "score")
BASE_FIELDS = ("class_names", "feature_pipeline_id", "base_model_id", "base_checkpoint_sha256")


def _require(condition, message, **details):
    if not condition:
        raise ProjectError("CONFLICT", message, details)


def _indexed(records):
    indexed = {(row["eval_set"], row["sample_id"]): row for row in records}
    _require(len(indexed) == len(records), "평가 집합·샘플 ID가 중복됐습니다.")
    return indexed


def _probability(value):
    vector = np.asarray(value, dtype=np.float64)
    _require(vector.shape == (10,) and np.isfinite(vector).all()
             and (vector >= 0).all() and (vector <= 1).all()
             and abs(float(vector.sum()) - 1) <= 1e-6,
             "확률 배열의 길이·유한값·범위·합이 잘못됐습니다.")
    return vector


def _same_base(left, right):
    _require(bool(left) and bool(right), "비교할 예측이 비어 있습니다.")
    for field in BASE_FIELDS:
        _require(field in left[0] and field in right[0]
                 and all(row.get(field) == left[0][field] for row in left)
                 and all(row.get(field) == left[0][field] for row in right),
                 "비교 예측의 Base·특징 추출기·클래스 순서가 다릅니다.", field=field)
    if left[0].get("history") is not None and right[0].get("history") is not None:
        _require(left[0]["history"] == right[0]["history"], "Early/Late의 대응 Reference가 다릅니다.")


def calculate_gaps(records, reference_records, before_records=None):
    """한 Reference 배열을 고정하여 cohort별 Gap과 before-after 감소량을 계산한다."""
    _same_base(records, reference_records)
    current, reference = _indexed(records), _indexed(reference_records)
    _require(all(key[0] in EVAL_SETS for key in current), "지원하지 않는 Gap 평가 집합입니다.")
    _require(set(current) == set(reference), "현재 모델과 Reference의 평가 ID가 다릅니다.")
    before = None
    if before_records is not None:
        _same_base(records, before_records)
        before = _indexed(before_records)
        _require(set(current) == set(before), "삭제 전후 평가 ID가 다릅니다.")
    gaps, reductions = {}, {}
    for name in EVAL_SETS:
        keys = sorted(key for key in current if key[0] == name)
        if not keys:
            continue
        for kind in ("model", "knn", "combined"):
            gap_values, reductions_values = [], []
            field = kind + "_probs"
            for key in keys:
                target = _probability(reference[key][field])
                current_gap = float(np.abs(_probability(current[key][field]) - target).sum() * 0.5)
                gap_values.append(current_gap)
                if before is not None:
                    before_gap = float(np.abs(_probability(before[key][field]) - target).sum() * 0.5)
                    reductions_values.append(before_gap - current_gap)
            gaps[(name, kind)] = math.fsum(gap_values) / len(keys)
            if before is not None:
                reductions[(name, kind)] = math.fsum(reductions_values) / len(keys)
    return gaps, reductions


def select_mia_samples(labels, config):
    """점수를 보지 않고 명단·정답·고정 시드만으로 Member/Non-member를 선정한다."""
    rng = random.Random(config["seed"])
    members = {sid: label for (group, sid), label in labels.items() if group == "forget"}
    nonmembers = {sid: label for (group, sid), label in labels.items() if group == "public_test"}
    scenario = config["scenario"]
    expected = {label: 50 for label in range(10)} if scenario == "S1" else {3: 500}
    _require(Counter(members.values()) == Counter(expected), "MIA Episode의 클래스 분포가 시나리오와 다릅니다.")
    counts = {label: 50 for label in range(10)} if scenario == "S1" else {3: 200}
    selected = []
    for membership, group, candidates in ((1, "forget", members), (0, "public_test", nonmembers)):
        for label, count in counts.items():
            pool = sorted(sid for sid, class_id in candidates.items() if class_id == label)
            _require(len(pool) >= count, "MIA의 클래스 대응 표본이 부족합니다.",
                     eval_set=group, class_id=label, required=count, actual=len(pool))
            ids = pool if len(pool) == count else sorted(rng.sample(pool, count))
            selected.extend({"sample_id": sid, "eval_set": group, "label": label,
                             "membership": membership, "seed": config["seed"]} for sid in ids)
    return selected


def calculate_mia(records, labels, config):
    """model 확률의 -CE를 고정 점수로 사용한다. AUC를 보고 점수 부호를 바꾸지 않는다."""
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError as error:
        raise ProjectError("DEPENDENCY_MISSING", "MIA ROC-AUC 계산에는 scikit-learn이 필요합니다.") from error
    indexed = _indexed(records)
    selection = select_mia_samples(labels, config)
    samples = []
    for item in selection:
        key = (item["eval_set"], item["sample_id"])
        _require(key in indexed, "MIA 표본의 모델 예측이 누락됐습니다.", sample_id=item["sample_id"])
        record = indexed[key]
        vector = _probability(record["model_probs"])
        loss = -math.log(max(float(vector[item["label"]]), LOSS_EPSILON))
        samples.append({"schema_version": "1.1", "run_mode": config["run_mode"],
                        "experiment_id": config.get("experiment_id", record["experiment_id"]),
                        "prediction_experiment_id": record["experiment_id"], "model_id": record["model_id"],
                        "checkpoint_id": record["checkpoint_id"], **item,
                        "cross_entropy": loss, "score": -loss})
    auc = float(roc_auc_score([row["membership"] for row in samples], [row["score"] for row in samples]))
    _require(math.isfinite(auc) and 0 <= auc <= 1, "MIA ROC-AUC가 유효하지 않습니다.")
    return auc, samples, {
        "score": "-cross_entropy", "positive_class": "member", "prediction_type": "model",
        "member_eval_set": "forget", "nonmember_eval_set": "public_test",
        "seed": config["seed"], "scenario": config["scenario"],
        "member_count": sum(row["membership"] == 1 for row in samples),
        "nonmember_count": sum(row["membership"] == 0 for row in samples),
        "selection_sha256": sha256_json(selection), "probability_floor": LOSS_EPSILON,
        "experiment_id": config.get("experiment_id", records[0]["experiment_id"]),
        "prediction_experiment_id": records[0]["experiment_id"],
        "selection": selection,
    }


def _prediction_input(path, config, selection, labels, eval_sets, memory_path=None, bind_config=False):
    path = Path(path)
    records = read_prediction_file(path)
    context_config = config if bind_config else {}
    if bind_config and "prediction_experiment_id" in config:
        source_id = config["prediction_experiment_id"]
        _require(isinstance(source_id, str) and bool(source_id.strip()), "prediction_experiment_id가 유효하지 않습니다.")
        context_config = {**config, "experiment_id": source_id}
    context = _context(records, context_config)
    requested, expected_ids = _validate_coverage(records, labels, eval_sets, config)
    for field in BASE_FIELDS:
        _require(field in records[0] and records[0][field] is not None,
                 "STEP 3 예측의 Base 출처 필드가 없습니다.", field=field)
        _require(all(row.get(field) == records[0][field] for row in records), "예측 파일의 Base 출처가 혼합됐습니다.", field=field)
    for field in ("history", "method"):
        _require(all(row.get(field) == records[0].get(field) for row in records),
                 "예측 파일의 학습 이력·방법이 혼합됐습니다.", field=field)
    _require(context["schema_version"] == "1.1" and context["run_mode"] == config["run_mode"]
             and context["class_names"] == config["class_names"], "예측 설정·클래스 순서가 다릅니다.")
    bank_path = Path(memory_path) if memory_path else path.parent.parent / "memory_bank/bank.json"
    if not bank_path.is_file():
        raise ProjectError("NOT_FOUND", "예측에 대응하는 메모리 스냅샷이 필요합니다.", {"path": str(bank_path)})
    bank = _load_json(bank_path)
    retained_only = all(entry["role"] == "base" for entry in bank["entries"])
    memory_config = {key: value for key, value in config.items() if key != "memory_bank_id"}
    validate_memory_bank(bank, selection, config=memory_config, retained_only=retained_only)
    validate_prediction_records(records, bank, expected_sample_ids=expected_ids)
    return {"records": records, "context": {**context, **{key: records[0][key] for key in BASE_FIELDS},
                                             "history": records[0].get("history"), "method": records[0].get("method")},
            "bank": bank, "bank_path": bank_path, "path": path,
            "prediction_sha256": file_sha256(path), "bank_sha256": file_sha256(bank_path),
            "eval_sets": requested}


def evaluate(config, inputs, output_dir, on_progress=None):
    """한 현재 모델과 하나의 고정 Reference를 별도 정책별 작업 폴더에서 평가한다.

    필수 inputs는 preparation_dir와 predictions이다. reference_predictions 또는
    before_predictions가 없으면 해당 Gap 지표를 pending/null로 보존한다.
    메모리 스냅샷은 예측 작업 폴더의 memory_bank/bank.json을 사용한다.
    별도 위치라면 memory_bank/reference_memory_bank/before_memory_bank로 지정한다.
    별도 평가 작업의 experiment_id를 사용하면 prediction_experiment_id로
    입력 예측의 실험 ID를 명시한다. 생략하면 기존 동일 실험 ID 검사를 적용한다.
    """
    started = time.perf_counter()
    config = validate_config(config)
    if not isinstance(inputs, dict) or not inputs.get("preparation_dir") or not inputs.get("predictions"):
        raise ProjectError("INVALID_CONFIG", "preparation_dir와 predictions 경로가 필요합니다.")
    prepared = Path(inputs["preparation_dir"])
    metadata = _load_json(prepared / "data_preparation.json")
    for name in ("schema_version", "run_mode", "dataset_id", "dataset_version", "seed", "scenario", "class_names"):
        _require(metadata.get(name) == config[name], "평가 설정과 A 준비 자료가 다릅니다.", field=name)
    verify_artifact_hashes(prepared, metadata, ("memory_selection.csv", "evaluation_labels.csv", "eval_sets.json"))
    selection = _read_csv(prepared / "memory_selection.csv", ("sample_id", "class_id", "role"))
    labels = _read_labels(prepared / "evaluation_labels.csv", 10)
    eval_sets = _load_json(prepared / "eval_sets.json")
    emit_progress(on_progress, "validate_predictions", 0, 3, "stage")
    current = _prediction_input(inputs["predictions"], config, selection, labels, eval_sets,
                                inputs.get("memory_bank"), bind_config=True)
    reference, before = None, None
    policy = config.get("reference_policy")
    if inputs.get("reference_predictions"):
        _require(policy in POLICIES, "Reference 정책은 paired_original 또는 paired_finetuned이어야 합니다.")
        reference = _prediction_input(inputs["reference_predictions"], config, selection, labels,
                                      eval_sets, inputs.get("reference_memory_bank"))
        _same_base(current["records"], reference["records"])
        expected_phase = "reference" if policy == "paired_original" else "fine_tuning"
        _require(reference["context"]["phase"] == expected_phase,
                 "Reference 체크포인트의 단계가 선택한 정책과 다릅니다.", expected=expected_phase)
        _require(all(entry["role"] == "base" for entry in reference["bank"]["entries"]),
                 "Reference 비교에는 retain-only 메모리를 사용해야 합니다.")
        if config.get("reference_model_id") is not None:
            _require(config["reference_model_id"] == reference["context"]["model_id"], "설정의 Reference 모델 ID가 실제 파일과 다릅니다.")
    if inputs.get("before_predictions"):
        before = _prediction_input(inputs["before_predictions"], config, selection, labels,
                                   eval_sets, inputs.get("before_memory_bank"))
        _same_base(current["records"], before["records"])
        _require(set(_indexed(current["records"])) == set(_indexed(before["records"])), "삭제 전후 평가 ID가 다릅니다.")
    prediction_experiment_id = current["context"]["experiment_id"]
    evaluation_experiment_id = config.get("experiment_id", prediction_experiment_id)
    _require(isinstance(evaluation_experiment_id, str) and bool(evaluation_experiment_id.strip()),
             "평가 experiment_id가 유효하지 않습니다.")
    evaluation_config = {**config, "experiment_id": evaluation_experiment_id,
                         "prediction_experiment_id": prediction_experiment_id,
                         "reference_model_id": reference["context"]["model_id"] if reference else None,
                         "reference_policy": policy}
    metrics = calculate_metric_rows(current["records"], labels,
                                    {**evaluation_config, "experiment_id": prediction_experiment_id})
    gaps, reductions = {}, {}
    if reference is not None:
        gaps, reductions = calculate_gaps(current["records"], reference["records"],
                                         before["records"] if before else None)
    emit_progress(on_progress, "calculate_metrics", 1, 3, "stage")
    supplied = set(current["eval_sets"])
    auc, mia_rows, mia_report = None, [], None
    if {"forget", "public_test"} <= supplied:
        auc, mia_rows, mia_report = calculate_mia(current["records"], labels, evaluation_config)
    for row in metrics:
        row["experiment_id"] = evaluation_experiment_id
        key = (row["eval_set"], row["prediction_type"])
        if row["metric_name"] in ("prediction_gap", "gap_reduction"):
            values = gaps if row["metric_name"] == "prediction_gap" else reductions
            if key in values:
                row.update(value=values[key], n_samples=len(eval_sets[row["eval_set"]]), status="ready")
        elif row["metric_name"] == "mia_auc":
            if row["eval_set"] == "forget" and row["prediction_type"] == "model":
                if auc is not None:
                    row.update(value=auc, n_samples=len(mia_rows), status="ready")
            else:
                row.update(value=None, n_samples=0, status="not_applicable")
    context = current["context"]
    report = {
        "schema_version": "1.1", "run_mode": config["run_mode"],
        "experiment_id": evaluation_experiment_id, "prediction_experiment_id": prediction_experiment_id,
        "context": context,
        "reference_policy": policy, "reference": reference["context"] if reference else None,
        "before": before["context"] if before else None,
        "reference_prediction_sha256": reference["prediction_sha256"] if reference else None,
        "reference_bank_sha256": reference["bank_sha256"] if reference else None,
        "current_prediction_sha256": current["prediction_sha256"],
        "current_bank_sha256": current["bank_sha256"],
        "before_prediction_sha256": before["prediction_sha256"] if before else None,
        "before_bank_sha256": before["bank_sha256"] if before else None,
        "gap_reduction_fixed_reference": reference is not None and before is not None,
        "gap_formula": "0.5*sum(abs(current-reference))",
        "gap_reduction_formula": "gap(before,same_reference)-gap(current,same_reference)",
        "eval_sets": current["eval_sets"], "prediction_rows": len(current["records"]),
        "mia": mia_report, "holdout_accessed": False, "gradient_updates": 0,
        "loss": {"log_base": "e", "probability_floor": LOSS_EPSILON},
        "pending_reasons": {
            "prediction_gap": None if reference else "Reference 예측이 제공되지 않았습니다.",
            "gap_reduction": None if reference and before else "동일 Reference와 삭제 전 예측이 필요합니다.",
            "mia_auc": None if auc is not None else "Forget와 Public Test의 대응 예측이 필요합니다.",
        },
    }
    root = prepare_output_dir(output_dir)
    names = ("config.json", "metrics/metrics.csv", "metrics/evaluation_report.json",
             "metrics/mia_samples.csv", "metrics/mia_selection.json", "cost.json", "run_result.json")
    ensure_new_files(root, names)
    write_json(root / "config.json", {**evaluation_config, "operation": "evaluate"})
    write_csv(root / "metrics/metrics.csv", metrics, METRIC_FIELDS)
    write_csv(root / "metrics/mia_samples.csv", mia_rows, MIA_FIELDS)
    write_json(root / "metrics/mia_selection.json", mia_report or {"status": "pending", "selection": []})
    write_json(root / "metrics/evaluation_report.json", report)
    cost = {"evaluation_seconds": time.perf_counter() - started, "gradient_updates": 0}
    write_json(root / "cost.json", cost)
    emit_progress(on_progress, "evaluation_complete", 3, 3, "stage")
    result = make_result([
        {"kind": "config", "path": "config.json"},
        {"kind": "metrics", "path": "metrics/metrics.csv"},
        {"kind": "evaluation_report", "path": "metrics/evaluation_report.json"},
        {"kind": "mia_samples", "path": "metrics/mia_samples.csv"},
        {"kind": "mia_selection", "path": "metrics/mia_selection.json"},
        {"kind": "cost", "path": "cost.json"},
    ], time.perf_counter() - started, metadata={
        "experiment_id": evaluation_experiment_id, "prediction_experiment_id": prediction_experiment_id,
        "model_id": context["model_id"],
        "checkpoint_id": context["checkpoint_id"], "reference_policy": policy,
        "reference_model_id": evaluation_config["reference_model_id"],
        "prediction_count": len(current["records"]), "metric_rows": len(metrics),
        "mia_auc": auc, "gap_reduction_fixed_reference": report["gap_reduction_fixed_reference"],
    })
    result["cost"].update(cost)
    write_json(root / "run_result.json", result)
    return result
