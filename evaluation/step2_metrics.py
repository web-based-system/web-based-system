"""A의 Step 2 평가 진입점: 저장된 예측을 ID로 정답에 결합한다.

이 모듈은 모델을 실행하지 않는다. B가 만든 예측/메모리와 A가 확정한 평가
명단을 검증한 후 Accuracy와 자연로그 Cross-Entropy를 계산한다. Reference가
필요한 Step 3 지표는 ``pending``/null로 남기며, Holdout 평가를 제공하지 않는다.
"""

from __future__ import annotations

import csv
import importlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from contracts.step2 import (
    CLASS_NAMES,
    SCHEMA_VERSION,
    ProjectError,
    emit_progress,
    ensure_new_files,
    file_sha256,
    make_result,
    prepare_output_dir,
    validate_config,
    verify_artifact_hashes,
    write_csv,
    write_json,
)

from .step2_validation import validate_memory_bank, validate_prediction_records


EVAL_SETS = ("forget", "retain", "validation", "public_test")
RESEARCH_COUNTS = {"forget": 500, "retain": 9500, "validation": 2000, "public_test": 2000}
PREDICTION_TYPES = ("model", "knn", "combined")
LOSS_EPSILON = 1e-12
METRIC_FIELDS = (
    "schema_version", "run_mode", "experiment_id", "comparison_group_id",
    "model_id", "reference_model_id", "reference_policy", "eval_set",
    "prediction_type", "metric_name", "class_id", "value", "n_samples",
    "unit", "status",
)
_CONTEXT_FIELDS = (
    "schema_version", "run_mode", "experiment_id", "model_id", "checkpoint_id",
    "phase", "step", "modality", "class_names", "memory_bank_id",
    "feature_pipeline_id",
)


def _error(message: str, **details: Any) -> ProjectError:
    return ProjectError("INVALID_CONFIG", message, details)


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _error("JSON 파일을 읽을 수 없습니다.", path=str(path), reason=str(exc)) from exc


def _input_hashes(paths: Mapping[str, Path], *, code="INVALID_CONFIG") -> dict[str, str]:
    """평가가 실제로 읽는 입력의 바이트를 읽기 전에 고정한다.

    해시를 평가 마지막에 처음 계산하면, 계산에 쓰지 않은 새 파일을 결과의
    근거로 잘못 기록할 수 있다. 사라진 파일도 공개 worker 오류로 전달한다.
    """
    try:
        return {name: file_sha256(path) for name, path in paths.items()}
    except (OSError, ValueError) as exc:
        raise ProjectError(code, "평가 입력 파일의 해시를 읽을 수 없습니다.",
                           {"reason": str(exc)}) from exc


def _verify_input_snapshot(paths: Mapping[str, Path], expected: Mapping[str, str]) -> None:
    actual = _input_hashes(paths, code="CONFLICT")
    changed = [name for name in expected if expected[name] != actual[name]]
    if changed:
        raise ProjectError("CONFLICT", "평가 도중 입력 파일이 변경됐습니다. 새 출력 폴더에서 다시 실행하세요.",
                           {"changed_inputs": changed})


def _read_csv(path: Path, fields: tuple[str, ...]) -> list[dict[str, str]]:
    """추가/누락 열과 빈 셀을 허용하지 않는 UTF-8 CSV 읽기."""
    try:
        with path.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != list(fields):
                raise _error("CSV 열 이름 또는 순서가 다릅니다.", path=str(path), expected=list(fields), actual=reader.fieldnames)
            rows = list(reader)
    except (OSError, UnicodeError) as exc:
        raise _error("CSV 파일을 읽을 수 없습니다.", path=str(path), reason=str(exc)) from exc
    for line, row in enumerate(rows, 2):
        if None in row or any(value is None or not value.strip() for value in row.values()):
            raise _error("CSV에 빈 값 또는 추가 셀이 있습니다.", path=str(path), line=line)
    return rows


def read_prediction_file(path: str | Path) -> list[dict[str, Any]]:
    """JSON 배열/JSONL/정식 Parquet를 읽으며 형식을 임의로 바꾸지 않는다.

    Parquet는 선택 의존성 ``pyarrow``가 설치된 경우만 읽는다. 로컬 엔진이
    없으면 ``DEPENDENCY_MISSING``이며 CSV/JSON을 .parquet로 저장하지 않는다.
    배열 필드/확률/컨텍스트의 검증은 ``validate_prediction_records``가 맡는다.
    """
    path = Path(path)
    if not path.is_file():
        raise _error("예측 파일이 없습니다.", path=str(path))
    suffix = path.suffix.lower()
    if suffix == ".json":
        records = _load_json(path)
    elif suffix in (".jsonl", ".ndjson"):
        records = []
        try:
            with path.open("r", encoding="utf-8") as file:
                for line_number, line in enumerate(file, 1):
                    if not line.strip():
                        continue
                    try:
                        records.append(json.loads(line))
                    except ValueError as exc:
                        raise _error("JSONL 행을 해석할 수 없습니다.", path=str(path), line=line_number) from exc
        except (OSError, UnicodeError) as exc:
            raise _error("JSONL 파일을 읽을 수 없습니다.", path=str(path), reason=str(exc)) from exc
    elif suffix == ".parquet":
        try:
            parquet = importlib.import_module("pyarrow.parquet")
        except ImportError as exc:
            raise ProjectError(
                "DEPENDENCY_MISSING", "Parquet 읽기에는 로컬 pyarrow 설치가 필요합니다.",
                {"dependency": "pyarrow", "path": str(path), "automatic_install": False},
            ) from exc
        try:
            records = parquet.read_table(path).to_pylist()
        except Exception as exc:
            raise _error("정식 Parquet 예측 파일을 읽을 수 없습니다.", path=str(path), reason=str(exc)) from exc
    else:
        raise _error("지원하지 않는 예측 파일 형식입니다.", path=str(path), supported=[".json", ".jsonl", ".parquet"])
    if not isinstance(records, list) or not records or any(not isinstance(row, dict) for row in records):
        raise _error("예측은 비어 있지 않은 레코드 객체 배열이어야 합니다.", path=str(path))
    return records


def _context(records: list[dict[str, Any]], config: Mapping[str, Any]) -> dict[str, Any]:
    """한 평가 호출은 단일 실험/모델/체크포인트/메모리 스냅샷을 취급한다."""
    first = records[0]
    context = {key: first.get(key) for key in _CONTEXT_FIELDS}
    for row in records:
        for key, value in context.items():
            if row.get(key) != value:
                raise ProjectError("CONFLICT", "서로 다른 예측 컨텍스트를 한 번에 평가할 수 없습니다.", {"reason": "MIXED_CONTEXT", "field": key})
    for key in ("experiment_id", "model_id", "checkpoint_id", "memory_bank_id", "feature_pipeline_id"):
        if config.get(key) is not None and context[key] != config[key]:
            raise ProjectError("CONFLICT", "설정과 예측 컨텍스트가 다릅니다.", {"field": key, "expected": config[key], "actual": context[key]})
    return context


def _read_labels(path: Path, n_classes: int) -> dict[tuple[str, str], int]:
    """정답을 (eval_set, sample_id)로 인덱싱한다. 행 위치로 결합하지 않는다."""
    result: dict[tuple[str, str], int] = {}
    sample_sets: dict[str, str] = {}
    for row in _read_csv(path, ("eval_set", "sample_id", "label")):
        eval_set, sample_id = row["eval_set"], row["sample_id"]
        if eval_set not in EVAL_SETS:
            raise _error("Step 2 평가 정답에는 Holdout/미지원 집합을 넣을 수 없습니다.", eval_set=eval_set)
        key = (eval_set, sample_id)
        if key in result or sample_id in sample_sets:
            raise _error("평가 정답의 ID가 중복되거나 집합 간에 겹칩니다.", sample_id=sample_id)
        try:
            label = int(row["label"])
        except ValueError as exc:
            raise _error("정답이 정수가 아닙니다.", sample_id=sample_id) from exc
        if str(label) != row["label"] or not 0 <= label < n_classes:
            raise _error("정답이 클래스 범위의 정규 정수 표기가 아닙니다.", sample_id=sample_id, label=row["label"])
        result[key] = label
        sample_sets[sample_id] = eval_set
    return result


def _validate_coverage(
    records: list[dict[str, Any]], labels: Mapping[tuple[str, str], int],
    eval_sets: Mapping[str, Any], config: Mapping[str, Any],
) -> tuple[list[str], list[str]]:
    """연구/모의 모두 선택한 평가 집합의 완전한 명단을 요구한다."""
    if not isinstance(eval_sets, dict):
        raise _error("eval_sets.json은 평가 집합별 ID 배열 객체여야 합니다.")
    supplied = set()
    for row in records:
        name = row.get("eval_set")
        if name not in EVAL_SETS:
            raise _error("Step 2에서는 Holdout 또는 알 수 없는 집합을 평가하지 않습니다.", eval_set=name)
        supplied.add(name)
    requested = config.get("eval_sets", [name for name in EVAL_SETS if name in supplied])
    if not isinstance(requested, list) or not requested or any(name not in EVAL_SETS for name in requested) or len(requested) != len(set(requested)):
        raise _error("eval_sets 설정은 중복 없는 지원 평가 집합 배열이어야 합니다.")
    if set(requested) != supplied:
        raise _error("설정의 평가 집합과 예측 파일의 집합이 다릅니다.", requested=requested, actual=sorted(supplied))
    all_expected: list[str] = []
    for name in requested:
        expected = eval_sets.get(name)
        if not isinstance(expected, list) or not expected or any(not isinstance(value, str) or not value for value in expected) or len(expected) != len(set(expected)):
            raise _error("평가 집합의 기대 ID 배열이 없거나 잘못됐습니다.", eval_set=name)
        expected_ids = set(expected)
        if config["run_mode"] == "research" and len(expected) != RESEARCH_COUNTS[name]:
            raise _error("연구 평가 집합의 필수 수량이 다릅니다.", eval_set=name, expected=RESEARCH_COUNTS[name], actual=len(expected))
        source_split = "test" if name == "public_test" else "train"
        for sample_id in expected:
            parts = sample_id.split("_")
            if len(parts) != 4 or parts[:3] != [config["dataset_id"], config["dataset_version"], source_split] or len(parts[3]) != 6 or not parts[3].isascii() or not parts[3].isdigit():
                raise _error("평가 명단 ID의 데이터셋·버전·공식 원본이 다릅니다.", eval_set=name, sample_id=sample_id)
        label_ids = {sample_id for group, sample_id in labels if group == name}
        if expected_ids != label_ids:
            raise ProjectError("CONFLICT", "평가 명단과 정답 ID가 다릅니다.", {"eval_set": name, "missing_labels": len(expected_ids - label_ids), "extra_labels": len(label_ids - expected_ids)})
        actual = [row.get("sample_id") for row in records if row["eval_set"] == name]
        if any(not isinstance(sample_id, str) for sample_id in actual) or len(actual) != len(set(actual)) or set(actual) != expected_ids:
            raise ProjectError("CONFLICT", "평가 집합의 예측 ID가 누락·추가·중복되었습니다.", {"eval_set": name, "expected_count": len(expected), "actual_count": len(actual)})
        all_expected.extend(expected)
    if len(all_expected) != len(set(all_expected)):
        raise _error("평가 집합 간 기대 ID가 겹칩니다.")
    return requested, all_expected


def calculate_metric_rows(
    records: Iterable[dict[str, Any]], labels: Mapping[tuple[str, str], int],
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """검증된 단일 컨텍스트 레코드로 long-form 지표를 계산한다.

    ``labels``는 ``(eval_set,sample_id) -> int`` 매핑이다. 동률 argmax는 첫
    클래스(가장 작은 클래스 인덱스), CE의 0 확률은 명시적 1e-12 하한을 쓴다.
    확률 계약과 전체 cohort 검사는 공개 ``evaluate`` 진입점에서 선행한다.
    """
    records = list(records)
    if not records:
        raise _error("계산할 예측이 없습니다.")
    n_classes = len(CLASS_NAMES[config["dataset_id"]])
    context = _context(records, config)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        key = (row["eval_set"], row["sample_id"])
        if row["eval_set"] not in EVAL_SETS or key not in labels:
            raise _error("예측 ID에 대응하는 Step 2 정답이 없습니다.", sample_id=row["sample_id"])
        label = labels[key]
        if isinstance(label, bool) or not isinstance(label, int) or not 0 <= label < n_classes:
            raise _error("정답이 클래스 범위의 정수가 아닙니다.", sample_id=row["sample_id"])
        grouped[row["eval_set"]].append(row)
    output: list[dict[str, Any]] = []
    for eval_set in EVAL_SETS:
        group = grouped.get(eval_set)
        if not group:
            continue
        for prediction_type in PREDICTION_TYPES:
            truths = [labels[(eval_set, row["sample_id"])] for row in group]
            probabilities = [row[f"{prediction_type}_probs"] for row in group]
            predictions = [max(range(n_classes), key=vector.__getitem__) for vector in probabilities]
            counts = Counter(truths)
            correct = Counter(truth for truth, predicted in zip(truths, predictions) if truth == predicted)
            prefix = {
                "schema_version": SCHEMA_VERSION, "run_mode": config["run_mode"],
                "experiment_id": context["experiment_id"],
                "comparison_group_id": config.get("comparison_group_id"),
                "model_id": context["model_id"],
                "reference_model_id": config.get("reference_model_id"),
                "reference_policy": config.get("reference_policy"),
                "eval_set": eval_set, "prediction_type": prediction_type,
            }
            def add(name: str, value: float | None, count: int, *, class_id: int | None = None, unit: str = "ratio", status: str = "ready") -> None:
                if value is not None and not math.isfinite(value):
                    raise _error("계산된 지표가 유한하지 않습니다.", metric_name=name)
                output.append({**prefix, "metric_name": name, "class_id": class_id, "value": value, "n_samples": count, "unit": unit, "status": status})
            add("accuracy", sum(correct.values()) / len(group), len(group))
            for class_id in range(n_classes):
                count = counts[class_id]
                add("accuracy", correct[class_id] / count if count else None, count, class_id=class_id, status="ready" if count else "not_applicable")
            loss = -sum(math.log(max(float(vector[truth]), LOSS_EPSILON)) for vector, truth in zip(probabilities, truths)) / len(group)
            add("cross_entropy", loss, len(group), unit="nat")
            # Reference/MIA의 원자료가 없는 것을 0으로 대체하지 않는다.
            for metric in ("prediction_gap", "gap_reduction", "mia_auc"):
                add(metric, None, 0, status="pending")
    return output


def evaluate(config: dict[str, Any], inputs: dict[str, Any], output_dir: str | Path, on_progress=None) -> dict[str, Any]:
    """C의 실행기가 호출하는 A 공통 인터페이스, 모델 실행/다운로드 없음.

    필수 inputs: preparation_dir, predictions, memory_bank. 완전한 cohort,
    클래스 순서, 예측 계약/메모리를 검증한 후 새 작업 폴더에 CSV와 JSON 보고서를
    저장한다. 기존 산출물을 덮어쓰지 않으며 모든 artifact 경로는 output_dir 기준이다.
    """
    started = time.perf_counter()
    config = validate_config(config, operation="evaluate")
    if not isinstance(inputs, dict) or any(not isinstance(inputs.get(key), (str, Path)) for key in ("preparation_dir", "predictions", "memory_bank")):
        raise _error("preparation_dir, predictions, memory_bank 경로가 필요합니다.")
    prepared = Path(inputs["preparation_dir"])
    metadata_path = prepared / "data_preparation.json"
    selection_path = prepared / "memory_selection.csv"
    labels_path = prepared / "evaluation_labels.csv"
    eval_sets_path = prepared / "eval_sets.json"
    bank_path = Path(inputs["memory_bank"])
    paths = {"metadata": metadata_path, "selection": selection_path, "labels": labels_path,
             "eval_sets": eval_sets_path, "predictions": Path(inputs["predictions"]), "memory_bank": bank_path}
    input_hashes = _input_hashes(paths)
    metadata = _load_json(metadata_path)
    if not isinstance(metadata, dict):
        raise _error("data_preparation.json은 객체여야 합니다.")
    for key in ("schema_version", "run_mode", "dataset_id", "dataset_version", "seed", "scenario"):
        if metadata.get(key) != config.get(key):
            raise ProjectError("CONFLICT", "데이터 준비 설정과 평가 설정이 다릅니다.", {"field": key, "expected": config.get(key), "actual": metadata.get(key)})
    for key, default in (("source_profile", "pipeline_v1"), ("memory_selection_policy", "a_python_v1")):
        if metadata.get(key, default) != config.get(key, default):
            raise ProjectError("CONFLICT", "평가의 호환 프로필과 데이터 준비가 다릅니다.", {"field": key})
    class_names = list(CLASS_NAMES[config["dataset_id"]])
    if metadata.get("class_names") != class_names:
        raise _error("준비 자료의 클래스 순서가 다릅니다.")
    # worker가 CLI를 거치지 않아도 확정된 A 명단/정답을 수정한 채 평가할 수 없다.
    # 해시 검사는 읽기 전용이며 입력 실패에서는 output_dir도 아직 만들지 않는다.
    verify_artifact_hashes(prepared, metadata, ("memory_selection.csv", "evaluation_labels.csv", "eval_sets.json"))
    emit_progress(on_progress, "validate_predictions", 0, 3, "stage")
    selection = _read_csv(selection_path, ("sample_id", "class_id", "role"))
    labels = _read_labels(labels_path, len(class_names))
    eval_sets = _load_json(eval_sets_path)
    bank = _load_json(bank_path)
    memory_state = config.get("memory_state", "full")
    if memory_state not in ("full", "retain_only"):
        raise _error("memory_state는 full 또는 retain_only여야 합니다.")
    bank_report = validate_memory_bank(bank, selection, config=config, retained_only=(memory_state == "retain_only"))
    records = read_prediction_file(inputs["predictions"])
    context = _context(records, config)
    requested, expected_ids = _validate_coverage(records, labels, eval_sets, config)
    validation_report = validate_prediction_records(
        records, bank, expected_context={"schema_version": SCHEMA_VERSION, "run_mode": config["run_mode"], "class_names": class_names},
        expected_sample_ids=expected_ids,
    )
    emit_progress(on_progress, "calculate_metrics", 1, 3, "stage")
    metrics = calculate_metric_rows(records, labels, config)
    pending_reasons = {
        "prediction_gap": "Step 2 입력에 같은 평가 조건의 Reference 예측이 없습니다.",
        "gap_reduction": "고정 Reference에 대한 삭제 전후 쌍 비교는 Step 3 평가 범위입니다.",
        "mia_auc": "Step 3의 사전 확정한 클래스 대응 Member/Non-member 표본이 필요합니다.",
    }
    _verify_input_snapshot(paths, input_hashes)
    report = {
        "schema_version": SCHEMA_VERSION, "run_mode": config["run_mode"],
        "context": context, "dataset_id": config["dataset_id"], "dataset_version": config["dataset_version"],
        "seed": config["seed"], "scenario": config["scenario"], "eval_sets": requested,
        "memory_state": memory_state,
        "prediction_rows": len(records), "metric_rows": len(metrics), "errors": [],
        "coverage": {name: sum(row["eval_set"] == name for row in records) for name in requested},
        "input_sha256": input_hashes,
        "loss": {"name": "cross_entropy", "log_base": "e", "probability_floor": LOSS_EPSILON},
        "argmax_tie_policy": "smallest_class_index", "pending_reasons": pending_reasons,
        "pending_n_samples_policy": "0: 해당 비교/표본 선택은 아직 실행하지 않음",
        "memory_validation": bank_report, "prediction_validation": validation_report,
        "nearest_neighbors_recomputed": bool(validation_report.get("nearest_neighbors_recomputed", False)),
        "holdout_accessed": False,
        "preparation_hashes_verified": True,
    }
    output = prepare_output_dir(output_dir)
    relative_paths = ["metrics/metrics.csv", "metrics/evaluation_report.json"]
    ensure_new_files(output, relative_paths)
    write_csv(output / relative_paths[0], metrics, METRIC_FIELDS)
    write_json(output / relative_paths[1], report)
    emit_progress(on_progress, "evaluate_complete", 3, 3, "stage")
    # 마지막 progress callback도 외부 코드다. 그 동안 파일이 바뀌어도
    # 성공 RunResult로 확정하지 않는다. 부분 산출물은 기존 정책대로 보존한다.
    _verify_input_snapshot(paths, input_hashes)
    return make_result(
        [{"kind": "metrics", "path": relative_paths[0]}, {"kind": "evaluation_report", "path": relative_paths[1]}],
        time.perf_counter() - started,
        metadata={"run_mode": config["run_mode"], "prediction_rows": len(records), "eval_sets": requested, "nearest_neighbors_recomputed": report["nearest_neighbors_recomputed"]},
    )
