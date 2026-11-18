"""다른 팀원의 Step2 NPZ를 명시적인 A 입력으로 읽는 호환 계층.

원래 NPZ/준비 자료를 수정하지 않는다. 저장된 확률만 있는 M1 결과는
Accuracy/CE를 계산할 수 있지만 이웃·최근접성·실제 학습 출처의 증거가 없다.
따라서 정식 예측 검증기를 우회한 성공으로 보고하지 않고 별도 범위를 기록한다.
"""

from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path

from contracts.step2 import (
    CLASS_NAMES, ProjectError, SCHEMA_VERSION, emit_progress, ensure_new_files,
    file_sha256, make_result, prepare_output_dir, validate_config,
    verify_artifact_hashes, write_csv, write_json,
)
from data_pipeline.step2_data import SAMPLE_MAP_FIELDS, canonical_sample_id, read_strict_csv
from .step2_metrics import (
    EVAL_SETS, LOSS_EPSILON, METRIC_FIELDS, _context, _read_labels,
    _validate_coverage, calculate_metric_rows,
)
from .step2_validation import compare_state_dicts, validate_memory_bank

BACKEND_POLICY = "backend_numpy_v1"
PREPARATION_FILES = (
    "sample_id_map.csv", "deletion_manifest.csv", "memory_selection.csv",
    "evaluation_labels.csv", "eval_sets.json",
)
COHORT_ALIASES = {
    "episode": "forget", "forget": "forget", "retain": "retain",
    "validation": "validation", "public_test": "public_test",
}
BACKEND_PHASES = ("before", "after")
BACKEND_TYPES = ("cnn", "knn", "combined")


def _error(message, *, code="INVALID_CONFIG", **details):
    return ProjectError(code, message, details)


def _numpy():
    try:
        import numpy as np
        return np
    except ImportError as error:
        raise _error("NPZ 호환 작업에는 numpy가 필요합니다.", code="DEPENDENCY_MISSING") from error


def _json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as error:
        raise _error("JSON 입력을 읽을 수 없습니다.", path=str(path), reason=str(error)) from error


def _sha(path):
    try:
        return file_sha256(path)
    except OSError as error:
        raise _error("입력 파일을 읽을 수 없습니다.", code="NOT_FOUND", path=str(path), reason=str(error)) from error


def _load_preparation(config, preparation_dir):
    """새 backend 정책과 명시적 ID 매핑으로 준비된 자료만 소비한다."""
    root = Path(preparation_dir)
    metadata = _json(root / "data_preparation.json")
    if not isinstance(metadata, dict):
        raise _error("data_preparation.json은 객체여야 합니다.")
    for key in ("schema_version", "run_mode", "dataset_id", "dataset_version", "seed", "scenario", "class_names"):
        if metadata.get(key) != config.get(key):
            raise _error("준비 자료와 backend 호환 설정이 다릅니다.", code="CONFLICT", field=key)
    if config.get("memory_selection_policy") != BACKEND_POLICY or metadata.get("memory_selection_policy") != BACKEND_POLICY:
        raise _error("backend_numpy_v1 정책으로 새로 준비한 자료가 필요합니다.", code="CONFLICT", field="memory_selection_policy")
    profile = config.get("source_profile", "pipeline_v1")
    if metadata.get("source_profile", "pipeline_v1") != profile:
        raise _error("준비 자료와 source_profile이 다릅니다.", code="CONFLICT", field="source_profile")
    verify_artifact_hashes(root, metadata, PREPARATION_FILES)
    aliases, canonical_rows = {}, {}
    for row in read_strict_csv(root / "sample_id_map.csv", SAMPLE_MAP_FIELDS):
        try:
            index = int(row["source_index"])
        except ValueError as error:
            raise _error("원본 인덱스가 정수가 아닙니다.") from error
        source_split = row["source_split"]
        expected_source = "train" if row["split"] in ("train", "validation") else "test"
        if (row["dataset_id"] != config["dataset_id"] or row["dataset_version"] != config["dataset_version"]
                or row["split"] not in ("train", "validation", "public_test", "holdout")
                or not 0 <= index < 1000000 or str(index) != row["source_index"] or source_split != expected_source):
            raise _error("준비 ID 매핑의 메타데이터가 다릅니다.")
        canonical = canonical_sample_id(config["dataset_id"], config["dataset_version"], source_split, index)
        source = (f"{config['dataset_id']}-{source_split}-{index:05d}" if profile == "lsy_step1"
                  else f"{config['dataset_id']}_{source_split}_{index:06d}")
        if row["sample_id"] != canonical or row["source_sample_id"] != source or canonical in canonical_rows:
            raise _error("준비 ID 매핑이 중복됐거나 원본 ID와 다릅니다.")
        canonical_rows[canonical] = row
        for sample_id in (canonical, source):
            if sample_id in aliases and aliases[sample_id] != canonical:
                raise _error("서로 다른 샘플이 같은 ID 별칭을 사용합니다.")
            aliases[sample_id] = canonical
    sets = _json(root / "eval_sets.json")
    expected_names = set(EVAL_SETS) | {"holdout"}
    if not isinstance(sets, dict) or set(sets) != expected_names:
        raise _error("평가 집합 키가 준비 계약과 다릅니다.")
    seen = set()
    for name, ids in sets.items():
        if (not isinstance(ids, list) or any(not isinstance(sid, str) for sid in ids)
                or len(set(ids)) != len(ids) or seen & set(ids)):
            raise _error("평가 집합의 ID가 중복되거나 잘못됐습니다.")
        expected_split = "train" if name in ("forget", "retain") else name
        if any(sid not in canonical_rows or canonical_rows[sid]["split"] != expected_split for sid in ids):
            raise _error("평가 ID의 출처/분할이 다릅니다.")
        seen.update(ids)
    if seen != set(canonical_rows):
        raise _error("평가 집합이 전체 ID 매핑을 덮지 않습니다.")
    labels = _read_labels(root / "evaluation_labels.csv", 10)
    for name in EVAL_SETS:
        if {sid for group, sid in labels if group == name} != set(sets[name]):
            raise _error("평가 명단과 정답 ID가 다릅니다.", code="CONFLICT", eval_set=name)
    selection = read_strict_csv(root / "memory_selection.csv", ["sample_id", "class_id", "role"])
    for row in selection:
        cohort = "retain" if row["role"] == "base" else "forget"
        key = (cohort, row["sample_id"])
        if key not in labels or row["class_id"] != str(labels[key]) or row["role"] not in ("base", "episode"):
            raise _error("메모리 선정 행과 준비된 정답/역할이 다릅니다.", code="CONFLICT")
    deletion = read_strict_csv(root / "deletion_manifest.csv", ["sample_id", "role"])
    expected_deletion = {sid: role for name, role in (("forget", "episode"), ("retain", "base")) for sid in sets[name]}
    if len(deletion) != len(expected_deletion) or {r["sample_id"]: r["role"] for r in deletion} != expected_deletion:
        raise _error("삭제 명단과 평가 Base/Episode가 다릅니다.", code="CONFLICT")
    return {"root": root, "metadata": metadata, "aliases": aliases, "sets": sets, "labels": labels, "selection": selection}


def _npz(path):
    """object 배열/pickle과 중복 zip 키를 허용하지 않는다."""
    np = _numpy()
    path = Path(path)
    if path.suffix.lower() != ".npz" or not path.is_file():
        raise _error("전체 정밀도의 실제 .npz 파일을 지정하세요. 반올림된 API JSON은 지원하지 않습니다.", path=str(path))
    try:
        archive = np.load(path, allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError("input is not an NPZ archive")
        with archive:
            if len(archive.files) != len(set(archive.files)):
                raise ValueError("duplicate archive keys")
            return {name: archive[name].copy() for name in archive.files}
    except (OSError, ValueError, TypeError, EOFError, zipfile.BadZipFile) as error:
        raise _error("안전한 NPZ 배열을 읽을 수 없습니다.", path=str(path), reason=str(error)) from error


def _strings(array, name):
    if array.ndim != 1 or array.dtype.kind not in "US":
        raise _error("ID/역할 배열은 1차원 문자열 배열이어야 합니다.", field=name)
    try:
        values = [value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in array.tolist()]
    except UnicodeError as error:
        raise _error("문자열 배열을 UTF-8로 해석할 수 없습니다.", field=name) from error
    if any(not value or value != value.strip() for value in values):
        raise _error("문자열 배열에 비어 있거나 공백이 붙은 값이 있습니다.", field=name)
    return values


def _resolve_ids(values, prepared):
    if len(values) != len(set(values)):
        raise _error("NPZ에 중복 ID가 있습니다.", code="CONFLICT")
    ids = []
    for value in values:
        if value not in prepared["aliases"]:
            raise _error("준비 자료에 없는 ID입니다. ID를 추측해 변환하지 않습니다.", code="CONFLICT", sample_id=value)
        ids.append(prepared["aliases"][value])
    if len(ids) != len(set(ids)):
        raise _error("같은 샘플의 source/canonical 별칭이 중복됐습니다.", code="CONFLICT")
    return ids


def _labels(array, n, name):
    if array.shape != (n,) or array.dtype.kind not in "iu" or any(not 0 <= int(item) < 10 for item in array):
        raise _error("정답은 샘플 수와 같은 0~9 정수 배열이어야 합니다.", field=name)
    return [int(item) for item in array]


def read_backend_bank(config, preparation_dir, bank_path, *, checkpoint_path, retained_only=False):
    """backend bank.npz를 A JSON 계약으로 변환하고 정확한 선정 명단과 대조한다.

    파일 해시에서 resource ID를 유도한다. 체크포인트가 tensor mapping인지는
    확인하지만, 그 체크포인트로 실제 특징을 추출했는지/학습했는지는 증명하지 않는다.
    """
    np = _numpy()
    config = validate_config(config)
    prepared = _load_preparation(config, preparation_dir)
    if type(retained_only) is not bool:
        raise _error("retained_only는 bool이어야 합니다.")
    state = "retain_only" if retained_only else "full"
    if "memory_state" in config and config["memory_state"] != state:
        raise _error("지정된 memory_state와 backend bank 단계가 다릅니다.", code="CONFLICT")
    bank_sha = _sha(bank_path)
    checkpoint_sha = _sha(checkpoint_path)
    compare_state_dicts(checkpoint_path, checkpoint_path)
    arrays = _npz(bank_path)
    if set(arrays) != {"ids", "labels", "roles", "features"}:
        raise _error("backend bank NPZ 키가 다릅니다.", keys=sorted(arrays))
    ids = _resolve_ids(_strings(arrays["ids"], "ids"), prepared)
    n = len(ids)
    if n == 0:
        raise _error("메모리 배열이 비어 있습니다.")
    labels = _labels(arrays["labels"], n, "labels")
    roles = _strings(arrays["roles"], "roles")
    features = arrays["features"]
    if len(roles) != n or any(role not in ("base", "episode") for role in roles):
        raise _error("메모리 역할/샘플 수가 다릅니다.")
    if features.shape != (n, 128) or features.dtype != np.float32 or not np.isfinite(features).all():
        raise _error("메모리 특징은 유한한 float32 (N,128) 배열이어야 합니다.")
    bank = {
        "schema_version": SCHEMA_VERSION, "run_mode": config["run_mode"],
        "bank_id": "bank_" + bank_sha[:16], "feature_pipeline_id": "feature_" + checkpoint_sha[:16],
        "class_names": list(CLASS_NAMES[config["dataset_id"]]), "neighbor_policy": BACKEND_POLICY,
        "entries": [{"sample_id": sample_id, "class_id": labels[i], "role": roles[i], "feature_vector": features[i].tolist()} for i, sample_id in enumerate(ids)],
        "source_profile": prepared["metadata"].get("source_profile", "pipeline_v1"),
        "memory_selection_policy": BACKEND_POLICY,
        "source_artifacts": {"bank_sha256": bank_sha, "checkpoint_sha256": checkpoint_sha},
        "checkpoint_tensor_readable": True, "features_source_provenance_verified": False,
        "training_provenance_verified": False,
    }
    validate_memory_bank(bank, prepared["selection"], config=config, retained_only=retained_only)
    if _sha(bank_path) != bank_sha or _sha(checkpoint_path) != checkpoint_sha:
        raise _error("NPZ 또는 체크포인트가 읽는 동안 변경됐습니다.", code="CONFLICT")
    return bank


def _probabilities(array, n, name):
    np = _numpy()
    if (array.shape != (n, 10) or array.dtype.kind != "f" or not np.isfinite(array).all()
            or (array < 0).any() or (array > 1).any()
            or not np.all(np.abs(array.astype(np.float64).sum(axis=1) - 1.0) <= 1e-6)):
        raise _error("확률은 유한한 (N,10) 실수 배열이고 각 행의 합이 1이어야 합니다.", field=name)
    return array.astype(np.float64)


def _prediction_records(config, prepared, bank, path):
    np = _numpy()
    arrays = _npz(path)
    known = {prefix + "_" + suffix for prefix in COHORT_ALIASES for suffix in ("ids", "labels", *(phase + "_" + kind for phase in BACKEND_PHASES for kind in BACKEND_TYPES))}
    unknown = set(arrays) - known
    if unknown:
        raise _error("NPZ에 지원하지 않는 키/코호트가 있습니다. Holdout은 평가하지 않습니다.", keys=sorted(unknown))
    prefixes = [prefix for prefix in COHORT_ALIASES if any(key.startswith(prefix + "_") for key in arrays)]
    if not prefixes:
        raise _error("예측 NPZ에 평가 코호트가 없습니다.")
    names = [COHORT_ALIASES[prefix] for prefix in prefixes]
    if len(names) != len(set(names)):
        raise _error("episode/forget 코호트를 중복해서 지정할 수 없습니다.")
    phase = config["backend_phase"]
    context = {
        "schema_version": SCHEMA_VERSION, "run_mode": config["run_mode"],
        "experiment_id": config["experiment_id"], "model_id": config["model_id"],
        "checkpoint_id": config["checkpoint_id"], "phase": config.get("phase", phase + "_m1"),
        "step": config.get("step", 0 if phase == "before" else 1), "modality": "image",
        "class_names": list(CLASS_NAMES[config["dataset_id"]]), "memory_bank_id": bank["bank_id"],
        "feature_pipeline_id": bank["feature_pipeline_id"],
    }
    if (not isinstance(context["phase"], str) or not context["phase"].strip()
            or type(context["step"]) is not int or context["step"] < 0):
        raise _error("phase는 비어 있지 않은 문자열, step은 0 이상 정수여야 합니다.")
    records = []
    for prefix, name in zip(prefixes, names):
        required = {prefix + "_" + suffix for suffix in ("ids", "labels", *(part + "_" + kind for part in BACKEND_PHASES for kind in BACKEND_TYPES))}
        if not required <= set(arrays):
            raise _error("코호트의 ID/정답/전후 확률 키가 누락됐습니다.", cohort=prefix, missing=sorted(required - set(arrays)))
        ids = _resolve_ids(_strings(arrays[prefix + "_ids"], prefix + "_ids"), prepared)
        labels = _labels(arrays[prefix + "_labels"], len(ids), prefix + "_labels")
        if not ids:
            raise _error("평가 코호트는 비어 있을 수 없습니다.", cohort=prefix)
        for sample_id, label in zip(ids, labels):
            if prepared["labels"].get((name, sample_id)) != label:
                raise _error("예측 NPZ 정답/코호트와 A 준비 정답이 다릅니다.", code="CONFLICT", sample_id=sample_id)
        checked = {}
        for part in BACKEND_PHASES:
            checked[part] = {kind: _probabilities(arrays[f"{prefix}_{part}_{kind}"], len(ids), f"{prefix}_{part}_{kind}") for kind in BACKEND_TYPES}
            expected = .8 * checked[part]["cnn"] + .2 * checked[part]["knn"]
            if not np.all(np.abs(checked[part]["combined"] - expected) <= 1e-6):
                raise _error("backend 결합 확률식이 0.8 CNN + 0.2 kNN과 다릅니다.", cohort=prefix, phase=part)
        if not np.array_equal(checked["before"]["cnn"], checked["after"]["cnn"]):
            raise _error("M1 NPZ의 전후 CNN 확률이 다릅니다.", code="CONFLICT", cohort=prefix)
        values = checked[phase]
        for i, sample_id in enumerate(ids):
            records.append({**context, "sample_id": sample_id, "eval_set": name,
                "model_probs": values["cnn"][i].tolist(), "knn_probs": values["knn"][i].tolist(),
                "combined_probs": values["combined"][i].tolist()})
    _validate_coverage(records, prepared["labels"], prepared["sets"], config)
    _context(records, config)
    return records


def _write_jsonl(path, rows):
    try:
        with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    except FileExistsError as error:
        raise _error("기존 확률 산출물을 덮어쓰지 않습니다.", code="CONFLICT", path=str(path)) from error


def evaluate_backend(config, inputs, output_dir, on_progress=None):
    """저장된 backend M1 NPZ를 확률 전용 범위로 ID 결합 평가한다.

    필수 inputs는 preparation_dir, bank, checkpoint, predictions다. before는
    full bank, after는 retain_only bank를 요구한다. 누락된 이웃을 생성하거나
    반올림된 확률을 재정규화하지 않는다. S2-06/S2-07 완료 증거가 아니다.
    """
    started = time.perf_counter()
    config = validate_config(config, operation="evaluate")
    if config.get("backend_phase") not in BACKEND_PHASES:
        raise _error("backend_phase를 before 또는 after로 명시하세요.")
    for field in ("experiment_id", "model_id", "checkpoint_id"):
        if not isinstance(config.get(field), str) or not config[field].strip():
            raise _error("사용자 선언 실험/모델/체크포인트 ID가 필요합니다.", field=field)
    if not isinstance(inputs, dict) or any(not isinstance(inputs.get(key), (str, Path)) for key in ("preparation_dir", "bank", "checkpoint", "predictions")):
        raise _error("preparation_dir, bank, checkpoint, predictions 경로가 필요합니다.")
    prepared = _load_preparation(config, inputs["preparation_dir"])
    retained_only = config["backend_phase"] == "after"
    bank = read_backend_bank(config, inputs["preparation_dir"], inputs["bank"], checkpoint_path=inputs["checkpoint"], retained_only=retained_only)
    emit_progress(on_progress, "import_backend_bank", 1, 3, "stage")
    prediction_sha = _sha(inputs["predictions"])
    records = _prediction_records(config, prepared, bank, inputs["predictions"])
    if _sha(inputs["predictions"]) != prediction_sha:
        raise _error("예측 NPZ가 읽는 동안 변경됐습니다.", code="CONFLICT")
    requested, _ = _validate_coverage(records, prepared["labels"], prepared["sets"], config)
    metrics = calculate_metric_rows(records, prepared["labels"], config)
    emit_progress(on_progress, "calculate_backend_metrics", 2, 3, "stage")
    report = {
        "schema_version": SCHEMA_VERSION, "run_mode": config["run_mode"],
        "scope": "probability_artifact_validation", "backend_phase": config["backend_phase"],
        "memory_state": "retain_only" if retained_only else "full", "context": _context(records, config),
        "dataset_id": config["dataset_id"], "dataset_version": config["dataset_version"],
        "seed": config["seed"], "scenario": config["scenario"],
        "source_profile": prepared["metadata"].get("source_profile", "pipeline_v1"),
        "memory_selection_policy": BACKEND_POLICY, "eval_sets": requested,
        "available_cohorts": requested, "omitted_cohorts": [name for name in EVAL_SETS if name not in requested],
        "all_four_cohorts_evaluated": set(requested) == set(EVAL_SETS),
        "prediction_rows": len(records), "metric_rows": len(metrics),
        "coverage": {name: sum(row["eval_set"] == name for row in records) for name in requested},
        "probabilities_valid": True, "combination_valid": True, "labels_joined_by_id": True,
        "m1_cnn_probabilities_equal": True, "neighbor_votes_valid": None,
        "self_exclusion_valid": None, "nearest_neighbors_recomputed": False,
        "training_provenance_verified": False, "declared_context_provenance_verified": False,
        "features_source_provenance_verified": False, "checkpoint_tensor_readable": True,
        "formal_checks": {"S2-06": "BLOCKED: saved NPZ has no neighbor/query-feature evidence", "S2-07": "BLOCKED: one declared checkpoint does not prove the actual before/after model state"},
        "loss": {"name": "cross_entropy", "log_base": "e", "probability_floor": LOSS_EPSILON},
        "probability_atol": 1e-6, "rounding_or_renormalization_applied": False,
        "holdout_accessed": False, "preparation_hashes_verified": True,
        "input_sha256": {"predictions": prediction_sha, **bank["source_artifacts"],
            "preparation": file_sha256(Path(inputs["preparation_dir"]) / "data_preparation.json")},
    }
    output = prepare_output_dir(output_dir)
    paths = ("bank.json", "probability_records.jsonl", "metrics/metrics.csv", "backend_evaluation_report.json")
    ensure_new_files(output, paths)
    write_json(output / paths[0], bank)
    _write_jsonl(output / paths[1], records)
    write_csv(output / paths[2], metrics, METRIC_FIELDS)
    write_json(output / paths[3], report)
    emit_progress(on_progress, "evaluate_backend_complete", 3, 3, "stage")
    return make_result([
        {"kind": "memory_bank", "path": paths[0]}, {"kind": "probability_records", "path": paths[1]},
        {"kind": "metrics", "path": paths[2]}, {"kind": "evaluation_report", "path": paths[3]},
    ], time.perf_counter() - started, metadata={
        "scope": report["scope"], "run_mode": config["run_mode"], "eval_sets": requested,
        "backend_phase": config["backend_phase"], "nearest_neighbors_recomputed": False,
    })
