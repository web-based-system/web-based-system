"""A 담당 Step 2 산출물 검증. CNN·검색·메모리 삭제를 대신 실행하지 않는다.

입력 JSON을 검증하고 실패를 ProjectError로 전달한다. query_features가 없으면
주어진 이웃의 형식/투표만 검증하며 실제 최근접성까지 확인했다고 보고하지 않는다.
체크포인트는 tensor mapping 또는 weights_only=True로 읽을 수 있는 파일만 허용한다.
"""

from collections import Counter
from collections.abc import Mapping
import hashlib
import math
from numbers import Real
from pathlib import Path

from contracts.step2 import CLASS_NAMES, ProjectError, SCHEMA_VERSION


ATOL = 1e-6
FEATURE_DIM = 128
CLASS_COUNT = 10
EVAL_SETS = {"forget", "retain", "validation", "public_test", "holdout"}


def _require(condition, message, *, code="VALIDATION_FAILED", **details):
    if not condition:
        raise ProjectError(code, message, details)


def _text(value, field):
    _require(isinstance(value, str) and bool(value.strip()), f"{field} must be a nonempty string")
    return value


def _integer(value, field, *, csv_value=False):
    if csv_value and isinstance(value, str):
        _require(value.isdigit(), f"{field} must be an integer")
        value = int(value)
    _require(isinstance(value, int) and not isinstance(value, bool), f"{field} must be an integer")
    return value


def _number(value, field):
    _require(isinstance(value, Real) and not isinstance(value, bool), f"{field} must be a real number")
    result = float(value)
    _require(math.isfinite(result), f"{field} must be finite")
    return result


def _vector(value, field, *, probability=False):
    length = CLASS_COUNT if probability else FEATURE_DIM
    _require(isinstance(value, (list, tuple)) and len(value) == length,
             f"{field} must have {length} values")
    values = tuple(_number(item, field) for item in value)
    if probability:
        _require(all(0 <= item <= 1 for item in values), f"{field} probabilities must be in [0, 1]")
        _require(abs(math.fsum(values) - 1.0) <= ATOL, f"{field} probabilities must sum to one")
    return values


def _close(left, right):
    return all(abs(a - b) <= ATOL for a, b in zip(left, right))


def _metadata(bank, config=None):
    _require(isinstance(bank, Mapping), "Memory bank must be a JSON object")
    _require(bank.get("schema_version") == SCHEMA_VERSION, "Unsupported memory schema", code="INVALID_CONFIG")
    mode = bank.get("run_mode")
    neighbor_policy = bank.get("neighbor_policy", "distance_sample_id_v1")
    _require(neighbor_policy in ("distance_sample_id_v1", "backend_numpy_v1"),
             "Unsupported neighbor_policy", code="INVALID_CONFIG")
    _require(isinstance(mode, str) and mode in {"mock", "research"}, "run_mode must be mock or research", code="INVALID_CONFIG")
    _text(bank.get("bank_id"), "bank_id")
    _text(bank.get("feature_pipeline_id"), "feature_pipeline_id")
    names = bank.get("class_names")
    _require(isinstance(names, list) and len(names) == CLASS_COUNT,
             "class_names must contain ten class names")
    _require(all(isinstance(name, str) and name for name in names) and len(set(names)) == CLASS_COUNT,
             "class_names must be distinct nonempty strings")
    _require(any(names == expected for expected in CLASS_NAMES.values()),
             "Memory class_names must use the registered CIFAR-10 or SVHN class order", code="CONFLICT")
    if config is not None:
        _require(isinstance(config, Mapping), "config must be an object", code="INVALID_CONFIG")
        if "dataset_id" in config:
            dataset = config["dataset_id"]
            _require(isinstance(dataset, str) and dataset in CLASS_NAMES,
                     "Unknown image dataset_id", code="INVALID_CONFIG")
            _require(names == CLASS_NAMES[dataset], "Memory class order conflicts with dataset_id", code="CONFLICT")
        for field in ("schema_version", "run_mode", "class_names"):
            if field in config:
                _require(config[field] == bank[field], "Bank/config metadata conflict", code="CONFLICT", field=field)
        for field, bank_field in (("memory_bank_id", "bank_id"), ("feature_pipeline_id", "feature_pipeline_id")):
            if config.get(field) is not None:
                _require(config[field] == bank[bank_field], "Bank/config resource ID conflict", code="CONFLICT", field=field)
        if config.get("neighbor_policy") is not None:
            _require(config["neighbor_policy"] == neighbor_policy,
                     "Bank/config neighbor policy conflict", code="CONFLICT")
        for field, default in (("source_profile", "pipeline_v1"), ("memory_selection_policy", "a_python_v1")):
            _require(config.get(field, default) == bank.get(field, default),
                     "Bank/config compatibility profile conflict", code="CONFLICT", field=field)
    return mode


def _entries(bank):
    entries = bank.get("entries")
    _require(isinstance(entries, list) and entries, "Memory bank entries must be a nonempty list")
    indexed = {}
    for entry in entries:
        _require(isinstance(entry, Mapping), "Memory entry must be an object")
        sample_id = _text(entry.get("sample_id"), "sample_id")
        _require(sample_id not in indexed, "Duplicate memory sample_id", sample_id=sample_id)
        label = _integer(entry.get("class_id"), "class_id")
        _require(0 <= label < CLASS_COUNT, "class_id is outside 0..9", sample_id=sample_id)
        role = entry.get("role")
        _require(isinstance(role, str) and role in {"base", "episode"}, "Memory role must be base or episode", sample_id=sample_id)
        indexed[sample_id] = {
            "sample_id": sample_id, "class_id": label, "role": role,
            "feature_vector": _vector(entry.get("feature_vector"), "feature_vector"),
        }
    return indexed


def _selection(selection_rows):
    _require(isinstance(selection_rows, (list, tuple)) and selection_rows,
             "selection_rows must be a nonempty row list")
    indexed = {}
    for row in selection_rows:
        _require(isinstance(row, Mapping), "Selection row must be an object")
        sample_id = _text(row.get("sample_id"), "selection sample_id")
        _require(sample_id not in indexed, "Duplicate selection sample_id", sample_id=sample_id)
        label = _integer(row.get("class_id"), "selection class_id", csv_value=True)
        _require(0 <= label < CLASS_COUNT, "Selection class_id is outside 0..9")
        role = row.get("role")
        _require(isinstance(role, str) and role in {"base", "episode"}, "Selection role must be base or episode")
        indexed[sample_id] = (label, role)
    return indexed


def validate_memory_bank(bank, selection_rows, *, config=None, retained_only=False):
    """검증된 A 선택 명단과 B의 feature bank를 ID·라벨·role로 정확히 대조한다.

    research는 축소 override를 허용하지 않는다. mock은 명시된 경우에만
    memory_base_per_class/memory_episode_count 크기 계약을 검사한다.
    selection_rows는 삭제 후에도 삭제 전 전체 선택 명단을 전달한다.
    """
    mode = _metadata(bank, config)
    entries = _entries(bank)
    selected = _selection(selection_rows)
    config = config or {}
    base_counts = Counter(label for label, role in selected.values() if role == "base")
    episode_counts = Counter(label for label, role in selected.values() if role == "episode")
    base_per_class = config.get("memory_base_per_class")
    episode_count = config.get("memory_episode_count")
    if mode == "research":
        _require(not any(key in config for key in ("memory_base_per_class", "memory_episode_count")),
                 "Research memory sizes cannot be overridden", code="INVALID_CONFIG")
        base_per_class, episode_count = 100, 500
    if base_per_class is not None:
        base_per_class = _integer(base_per_class, "memory_base_per_class")
        _require(base_per_class > 0, "memory_base_per_class must be positive", code="INVALID_CONFIG")
        _require([base_counts[c] for c in range(CLASS_COUNT)] == [base_per_class] * CLASS_COUNT,
                 "Selected Base class counts do not match the declared size")
    if episode_count is not None:
        episode_count = _integer(episode_count, "memory_episode_count")
        _require(episode_count > 0, "memory_episode_count must be positive", code="INVALID_CONFIG")
        _require(sum(episode_counts.values()) == episode_count, "Selected Episode count does not match the declared size")
    scenario = config.get("scenario")
    _require(scenario is None or (isinstance(scenario, str) and scenario in {"S1", "S2"}),
             "scenario must be S1 or S2", code="INVALID_CONFIG")
    if mode == "research" and scenario is not None:
        expected = [50] * CLASS_COUNT if config["scenario"] == "S1" else [500 if c == 3 else 0 for c in range(CLASS_COUNT)]
        _require([episode_counts[c] for c in range(CLASS_COUNT)] == expected, "Episode class distribution conflicts with scenario")
    expected = {sample_id: values for sample_id, values in selected.items()
                if not retained_only or values[1] == "base"}
    _require(set(entries) == set(expected), "Memory IDs differ from A selection", code="CONFLICT",
             missing=sorted(set(expected) - set(entries)), unexpected=sorted(set(entries) - set(expected)))
    for sample_id, entry in entries.items():
        _require((entry["class_id"], entry["role"]) == expected[sample_id],
                 "Memory class/role differs from selection", code="CONFLICT", sample_id=sample_id)
    roles = Counter(entry["role"] for entry in entries.values())
    return {
        "schema_version": SCHEMA_VERSION, "run_mode": mode, "status": "pass",
        "bank_id": bank["bank_id"], "n_entries": len(entries),
        "base_count": roles["base"], "episode_count": roles["episode"],
        "base_class_counts": [base_counts[c] for c in range(CLASS_COUNT)],
        "feature_dimension": FEATURE_DIM, "selection_matches": True,
        "retained_only": bool(retained_only), "features_source_provenance_verified": False,
        "team_neighbor_policy_compatible": bank.get("neighbor_policy", "distance_sample_id_v1") == "distance_sample_id_v1",
        "scope": "artifact_contract_validation",
    }


def _cosine(left, right):
    left_scale = max(abs(x) for x in left)
    right_scale = max(abs(x) for x in right)
    # 프로젝트에 별도 정의가 없는 0벡터는 문서화한 팀 정책: 모든 상대와 거리 1.
    if left_scale == 0 or right_scale == 0:
        return 1.0
    # 먼저 최대 크기로 나누어 유한하지만 매우 큰 특징값에서도 제곱 overflow를 피한다.
    left_scaled = [x / left_scale for x in left]
    right_scaled = [x / right_scale for x in right]
    left_norm = math.sqrt(math.fsum(x * x for x in left_scaled))
    right_norm = math.sqrt(math.fsum(x * x for x in right_scaled))
    similarity = math.fsum((x / left_norm) * (y / right_norm) for x, y in zip(left_scaled, right_scaled))
    return 1.0 - max(-1.0, min(1.0, similarity))


def validate_prediction_records(records, bank, *, expected_context=None, expected_sample_ids=None, query_features=None):
    """한 예측 cohort의 스키마·확률·이웃 투표를 검사한다.

    expected_context는 비교할 필드의 부분 dict다. expected_sample_ids는 전체
    records의 정확한 ID 집합이다. 쿼리 특징을 제공해야 전체 bank와의 최근접성을
    다시 계산한다. 특징이 없으면 이웃 ID가 실제 최단거리인지 증명하지 않는다.
    """
    mode = _metadata(bank)
    entries = _entries(bank)
    neighbor_policy = bank.get("neighbor_policy", "distance_sample_id_v1")
    bank_order = {sample_id: index for index, sample_id in enumerate(entries)}
    backend_index = None
    if neighbor_policy == "backend_numpy_v1" and query_features is not None:
        from .step2_neighbors import BackendNeighborIndex
        backend_index = BackendNeighborIndex(bank)
    _require(isinstance(records, (list, tuple)) and records, "Prediction records must be a nonempty list")
    _require(expected_context is None or isinstance(expected_context, Mapping), "expected_context must be an object", code="INVALID_CONFIG")
    _require(query_features is None or isinstance(query_features, Mapping), "query_features must map IDs to vectors", code="INVALID_CONFIG")
    seen = set()
    common = None
    context_fields = ("experiment_id", "model_id", "checkpoint_id", "phase", "step")
    for record in records:
        _require(isinstance(record, Mapping), "Prediction record must be an object")
        _require(record.get("schema_version") == SCHEMA_VERSION and record.get("run_mode") == mode,
                 "Prediction schema/run_mode conflict", code="CONFLICT")
        sample_id = _text(record.get("sample_id"), "prediction sample_id")
        _require(sample_id not in seen, "Duplicate prediction sample_id", sample_id=sample_id)
        seen.add(sample_id)
        for field in ("experiment_id", "model_id", "checkpoint_id", "phase"):
            _text(record.get(field), field)
        step = _integer(record.get("step"), "step")
        _require(step >= 0, "step must be nonnegative")
        _require(record.get("modality") == "image", "Step 2 image validator requires modality=image")
        _require(isinstance(record.get("eval_set"), str) and record["eval_set"] in EVAL_SETS, "Invalid eval_set")
        _require(record.get("class_names") == bank["class_names"], "Prediction class order conflicts with bank", code="CONFLICT")
        _require(record.get("memory_bank_id") == bank["bank_id"], "Prediction memory bank conflict", code="CONFLICT")
        _require(record.get("feature_pipeline_id") == bank["feature_pipeline_id"], "Prediction feature pipeline conflict", code="CONFLICT")
        context = tuple(record[field] for field in context_fields)
        if common is None:
            common = context
        _require(context == common, "Prediction file mixes model/checkpoint/experiment contexts", code="CONFLICT")
        for field, value in (expected_context or {}).items():
            _require(field in record and record[field] == value, "Unexpected prediction context", code="CONFLICT", field=field)
        model = _vector(record.get("model_probs"), "model_probs", probability=True)
        knn = _vector(record.get("knn_probs"), "knn_probs", probability=True)
        combined = _vector(record.get("combined_probs"), "combined_probs", probability=True)
        _require(_close(combined, [0.8 * a + 0.2 * b for a, b in zip(model, knn)]), "Combined probability formula mismatch", sample_id=sample_id)
        if "cnn_probs" in record:
            cnn = _vector(record["cnn_probs"], "cnn_probs", probability=True)
            _require(_close(cnn, model), "cnn_probs differs from model_probs", sample_id=sample_id)
        neighbors = record.get("neighbor_ids")
        distances = record.get("neighbor_distances")
        _require(isinstance(neighbors, list) and isinstance(distances, list), "Neighbor IDs/distances must be lists")
        available = len(entries) - (sample_id in entries)
        count = min(5, available)
        _require(count > 0, "No eligible neighbors remain after self exclusion")
        _require(len(neighbors) == len(distances) == count, "Incorrect neighbor count", sample_id=sample_id)
        _require(all(isinstance(item, str) for item in neighbors) and len(set(neighbors)) == len(neighbors), "Duplicate/invalid neighbor ID")
        _require(sample_id not in neighbors, "Self sample must be excluded from neighbors", sample_id=sample_id)
        _require(all(item in entries for item in neighbors), "Neighbor not in referenced bank", sample_id=sample_id)
        distances = [_number(item, "neighbor_distance") for item in distances]
        _require(all(-ATOL <= item <= 2 + ATOL for item in distances), "Cosine distance outside [0, 2]")
        pairs = list(zip(distances, neighbors))
        sort_key = (lambda pair: (pair[0], bank_order[pair[1]])) if neighbor_policy == "backend_numpy_v1" else None
        _require(pairs == sorted(pairs, key=sort_key),
                 "Neighbors must follow the bank's declared distance/tie policy")
        votes = Counter(entries[item]["class_id"] for item in neighbors)
        _require(_close(knn, [votes[c] / count for c in range(CLASS_COUNT)]), "knn_probs differs from uniform neighbor vote")
        if query_features is not None:
            _require(sample_id in query_features, "Missing query feature", sample_id=sample_id)
            query = _vector(query_features[sample_id], "query_feature")
            if backend_index is not None:
                nearest_ids, nearest_distances, _ = backend_index.query(query, sample_id)
            else:
                nearest = sorted((_cosine(query, entry["feature_vector"]), other_id)
                                 for other_id, entry in entries.items() if other_id != sample_id)[:count]
                nearest_ids = [other_id for _, other_id in nearest]
                nearest_distances = [distance for distance, _ in nearest]
            _require(neighbors == nearest_ids, "Reported neighbors are not nearest", sample_id=sample_id)
            _require(_close(distances, nearest_distances), "Reported cosine distances differ from recomputation", sample_id=sample_id)
    if expected_sample_ids is not None:
        _require(isinstance(expected_sample_ids, (list, tuple, set, frozenset)), "expected_sample_ids must be an ID collection", code="INVALID_CONFIG")
        _require(all(isinstance(item, str) and item for item in expected_sample_ids), "Invalid expected sample ID", code="INVALID_CONFIG")
        expected = set(expected_sample_ids)
        _require(len(expected) == len(expected_sample_ids), "Expected sample IDs contain duplicates", code="INVALID_CONFIG")
        _require(seen == expected, "Prediction sample coverage mismatch", code="CONFLICT", missing=sorted(expected - seen), unexpected=sorted(seen - expected))
    return {
        "schema_version": SCHEMA_VERSION, "run_mode": mode, "status": "pass",
        "n_records": len(records), "bank_id": bank["bank_id"],
        "probabilities_valid": True, "combination_valid": True,
        "self_exclusion_valid": True, "neighbor_votes_valid": True,
        "nearest_neighbors_recomputed": query_features is not None,
        "zero_vector_cosine_policy": "distance_one",
        "neighbor_policy": neighbor_policy,
        "team_neighbor_policy_compatible": neighbor_policy == "distance_sample_id_v1",
        "scope": "artifact_contract_validation",
    }


def _load_state_dict(value):
    try:
        import torch
    except ImportError as error:
        raise ProjectError("DEPENDENCY_MISSING", "PyTorch is required for CNN state_dict comparison", {}) from error
    if isinstance(value, (str, Path)):
        path = Path(value)
        _require(path.is_file(), "Checkpoint file does not exist", code="INVALID_CONFIG", path=str(path))
        try:
            value = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as error:
            raise ProjectError("VALIDATION_FAILED", "Checkpoint cannot be read with the safe tensor loader; supply a tensor-only state_dict", {"path": str(path), "reason": str(error)}) from error
    _require(isinstance(value, Mapping), "Checkpoint must contain a state_dict mapping")
    if "state_dict" in value:
        value = value["state_dict"]
    elif "model_state_dict" in value:
        value = value["model_state_dict"]
    _require(isinstance(value, Mapping) and value, "state_dict must be a nonempty mapping")
    for name, tensor in value.items():
        _text(name, "state_dict key")
        _require(isinstance(tensor, torch.Tensor), "state_dict value is not a tensor", key=name)
        _require(tensor.layout == torch.strided and not tensor.is_quantized,
                 "Only dense non-quantized CNN tensors are supported", key=name)
        if tensor.is_floating_point() or tensor.is_complex():
            _require(torch.isfinite(tensor).all().item(),
                     "CNN state_dict contains NaN or Infinity", key=name)
    return torch, value


def _state_fingerprint(state):
    import torch
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        header = repr((name, str(tensor.dtype), tuple(tensor.shape))).encode("utf-8")
        payload = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def compare_state_dicts(before_checkpoint, after_checkpoint):
    """가중치/버퍼의 키·shape·dtype·tensor 값을 비교하며 파일 포맷 해시는 쓰지 않는다."""
    torch, before = _load_state_dict(before_checkpoint)
    _, after = _load_state_dict(after_checkpoint)
    _require(set(before) == set(after), "CNN state_dict keys changed", code="CONFLICT")
    for name in sorted(before):
        left, right = before[name], after[name]
        _require(left.shape == right.shape and left.dtype == right.dtype,
                 "CNN tensor shape/dtype changed", code="CONFLICT", key=name)
        _require(torch.equal(left.detach().cpu(), right.detach().cpu()),
                 "CNN tensor values changed during M1", code="CONFLICT", key=name)
    return {"status": "pass", "state_dict_equal": True, "n_tensors": len(before),
            "before_state_sha256": _state_fingerprint(before), "after_state_sha256": _state_fingerprint(after)}


def validate_m1(before_bank, after_bank, selection_rows, before_predictions, after_predictions,
                before_checkpoint, after_checkpoint, *, config=None,
                before_query_features=None, after_query_features=None):
    """M1 산출물을 검증한다. 원본 bank·예측·체크포인트를 수정하지 않는다.

    config.memory_bank_id는 삭제 전 입력 bank를 뜻한다. 명시적인
    before_memory_bank_id/after_memory_bank_id로 각 스냅샷을 지정할 수 있다.
    전역 feature_pipeline_id는 삭제 전후 모두 고정한다.

    선택적 query_features는 sample_id->128-vector mapping 두 개를 함께
    제공한다. 이때 예측 ID 전체와 정확히 일치해야 하며, 두 query는 ATOL
    이내로 같아야 한다. 전후 bank의 최근접성을 각각 재검산하지만 실제
    고정 Base CNN의 학습 출처를 인증하는 기능은 아니다. 생략 시 기존처럼
    주어진 이웃의 형식/투표만 검사하고 최근접성을 확인했다고 보고하지 않는다.
    """
    _require(config is None or isinstance(config, Mapping), "config must be an object", code="INVALID_CONFIG")
    before_config = dict(config or {})
    after_config = dict(config or {})
    if before_config.get("before_memory_bank_id") is not None:
        before_config["memory_bank_id"] = before_config["before_memory_bank_id"]
    after_config.pop("memory_bank_id", None)
    if after_config.get("after_memory_bank_id") is not None:
        after_config["memory_bank_id"] = after_config["after_memory_bank_id"]
    before_report = validate_memory_bank(before_bank, selection_rows, config=before_config)
    after_report = validate_memory_bank(after_bank, selection_rows, config=after_config, retained_only=True)
    _require(before_bank["bank_id"] != after_bank["bank_id"], "M1 requires a new bank_id", code="CONFLICT")
    for field in ("schema_version", "run_mode", "feature_pipeline_id", "class_names"):
        _require(before_bank[field] == after_bank[field], "M1 changed frozen metadata", code="CONFLICT", field=field)
    _require(before_bank.get("neighbor_policy", "distance_sample_id_v1") == after_bank.get("neighbor_policy", "distance_sample_id_v1"),
             "M1 changed neighbor policy", code="CONFLICT")
    queries_supplied = before_query_features is not None or after_query_features is not None
    if queries_supplied:
        _require(before_query_features is not None and after_query_features is not None,
                 "M1 nearest-neighbor validation requires both query snapshots", code="INVALID_CONFIG")
        for values in (before_query_features, after_query_features):
            _require(isinstance(values, Mapping), "M1 query features must map sample IDs to vectors", code="INVALID_CONFIG")
            _require(all(isinstance(key, str) and key.strip() for key in values),
                     "M1 query feature keys must be nonempty sample IDs", code="INVALID_CONFIG")
    before_entries, after_entries = _entries(before_bank), _entries(after_bank)
    for sample_id, entry in after_entries.items():
        _require(entry == before_entries[sample_id], "M1 changed retained Base features/metadata", code="CONFLICT", sample_id=sample_id)
    pre_predictions = validate_prediction_records(before_predictions, before_bank,
                                                   query_features=before_query_features)
    ids = [row["sample_id"] for row in before_predictions]
    post_predictions = validate_prediction_records(after_predictions, after_bank, expected_sample_ids=ids,
                                                    query_features=after_query_features)
    if queries_supplied:
        expected = set(ids)
        for phase, values in (("before", before_query_features), ("after", after_query_features)):
            _require(set(values) == expected, "M1 query feature coverage differs from prediction coverage", code="CONFLICT",
                     phase=phase, missing=sorted(expected - set(values)), unexpected=sorted(set(values) - expected))
        for sample_id in ids:
            before_query = _vector(before_query_features[sample_id], "before_query_feature")
            after_query = _vector(after_query_features[sample_id], "after_query_feature")
            _require(_close(before_query, after_query), "M1 changed frozen query features", code="CONFLICT", sample_id=sample_id)
    before_by_id = {row["sample_id"]: row for row in before_predictions}
    for row in after_predictions:
        previous = before_by_id[row["sample_id"]]
        _require(row["eval_set"] == previous["eval_set"], "M1 evaluation cohort changed", code="CONFLICT")
        _require(_close(row["model_probs"], previous["model_probs"]), "M1 changed CNN probabilities", code="CONFLICT", sample_id=row["sample_id"])
    state = compare_state_dicts(before_checkpoint, after_checkpoint)
    return {
        "schema_version": SCHEMA_VERSION, "run_mode": before_bank["run_mode"], "status": "pass",
        "before_bank": before_report, "after_bank": after_report,
        "before_predictions": pre_predictions, "after_predictions": post_predictions,
        "cnn_state": state, "retained_features_unchanged": True,
        "model_probabilities_unchanged": True,
        "nearest_neighbors_recomputed": queries_supplied,
        "query_features_unchanged": True if queries_supplied else None,
        "query_feature_atol": ATOL if queries_supplied else None,
        "team_neighbor_policy_compatible": before_bank.get("neighbor_policy", "distance_sample_id_v1") == "distance_sample_id_v1",
        "scope": "artifact_contract_validation",
    }
