"""A Step3의 추가 계약. Step2 파일·함수의 의미를 변경하지 않는다.

일정·MIA 선정·모델 비교가 같은 A 준비 자료를 소비하도록 해시, ID, 출처
프로필을 공통으로 검사한다. 모델·DB·네트워크나 Holdout 정답을 읽지 않는다.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

from contracts.step2 import (
    CLASS_NAMES, ProjectError, file_sha256, sha256_json, validate_config,
    verify_artifact_hashes,
)
from data_pipeline.step2_data import SAMPLE_MAP_FIELDS, canonical_sample_id, read_strict_csv
from evaluation.step2_metrics import _read_labels

PREPARATION_FILES = (
    "sample_id_map.csv", "deletion_manifest.csv", "memory_selection.csv",
    "evaluation_labels.csv", "eval_sets.json",
)
EVAL_SETS = ("forget", "retain", "validation", "public_test")
PREDICTION_TYPES = ("model", "knn", "combined")


def error(message, **details):
    return ProjectError("INVALID_CONFIG", message, details)


def read_json(path):
    try:
        with Path(path).open(encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, UnicodeError, ValueError) as exc:
        raise error("JSON 입력을 읽을 수 없습니다.", path=str(path), reason=str(exc)) from exc


def validate_step3_config(config, operation=None):
    """공통 설정을 보존하고 새로운 필드의 허용 값·mock 경계를 검사한다.

    일정과 MIA 표본은 모든 이력에 공유하므로 history/method를 필수로 강제하지
    않는다. 실제 비교 평가 함수가 필요한 모델·Reference 문맥을 추가 검사한다.
    """
    result = validate_config(config, operation)
    # 팀 JSON 예제는 evaluation 안에 평가 정책을 둔다. 기존 A의 평평한
    # 키도 지원하되 서로 다른 값을 조용히 선택하지 않는다.
    if "evaluation" in result:
        nested = result["evaluation"]
        if not isinstance(nested, dict):
            raise error("evaluation 설정은 객체여야 합니다.")
        for key in ("reference_policy", "prediction_types", "mia_prediction_types", "extra_reference_policies"):
            if key in nested:
                if key in result and result[key] != nested[key]:
                    raise ProjectError("CONFLICT", "평가 설정의 중첩 값과 최상위 값이 다릅니다.", {"field": key})
                result[key] = nested[key]
    if result.get("operation") not in (None, "prepare_data", "build_schedule", "evaluate"):
        raise error("A Step3 operation은 prepare_data/build_schedule/evaluate입니다.")
    for key, choices in (
        ("history", ("early", "late")), ("reference_history", ("early", "late")),
        ("method", ("M0", "M1", "M2", "M3", "M4")),
        ("model_variant", ("B0", "B1", "B2", "B3")),
        ("reference_policy", ("paired_original", "paired_finetuned")),
        ("schedule_profile", ("a_python_v1", "backend_history_numpy_v1")),
        ("exposure_profile", ("a_v1", "backend_history_v1")),
    ):
        if key in result and (not isinstance(result[key], str) or result[key] not in choices):
            raise error("지원하지 않는 Step3 설정입니다.", field=key, allowed=list(choices))
    for key in ("prediction_types", "mia_prediction_types"):
        if key in result:
            value = result[key]
            if (not isinstance(value, list) or not value
                    or any(not isinstance(item, str) or item not in PREDICTION_TYPES for item in value)
                    or len(set(value)) != len(value)):
                raise error("예측 종류는 중복 없는 model/knn/combined 목록이어야 합니다.", field=key)
    if "extra_reference_policies" in result:
        policies = result["extra_reference_policies"]
        if (not isinstance(policies, list)
                or any(not isinstance(item, str) or item not in ("paired_original", "paired_finetuned") for item in policies)
                or len(set(policies)) != len(policies) or result.get("reference_policy") in policies):
            raise error("추가 Reference 정책은 기본 정책과 겹치지 않는 고유한 정책 목록이어야 합니다.")
    mock_keys = ("schedule_sizes", "mia_samples_per_class", "mia_samples_per_group")
    if result["run_mode"] == "research" and any(key in result for key in mock_keys):
        raise error("정식 Step3의 배치·MIA 표본 수는 축소하거나 재정의할 수 없습니다.")
    return result


def load_preparation(config, preparation_dir):
    """Step2의 두 출처 프로필을 그대로 읽고 비 Holdout 정답만 결합한다."""
    config = validate_step3_config(config)
    root = Path(preparation_dir).resolve()
    try:
        metadata_bytes = (root / "data_preparation.json").read_bytes()
        metadata = json.loads(metadata_bytes)
    except (OSError, UnicodeError, ValueError) as exc:
        raise error("준비 metadata를 읽을 수 없습니다.", reason=str(exc)) from exc
    metadata_sha = hashlib.sha256(metadata_bytes).hexdigest()
    if not isinstance(metadata, dict):
        raise error("준비 metadata는 객체여야 합니다.")
    for field in ("schema_version", "run_mode", "dataset_id", "dataset_version", "seed", "scenario", "class_names"):
        if metadata.get(field) != config.get(field):
            raise ProjectError("CONFLICT", "Step3 설정과 A 준비 자료가 다릅니다.", {"field": field})
    for field, default in (("source_profile", "pipeline_v1"), ("memory_selection_policy", "a_python_v1")):
        if metadata.get(field, default) != config.get(field, default):
            raise ProjectError("CONFLICT", "준비 자료의 호환 프로필이 다릅니다.", {"field": field})
    verify_artifact_hashes(root, metadata, PREPARATION_FILES)
    samples, aliases = {}, {}
    dataset, version = config["dataset_id"], config["dataset_version"]
    for row in read_strict_csv(root / "sample_id_map.csv", SAMPLE_MAP_FIELDS):
        try:
            index = int(row["source_index"])
        except ValueError as exc:
            raise error("원본 인덱스는 정수여야 합니다.") from exc
        split = row["split"]
        source = "train" if split in ("train", "validation") else "test"
        if (split not in ("train", "validation", "public_test", "holdout")
                or index < 0 or index >= 1000000 or str(index) != row["source_index"]
                or row["source_split"] != source or row["dataset_id"] != dataset or row["dataset_version"] != version):
            raise error("준비 ID의 데이터셋·분할·인덱스가 다릅니다.")
        canonical = canonical_sample_id(dataset, version, source, index)
        expected_source = (f"{dataset}-{source}-{index:05d}" if config.get("source_profile", "pipeline_v1") == "lsy_step1"
                           else f"{dataset}_{source}_{index:06d}")
        if row["sample_id"] != canonical or row["source_sample_id"] != expected_source or canonical in samples:
            raise error("준비 ID가 원본 매핑과 다르거나 중복됐습니다.")
        samples[canonical] = row
        for alias in (canonical, expected_source):
            if alias in aliases:
                raise error("준비 ID 별칭이 중복됐습니다.")
            aliases[alias] = canonical
    sets = read_json(root / "eval_sets.json")
    if not isinstance(sets, dict) or set(sets) != set(EVAL_SETS) | {"holdout"}:
        raise error("평가 집합의 이름이 A 계약과 다릅니다.")
    seen = set()
    for name, ids in sets.items():
        if (not isinstance(ids, list) or not ids or any(not isinstance(sid, str) for sid in ids)
                or len(set(ids)) != len(ids) or seen & set(ids)):
            raise error("평가 집합이 비어 있거나 ID가 중복됐습니다.", eval_set=name)
        expected_split = "train" if name in ("forget", "retain") else name
        if any(sid not in samples or samples[sid]["split"] != expected_split for sid in ids):
            raise error("평가 ID와 준비 분할이 다릅니다.", eval_set=name)
        seen.update(ids)
    if seen != set(samples):
        raise error("평가 명단이 전체 ID 매핑을 포함하지 않습니다.")
    labels = _read_labels(root / "evaluation_labels.csv", len(CLASS_NAMES[dataset]))
    for name in EVAL_SETS:
        if {sid for group, sid in labels if group == name} != set(sets[name]):
            raise error("평가 정답과 준비 명단이 다릅니다.", eval_set=name)
    deletions = read_strict_csv(root / "deletion_manifest.csv", ["sample_id", "role"])
    expected_roles = {sid: role for name, role in (("forget", "episode"), ("retain", "base")) for sid in sets[name]}
    if len(deletions) != len(expected_roles) or {r["sample_id"]: r["role"] for r in deletions} != expected_roles:
        raise error("Base/Episode 삭제 명단이 평가 집합과 다릅니다.")
    selection = read_strict_csv(root / "memory_selection.csv", ["sample_id", "class_id", "role"])
    selected = set()
    for row in selection:
        sid = row["sample_id"]
        if sid in selected or sid not in expected_roles or row["role"] != expected_roles[sid]:
            raise error("메모리 선정 ID·역할이 다릅니다.")
        name = "forget" if row["role"] == "episode" else "retain"
        if row["class_id"] != str(labels[(name, sid)]):
            raise error("메모리 선정 라벨이 정답과 다릅니다.")
        selected.add(sid)
    if not selection:
        raise error("메모리 선정 명단이 비어 있습니다.")
    if config["run_mode"] == "research":
        required = {"forget": 500, "retain": 9500, "validation": 2000, "public_test": 2000, "holdout": 500}
        if any(len(sets[name]) != count for name, count in required.items()):
            raise error("정식 Step3는 고정된 전체 분할 수량이 필요합니다.")
        for name, counts in (("validation", [200] * 10), ("public_test", [200] * 10)):
            actual = Counter(labels[(name, sid)] for sid in sets[name])
            if [actual[c] for c in range(10)] != counts:
                raise error("정식 평가 집합의 클래스 수량이 다릅니다.", eval_set=name)
        episodes = Counter(labels[("forget", sid)] for sid in sets["forget"])
        expected = [50] * 10 if config["scenario"] == "S1" else [500 if c == 3 else 0 for c in range(10)]
        train = Counter(labels[(name, sid)] for name in ("forget", "retain") for sid in sets[name])
        if [episodes[c] for c in range(10)] != expected or [train[c] for c in range(10)] != [1000] * 10:
            raise error("정식 Train/Episode 클래스 분포가 다릅니다.")
        memory_base = Counter(int(row["class_id"]) for row in selection if row["role"] == "base")
        memory_episode = {row["sample_id"] for row in selection if row["role"] == "episode"}
        if (len(selection) != 1500 or [memory_base[c] for c in range(10)] != [100] * 10
                or memory_episode != set(sets["forget"])):
            raise error("정식 준비의 메모리는 Base1000(클래스당100)+Episode전체500이어야 합니다.")
    # 검사 후 읽는 사이 파일이 바뀌어 다른 내용을 소비한 경우 성공을 반환하지
    # 않는다. metadata도 처음 파싱한 바이트에 바인딩한다.
    verify_artifact_hashes(root, metadata, PREPARATION_FILES)
    hashes = {name: file_sha256(root / name) for name in (*PREPARATION_FILES, "data_preparation.json")}
    if (hashes["data_preparation.json"] != metadata_sha
            or any(hashes[name] != metadata["output_hashes"][name] for name in PREPARATION_FILES)):
        raise ProjectError("CONFLICT", "A 준비 자료가 읽는 동안 변경됐습니다.")
    return {"root": root, "metadata": metadata, "sets": sets, "labels": labels,
            "selection": selection, "samples": samples, "aliases": aliases,
            "input_hashes": hashes, "preparation_fingerprint": sha256_json(hashes)}
