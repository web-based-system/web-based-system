"""팀 규격 v1.1의 A 작업에 공통인 검증·오류·불변 산출물 유틸리티.

Flask, DB, torch에 의존하지 않는다. C의 worker가 이 모듈을 그대로 import할
수 있으며, 로컬 CLI도 같은 예외와 RunResult(dict)를 사용한다.
"""

import csv
import hashlib
import json
import math
import re
from pathlib import Path

SCHEMA_VERSION = "1.1"
CLASS_NAMES = {
    "cifar10": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
    "svhn": [str(i) for i in range(10)],
}
FEATURE_DIM = 128
PROBABILITY_ATOL = 1e-6


class ProjectError(Exception):
    """실패를 정상 결과로 숨기지 않고 worker/CLI에 전달하는 구조화된 예외."""

    def __init__(self, code, message, details=None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = {} if details is None else details

    def to_dict(self):
        return {"code": self.code, "message": self.message, "details": self.details}


def validate_config(config, operation=None):
    """입력 dict를 복사·검증한다. 연구 수량과 허용 오차를 낮추는 옵션은 없다.

    Step 1의 기존 API 입력을 바꾸지 않고, 새 A 작업에만 이 계약을 적용한다.
    추가 키는 보존하여 C/B가 작업별 설정을 넘길 수 있게 한다.
    """
    if not isinstance(config, dict):
        raise ProjectError("INVALID_CONFIG", "config는 JSON 객체여야 합니다")
    try:
        result = json.loads(json.dumps(config, ensure_ascii=False, allow_nan=False))
    except (ValueError, TypeError) as error:
        raise ProjectError("INVALID_CONFIG", "config는 유한한 JSON 값이어야 합니다") from error
    if result.get("schema_version") != SCHEMA_VERSION:
        raise ProjectError("UNSUPPORTED_SCHEMA", 'schema_version은 "1.1"이어야 합니다')
    if result.get("run_mode") not in ("mock", "research"):
        raise ProjectError("INVALID_CONFIG", "run_mode는 mock 또는 research여야 합니다")
    dataset = result.get("dataset_id")
    if dataset not in CLASS_NAMES or result.get("dataset_version") != "v1":
        raise ProjectError("INVALID_CONFIG", "이미지 데이터셋 cifar10/svhn과 내부 버전 v1만 지원합니다")
    # bool은 int의 하위형이므로 isinstance(..., int)만으로 검사하지 않는다.
    if type(result.get("seed")) is not int or result["seed"] not in (21, 42):
        raise ProjectError("INVALID_CONFIG", "seed는 정수 21 또는 42여야 합니다")
    if result.get("scenario") not in ("S1", "S2"):
        raise ProjectError("INVALID_CONFIG", "scenario는 S1 또는 S2여야 합니다")
    if "class_names" in result and result["class_names"] != CLASS_NAMES[dataset]:
        raise ProjectError("INVALID_CONFIG", "class_names의 값과 순서가 데이터셋 규격과 다릅니다")
    result["class_names"] = list(CLASS_NAMES[dataset])
    if result.get("scenario") == "S2" and result.get("target_class", 3) != 3:
        raise ProjectError("INVALID_CONFIG", "S2의 대상 클래스는 3입니다")
    if "feature_dim" in result and result["feature_dim"] != FEATURE_DIM:
        raise ProjectError("INVALID_CONFIG", "특징 차원은 128입니다")
    if result.get("memory_state", "full") not in ("full", "retain_only"):
        raise ProjectError("INVALID_CONFIG", "memory_state는 full 또는 retain_only여야 합니다")
    # 호환 정책은 명시적으로 선택한다. 누락된 키는 기존 정책으로 해석하며
    # 기본 설정/산출물의 바이트를 바꾸지 않도록 정규화 결과에 추가하지 않는다.
    for key, choices in (
        ("source_profile", ("pipeline_v1", "lsy_step1")),
        ("memory_selection_policy", ("a_python_v1", "backend_numpy_v1")),
    ):
        if key in result and (not isinstance(result[key], str) or result[key] not in choices):
            raise ProjectError("INVALID_CONFIG", f"{key} 값이 지원되지 않습니다", {"allowed": list(choices)})
    if operation is not None and result.get("operation", operation) != operation:
        raise ProjectError("INVALID_CONFIG", f"operation은 {operation}이어야 합니다")
    if result["run_mode"] == "research" and any(key in result for key in ("memory_base_per_class", "memory_episode_count")):
        raise ProjectError("INVALID_CONFIG", "연구용 메모리 수량은 Base 클래스당 100/Episode 500으로 고정됩니다")
    return result


def sha256_json(value):
    """경로·시각을 넣지 않은 호출자 제공 객체를 정규화하여 해시한다."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_output_dir(output_dir):
    """작업 디렉터리를 만든다. C가 미리 둔 config 파일을 삭제하지 않는다."""
    root = Path(output_dir).resolve()
    if root.exists() and not root.is_dir():
        raise ProjectError("CONFLICT", "output_dir가 디렉터리가 아닙니다", {"path": str(root)})
    root.mkdir(parents=True, exist_ok=True)
    return root


def verify_artifact_hashes(root, metadata, required_names):
    """A 산출물 기록의 필수 해시가 생략되거나 소비 파일이 바뀌면 실패한다.

    Manifest 서명이나 학습 출처를 인증하는 기능은 아니다. 기록된 파일이 이후
    달라졌는지를 확인하며, CLI와 직접 worker 진입점 모두 이 함수를 호출한다.
    """
    root = Path(root).resolve()
    hashes = metadata.get("output_hashes") if isinstance(metadata, dict) else None
    if not isinstance(hashes, dict) or not set(required_names).issubset(hashes):
        raise ProjectError("INVALID_CONFIG", "준비 자료의 필수 output_hashes가 누락됐습니다", {"required": list(required_names)})
    for name, expected in hashes.items():
        if not isinstance(name, str) or not isinstance(expected, str) or re.fullmatch("[0-9a-f]{64}", expected) is None:
            raise ProjectError("INVALID_CONFIG", "준비 자료의 파일 해시 형식이 잘못됐습니다")
        relative = Path(name)
        target = (root / relative).resolve()
        if relative.is_absolute() or ".." in relative.parts or not target.is_relative_to(root):
            raise ProjectError("INVALID_CONFIG", "준비 자료의 해시 경로가 출력 폴더를 벗어납니다")
        if not target.is_file() or file_sha256(target) != expected:
            raise ProjectError("CONFLICT", "A 준비 산출물이 기록 후 변경됐습니다", {"path": name})


def ensure_new_files(output_dir, names):
    """출력 경로 이탈과 기존 산출물 덮어쓰기를 생성 전에 차단한다."""
    root = Path(output_dir).resolve()
    for name in names:
        relative = Path(name)
        target = (root / relative).resolve()
        if relative.is_absolute() or ".." in relative.parts or not target.is_relative_to(root):
            raise ProjectError("INVALID_CONFIG", "산출물은 output_dir 내부 상대 경로여야 합니다", {"path": str(name)})
        if target.exists():
            raise ProjectError("CONFLICT", "기존 산출물은 덮어쓰지 않습니다. 새 작업 폴더를 지정하세요", {"path": str(target)})


def write_json(path, value):
    """UTF-8/LF/정렬 JSON을 배타 생성한다. NaN/Infinity를 저장하지 않는다."""
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
    except FileExistsError as error:
        raise ProjectError("CONFLICT", "기존 JSON 산출물을 덮어쓸 수 없습니다", {"path": str(path)}) from error


def write_csv(path, rows, fieldnames):
    """열 순서를 고정한 UTF-8/CRLF CSV. None은 빈 셀로 기록된다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    except FileExistsError as error:
        raise ProjectError("CONFLICT", "기존 CSV 산출물을 덮어쓸 수 없습니다", {"path": str(path)}) from error


def emit_progress(callback, stage, current, total, unit="item"):
    if callback is not None:
        callback({"stage": stage, "current": current, "total": total, "unit": unit})


def make_result(artifacts, elapsed_seconds, metadata=None):
    """성공한 실제 파일만 담은 RunResult. 호출 전에 파일 생성이 끝나야 한다."""
    if not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
        raise ProjectError("INVALID_CONFIG", "실행 시간은 0 이상 유한한 초여야 합니다")
    result = {"artifacts": artifacts, "cost": {"elapsed_seconds": float(elapsed_seconds), "gradient_updates": 0}}
    if metadata is not None:
        result["metadata"] = metadata
    return result
