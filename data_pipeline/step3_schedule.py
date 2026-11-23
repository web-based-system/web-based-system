"""A Step3의 재현 가능한 배치 계획과 B가 기록한 실제 노출의 대조.

모델 학습·체크포인트·실제 노출 로그를 대신 생성하지 않는다. B는 batch_schedule의
계획을 읽어 각 배치를 실행한 뒤 exposure_log.csv를 기록하고 A가 그 파일을 검사한다.
"""

import csv
import json
import random
import re
import time
import zipfile
from collections import Counter
from pathlib import Path

from contracts.step2 import (
    ProjectError, SCHEMA_VERSION, emit_progress, ensure_new_files, file_sha256,
    make_result, prepare_output_dir, sha256_json, write_json,
)
from contracts.step3 import load_preparation, validate_step3_config


DEFAULT_SIZES = {"batch_size": 50, "core_batches": 160, "fill_batches": 40,
                 "episode_repeats": 4, "finetune_batches": 50}
SCHEDULE_NAMES = ("early", "late", "reference_early", "reference_late", "replay_early", "replay_late", "finetune")
GROUP_ROLES = {"B_core": "base", "B_fill": "base", "E": "episode", "FT": "base"}
EXPOSURE_FIELDS = ["step", "batch_position", "sample_id", "role"]
POLICY = "base_cover_then_overlap_v1"
BACKEND_PROFILE = "backend_history_numpy_v1"
BACKEND_EXPOSURE_FIELDS = ["condition", "step", "batch_set", "position", "sample_id"]
BACKEND_CONDITIONS = {"early": "early", "late": "late", "r_early": "reference_early", "r_late": "reference_late"}


def _fail(message, *, code="INVALID_CONFIG", **details):
    raise ProjectError(code, message, details)


def _digest(path):
    try:
        return file_sha256(path)
    except OSError as error:
        raise ProjectError("INVALID_CONFIG", "일정 검사의 입력 파일을 읽을 수 없습니다", {"path": str(path), "reason": str(error)}) from error


def _json_digest(value):
    try:
        return sha256_json(value)
    except (TypeError, ValueError) as error:
        raise ProjectError("INVALID_CONFIG", "일정에는 유한한 JSON 값만 사용할 수 있습니다") from error


def _rng(seed, purpose):
    # 목적을 분리해 FT나 Episode 생성 코드가 다른 묶음의 난수 순서를 바꾸지 않는다.
    material = {"seed": seed, "purpose": purpose, "policy": POLICY}
    return random.Random(int(sha256_json(material), 16))


def _sizes(config, n_base, n_episode):
    overrides = config.get("schedule_sizes")
    if config["run_mode"] == "research" and "schedule_sizes" in config:
        _fail("연구 일정의 배치 수·크기·Episode 반복은 변경할 수 없습니다")
    sizes = dict(DEFAULT_SIZES)
    if "schedule_sizes" in config:
        if not isinstance(overrides, dict) or not overrides or set(overrides) - set(DEFAULT_SIZES):
            _fail("mock schedule_sizes는 지원하는 크기 키의 객체여야 합니다", allowed=list(DEFAULT_SIZES))
        sizes.update(overrides)
    if any(type(value) is not int or value <= 0 for value in sizes.values()):
        _fail("일정 크기는 양의 정수여야 합니다")
    if config["run_mode"] == "research" and (n_base, n_episode) != (9500, 500):
        _fail("연구 일정은 Base9500/Episode500이 필요합니다")
    batch = sizes["batch_size"]
    core, fill = sizes["core_batches"] * batch, sizes["fill_batches"] * batch
    # 두 Base 묶음 각각 중복 없이 Base 전체를 덮되 교집합만 허용한다.
    overlap = core + fill - n_base
    if not n_episode or n_episode < batch or n_episode * sizes["episode_repeats"] % batch:
        _fail("Episode는 배치 크기 이상이고 반복 노출 수가 완전한 배치로 나뉘어야 합니다")
    episode_steps = n_episode * sizes["episode_repeats"] // batch
    if sizes["fill_batches"] != episode_steps:
        _fail("Reference의 B_fill과 Original의 E는 같은 Step 수여야 합니다")
    if n_base < max(core, fill) or overlap < 0 or overlap > core:
        _fail("Base 전체 피복·묶음 내 고유성을 만족하지 않는 일정 크기입니다")
    if sizes["finetune_batches"] * batch > n_base:
        _fail("FT 묶음은 Base에서 중복 없이 만들 수 있어야 합니다")
    return sizes


def _chunks(values, size):
    return [values[start:start + size] for start in range(0, len(values), size)]


def _plan(groups, names, start_step=1):
    sequence = [(name, index) for name in names for index in range(len(groups[name]))]
    return [{"step": start_step + offset, "batch_group": group, "batch_index": index}
            for offset, (group, index) in enumerate(sequence)]


def _make_groups(config, base, episode):
    base, episode = sorted(base), sorted(episode)
    sizes = _sizes(config, len(base), len(episode))
    if config.get("schedule_profile", "a_python_v1") == BACKEND_PROFILE:
        return _make_backend_groups(config, base, episode, sizes), sizes
    batch = sizes["batch_size"]
    base_rng = _rng(config["seed"], "base_core_fill")
    base_rng.shuffle(base)
    core_count = sizes["core_batches"] * batch
    core = base[:core_count]
    fill = base[core_count:] + base_rng.sample(core, sizes["fill_batches"] * batch - len(base[core_count:]))
    base_rng.shuffle(fill)
    episode_rng = _rng(config["seed"], "episode_passes")
    exposures = []
    for _ in range(sizes["episode_repeats"]):
        shuffled = episode[:]
        episode_rng.shuffle(shuffled)
        exposures.extend(shuffled)
    # Episode의 한 pass 경계가 batch 경계와 겹치지 않는 축소 mock에서는
    # 경계 배치에 같은 ID가 생길 수 있다. 묵시적 중복 대신 입력 크기를 거부한다.
    if len(episode) % batch:
        _fail("한 Episode 순회가 완전한 배치로 나뉘어야 합니다")
    ft = _rng(config["seed"], "paired_finetune").sample(sorted(base), sizes["finetune_batches"] * batch)
    groups = {"B_core": _chunks(core, batch), "B_fill": _chunks(fill, batch),
              "E": _chunks(exposures, batch), "FT": _chunks(ft, batch)}
    return groups, sizes


def _make_backend_groups(config, base, episode, sizes):
    """backend/history.make_batches와 같은 단일 NumPy RNG 소비 순서.

    source/canonical 변환은 같은 ID 명단의 별칭만 바꾼다. 그룹 안의 위치와
    난수 순서는 유지하며 원래 A의 목적별 Python RNG를 대신 선택하지 않는다.
    """
    try:
        import numpy as np
    except ImportError as error:
        raise ProjectError("DEPENDENCY_MISSING", "backend 일정에는 numpy가 필요합니다") from error
    batch = sizes["batch_size"]
    if len(episode) % batch:
        _fail("한 Episode 순회가 완전한 배치로 나뉘어야 합니다")
    rng = np.random.default_rng(config["seed"])
    original_base = np.array(sorted(base))
    original_episode = np.array(sorted(episode))
    perm = rng.permutation(original_base)
    core_count = sizes["core_batches"] * batch
    fill_count = sizes["fill_batches"] * batch
    core, rest = perm[:core_count], perm[core_count:]
    if len(rest) < fill_count:
        rest = np.concatenate([rest, rng.choice(core, fill_count - len(rest), replace=False)])
    fill = rng.permutation(rest[:fill_count])
    e = np.concatenate([rng.permutation(original_episode) for _ in range(sizes["episode_repeats"])])
    ft = rng.choice(original_base, sizes["finetune_batches"] * batch,
                    replace=len(original_base) < sizes["finetune_batches"] * batch)
    return {"B_core": core.reshape(-1, batch).tolist(), "B_fill": fill.reshape(-1, batch).tolist(),
            "E": e.reshape(-1, batch).tolist(), "FT": ft.reshape(-1, batch).tolist()}


def _make_plans(groups, sizes):
    return {
        "early": _plan(groups, ("E", "B_core")),
        "late": _plan(groups, ("B_core", "E")),
        "reference_early": _plan(groups, ("B_fill", "B_core")),
        "reference_late": _plan(groups, ("B_core", "B_fill")),
        "replay_early": _plan(groups, ("B_fill", "B_core")),
        "replay_late": _plan(groups, ("B_fill",), sizes["core_batches"] + 1),
        "finetune": _plan(groups, ("FT",)),
    }


def _checkpoint_policy(config, groups, plans, sizes):
    total = len(plans["early"])
    # 현 backend는 run_mode=mock이어도 기본 추가 학습 200Step과 동일한
    # CHECKPOINT_STEPS를 쓴다. A의 기존 축소 mock 저장 규칙은 유지한다.
    backend_full = config.get("schedule_profile") == BACKEND_PROFILE and sizes == DEFAULT_SIZES
    checkpoints = [0, 40, 100, 160, 200] if config["run_mode"] == "research" or backend_full else sorted({0, len(groups["E"]), len(groups["B_core"]), total})
    by_plan = {name: checkpoints for name in ("early", "late", "reference_early", "reference_late", "replay_early")}
    by_plan.update({"replay_late": [sizes["core_batches"], sizes["core_batches"] + sizes["fill_batches"]], "finetune": [0, sizes["finetune_batches"]]})
    return checkpoints, by_plan


def _make_schedule(config, prepared):
    groups, sizes = _make_groups(config, prepared["sets"]["retain"], prepared["sets"]["forget"])
    plans = _make_plans(groups, sizes)
    checkpoints, plan_checkpoints = _checkpoint_policy(config, groups, plans, sizes)
    core = {sid for batch in groups["B_core"] for sid in batch}
    fill = {sid for batch in groups["B_fill"] for sid in batch}
    metadata = prepared["metadata"]
    conditions = {key: config[key] for key in ("schema_version", "run_mode", "dataset_id", "dataset_version", "seed", "scenario", "class_names")}
    conditions.update({"source_profile": config.get("source_profile", "pipeline_v1"),
                       "memory_selection_policy": config.get("memory_selection_policy", "a_python_v1")})
    if "schedule_profile" in config:
        conditions["schedule_profile"] = config["schedule_profile"]
    payload = {
        "schema_version": SCHEMA_VERSION, "artifact_type": "batch_schedule", "run_mode": config["run_mode"],
        "conditions": conditions, "split_id": metadata["split_id"], "deletion_request_id": metadata["deletion_request_id"],
        "preparation_sha256": _digest(prepared["root"] / "data_preparation.json"),
        "input_hashes": prepared["input_hashes"], "sizes": sizes,
        "sampling_policy": {"name": POLICY, "base_cover": "all Base IDs", "base_group_duplicate_policy": "unique within each group; overlap between groups",
                            "base_group_overlap": len(set(core) & set(fill)), "base_policy_is_implementation_choice": True,
                            "rng": "python.random.Random; SHA256 seed/purpose/policy domain-separated integer seed",
                            "episode_policy": "independent complete shuffled passes", "ft_policy": "single paired Base sample without replacement"},
        "groups": groups, "plans": plans, "checkpoint_steps": checkpoints,
        "plan_checkpoint_steps": plan_checkpoints,
        "group_sha256": {name: sha256_json(value) for name, value in groups.items()},
        "plan_sha256": {name: sha256_json(value) for name, value in plans.items()},
        "training_execution_provenance_verified": False,
        "scope": "planned_batch_contract; actual training must emit a separate exposure_log.csv",
        "holdout_accessed": False,
    }
    if config.get("schedule_profile", "a_python_v1") == BACKEND_PROFILE:
        payload["sampling_policy"] = {**payload["sampling_policy"], "name": BACKEND_PROFILE,
                                      "rng": "numpy.random.default_rng(seed); one shared RNG in backend make_batches order",
                                      "source_group_aliases": {"retain": "FT"}}
    payload["schedule_sha256"] = sha256_json(payload)
    return payload


def _verify_structure(schedule):
    if not isinstance(schedule, dict) or schedule.get("schema_version") != SCHEMA_VERSION or schedule.get("artifact_type") != "batch_schedule":
        _fail("지원하지 않는 배치 일정 객체입니다")
    if schedule.get("run_mode") not in ("mock", "research"):
        _fail("일정 run_mode가 잘못됐습니다")
    digest = schedule.get("schedule_sha256")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest) or _json_digest({key: value for key, value in schedule.items() if key != "schedule_sha256"}) != digest:
        _fail("배치 일정의 내용 해시가 다릅니다", code="CONFLICT")
    sizes = schedule.get("sizes")
    groups, plans = schedule.get("groups"), schedule.get("plans")
    if not isinstance(sizes, dict) or set(sizes) != set(DEFAULT_SIZES) or any(type(v) is not int or v <= 0 for v in sizes.values()):
        _fail("일정 sizes가 잘못됐습니다")
    if not isinstance(groups, dict) or set(groups) != set(GROUP_ROLES) or not isinstance(plans, dict) or set(plans) != set(SCHEDULE_NAMES):
        _fail("일정 묶음/계획 이름이 잘못됐습니다")
    for name, batches in groups.items():
        if not isinstance(batches, list) or not batches:
            _fail("배치 묶음이 비어 있습니다")
        for ids in batches:
            if (not isinstance(ids, list) or len(ids) != sizes["batch_size"]
                    or any(not isinstance(sid, str) or not sid for sid in ids) or len(set(ids)) != len(ids)):
                _fail("배치의 크기·ID·고유성이 잘못됐습니다")
        if not isinstance(schedule.get("group_sha256"), dict) or schedule["group_sha256"].get(name) != sha256_json(batches):
            _fail("배치 묶음의 해시가 다릅니다", code="CONFLICT")
    for name, plan in plans.items():
        if not isinstance(plan, list) or not plan:
            _fail("실행 계획이 비어 있습니다")
        previous = 0
        for entry in plan:
            if not isinstance(entry, dict) or set(entry) != {"step", "batch_group", "batch_index"}:
                _fail("실행 계획 행의 필드가 다릅니다")
            step, group, index = entry["step"], entry["batch_group"], entry["batch_index"]
            if (type(step) is not int or step <= previous or step < 1 or not isinstance(group, str) or group not in groups
                    or type(index) is not int or not 0 <= index < len(groups[group])):
                _fail("실행 계획의 Step·묶음·배치 위치가 잘못됐습니다")
            previous = step
        if not isinstance(schedule.get("plan_sha256"), dict) or schedule["plan_sha256"].get(name) != sha256_json(plan):
            _fail("실행 계획의 해시가 다릅니다", code="CONFLICT")
    # 자기 해시는 기록 변경을 탐지할 뿐 의미가 맞다는 증명은 아니다.
    # 재해시한 잘못된 Reference 연결이나 mock→research 변경도 차단한다.
    conditions = schedule.get("conditions")
    if not isinstance(conditions, dict):
        _fail("일정 조건 객체가 없습니다")
    config = validate_step3_config(conditions)
    if config["run_mode"] != schedule["run_mode"] or conditions.get("class_names") != config["class_names"]:
        _fail("일정 조건의 mode·클래스 순서가 다릅니다", code="CONFLICT")
    if config["run_mode"] == "research" and sizes != DEFAULT_SIZES:
        _fail("연구 일정의 크기는 고정값이어야 합니다")
    canonical = re.compile(re.escape(config["dataset_id"] + "_" + config["dataset_version"] + "_train_") + r"[0-9]{6}")
    if any(canonical.fullmatch(sid) is None for batches in groups.values() for batch in batches for sid in batch):
        _fail("일정은 해당 데이터셋의 canonical Train 원본 ID만 포함해야 합니다")
    core = [sid for batch in groups["B_core"] for sid in batch]
    fill = [sid for batch in groups["B_fill"] for sid in batch]
    episode = [sid for batch in groups["E"] for sid in batch]
    ft = [sid for batch in groups["FT"] for sid in batch]
    base_ids, episode_ids = set(core) | set(fill), set(episode)
    if (len(set(core)) != len(core) or len(set(fill)) != len(fill) or len(set(ft)) != len(ft)
            or base_ids & episode_ids or not set(ft) <= base_ids):
        _fail("Base/Episode/FT의 역할·고유성·소속이 잘못됐습니다")
    if set(Counter(episode).values()) != {sizes["episode_repeats"]}:
        _fail("Episode의 모든 ID는 정해진 횟수만큼 노출돼야 합니다")
    group_config = dict(config)
    if config["run_mode"] == "mock":
        group_config["schedule_sizes"] = sizes
    expected_groups, expected_sizes = _make_groups(group_config, base_ids, episode_ids)
    if sizes != expected_sizes or groups != expected_groups:
        _fail("묶음 수량·내부 순서가 명시한 시드·선정 정책과 다릅니다", code="CONFLICT")
    expected_plans = _make_plans(expected_groups, sizes)
    if plans != expected_plans:
        _fail("Original/Reference/Replay/FT의 정확한 묶음 연결·Step이 다릅니다", code="CONFLICT")
    expected_checkpoints, expected_plan_checkpoints = _checkpoint_policy(config, groups, plans, sizes)
    if schedule.get("checkpoint_steps") != expected_checkpoints or schedule.get("plan_checkpoint_steps") != expected_plan_checkpoints:
        _fail("계획별 체크포인트 저장 시점이 다릅니다", code="CONFLICT")
    policy = schedule.get("sampling_policy")
    expected_policy = BACKEND_PROFILE if config.get("schedule_profile", "a_python_v1") == BACKEND_PROFILE else POLICY
    if (not isinstance(policy, dict) or policy.get("name") != expected_policy
            or policy.get("base_group_overlap") != len(set(core) & set(fill))
            or policy.get("base_policy_is_implementation_choice") is not True):
        _fail("일정의 Base 선정 정책·교집합 기록이 다릅니다")
    if schedule.get("training_execution_provenance_verified") is not False or schedule.get("holdout_accessed") is not False:
        _fail("계획만으로 실제 학습 실행·Holdout 접근을 주장할 수 없습니다")
    return schedule


def load_schedule(path):
    """해시/기본 구조가 맞는 계획을 읽는다. 출처 대조는 validate_exposure가 맡는다."""
    try:
        with Path(path).open(encoding="utf-8") as stream:
            schedule = json.load(stream)
    except (OSError, UnicodeError, ValueError) as error:
        raise ProjectError("INVALID_CONFIG", "배치 일정 JSON을 읽을 수 없습니다", {"reason": str(error)}) from error
    return _verify_structure(schedule)


def iter_plan_rows(schedule, schedule_name):
    """B의 배치 소비를 위한 계획 행. 반환값 자체는 실제 노출의 증거가 아니다."""
    _verify_structure(schedule)
    if schedule_name not in SCHEDULE_NAMES:
        _fail("지원하지 않는 schedule_name입니다", allowed=list(SCHEDULE_NAMES))
    for entry in schedule["plans"][schedule_name]:
        for position, sample_id in enumerate(schedule["groups"][entry["batch_group"]][entry["batch_index"]]):
            yield {"step": entry["step"], "batch_position": position, "sample_id": sample_id,
                   "role": GROUP_ROLES[entry["batch_group"]]}


def build_schedule(config, inputs, output_dir, on_progress=None):
    """같은 B_core/B_fill/E 묶음을 공유하는 Original/Reference/FT/Replay 계획."""
    started = time.perf_counter()
    config = validate_step3_config(config, operation="build_schedule")
    if not isinstance(inputs, dict) or not isinstance(inputs.get("preparation_dir"), (str, Path)):
        _fail("inputs.preparation_dir이 필요합니다")
    prepared = load_preparation(config, inputs["preparation_dir"])
    schedule = _make_schedule(config, prepared)
    _verify_structure(schedule)
    return _save_schedule(config, prepared, schedule, output_dir, started, on_progress)


def _save_schedule(config, prepared, schedule, output_dir, started, on_progress=None):
    """빌드와 NPZ 가져오기가 동일한 canonical 일정 파일을 기록한다."""
    emit_progress(on_progress, "build_schedule", 1, 1, "schedule")
    output = prepare_output_dir(output_dir)
    names = ["schedules/batch_schedule.json", "schedules/schedule_report.json"]
    ensure_new_files(output, names)
    write_json(output / names[0], schedule)
    report = {
        "schema_version": SCHEMA_VERSION, "run_mode": config["run_mode"], "schedule_sha256": schedule["schedule_sha256"],
        "group_batches": {name: len(value) for name, value in schedule["groups"].items()},
        "plan_steps": {name: len(value) for name, value in schedule["plans"].items()},
        "base_count": len(prepared["sets"]["retain"]), "episode_count": len(prepared["sets"]["forget"]),
        "episode_exposures_per_original": schedule["sizes"]["episode_repeats"],
        "reference_episode_exposures": 0, "base_group_overlap": schedule["sampling_policy"]["base_group_overlap"],
        "sampling_policy": schedule["sampling_policy"], "checkpoint_steps": schedule["checkpoint_steps"],
        "training_execution_provenance_verified": False, "actual_exposure_log_generated": False,
        "scope": "planning_contract_validation", "holdout_accessed": False,
        "output_sha256": {names[0]: file_sha256(output / names[0])},
    }
    write_json(output / names[1], report)
    return make_result([{"kind": "batch_schedule", "path": names[0]}, {"kind": "schedule_report", "path": names[1]}],
                       time.perf_counter() - started, metadata={"run_mode": config["run_mode"], "schedule_sha256": schedule["schedule_sha256"]})


def import_backend_schedule(config, inputs, output_dir, on_progress=None):
    """실제 backend batches.npz를 안전하게 읽어 A 일정과 정확히 대조한다.

    NPZ는 학습 실행 증거가 아니다. source ID를 준비 자료의 명시적 매핑으로
    변환하고, dtype/shape/역할/내부 순서·시드 재생성까지 맞아야 가져온다.
    """
    started = time.perf_counter()
    config = validate_step3_config(config, operation="build_schedule")
    if config.get("schedule_profile") != BACKEND_PROFILE:
        _fail("batches.npz는 backend_history_numpy_v1 프로필을 명시해야 합니다", code="CONFLICT")
    if not isinstance(inputs, dict) or any(not isinstance(inputs.get(key), (str, Path)) for key in ("preparation_dir", "batches")):
        _fail("preparation_dir과 batches NPZ 경로가 필요합니다")
    prepared = load_preparation(config, inputs["preparation_dir"])
    source = Path(inputs["batches"])
    source_hash = _digest(source)
    if source.suffix.lower() != ".npz":
        _fail("batches는 실제 .npz 파일이어야 합니다")
    try:
        import numpy as np
    except ImportError as error:
        raise ProjectError("DEPENDENCY_MISSING", "backend 일정 가져오기에는 numpy가 필요합니다") from error
    try:
        loaded = np.load(source, allow_pickle=False)
        if not isinstance(loaded, np.lib.npyio.NpzFile):
            _fail("batches는 NPZ archive여야 합니다")
        with loaded as archive:
            if len(archive.files) != 4 or set(archive.files) != {"B_core", "B_fill", "E", "retain"}:
                _fail("backend batches NPZ 키는 B_core/B_fill/E/retain이어야 합니다")
            arrays = {key: archive[key].copy() for key in archive.files}
    except ProjectError:
        raise
    except (OSError, ValueError, TypeError, EOFError, zipfile.BadZipFile) as error:
        raise ProjectError("INVALID_CONFIG", "안전한 batches NPZ를 읽을 수 없습니다", {"reason": str(error)}) from error
    schedule = _make_schedule(config, prepared)
    actual_groups = {}
    alias_count = 0
    for source_name, array in arrays.items():
        canonical_name = "FT" if source_name == "retain" else source_name
        expected = schedule["groups"][canonical_name]
        if array.shape != (len(expected), schedule["sizes"]["batch_size"]) or array.dtype.kind not in "US":
            _fail("backend 배치 배열은 정확한 크기의 2차원 문자열이어야 합니다", group=source_name)
        rows = []
        for raw_row in array.tolist():
            canonical_row = []
            for raw_id in raw_row:
                try:
                    sample_id = raw_id.decode("utf-8") if isinstance(raw_id, bytes) else str(raw_id)
                except UnicodeError as error:
                    raise ProjectError("INVALID_CONFIG", "backend ID는 UTF-8이어야 합니다") from error
                canonical = prepared["aliases"].get(sample_id)
                if canonical is None:
                    _fail("backend 배치에 준비 자료 밖 ID가 있습니다", code="CONFLICT", sample_id=sample_id)
                alias_count += canonical != sample_id
                canonical_row.append(canonical)
            rows.append(canonical_row)
        actual_groups[canonical_name] = rows
        if rows != expected:
            _fail("backend 배치가 같은 seed/준비 자료의 원래 생성 순서와 다릅니다", code="CONFLICT", group=source_name)
    if actual_groups != schedule["groups"]:
        _fail("backend 배치의 전체 그룹이 일치하지 않습니다", code="CONFLICT")
    _verify_structure(schedule)
    if _digest(source) != source_hash or load_preparation(config, inputs["preparation_dir"])["input_hashes"] != prepared["input_hashes"]:
        _fail("가져오는 동안 backend 배치 또는 준비 자료가 변경됐습니다", code="CONFLICT")
    ensure_new_files(output_dir, ["schedules/backend_import_report.json"])
    result = _save_schedule(config, prepared, schedule, output_dir, started, on_progress)
    root = Path(output_dir)
    relative = "schedules/backend_import_report.json"
    write_json(root / relative, {"schema_version": SCHEMA_VERSION, "run_mode": config["run_mode"],
                               "scope": "backend_batch_contract_import", "schedule_profile": BACKEND_PROFILE,
                               "source_sha256": source_hash, "source_alias_ids": alias_count,
                               "source_groups": ["B_core", "B_fill", "E", "retain"],
                               "group_aliases": {"retain": "FT"}, "conditions_aliases": BACKEND_CONDITIONS,
                               "groups_exactly_reproduced": True, "training_execution_provenance_verified": False})
    result["artifacts"].append({"kind": "backend_schedule_import", "path": relative})
    result["cost"]["elapsed_seconds"] = time.perf_counter() - started
    return result


def _backend_exposure_rows(schedule):
    for condition, plan_name in BACKEND_CONDITIONS.items():
        for entry in schedule["plans"][plan_name]:
            group = entry["batch_group"]
            for position, sample_id in enumerate(schedule["groups"][group][entry["batch_index"]]):
                yield {"condition": condition, "step": entry["step"], "batch_set": group,
                       "position": position, "sample_id": sample_id}


def _validate_backend_exposure(schedule, prepared, rows, name):
    """네 이력 전체를 순서대로 검증한다. 선택되지 않은 조건도 생략하지 않는다."""
    if name not in BACKEND_CONDITIONS.values():
        _fail("backend history 로그는 early/late/reference_early/reference_late만 기록합니다")
    expected = list(_backend_exposure_rows(schedule))
    if len(rows) != len(expected):
        _fail("backend 노출 로그는 네 조건의 전체 입력 행을 포함해야 합니다", code="CONFLICT", expected=len(expected), actual=len(rows))
    aliases, selected_rows = 0, []
    for number, (row, planned) in enumerate(zip(rows, expected), 2):
        if None in row or any(value is None for value in row.values()):
            _fail("backend 노출 로그에 누락·추가 셀이 있습니다", line=number)
        for field in ("step", "position"):
            if not isinstance(row[field], str) or re.fullmatch("0|[1-9][0-9]*", row[field]) is None:
                _fail("backend Step/position은 정규 정수 표현이어야 합니다", line=number)
        actual = {**row, "step": int(row["step"]), "position": int(row["position"])}
        source_id = row["sample_id"]
        canonical = prepared["aliases"].get(source_id)
        if canonical is None:
            _fail("backend 로그 ID가 준비 매핑에 없습니다", code="CONFLICT", line=number, sample_id=source_id)
        aliases += source_id != canonical
        actual["sample_id"] = canonical
        if actual != planned:
            _fail("backend의 condition/Step/묶음/위치/ID 순서가 전체 계획과 다릅니다", code="CONFLICT", line=number)
        if BACKEND_CONDITIONS[row["condition"]] == name:
            selected_rows.append({"step": actual["step"], "batch_position": actual["position"],
                                  "sample_id": canonical, "role": GROUP_ROLES[actual["batch_set"]]})
    return selected_rows, aliases, len(rows)


def validate_exposure(config, inputs, output_dir, on_progress=None):
    """B의 완주 로그를 A의 독립 재생성 계획과 행별 순서·역할까지 대조한다."""
    started = time.perf_counter()
    config = validate_step3_config(config, operation="evaluate")
    if not isinstance(inputs, dict) or any(not isinstance(inputs.get(key), (str, Path)) for key in ("preparation_dir", "schedule", "exposure_log")):
        _fail("preparation_dir, schedule, exposure_log 경로가 필요합니다")
    name = config.get("schedule_name")
    if name not in SCHEDULE_NAMES:
        _fail("검사할 schedule_name을 명시하세요", allowed=list(SCHEDULE_NAMES))
    if config.get("history") is not None and name != "finetune":
        expected_history = "late" if name.endswith("late") else "early"
        if config["history"] != expected_history:
            _fail("history와 schedule_name이 다릅니다", code="CONFLICT")
    prepared = load_preparation(config, inputs["preparation_dir"])
    schedule_hash = _digest(inputs["schedule"])
    exposure_hash = _digest(inputs["exposure_log"])
    schedule = load_schedule(inputs["schedule"])
    expected_schedule = _make_schedule(config, prepared)
    if schedule != expected_schedule:
        _fail("배치 일정이 현재 준비 파일·설정에서 재생성한 계획과 다릅니다", code="CONFLICT")
    expected = list(iter_plan_rows(schedule, name))
    exposure_profile = config.get("exposure_profile", "a_v1")
    if exposure_profile == "backend_history_v1" and config.get("schedule_profile") != BACKEND_PROFILE:
        _fail("backend 노출 로그에는 backend_history_numpy_v1 일정이 필요합니다", code="CONFLICT")
    try:
        with Path(inputs["exposure_log"]).open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = BACKEND_EXPOSURE_FIELDS if exposure_profile == "backend_history_v1" else EXPOSURE_FIELDS
            if reader.fieldnames != fields:
                _fail("노출 로그 열이 명시한 프로필과 다릅니다", expected=fields)
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error) as error:
        raise ProjectError("INVALID_CONFIG", "노출 로그를 읽을 수 없습니다", {"reason": str(error)}) from error
    artifact_rows = len(rows)
    backend_aliases = 0
    if exposure_profile == "backend_history_v1":
        rows, backend_aliases, artifact_rows = _validate_backend_exposure(schedule, prepared, rows, name)
    if len(rows) != len(expected):
        _fail("노출 로그는 계획된 전체 Step의 모든 입력을 포함해야 합니다", code="CONFLICT", expected=len(expected), actual=len(rows))
    aliases = 0
    counts = Counter()
    for index, (row, planned) in enumerate(zip(rows, expected), 2):
        if None in row or any(value is None for value in row.values()):
            _fail("노출 로그에 누락·추가 셀이 있습니다", line=index)
        for field in ("step", "batch_position"):
            # backend 프로필은 전체 조건 대조 과정에서 이미 정수로 변환했다.
            if exposure_profile == "backend_history_v1" and type(row[field]) is int:
                continue
            if not isinstance(row[field], str) or re.fullmatch("0|[1-9][0-9]*", row[field]) is None:
                _fail("노출 로그의 Step/위치는 정규 정수 표현이어야 합니다", line=index)
            row[field] = int(row[field])
        source_id = row["sample_id"]
        canonical = prepared["aliases"].get(source_id)
        if canonical is None:
            _fail("준비 명단에 없는 노출 ID입니다", code="CONFLICT", line=index, sample_id=source_id)
        aliases += source_id != canonical
        actual = {**row, "sample_id": canonical}
        if actual != planned:
            _fail("실제 노출의 Step·배치 위치·ID·역할이 계획과 다릅니다", code="CONFLICT", line=index, expected=planned, actual=actual)
        counts[canonical] += 1
    if _digest(inputs["schedule"]) != schedule_hash or _digest(inputs["exposure_log"]) != exposure_hash:
        _fail("검사 중 일정 또는 노출 로그가 변경됐습니다", code="CONFLICT")
    emit_progress(on_progress, "validate_exposure", len(rows), len(rows), "exposure")
    report = {"schema_version": SCHEMA_VERSION, "run_mode": config["run_mode"], "status": "pass",
              "scope": "exposure_log_contract_validation", "schedule_name": name,
              "schedule_sha256": schedule["schedule_sha256"], "plan_sha256": schedule["plan_sha256"][name],
              "input_sha256": {"schedule": schedule_hash, "exposure_log": exposure_hash,
                               "preparation": _digest(prepared["root"] / "data_preparation.json")},
              "steps": len(schedule["plans"][name]), "exposure_rows": len(rows), "unique_sample_ids": len(counts),
              "source_alias_rows": aliases, "all_rows_match": True, "training_execution_provenance_verified": False,
              "notes": "Log content matches the plan; this does not authenticate model updates or checkpoint provenance.",
              "holdout_accessed": False}
    if exposure_profile == "backend_history_v1":
        report.update({"exposure_profile": exposure_profile, "schedule_profile": BACKEND_PROFILE,
                       "validated_conditions": list(BACKEND_CONDITIONS), "validated_artifact_rows": artifact_rows,
                       "backend_source_alias_rows": backend_aliases,
                       "source_condition_aliases": BACKEND_CONDITIONS,
                       "notes": "All four saved condition blocks match the plan. The backend may emit this log from its plan before training; execution provenance is not authenticated."})
    output = prepare_output_dir(output_dir)
    relative = "schedules/exposure_validation.json"
    ensure_new_files(output, [relative])
    write_json(output / relative, report)
    return make_result([{"kind": "exposure_validation", "path": relative}], time.perf_counter() - started,
                       metadata={"run_mode": config["run_mode"], "schedule_name": name, "all_rows_match": True})
