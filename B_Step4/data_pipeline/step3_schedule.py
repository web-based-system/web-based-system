"""STEP 3 배치 일정. 팀 main history.make_batches/plan의 선정 규칙을 보존한다.

원본은 vendor/team_main/backend/history.py의 d9da9375fe74eb03b9352dd030f53bee6f80a8a9
사본이다. 새 파일은 A의 canonical ID·해시·RunResult 계약에 연결한다.
"""

from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from contracts.step2 import (
    ProjectError, emit_progress, ensure_new_files, file_sha256, make_result,
    prepare_output_dir, sha256_json, validate_config, verify_artifact_hashes, write_json,
)


SCHEDULE_CONFIG = {"batch_size": 50, "core_batches": 160, "fill_batches": 40,
                   "episode_repeat": 4, "ft_steps": 50}
SCHEDULES = {"early": ("E", "B_core"), "late": ("B_core", "E"),
             "r_early": ("B_fill", "B_core"), "r_late": ("B_core", "B_fill")}
PREPARED_FILES = ("sample_id_map.csv", "deletion_manifest.csv", "memory_selection.csv",
                  "evaluation_labels.csv", "eval_sets.json")


def _require(condition, message, **details):
    if not condition:
        raise ProjectError("VALIDATION_FAILED", message, details)


def _json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ProjectError("NOT_FOUND", "일정 입력 파일을 읽을 수 없습니다.", {"path": str(path)}) from error


def _prepared(config, preparation_dir):
    root = Path(preparation_dir).resolve()
    metadata = _json(root / "data_preparation.json")
    for key in ("schema_version", "run_mode", "dataset_id", "dataset_version", "seed", "scenario"):
        _require(metadata.get(key) == config.get(key), "설정과 A 준비 자료가 다릅니다.", field=key)
    if config["run_mode"] == "research":
        verify_artifact_hashes(root, metadata, PREPARED_FILES)
    sets = _json(root / "eval_sets.json")
    base, episode = sets.get("retain", []), sets.get("forget", [])
    _require(len(base) == len(set(base)) == 9500 and len(episode) == len(set(episode)) == 500,
             "일정 생성에는 Base 9,500개와 Episode 500개가 필요합니다.")
    _require(set(base).isdisjoint(episode), "Base와 Episode가 겹칩니다.")
    return root, base, episode


def make_batches(base_ids, episode_ids, seed):
    """팀 main의 NumPy RNG 사용 순서·B_fill 보충·FT 선정 순서를 보존한다."""
    rng = np.random.default_rng(seed)
    base = np.array(sorted(base_ids))
    episode = np.array(sorted(episode_ids))
    permutation = rng.permutation(base)
    core = permutation[:8000]
    rest = permutation[8000:]
    if len(rest) < 2000:
        rest = np.concatenate([rest, rng.choice(core, 2000 - len(rest), replace=False)])
    fill = rng.permutation(rest[:2000])
    episodic = np.concatenate([rng.permutation(episode) for _ in range(4)])
    retain = rng.choice(base, 2500, replace=len(base) < 2500)
    return {"B_core": core.reshape(-1, 50).tolist(), "B_fill": fill.reshape(-1, 50).tolist(),
            "E": episodic.reshape(-1, 50).tolist(), "retain": retain.reshape(-1, 50).tolist()}


def make_plans(batches):
    plans = {}
    for condition, names in SCHEDULES.items():
        rows = []
        for name in names:
            for ids in batches[name]:
                rows.append({"step": len(rows) + 1, "batch_set": name, "sample_ids": list(ids)})
        plans[condition] = rows
    return plans


def validate_schedule(schedule, config, preparation_dir):
    """해시·명단·고정 선정 규칙을 재검사하며 모호한 일정을 재작성하지 않는다."""
    prepared, base, episode = _prepared(config, preparation_dir)
    expected_batches = make_batches(base, episode, config["seed"])
    _require(schedule.get("batches") == expected_batches, "저장된 배치가 고정 선정 규칙과 다릅니다.")
    _require(schedule.get("plans") == make_plans(expected_batches), "조건별 배치 순서가 다릅니다.")
    _require(schedule.get("preparation_sha256") == file_sha256(prepared / "data_preparation.json"),
             "일정의 준비 자료 해시가 다릅니다.")
    _require(schedule.get("schedule_config") == SCHEDULE_CONFIG, "정식 배치 설정이 다릅니다.")
    for key in ("schema_version", "run_mode", "dataset_id", "dataset_version", "seed", "scenario"):
        _require(schedule.get(key) == config.get(key), "일정 설정이 다릅니다.", field=key)
    payload = {key: value for key, value in schedule.items() if key not in ("schedule_id", "schedule_hash")}
    digest = sha256_json(payload)
    _require(schedule.get("schedule_hash") == digest and schedule.get("schedule_id") == "schedule_" + digest[:16],
             "일정 해시 또는 ID가 다릅니다.")
    episode_ids = set(episode)
    exposures = Counter(sid for row in schedule["plans"]["early"] for sid in row["sample_ids"] if sid in episode_ids)
    _require(set(exposures) == set(episode) and set(exposures.values()) == {4}, "Episode 노출 횟수가 다릅니다.")
    return schedule


def load_schedule(path, config, preparation_dir):
    return validate_schedule(_json(path), config, preparation_dir)


def build_schedule(config, inputs, output_dir, on_progress=None):
    started = time.perf_counter()
    config = validate_config(config)
    if not isinstance(inputs, dict) or not inputs.get("preparation_dir"):
        raise ProjectError("INVALID_CONFIG", "inputs.preparation_dir가 필요합니다.")
    _require(config.get("schedule_config", SCHEDULE_CONFIG) == SCHEDULE_CONFIG, "고정 배치 설정을 변경할 수 없습니다.")
    prepared, base, episode = _prepared(config, inputs["preparation_dir"])
    batches = make_batches(base, episode, config["seed"])
    payload = {key: config[key] for key in ("schema_version", "run_mode", "dataset_id", "dataset_version", "seed", "scenario")}
    payload.update({"schedule_config": SCHEDULE_CONFIG, "preparation_sha256": file_sha256(prepared / "data_preparation.json"),
                    "batches": batches, "plans": make_plans(batches),
                    "provenance": {"commit": "d9da9375fe74eb03b9352dd030f53bee6f80a8a9",
                                   "source": "vendor/team_main/backend/history.py", "functions": ["make_batches", "plan"]}})
    digest = sha256_json(payload)
    schedule = {**payload, "schedule_hash": digest, "schedule_id": "schedule_" + digest[:16]}
    validate_schedule(schedule, config, prepared)
    root = prepare_output_dir(output_dir)
    ensure_new_files(root, ("schedules/batch_schedule.json", "run_result.json"))
    if (root / "config.json").exists():
        _require(validate_config(_json(root / "config.json")) == config, "기존 일정 config가 다릅니다.")
    else:
        write_json(root / "config.json", config)
    write_json(root / "schedules/batch_schedule.json", schedule)
    emit_progress(on_progress, "build_schedule", 4, 4, "condition")
    result = make_result([{"kind": "batch_schedule", "path": "schedules/batch_schedule.json"},
                          {"kind": "config", "path": "config.json"}], time.perf_counter() - started,
                         metadata={"schedule_id": schedule["schedule_id"], "schedule_hash": digest,
                                   "schedule": "schedules/batch_schedule.json", "steps_per_condition": 200})
    write_json(root / "run_result.json", result)
    return result
