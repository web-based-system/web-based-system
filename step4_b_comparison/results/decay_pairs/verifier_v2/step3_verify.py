"""저장된 STEP 3 연구 증거를 독립적으로 대조하는 B 완료 검증.

모델 학습이나 원본 이미지 다운로드를 실행하지 않는다. 체크포인트는 CPU에서
weights_only=True로 읽는다. mock 결과는 연구 PASS로 승격하지 않는다.
"""

from collections import Counter
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from contracts.step2 import (
    ProjectError, emit_progress, ensure_new_files, file_sha256, make_result,
    prepare_output_dir, sha256_json, validate_config, verify_artifact_hashes,
    write_csv, write_json,
)
from data_pipeline.step3_schedule import PREPARED_FILES, validate_schedule
from evaluation.step2_validation import validate_memory_bank, validate_prediction_records


CONDITIONS = ("early", "late", "r_early", "r_late")
STEPS = (0, 40, 100, 160, 200)
EVAL_SETS = ("forget", "retain", "validation", "public_test")
KINDS = ("model", "knn", "combined")
FIELDS = ("check_id", "step", "status", "owner", "experiment_id", "evidence_path", "checked_at_utc", "notes")
ATOL, RTOL = 1e-6, 1e-5


def _require(passed, message, **details):
    if not passed:
        raise ProjectError("VALIDATION_FAILED", message, details)


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _inside(root, relative):
    root, relative = Path(root).resolve(), Path(relative)
    target = (root / relative).resolve()
    _require(not relative.is_absolute() and ".." not in relative.parts and target.is_relative_to(root),
             "증거 경로가 출력 폴더를 벗어납니다.", path=str(relative))
    return target


def _same_state(left, right):
    return set(left) == set(right) and all(torch.equal(left[key], right[key]) for key in left)


def _close(left, right, message):
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    _require(left.shape == right.shape and np.isfinite(left).all() and np.isfinite(right).all()
             and np.allclose(left, right, atol=ATOL, rtol=RTOL), message)


def _flatten(plan, condition, labels):
    return [(condition, row["step"], row["batch_set"], pos, sid, labels[sid])
            for row in plan for pos, sid in enumerate(row["sample_ids"])]


class Evidence:
    """읽은 증거만 캐시한다. 체크포인트는 호출마다 CPU에서 읽고 해제한다."""

    def __init__(self, config, index_path):
        self.config = config
        self.index_path = Path(index_path).resolve()
        self.root = self.index_path.parent.parent
        self.index = _json(self.index_path)
        _require(isinstance(self.index.get("jobs"), dict) and isinstance(self.index.get("source"), dict),
                 "condition_index의 source/jobs가 필요합니다.")
        _require(self.index.get("run_mode") == config["run_mode"], "인덱스의 실행 모드가 다릅니다.")
        self.source = self.index["source"]
        self.prepared = Path(self.source["preparation_dir"])
        self.sets = _json(self.prepared / "eval_sets.json")
        self.labels = {row["sample_id"]: int(row["label"]) for row in _csv(self.prepared / "evaluation_labels.csv")}
        self.selection = _csv(self.prepared / "memory_selection.csv")
        self.jobs, self.predictions, self.metrics = {}, {}, {}
        self.expected_keys = sorted((name, sid) for name in EVAL_SETS for sid in self.sets[name])
        self.base = self.checkpoint(self.source["base_checkpoint"])
        self.schedule = _json(self.job("schedule") / "schedules/batch_schedule.json")
        self.full = _json(self.job("retain_bank") / "memory_bank/full_bank.json")
        self.retained = _json(self.job("retain_bank") / "memory_bank/retain_bank.json")

    @staticmethod
    def checkpoint(path):
        value = torch.load(path, map_location="cpu", weights_only=True)
        _require(isinstance(value, dict) and "model_state_dict" in value, "전체 모델 체크포인트가 필요합니다.")
        return value

    def job(self, name):
        if name in self.jobs:
            return self.jobs[name]
        _require(name in self.index["jobs"], "실행 증거 작업이 없습니다.", job=name)
        entry = self.index["jobs"][name]
        folder = _inside(self.root, entry["path"])
        _require(isinstance(entry.get("files"), list) and entry["files"], "산출물 해시 명세가 없습니다.", job=name)
        paths = set()
        for item in entry["files"]:
            path = _inside(folder, item["path"])
            _require(item["path"] not in paths and path.is_file(), "산출물이 없거나 명세가 중복됐습니다.", job=name)
            paths.add(item["path"])
            _require(path.stat().st_size == item["bytes"] and file_sha256(path) == item["sha256"],
                     "산출물 크기·해시가 기록과 다릅니다.", job=name, path=item["path"])
        actual_paths = {path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()}
        _require(paths == actual_paths and {"config.json", "run_result.json"} <= paths,
                 "작업 파일과 해시 명세가 다릅니다.", job=name)
        cfg = _json(folder / "config.json")
        for key in ("schema_version", "run_mode", "dataset_id", "dataset_version", "seed", "scenario"):
            _require(cfg.get(key) == self.config[key], "작업의 실험 조건이 다릅니다.", job=name, field=key)
        self.jobs[name] = folder
        return folder

    def cp_path(self, condition, step):
        return self.job("train_" + condition) / f"checkpoints/{condition}_step{step:03d}.pt"

    def model_path(self, job):
        root = self.job(job)
        return _inside(root, _json(root / "run_result.json")["metadata"]["checkpoint"])

    def exposure(self, job):
        rows = _csv(self.job(job) / "schedules/exposure_log.csv")
        expected_experiment = self.index["jobs"][job]["experiment_id"]
        model_id = _json(self.job(job) / "run_result.json")["metadata"]["model_id"]
        episode = set(self.sets["forget"])
        _require(bool(rows) and all(row["experiment_id"] == expected_experiment
                 and row["model_id"] == model_id and row["position"] == row["batch_position"]
                 and row["role"] == ("episode" if row["sample_id"] in episode else "base") for row in rows),
                 "실제 노출 로그의 모델·실험·역할·배치 위치가 다릅니다.", job=job)
        return [(row["condition"], int(row["step"]), row["batch_set"], int(row["position"]),
                 row["sample_id"], int(row["label"])) for row in rows]

    def pred(self, name):
        if name in self.predictions:
            return self.predictions[name]
        import pyarrow.parquet as parquet
        root = self.job("predict_" + name)
        path = root / "predictions/model_predictions.parquet"
        records = parquet.read_table(path).to_pylist()
        records.sort(key=lambda row: (row["eval_set"], row["sample_id"]))
        _require([(row["eval_set"], row["sample_id"]) for row in records] == self.expected_keys,
                 "예측 파일의 평가 ID·분할·수량이 다릅니다.", prediction=name)
        bank = _json(root / "memory_bank/bank.json")
        validate_memory_bank(bank, self.selection, config=self.config, retained_only=len(bank["entries"]) == 1000)
        expected_bank = self.full if "_step" in name and not name.startswith("r_") else self.retained
        _require(bank == expected_bank, "조건·방법이 동일한 고정 메모리 스냅샷을 사용하지 않습니다.", prediction=name)
        validate_prediction_records(records, bank, expected_sample_ids=[sid for _, sid in self.expected_keys])
        provenance = _json(root / "prediction_provenance.json")
        if "_step" in name:
            condition, step = name.rsplit("_step", 1)
            checkpoint_path = self.cp_path(condition, int(step))
        elif name.startswith("r_") and name.endswith("_ft"):
            checkpoint_path = self.model_path("reference_ft_" + name[2:-3])
        else:
            checkpoint_path = self.model_path("unlearn_" + name)
        cp = self.checkpoint(checkpoint_path)
        _require(provenance["base_checkpoint_sha256"] == file_sha256(self.source["base_checkpoint"])
                 and provenance["preparation_sha256"] == file_sha256(self.prepared / "data_preparation.json")
                 and provenance["query_feature_source"] == "frozen_base_checkpoint"
                 and provenance["holdout_accessed"] is False, "예측의 고정 특징 출처가 다릅니다.")
        _require(provenance["checkpoint_sha256"] == file_sha256(checkpoint_path)
                 and all(row["model_id"] == cp["model_id"] and row["checkpoint_id"] == cp["checkpoint_id"]
                         and row["phase"] == cp["phase"] and row["step"] == cp["step"] for row in records),
                 "예측과 실제 학습 체크포인트가 다릅니다.")
        for key, expected in (("schema_version", "1.1"), ("run_mode", self.config["run_mode"]),
                              ("class_names", self.config["class_names"]),
                              ("base_model_id", self.source["base_model_id"]),
                              ("feature_pipeline_id", self.source["feature_pipeline_id"]),
                              ("base_checkpoint_sha256", self.source["checkpoint_sha256"])):
            _require(all(row.get(key) == expected for row in records), "예측 원자료의 출처가 혼합됐습니다.", field=key)
        summary = {"path": path, "bank_path": root / "memory_bank/bank.json", "bank_id": bank["bank_id"],
                   "keys": self.expected_keys, "context": records[0], "provenance": provenance,
                   "probabilities": {kind: np.asarray([row[kind + "_probs"] for row in records], dtype=float) for kind in KINDS}}
        self.predictions[name] = summary
        return summary

    def evaluation_jobs(self):
        for history in ("early", "late"):
            for step in STEPS:
                yield f"{history}_step{step:03d}", f"r_{history}_step{step:03d}", None, "paired_original"
            for method in ("M1", "M2", "M3"):
                yield f"{history}_{method}", f"r_{history}_step200", f"{history}_step200", "paired_original"
            yield f"{history}_M2", f"r_{history}_ft", f"{history}_step200", "paired_finetuned"

    def evaluation(self, current, policy):
        name = "evaluate_" + current + ("_paired_finetuned" if policy == "paired_finetuned" else "")
        if name not in self.metrics:
            root = self.job(name)
            self.metrics[name] = (_csv(root / "metrics/metrics.csv"), _json(root / "metrics/evaluation_report.json"), root)
        return self.metrics[name]


def _source_check(e):
    meta = _json(e.prepared / "data_preparation.json")
    verify_artifact_hashes(e.prepared, meta, PREPARED_FILES)
    for name, count in (("retain", 9500), ("forget", 500), ("validation", 2000), ("public_test", 2000)):
        _require(len(e.sets[name]) == len(set(e.sets[name])) == count, "평가 집합 수량이 다릅니다.", eval_set=name)
    _require(len(set(sid for _, sid in e.expected_keys)) == 14000, "평가 집합 ID가 겹칩니다.")
    _require(len(e.sets["holdout"]) == len(set(e.sets["holdout"])) == 500
             and set(e.sets["holdout"]).isdisjoint(sid for _, sid in e.expected_keys),
             "Holdout 입력 ID가 연구 평가 집합과 겹칩니다.")
    for key in ("schema_version", "run_mode", "dataset_id", "dataset_version", "seed", "scenario"):
        _require(meta[key] == e.config[key] and e.base["config"][key] == e.config[key], "Base·데이터·실행 조건이 다릅니다.")
    _require(file_sha256(e.source["base_checkpoint"]) == e.source["checkpoint_sha256"]
             and file_sha256(e.prepared / "data_preparation.json") == e.source["preparation_sha256"]
             == e.base["preparation_sha256"], "STEP 2 입력 출처 해시가 다릅니다.")
    expected_epoch = 5
    if e.base["model_config"].get("stopping") == "validation_loss_patience1_restore_best":
        history = _csv(Path(e.source["training_dir"]) / "training_history.csv")
        losses = [float(row["validation_loss"]) for row in history]
        expected_epoch = min(range(1, len(losses) + 1), key=lambda epoch: losses[epoch - 1])
        first_pause = next((index + 1 for index in range(1, len(losses))
                            if losses[index] >= min(losses[:index])), 5)
        _require(len(losses) == first_pause <= 5 and all(math.isfinite(x) for x in losses)
                 and e.base["model_config"].get("stopping") == "validation_loss_patience1_restore_best",
                 "Validation Loss 중단 규칙과 실제 학습 이력이 다릅니다.")
    _require(e.base.get("phase") == "base" and e.base.get("step") == expected_epoch * 190
             and e.base.get("epoch") == expected_epoch, "선택한 Base 체크포인트의 Epoch·Step 불일치.")
    training_ids = [row["sample_id"] for row in _csv(Path(e.source["training_dir"]) / "training_ids.csv")]
    _require(len(training_ids) == 9500 and set(training_ids) == set(e.sets["retain"]), "Base 학습 ID가 다릅니다.")
    validate_schedule(e.schedule, e.config, e.prepared)
    _require(len(e.schedule["batches"]["B_core"]) == 160
             and len(e.schedule["batches"]["B_fill"]) == len(e.schedule["batches"]["E"]) == 40,
             "배치 묶음 수량이 다릅니다.")
    validate_memory_bank(e.full, e.selection, config=e.config)
    validate_memory_bank(e.retained, e.selection, config=e.config, retained_only=True)
    _require(e.full == _json(e.source["bank"])
             and e.full["checkpoint_sha256"] == e.source["checkpoint_sha256"]
             and e.full["feature_pipeline_id"] == e.source["feature_pipeline_id"],
             "STEP 2 원본 메모리·고정 특징 추출기 출처가 다릅니다.")


def _plans_check(e):
    ep = set(e.sets["forget"])
    for condition in CONDITIONS:
        plan = e.schedule["plans"][condition]
        _require(len(plan) == 200 and all(len(row["sample_ids"]) == 50 for row in plan), "200 Step·배치 50이 아닙니다.")
        observed = e.exposure("train_" + condition)
        _require(observed == _flatten(plan, condition, e.labels), "실제 학습 ID·순서가 일정과 다릅니다.", condition=condition)
        if not condition.startswith("r_"):
            counts = Counter(row[4] for row in observed if row[4] in ep)
            _require(set(counts) == ep and set(counts.values()) == {4}, "실제 Episode 노출이 각각 4회가 아닙니다.")


def _reference_check(e):
    for history in ("early", "late"):
        plan = e.schedule["plans"]["r_" + history]
        _require(all(sid in set(e.sets["retain"]) for row in plan for sid in row["sample_ids"]), "Reference 일정에 Episode가 있습니다.")
        observed = e.exposure("train_r_" + history)
        _require(observed == _flatten(plan, "r_" + history, e.labels), "Reference 실제 노출 로그가 다릅니다.")
        for step in STEPS:
            original, reference = e.pred(f"{history}_step{step:03d}"), e.pred(f"r_{history}_step{step:03d}")
            _require(original["context"]["history"] == reference["context"]["history"] == history,
                     "Early/Late와 Reference의 대응이 다릅니다.")


def _initial_check(e):
    initial_groups = None
    for condition in CONDITIONS:
        cp = e.checkpoint(e.cp_path(condition, 0))
        _require(_same_state(cp["model_state_dict"], e.base["model_state_dict"]), "Step 0 가중치가 Base와 다릅니다.")
        opt = cp["optimizer_state_dict"]
        _require(opt["state"] == {} and len(opt["param_groups"]) == 1
                 and opt["param_groups"][0]["lr"] == 0.0003, "추가 학습 Adam이 새로 초기화되지 않았습니다.")
        if initial_groups is None:
            initial_groups = opt["param_groups"]
        _require(opt["param_groups"] == initial_groups, "추가 학습 Optimizer 초기 설정이 조건마다 다릅니다.")
        _require(cp["executed_plan"] == [] and cp["step"] == 0, "Step 0이 추가 학습 이전 상태가 아닙니다.")
        _require(cp["training_config"] == {"batch_size": 50, "steps": 200, "learning_rate": 0.0003, "optimizer": "Adam"},
                 "추가 학습 설정이 다릅니다.")


def _checkpoint_check(e):
    for condition in CONDITIONS:
        root = e.job("train_" + condition)
        manifest = _csv(root / "checkpoint_manifest.csv")
        _require([int(row["step"]) for row in manifest] == list(STEPS), "체크포인트 시점이 누락됐습니다.")
        history = _csv(root / "training_history.csv")
        _require([int(row["step"]) for row in history] == list(range(1, 201))
                 and all(math.isfinite(float(row["loss"])) for row in history), "실제 학습 손실 이력이 누락됐습니다.")
        provenance = _json(root / "source_provenance.json")["input_sha256"]
        _require(provenance["base_checkpoint"] == e.source["checkpoint_sha256"]
                 and provenance["schedule"] == file_sha256(e.job("schedule") / "schedules/batch_schedule.json"), "학습 입력 해시가 다릅니다.")
        for row in manifest:
            step = int(row["step"])
            path = _inside(root, row["path"])
            cp = e.checkpoint(path)
            _require(file_sha256(path) == row["sha256"] and cp["checkpoint_id"] == row["checkpoint_id"], "체크포인트 명세가 다릅니다.")
            _require(cp["condition"] == condition and cp["step"] == step
                     and cp["batch_schedule"] == e.schedule and cp["executed_plan"] == e.schedule["plans"][condition][:step],
                     "체크포인트의 학습 일정·진행 상태가 다릅니다.")
            prediction = e.pred(f"{condition}_step{step:03d}")
            _require(prediction["context"]["checkpoint_id"] == cp["checkpoint_id"]
                     and prediction["provenance"]["checkpoint_sha256"] == file_sha256(path), "시점별 예측 출처가 다릅니다.")


def _reload_check(e):
    names = ["train_" + c for c in CONDITIONS]
    names += [f"unlearn_{h}_{m}" for h in ("early", "late") for m in ("M2", "M3")]
    names += ["reference_ft_" + h for h in ("early", "late")]
    for name in names:
        root = e.job(name)
        entries = _csv(root / "checkpoint_manifest.csv")
        checks = _json(root / "checkpoints/reload_checks.json")["checks"]
        _require(len(entries) == len(checks), "재로딩 검증 수량이 다릅니다.")
        for row, check in zip(entries, checks):
            cp = e.checkpoint(_inside(root, row["path"]))
            state = cp["rng_state"]
            _require({"python", "numpy", "torch_cpu", "torch_cuda"} <= set(state), "필수 난수 상태가 없습니다.")
            _require(isinstance(state["python"], tuple) and isinstance(state["numpy"]["keys"], list)
                     and state["torch_cpu"].device.type == "cpu" and state["torch_cpu"].dtype == torch.uint8,
                     "난수 상태 형식이 다릅니다.")
            _require(isinstance(state["torch_cuda"], list)
                     and all(item.device.type == "cpu" and item.dtype == torch.uint8 for item in state["torch_cuda"]), "CUDA 난수 상태 형식이 다릅니다.")
            if str(cp["config"]["device"]).startswith("cuda"):
                _require(bool(state["torch_cuda"]), "CUDA 학습 체크포인트에 CUDA 난수 상태가 없습니다.")
            _require(cp["model_config"] == e.base["model_config"] and cp["batch_schedule"] == e.schedule,
                     "모델 구성·전체 배치 일정이 없습니다.")
            _require(cp["base_checkpoint_sha256"] == e.source["checkpoint_sha256"]
                     and cp["preparation_sha256"] == e.source["preparation_sha256"]
                     and cp["feature_pipeline_id"] == e.source["feature_pipeline_id"],
                     "체크포인트의 Base·데이터·특징 추출기 출처가 다릅니다.")
            _require(check["checkpoint_id"] == cp["checkpoint_id"] and check["step"] == cp["step"]
                     and check["atol"] == ATOL and check["rtol"] == RTOL
                     and len(check["probe_ids"]) == 32 and set(check["probe_ids"]) <= set(e.sets["validation"]), "재로딩 증거의 ID·허용 오차가 다릅니다.")
            _require(np.asarray(check["before_probs"]).shape == (32, 10), "재로딩 확률 수량이 다릅니다.")
            _close(check["before_probs"], check["after_probs"], "재로딩한 실제 확률이 다릅니다.")


def _unlearning_check(e):
    expected_entries = [row for row in e.full["entries"] if row["role"] == "base"]
    _require(e.retained["entries"] == expected_entries and len(expected_entries) == 1000, "공통 삭제 메모리가 다릅니다.")
    for history in ("early", "late"):
        original_path = e.cp_path(history, 200)
        original = e.checkpoint(original_path)
        m1path = e.model_path(f"unlearn_{history}_M1")
        _require(file_sha256(original_path) == file_sha256(m1path)
                 and _same_state(original["model_state_dict"], e.checkpoint(m1path)["model_state_dict"]), "M1이 CNN을 변경했습니다.")
        before, after = e.pred(history + "_step200"), e.pred(history + "_M1")
        _close(before["probabilities"]["model"], after["probabilities"]["model"], "M1 CNN 확률이 바뀌었습니다.")
        _require(after["bank_id"] == e.retained["bank_id"], "M1 예측이 공통 retain-only 메모리를 쓰지 않습니다.")
        for condition, job in ((history, f"unlearn_{history}_M2"), ("r_" + history, "reference_ft_" + history)):
            cp = e.checkpoint(e.model_path(job))
            source = e.checkpoint(e.cp_path(condition, 200))
            plan = [{"step": 201 + i, "batch_set": "retain", "sample_ids": ids}
                    for i, ids in enumerate(e.schedule["batches"]["retain"])]
            _require(e.exposure(job) == _flatten(plan, condition, e.labels)
                     and cp["executed_plan"] == source["executed_plan"] + plan
                     and cp["parent_checkpoint_id"] == source["checkpoint_id"] and cp["step"] == 250,
                     "M2·FT Reference의 출발점·실제 FT 순서가 다릅니다.")
            _require(cp["training_config"] == {"batch_size": 50, "steps": 50, "learning_rate": 0.0001, "optimizer": "Adam"}, "FT 설정이 다릅니다.")
            provenance = _json(e.job(job) / "source_provenance.json")["input_sha256"]
            _require(provenance["checkpoint"] == file_sha256(e.cp_path(condition, 200)), "FT 시작 체크포인트 해시가 다릅니다.")
            _require(len(cp["optimizer_state_dict"]["state"]) == len(cp["model_state_dict"]), "FT Optimizer 상태가 누락됐습니다.")
            for param in cp["optimizer_state_dict"]["state"].values():
                _require(float(param["step"]) == 50, "FT Adam 업데이트 수가 다릅니다.")


def _rollback_check(e):
    for history, restored_step in (("early", 0), ("late", 160)):
        job = f"unlearn_{history}_M3"
        cp = e.checkpoint(e.model_path(job))
        rows = e.schedule["plans"]["r_" + history][restored_step:]
        _require(e.exposure(job) == _flatten(rows, history, e.labels)
                 and cp["executed_plan"] == e.schedule["plans"]["r_" + history]
                 and cp["restored_step"] == restored_step, "Replay의 실제 순서·복원 시점이 다릅니다.")
        provenance = _json(e.job(job) / "source_provenance.json")["input_sha256"]
        _require(provenance["rollback_checkpoint"] == file_sha256(e.cp_path(history, restored_step))
                 and provenance["checkpoint"] == file_sha256(e.cp_path(history, 200)), "복원 체크포인트 출처가 다릅니다.")
        replay, reference = e.pred(history + "_M3"), e.pred("r_" + history + "_step200")
        _require(replay["bank_id"] == reference["bank_id"] == e.retained["bank_id"], "Replay와 Reference 메모리가 다릅니다.")
        for kind in KINDS:
            _close(replay["probabilities"][kind], reference["probabilities"][kind], "Replay와 Reference의 전체 평가 확률이 다릅니다.")


def _metric_value(rows, group, kind, metric, class_id=None):
    matched = [row for row in rows if row["eval_set"] == group and row["prediction_type"] == kind
               and row["metric_name"] == metric and row["class_id"] == ("" if class_id is None else str(class_id))]
    _require(len(matched) == 1 and matched[0]["status"] == "ready", "필수 지표가 없거나 중복됐습니다.", metric=metric)
    return float(matched[0]["value"])


def _accuracy_check(e):
    for current, _, _, policy in e.evaluation_jobs():
        data = e.pred(current)
        rows, report, _ = e.evaluation(current, policy)
        _require(report["holdout_accessed"] is False and report["prediction_rows"] == 14000, "평가 수량·Holdout 접근 기록이 다릅니다.")
        for group in EVAL_SETS:
            positions = [i for i, key in enumerate(e.expected_keys) if key[0] == group]
            labels = np.asarray([e.labels[e.expected_keys[i][1]] for i in positions])
            for kind in KINDS:
                p = data["probabilities"][kind][positions]
                accuracy = float(np.mean(p.argmax(1) == labels))
                loss = float(np.mean(-np.log(np.maximum(p[np.arange(len(labels)), labels], 1e-12))))
                _close(_metric_value(rows, group, kind, "accuracy"), accuracy, "Accuracy가 원자료와 다릅니다.")
                _close(_metric_value(rows, group, kind, "cross_entropy"), loss, "Cross-Entropy가 원자료와 다릅니다.")
                for label in range(10):
                    if np.any(labels == label):
                        score = float(np.mean(p.argmax(1)[labels == label] == label))
                        _close(_metric_value(rows, group, kind, "accuracy", label), score, "클래스별 Accuracy가 다릅니다.")


def _gap_check(e):
    for current, reference, before, policy in e.evaluation_jobs():
        data, ref = e.pred(current), e.pred(reference)
        previous = e.pred(before) if before else None
        rows, report, _ = e.evaluation(current, policy)
        _require(report["reference_policy"] == policy
                 and report["current_prediction_sha256"] == file_sha256(data["path"])
                 and report["reference_prediction_sha256"] == file_sha256(ref["path"])
                 and report["reference_bank_sha256"] == file_sha256(ref["bank_path"])
                 and report["reference"]["checkpoint_id"] == ref["context"]["checkpoint_id"], "평가 Reference 정책·출처 해시가 다릅니다.")
        if previous:
            _require(report["gap_reduction_fixed_reference"] is True
                     and report["before_prediction_sha256"] == file_sha256(previous["path"]), "Gap Reduction의 before 출처가 다릅니다.")
        for group in EVAL_SETS:
            idx = [i for i, key in enumerate(e.expected_keys) if key[0] == group]
            for kind in KINDS:
                target = ref["probabilities"][kind][idx]
                gap = np.abs(data["probabilities"][kind][idx] - target).sum(1) * 0.5
                _close(_metric_value(rows, group, kind, "prediction_gap"), gap.mean(), "Prediction Gap 공식이 다릅니다.")
                if previous:
                    reduction = (np.abs(previous["probabilities"][kind][idx] - target).sum(1) * 0.5 - gap).mean()
                    _close(_metric_value(rows, group, kind, "gap_reduction"), reduction, "Gap Reduction의 Reference가 고정되지 않았습니다.")


def _mia_check(e):
    from sklearn.metrics import roc_auc_score
    expected_counts = Counter({label: 50 for label in range(10)}) if e.config["scenario"] == "S1" else Counter({3: 200})
    for current, _, _, policy in e.evaluation_jobs():
        data = e.pred(current)
        rows, _, root = e.evaluation(current, policy)
        samples = _csv(root / "metrics/mia_samples.csv")
        selection = _json(root / "metrics/mia_selection.json")
        _require(selection["score"] == "-cross_entropy" and selection["positive_class"] == "member"
                 and selection["prediction_type"] == "model" and selection["seed"] == e.config["seed"], "MIA 점수·시드 규칙이 다릅니다.")
        index = {key: i for i, key in enumerate(e.expected_keys)}
        selected, truths, scores = [], [], []
        for row in samples:
            membership, label = int(row["membership"]), int(row["label"])
            expected_group = "forget" if membership == 1 else "public_test"
            key = (row["eval_set"], row["sample_id"])
            _require(membership in (0, 1) and key[0] == expected_group and key in index
                     and e.labels[key[1]] == label and int(row["seed"]) == e.config["seed"], "MIA 표본 ID·라벨·분할이 다릅니다.")
            loss = -math.log(max(float(data["probabilities"]["model"][index[key], label]), 1e-12))
            _close(float(row["cross_entropy"]), loss, "MIA 손실이 모델 확률과 다릅니다.")
            _close(float(row["score"]), -loss, "MIA 점수 부호가 다릅니다.")
            selected.append({"sample_id": key[1], "eval_set": key[0], "label": label,
                             "membership": membership, "seed": e.config["seed"]})
            truths.append(membership)
            scores.append(-loss)
        _require(len({(row["eval_set"], row["sample_id"]) for row in selected}) == len(selected), "MIA 표본이 중복됐습니다.")
        rng = random.Random(e.config["seed"])
        expected_selection = []
        for membership in (0, 1):
            _require(Counter(row["label"] for row in selected if row["membership"] == membership) == expected_counts,
                     "MIA의 Member/Non-member 클래스 분포가 다릅니다.")
        for membership, group in ((1, "forget"), (0, "public_test")):
            for label, count in expected_counts.items():
                pool = sorted(sid for sid in e.sets[group] if e.labels[sid] == label)
                ids = pool if len(pool) == count else sorted(rng.sample(pool, count))
                expected_selection.extend({"sample_id": sid, "eval_set": group, "label": label,
                                           "membership": membership, "seed": e.config["seed"]} for sid in ids)
        _require(selected == expected_selection, "MIA 실제 표본이 기록된 시드의 선정 규칙과 다릅니다.")
        _require(selection["selection"] == selected and selection["selection_sha256"] == sha256_json(selected), "MIA 선정 ID 해시가 다릅니다.")
        _close(_metric_value(rows, "forget", "model", "mia_auc"), roc_auc_score(truths, scores), "MIA ROC-AUC가 원자료와 다릅니다.")


def _cost_check(e):
    base_root = Path(e.source["training_dir"])
    base_cost = _json(base_root / "cost.json")
    expected_updates = len(_csv(base_root / "training_history.csv")) * 190 if e.base["model_config"].get("stopping") == "validation_loss_patience1_restore_best" else 950
    _require(base_cost["gradient_updates"] == expected_updates and base_cost["checkpoint_bytes"] == Path(e.source["base_checkpoint"]).stat().st_size
             and math.isfinite(base_cost["base_train_seconds"]) and base_cost["base_train_seconds"] >= 0,
             "Base 비용·업데이트·용량 기록이 다릅니다.")
    for name in e.index["jobs"]:
        if name == "verification":
            continue
        root = e.job(name)
        path = root / "cost.json"
        if name == "schedule":
            continue
        cost = _json(path)
        for key, value in cost.items():
            _require(value is None or (isinstance(value, (int, float)) and not isinstance(value, bool)
                     and math.isfinite(value) and value >= 0), "비용에 유효하지 않은 값이 있습니다.", job=name, field=key)
        if name.startswith("train_"):
            expected = 200
            _require(cost.get("additional_train_seconds") is not None, "추가 학습 시간이 없습니다.")
        elif name.startswith("reference_ft_") or name.endswith("_M2") and name.startswith("unlearn_"):
            expected = 50
            _require(cost.get("unlearn_seconds") is not None and cost.get("replay_seconds") is None, "FT 실행 비용이 다릅니다.")
        elif name.startswith("unlearn_") and name.endswith("_M3"):
            expected = 200 if "early" in name else 40
            _require(cost.get("replay_seconds") is not None, "Replay 실행 시간이 없습니다.")
        else:
            expected = 0
        _require(type(cost.get("gradient_updates")) is int and cost["gradient_updates"] == expected, "업데이트 비용이 실제 프로토콜과 다릅니다.", job=name)
        if name.startswith(("train_", "unlearn_", "reference_ft_")):
            cps = list((root / "checkpoints").glob("*.pt"))
            _require(cost.get("checkpoint_bytes") == sum(path.stat().st_size for path in cps), "체크포인트 저장 비용이 다릅니다.")
        if name.startswith(("predict_", "evaluate_")):
            _require(cost.get("evaluation_seconds") is not None, "평가 실행 시간이 없습니다.")
        if name == "retain_bank":
            _require(cost.get("memory_seconds") is not None, "메모리 처리 시간이 없습니다.")


CHECKS = (
    ("S3-01", "A+B", _source_check), ("S3-02", "A+B", _plans_check),
    ("S3-03", "B+A", _reference_check), ("S3-04", "B", _initial_check),
    ("S3-05", "B+A", _checkpoint_check), ("S3-06", "B+C", _reload_check),
    ("S3-07", "B", _unlearning_check), ("S3-08", "B+C", _rollback_check),
    ("S3-09", "A+B", _accuracy_check), ("S3-10", "A+B", _gap_check),
    ("S3-11", "A+B", _mia_check), ("S3-12", "B+C+A", _cost_check),
)


def verify_condition(config, inputs, output_dir, on_progress=None):
    """한 dataset/seed/scenario의 실제 12개 항목과 C+D 대기 항목을 기록한다."""
    started = time.perf_counter()
    config = validate_config(config)
    _require(isinstance(inputs, dict) and inputs.get("condition_index"), "condition_index 경로가 필요합니다.")
    root = prepare_output_dir(output_dir)
    ensure_new_files(root, ("config.json", "verification_results.csv", "verification_report.json", "run_result.json"))
    evidence = Evidence(config, inputs["condition_index"])
    rows = []
    timestamp = datetime.now(timezone.utc).isoformat()
    details = []
    for position, (check_id, owner, check) in enumerate(CHECKS, start=1):
        status, note = "PASS", "저장된 실제 증거·ID·순서·확률·해시 대조 통과"
        try:
            check(evidence)
        except (ProjectError, OSError, ValueError, KeyError, TypeError, RuntimeError, AssertionError) as error:
            status = "FAIL"
            note = str(error)
            details.append({"check_id": check_id, "error": error.to_dict() if isinstance(error, ProjectError)
                            else {"code": type(error).__name__, "message": str(error)}})
        rows.append({"check_id": check_id, "step": 3, "status": status, "owner": owner,
                     "experiment_id": config.get("experiment_id", ""), "evidence_path": str(evidence.index_path),
                     "checked_at_utc": timestamp, "notes": note})
        emit_progress(on_progress, "verify_step3", position, len(CHECKS), "check")
    all_pass = all(row["status"] == "PASS" for row in rows)
    mode = config["run_mode"]
    status = ("PASS" if mode == "research" else "MOCK_VALIDATED") if all_pass else "FAIL"
    rows.append({"check_id": "S3-13", "step": 3, "status": "NOT_RUN", "owner": "C+D",
                 "experiment_id": config.get("experiment_id", ""), "evidence_path": "", "checked_at_utc": timestamp,
                 "notes": "팀 웹·API·화면 통합 검증은 담당 팀원이 실제 결과로 수행"})
    report = {"schema_version": "1.1", "run_mode": mode, "scope": "B STEP3 S3-01~S3-12",
              "b_step3_status": status, "research_verified": status == "PASS",
              "condition_index": str(evidence.index_path), "condition_index_sha256": file_sha256(evidence.index_path),
              "checks": rows, "failures": details,
              "limitations": ["원본 이미지 재추론은 재로딩 작업의 저장된 확률 증거와 대조한다.",
                              "GPU 복원 실행 여부는 각 실제 작업의 environment.json과 저장 증거에 따른다."]}
    write_json(root / "config.json", config)
    write_csv(root / "verification_results.csv", rows, FIELDS)
    write_json(root / "verification_report.json", report)
    result = make_result([{"kind": "config", "path": "config.json"},
                          {"kind": "verification", "path": "verification_results.csv"},
                          {"kind": "verification_report", "path": "verification_report.json"}],
                         time.perf_counter() - started,
                         metadata={"b_step3_status": status, "research_verified": status == "PASS", "failed_checks": len(details)})
    write_json(root / "run_result.json", result)
    return result
