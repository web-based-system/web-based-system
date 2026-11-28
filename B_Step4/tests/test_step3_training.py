"""CPU mock fixture로 일정·복원·실행 증거를 검사한다. 정식 이미지 연구 결과와 구분한다."""

from collections import Counter
import csv
import json
from pathlib import Path
import random
import sys

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contracts.step2 import ProjectError, file_sha256, validate_config
from data_pipeline.step3_schedule import build_schedule, load_schedule
from ml import history_training as training


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(4, 10)

    def forward(self, inputs):
        return self.classifier(inputs)


class SyntheticLoader:
    def __init__(self, prepared, raw):
        self.preparation_dir = Path(prepared)
        self.metadata = json.loads((self.preparation_dir / "data_preparation.json").read_text(encoding="utf-8"))
        self.eval_sets = json.loads((self.preparation_dir / "eval_sets.json").read_text(encoding="utf-8"))

    def load(self, ids):
        indices = np.asarray([int(sid.rsplit("_", 1)[1]) for sid in ids])
        vectors = np.stack([(indices % 10) / 10, ((indices // 10) % 10) / 10,
                            np.sin(indices), np.cos(indices)], axis=1).astype(np.float32)
        return {"sample_ids": list(ids), "inputs": torch.from_numpy(vectors),
                "labels": torch.from_numpy(indices % 10).long()}


@pytest.fixture
def source(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(training, "build_model", lambda _: TinyCNN())
    monkeypatch.setattr(training, "_loader", SyntheticLoader)
    config = validate_config({"schema_version": "1.1", "run_mode": "mock", "dataset_id": "cifar10",
                              "dataset_version": "v1", "seed": 21, "scenario": "S1", "device": "cpu"})
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    (prepared / "data_preparation.json").write_text(json.dumps(config), encoding="utf-8")
    ids = [f"cifar10_v1_train_{index:06d}" for index in range(10032)]
    sets = {"retain": ids[:9500], "forget": ids[9500:10000], "validation": ids[10000:]}
    (prepared / "eval_sets.json").write_text(json.dumps(sets), encoding="utf-8")
    base = tmp_path / "base.pt"
    torch.manual_seed(77)
    torch.save({"model_state_dict": TinyCNN().state_dict(), "config": config, "phase": "base",
                "model_id": "model_mock_base", "feature_pipeline_id": "feat_mock_base",
                "model_config": {"architecture": "mock_tiny", "feature_dim": 4, "num_classes": 10},
                "preparation_sha256": file_sha256(prepared / "data_preparation.json")}, base)
    schedule_root = tmp_path / "schedule"
    build_schedule(config, {"preparation_dir": prepared}, schedule_root)
    inputs = {"preparation_dir": prepared, "raw_dir": tmp_path / "synthetic_raw",
              "base_checkpoint": base, "schedule": schedule_root / "schedules/batch_schedule.json"}
    return config, inputs, tmp_path


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _same_state(left, right):
    assert left.keys() == right.keys()
    for key in left:
        assert torch.equal(left[key], right[key]), key


def test_schedule_same_batches_exposure_and_tampering(source):
    config, inputs, _ = source
    schedule = load_schedule(inputs["schedule"], config, inputs["preparation_dir"])
    early, late = schedule["plans"]["early"], schedule["plans"]["late"]
    assert early[:40] == [{**row, "step": index + 1} for index, row in enumerate(late[160:])]
    assert [row["sample_ids"] for row in early[40:]] == [row["sample_ids"] for row in late[:160]]
    episode = set(_read(Path(inputs["preparation_dir"]) / "eval_sets.json")["forget"])
    for condition in ("early", "late"):
        counts = Counter(sid for row in schedule["plans"][condition] for sid in row["sample_ids"] if sid in episode)
        assert len(counts) == 500 and set(counts.values()) == {4}
    for condition in ("r_early", "r_late"):
        assert not episode.intersection(sid for row in schedule["plans"][condition] for sid in row["sample_ids"])
    corrupted = _read(inputs["schedule"])
    corrupted["batches"]["E"][0][0] = corrupted["batches"]["B_core"][0][0]
    Path(inputs["schedule"]).write_text(json.dumps(corrupted), encoding="utf-8")
    with pytest.raises(ProjectError):
        load_schedule(inputs["schedule"], config, inputs["preparation_dir"])


@pytest.mark.parametrize("history", ["early", "late"])
def test_actual_checkpoint_reload_rollback_and_ft(source, history):
    config, inputs, root = source
    original_root, reference_root = root / (history + "_original"), root / (history + "_reference")
    original = training.train({**config, "operation": "train_original", "history": history}, inputs, original_root)
    reference = training.train({**config, "operation": "train_reference", "history": history}, inputs, reference_root)
    assert original["cost"]["gradient_updates"] == reference["cost"]["gradient_updates"] == 200
    checks = _read(original_root / "checkpoints/reload_checks.json")["checks"]
    assert [row["step"] for row in checks] == [0, 40, 100, 160, 200]
    assert all(row["status"] == "PASS" and row["maxdiff"] == 0 for row in checks)
    _, fresh_optimizer, checkpoint0 = training.load_checkpoint(original_root / f"checkpoints/{history}_step000.pt")
    assert not fresh_optimizer.state and not checkpoint0["optimizer_state_dict"]["state"]
    assert checkpoint0["phase"] == "original" and checkpoint0["run_mode"] == "mock"
    step = 0 if history == "early" else 160
    original_checkpoint = original_root / original["metadata"]["checkpoint"]
    rollback_checkpoint = original_root / f"checkpoints/{history}_step{step:03d}.pt"
    replay_root = root / (history + "_rollback")
    replay = training.unlearn_model({**config, "method": "M3", "history": history},
        {**inputs, "checkpoint": original_checkpoint, "rollback_checkpoint": rollback_checkpoint}, replay_root)
    _, _, replay_checkpoint = training.load_checkpoint(replay_root / replay["metadata"]["checkpoint"])
    _, _, reference_checkpoint = training.load_checkpoint(reference_root / reference["metadata"]["checkpoint"])
    _same_state(replay_checkpoint["model_state_dict"], reference_checkpoint["model_state_dict"])
    assert replay["cost"]["gradient_updates"] == (200 if history == "early" else 40)
    assert _read(replay_root / "method_config.json")["params"]["steps"] == replay["cost"]["gradient_updates"]
    assert replay_checkpoint["step"] == 200 and replay_checkpoint["executed_plan"] == reference_checkpoint["executed_plan"]
    with (original_root / "schedules/exposure_log.csv").open(encoding="utf-8", newline="") as stream:
        exposure = list(csv.DictReader(stream))
    assert len(exposure) == 10000
    assert sum(row["batch_set"] == "E" for row in exposure) == 2000
    assert sum(row["role"] == "episode" for row in exposure) == 2000
    assert all(row["position"] == row["batch_position"] for row in exposure)
    fine_tune_root = root / (history + "_ft")
    fine_tune = training.unlearn_model({**config, "method": "M2", "history": history},
        {**inputs, "checkpoint": original_checkpoint}, fine_tune_root)
    _, _, ft_checkpoint = training.load_checkpoint(fine_tune_root / fine_tune["metadata"]["checkpoint"])
    assert fine_tune["cost"]["gradient_updates"] == 50 and ft_checkpoint["step"] == 250
    assert _read(fine_tune_root / "method_config.json")["model_role"] == "original"
    assert all(row["batch_set"] == "retain" for row in ft_checkpoint["executed_plan"][200:])
    assert ft_checkpoint["feature_pipeline_id"] == checkpoint0["feature_pipeline_id"]
    original_hash = file_sha256(original_checkpoint)
    with pytest.raises(ProjectError):
        training.train({**config, "operation": "train_original", "history": history}, inputs, original_root)
    assert file_sha256(original_checkpoint) == original_hash


def test_restore_full_rng_and_adam_state(source):
    config, inputs, root = source
    output = root / "rng_original"
    request = {**config, "operation": "train_original", "history": "late"}
    output.mkdir()
    (output / "config.json").write_text(json.dumps(request), encoding="utf-8")
    declared_hash = file_sha256(output / "config.json")
    training.train(request, inputs, output)
    assert file_sha256(output / "config.json") == declared_hash
    path = output / "checkpoints/late_step160.pt"
    _, optimizer, saved = training.load_checkpoint(path, restore_rng=True)
    first = (random.random(), np.random.random(), torch.rand(4))
    _, reloaded_optimizer, _ = training.load_checkpoint(path, restore_rng=True)
    second = (random.random(), np.random.random(), torch.rand(4))
    assert first[:2] == second[:2] and torch.equal(first[2], second[2])
    assert saved["rng_state"]["torch_cpu"].device.type == "cpu"
    assert saved["rng_state"]["torch_cuda"] == []
    assert saved["optimizer_state_dict"]["state"]
    for left, right in zip(optimizer.state_dict()["state"].values(), reloaded_optimizer.state_dict()["state"].values()):
        _same_state(left, right)


def test_protocol_hash_excludes_job_ids_and_device(source):
    config, inputs, _ = source
    schedule = load_schedule(inputs["schedule"], config, inputs["preparation_dir"])
    first = {**config, "operation": "train_original", "history": "early", "experiment_id": "exp_first", "model_id": "model_first"}
    second = {**first, "experiment_id": "exp_second", "model_id": "model_second", "job_id": "job_second", "device": "cuda"}
    assert training._protocol_hash(first, schedule, inputs, training.TRAINING_CONFIG) == training._protocol_hash(second, schedule, inputs, training.TRAINING_CONFIG)


def test_step4_b2_b3_ft_start_from_the_same_original(source):
    config, inputs, root = source
    config.update({"step4": True, "model_variant": "B2", "history": "early"})
    base = torch.load(inputs["base_checkpoint"], map_location="cpu", weights_only=True)
    base["config"] = {**base["config"], "model_variant": "B2"}
    torch.save(base, inputs["base_checkpoint"])
    original_root = root / "original_b2"
    trained = training.train({**config, "operation": "train_original"}, inputs, original_root)
    original_path = original_root / trained["metadata"]["checkpoint"]
    original_hash = file_sha256(original_path)
    checkpoints = []
    for variant, lr in (("B2", 1e-4), ("B3", 5e-5)):
        ft_root = root / variant
        request = {**config, "model_variant": variant, "method": "M2", "method_params": {"learning_rate": lr}}
        result = training.unlearn_model(request, {**inputs, "checkpoint": original_path}, ft_root)
        method = _read(ft_root / "method_config.json")
        assert method["source_checkpoint_sha256"] == original_hash
        assert method["params"]["learning_rate"] == lr
        assert result["cost"]["gradient_updates"] == 50
        _, optimizer, checkpoint = training.load_checkpoint(ft_root / result["metadata"]["checkpoint"])
        assert optimizer.param_groups[0]["lr"] == lr
        checkpoints.append(checkpoint)
    assert file_sha256(original_path) == original_hash
    assert checkpoints[0]["executed_plan"] == checkpoints[1]["executed_plan"]
    assert any(not torch.equal(value, checkpoints[1]["model_state_dict"][key])
               for key, value in checkpoints[0]["model_state_dict"].items())
