"""연구 증거를 잘못 PASS 처리했던 회귀를 막는 독립 검증 테스트."""

from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from contracts.step2 import ProjectError, file_sha256
from data_pipeline.step3_schedule import make_batches, make_plans
from validation import step3_verify as verifier


CONFIG = {"schema_version": "1.1", "run_mode": "mock", "dataset_id": "cifar10",
          "dataset_version": "v1", "seed": 21, "scenario": "S1", "experiment_id": "exp_verification_test"}


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_checkpoint_comparison_detects_a_single_changed_parameter():
    left = {"weight": torch.tensor([1.0, 2.0])}
    assert verifier._same_state(left, {"weight": left["weight"].clone()})
    assert not verifier._same_state(left, {"weight": torch.tensor([1.0, 2.01])})


def test_artifact_paths_cannot_escape_the_experiment(tmp_path):
    with pytest.raises(ProjectError):
        verifier._inside(tmp_path, "../outside.pt")


def test_job_rejects_changed_file_even_when_configuration_still_matches(tmp_path):
    root = tmp_path / "exp_test"
    _write(root / "config.json", CONFIG)
    _write(root / "run_result.json", {"artifacts": []})
    files = [{"path": path.name, "bytes": path.stat().st_size, "sha256": file_sha256(path)}
             for path in root.iterdir()]
    evidence = verifier.Evidence.__new__(verifier.Evidence)
    evidence.root, evidence.config, evidence.jobs = tmp_path, CONFIG, {}
    evidence.index = {"jobs": {"training": {"path": "exp_test", "files": files}}}
    _write(root / "run_result.json", {"artifacts": [{"kind": "changed"}]})
    with pytest.raises(ProjectError, match="해시"):
        evidence.job("training")


def test_order_validation_rejects_permutation_with_identical_exposure_counts():
    base = [f"base_{index:05d}" for index in range(9500)]
    episode = [f"episode_{index:04d}" for index in range(500)]
    schedule = {"plans": make_plans(make_batches(base, episode, 21))}
    labels = {sid: index % 10 for index, sid in enumerate(base + episode)}
    observed = {condition: verifier._flatten(plan, condition, labels)
                for condition, plan in schedule["plans"].items()}
    evidence = SimpleNamespace(schedule=schedule, labels=labels, sets={"forget": episode},
                               exposure=lambda job: observed[job.removeprefix("train_")])
    verifier._plans_check(evidence)
    before = Counter(row[4] for row in observed["early"])
    left, right = observed["early"][0], observed["early"][1]
    observed["early"][0] = (*left[:4], right[4], right[5])
    observed["early"][1] = (*right[:4], left[4], left[5])
    assert Counter(row[4] for row in observed["early"]) == before
    with pytest.raises(ProjectError, match="순서"):
        verifier._plans_check(evidence)


def test_mock_evidence_cannot_be_promoted_to_research_pass(tmp_path, monkeypatch):
    index = tmp_path / "index.json"
    _write(index, {})
    monkeypatch.setattr(verifier, "Evidence", lambda config, path: SimpleNamespace(index_path=index))
    monkeypatch.setattr(verifier, "CHECKS", (("S3-01", "B", lambda evidence: None),))
    result = verifier.verify_condition(CONFIG, {"condition_index": index}, tmp_path / "verification")
    assert result["metadata"]["b_step3_status"] == "MOCK_VALIDATED"
    assert result["metadata"]["research_verified"] is False
    report = json.loads((tmp_path / "verification/verification_report.json").read_text(encoding="utf-8"))
    assert report["checks"][-1]["check_id"] == "S3-13"
    assert report["checks"][-1]["status"] == "NOT_RUN"


def test_failed_check_produces_failure_evidence(tmp_path, monkeypatch):
    index = tmp_path / "index.json"
    _write(index, {})
    monkeypatch.setattr(verifier, "Evidence", lambda config, path: SimpleNamespace(index_path=index))

    def fail(evidence):
        raise ProjectError("VALIDATION_FAILED", "실제 Episode 로그 불일치")

    monkeypatch.setattr(verifier, "CHECKS", (("S3-02", "A+B", fail),))
    result = verifier.verify_condition(CONFIG, {"condition_index": index}, tmp_path / "verification")
    assert result["metadata"]["b_step3_status"] == "FAIL"
    assert result["metadata"]["failed_checks"] == 1
    report = json.loads((tmp_path / "verification/verification_report.json").read_text(encoding="utf-8"))
    assert report["failures"][0]["check_id"] == "S3-02"
    assert report["checks"][0]["status"] == "FAIL"
