"""갱신 CNN과 고정 Base 특징의 분리, 원본 입력·캐시 출처의 회귀 검사."""

import json

import numpy as np
import pyarrow.parquet as parquet
import pytest
import torch
from torch import nn

from contracts.step2 import CLASS_NAMES, ProjectError, file_sha256, write_csv, write_json
from ml import step3_prediction


class DistinctFeatureCNN(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(scale)))
        self.seen_inputs = []

    def extract_features(self, inputs):
        self.seen_inputs.append(inputs.detach().cpu().clone())
        features = torch.zeros((len(inputs), 128), dtype=inputs.dtype, device=inputs.device)
        features[:, 0] = inputs[:, 0, 0, 0] * self.scale
        features[:, 1] = inputs[:, 1, 0, 0]
        return features

    def forward(self, inputs):
        features = self.extract_features(inputs)
        logits = torch.zeros((len(inputs), 10), dtype=inputs.dtype, device=inputs.device)
        logits[:, 0] = features[:, 0]
        logits[:, 1] = -features[:, 0]
        return logits


@pytest.fixture
def prediction_case(tmp_path, monkeypatch):
    prepared, raw = tmp_path / "prepared", tmp_path / "raw"
    raw.mkdir()
    config = {"schema_version": "1.1", "run_mode": "mock", "dataset_id": "cifar10",
              "dataset_version": "v1", "seed": 21, "scenario": "S1", "device": "cpu",
              "class_names": CLASS_NAMES["cifar10"]}
    write_json(prepared / "data_preparation.json", config)
    base_path, current_path = tmp_path / "base.pt", tmp_path / "current.pt"
    base_path.write_bytes(b"mock-base-checkpoint")
    current_path.write_bytes(b"mock-current-checkpoint")
    base_ids = [f"cifar10_v1_train_{index:06d}" for index in range(1000)]
    episode_ids = [f"cifar10_v1_train_{index:06d}" for index in range(1000, 1500)]
    selection = [{"sample_id": sid, "class_id": index // 100, "role": "base"}
                 for index, sid in enumerate(base_ids)]
    selection += [{"sample_id": sid, "class_id": index // 50, "role": "episode"}
                  for index, sid in enumerate(episode_ids)]
    write_csv(prepared / "memory_selection.csv", selection, ("sample_id", "class_id", "role"))
    def first_channel(label):
        return 0.25 if label == 0 else 0.75 if label == 1 else -0.75

    label_of = {row["sample_id"]: row["class_id"] for row in selection}
    bank = {"schema_version": "1.1", "run_mode": "mock", "bank_id": "bank_full",
            "feature_pipeline_id": "feat_base", "model_id": "model_base",
            "checkpoint_sha256": file_sha256(base_path), "class_names": CLASS_NAMES["cifar10"],
            "entries": [{"sample_id": row["sample_id"], "class_id": row["class_id"],
                         "role": row["role"],
                         "feature_vector": [first_channel(row["class_id"]), 0.5] + [0.0] * 126}
                        for row in reversed(selection)]}
    bank_path = tmp_path / "bank.json"
    write_json(bank_path, bank)

    class PreparedLoader:
        preparation_dir = prepared
        metadata = config
        eval_sets = {"forget": [episode_ids[0]], "retain": [base_ids[0]],
                     "validation": ["cifar10_v1_train_002000"],
                     "public_test": ["cifar10_v1_test_000000"]}

        def load(self, ids):
            inputs = torch.empty((len(ids), 3, 32, 32), dtype=torch.float32)
            for index, sample_id in enumerate(ids):
                inputs[index, 0] = first_channel(label_of.get(sample_id, 0))
            inputs[:, 1] = 0.5
            inputs[:, 2] = -0.75
            return {"sample_ids": list(ids), "inputs": inputs,
                    "labels": torch.zeros(len(ids), dtype=torch.int64)}

    base_model, current_model = DistinctFeatureCNN(1), DistinctFeatureCNN(7)
    base = {"model_id": "model_base", "checkpoint_id": "ckpt_base", "experiment_id": "exp_base",
            "phase": "base", "step": 950, "config": config, "feature_pipeline_id": "feat_base",
            "preparation_sha256": file_sha256(prepared / "data_preparation.json")}
    checkpoint = {**base, "model_id": "model_current", "base_model_id": "model_base",
                  "checkpoint_id": "ckpt_current", "experiment_id": "exp_current",
                  "phase": "original", "step": 200, "history": "early"}

    def load_model(path, device="cpu"):
        if str(path) == str(base_path):
            return base_model.to(device).eval(), base
        return current_model.to(device).eval(), checkpoint

    monkeypatch.setattr(step3_prediction, "ImageBatchLoader", lambda *args: PreparedLoader())
    monkeypatch.setattr(step3_prediction, "load_model", load_model)
    inputs = {"preparation_dir": prepared, "raw_dir": raw, "base_checkpoint": base_path,
              "checkpoint": current_path, "bank": bank_path}
    return {"config": config, "inputs": inputs, "base": base, "checkpoint": checkpoint,
            "base_model": base_model, "current_model": current_model, "loader": PreparedLoader()}


def build_context(case):
    paths = case["inputs"]
    return step3_prediction.cache_context(paths["preparation_dir"], paths["raw_dir"],
                                          paths["base_checkpoint"], paths["bank"])


def test_changed_classifier_uses_frozen_base_features_and_preserves_normalized_inputs(prediction_case):
    case = prediction_case
    context = build_context(case)
    frozen_features = {name: value["features"].copy() for name, value in context["cohorts"].items()}
    before = step3_prediction.predict_records(case["current_model"], case["checkpoint"], context)
    with torch.inference_mode():
        updated_query = case["current_model"].extract_features(context["cohorts"]["retain"]["inputs"])[0].numpy()
    _, wrong_neighbors, _ = step3_prediction.NeighborIndex(context["bank"]).search(
        context["cohorts"]["retain"]["sample_ids"][0], updated_query,
    )
    correct_neighbors = next(row["neighbor_ids"] for row in before if row["eval_set"] == "retain")
    assert wrong_neighbors != correct_neighbors
    with torch.no_grad():
        case["current_model"].scale.fill_(3)
    after = step3_prediction.predict_records(case["current_model"], case["checkpoint"], context)
    assert before[0]["model_probs"] != after[0]["model_probs"]
    for left, right in zip(before, after):
        assert left["knn_probs"] == right["knn_probs"]
        assert left["neighbor_ids"] == right["neighbor_ids"]
        assert left["neighbor_distances"] == right["neighbor_distances"]
    for name, expected in frozen_features.items():
        np.testing.assert_array_equal(context["cohorts"][name]["features"], expected)
    for model in (case["base_model"], case["current_model"]):
        for inputs in model.seen_inputs:
            assert set(inputs[:, 0, 0, 0].tolist()) <= {0.25, 0.75, -0.75}
            assert torch.all(inputs[:, 1] == 0.5)
            assert torch.all(inputs[:, 2] == -0.75)


def test_self_exclusion_and_id_ties_ignore_bank_order(prediction_case):
    case = prediction_case
    context = build_context(case)
    records = step3_prediction.predict_records(case["current_model"], case["checkpoint"], context)
    base_query = next(row for row in records if row["eval_set"] == "retain")
    assert base_query["neighbor_ids"] == [f"cifar10_v1_train_{index:06d}" for index in range(1, 6)]
    for row in records:
        assert row["sample_id"] not in row["neighbor_ids"]
        assert row["neighbor_ids"] == sorted(row["neighbor_ids"])


@pytest.mark.parametrize("which", ["base_checkpoint", "bank", "preparation"])
def test_cached_prediction_rejects_changed_artifact_hash(prediction_case, tmp_path, which):
    case = prediction_case
    context = build_context(case)
    if which == "preparation":
        path = case["inputs"]["preparation_dir"] / "data_preparation.json"
    else:
        path = case["inputs"][which]
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ProjectError):
        step3_prediction.predict(case["config"], {**case["inputs"], "context": context}, tmp_path / "bad_hash")


@pytest.mark.parametrize("field", ["base_model_id", "feature_pipeline_id", "preparation_sha256"])
def test_prediction_rejects_incompatible_classifier_lineage(prediction_case, field):
    case = prediction_case
    context = build_context(case)
    checkpoint = {**case["checkpoint"], field: "different"}
    with pytest.raises(ProjectError):
        step3_prediction.predict_records(case["current_model"], checkpoint, context)


def test_prediction_parquet_roundtrip_and_provenance(prediction_case, tmp_path):
    case = prediction_case
    context = build_context(case)
    expected = step3_prediction.predict_records(case["current_model"], case["checkpoint"], context)
    result = step3_prediction.predict(case["config"], {**case["inputs"], "context": context}, tmp_path / "prediction")
    output = tmp_path / "prediction"
    actual = parquet.read_table(output / "predictions/model_predictions.parquet").to_pylist()
    assert actual == expected
    assert result["metadata"]["prediction_count"] == 4
    assert "label" not in actual[0]
    provenance = json.loads((output / "prediction_provenance.json").read_text(encoding="utf-8"))
    assert provenance["query_feature_source"] == "frozen_base_checkpoint"
    assert provenance["base_checkpoint_sha256"] == file_sha256(case["inputs"]["base_checkpoint"])
    cost = json.loads((output / "cost.json").read_text(encoding="utf-8"))
    assert cost["memory_seconds"] is None
    assert cost["gradient_updates"] == 0
    assert cost["evaluation_seconds"] >= 0
