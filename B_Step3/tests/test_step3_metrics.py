"""고정 Reference, ID 결합, MIA 표본·점수 방향의 회귀 검사."""

import copy
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from contracts.step2 import CLASS_NAMES, ProjectError, file_sha256, write_csv, write_json
from evaluation.step3_metrics import calculate_gaps, calculate_mia, evaluate, select_mia_samples


CONFIG = {"schema_version": "1.1", "run_mode": "mock", "dataset_id": "cifar10",
          "dataset_version": "v1", "seed": 21, "scenario": "S1"}


def probability(first):
    return [first, 1 - first] + [0.0] * 8


def gap_record(sample_id, values, *, eval_set="forget", history="early"):
    return {"sample_id": sample_id, "eval_set": eval_set,
            "class_names": CLASS_NAMES["cifar10"], "feature_pipeline_id": "feat_base",
            "base_model_id": "model_base", "base_checkpoint_sha256": "a" * 64,
            "history": history, "model_probs": values, "knn_probs": values,
            "combined_probs": values}


def test_gap_and_reduction_use_same_reference_and_id_join():
    reference = [gap_record("a", probability(0.8)), gap_record("b", probability(0.6))]
    before = [gap_record("a", probability(0.2)), gap_record("b", probability(0.3))]
    current = [gap_record("b", probability(0.5)), gap_record("a", probability(0.7))]
    gaps, reductions = calculate_gaps(current, reference, before)
    assert gaps[("forget", "model")] == pytest.approx(0.1)
    assert reductions[("forget", "model")] == pytest.approx(0.35)
    assert gaps[("forget", "combined")] == pytest.approx(0.1)


def test_gap_reduction_preserves_negative_worsening():
    reference = [gap_record("a", probability(0.8))]
    before = [gap_record("a", probability(0.7))]
    current = [gap_record("a", probability(0.2))]
    _, reductions = calculate_gaps(current, reference, before)
    assert reductions[("forget", "model")] == pytest.approx(-0.5)


@pytest.mark.parametrize("mutation", ["id", "base", "history", "class_order", "mixed_base"])
def test_gap_rejects_unpaired_inputs(mutation):
    current = [gap_record("a", probability(0.5)), gap_record("b", probability(0.5))]
    reference = copy.deepcopy(current)
    if mutation == "id":
        reference[0]["sample_id"] = "different"
    elif mutation == "base":
        for row in reference:
            row["base_model_id"] = "other_base"
    elif mutation == "history":
        for row in reference:
            row["history"] = "late"
    elif mutation == "class_order":
        for row in reference:
            row["class_names"] = list(reversed(row["class_names"]))
    else:
        reference[1]["base_checkpoint_sha256"] = "b" * 64
    with pytest.raises(ProjectError):
        calculate_gaps(current, reference)


def mia_fixture(scenario, *, invert=False):
    labels, records = {}, []
    member_labels = range(10) if scenario == "S1" else (3,)
    member_count = 50 if scenario == "S1" else 500
    for group, classes, count in (("forget", member_labels, member_count),
                                  ("public_test", range(10), 200)):
        for label in classes:
            for index in range(count):
                sid = f"{group}_{label}_{index:04d}"
                labels[(group, sid)] = label
                confident = group == "forget"
                if invert:
                    confident = not confident
                confidence = 0.9 if confident else 0.1
                vector = [(1 - confidence) / 9] * 10
                vector[label] = confidence
                records.append({"sample_id": sid, "eval_set": group,
                                "experiment_id": "exp_test", "model_id": "model_test",
                                "checkpoint_id": "ckpt_test", "model_probs": vector})
    return labels, records


@pytest.mark.parametrize("scenario,count", [("S1", 500), ("S2", 200)])
def test_mia_selection_is_class_matched_deterministic_and_score_independent(scenario, count):
    config = {**CONFIG, "scenario": scenario}
    labels, records = mia_fixture(scenario)
    original = select_mia_samples(labels, config)
    shuffled_labels = dict(reversed(list(labels.items())))
    assert original == select_mia_samples(shuffled_labels, config)
    members = [row for row in original if row["membership"] == 1]
    nonmembers = [row for row in original if row["membership"] == 0]
    assert len(members) == len(nonmembers) == count
    assert sorted(row["label"] for row in members) == sorted(row["label"] for row in nonmembers)
    if scenario == "S2":
        assert {row["label"] for row in original} == {3}
    auc, samples, report = calculate_mia(records, labels, config)
    assert auc == 1.0
    assert report["member_count"] == report["nonmember_count"] == count
    assert report["selection"] == original
    assert all(row["score"] == -row["cross_entropy"] for row in samples)


def test_mia_never_flips_loss_score_direction():
    labels, records = mia_fixture("S1", invert=True)
    auc, _, report = calculate_mia(records, labels, CONFIG)
    assert auc == 0.0
    assert report["score"] == "-cross_entropy"


def test_mia_tied_model_probabilities_have_auc_half():
    labels, records = mia_fixture("S1")
    for row in records:
        row["model_probs"] = [0.1] * 10
    auc, _, _ = calculate_mia(records, labels, CONFIG)
    assert auc == 0.5


def test_mia_rejects_missing_prediction_or_insufficient_class_pool():
    labels, records = mia_fixture("S1")
    with pytest.raises(ProjectError):
        calculate_mia(records[1:], labels, CONFIG)
    reduced_labels = {key: value for key, value in labels.items()
                      if key[0] != "public_test" or value != 4}
    with pytest.raises(ProjectError):
        select_mia_samples(reduced_labels, CONFIG)


def write_prediction_job(root, records, bank):
    write_json(root / "predictions/model_predictions.json", records)
    write_json(root / "memory_bank/bank.json", bank)
    return root / "predictions/model_predictions.json"


def evaluation_fixture(root):
    prepared = root / "prepared"
    base_ids = [f"cifar10_v1_train_{index:06d}" for index in range(10)]
    episode_ids = ["cifar10_v1_train_000010", "cifar10_v1_train_000011"]
    query_ids = ["cifar10_v1_train_000100", "cifar10_v1_train_000101"]
    selection = [{"sample_id": sid, "class_id": index, "role": "base"}
                 for index, sid in enumerate(base_ids)]
    selection += [{"sample_id": sid, "class_id": index, "role": "episode"}
                  for index, sid in enumerate(episode_ids)]
    write_csv(prepared / "memory_selection.csv", selection, ("sample_id", "class_id", "role"))
    write_csv(prepared / "evaluation_labels.csv", [
        {"eval_set": "validation", "sample_id": sid, "label": label}
        for label, sid in enumerate(query_ids)
    ], ("eval_set", "sample_id", "label"))
    write_json(prepared / "eval_sets.json", {"validation": query_ids})
    write_json(prepared / "data_preparation.json", {
        **CONFIG, "class_names": CLASS_NAMES["cifar10"],
        "output_hashes": {name: file_sha256(prepared / name) for name in
                          ("memory_selection.csv", "evaluation_labels.csv", "eval_sets.json")},
    })
    entries = [{"sample_id": row["sample_id"], "class_id": row["class_id"], "role": row["role"],
                "feature_vector": [float(index == row["class_id"]) for index in range(128)]}
               for row in selection]
    full_bank = {"schema_version": "1.1", "run_mode": "mock", "bank_id": "bank_full",
                 "feature_pipeline_id": "feat_base", "class_names": CLASS_NAMES["cifar10"], "entries": entries}
    retain_bank = {**full_bank, "bank_id": "bank_retain", "entries": entries[:10]}

    def records(phase, first_values, bank, model_id):
        result = []
        knn = [0.2] * 5 + [0.0] * 5
        for sid, first in zip(query_ids, first_values):
            vector = probability(first)
            result.append({
                **gap_record(sid, vector, eval_set="validation"),
                "schema_version": "1.1", "run_mode": "mock", "experiment_id": "exp_" + model_id,
                "model_id": model_id, "checkpoint_id": "ckpt_" + model_id,
                "phase": phase, "step": 200, "modality": "image", "memory_bank_id": bank["bank_id"],
                "knn_probs": knn, "combined_probs": (0.8 * np.asarray(vector) + 0.2 * np.asarray(knn)).tolist(),
                "neighbor_ids": base_ids[:5], "neighbor_distances": [0.1, 0.2, 0.3, 0.4, 0.5], "method": "M0",
            })
        return result

    current = write_prediction_job(root / "current", records("original", [0.7, 0.5], full_bank, "current"), full_bank)
    reference = write_prediction_job(root / "reference", records("reference", [0.8, 0.6], retain_bank, "reference"), retain_bank)
    before = write_prediction_job(root / "before", records("original", [0.2, 0.3], full_bank, "before"), full_bank)
    return prepared, current, reference, before


def test_evaluate_writes_full_precision_fixed_reference_and_null_pending(tmp_path):
    prepared, current, reference, before = evaluation_fixture(tmp_path)
    config = {**CONFIG, "reference_policy": "paired_original", "eval_sets": ["validation"]}
    result = evaluate(config, {"preparation_dir": prepared, "predictions": current,
                               "reference_predictions": reference, "before_predictions": before}, tmp_path / "evaluation")
    report = json.loads((tmp_path / "evaluation/metrics/evaluation_report.json").read_text(encoding="utf-8"))
    assert report["gap_reduction_fixed_reference"] is True
    assert report["reference_prediction_sha256"] == file_sha256(reference)
    assert report["reference"]["model_id"] == "reference"
    assert result["metadata"]["reference_model_id"] == "reference"
    with (tmp_path / "evaluation/metrics/metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    gap = next(row for row in rows if row["metric_name"] == "prediction_gap" and row["prediction_type"] == "model")
    reduction = next(row for row in rows if row["metric_name"] == "gap_reduction" and row["prediction_type"] == "model")
    assert float(gap["value"]) == pytest.approx(0.1)
    assert float(reduction["value"]) == pytest.approx(0.35)
    assert all(row["value"] == "" for row in rows if row["metric_name"] == "mia_auc")
    assert report["holdout_accessed"] is False


def test_missing_reference_stays_pending_and_policy_mismatch_fails(tmp_path):
    prepared, current, reference, _ = evaluation_fixture(tmp_path)
    config = {**CONFIG, "eval_sets": ["validation"]}
    evaluate(config, {"preparation_dir": prepared, "predictions": current}, tmp_path / "pending")
    with (tmp_path / "pending/metrics/metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert all(row["status"] == "pending" and row["value"] == "" for row in rows
               if row["metric_name"] in ("prediction_gap", "gap_reduction"))
    with pytest.raises(ProjectError):
        evaluate({**config, "reference_policy": "paired_finetuned"},
                 {"preparation_dir": prepared, "predictions": current,
                  "reference_predictions": reference}, tmp_path / "wrong_policy")


def test_evaluate_rejects_memory_snapshot_and_cohort_mismatch(tmp_path):
    prepared, current, reference, _ = evaluation_fixture(tmp_path)
    config = {**CONFIG, "eval_sets": ["validation"], "reference_policy": "paired_original"}
    reference_rows = json.loads(reference.read_text(encoding="utf-8"))
    reference_rows[0]["sample_id"] = "cifar10_v1_train_000102"
    reference.write_text(json.dumps(reference_rows), encoding="utf-8")
    with pytest.raises(ProjectError):
        evaluate(config, {"preparation_dir": prepared, "predictions": current,
                          "reference_predictions": reference}, tmp_path / "wrong_ids")
    bank_path = current.parent.parent / "memory_bank/bank.json"
    bank = json.loads(bank_path.read_text(encoding="utf-8"))
    bank["bank_id"] = "different_bank"
    bank_path.write_text(json.dumps(bank), encoding="utf-8")
    with pytest.raises(ProjectError):
        evaluate(config, {"preparation_dir": prepared, "predictions": current}, tmp_path / "wrong_bank")


def test_evaluation_job_has_explicit_prediction_source_and_new_experiment_id(tmp_path):
    prepared, current, reference, before = evaluation_fixture(tmp_path)
    config = {**CONFIG, "eval_sets": ["validation"], "reference_policy": "paired_original",
              "experiment_id": "exp_evaluation_job", "prediction_experiment_id": "exp_current"}
    result = evaluate(config, {"preparation_dir": prepared, "predictions": current,
                               "reference_predictions": reference, "before_predictions": before},
                      tmp_path / "new_evaluation")
    root = tmp_path / "new_evaluation"
    report = json.loads((root / "metrics/evaluation_report.json").read_text(encoding="utf-8"))
    assert report["experiment_id"] == "exp_evaluation_job"
    assert report["prediction_experiment_id"] == report["context"]["experiment_id"] == "exp_current"
    assert report["current_prediction_sha256"] == file_sha256(current)
    assert result["metadata"]["experiment_id"] == "exp_evaluation_job"
    assert result["metadata"]["prediction_experiment_id"] == "exp_current"
    with (root / "metrics/metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows and {row["experiment_id"] for row in rows} == {"exp_evaluation_job"}
    assert {row["model_id"] for row in rows} == {"current"}


@pytest.mark.parametrize("source_id", [None, "wrong_prediction_source", ""])
def test_new_evaluation_id_does_not_silently_relax_source_validation(tmp_path, source_id):
    prepared, current, _, _ = evaluation_fixture(tmp_path)
    config = {**CONFIG, "eval_sets": ["validation"], "experiment_id": "exp_evaluation_job"}
    if source_id is not None:
        config["prediction_experiment_id"] = source_id
    with pytest.raises(ProjectError):
        evaluate(config, {"preparation_dir": prepared, "predictions": current}, tmp_path / "wrong_source")


def test_mia_rows_keep_prediction_source_when_evaluation_id_is_new():
    labels, records = mia_fixture("S1")
    _, samples, report = calculate_mia(records, labels, {**CONFIG, "experiment_id": "exp_evaluation_job"})
    assert {row["experiment_id"] for row in samples} == {"exp_evaluation_job"}
    assert {row["prediction_experiment_id"] for row in samples} == {"exp_test"}
    assert report["experiment_id"] == "exp_evaluation_job"
    assert report["prediction_experiment_id"] == "exp_test"
