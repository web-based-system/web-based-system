"""A의 검증기를 재사용하여 B의 실제 STEP 2 산출물을 검사한다.

웹 API와 화면 검사는 실제 관찰 후 별도로 기록한다. 이 모듈은 학습,
데이터 다운로드, Holdout 정답 접근, 기존 산출물 수정을 수행하지 않는다.
"""

from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from contracts.step2 import (
    ProjectError, emit_progress, ensure_new_files, file_sha256, make_result,
    prepare_output_dir, validate_config, verify_artifact_hashes, write_csv,
    write_json,
)
from data_pipeline.step2_loaders import ImageBatchLoader
from evaluation.step2_metrics import read_prediction_file
from evaluation.step2_validation import (
    validate_m1, validate_memory_bank,
    validate_prediction_records,
)


CHECK_FIELDS = (
    "check_id", "step", "status", "owner", "experiment_id", "evidence_path",
    "checked_at_utc", "notes",
)
EVAL_SETS = ("forget", "retain", "validation", "public_test")


def _require(condition, message, **details):
    if not condition:
        raise ProjectError("VALIDATION_FAILED", message, details)


def _read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _feature_array(vectors):
    import numpy as np

    values = np.asarray(vectors, dtype=np.float64)
    _require(values.ndim == 2 and values.shape[1] == 128,
             "특징 배열은 N×128이어야 합니다.")
    _require(bool(np.isfinite(values).all()), "특징에 유한하지 않은 값이 있습니다.")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return np.divide(values, norms, out=np.zeros_like(values), where=norms != 0)


def _verify_nearest(records, bank, queries):
    """모든 질의의 최근접성을 다시 계산하며 동률은 sample_id로 정렬한다."""
    import numpy as np

    entries = sorted(bank["entries"], key=lambda entry: entry["sample_id"])
    ids = np.asarray([entry["sample_id"] for entry in entries])
    features = _feature_array([entry["feature_vector"] for entry in entries])
    query_ids = [record["sample_id"] for record in records]
    _require(set(query_ids) <= set(queries), "질의 특징이 누락됐습니다.")
    count = 0
    for start in range(0, len(records), 128):
        group = records[start:start + 128]
        vectors = _feature_array([queries[row["sample_id"]] for row in group])
        distances = np.clip(1.0 - vectors @ features.T, 0.0, 2.0)
        for index, row in enumerate(group):
            distance = distances[index]
            distance[ids == row["sample_id"]] = np.inf
            # entries를 ID순으로 정렬했으므로 stable 정렬은 거리 동률 ID순이다.
            nearest = np.argsort(distance, kind="stable")[:5]
            _require(row["neighbor_ids"] == ids[nearest].tolist(),
                     "기록된 이웃이 실제 최근접 이웃과 다릅니다.",
                     sample_id=row["sample_id"])
            np.testing.assert_allclose(
                row["neighbor_distances"], distance[nearest], atol=1e-6, rtol=0,
            )
            count += 1
    return {"nearest_neighbors_recomputed": True, "n_queries": count,
            "distance": "cosine", "k": 5, "tie_policy": "sample_id"}


def _verify_training(root, loader, checkpoint):
    rows = _read_csv(root / "training_ids.csv")
    actual = [row["sample_id"] for row in rows]
    expected = set(loader.eval_sets["retain"])
    _require(len(actual) == len(set(actual)) == 9500 and set(actual) == expected,
             "학습 ID가 Base 9,500장과 정확히 일치하지 않습니다.")
    _require(all(int(row["label"]) == loader.labels[row["sample_id"]] for row in rows),
             "학습 정답이 A의 정답과 다릅니다.")
    schedule_file = _read_json(root / "schedules/base_batches.json")
    _require(schedule_file["schedule_id"] == checkpoint["schedule_id"],
             "학습 일정의 식별자가 체크포인트와 다릅니다.")
    schedule = schedule_file["batches"]
    _require(isinstance(schedule, list) and len(schedule) == 950,
             "Base 학습은 5 Epoch, batch 50의 950 Step이어야 합니다.")
    epochs = {epoch: [] for epoch in range(1, 6)}
    for step, batch in enumerate(schedule, 1):
        _require(batch["step"] == step and batch["epoch"] in epochs,
                 "학습 일정의 Step 또는 Epoch가 잘못됐습니다.")
        batch_ids = batch["sample_ids"]
        _require(len(batch_ids) == len(set(batch_ids)) == 50
                 and set(batch_ids) <= expected,
                 "학습 배치에 Base 외의 ID 또는 중복 ID가 있습니다.")
        epochs[batch["epoch"]].extend(batch_ids)
    _require(all(Counter(ids) == Counter(expected) for ids in epochs.values()),
             "각 Epoch에서 Base 전체를 정확히 한 번 사용해야 합니다.")
    _require(checkpoint["step"] == 950 and checkpoint["epoch"] == 5,
             "체크포인트의 학습 완료 시점이 다릅니다.")
    groups = checkpoint["optimizer_state_dict"]["param_groups"]
    _require(groups and all(abs(group["lr"] - 0.001) < 1e-12 for group in groups),
             "기본 Adam 학습률 기록이 0.001과 다릅니다.")
    _require({"python", "numpy", "torch_cpu", "torch_cuda", "data_loader_generator"}
             <= set(checkpoint["rng_state"]),
             "체크포인트의 난수 상태 기록이 누락됐습니다.")
    history = _read_csv(root / "training_history.csv")
    _require(len(history) == 5 and [int(row["epoch"]) for row in history] == list(range(1, 6)),
             "5 Epoch 학습 이력이 없습니다.")
    return {"base_ids": 9500, "episode_training_ids": 0, "epochs": 5,
            "gradient_updates": 950, "sample_uses": 47500,
            "training_ids_sha256": file_sha256(root / "training_ids.csv"),
            "batch_schedule_sha256": file_sha256(root / "schedules/base_batches.json")}


def _verify_model_features(model, loader, ids, expected, device):
    import numpy as np
    import torch

    model.eval()
    with torch.inference_mode():
        for start in range(0, len(ids), 256):
            batch_ids = ids[start:start + 256]
            batch = loader.load(batch_ids)
            inputs = batch["inputs"].to(device)
            features = model.features(inputs).detach().cpu().numpy()
            _require(features.shape == (len(batch_ids), 128),
                     "모델 특징의 크기가 N×128과 다릅니다.")
            np.testing.assert_allclose(
                features, np.asarray([expected[sid] for sid in batch_ids]),
                atol=1e-6, rtol=1e-5,
            )
    return len(ids)


def verify_step2(config, inputs, output_dir, on_progress=None):
    """실제 체크포인트·입력·예측을 재검증하고 S2-01~09 상태를 저장한다.

    inputs에는 preparation_dir, raw_dir, training_dir, unlearning_dir가 필요하다.
    선택적인 device는 cpu/cuda 등 PyTorch 장치이다. 실패 기록도 보존하며,
    모든 모델 검사 통과 전에는 성공 RunResult를 반환하지 않는다.
    """
    import numpy as np
    import torch
    from ml.step2 import load_model

    started = time.perf_counter()
    config = validate_config(config)
    _require(config["run_mode"] == "research", "정식 검증은 실제 research 결과를 사용해야 합니다.")
    required = ("preparation_dir", "raw_dir", "training_dir", "unlearning_dir")
    _require(isinstance(inputs, dict) and all(inputs.get(name) for name in required),
             "검증 입력 경로가 누락됐습니다.", required=list(required))
    prepared, raw, trained, unlearned = (Path(inputs[name]).resolve() for name in required)
    loader = ImageBatchLoader(prepared, raw)
    for name in ("dataset_id", "dataset_version", "seed", "scenario", "run_mode"):
        _require(loader.metadata[name] == config[name], "검증 설정과 데이터 준비가 다릅니다.", field=name)
    verify_artifact_hashes(prepared, loader.metadata,
                           ("memory_selection.csv", "deletion_manifest.csv", "eval_sets.json"))
    selection = _read_csv(prepared / "memory_selection.csv")
    before_bank = _read_json(trained / "memory_bank/full_bank.json")
    after_bank = _read_json(unlearned / "memory_bank/retain_bank.json")
    before = read_prediction_file(unlearned / "predictions/before.parquet")
    after = read_prediction_file(unlearned / "predictions/after.parquet")
    queries_file = _read_json(unlearned / "query_features.json")
    queries = queries_file["features"]
    device = inputs.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model(trained / "checkpoints/base.pt", device=device)
    experiment_id = after[0]["experiment_id"]
    output = prepare_output_dir(output_dir)
    ensure_new_files(output, ("verification_results.csv", "verification_report.json"))
    reports, rows = {}, []

    def run(check_id, owner, procedure):
        emit_progress(on_progress, "verify_" + check_id, len(rows), 7, "check")
        try:
            reports[check_id] = procedure()
            status, notes = "PASS", "실제 산출물 재검증 통과"
        except Exception as error:
            details = error.to_dict() if isinstance(error, ProjectError) else {
                "code": "VALIDATION_FAILED", "message": str(error),
            }
            reports[check_id] = {"status": "failed", "error": details}
            status, notes = "FAIL", details["message"]
        rows.append({"check_id": check_id, "step": 2, "status": status,
                     "owner": owner, "experiment_id": experiment_id,
                     "evidence_path": "verification_report.json",
                     "checked_at_utc": datetime.now(timezone.utc).isoformat(),
                     "notes": notes})

    def verify_reload():
        report = _read_json(trained / "reload_check.json")
        probe_ids = report["probe_ids"]
        probe = loader.load(probe_ids)["inputs"].to(device)
        model.eval()
        with torch.inference_mode():
            features = model.features(probe)
            probabilities = model.classifier(features).softmax(dim=1)
        _require(tuple(features.shape) == (len(probe_ids), 128), "재로딩 특징 차원이 다릅니다.")
        np.testing.assert_allclose(probabilities.cpu().numpy(), report["before_probs"], atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(features.cpu().numpy(), report["before_features"], atol=1e-6, rtol=1e-5)
        return {"n_probe_images": len(probe_ids), "feature_dimension": 128,
                "prediction_reproduced": True, "checkpoint_has_optimizer_rng": True}

    def verify_frozen_features():
        _require(queries_file["feature_pipeline_id"] == before_bank["feature_pipeline_id"]
                 == after_bank["feature_pipeline_id"] == checkpoint["feature_pipeline_id"],
                 "고정 특징 추출기 ID가 다릅니다.")
        bank_vectors = {entry["sample_id"]: entry["feature_vector"] for entry in before_bank["entries"]}
        # 원래 특징 추출의 ID 순서와 256장 배치 경계를 그대로 재현한다.
        # FP32 계산 경로를 통제하며, 허용 오차는 기존 값으로 유지한다.
        bank_count = _verify_model_features(model, loader, list(bank_vectors), bank_vectors, device)
        expected_query_ids = {sid for name in EVAL_SETS for sid in loader.eval_sets[name]}
        _require(set(queries) == expected_query_ids, "질의 특징의 ID가 평가 집합과 다릅니다.")
        query_counts = {}
        for name in EVAL_SETS:
            query_counts[name] = _verify_model_features(
                model, loader, loader.eval_sets[name], queries, device,
            )
        return {"feature_pipeline_id": checkpoint["feature_pipeline_id"],
                "bank_features_recomputed": bank_count,
                "query_features_recomputed": sum(query_counts.values()),
                "query_cohort_counts": query_counts,
                "extraction_batch_protocol": {
                    "batch_size": 256, "bank_order": "memory_bank.entries",
                    "query_order": "eval_sets.json per cohort",
                    "batch_boundary_reset": "each cohort",
                },
                "source_checkpoint_sha256": file_sha256(trained / "checkpoints/base.pt")}

    def verify_nearest():
        full = _verify_nearest(before, before_bank, queries)
        retained = _verify_nearest(after, after_bank, queries)
        bank_ids = {entry["sample_id"] for entry in before_bank["entries"]}
        queried_ids = {row["sample_id"] for row in before}
        covered_roles = {entry["role"] for entry in before_bank["entries"]
                         if entry["sample_id"] in queried_ids}
        _require(covered_roles == {"base", "episode"}, "Base와 Episode의 자기 제외를 모두 검사해야 합니다.")
        return {"before": full, "after": retained, "memory_samples_queried":
                len(bank_ids & queried_ids)}

    def verify_probabilities():
        expected_ids = [sid for name in EVAL_SETS for sid in loader.eval_sets[name]]
        for records in (before, after):
            for name in EVAL_SETS:
                actual_ids = [row["sample_id"] for row in records if row["eval_set"] == name]
                _require(len(actual_ids) == len(set(actual_ids))
                         and set(actual_ids) == set(loader.eval_sets[name]),
                         "평가 집합 예측이 전체 명단과 다릅니다.", eval_set=name)
        return {"before": validate_prediction_records(before, before_bank, expected_sample_ids=expected_ids),
                "after": validate_prediction_records(after, after_bank, expected_sample_ids=expected_ids)}

    run("S2-01", "B", lambda: _verify_training(trained, loader, checkpoint))
    run("S2-02", "B", verify_reload)
    run("S2-03", "A+B", lambda: validate_memory_bank(before_bank, selection, config=config))
    run("S2-04", "B", verify_frozen_features)
    run("S2-05", "B", verify_nearest)
    run("S2-06", "B+A", verify_probabilities)
    run("S2-07", "B+A", lambda: validate_m1(
        before_bank, after_bank, selection, before, after,
        trained / "checkpoints/base.pt", unlearned / "checkpoints/after_m1.pt", config=config,
    ))
    for check_id, owner in (("S2-08", "C"), ("S2-09", "C+D")):
        rows.append({"check_id": check_id, "step": 2, "status": "NOT_RUN", "owner": owner,
                     "experiment_id": experiment_id, "evidence_path": "",
                     "checked_at_utc": "", "notes": "실제 API·화면 동작을 별도로 확인해야 함"})
    passed = all(row["status"] == "PASS" for row in rows[:7])
    report = {"schema_version": "1.1", "run_mode": "research", "experiment_id": experiment_id,
              "b_step2_status": "PASS" if passed else "FAIL", "web_status": "NOT_RUN",
              "checks": reports, "holdout_labels_accessed": False,
              "input_sha256": {"before_checkpoint": file_sha256(trained / "checkpoints/base.pt"),
                               "after_checkpoint": file_sha256(unlearned / "checkpoints/after_m1.pt"),
                               "before_bank": file_sha256(trained / "memory_bank/full_bank.json"),
                               "after_bank": file_sha256(unlearned / "memory_bank/retain_bank.json"),
                               "before_predictions": file_sha256(unlearned / "predictions/before.parquet"),
                               "after_predictions": file_sha256(unlearned / "predictions/after.parquet")},
              "elapsed_seconds": time.perf_counter() - started}
    write_csv(output / "verification_results.csv", rows, CHECK_FIELDS)
    write_json(output / "verification_report.json", report)
    if not passed:
        raise ProjectError("VALIDATION_FAILED", "STEP 2 모델 검증 실패 항목이 있습니다.",
                           {"failed_checks": [row["check_id"] for row in rows if row["status"] == "FAIL"],
                            "report": str(output / "verification_report.json")})
    emit_progress(on_progress, "verify_complete", 7, 7, "check")
    return make_result([
        {"kind": "verification", "path": "verification_results.csv"},
        {"kind": "verification_report", "path": "verification_report.json"},
    ], time.perf_counter() - started, metadata={"b_step2_status": "PASS", "web_status": "NOT_RUN"})
