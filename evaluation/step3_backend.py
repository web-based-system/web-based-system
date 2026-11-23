"""팀 Step3 저장 NPZ를 A의 비교용 확률 레코드로 변환하는 명시적 어댑터.

현재 backend는 Retain을 메모리의 Base 표본(정식1000개)만 저장한다. 이 모듈은
빠진8500개나 Validation 예측을 만들지 않으며, 변환 성공을 정식 전체 평가의
성공으로 표시하지 않는다. 체크포인트 pickle은 읽지 않고 파일 해시만 기록한다.
"""

from pathlib import Path
import json
import time

from contracts.step2 import (
    ProjectError, emit_progress, ensure_new_files, file_sha256, make_result,
    prepare_output_dir, sha256_json, write_csv, write_json,
)
from contracts.step3 import load_preparation, validate_step3_config
from .step2_backend import _npz, _strings, _labels, _probabilities

SETS = {"forget": "forget", "retain": "retain", "test": "public_test"}
CONDITIONS = ("early", "late", "r_early", "r_late")
STEPS = (0, 40, 100, 160, 200)
OUTPUTS = ("before_predictions.jsonl", "after_predictions.jsonl", "reference_predictions.jsonl",
           "comparison_config.json", "backend_import_report.json")


def _fail(message, *, code="INVALID_CONFIG", **details):
    raise ProjectError(code, message, details)


def _json(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        json.dumps(value, allow_nan=False)
        return value
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        raise ProjectError("INVALID_CONFIG", "backend JSON 파일을 읽을 수 없습니다.", {"path": str(path), "reason": str(exc)}) from exc


def _sha(path):
    try:
        return file_sha256(path)
    except OSError as exc:
        raise ProjectError("NOT_FOUND", "backend 입력 파일이 없습니다.", {"path": str(path)}) from exc


def _config(config):
    config = validate_step3_config(config, operation="evaluate")
    for field in ("source_experiment_id", "source_base_model_id", "comparison_group_id"):
        if not isinstance(config.get(field), str) or not config[field].strip():
            _fail("원본 실험·Base 모델과 비교 그룹을 명시하세요.", field=field)
    if config.get("history") not in ("early", "late") or config.get("method") not in ("M1", "M2", "M3"):
        _fail("backend 변환은 history=early/late, method=M1/M2/M3를 지원합니다.")
    if config.get("model_variant") not in ("B0", "B1", "B2", "B3"):
        _fail("호출자가 model_variant를 명시해야 합니다.")
    if config.get("reference_policy") not in ("paired_original", "paired_finetuned"):
        _fail("Reference 정책을 명시하세요.")
    if config["reference_policy"] == "paired_finetuned" and config["method"] != "M2":
        _fail("paired_finetuned는 M2 결과에 적용합니다.")
    if config.get("extra_reference_policies"):
        _fail("backend 변환은 한 Reference 정책씩 실행하세요. 추가 정책은 별도 변환 폴더를 사용합니다.")
    if config.get("memory_selection_policy", "a_python_v1") != "backend_numpy_v1":
        _fail("실제 backend의 메모리 선정과 일치하도록 backend_numpy_v1으로 준비하세요.", code="CONFLICT")
    if config["run_mode"] == "research" and "backend_subset_sizes" in config:
        _fail("연구용 backend 코호트 크기를 재정의할 수 없습니다.")
    expected = {"forget": 500, "retain": 1000, "public_test": 2000}
    if "backend_subset_sizes" in config:
        supplied = config["backend_subset_sizes"]
        if (not isinstance(supplied, dict) or set(supplied) != set(expected)
                or any(type(n) is not int or n <= 0 for n in supplied.values())):
            _fail("mock backend_subset_sizes는 세 코호트의 양의 정수 크기여야 합니다.")
        expected = dict(supplied)
    return config, expected


def _source_metadata(config, metadata, prepared):
    if not isinstance(metadata, dict):
        _fail("experiment_metadata는 GET 실험 응답 객체여야 합니다.")
    required = {"experiment_id": config["source_experiment_id"], "model_id": config["source_base_model_id"],
                "run_mode": config["run_mode"]}
    for field, value in required.items():
        if metadata.get(field) != value:
            _fail("원본 실험 metadata와 선언 설정이 다릅니다.", code="CONFLICT", field=field)
    if metadata.get("schema_version") != "1.1" or metadata.get("status") != "succeeded":
        _fail("완료된 v1.1 실험 metadata가 필요합니다.", code="CONFLICT")
    source_config = metadata.get("config")
    if (not isinstance(source_config, dict) or type(source_config.get("seed")) is not int
            or source_config["seed"] != config["seed"] or source_config.get("model_id") != config["source_base_model_id"]):
        _fail("원본 실험의 seed/Base 모델 설정이 다릅니다.", code="CONFLICT")
    for field in ("dataset_id", "dataset_version", "scenario"):
        if field in source_config and source_config[field] != config[field]:
            _fail("원본 실험의 선택적 조건이 다릅니다.", code="CONFLICT", field=field)
    source_split = prepared["metadata"].get("source_split_id")
    source_request = prepared["metadata"].get("source_request_id")
    if source_split is not None and metadata.get("split_id") != source_split:
        _fail("원본 실험과 준비 자료의 source split ID가 다릅니다.", code="CONFLICT")
    if source_request is not None and metadata.get("deletion_request_id") != source_request:
        _fail("원본 실험과 준비 자료의 source 삭제 요청 ID가 다릅니다.", code="CONFLICT")


def _history_and_metrics(history, metrics):
    if (not isinstance(history, dict) or history.get("checkpoint_steps") != list(STEPS)
            or any(type(step) is not int for step in history["checkpoint_steps"])):
        _fail("backend history의 저장 Step이 다릅니다.")
    runs = history.get("runs")
    if (not isinstance(runs, list) or len(runs) != 4
            or any(not isinstance(r, dict) or not isinstance(r.get("run"), str) for r in runs)
            or {r["run"] for r in runs} != set(CONDITIONS)):
        _fail("backend history에는 네 조건이 정확히 한 번씩 필요합니다.")
    indexed = {}
    for run in runs:
        cond = run["run"]
        reference = "r_" + cond if cond in ("early", "late") else None
        if run.get("reference") != reference:
            _fail("backend 학습 이력과 대응 Reference가 다릅니다.", condition=cond)
        for key in ("points", "checkpoints"):
            values = run.get(key)
            if (not isinstance(values, list) or len(values) != len(STEPS)
                    or any(not isinstance(row, dict) for row in values)
                    or any(type(row.get("step")) is not int for row in values)
                    or [row.get("step") for row in values] != list(STEPS)):
                _fail("backend 학습 이력의 Step 목록이 다릅니다.", condition=cond, field=key)
        indexed[cond] = run
    rows = metrics.get("rows") if isinstance(metrics, dict) else None
    pairs = {(hist, method) for hist in ("early", "late") for method in ("M0", "M1", "M2", "M3")}
    if (not isinstance(rows, list) or len(rows) != len(pairs)
            or any(not isinstance(row, dict) or not isinstance(row.get("history"), str) or not isinstance(row.get("method"), str) for row in rows)
            or {(row.get("history"), row.get("method")) for row in rows} != pairs):
        _fail("backend metrics에는 Early/Late × M0~M3가 필요합니다.")
    for row in rows:
        if row.get("reference") != "r_" + row["history"]:
            _fail("backend 지표의 대응 Reference가 다릅니다.")
    return indexed


def _expected_keys():
    result = set()
    for subset in SETS:
        result.update({subset + "_ids", subset + "_labels", "knn_orig_" + subset, "knn_del_" + subset})
        result.update(f"cnn_{condition}_step{step:03d}_{subset}" for condition in CONDITIONS for step in STEPS)
        result.update(f"cnn_{hist}_{method}_{subset}" for hist in ("early", "late") for method in ("M2", "M3"))
        result.update(f"{hist}_M2_ref_ft_{subset}" for hist in ("early", "late"))
    return result


def _arrays(config, prepared, path, sizes):
    arrays = _npz(path)
    expected = _expected_keys()
    if set(arrays) != expected:
        _fail("backend 실험 NPZ 키가 정확한 저장 프로토콜과 다릅니다.", missing=sorted(expected-set(arrays)), unexpected=sorted(set(arrays)-expected))
    ids_by_set, labels_by_set, checked, styles = {}, {}, {}, set()
    expected_base = {row["sample_id"] for row in prepared["selection"] if row["role"] == "base"}
    for source, canonical_set in SETS.items():
        raw_ids = _strings(arrays[source + "_ids"], source + "_ids")
        ids = []
        for raw in raw_ids:
            if raw not in prepared["aliases"]:
                _fail("예측에 준비 자료 밖의 ID가 있습니다.", code="CONFLICT", sample_id=raw)
            sid = prepared["aliases"][raw]
            styles.add("canonical" if raw == sid else "source")
            ids.append(sid)
        if len(ids) != len(set(ids)):
            _fail("예측 ID 또는 같은 샘플의 별칭이 중복됐습니다.", code="CONFLICT")
        if len(ids) != sizes[canonical_set]:
            _fail("저장 코호트 크기가 backend 프로토콜과 다릅니다.", code="CONFLICT", eval_set=canonical_set)
        wanted = expected_base if source == "retain" else set(prepared["sets"][canonical_set])
        if set(ids) != wanted:
            _fail("저장 코호트가 정확한 Episode/메모리 Base/Public Test 명단과 다릅니다.", code="CONFLICT", eval_set=canonical_set)
        labels = _labels(arrays[source + "_labels"], len(ids), source + "_labels")
        if any(prepared["labels"].get((canonical_set, sid)) != label for sid, label in zip(ids, labels)):
            _fail("저장 정답이 A 준비 정답과 다릅니다.", code="CONFLICT", eval_set=canonical_set)
        ids_by_set[source], labels_by_set[source] = ids, labels
        for key in expected:
            if key not in (source + "_ids", source + "_labels") and key.endswith("_" + source):
                checked[key] = _probabilities(arrays[key], len(ids), key)
    if len(styles) != 1:
        _fail("같은 NPZ에 원본 ID와 canonical ID 표기를 섞을 수 없습니다.", code="CONFLICT")
    return ids_by_set, labels_by_set, checked


def _rerun(config, root, arrays, sizes):
    row = _json(root / "row.json")
    if (not isinstance(row, dict) or row.get("history") != config["history"] or row.get("method") != config["method"]
            or row.get("reference") != "r_" + config["history"]
            or not isinstance(row.get("run_id"), str) or not row["run_id"].strip()):
        _fail("재실행 row와 선택한 이력·방법·Reference가 다릅니다.", code="CONFLICT")
    if config.get("source_run_id") is not None and row["run_id"] != config["source_run_id"]:
        _fail("선택한 재실행 run ID가 다릅니다.", code="CONFLICT")
    source_config = row.get("config")
    if (not isinstance(source_config, dict) or source_config.get("model_id") != config["source_base_model_id"]
            or type(source_config.get("seed")) is not int or source_config["seed"] != config["seed"]):
        _fail("재실행 config의 Base 모델·seed가 다릅니다.", code="CONFLICT")
    extra = _npz(root / "predictions.npz")
    expected = {"cnn_" + s for s in SETS}
    if config["method"] == "M2":
        expected.update("ref_ft_" + s for s in SETS)
    if set(extra) != expected:
        _fail("재실행 NPZ 키가 선택 방법과 다릅니다.", missing=sorted(expected-set(extra)), unexpected=sorted(set(extra)-expected))
    result = {}
    for s, group in SETS.items():
        for key in expected:
            if key.endswith("_"+s):
                result[key] = _probabilities(extra[key], sizes[group], key)
    if config["method"] == "M1":
        import numpy as np
        if any(not np.array_equal(result["cnn_"+s], arrays[f"cnn_{config['history']}_step200_{s}"]) for s in SETS):
            _fail("재실행 M1이 CNN 확률을 변경했습니다.", code="CONFLICT")
    return result, row


def _context(config, digest, role, key, bank_state, step=200):
    state = sha256_json({"source_experiment_id": config["source_experiment_id"], "prediction_sha256": digest,
                         "probability_key": key})[:16]
    feature = sha256_json({"source_experiment_id": config["source_experiment_id"], "source_base_model_id": config["source_base_model_id"]})[:16]
    return {"experiment_id": "exp_import_" + state + "_" + role, "model_id": "model_artifact_" + state,
            "checkpoint_id": "ckpt_artifact_" + state, "phase": role + "_" + config["history"],
            "step": step,
            "memory_bank_id": "bank_artifact_" + sha256_json({"source": config["source_experiment_id"], "state": bank_state})[:16],
            "feature_pipeline_id": "feat_declared_" + feature}


def import_backend_experiment(config, inputs, output_dir, on_progress=None):
    """한 이력·방법·Reference 정책의 저장된 부분 코호트를 명시적으로 변환한다.

    inputs: preparation_dir, experiment_dir, optional experiment_metadata(JSON),
    rerun_unlearning_dir(row.json/predictions.npz). config는 원본 실험·Base 모델을
    source_experiment_id/source_base_model_id로 선언한다. metadata가 제공되면
    선언과 대조하며, 제공되지 않은 DB/학습 출처를 인증했다고 표시하지 않는다.
    """
    started = time.perf_counter()
    config, sizes = _config(config)
    if (not isinstance(inputs, dict) or any(not isinstance(inputs.get(key), (str, Path)) for key in ("preparation_dir", "experiment_dir"))
            or any(key in inputs and not isinstance(inputs[key], (str, Path)) for key in ("experiment_metadata", "rerun_unlearning_dir"))):
        _fail("준비 폴더·원본 실험 폴더 경로가 필요합니다.")
    ensure_new_files(output_dir, OUTPUTS)
    prepared = load_preparation(config, inputs["preparation_dir"])
    source = Path(inputs["experiment_dir"])
    paths = {name: source / filename for name, filename in (("predictions", "predictions.npz"), ("history", "history.json"), ("metrics", "metrics.json"))}
    checkpoint_paths = {f"{condition}_step{step:03d}": source / "checkpoints" / f"{condition}_step{step:03d}.pt"
                        for condition in CONDITIONS for step in STEPS
                        if (source / "checkpoints" / f"{condition}_step{step:03d}.pt").is_file()}
    paths.update({"checkpoint/" + key: path for key, path in checkpoint_paths.items()})
    if "experiment_metadata" in inputs:
        paths["experiment_metadata"] = Path(inputs["experiment_metadata"])
    if "rerun_unlearning_dir" in inputs:
        rerun_root = Path(inputs["rerun_unlearning_dir"])
        paths.update(rerun_predictions=rerun_root / "predictions.npz", rerun_row=rerun_root / "row.json")
    hashes = {key: _sha(path) for key, path in paths.items()}
    metrics_source = _json(paths["metrics"])
    _history_and_metrics(_json(paths["history"]), metrics_source)
    if "experiment_metadata" in inputs:
        _source_metadata(config, _json(paths["experiment_metadata"]), prepared)
    ids, labels, arrays = _arrays(config, prepared, paths["predictions"], sizes)
    rerun, rerun_row = (None, None)
    if "rerun_unlearning_dir" in inputs:
        rerun, rerun_row = _rerun(config, rerun_root, arrays, sizes)
    hist, method = config["history"], config["method"]
    selected_row = rerun_row if rerun_row is not None else next(row for row in metrics_source["rows"] if row["history"] == hist and row["method"] == method)
    ft_steps = None
    if method == "M2":
        cost = selected_row.get("cost")
        ft_steps = cost.get("gradient_updates") if isinstance(cost, dict) else None
        if type(ft_steps) is not int or ft_steps <= 0:
            _fail("M2 저장 결과에는 실제 FT Gradient Update 수가 필요합니다.")
        batches_path = source / "batches.npz"
        if batches_path.is_file():
            batches_sha = _sha(batches_path)
            batches = _npz(batches_path)
            if (set(batches) != {"B_core", "B_fill", "E", "retain"}
                    or batches["retain"].ndim != 2 or batches["retain"].dtype.kind not in "US"
                    or batches["retain"].shape[0] != ft_steps or batches["retain"].shape[1] == 0):
                _fail("M2 Update 수와 저장된 FT 배치 수가 다릅니다.", code="CONFLICT")
            if _sha(batches_path) != batches_sha:
                _fail("검사 중 배치 NPZ가 변경됐습니다.", code="CONFLICT")
            paths["batches"] = batches_path
            hashes["batches"] = batches_sha
    reference = "r_" + hist
    before_key = f"cnn_{hist}_step200"
    after_key = before_key if method == "M1" else f"cnn_{hist}_{method}"
    ref_key = f"cnn_{reference}_step200" if config["reference_policy"] == "paired_original" else f"{hist}_M2_ref_ft"
    digest = hashes["predictions"]
    contexts = {"before": _context(config, digest, "before", before_key, "orig"),
                "after": _context(config, hashes.get("rerun_predictions", digest), "after", "cnn" if rerun is not None else after_key, "del", ft_steps if method == "M2" else 200),
                "reference": _context(config, hashes.get("rerun_predictions", digest) if rerun is not None and config["reference_policy"] == "paired_finetuned" else digest,
                                      "reference", "ref_ft" if rerun is not None and config["reference_policy"] == "paired_finetuned" else ref_key, "del", ft_steps if config["reference_policy"] == "paired_finetuned" else 200)}
    # M1은 같은 CNN 상태를 가리킨다. bank만 달라지고 원본 checkpoint ID를 유지한다.
    if method == "M1":
        for field in ("model_id", "checkpoint_id", "step"):
            contexts["after"][field] = contexts["before"][field]
    records = {role: [] for role in contexts}
    for subset, eval_set in SETS.items():
        before = arrays[before_key + "_" + subset]
        after = rerun["cnn_" + subset] if rerun is not None else arrays[after_key + "_" + subset]
        ref = (rerun["ref_ft_" + subset] if rerun is not None and config["reference_policy"] == "paired_finetuned"
               else arrays[ref_key + "_" + subset])
        for role, model in (("before", before), ("after", after), ("reference", ref)):
            knn = arrays[("knn_orig_" if role == "before" else "knn_del_") + subset]
            combined = 0.8 * model + 0.2 * knn
            for i, sample_id in enumerate(ids[subset]):
                records[role].append({"schema_version": "1.1", "run_mode": config["run_mode"], **contexts[role],
                    "sample_id": sample_id, "eval_set": eval_set, "modality": "image", "class_names": config["class_names"],
                    "model_probs": model[i].tolist(), "knn_probs": knn[i].tolist(), "combined_probs": combined[i].tolist()})
    converted_config = dict(config)
    converted_config.pop("evaluation", None)
    for key in ("checkpoint_id", "memory_bank_id", "feature_pipeline_id", "phase", "step"):
        converted_config.pop(key, None)
    for key in ("extra_reference_contexts", "extra_reference_costs", "extra_reference_policies"):
        converted_config.pop(key, None)
    converted_config.update({"experiment_id": contexts["after"]["experiment_id"], "original_model_id": contexts["before"]["model_id"],
        "model_id": contexts["after"]["model_id"], "reference_model_id": contexts["reference"]["model_id"],
        "before_context": contexts["before"], "after_context": contexts["after"], "reference_context": contexts["reference"],
        "reference_history": hist, "eval_sets": list(SETS.values())})
    full_coverage = all(set(ids[source_name]) == set(prepared["sets"][group]) for source_name, group in SETS.items())
    report = {"schema_version": "1.1", "run_mode": config["run_mode"], "status": "converted", "scope": "backend_saved_subset",
        "history": hist, "method": method, "reference_policy": config["reference_policy"],
        "source_experiment_id": config["source_experiment_id"], "source_base_model_id": config["source_base_model_id"],
        "source_run_id": rerun_row["run_id"] if rerun_row is not None else None,
        "source_metadata_supplied_and_consistent": "experiment_metadata" in inputs,
        "contexts": contexts, "resource_id_kind": "derived artifact context; not registry IDs or verified checkpoint contents",
        "m2_ft_steps_source_reported": ft_steps,
        "coverage": {SETS[s]: {"stored": len(ids[s]), "prepared": len(prepared["sets"][SETS[s]]), "complete": set(ids[s]) == set(prepared["sets"][SETS[s]])} for s in SETS},
        "omitted_cohorts": [name for name in ("forget", "retain", "validation", "public_test") if name not in SETS.values()],
        "strict_step3_evaluation_compatible": full_coverage,
        "full_retain_coverage_verified": len(ids["retain"]) == len(prepared["sets"]["retain"]),
        "formal_step3_completion": False, "probabilities_checked_all_source_keys": True,
        "labels_joined_by_id": True, "source_probability_arrays_validated": len(arrays),
        "rounding_or_renormalization_applied": False, "input_sha256": hashes, "preparation_input_sha256": prepared["input_hashes"],
        "reference_fixed_within_comparison": True, "nearest_neighbors_recomputed": False,
        "neighbor_votes_verified": False, "checkpoint_contents_verified": False, "training_provenance_verified": False,
        "declared_context_provenance_verified": False, "holdout_accessed": False,
        "next_step": "For full research evaluation export/recompute all Retain9500 and required cohorts from available exact model states; missing method checkpoints cannot be replaced with a different model.",
        "method_checkpoints_saved_by_source_backend": {"M1": "uses Original step200", "M2": False, "M3": False, "reference_finetuned": False},
        "original_reference_checkpoint_file_sha256": {key: hashes["checkpoint/" + key] for key in checkpoint_paths},
    }
    if any(_sha(path) != hashes[key] for key, path in paths.items()) or load_preparation(config, inputs["preparation_dir"])["input_hashes"] != prepared["input_hashes"]:
        _fail("변환 중 입력 파일이 변경됐습니다.", code="CONFLICT")
    emit_progress(on_progress, "convert_backend_step3", 1, 1, "experiment")
    output = prepare_output_dir(output_dir)
    ensure_new_files(output, OUTPUTS)
    for role in records:
        with (output / (role + "_predictions.jsonl")).open("x", encoding="utf-8", newline="\n") as stream:
            for row in records[role]:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    write_json(output / "comparison_config.json", converted_config)
    write_json(output / "backend_import_report.json", report)
    return make_result([{"kind": "backend_import_report" if name.endswith("report.json") else "comparison_config" if name.endswith("config.json") else "backend_subset_predictions", "path": name} for name in OUTPUTS],
                       time.perf_counter() - started, metadata={"run_mode": config["run_mode"], "scope": "backend_saved_subset", "strict_step3_evaluation_compatible": full_coverage})


def evaluate_backend_subset(config, inputs, output_dir, on_progress=None):
    """저장된 부분 코호트의 지표를 계산하며 Retain을 retain_bank로 구분한다.

    입력은 import_backend_experiment와 같고, 추가로 사전에 고정한 mia_samples
    JSON이 필요하다. 정식 A evaluate의 전체 Retain9500 조건은 변경하지 않는다.
    """
    from .step2_metrics import METRIC_FIELDS, read_prediction_file
    from .step3_metrics import (
        COMPARISON_FIELDS, ROLES, SCORE_FIELDS, ROC_FIELDS,
        _basic_metrics, _comparisons, _metric_prefix, _cost,
    )
    from .step3_mia import calculate_mia, load_mia_samples

    started = time.perf_counter()
    config, _ = _config(config)
    if not isinstance(inputs, dict) or not isinstance(inputs.get("mia_samples"), (str, Path)) or not isinstance(inputs.get("preparation_dir"), (str, Path)):
        _fail("부분 평가에는 준비 폴더와 고정 mia_samples JSON이 필요합니다.")
    prepared = load_preparation(config, inputs["preparation_dir"])
    mia_sha = _sha(inputs["mia_samples"])
    manifest = load_mia_samples(config, inputs["preparation_dir"], inputs["mia_samples"])
    prediction_types = config.get("prediction_types", ["model", "knn", "combined"])
    mia_types = config.get("mia_prediction_types", ["model"])
    caller_cost = _cost(config.get("cost"), "cost")
    reference_cost = _cost(config.get("reference_cost"), "reference_cost")
    paths = ("metrics/metrics.csv", "metrics/before_metrics.csv", "metrics/reference_metrics.csv",
             "metrics/per_sample_comparison.csv", "backend_subset_evaluation_report.json",
             *(f"mia/{role}_{kind}.csv" for role in ROLES for kind in ("scores", "roc")))
    ensure_new_files(output_dir, paths)
    converted_dir = Path(output_dir) / "evidence/backend_conversion"
    converted = import_backend_experiment(config, inputs, converted_dir, on_progress)
    imported_report = _json(converted_dir / "backend_import_report.json")
    compared_config = _json(converted_dir / "comparison_config.json")
    compared_config["prediction_types"] = prediction_types
    compared_config["mia_prediction_types"] = mia_types
    contexts = imported_report["contexts"]
    records = {role: read_prediction_file(converted_dir / (role + "_predictions.jsonl")) for role in ROLES}
    conversion_hashes = {role: _sha(converted_dir / (role + "_predictions.jsonl")) for role in ROLES}
    comparison, gap_before, gap_after = _comparisons(compared_config, prepared, records, contexts)
    metrics, mia = {}, {}
    for role in ROLES:
        metrics[role] = _basic_metrics(compared_config, records[role], prepared["labels"], contexts[role])
        mia[role] = calculate_mia(records[role], manifest, prediction_types=tuple(mia_types))
        for value in mia[role]["metrics"]:
            metrics[role].append({**_metric_prefix(compared_config, contexts[role]),
                "eval_set": "forget_vs_public_test", "prediction_type": value["prediction_type"],
                "metric_name": "mia_auc", "class_id": None, "value": value["auc"],
                "n_samples": value["n_samples"], "unit": "ratio", "status": "ready"})
    metrics["before"].extend(gap_before)
    metrics["after"].extend(gap_after)
    # 저장 지표의 집합 이름 자체를 분리해 전체 Base 평가와 혼동하지 않는다.
    for values in [*metrics.values(), comparison]:
        for row in values:
            if row["eval_set"] == "retain":
                row["eval_set"] = "retain_bank"
    if (_sha(inputs["mia_samples"]) != mia_sha
            or any(_sha(converted_dir / (role + "_predictions.jsonl")) != conversion_hashes[role] for role in ROLES)
            or load_preparation(config, inputs["preparation_dir"])["input_hashes"] != prepared["input_hashes"]):
        _fail("부분 평가 중 고정 입력이 변경됐습니다.", code="CONFLICT")
    output = prepare_output_dir(output_dir)
    ensure_new_files(output, paths)
    for role, relative in (("after", "metrics/metrics.csv"), ("before", "metrics/before_metrics.csv"), ("reference", "metrics/reference_metrics.csv")):
        write_csv(output / relative, metrics[role], METRIC_FIELDS)
    write_csv(output / "metrics/per_sample_comparison.csv", comparison, COMPARISON_FIELDS)
    for role in ROLES:
        prefix = {"schema_version": config["schema_version"], "run_mode": config["run_mode"],
                  "artifact_role": role, "reference_policy": config["reference_policy"],
                  **{key: contexts[role][key] for key in ("experiment_id", "model_id", "checkpoint_id")}}
        write_csv(output / f"mia/{role}_scores.csv", [{**prefix, **row} for row in mia[role]["scores"]], SCORE_FIELDS)
        write_csv(output / f"mia/{role}_roc.csv", [{**prefix, **row} for row in mia[role]["roc"]], ROC_FIELDS)
    caller_cost["evaluation_seconds"] = time.perf_counter() - started
    report = {"schema_version": config["schema_version"], "run_mode": config["run_mode"],
        "scope": "backend_saved_subset", "retain_scope": "bank_subset", "retain_metric_eval_set": "retain_bank",
        "strict_step3_evaluation_compatible": False, "formal_step3_completion": False,
        "history": config["history"], "method": config["method"], "reference_policy": config["reference_policy"],
        "contexts": contexts, "reference_fixed_within_comparison": True,
        "source_experiment_id": config["source_experiment_id"], "source_base_model_id": config["source_base_model_id"],
        "coverage": imported_report["coverage"], "omitted_cohorts": imported_report["omitted_cohorts"],
        "prediction_types": prediction_types, "mia_prediction_types": mia_types,
        "probabilities_valid": True, "combination_valid": True, "labels_joined_by_id": True,
        "gap_formula": "0.5 * sum(abs(P - P_reference))", "gap_reduction_formula": "Gap_before - Gap_after",
        "mia_score": "-cross_entropy", "mia_member_label": 1, "mia_sample_manifest_sha256": mia_sha,
        "source_input_sha256": imported_report["input_sha256"], "conversion_sha256": conversion_hashes,
        "nearest_neighbors_recomputed": False, "checkpoint_contents_verified": False,
        "training_provenance_verified": False, "declared_context_provenance_verified": False,
        "holdout_accessed": False, "cost": caller_cost, "reference_cost": reference_cost,
        "cost_scope": "caller reported model costs; A evaluation seconds measured; worker gradient_updates=0",
        "metric_rows": {role: len(values) for role, values in metrics.items()},
        "notes": "retain_bank has only the saved memory Base cohort. These values must not be presented as full Retain9500 results.",
    }
    write_json(output / "backend_subset_evaluation_report.json", report)
    artifacts = [{"kind": "backend_subset_report" if name.endswith(".json") else "backend_subset_metrics" if name.startswith("metrics/") else "mia", "path": name} for name in paths]
    artifacts.extend({**artifact, "path": "evidence/backend_conversion/" + artifact["path"]} for artifact in converted["artifacts"])
    emit_progress(on_progress, "evaluate_backend_subset", 1, 1, "comparison")
    return make_result(artifacts, time.perf_counter() - started,
                       metadata={"run_mode": config["run_mode"], "scope": "backend_saved_subset", "retain_scope": "bank_subset", "strict_step3_evaluation_compatible": False})
