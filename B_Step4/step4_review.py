"""STEP4 Validation 후보 비교와 확정된 실험의 B0~B3 결과 집계."""

import csv
import itertools
import json
import math
from pathlib import Path
import statistics

from contracts.step2 import ProjectError, file_sha256

VARIANTS = ("B0", "B1", "B2", "B3")
HISTORIES = ("early", "late")
EVAL_SETS = ("forget", "retain", "validation", "public_test")
SAMPLE_COUNTS = {"forget": 500, "retain": 9500, "validation": 2000, "public_test": 2000}
EXPECTED_PROFILES = tuple(f"{dataset}_seed{seed}_{scenario}" for dataset, seed, scenario in
                          itertools.product(("cifar10", "svhn"), (21, 42), ("S1", "S2")))
METRICS = "metrics/metrics.csv"
EVALUATION = "metrics/evaluation_report.json"


def _require(condition, message, **details):
    if not condition:
        raise ProjectError("CONFLICT", message, details)


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _save_frozen_json(path, data):
    """같은 결과로 재실행하면 기존 파일을 사용하고 다른 내용은 새 경로가 필요하다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        _require(_json(path) == data, "기존 보고서와 내용이 다릅니다. 새 출력 경로를 사용하세요.",
                 path=str(path))
        return
    temp = path.with_name("." + path.name + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _save_csv(path, rows):
    path = Path(path)
    temp = path.with_name("." + path.name + ".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if path.is_file():
        identical = file_sha256(temp) == file_sha256(path)
        temp.unlink()
        _require(identical, "기존 비교표와 내용이 다릅니다. 새 출력 경로를 사용하세요.", path=str(path))
        return
    temp.replace(path)


def _metric_index(path, report, expected_run_mode):
    result = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["class_id"] or row["status"] != "ready":
                continue
            key = (row["eval_set"], row["prediction_type"], row["metric_name"])
            value = float(row["value"])
            reference = report.get("reference") or {}
            _require(key not in result and math.isfinite(value)
                     and row["experiment_id"] == report["experiment_id"]
                     and row["run_mode"] == expected_run_mode
                     and row["model_id"] == report["context"]["model_id"]
                     and row["reference_model_id"] == reference.get("model_id")
                     and row["reference_policy"] == report["reference_policy"],
                     "평가 행이 중복되거나 평가 보고서와 다릅니다.", path=str(path), metric=key)
            result[key] = (value, int(row["n_samples"]))
    return result


def _value(metrics, cohort, kind, name, expected_count=None):
    key = (cohort, kind, name)
    _require(key in metrics, "필수 평가 지표가 없습니다.", metric=key)
    value, count = metrics[key]
    if expected_count is not None:
        _require(count == expected_count, "평가 표본 수가 다릅니다.",
                 metric=key, expected_count=expected_count, actual=count)
    if name in ("accuracy", "prediction_gap", "mia_auc"):
        _require(0 <= value <= 1, "평가 지표가 0~1 범위를 벗어났습니다.", metric=key)
    return value


def _validation_result(directory):
    directory = Path(directory).resolve()
    config = _json(directory / "config.json")
    report = _json(directory / EVALUATION)
    mode = report["run_mode"]
    _require(mode in ("research", "mock") and config.get("run_mode") == mode,
             "후보 평가의 실행 모드가 다릅니다.")
    _require(config.get("step4_stage") == "validation"
             and report.get("eval_sets") == ["validation"]
             and report.get("holdout_accessed") is False
             and report.get("mia") is None
             and report.get("reference_policy") == "paired_original",
             "후보 비교에는 Validation 전용 paired_original 결과가 필요합니다.", path=str(directory))
    metrics = _metric_index(directory / METRICS, report, mode)
    _require(all(key[0] == "validation" and key[2] != "mia_auc" for key in metrics),
             "후보 지표에 Validation 이외의 평가 결과가 섞였습니다.", path=str(directory))
    sample_count = SAMPLE_COUNTS["validation"] if mode == "research" else None
    condition = (config["dataset_id"], config["dataset_version"], config["seed"],
                 config["scenario"], config["history"])
    for field in ("split_hash", "deletion_request_hash"):
        _require(config.get(field), "Validation 비교에 분할·삭제 요청 해시가 필요합니다.", field=field)
    return condition, {
        "dataset_id": condition[0], "dataset_version": condition[1], "seed": condition[2],
        "scenario": condition[3], "history": condition[4], "run_mode": mode,
        "split_hash": config["split_hash"], "deletion_request_hash": config["deletion_request_hash"],
        "before_checkpoint_id": (report.get("before") or {}).get("checkpoint_id"),
        "before_prediction_sha256": report.get("before_prediction_sha256"),
        "reference_prediction_sha256": report.get("reference_prediction_sha256"),
        "current_bank_sha256": report.get("current_bank_sha256"),
        "accuracy": _value(metrics, "validation", "model", "accuracy", sample_count),
        "gap": _value(metrics, "validation", "model", "prediction_gap", sample_count),
        "loss": _value(metrics, "validation", "model", "cross_entropy", sample_count),
        "evaluation_experiment_id": report["experiment_id"],
        "metrics_sha256": file_sha256(directory / METRICS),
        "evaluation_report_sha256": file_sha256(directory / EVALUATION),
    }


def select_candidate(candidates, output_path, *, baseline, max_accuracy_drop=0.0, settings=None,
                     require_same_original=True):
    """Validation에서 기준/변경안의 차이를 기록한다. 성능이 나빠도 비교안은 유지한다."""
    _require(baseline in candidates and len(candidates) >= 2,
             "기준과 변경안의 Validation 평가 폴더가 필요합니다.")
    _require(math.isfinite(max_accuracy_drop) and 0 <= max_accuracy_drop <= 1,
             "허용 정확도 하락은 0~1 사이 비율이어야 합니다.")
    records = {}
    for name, directories in candidates.items():
        conditions = {}
        for directory in directories:
            condition, result = _validation_result(directory)
            _require(condition not in conditions, "Validation 조건이 중복됩니다.", candidate=name, profile=condition)
            conditions[condition] = result
        _require(conditions, "Validation 후보 결과가 비어 있습니다.", candidate=name)
        records[name] = conditions
    control = records[baseline]
    summaries = {}
    for name, candidate in sorted(records.items()):
        _require(candidate.keys() == control.keys(), "후보별 Validation 비교 조건이 다릅니다.", candidate=name)
        comparisons = []
        for condition, reference in sorted(control.items()):
            row = candidate[condition]
            keys = ["run_mode", "split_hash", "deletion_request_hash"]
            if require_same_original:
                keys.extend(("before_checkpoint_id", "before_prediction_sha256",
                             "reference_prediction_sha256", "current_bank_sha256"))
            _require(all(row[key] and row[key] == reference[key] for key in keys),
                     "Validation 후보의 Original·Reference·Memory Bank 또는 분할이 다릅니다.",
                     candidate=name, profile=condition)
            comparisons.append({**row, "accuracy_delta": row["accuracy"] - reference["accuracy"],
                                "gap_delta": row["gap"] - reference["gap"],
                                "loss_delta": row["loss"] - reference["loss"]})
        summaries[name] = {
            "settings": (settings or {}).get(name),
            "meets_accuracy_floor": all(r["accuracy_delta"] >= -max_accuracy_drop for r in comparisons),
            "mean_accuracy": statistics.fmean(r["accuracy"] for r in comparisons),
            "mean_gap": statistics.fmean(r["gap"] for r in comparisons),
            "mean_loss": statistics.fmean(r["loss"] for r in comparisons),
            "comparisons": comparisons,
        }
    alternatives = [name for name in summaries if name != baseline]
    eligible = [name for name in alternatives if summaries[name]["meets_accuracy_floor"]]

    def rank(name):
        item = summaries[name]
        return item["mean_gap"], -item["mean_accuracy"], item["mean_loss"], name

    if eligible:
        selected = min(eligible, key=rank)
    else:
        selected = min(alternatives, key=lambda name: (-summaries[name]["mean_accuracy"], *rank(name)))
    wins = (summaries[selected]["meets_accuracy_floor"]
            and rank(selected)[:-1] < rank(baseline)[:-1])
    receipt = {
        "schema_version": "1.1", "stage": "validation", "selection_eval_set": "validation",
        "public_test_used_for_selection": False, "holdout_used_for_selection": False,
        "criterion": "accuracy floor in each pair, then lowest mean model Gap, accuracy and loss as tiebreakers",
        "max_accuracy_drop": max_accuracy_drop, "baseline": baseline, "selected_candidate": selected,
        "selected_settings": summaries[selected]["settings"],
        "selection_purpose": "formal contrast; selecting a changed condition does not establish improvement",
        "validation_preference": selected if wins else baseline, "candidates": summaries,
    }
    _save_frozen_json(output_path, receipt)
    return receipt


def _job_file(root, index, job_name, name):
    _require(job_name in index["jobs"], "정식 실행 작업이 누락됐습니다.", profile=index["profile"], job=job_name)
    job = index["jobs"][job_name]
    directory = (root / job["path"]).resolve()
    path = (directory / name).resolve()
    _require(directory.is_relative_to(root) and path.is_relative_to(directory), "작업 경로가 실행 폴더 밖입니다.")
    entries = [f for f in job["files"] if f["path"] == name]
    _require(len(entries) == 1 and path.is_file() and path.stat().st_size == entries[0]["bytes"]
             and file_sha256(path) == entries[0]["sha256"],
             "작업 파일의 기록된 크기·SHA-256이 실제 파일과 다릅니다.", job=job_name, path=str(path))
    return path


def _formal_eval(root, index, job_name, variant, history, policy, selection_hash):
    path = _job_file(root, index, job_name, EVALUATION)
    metrics_path = _job_file(root, index, job_name, METRICS)
    report = _json(path)
    config = _json(_job_file(root, index, job_name, "config.json"))
    _require(report.get("run_mode") == "research" and report.get("holdout_accessed") is False
             and config.get("step4_stage") == "formal" and config.get("model_variant") == variant
             and (selection_hash is None or config.get("locked_settings_sha256") == selection_hash)
             and set(report.get("eval_sets", ())) == set(EVAL_SETS) and report.get("prediction_rows") == 14000
             and config["history"] == history and report["context"]["history"] == history
             and report.get("reference_policy") == policy and report.get("gap_reduction_fixed_reference") is True,
             "정식 평가의 집합·이력·Reference 조건이 다릅니다.", path=str(path))
    case = (config["dataset_id"], config["seed"], config["scenario"])
    _require(f"{case[0]}_seed{case[1]}_{case[2]}" == index["profile"]
             and report["experiment_id"] == index["jobs"][job_name]["experiment_id"],
             "평가 파일의 실행 조건이나 실험 ID가 다릅니다.", path=str(path))
    for field in ("split_hash", "deletion_request_hash"):
        _require(config.get(field) == index["source"][field], "평가 분할 또는 삭제 요청이 다릅니다.", field=field)
    metrics = _metric_index(metrics_path, report, "research")
    return report, case, metrics


def _comparison_entry(root, index, variant, history, policy, base_cost, selection_hash):
    ft_job = f"unlearn_{history}_M2"
    evaluation_job = f"evaluate_{history}_M2"
    if policy == "paired_finetuned":
        evaluation_job += "_paired_finetuned"
    report, (dataset, seed, scenario), metrics = _formal_eval(
        root, index, evaluation_job, variant, history, policy, selection_hash)
    method = _json(_job_file(root, index, ft_job, "method_config.json"))
    ref_ft = _json(_job_file(root, index, f"reference_ft_{history}", "method_config.json"))
    cost = _json(_job_file(root, index, ft_job, "run_result.json"))["cost"]
    provenance = _json(_job_file(root, index, f"predict_{history}_M2", "prediction_provenance.json"))
    source = index["source"]
    _require(method["source_checkpoint_id"] == report["before"]["checkpoint_id"]
             and method["base_checkpoint_sha256"] == source["checkpoint_sha256"]
             and report["context"]["base_checkpoint_sha256"] == source["checkpoint_sha256"]
             and provenance["checkpoint_id"] == report["context"]["checkpoint_id"]
             and provenance["bank_sha256"] == report["current_bank_sha256"]
             and method["history"] == ref_ft["history"] == history
             and method["params"] == ref_ft["params"]
             and method["schedule_hash"] == ref_ft["schedule_hash"]
             and method["model_role"] == "original" and ref_ft["model_role"] == "reference"
             and method["params"]["steps"] == cost["gradient_updates"],
             "FT 방법과 대응 Reference·Original 출처가 다릅니다.", variant=variant, history=history)
    if policy == "paired_original":
        _require(report["reference"]["checkpoint_id"] == ref_ft["source_checkpoint_id"],
                 "공통 Reference와 대응 FT의 시작 체크포인트가 다릅니다.")
    row = {
        "model_variant": variant, "profile": index["profile"], "dataset_id": dataset, "seed": seed,
        "scenario": scenario, "history": history, "reference_policy": policy,
        "split_hash": source["split_hash"], "deletion_request_hash": source["deletion_request_hash"],
        "base_model_id": source["base_model_id"], "base_checkpoint_sha256": source["checkpoint_sha256"],
        "original_model_id": report["before"]["model_id"],
        "original_checkpoint_id": method["source_checkpoint_id"],
        "original_checkpoint_sha256": method["source_checkpoint_sha256"],
        "reference_prediction_sha256": report["reference_prediction_sha256"],
        "retain_bank_sha256": report["current_bank_sha256"], "schedule_hash": method["schedule_hash"],
        "reference_model_id": report["reference"]["model_id"], "model_id": report["context"]["model_id"],
        "evaluation_experiment_id": report["experiment_id"],
        "prediction_experiment_id": report["prediction_experiment_id"],
        "mia_selection_sha256": report["mia"]["selection_sha256"],
        "ft_learning_rate": method["params"]["learning_rate"], "ft_steps": method["params"]["steps"],
        "base_train_seconds": base_cost["base_train_seconds"], "base_memory_seconds": base_cost.get("memory_seconds"),
        "ft_elapsed_seconds": cost["elapsed_seconds"], "ft_update_seconds": cost["unlearn_seconds"],
        "ft_gradient_updates": cost["gradient_updates"], "ft_checkpoint_bytes": cost["checkpoint_bytes"],
        "metrics_path": _job_file(root, index, evaluation_job, METRICS).relative_to(root).as_posix(),
    }
    for cohort in EVAL_SETS:
        for kind in ("model", "knn", "combined"):
            for name in ("accuracy", "cross_entropy", "prediction_gap", "gap_reduction"):
                row[f"{cohort}_{kind}_{name}"] = _value(metrics, cohort, kind, name, SAMPLE_COUNTS[cohort])
    row["forget_model_mia_auc"] = _value(metrics, "forget", "model", "mia_auc",
                                         1000 if scenario == "S1" else 400)
    row["_ft_params"] = method["params"]
    return row


def summarize_formal(variant_roots, output_dir, *, profiles=EXPECTED_PROFILES, selection_path=None):
    """검증을 통과한 실행에서 공통/FT Reference 표와 B1→B2 및 B2→B3 차이를 기록한다."""
    _require(set(variant_roots) == set(VARIANTS), "B0, B1, B2, B3 실행 폴더가 모두 필요합니다.")
    profiles = tuple(profiles)
    _require(profiles and len(set(profiles)) == len(profiles) and set(profiles) <= set(EXPECTED_PROFILES),
             "정식 프로필 목록이 비어 있거나 필수 조건과 다릅니다.", profiles=profiles)
    rows = {policy: [] for policy in ("paired_original", "paired_finetuned")}
    pairing = []
    selection_hash = file_sha256(selection_path) if selection_path else None
    for profile in profiles:
        for variant in VARIANTS:
            root = Path(variant_roots[variant]).resolve()
            index = _json(root / "indexes" / f"{profile}.json")
            _require(index["profile"] == profile and index.get("status") == "PASS"
                     and index.get("research_verified") is True and index.get("run_mode") == "research",
                     "정식 실행은 프로필별 검증 PASS가 필요합니다.", profile=profile, variant=variant)
            cost_path = Path(index["source"]["training_dir"]) / "cost.json"
            base_cost = _json(cost_path)
            _require(math.isfinite(base_cost["base_train_seconds"]) and base_cost["base_train_seconds"] >= 0,
                     "Base 학습 시간이 없거나 유효하지 않습니다.", profile=profile, variant=variant)
            for history, policy in itertools.product(HISTORIES, rows):
                rows[policy].append(_comparison_entry(
                    root, index, variant, history, policy, base_cost, selection_hash))
        group = {(row["history"], row["model_variant"]): row
                 for row in rows["paired_original"] if row["profile"] == profile}
        for history in HISTORIES:
            matched = [group[history, name] for name in VARIANTS]
            for key in ("split_hash", "deletion_request_hash", "schedule_hash", "mia_selection_sha256"):
                _require(len({r[key] for r in matched}) == 1,
                         "B0~B3에서 분할·삭제 요청·일정·MIA 표본 조건이 다릅니다.", field=key, profile=profile)
            b0, b1, b2, b3 = matched
            _require(b0["_ft_params"] == b1["_ft_params"] == b2["_ft_params"]
                     and {k: v for k, v in b2["_ft_params"].items() if k != "learning_rate"}
                     == {k: v for k, v in b3["_ft_params"].items() if k != "learning_rate"}
                     and b2["ft_learning_rate"] != b3["ft_learning_rate"],
                     "B0~B2 기본 FT 또는 B3 학습률 변경 이외의 조건이 다릅니다.", profile=profile, history=history)
            for key in ("base_checkpoint_sha256", "base_model_id", "original_checkpoint_sha256",
                        "original_checkpoint_id", "original_model_id", "reference_model_id",
                        "reference_prediction_sha256", "retain_bank_sha256"):
                _require(b2[key] == b3[key], "B2와 B3의 FT 출발 조건이 다릅니다.",
                         profile=profile, history=history, field=key)
            pairing.append({"profile": profile, "history": history, "status": "PASS",
                            "same_original_checkpoint_sha256": b3["original_checkpoint_sha256"],
                            "same_reference_prediction_sha256": b3["reference_prediction_sha256"],
                            "same_retain_bank_sha256": b3["retain_bank_sha256"]})
        # Both reference policies must report the same post-FT checkpoint and MIA selection.
        for original, paired in zip(
                (r for r in rows["paired_original"] if r["profile"] == profile),
                (r for r in rows["paired_finetuned"] if r["profile"] == profile), strict=True):
            _require(all(original[key] == paired[key] for key in
                         ("model_variant", "history", "profile", "model_id", "prediction_experiment_id",
                          "mia_selection_sha256", "forget_model_mia_auc")),
                     "공통/FT Reference 사이에 평가한 모델이나 MIA 표본이 바뀌었습니다.", profile=profile)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for policy, records in rows.items():
        for record in records:
            del record["_ft_params"]
        _save_csv(output / f"b0_b3_{policy}.csv", records)
    public = rows["paired_original"]
    indexed = {(r["profile"], r["history"], r["model_variant"]): r for r in public}
    fields = ("forget_model_accuracy", "retain_model_accuracy", "validation_model_accuracy",
              "public_test_model_accuracy", "forget_model_prediction_gap", "retain_model_prediction_gap",
              "public_test_model_prediction_gap", "forget_model_mia_auc", "base_train_seconds",
              "ft_elapsed_seconds", "ft_checkpoint_bytes")
    deltas = []
    for profile, history, (before, after) in itertools.product(profiles, HISTORIES, (("B1", "B2"), ("B2", "B3"))):
        left, right = indexed[profile, history, before], indexed[profile, history, after]
        deltas.append({"profile": profile, "history": history, "before_variant": before, "after_variant": after,
                       **{f"{field}_delta": right[field] - left[field] for field in fields}})
    _save_csv(output / "b_variant_deltas.csv", deltas)
    sum_fields = [field for field in fields if field != "base_train_seconds"]
    means = []
    for variant, history in itertools.product(VARIANTS, HISTORIES):
        group = [row for row in public if row["model_variant"] == variant and row["history"] == history]
        means.append({"model_variant": variant, "history": history, "n_profiles": len(group),
                      **{field: statistics.fmean(r[field] for r in group) for field in sum_fields}})
    _save_csv(output / "b_variant_means_by_history.csv", means)
    summary = {
        "schema_version": "1.1", "stage": "formal", "run_mode": "research",
        "status": "PASS" if set(profiles) == set(EXPECTED_PROFILES) else "PARTIAL",
        "profiles": list(profiles), "profile_count": len(profiles),
        "comparison_rows_per_policy": len(public), "validation_receipt_sha256": selection_hash,
        "original_pairing_checks": pairing,
        "cost_note": "Base time is per Base model. B3 shares B2 Base; do not double-count across histories/variants.",
        "external_pending": {"S4-08": "C integration evidence pending", "S4-09": "C+D integration evidence pending",
                             "S4-10": "team contribution and verification evidence pending"},
        "tables": ["b0_b3_paired_original.csv", "b0_b3_paired_finetuned.csv",
                   "b_variant_deltas.csv", "b_variant_means_by_history.csv"],
    }
    _save_frozen_json(output / "step4_comparison_summary.json", summary)
    return summary
