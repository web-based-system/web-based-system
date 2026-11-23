"""A Step 2 전용 로컬 CLI. 네트워크·Git·학습·DB를 사용하지 않는다.

예: python scripts/a_step2.py prepare --config configs/a_step2/cifar10_seed21_S1.json
        --data-dir data --output-dir artifacts/a_step2/cifar10_seed21_S1
명령별 전체 옵션은 --help로 확인한다. 실패 시 error JSON과 종료 코드 1을 낸다.
"""

import argparse
import csv
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts.step2 import (
    ProjectError, SCHEMA_VERSION, ensure_new_files, file_sha256, make_result,
    prepare_output_dir, validate_config, write_csv, write_json,
    verify_artifact_hashes,
)
from data_pipeline.step2_data import prepare_data
from data_pipeline.step2_seed import prepare_seed_data
from evaluation.step2 import (
    evaluate, read_prediction_file, validate_m1, validate_memory_bank,
    validate_prediction_records,
)
from evaluation.step2_metrics import _input_hashes, _verify_input_snapshot

CHECK_FIELDS = ["check_id", "step", "status", "owner", "experiment_id", "evidence_path", "checked_at_utc", "notes"]


def read_json(path):
    try:
        with Path(path).open(encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, ValueError) as error:
        raise ProjectError("INVALID_CONFIG", "JSON 파일을 읽을 수 없습니다", {"path": str(path), "reason": str(error)}) from error


def selection_rows(prepared):
    with (Path(prepared) / "memory_selection.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["sample_id", "class_id", "role"]:
            raise ProjectError("INVALID_CONFIG", "memory_selection.csv 열이 다릅니다")
        return list(reader)


def progress(value):
    print(json.dumps(value, ensure_ascii=False), file=sys.stderr, flush=True)


def validate_preparation(config, directory):
    root = Path(directory)
    metadata = read_json(root / "data_preparation.json")
    for key in ("schema_version", "run_mode", "dataset_id", "dataset_version", "seed", "scenario", "class_names"):
        if metadata.get(key) != config[key]:
            raise ProjectError("CONFLICT", "데이터 준비 설정과 검증 설정이 다릅니다", {"field": key})
    for key, default in (("source_profile", "pipeline_v1"), ("memory_selection_policy", "a_python_v1")):
        if metadata.get(key, default) != config.get(key, default):
            raise ProjectError("CONFLICT", "데이터 준비의 호환 프로필과 설정이 다릅니다", {"field": key})
    verify_artifact_hashes(root, metadata, ["memory_selection.csv", "evaluation_labels.csv", "eval_sets.json"])
    return metadata


def expected_coverage(records, prepared, config):
    """일부 성공 샘플만 골라 제출해서 통과하는 것을 막는다. Holdout은 제외한다."""
    sets = read_json(Path(prepared) / "eval_sets.json")
    actual_sets = {row.get("eval_set") for row in records}
    requested = config.get("eval_sets", sorted(actual_sets))
    if not isinstance(requested, list) or not requested or set(requested) != actual_sets:
        raise ProjectError("CONFLICT", "예측 평가 집합과 설정이 다릅니다")
    if any(name not in ("forget", "retain", "validation", "public_test") for name in requested):
        raise ProjectError("INVALID_CONFIG", "Step 2에서는 Holdout 평가를 하지 않습니다")
    expected = []
    for name in requested:
        ids = sets[name]
        actual = [row["sample_id"] for row in records if row.get("eval_set") == name]
        if len(actual) != len(set(actual)) or set(actual) != set(ids):
            raise ProjectError("CONFLICT", "예측이 평가 집합 전체 ID를 포함하지 않습니다", {"eval_set": name})
        expected.extend(ids)
    return expected


def prediction_context(config, explicit=None):
    """설정에서 지정한 실험/모델/체크포인트를 다른 결과로 바꿔 통과시키지 않는다."""
    context = {"run_mode": config["run_mode"], "class_names": config["class_names"]}
    for key in ("experiment_id", "model_id", "checkpoint_id", "phase", "step", "memory_bank_id", "feature_pipeline_id"):
        if config.get(key) is not None:
            context[key] = config[key]
    if explicit is not None:
        if not isinstance(explicit, dict):
            raise ProjectError("INVALID_CONFIG", "예측 context 설정은 객체여야 합니다")
        context.update(explicit)
    return context


def read_query_features(path, bank):
    """sidecar의 특징 추출기 ID를 확인하고 canonical ID→128벡터를 반환한다."""
    value = read_json(path)
    if not isinstance(value, dict) or value.get("feature_pipeline_id") != bank["feature_pipeline_id"]:
        raise ProjectError("CONFLICT", "쿼리와 메모리의 특징 파이프라인이 다릅니다")
    features = value.get("features")
    if not isinstance(features, dict):
        raise ProjectError("INVALID_CONFIG", "features는 sample_id->128-vector 객체여야 합니다")
    return features


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    for command in ("prepare", "seed-data", "validate-bank", "validate-predictions", "evaluate", "verify-m1", "evaluate-backend", "export-backend"):
        part = commands.add_parser(command)
        part.add_argument("--config", required=True, help="JSON 설정; CLI가 operation을 명령에 맞게 확정")
        part.add_argument("--output-dir", required=True, help="기존 산출물이 없는 새 작업 폴더")
        if command in ("prepare", "seed-data"):
            part.add_argument("--data-dir", required=True, help="Step 1 데이터 루트; seed-data는 raw만 재사용")
        else:
            part.add_argument("--preparation-dir", required=True)
        if command in ("validate-bank", "validate-predictions", "evaluate", "evaluate-backend", "export-backend"):
            part.add_argument("--bank", required=True)
            part.add_argument("--retain-only", action="store_true", help="M1 후 Base 전용 메모리")
        if command in ("validate-predictions", "evaluate", "evaluate-backend"):
            part.add_argument("--predictions", required=True)
        if command == "validate-predictions":
            part.add_argument("--query-features", help="feature_pipeline_id와 features(ID->128-vector)를 담은 JSON")
        if command == "verify-m1":
            for name in ("before-bank", "after-bank", "before-predictions", "after-predictions", "before-checkpoint", "after-checkpoint"):
                part.add_argument("--" + name, required=True)
            part.add_argument("--before-query-features", help="삭제 전 고정 Base의 query sidecar JSON; after와 함께 지정")
            part.add_argument("--after-query-features", help="삭제 후 고정 Base의 query sidecar JSON; before와 함께 지정")
        if command in ("evaluate-backend", "export-backend"):
            part.add_argument("--checkpoint", required=True, help="백엔드 tensor-only Base checkpoint")
        if command == "evaluate-backend":
            part.add_argument("--backend-phase", choices=("before", "after"), required=True,
                              help="저장된 M1 NPZ에서 평가할 단계; 이웃 검증은 별도")
        if command == "export-backend":
            part.add_argument("--backend-dir", required=True, help="선택한 팀 모델의 cnn.py 또는 base_cnn.py가 있는 폴더")
            part.add_argument("--raw-dir", required=True, help="이미 내려받은 공식 원본 폴더")
            part.add_argument("--bank-profile", choices=("backend_npz_v1", "canonical_v1"), help="기본 main NPZ 또는 B 공통 JSON")
            part.add_argument("--model-profile", choices=("backend_spec_cnn_v1", "b_step2_base_cnn_v1"), help="기본 SpecCNN 또는 B의 BaseCNN")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        operation = "evaluate" if args.command not in ("prepare", "seed-data") else "prepare_data"
        raw_config = read_json(args.config)
        if not isinstance(raw_config, dict):
            raise ProjectError("INVALID_CONFIG", "설정 JSON은 객체여야 합니다")
        raw_config["operation"] = operation
        if args.command == "evaluate-backend":
            raw_config["backend_phase"] = args.backend_phase
        if getattr(args, "retain_only", False):
            raw_config["memory_state"] = "retain_only"
        for field in ("bank_profile", "model_profile"):
            if getattr(args, field, None) is not None:
                raw_config[field] = getattr(args, field)
        config = validate_config(raw_config, operation)
        output = prepare_output_dir(args.output_dir)
        ensure_new_files(output, ["run_result.json", "a_step2_config.json"])
        if args.command == "prepare":
            result = prepare_data(config, {"data_dir": args.data_dir}, output, progress)
        elif args.command == "seed-data":
            result = prepare_seed_data(config, {"data_dir": args.data_dir}, output, progress)
        elif args.command == "evaluate-backend":
            from evaluation.step2_backend import evaluate_backend
            result = evaluate_backend(config, {
                "preparation_dir": args.preparation_dir, "bank": args.bank,
                "checkpoint": args.checkpoint, "predictions": args.predictions,
            }, output, progress)
        elif args.command == "export-backend":
            from evaluation.step2_backend_export import export_backend_predictions
            result = export_backend_predictions(config, {
                "preparation_dir": args.preparation_dir, "bank": args.bank,
                "checkpoint": args.checkpoint, "backend_dir": args.backend_dir,
                "raw_dir": args.raw_dir,
            }, output, progress)
        elif args.command == "evaluate":
            validate_preparation(config, args.preparation_dir)
            result = evaluate(config, {"preparation_dir": args.preparation_dir, "predictions": args.predictions, "memory_bank": args.bank}, output, progress)
        else:
            started = time.perf_counter()
            # 검증한 파일과 evidence에 복사한 파일이 달라지면 성공으로 남기지 않는다.
            consumed = {"preparation/" + name: Path(args.preparation_dir) / name for name in (
                "data_preparation.json", "memory_selection.csv", "evaluation_labels.csv", "eval_sets.json")}
            # 기존 작은 mock 검증 자료에는 이미지용 mapping/deletion 파일이 없다.
            for name in ("sample_id_map.csv", "deletion_manifest.csv"):
                path = Path(args.preparation_dir) / name
                if path.is_file():
                    consumed["preparation/" + name] = path
            for field in ("bank", "predictions", "query_features", "before_bank", "after_bank",
                          "before_predictions", "after_predictions", "before_checkpoint", "after_checkpoint",
                          "before_query_features", "after_query_features"):
                value = getattr(args, field, None)
                if value is not None:
                    consumed[field] = Path(value)
            input_hashes = _input_hashes(consumed)
            metadata = validate_preparation(config, args.preparation_dir)
            selection = selection_rows(args.preparation_dir)
            check_id = {"validate-bank": "S2-03", "validate-predictions": "S2-06", "verify-m1": "S2-07"}[args.command]
            ensure_new_files(output, ["validation_report.json", "verification_results.csv"])
            if args.command == "verify-m1":
                before_bank, after_bank = read_json(args.before_bank), read_json(args.after_bank)
                before, after = read_prediction_file(args.before_predictions), read_prediction_file(args.after_predictions)
                expected_coverage(before, args.preparation_dir, config)
                expected_coverage(after, args.preparation_dir, config)
                # M1의 before/after는 서로 다른 checkpoint/experiment ID를 가질 수 있다.
                # 공통 experiment_id는 결과(after)에 바인딩하고 원본은 명시적 context로 지정한다.
                shared = {"run_mode": config["run_mode"], "class_names": config["class_names"]}
                pre_context = prediction_context(shared, config.get("before_prediction_context"))
                post_context = prediction_context(shared, config.get("after_prediction_context"))
                if config.get("experiment_id") is not None:
                    post_context["experiment_id"] = config["experiment_id"]
                validate_prediction_records(before, before_bank, expected_context=pre_context)
                validate_prediction_records(after, after_bank, expected_context=post_context)
                if bool(args.before_query_features) != bool(args.after_query_features):
                    raise ProjectError("INVALID_CONFIG", "M1 최근접 검산은 before/after query sidecar를 모두 지정해야 합니다")
                before_queries = read_query_features(args.before_query_features, before_bank) if args.before_query_features else None
                after_queries = read_query_features(args.after_query_features, after_bank) if args.after_query_features else None
                report = validate_m1(before_bank, after_bank, selection, before, after, args.before_checkpoint, args.after_checkpoint,
                                     config=config, before_query_features=before_queries, after_query_features=after_queries)
                report["actual_prediction_contexts"] = {"before": {key: before[0][key] for key in ("experiment_id", "model_id", "checkpoint_id", "phase", "step")}, "after": {key: after[0][key] for key in ("experiment_id", "model_id", "checkpoint_id", "phase", "step")}}
                # 기존 결과를 직접 수정하지 않고, 전후 원자료를 이 검증 작업에 보존한다.
                evidence = []
                sources = [("before_bank", args.before_bank), ("after_bank", args.after_bank),
                           ("before_predictions", args.before_predictions), ("after_predictions", args.after_predictions)]
                if args.before_query_features:
                    sources += [("before_query_features", args.before_query_features), ("after_query_features", args.after_query_features)]
                for label, source in sources:
                    relative = "evidence/" + label + Path(source).suffix
                    ensure_new_files(output, [relative])
                    destination = output / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with Path(source).open("rb") as original, destination.open("xb") as target:
                        shutil.copyfileobj(original, target)
                    evidence.append({"kind": "evidence", "path": relative})
                report["checkpoint_file_sha256"] = {"before": file_sha256(args.before_checkpoint), "after": file_sha256(args.after_checkpoint)}
            else:
                evidence = []
                bank = read_json(args.bank)
                report = validate_memory_bank(bank, selection, config=config, retained_only=config.get("memory_state") == "retain_only")
                if args.command == "validate-predictions":
                    records = read_prediction_file(args.predictions)
                    ids = expected_coverage(records, args.preparation_dir, config)
                    query_features = None
                    if args.query_features:
                        query_features = read_query_features(args.query_features, bank)
                    report = validate_prediction_records(records, bank, expected_context=prediction_context(config), expected_sample_ids=ids, query_features=query_features)
                    report["actual_prediction_context"] = {key: records[0][key] for key in ("experiment_id", "model_id", "checkpoint_id", "phase", "step")}
            _verify_input_snapshot(consumed, input_hashes)
            report["input_sha256"] = input_hashes
            report["preparation"] = {"split_id": metadata["split_id"], "deletion_request_id": metadata["deletion_request_id"]}
            write_json(output / "validation_report.json", report)
            # mock 통과를 정식 연구 통과로 바꾸지 않는다. 모드·검증 범위를 notes에도 보존한다.
            write_csv(output / "verification_results.csv", [{
                "check_id": check_id, "step": 2, "status": "PASS", "owner": "A+B",
                "experiment_id": config.get("experiment_id"), "evidence_path": "validation_report.json",
                "checked_at_utc": datetime.now(timezone.utc).isoformat(),
                "notes": f"run_mode={config['run_mode']}; artifact contract only; training provenance and entire Step2 completion are separate",
            }], CHECK_FIELDS)
            result = make_result([{"kind": "verification", "path": "validation_report.json"}, {"kind": "checklist", "path": "verification_results.csv"}] + evidence, time.perf_counter() - started, metadata={"run_mode": config["run_mode"], "check_id": check_id})
        # worker용 반환에는 상대 경로만 들어간다. 로컬 CLI는 확정 config도 보존한다.
        write_json(output / "a_step2_config.json", config)
        write_json(output / "run_result.json", result)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except ProjectError as error:
        print(json.dumps({"error": error.to_dict()}, ensure_ascii=False, allow_nan=False), file=sys.stderr)
        return 1
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(json.dumps({"error": {"code": "RUN_FAILED", "message": str(error), "details": {"exception": type(error).__name__}}}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
