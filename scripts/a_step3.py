"""A Step3 CLI: 일정·실노출·MIA 표본·고정 Reference 평가. 학습/네트워크 없음."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts.step2 import ProjectError, ensure_new_files, prepare_output_dir, write_json
from contracts.step3 import read_json, validate_step3_config
from data_pipeline.step3 import build_schedule, import_backend_schedule, validate_exposure
from evaluation.step3 import (evaluate, prepare_mia_samples, validate_rollback_predictions,
                             import_backend_experiment, evaluate_backend_subset, export_backend_step3)


def progress(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False), file=sys.stderr, flush=True)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    for command in ("build-schedule", "validate-exposure", "prepare-mia", "evaluate", "validate-rollback",
                    "import-backend-schedule", "import-backend", "evaluate-backend", "export-backend"):
        part = commands.add_parser(command)
        part.add_argument("--config", required=True)
        part.add_argument("--preparation-dir", required=True)
        part.add_argument("--output-dir", required=True, help="기존 산출물이 없는 새 작업 폴더")
        if command in ("build-schedule", "validate-exposure", "import-backend-schedule"):
            part.add_argument("--schedule-profile", choices=("a_python_v1", "backend_history_numpy_v1"))
        if command == "import-backend-schedule":
            part.add_argument("--batches", required=True)
        if command == "validate-exposure":
            part.add_argument("--schedule", required=True)
            part.add_argument("--exposure-log", required=True)
            part.add_argument("--schedule-name", required=True,
                              choices=("early", "late", "reference_early", "reference_late", "r_early", "r_late", "replay_early", "replay_late", "finetune"))
            part.add_argument("--exposure-profile", choices=("a_v1", "backend_history_v1"))
        if command == "evaluate":
            for name in ("before-predictions", "after-predictions", "reference-predictions", "mia-samples"):
                part.add_argument("--" + name, required=True)
            part.add_argument("--extra-reference-predictions", action="append", default=[],
                              metavar="POLICY=PATH", help="추가 정책별 원자료; config의 요청·문맥과 일치해야 함")
        if command == "validate-rollback":
            part.add_argument("--after-predictions", required=True)
            part.add_argument("--reference-predictions", required=True)
        if command in ("import-backend", "evaluate-backend"):
            part.add_argument("--experiment-dir", required=True)
            part.add_argument("--experiment-metadata")
            part.add_argument("--rerun-unlearning-dir")
            if command == "evaluate-backend":
                part.add_argument("--mia-samples", required=True)
        if command == "export-backend":
            for name in ("backend-dir", "raw-dir", "base-checkpoint", "full-bank", "before-checkpoint", "reference-checkpoint"):
                part.add_argument("--" + name, required=True)
            part.add_argument("--after-checkpoint")
            part.add_argument("--retained-bank")
            part.add_argument("--checkpoint-profile", choices=("tensor_only", "backend_history_v1"))
            part.add_argument("--bank-profile", choices=("backend_npz_v1", "canonical_v1"))
            part.add_argument("--model-profile", choices=("backend_spec_cnn_v1", "b_step2_base_cnn_v1"))
            part.add_argument("--extra-reference-checkpoint", action="append", default=[], metavar="POLICY=PATH")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        config = read_json(args.config)
        if not isinstance(config, dict):
            raise ProjectError("INVALID_CONFIG", "config는 JSON 객체여야 합니다.")
        operation = {"build-schedule": "build_schedule", "import-backend-schedule": "build_schedule", "prepare-mia": "prepare_data"}.get(args.command, "evaluate")
        config["operation"] = operation
        if args.command == "validate-exposure":
            config["schedule_name"] = {"r_early": "reference_early", "r_late": "reference_late"}.get(args.schedule_name, args.schedule_name)
            if args.exposure_profile is not None:
                config["exposure_profile"] = args.exposure_profile
        if getattr(args, "schedule_profile", None) is not None:
            config["schedule_profile"] = args.schedule_profile
        if getattr(args, "checkpoint_profile", None) is not None:
            config["checkpoint_profile"] = args.checkpoint_profile
        for field in ("bank_profile", "model_profile"):
            if getattr(args, field, None) is not None:
                config[field] = getattr(args, field)
        config = validate_step3_config(config, operation)
        output = prepare_output_dir(args.output_dir)
        ensure_new_files(output, ["a_step3_config.json", "run_result.json"])
        inputs = {"preparation_dir": args.preparation_dir}
        if args.command == "build-schedule":
            result = build_schedule(config, inputs, output, progress)
        elif args.command == "import-backend-schedule":
            inputs["batches"] = args.batches
            result = import_backend_schedule(config, inputs, output, progress)
        elif args.command == "prepare-mia":
            result = prepare_mia_samples(config, inputs, output, progress)
        elif args.command == "validate-exposure":
            inputs.update(schedule=args.schedule, exposure_log=args.exposure_log)
            result = validate_exposure(config, inputs, output, progress)
        elif args.command == "validate-rollback":
            inputs.update(after_predictions=args.after_predictions, reference_predictions=args.reference_predictions)
            result = validate_rollback_predictions(config, inputs, output, progress)
        elif args.command in ("import-backend", "evaluate-backend"):
            inputs["experiment_dir"] = args.experiment_dir
            for name in ("experiment_metadata", "rerun_unlearning_dir"):
                if getattr(args, name) is not None:
                    inputs[name] = getattr(args, name)
            if args.command == "import-backend":
                result = import_backend_experiment(config, inputs, output, progress)
            else:
                inputs["mia_samples"] = args.mia_samples
                result = evaluate_backend_subset(config, inputs, output, progress)
        elif args.command == "export-backend":
            for name in ("backend_dir", "raw_dir", "base_checkpoint", "full_bank", "before_checkpoint", "reference_checkpoint", "after_checkpoint", "retained_bank"):
                if getattr(args, name) is not None:
                    inputs[name] = getattr(args, name)
            extras = {}
            for value in args.extra_reference_checkpoint:
                if "=" not in value:
                    raise ProjectError("INVALID_CONFIG", "추가 체크포인트는 POLICY=PATH 형식이어야 합니다.")
                policy, path = value.split("=", 1)
                if policy not in ("paired_original", "paired_finetuned") or policy in extras or not path:
                    raise ProjectError("INVALID_CONFIG", "추가 체크포인트 정책·경로가 잘못됐습니다.")
                extras[policy] = path
            if extras:
                inputs["extra_reference_checkpoints"] = extras
            result = export_backend_step3(config, inputs, output, progress)
        else:
            inputs.update(before_predictions=args.before_predictions, after_predictions=args.after_predictions,
                          reference_predictions=args.reference_predictions, mia_samples=args.mia_samples)
            extras = {}
            for item in args.extra_reference_predictions:
                if "=" not in item:
                    raise ProjectError("INVALID_CONFIG", "추가 Reference는 POLICY=PATH 형식이어야 합니다.")
                policy, path = item.split("=", 1)
                if policy in extras or policy not in ("paired_original", "paired_finetuned") or not path:
                    raise ProjectError("INVALID_CONFIG", "추가 Reference 정책·경로가 잘못됐거나 중복됐습니다.")
                extras[policy] = path
            if extras:
                inputs["extra_reference_predictions"] = extras
            result = evaluate(config, inputs, output, progress)
        write_json(output / "a_step3_config.json", config)
        write_json(output / "run_result.json", result)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except ProjectError as exc:
        print(json.dumps({"error": exc.to_dict()}, ensure_ascii=False, allow_nan=False), file=sys.stderr)
        return 1
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(json.dumps({"error": {"code": "RUN_FAILED", "message": str(exc),
                                   "details": {"exception": type(exc).__name__}}}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
