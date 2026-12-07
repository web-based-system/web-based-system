"""Run the v1.1 STEP4 comparison on a local runtime."""

import argparse
import csv
import math
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from contracts.step2 import file_sha256, sha256_json
from scripts.reproduce import (
    ConditionRun, EXPECTED_PROFILES, download_raw, execute_condition, prepare_bank,
    profile_config, read_json, update_json, validate_inputs,
)

PILOT = "cifar10_seed21_S1"
VARIANTS = ("B0", "B1", "B2", "B3")
WEIGHT_DECAY = 1e-4
BASE_FT_LR = 1e-4
CHANGE_FT_LR = 5e-5


def require(condition, message):
    if not condition:
        raise ValueError(message)


def freeze(path, payload):
    if path.exists():
        require(read_json(path) == payload, f"기존 기록과 다릅니다. 새 결과 폴더를 사용하세요. {path}")
    else:
        update_json(path, payload)


def gpu_report():
    import torch
    import torchvision
    import pyarrow
    import scipy
    import sklearn
    import threadpoolctl

    if not torch.cuda.is_available():
        raise RuntimeError("이 Python 환경에서 CUDA 사용 불가. 노트북 01의 설치·연결 단계를 확인하세요.")
    layer = torch.nn.Conv2d(3, 6, 5).cuda()
    inputs = torch.ones(2, 3, 32, 32, device="cuda")
    layer(inputs).mean().backward()
    torch.cuda.synchronize()
    result = {"python": sys.version.split()[0], "platform": platform.platform(), "torch": str(torch.__version__),
              "torchvision": str(torchvision.__version__), "cuda": torch.version.cuda,
              "gpu": torch.cuda.get_device_name(0), "compute_capability": list(torch.cuda.get_device_capability(0)),
              "conv_forward_backward": "PASS", "pyarrow": pyarrow.__version__, "scipy": scipy.__version__,
              "sklearn": sklearn.__version__, "threadpoolctl": threadpoolctl.__version__}
    print(result, flush=True)
    return result


def config_for(profile, variant, runtime, **extra):
    config = {**profile_config(profile, "cuda"), "step4": True, "model_variant": variant,
              "runtime": runtime, "step4_runner_sha256": file_sha256(__file__), **extra}
    if variant == "B0":
        config["public_baseline"] = {
            "cnn_commit": "d7a5681d8321a86b263e55d51b2620617eb49441",
            "retain_ft_commit": "901e784c4243eee541a5748a075d132c1724f5ed",
            "source_record_sha256": file_sha256(ROOT / "docs/B0_SOURCE.md"),
            "initialization": "random",
        }
    return config


def linked(config, source):
    keys = ("source_profile", "memory_selection_policy", "split_id", "split_hash",
            "deletion_request_id", "deletion_request_hash", "base_model_id", "feature_pipeline_id")
    return {**config, **{key: source[key] for key in keys}}


def train_base(output, profile, source, raw, variant, runtime, wd):
    from ml.step2 import train

    config = config_for(profile, variant, runtime, model_config={"weight_decay": wd})
    run = ConditionRun(output / "base" / variant, profile, config, source)
    folder, _ = run.job("train_base", {**run.config, "operation": "train_base"},
                        {"preparation_dir": source["preparation_dir"], "raw_dir": raw}, train)
    cp = folder / "checkpoints/base.pt"
    bank = folder / "memory_bank/full_bank.json"
    memory = read_json(bank)
    return {**source, "training_dir": str(folder), "base_checkpoint": str(cp),
            "bank": str(bank), "base_model_id": memory["model_id"],
            "feature_pipeline_id": memory["feature_pipeline_id"], "checkpoint_sha256": file_sha256(cp)}


def history_inputs(run, source, raw):
    from data_pipeline.step3_schedule import build_schedule

    prepared = source["preparation_dir"]
    schedule_dir, _ = run.job("schedule", {**run.config, "operation": "build_schedule"},
                              {"preparation_dir": prepared}, build_schedule)
    bank_dir, _ = run.job("retain_bank", {**run.config, "operation": "unlearn", "method": "M1"},
                          {"preparation_dir": prepared, "bank": source["bank"]}, prepare_bank)
    return (
        {"preparation_dir": prepared, "raw_dir": raw, "base_checkpoint": source["base_checkpoint"],
         "schedule": schedule_dir / "schedules/batch_schedule.json"},
        bank_dir / "memory_bank/full_bank.json", bank_dir / "memory_bank/retain_bank.json",
    )


def predict_path(root, index, name):
    return root / index["jobs"]["predict_" + name]["path"] / "predictions/model_predictions.parquet"


def endpoint(root, index, name):
    folder = root / index["jobs"]["train_" + name]["path"]
    return folder / read_json(folder / "run_result.json")["metadata"]["checkpoint"]


def prediction(run, name, common, checkpoint, bank, history, method, *, validation_only=False):
    from ml import predict

    extra = {"eval_sets": ["validation"]} if validation_only else {}
    folder, _ = run.job("predict_" + name,
        {**run.config, "operation": "predict", "history": history, "method": method, **extra},
        {**common, "checkpoint": checkpoint, "bank": bank}, predict)
    return folder / "predictions/model_predictions.parquet"


def ft_run(run, name, common, original, full, retain, history, lr, *, reference=False):
    from ml import unlearn

    config = {**run.config, "operation": "unlearn", "method": "M2", "history": history,
              "method_params": {"learning_rate": lr, "steps": 50, "batch_size": 50}}
    if reference:
        config["model_role"] = "reference"
    folder, result = run.job(name, config,
        {**common, "checkpoint": original, "bank": full, "retain_bank": retain}, unlearn)
    return folder / result["metadata"]["checkpoint"]


def evaluate(run, name, prepared, history, current, reference, before, *, validation_only=False,
             policy="paired_original"):
    from evaluation.step3_metrics import evaluate as evaluate_model

    extra = {"eval_sets": ["validation"]} if validation_only else {}
    folder, _ = run.job("evaluate_" + name,
        {**run.config, "operation": "evaluate", "history": history, "method": "M2", "reference_policy": policy, **extra},
        {"preparation_dir": prepared, "predictions": current, "reference_predictions": reference,
         "before_predictions": before}, evaluate_model)
    return folder


def base_validation(source):
    folder = Path(source["training_dir"])
    with (folder / "training_history.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 5 and int(rows[-1]["step"]) == 950, "Base 5 Epoch 학습 기록이 필요합니다.")
    accuracy, loss = (float(rows[-1][name]) for name in ("validation_accuracy", "validation_loss"))
    require(0 <= accuracy <= 1 and math.isfinite(loss), "Base Validation 지표 값이 잘못됐습니다.")
    return {"accuracy": accuracy, "cross_entropy": loss, "checkpoint_sha256": source["checkpoint_sha256"],
            "training_history_sha256": file_sha256(folder / "training_history.csv"),
            "base_train_seconds": read_json(folder / "cost.json")["base_train_seconds"]}


def tune(output, source, raw, runtime):
    from ml import train
    from step4_review import select_candidate

    b1 = train_base(output, PILOT, source, raw, "B1", runtime, 0.0)
    b2 = train_base(output, PILOT, source, raw, "B2", runtime, WEIGHT_DECAY)
    base_rows = {name: base_validation(base) for name, base in (("B1", b1), ("B2", b2))}
    preferred = max(base_rows, key=lambda name: (base_rows[name]["accuracy"], -base_rows[name]["cross_entropy"], name == "B1"))
    config = linked(config_for(PILOT, "B2", runtime, step4_stage="validation"), b2)
    run = ConditionRun(output / "validation" / "B2", PILOT, config, b2)
    common, full, retain = history_inputs(run, b2, raw)
    changed = ConditionRun(output / "validation" / "B3", PILOT,
        {**config, "model_variant": "B3"}, b2)
    trials = {"default": [], "changed": []}
    for history in ("early", "late"):
        paths = {}
        for name, operation in ((history, "train_original"), ("r_" + history, "train_reference")):
            folder, receipt = run.job("train_" + name,
                {**run.config, "operation": operation, "history": history}, common, train)
            paths[name] = folder / receipt["metadata"]["checkpoint"]
        original, reference = paths[history], paths["r_" + history]
        before = prediction(run, history + "_step200", common, original, full, history, "M0", validation_only=True)
        target = prediction(run, f"r_{history}_step200", common, reference, retain, history, None, validation_only=True)
        for label, candidate, lr in (("default", run, BASE_FT_LR), ("changed", changed, CHANGE_FT_LR)):
            cp = ft_run(candidate, f"unlearn_{history}_M2", common, original, full, retain, history, lr)
            p = prediction(candidate, f"{history}_M2", common, cp, retain, history, "M2", validation_only=True)
            trials[label].append(evaluate(candidate, f"{history}_M2", common["preparation_dir"], history,
                                          p, target, before, validation_only=True))
    settings = {"default": {"learning_rate": BASE_FT_LR}, "changed": {"learning_rate": CHANGE_FT_LR}}
    receipt_path = output / "validation" / "ft_validation.json"
    receipt = select_candidate(trials, receipt_path, baseline="default", settings=settings, require_same_original=True)
    fixed = {"schema_version": "1.1", "pilot": PILOT, "selection_data": ["validation"],
             "base_validation": base_rows, "base_validation_preference": preferred,
             "b2_weight_decay": WEIGHT_DECAY, "b3_learning_rate": receipt["selected_settings"]["learning_rate"],
             "ft_validation_sha256": file_sha256(receipt_path), "runtime": runtime,
             "comparison_scope": "B2/B3 are the predeclared changed settings; the preference is recorded separately."}
    freeze(output / "validation" / "locked_settings.json", fixed)
    print(fixed, flush=True)


def verify_recorded_job(folder, entry):
    for item in entry["files"]:
        path = folder / item["path"]
        require(path.is_file() and path.stat().st_size == item["bytes"] and file_sha256(path) == item["sha256"],
                f"완료 작업 파일이 일치하지 않습니다. {path}")


def exposure_schedule(path):
    fields = ("condition", "step", "batch_set", "batch_position", "sample_id", "role", "label")
    with path.open(encoding="utf-8", newline="") as stream:
        return [tuple(row[field] for field in fields) for row in csv.DictReader(stream)]


def run_b3(output, profile, source, raw, runtime, base_index, lr, fixed_path):
    base_root = output / "formal" / "B2"
    require(base_index["status"] == "PASS", "B2 실제 검증이 PASS여야 B3를 시작합니다.")
    schedule = base_root / base_index["jobs"]["schedule"]["path"] / "schedules/batch_schedule.json"
    bank_dir = base_root / base_index["jobs"]["retain_bank"]["path"] / "memory_bank"
    full, retain = bank_dir / "full_bank.json", bank_dir / "retain_bank.json"
    common = {"preparation_dir": source["preparation_dir"], "raw_dir": raw,
              "base_checkpoint": source["base_checkpoint"], "schedule": schedule}
    config = linked(config_for(profile, "B3", runtime, step4_stage="formal",
                    locked_settings_sha256=file_sha256(fixed_path)), source)
    run = ConditionRun(output / "formal" / "B3", profile, config, source)
    pairing = {}
    for history in ("early", "late"):
        original, reference = endpoint(base_root, base_index, history), endpoint(base_root, base_index, "r_" + history)
        changed = ft_run(run, f"unlearn_{history}_M2", common, original, full, retain, history, lr)
        target_ft = ft_run(run, f"reference_ft_{history}", common, reference, full, retain, history, lr, reference=True)
        current = prediction(run, f"{history}_M2", common, changed, retain, history, "M2")
        ref_ft = prediction(run, f"r_{history}_ft", common, target_ft, retain, history, "M2")
        before = predict_path(base_root, base_index, f"{history}_step200")
        target = predict_path(base_root, base_index, f"r_{history}_step200")
        evaluate(run, f"{history}_M2", common["preparation_dir"], history, current, target, before)
        evaluate(run, f"{history}_M2_paired_finetuned", common["preparation_dir"], history,
                 current, ref_ft, before, policy="paired_finetuned")
        job = f"unlearn_{history}_M2"
        b2_dir = base_root / base_index["jobs"][job]["path"]
        b3_dir = run.root / run.index["jobs"][job]["path"]
        p2, p3 = (read_json(path / "method_config.json") for path in (b2_dir, b3_dir))
        require(p2["source_checkpoint_sha256"] == p3["source_checkpoint_sha256"] == file_sha256(original)
                and p2["schedule_hash"] == p3["schedule_hash"],
                "B2와 B3의 Original 체크포인트 또는 배치 일정이 다릅니다.")
        require(p2["params"]["learning_rate"] == BASE_FT_LR and p3["params"]["learning_rate"] == lr
                and {**p3["params"], "learning_rate": BASE_FT_LR} == p2["params"],
                "B2와 B3는 FT 학습률만 달라야 합니다.")
        exposure_paths = [path / "schedules/exposure_log.csv" for path in (b2_dir, b3_dir)]
        exposures = [exposure_schedule(path) for path in exposure_paths]
        require(len(exposures[0]) == 2500 and exposures[0] == exposures[1], "B2와 B3의 실제 FT 배치 노출이 다릅니다.")
        pairing[history] = {"original_sha256": p3["source_checkpoint_sha256"], "original_checkpoint_id": p3["source_checkpoint_id"],
                            "retain_bank_sha256": file_sha256(retain), "schedule_hash": p3["schedule_hash"],
                            "b2_learning_rate": BASE_FT_LR, "b3_learning_rate": lr}
    run.index.update(status="PASS", research_verified=True, step4_pairing=pairing)
    run.save()


def formal(output, profiles, sources, raw, runtime):
    fixed_path = output / "validation" / "locked_settings.json"
    fixed = read_json(fixed_path)
    require(fixed["runtime"] == runtime, "Validation과 정식 실행의 GPU·Python/패키지 환경을 일치시키세요.")
    require(fixed["ft_validation_sha256"] == file_sha256(fixed_path.with_name("ft_validation.json")),
            "Validation 기록 해시가 다릅니다.")
    require(fixed["b2_weight_decay"] == WEIGHT_DECAY and fixed["b3_learning_rate"] == CHANGE_FT_LR,
            "고정 비교 설정과 다른 값입니다.")
    for profile in profiles:
        for variant in ("B0", "B1", "B2"):
            source = train_base(output, profile, sources[profile], raw, variant, runtime,
                                WEIGHT_DECAY if variant == "B2" else 0.0)
            config = config_for(profile, variant, runtime, step4_stage="formal",
                                locked_settings_sha256=file_sha256(fixed_path))
            root = output / "formal" / variant
            existing = root / "indexes" / f"{profile}.json"
            index = read_json(existing) if existing.is_file() else None
            if index and index["status"] == "PASS":
                run = ConditionRun(root, profile, linked(config, source), source)
                for job in run.index["jobs"].values():
                    verify_recorded_job(root / job["path"], job)
                index = run.index
            else:
                index = execute_condition(root, profile, config, source, raw)
            require(index["status"] == "PASS", f"{variant}/{profile} 학습 이력 검증 실패. 검증 보고서를 확인하세요.")
            if variant == "B2":
                run_b3(output, profile, source, raw, runtime, index, fixed["b3_learning_rate"], fixed_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "validation", "formal", "report"))
    parser.add_argument("--step2-root", required=True, type=Path)
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--download-raw", action="store_true")
    parser.add_argument("--profile", choices=EXPECTED_PROFILES)
    args = parser.parse_args()
    output, raw, step2 = (p.resolve() for p in (args.output_root, args.raw_dir, args.step2_root))
    require(not output.is_relative_to(step2) and not step2.is_relative_to(output)
            and not output.is_relative_to(raw) and not raw.is_relative_to(output)
            and not ROOT.is_relative_to(output), "결과 폴더는 STEP2·이미지·소스와 분리된 위치로 지정하세요.")
    if args.phase == "report":
        from step4_review import summarize_formal

        summarize_formal({v: output / "formal" / v for v in VARIANTS}, output / "report",
                         profiles=EXPECTED_PROFILES, selection_path=output / "validation/locked_settings.json")
        return
    if args.phase != "preflight":
        require(not args.download_raw, "원본 다운로드는 preflight에서 수행하세요.")
    runtime = gpu_report()
    profiles = [PILOT] if args.phase == "validation" else [args.profile] if args.profile else EXPECTED_PROFILES
    if args.download_raw:
        validate_inputs(step2, raw, profiles, require_raw=False)
        download_raw(raw, profiles)
    sources = {item["profile"]: item for item in validate_inputs(step2, raw, profiles)}
    if args.phase == "preflight":
        update_json(output / "input_check.json", {"status": "PASS", "runtime": runtime, "profiles": profiles,
                                                   "source_inputs": list(sources.values())})
        print("필수 입력 검증 PASS", len(profiles), flush=True)
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=1):
            if args.phase == "validation":
                tune(output, sources[PILOT], raw, runtime)
            else:
                formal(output, profiles, sources, raw, runtime)


if __name__ == "__main__":
    main()
