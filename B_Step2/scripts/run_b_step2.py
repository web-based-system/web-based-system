"""B의 데이터 준비·학습·M1·검증 실행 진입점.

A의 데이터 생성 코드를 재사용하며 B 완료 판정은 S2-01~07의 실제 검증
결과를 사용한다. S2-08은 C, S2-09는 C·D가 각자의 구현에서 검증한다.
"""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import uuid


CONFIG_FIELDS = ("schema_version", "run_mode", "dataset_id", "dataset_version", "seed", "scenario")
MODEL_CHECKS = tuple(f"S2-{number:02d}" for number in range(1, 8))


def progress(event):
    current, total = event["current"], event["total"]
    if event.get("unit") != "step" or current % 50 == 0 or current == total:
        print(f"{event['stage']} {current}/{total} {event.get('unit', 'item')}", flush=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    """재실행 시 최신 상태 요약을 기록한다. 모델 산출물은 각 단계가 보호한다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _import_root(root):
    root = Path(root).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def run_data_script(root, name):
    root = Path(root).resolve()
    log = root / "data_logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"A 데이터 단계 실행 {name}", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(
            [sys.executable, "-X", "utf8", str(root / "data_pipeline" / name)],
            cwd=root, stdout=stream, stderr=subprocess.STDOUT,
        )
    print(log.read_text(encoding="utf-8", errors="replace")[-2500:], flush=True)
    if result.returncode:
        raise RuntimeError(f"A 데이터 단계 실패 {name}. 로그 {log}")


def prepare_source_data(root):
    """승인된 A의 원본 확보·분할·기록·독립 재생성 검증을 순서대로 실행한다."""
    root = _import_root(root)
    run_data_script(root, "load_dataset.py")
    if not (root / "data/manifests/split_manifest.csv").is_file():
        run_data_script(root, "split_dataset.py")
    if not (root / "data/forget_requests.csv").is_file():
        run_data_script(root, "create_episode.py")
    run_data_script(root, "validate_labels.py")
    run_data_script(root, "validate_requests.py")
    if not (root / "data/manifests/dataset_manifest.json").is_file():
        run_data_script(root, "record_dataset.py")
    run_data_script(root, "verify_reproducibility.py")
    return root / "data"


def prepare_condition(root, config):
    """한 조건의 A 입력을 생성하거나 기존 준비 자료의 설정·해시를 확인한다."""
    root = _import_root(root)
    from contracts.step2 import validate_config, verify_artifact_hashes
    from data_pipeline.step2_data import prepare_data
    from data_pipeline.step2_seed import prepare_seed_data

    config = validate_config(config)
    source = root / "data"
    if config["seed"] == 42:
        source = root / "artifacts/seed42_data"
        if not (source / "step2_seed_record.json").is_file():
            prepare_seed_data(config, {"data_dir": root / "data"}, source, progress)
    name = f"{config['dataset_id']}_seed{config['seed']}_{config['scenario']}"
    prepared = root / "artifacts/prepared" / name
    metadata_file = prepared / "data_preparation.json"
    if not metadata_file.is_file():
        prepare_data(config, {"data_dir": source}, prepared, progress)
    metadata = read_json(metadata_file)
    for field in CONFIG_FIELDS:
        if metadata.get(field) != config.get(field):
            raise ValueError(f"준비 자료와 실행 설정이 다릅니다. {field}")
    for field, default in (("source_profile", "pipeline_v1"), ("memory_selection_policy", "a_python_v1")):
        if metadata.get(field, default) != config.get(field, default):
            raise ValueError(f"준비 자료와 호환 설정이 다릅니다. {field}")
    verify_artifact_hashes(prepared, metadata, (
        "sample_id_map.csv", "deletion_manifest.csv", "memory_selection.csv",
        "evaluation_labels.csv", "eval_sets.json",
    ))
    return prepared


def _resume_result(folder, config):
    """완료 기록에 연결된 파일과 조건을 확인한 후 실제 산출물을 재사용한다."""
    saved = folder / "run_result.json"
    if not saved.is_file():
        return None
    result = read_json(saved)
    artifacts = result.get("artifacts", [])
    if not artifacts:
        raise ValueError(f"완료 기록에 산출물이 없습니다. {saved}")
    for artifact in artifacts:
        relative = Path(artifact["path"])
        target = (folder / relative).resolve()
        if relative.is_absolute() or not target.is_relative_to(folder.resolve()) or not target.is_file():
            raise ValueError(f"완료 기록의 산출물을 찾을 수 없습니다. {target}")
    saved_config = folder / "config.json"
    if saved_config.is_file():
        actual = read_json(saved_config)
        for field in CONFIG_FIELDS:
            if actual.get(field) != config.get(field):
                raise ValueError(f"완료 기록과 실행 설정이 다릅니다. {field}: {saved_config}")
        if "model_config" in config and actual.get("model_config") != config["model_config"]:
            raise ValueError(f"완료 기록과 모델 설정이 다릅니다. {saved_config}")
    print(f"완료한 단계 재사용 {folder.name} {folder}", flush=True)
    return result


def _verification_summary(folder):
    report = read_json(folder / "verification_report.json")
    with (folder / "verification_results.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    statuses = {row["check_id"]: row["status"] for row in rows}
    if report.get("b_step2_status") != "PASS" or any(statuses.get(name) != "PASS" for name in MODEL_CHECKS):
        raise ValueError(f"B STEP 2 검증이 PASS가 아닙니다. {folder}")
    return report, {name: statuses[name] for name in MODEL_CHECKS}


def run_condition(root, config, run_root=None):
    """한 조건의 Base 학습·M1·S2-01~07 검증을 실행하거나 완료 단계를 재사용한다."""
    root = _import_root(root)
    from contracts.step2 import validate_config
    from ml.step2 import train, unlearn
    from validation import verify_step2

    config = validate_config(config)
    prepared = prepare_condition(root, config)
    name = f"{config['dataset_id']}_seed{config['seed']}_{config['scenario']}"
    run_root = Path(run_root if run_root is not None else root / "artifacts/runs" / name).resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    inputs = {"preparation_dir": prepared, "raw_dir": root / "data/raw"}
    results = {}
    for stage in ("train", "m1", "verify"):
        folder = run_root / stage
        resumed = _resume_result(folder, config)
        if resumed is not None:
            results[stage] = resumed
            continue
        if stage == "verify" and folder.exists():
            previous = run_root / ("verify_failed_" + uuid.uuid4().hex[:8])
            folder.rename(previous)
            print(f"이전 검증 기록 보존 {previous}", flush=True)
        if stage == "train":
            results[stage] = train(config, inputs, folder, progress)
        elif stage == "m1":
            model_inputs = {
                **inputs, "checkpoint": run_root / "train/checkpoints/base.pt",
                "bank": run_root / "train/memory_bank/full_bank.json",
            }
            results[stage] = unlearn({**config, "method": "M1"}, model_inputs, folder, progress)
        else:
            verification_inputs = {
                **inputs, "training_dir": run_root / "train", "unlearning_dir": run_root / "m1",
            }
            if "device" in config:
                verification_inputs["device"] = config["device"]
            results[stage] = verify_step2(config, verification_inputs, folder, progress)
            write_json(folder / "run_result.json", results[stage])
    report, statuses = _verification_summary(run_root / "verify")
    status = {
        "schema_version": "1.1", "config": config, "run_root": str(run_root),
        "preparation_dir": str(prepared), "model_verification": "PASS", "b_step2_status": "PASS",
        "experiment_id": report["experiment_id"], "checks": statuses, "results": results,
        "verification_report": str(run_root / "verify/verification_report.json"),
        "team_checks": [
            {"check_id": "S2-08", "owner": "C", "status": "NOT_RUN", "description": "API·저장 연동"},
            {"check_id": "S2-09", "owner": "C+D", "status": "NOT_RUN", "description": "실제 화면 검증"},
        ],
    }
    write_json(run_root / "b_step2_status.json", status)
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description="B STEP 2의 데이터 준비·학습·M1·실제 모델 검증")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent,
                        help="ml/, data_pipeline/, contracts/가 있는 구현 루트")
    parser.add_argument("--dataset", choices=("cifar10", "svhn"), help="기본값 cifar10")
    parser.add_argument("--seed", type=int, choices=(21, 42), help="기본값 21")
    parser.add_argument("--scenario", choices=("S1", "S2"), help="기본값 S1")
    parser.add_argument("--all", action="store_true", help="두 데이터셋 × 시드 21/42 × S1/S2의 8조건")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--prepare-data", action="store_true", help="A의 원본 다운로드·분할·검증을 먼저 실행")
    args = parser.parse_args(argv)
    if args.all and any(value is not None for value in (args.dataset, args.seed, args.scenario)):
        parser.error("--all과 개별 --dataset/--seed/--scenario를 함께 지정할 수 없습니다.")
    root = _import_root(args.root)
    import torch

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    conditions = [(dataset, seed, scenario) for dataset in ("cifar10", "svhn")
                  for seed in (21, 42) for scenario in ("S1", "S2")] if args.all else [
        (args.dataset or "cifar10", args.seed or 21, args.scenario or "S1")
    ]
    try:
        if args.prepare_data:
            prepare_source_data(root)
        statuses = []
        for dataset, seed, scenario in conditions:
            config = {"schema_version": "1.1", "run_mode": "research", "dataset_id": dataset,
                      "dataset_version": "v1", "seed": seed, "scenario": scenario, "device": device}
            statuses.append(run_condition(root, config))
        print(json.dumps({"b_step2_status": "PASS", "condition_count": len(statuses),
                          "status_files": [str(Path(item["run_root"]) / "b_step2_status.json") for item in statuses]},
                         ensure_ascii=False, indent=2), flush=True)
        return 0
    except Exception as error:
        details = error.to_dict() if hasattr(error, "to_dict") else {"code": "RUN_FAILED", "message": str(error)}
        print(json.dumps({"error": details}, ensure_ascii=False), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
