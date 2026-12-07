"""B STEP 3: 저장된 STEP 2 입력에서 v1.1 학습·삭제·평가를 재현한다.

웹·DB·GitHub 쓰기를 수행하지 않는다. 연구 결과는 실제 검증 후에만 PASS다.
"""
import argparse
import copy
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from contracts.step2 import ProjectError, file_sha256, sha256_json, verify_artifact_hashes, write_json

EXPECTED_PROFILES = [f"{dataset}_seed{seed}_{scenario}" for dataset, seed, scenario in
                     itertools.product(("cifar10", "svhn"), (21, 42), ("S1", "S2"))]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def update_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def progress(event):
    current, total = event["current"], event["total"]
    unit = event.get("unit", "item")
    interval = 50 if unit == "step" else 2000
    if unit not in ("step", "item") or current % interval == 0 or current == total:
        print(f"{event['stage']} {current}/{total} {event.get('unit', 'item')}", flush=True)


def implementation_hash():
    files = sorted(p for directory in ("ml", "contracts", "data_pipeline", "evaluation", "validation", "scripts")
                   for p in (ROOT / directory).glob("*.py"))
    return sha256_json({p.relative_to(ROOT).as_posix(): file_sha256(p) for p in files})


def profile_config(profile, device):
    dataset, seed, scenario = profile.split("_")
    return {"schema_version": "1.1", "run_mode": "research", "dataset_id": dataset,
            "dataset_version": "v1", "seed": int(seed.removeprefix("seed")), "scenario": scenario,
            "model_variant": "B1", "device": device}


def validate_inputs(step2_root, raw_dir, profiles, require_raw=True):
    """기존 자료만 읽는다. 분할·Base 학습의 대체값을 생성하지 않는다."""
    import torch
    from ml.step2 import load_model, load_bank
    from data_pipeline.step2_loaders import ImageBatchLoader

    step2_root, raw_dir = Path(step2_root).resolve(), Path(raw_dir).resolve()
    required = ("checkpoints/base.pt", "memory_bank/full_bank.json", "checkpoint_manifest.csv",
                "config.json", "cost.json", "training_ids.csv", "run_result.json")
    information = []
    for profile in profiles:
        config = profile_config(profile, "cpu")
        training = step2_root / "artifacts/runs" / profile / "train"
        prepared = step2_root / "artifacts/prepared" / profile
        missing = [str(training / name) for name in required if not (training / name).is_file()]
        missing += [str(prepared / name) for name in ("data_preparation.json", "sample_id_map.csv",
                    "deletion_manifest.csv", "memory_selection.csv", "evaluation_labels.csv", "eval_sets.json")
                    if not (prepared / name).is_file()]
        if missing:
            raise ProjectError("NOT_FOUND", "STEP 2 필수 입력이 없습니다. 다른 파일로 대체하지 않습니다.", {"files": missing})
        metadata = read_json(prepared / "data_preparation.json")
        verify_artifact_hashes(prepared, metadata, ("sample_id_map.csv", "deletion_manifest.csv",
                              "memory_selection.csv", "evaluation_labels.csv", "eval_sets.json"))
        loader = ImageBatchLoader(prepared, raw_dir)
        for name in ("dataset_id", "dataset_version", "seed", "scenario", "run_mode"):
            if metadata.get(name) != config[name]:
                raise ProjectError("INVALID_CONFIG", "STEP 2 준비 자료의 조건이 다릅니다.", {"field": name, "profile": profile})
        _, cp = load_model(training / "checkpoints/base.pt", "cpu")
        bank = load_bank(training / "memory_bank/full_bank.json")
        cp_hash = file_sha256(training / "checkpoints/base.pt")
        with (training / "checkpoint_manifest.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != 1 or rows[0]["sha256"] != cp_hash or bank.get("checkpoint_sha256") != cp_hash:
            raise ProjectError("CONFLICT", "STEP 2 체크포인트 해시가 일치하지 않습니다.", {"profile": profile})
        if cp.get("preparation_sha256") != file_sha256(prepared / "data_preparation.json"):
            raise ProjectError("CONFLICT", "Base 모델과 준비 자료의 해시가 다릅니다.")
        if cp.get("step") != 950 or cp.get("epoch") != 5 or cp.get("phase") != "base":
            raise ProjectError("INVALID_CONFIG", "지정된 5 Epoch Base 체크포인트가 필요합니다.")
        for name in ("dataset_id", "dataset_version", "seed", "scenario"):
            if cp["config"].get(name) != config[name]:
                raise ProjectError("CONFLICT", "Base와 실행 조건이 다릅니다.", {"field": name})
        with (training / "training_ids.csv").open(encoding="utf-8", newline="") as stream:
            ids = [row["sample_id"] for row in csv.DictReader(stream)]
        if len(ids) != 9500 or len(set(ids)) != 9500 or set(ids) != set(loader.eval_sets["retain"]):
            raise ProjectError("INVALID_CONFIG", "Base 학습 ID가 지정된 9,500장과 다릅니다.")
        if len(bank["entries"]) != 1500 or sum(e["role"] == "episode" for e in bank["entries"]) != 500:
            raise ProjectError("INVALID_CONFIG", "1,500개 full Bank가 필요합니다.")
        if bank["feature_pipeline_id"] != cp["feature_pipeline_id"]:
            raise ProjectError("CONFLICT", "Base와 메모리의 고정 특징 추출기가 다릅니다.")
        if require_raw:
            names = ([f"cifar-10-batches-py/data_batch_{n}" for n in range(1, 6)] +
                     ["cifar-10-batches-py/test_batch", "cifar-10-batches-py/batches.meta"]
                     if config["dataset_id"] == "cifar10" else ["train_32x32.mat", "test_32x32.mat"])
            missing = [str(raw_dir / name) for name in names if not (raw_dir / name).is_file()]
            if missing:
                raise ProjectError("NOT_FOUND", "공식 원본 이미지가 없습니다. 경로를 확인하거나 --download-raw를 명시하세요.", {"files": missing})
        information.append({"profile": profile, "preparation_dir": str(prepared), "training_dir": str(training),
                            "base_checkpoint": str(training / "checkpoints/base.pt"), "bank": str(training / "memory_bank/full_bank.json"),
                            "base_model_id": cp["model_id"], "feature_pipeline_id": cp["feature_pipeline_id"],
                            "source_profile": metadata.get("source_profile", "pipeline_v1"),
                            "memory_selection_policy": metadata.get("memory_selection_policy", "a_python_v1"),
                            "split_id": metadata["split_id"], "split_hash": metadata["split_hash"],
                            "deletion_request_id": metadata["deletion_request_id"],
                            "deletion_request_hash": metadata["deletion_request_hash"],
                            "checkpoint_sha256": cp_hash, "preparation_sha256": file_sha256(prepared / "data_preparation.json"),
                            "eval_counts": {name: len(ids) for name, ids in loader.eval_sets.items()}})
    return information


def download_raw(raw_dir, profiles):
    from torchvision.datasets import CIFAR10, SVHN
    raw_dir = Path(raw_dir).resolve()
    raw_dir.mkdir(parents=True, exist_ok=True)
    for dataset in sorted({profile.split("_")[0] for profile in profiles}):
        if dataset == "cifar10":
            for is_train in (True, False):
                CIFAR10(str(raw_dir), train=is_train, download=True)
        else:
            for split in ("train", "test"):
                SVHN(str(raw_dir), split=split, download=True)


class ConditionRun:
    """완료 파일을 해시로 확인하고 재사용한다. 불완전한 실험은 보존한다."""
    def __init__(self, output_root, profile, config, source):
        self.root = Path(output_root).resolve()
        self.profile, self.config, self.source = profile, dict(config), source
        self.path = self.root / "indexes" / f"{profile}.json"
        identity = {"config": {k: v for k, v in config.items() if k != "device"},
                    "base_checkpoint_sha256": source["checkpoint_sha256"],
                    "preparation_sha256": source["preparation_sha256"], "implementation_sha256": implementation_hash()}
        self.fingerprint = sha256_json(identity)
        if self.path.exists():
            self.index = read_json(self.path)
            if self.index.get("input_fingerprint") != self.fingerprint:
                raise ProjectError("CONFLICT", "기존 결과의 코드·설정·입력이 다릅니다. 새 output-root를 사용하세요.", {"index": str(self.path)})
        else:
            self.index = {"schema_version": "1.1", "run_mode": config["run_mode"], "profile": profile,
                          "comparison_group_id": "cmp_" + str(uuid.uuid4()), "input_fingerprint": self.fingerprint,
                          "source": source, "jobs": {}, "status": "NOT_RUN", "research_verified": False}
            self.save()
        self.config["comparison_group_id"] = self.index["comparison_group_id"]

    def save(self):
        update_json(self.path, self.index)

    def job(self, name, config, inputs, action):
        if config.get("operation") == "evaluate" and inputs.get("predictions"):
            import pyarrow.parquet as pq
            identifiers = set(pq.read_table(inputs["predictions"], columns=["experiment_id"])["experiment_id"].to_pylist())
            if len(identifiers) != 1 or not next(iter(identifiers)):
                raise ProjectError("CONFLICT", "평가 입력의 예측 실험 ID가 혼합되거나 없습니다.")
            prediction_id = next(iter(identifiers))
            if config.get("prediction_experiment_id", prediction_id) != prediction_id:
                raise ProjectError("CONFLICT", "지정한 입력 예측 실험 ID가 다릅니다.")
            config = {**config, "prediction_experiment_id": prediction_id}
        existing = self.index["jobs"].get(name)
        input_hashes = {}
        for key, value in inputs.items():
            if not isinstance(value, (str, Path)) or not Path(value).is_file():
                continue
            if key == "condition_index":
                index = read_json(value)
                input_hashes[key] = sha256_json({"input_fingerprint": index["input_fingerprint"],
                    "jobs": {name: job for name, job in index["jobs"].items() if name != "verification"}})
            else:
                input_hashes[key] = file_sha256(Path(value))
        fingerprint = sha256_json({"config": config, "inputs": input_hashes})
        if existing is not None:
            if existing["fingerprint"] != fingerprint:
                raise ProjectError("CONFLICT", "완료 작업의 설정·입력 변경을 감지했습니다.", {"job": name})
            folder = self.root / existing["path"]
            for entry in existing["files"]:
                path = folder / entry["path"]
                if not path.is_file() or file_sha256(path) != entry["sha256"]:
                    raise ProjectError("CONFLICT", "완료 산출물이 변경되거나 없습니다.", {"job": name, "path": str(path)})
            print("완료 작업 재사용", self.profile, name, flush=True)
            return folder, read_json(folder / "run_result.json")
        experiment_id = "exp_" + str(uuid.uuid4())
        folder = self.root / experiment_id
        folder.mkdir(parents=True, exist_ok=False)
        actual = {**config, "experiment_id": experiment_id, "job_id": "job_" + str(uuid.uuid4()),
                  "comparison_group_id": self.index["comparison_group_id"]}
        print("실행", self.profile, name, experiment_id, flush=True)
        try:
            result = action(actual, inputs, folder, progress)
            result_path = folder / "run_result.json"
            if not result_path.is_file():
                write_json(result_path, result)
            files = sorted(p for p in folder.rglob("*") if p.is_file())
            manifest = [{"path": p.relative_to(folder).as_posix(), "sha256": file_sha256(p), "bytes": p.stat().st_size} for p in files]
            self.index["jobs"][name] = {"experiment_id": experiment_id, "job_id": actual["job_id"], "path": experiment_id,
                                         "fingerprint": fingerprint, "files": manifest}
            self.index["status"] = "RUNNING"
            self.save()
            return folder, result
        except Exception as error:
            update_json(folder / "failure.json", {"job": name, "error": error.to_dict() if hasattr(error, "to_dict")
                                                  else {"code": "RUN_FAILED", "message": str(error)}})
            self.index["status"] = "FAIL"
            self.save()
            raise


def prepare_bank(config, inputs, output_dir, on_progress=None):
    from ml.step2 import load_bank
    started = time.perf_counter()
    bank = load_bank(inputs["bank"])
    episode = set(read_json(Path(inputs["preparation_dir"]) / "eval_sets.json")["forget"])
    retained = {**bank, "bank_id": "bank_" + str(uuid.uuid4()), "parent_bank_id": bank["bank_id"],
                "entries": [copy.deepcopy(row) for row in bank["entries"] if row["sample_id"] not in episode]}
    if len(retained["entries"]) != 1000 or any(e["role"] != "base" for e in retained["entries"]):
        raise ProjectError("INVALID_CONFIG", "삭제 요청과 메모리가 다릅니다.")
    root = Path(output_dir)
    (root / "memory_bank").mkdir()
    write_json(root / "memory_bank/full_bank.json", bank)
    write_json(root / "memory_bank/retain_bank.json", retained)
    write_json(root / "config.json", config)
    write_json(root / "cost.json", {"memory_seconds": time.perf_counter() - started, "gradient_updates": 0})
    result = {"artifacts": [{"kind": "memory_bank", "path": "memory_bank/full_bank.json"},
                             {"kind": "memory_bank", "path": "memory_bank/retain_bank.json"}],
              "cost": {"elapsed_seconds": time.perf_counter() - started, "gradient_updates": 0},
              "metadata": {"bank": "memory_bank/retain_bank.json", "memory_bank_id": retained["bank_id"],
                           "feature_pipeline_id": retained["feature_pipeline_id"], "episode_after": 0}}
    write_json(root / "run_result.json", result)
    return result


def verify_snapshot(config, inputs, output_dir, on_progress=None):
    """검증이 읽은 인덱스를 불변 사본으로 보존해 보고서 해시를 재계산할 수 있게 한다."""
    from validation.step3_verify import verify_condition
    root = Path(output_dir)
    snapshot = root / "condition_index.json"
    write_json(snapshot, read_json(inputs["condition_index"]))
    result = verify_condition(config, {"condition_index": snapshot}, root, on_progress)
    result["artifacts"].append({"kind": "input_snapshot", "path": "condition_index.json"})
    (root / "run_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def execute_condition(output_root, profile, config, source, raw_dir):
    from data_pipeline.step3_schedule import build_schedule
    from ml.step3 import train, predict, unlearn
    from ml.step3_prediction import cache_context
    from evaluation.step3_metrics import evaluate
    config = {**config, **{key: source[key] for key in ("source_profile", "memory_selection_policy",
              "split_id", "split_hash", "deletion_request_id", "deletion_request_hash", "base_model_id", "feature_pipeline_id") if key in source}}
    run = ConditionRun(output_root, profile, config, source)
    config = run.config
    shared = {"preparation_dir": source["preparation_dir"], "raw_dir": Path(raw_dir),
              "base_checkpoint": source["base_checkpoint"]}
    schedule_dir, result = run.job("schedule", {**config, "operation": "build_schedule"},
                                   {"preparation_dir": source["preparation_dir"]}, build_schedule)
    schedule = schedule_dir / "schedules/batch_schedule.json"
    bank_dir, _ = run.job("retain_bank", {**config, "operation": "unlearn", "method": "M1"},
                          {"preparation_dir": source["preparation_dir"], "bank": source["bank"]}, prepare_bank)
    full_bank, retain_bank = bank_dir / "memory_bank/full_bank.json", bank_dir / "memory_bank/retain_bank.json"
    common = {**shared, "schedule": schedule}
    trained, predictions = {}, {}
    contexts = {}

    def predict_job(name, cp, bank, history, method=None):
        key = str(bank)
        if key not in contexts:
            contexts[key] = cache_context(shared["preparation_dir"], shared["raw_dir"], shared["base_checkpoint"], bank, config["device"])
        folder, result = run.job("predict_" + name,
            {**config, "operation": "predict", "history": history, "method": method},
            {**shared, "checkpoint": cp, "bank": bank, "context": contexts[key]}, predict)
        path = folder / "predictions/model_predictions.parquet"
        predictions[name] = path
        return path

    for condition in ("early", "late", "r_early", "r_late"):
        history = condition.removeprefix("r_")
        operation = "train_reference" if condition.startswith("r_") else "train_original"
        folder, result = run.job("train_" + condition, {**config, "operation": operation, "history": history}, common, train)
        trained[condition] = {"dir": folder, "result": result}
        for checkpoint in result["metadata"]["checkpoints"]:
            step = checkpoint["step"]
            name = f"{condition}_step{step:03d}"
            predict_job(name, folder / checkpoint["path"], retain_bank if condition.startswith("r_") else full_bank, history, "M0" if not condition.startswith("r_") else None)
    for history in ("early", "late"):
        original_dir = trained[history]["dir"]
        reference_dir = trained["r_" + history]["dir"]
        original = original_dir / trained[history]["result"]["metadata"]["checkpoint"]
        reference = reference_dir / trained["r_" + history]["result"]["metadata"]["checkpoint"]
        for method in ("M1", "M2", "M3"):
            inputs = {**common, "checkpoint": original, "bank": full_bank, "retain_bank": retain_bank}
            if method == "M3":
                step = 0 if history == "early" else 160
                matches = [cp for cp in trained[history]["result"]["metadata"]["checkpoints"] if cp["step"] == step]
                inputs["rollback_checkpoint"] = original_dir / matches[0]["path"]
            folder, result = run.job(f"unlearn_{history}_{method}", {**config, "operation": "unlearn", "history": history, "method": method}, inputs, unlearn)
            predict_job(f"{history}_{method}", folder / result["metadata"]["checkpoint"], retain_bank, history, method)
        ft_dir, ft_result = run.job(f"reference_ft_{history}",
            {**config, "operation": "unlearn", "history": history, "method": "M2", "model_role": "reference"},
            {**common, "checkpoint": reference, "bank": full_bank, "retain_bank": retain_bank}, unlearn)
        predict_job(f"r_{history}_ft", ft_dir / ft_result["metadata"]["checkpoint"], retain_bank, history, "M2")

    # 저장된 시점·방법을 대응 Reference와 연결한다. Holdout은 입력하지 않는다.
    for history in ("early", "late"):
        for step in (0, 40, 100, 160, 200):
            name = f"{history}_step{step:03d}"
            run.job("evaluate_" + name, {**config, "operation": "evaluate", "history": history, "method": "M0", "reference_policy": "paired_original"},
                    {"preparation_dir": shared["preparation_dir"], "predictions": predictions[name],
                     "reference_predictions": predictions[f"r_{history}_step{step:03d}"]}, evaluate)
        for method in ("M1", "M2", "M3"):
            run.job(f"evaluate_{history}_{method}",
                {**config, "operation": "evaluate", "history": history, "method": method, "reference_policy": "paired_original"},
                {"preparation_dir": shared["preparation_dir"], "predictions": predictions[f"{history}_{method}"],
                 "before_predictions": predictions[f"{history}_step200"], "reference_predictions": predictions[f"r_{history}_step200"]}, evaluate)
        run.job(f"evaluate_{history}_M2_paired_finetuned",
            {**config, "operation": "evaluate", "history": history, "method": "M2", "reference_policy": "paired_finetuned"},
            {"preparation_dir": shared["preparation_dir"], "predictions": predictions[f"{history}_M2"],
             "before_predictions": predictions[f"{history}_step200"], "reference_predictions": predictions[f"r_{history}_ft"]}, evaluate)
    run.save()
    verify_dir, verified = run.job("verification", {**config, "operation": "evaluate"},
                                  {"condition_index": run.path}, verify_snapshot)
    run.index["verification_report"] = (verify_dir / "verification_report.json").relative_to(run.root).as_posix()
    run.index["status"] = verified["metadata"]["b_step3_status"]
    run.index["research_verified"] = run.index["status"] == "PASS"
    run.save()
    return run.index


def summarize(output_root):
    root = Path(output_root)
    conditions = []
    for profile in EXPECTED_PROFILES:
        path = root / "indexes" / f"{profile}.json"
        if path.is_file():
            item = read_json(path)
            conditions.append({"profile": profile, "status": item["status"], "research_verified": item["research_verified"],
                               "experiment_ids": [v["experiment_id"] for v in item["jobs"].values()],
                               "verification_report": item.get("verification_report")})
    passed = sum(item["status"] == "PASS" and item["research_verified"] for item in conditions)
    status = "PASS" if passed == 8 else ("FAIL" if any(item["status"] == "FAIL" for item in conditions) else ("PARTIAL" if conditions else "NOT_RUN"))
    summary = {"schema_version": "1.1", "run_mode": "research", "scope": "B STEP3 S3-01~S3-12",
               "status": status, "passed_conditions": passed, "total_expected_conditions": 8,
               "completed_profiles": [c["profile"] for c in conditions if c["research_verified"]],
               "team_integration": {"S3-13": {"owner": "C+D", "status": "NOT_RUN"}}}
    update_json(root / "run_index.json", {"schema_version": "1.1", "conditions": conditions})
    update_json(root / "research_summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step2-root", required=True, type=Path)
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--dataset", choices=("cifar10", "svhn"))
    parser.add_argument("--seed", type=int, choices=(21, 42))
    parser.add_argument("--scenario", choices=("S1", "S2"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--check-inputs", action="store_true", help="필수 파일·해시만 확인하고 학습하지 않습니다.")
    parser.add_argument("--download-raw", action="store_true", help="공식 원본만 내려받습니다. 기존 분할·Base를 새로 만들지 않습니다.")
    args = parser.parse_args(argv)
    if args.all and any(v is not None for v in (args.dataset, args.seed, args.scenario)):
        parser.error("--all과 개별 조건을 동시에 지정할 수 없습니다.")
    profiles = EXPECTED_PROFILES if args.all else [f"{args.dataset or 'cifar10'}_seed{args.seed or 21}_{args.scenario or 'S1'}"]
    try:
        import torch
        device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        if device == "cuda" and not torch.cuda.is_available():
            raise ProjectError("NOT_FOUND", "CUDA GPU를 사용할 수 없습니다. Colab GPU 런타임을 확인하세요.")
        # 다운로드보다 먼저 기존 체크포인트와 분할을 검증한다.
        validate_inputs(args.step2_root, args.raw_dir, profiles, require_raw=False)
        if args.download_raw:
            download_raw(args.raw_dir, profiles)
        sources = validate_inputs(args.step2_root, args.raw_dir, profiles)
        if args.check_inputs:
            print(json.dumps({"status": "INPUTS_VALIDATED", "training_executed": False, "profiles": sources}, ensure_ascii=False, indent=2))
            return 0
        from threadpoolctl import threadpool_limits
        for profile, source in zip(profiles, sources):
            with threadpool_limits(limits=1):
                index = execute_condition(args.output_root, profile, profile_config(profile, device), source, args.raw_dir)
            if index["status"] != "PASS":
                raise ProjectError("VALIDATION_FAILED", "STEP 3 실제 검증에 실패했습니다.", {"profile": profile})
            summarize(args.output_root)
        print(json.dumps(summarize(args.output_root), ensure_ascii=False, indent=2))
        return 0
    except Exception as error:
        if args.output_root.exists():
            summarize(args.output_root)
        value = error.to_dict() if hasattr(error, "to_dict") else {"code": "RUN_FAILED", "message": str(error)}
        print(json.dumps({"error": value}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
