"""STEP 3의 이력 학습·Fine-tuning·Rollback 실행 함수.

vendor/team_main/backend/history.py의 train_steps, run_condition, fine_tune,
rollback_replay 순서를 B의 canonical ID·전체 체크포인트 계약에 연결한다.
원본 main 커밋은 d9da9375fe74eb03b9352dd030f53bee6f80a8a9이다.
"""

import copy
import csv
import json
import os
from pathlib import Path
import platform
import random
import sys
import time
import uuid

import numpy as np
import torch
from torch import nn

from contracts.step2 import (
    ProjectError, emit_progress, ensure_new_files, file_sha256, prepare_output_dir,
    sha256_json, validate_config, verify_artifact_hashes, write_csv, write_json,
)
from data_pipeline.step2_loaders import ImageBatchLoader
from data_pipeline.step3_schedule import PREPARED_FILES, load_schedule
from .step4_models import build_model, resolve_ft_config


CHECKPOINT_STEPS = (0, 40, 100, 160, 200)
TRAINING_CONFIG = {"batch_size": 50, "steps": 200, "learning_rate": 0.0003, "optimizer": "Adam"}
FT_CONFIG = {"batch_size": 50, "steps": 50, "learning_rate": 0.0001, "optimizer": "Adam"}
STANDARD_COST = {"base_train_seconds": None, "unlearn_seconds": None, "replay_seconds": None,
                 "gradient_updates": None, "checkpoint_bytes": None, "memory_seconds": None,
                 "evaluation_seconds": None}
EXPOSURE_FIELDS = ("condition", "step", "batch_set", "position", "batch_position", "sample_id", "role", "label",
                   "experiment_id", "model_id", "job_id")


def _require(condition, message, **details):
    if not condition:
        raise ProjectError("VALIDATION_FAILED", message, details)


def _identity(prefix):
    return prefix + "_" + str(uuid.uuid4())


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ProjectError("NOT_FOUND", "입력 JSON을 읽을 수 없습니다.", {"path": str(path)}) from error


def _read_checkpoint(path):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ProjectError("INVALID_CONFIG", "전체 체크포인트를 읽을 수 없습니다.", {"path": str(path), "reason": str(error)}) from error
    _require(isinstance(checkpoint, dict) and "model_state_dict" in checkpoint, "B 전체 체크포인트가 필요합니다.")
    return checkpoint


def _seed(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def _rng_state():
    state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {"algorithm": state[0], "keys": state[1].tolist(), "position": int(state[2]),
                  "has_gauss": int(state[3]), "cached_gaussian": float(state[4])},
        "torch_cpu": torch.get_rng_state().cpu(),
        "torch_cuda": [item.cpu() for item in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
    }


def _restore_rng(state):
    _require(isinstance(state, dict) and {"python", "numpy", "torch_cpu", "torch_cuda"} <= set(state),
             "전체 난수 상태가 누락됐습니다.")
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state["algorithm"], np.asarray(numpy_state["keys"], dtype=np.uint32),
                         numpy_state["position"], numpy_state["has_gauss"], numpy_state["cached_gaussian"]))
    torch.set_rng_state(state["torch_cpu"].cpu())
    cuda_states = state["torch_cuda"]
    if cuda_states:
        _require(torch.cuda.is_available() and len(cuda_states) == torch.cuda.device_count(),
                 "체크포인트의 CUDA 난수 상태와 현재 GPU 구성이 다릅니다.")
        torch.cuda.set_rng_state_all([item.cpu() for item in cuda_states])


def load_checkpoint(path, device="cpu", restore_rng=False):
    """CPU에서 안전하게 읽고 모델·Adam·메타데이터를 반환한다."""
    checkpoint = _read_checkpoint(path)
    required = {"optimizer_state_dict", "rng_state", "step", "training_config", "condition", "batch_schedule"}
    _require(required <= set(checkpoint), "STEP 3 복원 상태가 누락됐습니다.", required=sorted(required))
    model = build_model(checkpoint.get("model_config")).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=checkpoint["training_config"]["learning_rate"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if restore_rng:
        _restore_rng(checkpoint["rng_state"])
    model.eval()
    return model, optimizer, checkpoint


def _loader(preparation_dir, raw_dir):
    return ImageBatchLoader(preparation_dir, raw_dir)


def _context(config, inputs):
    # 학습과 다른 프로세스에서 M3만 호출해도 같은 결정성 설정을 적용한다.
    # 난수 값은 변경하지 않으며, M3는 저장된 전체 상태를 뒤에서 복원한다.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    required = ("preparation_dir", "raw_dir", "base_checkpoint", "schedule")
    _require(isinstance(inputs, dict) and all(inputs.get(key) for key in required),
             "STEP 3 입력 경로가 누락됐습니다.", required=list(required))
    loader = _loader(inputs["preparation_dir"], inputs["raw_dir"])
    for key in ("schema_version", "run_mode", "dataset_id", "dataset_version", "seed", "scenario"):
        _require(loader.metadata.get(key) == config.get(key), "설정과 A 준비 자료가 다릅니다.", field=key)
    if config["run_mode"] == "research":
        verify_artifact_hashes(loader.preparation_dir, loader.metadata, PREPARED_FILES)
    schedule = load_schedule(inputs["schedule"], config, loader.preparation_dir)
    base = _read_checkpoint(inputs["base_checkpoint"])
    _require(base.get("phase") == "base", "지정된 Base 체크포인트가 필요합니다.")
    prepared_hash = file_sha256(loader.preparation_dir / "data_preparation.json")
    _require(base.get("preparation_sha256") == prepared_hash, "Base와 A 준비 자료의 해시가 다릅니다.")
    for key in ("run_mode", "dataset_id", "dataset_version", "seed", "scenario"):
        _require(base.get("config", {}).get(key) == config.get(key), "Base 학습 조건이 다릅니다.", field=key)
    _require(base.get("model_id") and base.get("feature_pipeline_id"), "Base 모델·특징 추출기 ID가 필요합니다.")
    for key, expected in (("base_model_id", base["model_id"]), ("feature_pipeline_id", base["feature_pipeline_id"])):
        if config.get(key) is not None:
            _require(config[key] == expected, "설정에 지정한 Base 계보가 다릅니다.", field=key)
    if config["run_mode"] == "research":
        _require(base.get("model_config", {}).get("feature_dim") == 128,
                 "Base 특징 차원이 128이어야 합니다.")
    if "model_config" in config:
        _require(config["model_config"] == base.get("model_config"), "요청한 모델 구조·설정과 Base가 다릅니다.")
    if config.get("step4") is True:
        variant = config.get("model_variant")
        expected_base_variant = "B2" if variant == "B3" and config.get("method") == "M2" else variant
        _require(expected_base_variant in ("B0", "B1", "B2")
                 and base.get("config", {}).get("model_variant") == expected_base_variant,
                 "STEP4 모델 변형과 Base 계보가 다릅니다.", expected_base_variant=expected_base_variant)
        _require(base["config"].get("base_candidate") == config.get("base_candidate"),
                 "Base와 이력 학습의 비교 후보가 다릅니다.")
    device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    _require(not str(device).startswith("cuda") or torch.cuda.is_available(), "CUDA 장치를 사용할 수 없습니다.")
    return loader, schedule, base, torch.device(device)


class ImageStore:
    """A의 정규화된 이미지를 한 번 적재하고 지정 ID 순서로 배치를 반환한다."""

    def __init__(self, loader):
        ids = list(loader.eval_sets["retain"]) + list(loader.eval_sets["forget"])
        batch = loader.load(ids)
        _require(batch["sample_ids"] == ids, "실제 이미지 로더의 ID 순서가 다릅니다.")
        self.ids = ids
        self.episode_ids = set(loader.eval_sets["forget"])
        self.index = {sid: position for position, sid in enumerate(ids)}
        self.images = batch["inputs"]
        self.labels = batch["labels"]

    def batch(self, ids, device):
        _require(all(sid in self.index for sid in ids), "일정에 Train 외부 ID가 있습니다.")
        positions = [self.index[sid] for sid in ids]
        return self.images[positions].to(device), self.labels[positions].to(device)


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _execute(model, optimizer, rows, store, device, condition, exposure, history, on_progress, total, context):
    """배치 순서를 유지하고 성공한 optimizer.step 이후 실제 사용 ID를 기록한다."""
    model.train()
    for row in rows:
        ids = row["sample_ids"]
        _require(len(ids) == 50, "학습 배치 크기는 50이어야 합니다.")
        x, y = store.batch(ids, device)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(x), y)
        _require(bool(torch.isfinite(loss).item()), "학습 손실이 유한하지 않습니다.")
        loss.backward()
        optimizer.step()
        for position, (sid, label) in enumerate(zip(ids, y.detach().cpu().tolist())):
            exposure.append({"condition": condition, "step": row["step"], "batch_set": row["batch_set"],
                             "position": position, "batch_position": position, "sample_id": sid,
                             "role": "episode" if sid in store.episode_ids else "base", "label": label,
                             "experiment_id": context["experiment_id"], "model_id": context["model_id"],
                             "job_id": context.get("job_id")})
        history.append({"step": row["step"], "batch_set": row["batch_set"], "loss": float(loss.detach().item())})
        emit_progress(on_progress, "train_" + condition, row["step"], total, "step")
    model.eval()


def _protocol_hash(config, schedule, inputs, training_config):
    protocol = {key: config.get(key) for key in ("schema_version", "run_mode", "dataset_id", "dataset_version", "seed", "scenario", "operation", "history", "method", "model_variant")}
    protocol.update({"training_config": training_config, "preparation_sha256": schedule["preparation_sha256"],
                     "schedule_hash": schedule["schedule_hash"], "base_checkpoint_sha256": file_sha256(inputs["base_checkpoint"])})
    for key in ("checkpoint", "rollback_checkpoint"):
        if inputs.get(key):
            protocol[key + "_sha256"] = file_sha256(inputs[key])
    return sha256_json(protocol)


def _write_config(root, config):
    path = root / "config.json"
    if path.exists():
        declared = validate_config(_read_json(path))
        _require(all(config.get(key) == value for key, value in declared.items()), "기존 작업 config가 다릅니다.")
    else:
        write_json(path, config)


def _save(path, checkpoint):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        torch.save(checkpoint, stream)


def _checkpoint(model, optimizer, config, base, schedule, condition, phase, step,
                model_id, checkpoint_id, config_hash, training_config, executed_plan):
    return {
        "schema_version": "1.1", "run_mode": config["run_mode"],
        "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
        "rng_state": _rng_state(), "step": step, "phase": phase, "condition": condition,
        "history": config["history"], "config": config, "config_hash": config_hash,
        "model_config": copy.deepcopy(base["model_config"]), "training_config": training_config,
        "model_id": model_id, "checkpoint_id": checkpoint_id, "experiment_id": config["experiment_id"],
        "base_model_id": base["model_id"], "feature_pipeline_id": base["feature_pipeline_id"],
        "preparation_sha256": base["preparation_sha256"], "schedule_id": schedule["schedule_id"],
        "batch_schedule": schedule, "executed_plan": executed_plan,
    }


def _reload_evidence(model, path, loader, checkpoint, device):
    state = _rng_state()
    try:
        ids = list(loader.eval_sets["validation"][:32])
        _require(len(ids) == 32, "재로딩 검증용 Validation 이미지 32장이 필요합니다.")
        inputs = loader.load(ids)["inputs"].to(device)
        model.eval()
        with torch.inference_mode():
            before = model(inputs).softmax(1)
        reloaded, _, _ = load_checkpoint(path, device=device, restore_rng=False)
        with torch.inference_mode():
            after = reloaded(inputs).softmax(1)
        torch.testing.assert_close(before, after, atol=1e-6, rtol=1e-5)
        return {"step": checkpoint["step"], "checkpoint_id": checkpoint["checkpoint_id"], "probe_ids": ids,
                "before_probs": before.cpu().tolist(), "after_probs": after.cpu().tolist(),
                "maxdiff": float((before - after).abs().max().item()), "atol": 1e-6, "rtol": 1e-5, "status": "PASS"}
    finally:
        _restore_rng(state)


def _environment(config, device, provenance_path):
    rulebook = Path(__file__).resolve().parents[1] / "TEAM_DEVELOPMENT_SPEC_v1.1.txt"
    _require(rulebook.is_file(), "실행 규격 v1.1 파일이 필요합니다.")
    return {"python": sys.version, "platform": platform.platform(), "torch": str(torch.__version__),
            "numpy": np.__version__, "device": str(device), "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "seed": config["seed"], "num_workers": 0, "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "team_spec_sha256": file_sha256(rulebook),
            "source_repository": "https://github.com/web-based-system/web-based-system",
            "source_commit": "d9da9375fe74eb03b9352dd030f53bee6f80a8a9",
            "source_provenance": {"path": "source_provenance.json", "sha256": file_sha256(provenance_path)}}


def _finish(root, config, checkpoints, reload_checks, exposure, history, cost, metadata, started, inputs):
    write_json(root / "checkpoints/reload_checks.json", {"schema_version": "1.1", "run_mode": config["run_mode"], "checks": reload_checks})
    write_csv(root / "schedules/exposure_log.csv", exposure, EXPOSURE_FIELDS)
    write_csv(root / "training_history.csv", history, ("step", "batch_set", "loss"))
    write_csv(root / "checkpoint_manifest.csv", checkpoints, (
        "checkpoint_id", "model_id", "experiment_id", "phase", "step", "path", "sha256", "base_model_id", "schedule_id", "config_hash",
    ))
    write_json(root / "cost.json", cost)
    provenance = {"team_main_commit": "d9da9375fe74eb03b9352dd030f53bee6f80a8a9",
                  "source_repository": "https://github.com/web-based-system/web-based-system",
                  "adapted_source": "vendor/team_main/backend/history.py",
                  "implementation_sha256": {"ml/history_training.py": file_sha256(__file__),
                      "ml/base_cnn.py": file_sha256(Path(__file__).with_name("base_cnn.py")),
                      "data_pipeline/step3_schedule.py": file_sha256(Path(__file__).resolve().parents[1] / "data_pipeline/step3_schedule.py")},
                  "input_sha256": {key: file_sha256(inputs[key]) for key in ("base_checkpoint", "schedule")},
                  "base_model_id": metadata["base_model_id"], "feature_pipeline_id": metadata["feature_pipeline_id"]}
    if config.get("step4") is True:
        provenance["model_variant"] = config["model_variant"]
        provenance["implementation_sha256"]["ml/step4_models.py"] = file_sha256(Path(__file__).with_name("step4_models.py"))
    for key in ("checkpoint", "rollback_checkpoint"):
        if inputs.get(key):
            provenance["input_sha256"][key] = file_sha256(inputs[key])
    write_json(root / "source_provenance.json", provenance)
    write_json(root / "environment.json", _environment(config, torch.device(config["device"]), root / "source_provenance.json"))
    artifacts = [{"kind": "checkpoint", "path": row["path"]} for row in checkpoints]
    artifacts.extend({"kind": kind, "path": path} for kind, path in (
        ("config", "config.json"), ("reload_checks", "checkpoints/reload_checks.json"),
        ("exposure_log", "schedules/exposure_log.csv"), ("history", "training_history.csv"),
        ("checkpoint_manifest", "checkpoint_manifest.csv"), ("cost", "cost.json"),
        ("environment", "environment.json"), ("source_provenance", "source_provenance.json"),
    ))
    if metadata.get("method") in ("M2", "M3"):
        _require((root / "method_config.json").is_file(), "삭제 방법 설정 산출물이 없습니다.")
        artifacts.append({"kind": "method_config", "path": "method_config.json"})
    result = {"artifacts": artifacts, "cost": {**cost, "elapsed_seconds": time.perf_counter() - started}, "metadata": metadata}
    write_json(root / "run_result.json", result)
    return result


def _manifest_row(checkpoint, path, root):
    return {"checkpoint_id": checkpoint["checkpoint_id"], "model_id": checkpoint["model_id"],
            "experiment_id": checkpoint["experiment_id"], "phase": checkpoint["phase"], "step": checkpoint["step"],
            "path": str(Path(path).relative_to(root)).replace("\\", "/"), "sha256": file_sha256(path),
            "base_model_id": checkpoint["base_model_id"], "schedule_id": checkpoint["schedule_id"],
            "config_hash": checkpoint["config_hash"]}


def _output(root, checkpoint_names):
    root = prepare_output_dir(root)
    ensure_new_files(root, list(checkpoint_names) + ["checkpoints/reload_checks.json", "schedules/exposure_log.csv",
                     "training_history.csv", "checkpoint_manifest.csv", "cost.json", "environment.json",
                     "source_provenance.json", "run_result.json"])
    return root


def train(config, inputs, output_dir, on_progress=None):
    started = time.perf_counter()
    config = validate_config(config)
    _require(config.get("operation") in ("train_original", "train_reference") and config.get("history") in ("early", "late"),
             "train_original/train_reference와 early/late를 지정하세요.")
    _require(config.get("training_config", TRAINING_CONFIG) == TRAINING_CONFIG, "추가 학습 설정은 200 Step·배치 50·Adam 0.0003입니다.")
    loader, schedule, base, device = _context(config, inputs)
    condition = ("r_" if config["operation"] == "train_reference" else "") + config["history"]
    phase = "reference" if condition.startswith("r_") else "original"
    model_id = config.get("model_id") or _identity("model")
    config = {**config, "device": str(device), "model_id": model_id,
              "experiment_id": config.get("experiment_id") or _identity("exp")}
    config_hash = _protocol_hash(config, schedule, inputs, TRAINING_CONFIG)
    paths = [f"checkpoints/{condition}_step{step:03d}.pt" for step in CHECKPOINT_STEPS]
    root = _output(output_dir, paths)
    _write_config(root, config)
    _seed(config["seed"])
    model = build_model(base.get("model_config")).to(device)
    model.load_state_dict(base["model_state_dict"], strict=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=TRAINING_CONFIG["learning_rate"])
    store = ImageStore(loader)
    plan = schedule["plans"][condition]
    exposure, history, checkpoints, reload_checks = [], [], [], []
    done = 0
    update_seconds, checkpoint_io_seconds, reload_seconds = 0.0, 0.0, 0.0
    for stop, relative in zip(CHECKPOINT_STEPS, paths):
        segment_started = time.perf_counter()
        _execute(model, optimizer, plan[done:stop], store, device, condition, exposure, history, on_progress, 200, config)
        _synchronize(device)
        update_seconds += time.perf_counter() - segment_started
        done = stop
        checkpoint = _checkpoint(model, optimizer, config, base, schedule, condition, phase, stop,
                                 model_id, _identity("ckpt"), config_hash, TRAINING_CONFIG, plan[:stop])
        checkpoint["base_checkpoint_sha256"] = file_sha256(inputs["base_checkpoint"])
        path = root / relative
        io_started = time.perf_counter()
        _save(path, checkpoint)
        checkpoints.append(_manifest_row(checkpoint, path, root))
        checkpoint_io_seconds += time.perf_counter() - io_started
        reload_started = time.perf_counter()
        reload_checks.append(_reload_evidence(model, path, loader, checkpoint, device))
        _synchronize(device)
        reload_seconds += time.perf_counter() - reload_started
        emit_progress(on_progress, "checkpoint_reload", len(checkpoints), len(CHECKPOINT_STEPS), "checkpoint")
    _synchronize(device)
    _require(len(history) == 200 and len(exposure) == 10000, "실행된 추가 학습량이 다릅니다.")
    episode = set(loader.eval_sets["forget"])
    expected_exposures = 0 if phase == "reference" else 2000
    _require(sum(row["sample_id"] in episode for row in exposure) == expected_exposures, "실행된 Episode 노출이 다릅니다.")
    metadata = {key: checkpoint[key] for key in ("checkpoint_id", "model_id", "condition", "phase", "step", "base_model_id", "feature_pipeline_id", "experiment_id")}
    metadata.update({"checkpoint": paths[-1], "schedule_id": schedule["schedule_id"],
                     "checkpoints": [{"step": row["step"], "path": row["path"], "checkpoint_id": row["checkpoint_id"]} for row in checkpoints]})
    cost = {**STANDARD_COST, "additional_train_seconds": update_seconds, "gradient_updates": 200,
            "checkpoint_bytes": sum((root / row["path"]).stat().st_size for row in checkpoints),
            "evaluation_seconds": reload_seconds, "checkpoint_io_seconds": checkpoint_io_seconds}
    return _finish(root, config, checkpoints, reload_checks, exposure, history, cost, metadata, started, inputs)


def unlearn_model(config, inputs, output_dir, on_progress=None):
    started = time.perf_counter()
    config = validate_config(config)
    method = config.get("method")
    _require(method in ("M2", "M3"), "모델 갱신은 M2 또는 M3을 지정하세요.")
    _require(isinstance(inputs, dict) and inputs.get("checkpoint"), "Original/Reference 체크포인트가 필요합니다.")
    loader, schedule, base, device = _context(config, inputs)
    source = _read_checkpoint(inputs["checkpoint"])
    _require(source.get("phase") in ("original", "reference") and source.get("step") == 200,
             "추가 학습 Step 200 체크포인트에서 시작해야 합니다.")
    for key, expected in (("base_model_id", base["model_id"]), ("feature_pipeline_id", base["feature_pipeline_id"]),
                          ("preparation_sha256", base["preparation_sha256"]), ("schedule_id", schedule["schedule_id"])):
        _require(source.get(key) == expected, "Unlearning 입력 계보가 다릅니다.", field=key)
    condition = source["condition"]
    _require(condition in schedule["plans"] and source.get("executed_plan") == schedule["plans"][condition],
             "Original/Reference의 실행 일정이 다릅니다.")
    _require(source.get("batch_schedule") == schedule and source.get("training_config") == TRAINING_CONFIG,
             "Original/Reference의 전체 일정·학습 설정이 다릅니다.")
    _require(source.get("base_checkpoint_sha256") == file_sha256(inputs["base_checkpoint"]),
             "Original/Reference의 Base 체크포인트 해시가 다릅니다.")
    if config.get("step4") is True:
        original_variant = "B2" if config.get("model_variant") == "B3" else config.get("model_variant")
        _require(source.get("config", {}).get("model_variant") == original_variant,
                 "STEP4 변형과 Original/Reference 계보가 다릅니다.", expected_variant=original_variant)
    history_name = condition.removeprefix("r_")
    _require(config.get("history", history_name) == history_name, "Original과 학습 이력 조건이 다릅니다.")
    config = {**config, "history": history_name, "operation": "unlearn", "device": str(device),
              "model_id": config.get("model_id") or _identity("model"),
              "experiment_id": config.get("experiment_id") or _identity("exp")}
    training_config = resolve_ft_config(config, FT_CONFIG) if method == "M2" else TRAINING_CONFIG
    config_hash = _protocol_hash(config, schedule, inputs, training_config)
    root = _output(output_dir, ["checkpoints/final.pt", "method_config.json"])
    _write_config(root, config)
    store = ImageStore(loader)
    if method == "M2":
        _seed(config["seed"])
        model = build_model(base.get("model_config")).to(device)
        model.load_state_dict(source["model_state_dict"], strict=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=training_config["learning_rate"])
        rows = [{"step": 201 + index, "batch_set": "retain", "sample_ids": ids}
                for index, ids in enumerate(schedule["batches"]["retain"])]
        prefix = source["executed_plan"]
        phase = "fine_tuning"
        restored_step = 200
    else:
        _require(not condition.startswith("r_") and inputs.get("rollback_checkpoint"), "M3에는 Original의 복원 체크포인트가 필요합니다.")
        restored_step = 0 if history_name == "early" else 160
        model, optimizer, restored = load_checkpoint(inputs["rollback_checkpoint"], device=device, restore_rng=True)
        _require(restored.get("condition") == condition and restored.get("step") == restored_step,
                 "M3 복원 시점·조건이 다릅니다.")
        for key in ("base_model_id", "feature_pipeline_id", "preparation_sha256", "schedule_id", "model_id", "config_hash", "base_checkpoint_sha256"):
            _require(restored.get(key) == source.get(key), "복원 체크포인트 계보가 다릅니다.", field=key)
        _require(restored.get("batch_schedule") == schedule and restored.get("training_config") == TRAINING_CONFIG,
                 "복원 체크포인트의 전체 일정·학습 설정이 다릅니다.")
        reference_plan = schedule["plans"]["r_" + history_name]
        prefix = restored["executed_plan"]
        _require(prefix == reference_plan[:restored_step], "복원 이전의 Base 배치 순서가 Reference와 다릅니다.")
        rows = reference_plan[restored_step:]
        phase = "rollback_replay"
    exposure, training_history = [], []
    training_started = time.perf_counter()
    _execute(model, optimizer, rows, store, device, condition, exposure, training_history, on_progress,
             250 if method == "M2" else 200, config)
    _synchronize(device)
    seconds = time.perf_counter() - training_started
    expected_updates = 50 if method == "M2" else 200 - restored_step
    _require(len(training_history) == expected_updates, "Unlearning 실행 업데이트 수가 다릅니다.")
    _require(set(row["sample_id"] for row in exposure).isdisjoint(loader.eval_sets["forget"]), "삭제 데이터를 다시 학습했습니다.")
    write_json(root / "method_config.json", {
        "schema_version": "1.1", "run_mode": config["run_mode"], "history": history_name, "method": method,
        "model_role": source["phase"], "source_condition": condition,
        "params": {**training_config, "steps": expected_updates, "reset_optimizer": method == "M2"},
        "source_checkpoint_id": source["checkpoint_id"], "source_checkpoint_sha256": file_sha256(inputs["checkpoint"]),
        "base_checkpoint_sha256": file_sha256(inputs["base_checkpoint"]),
        "rollback_checkpoint_id": restored["checkpoint_id"] if method == "M3" else None,
        "rollback_checkpoint_sha256": file_sha256(inputs["rollback_checkpoint"]) if method == "M3" else None,
        "restored_step": restored_step, "schedule_id": schedule["schedule_id"], "schedule_hash": schedule["schedule_hash"],
    })
    checkpoint = _checkpoint(model, optimizer, config, base, schedule, condition, phase,
                             250 if method == "M2" else 200, config.get("model_id") or _identity("model"),
                             _identity("ckpt"), config_hash, training_config, prefix + rows)
    checkpoint.update({"parent_checkpoint_id": source["checkpoint_id"], "method": method,
                       "restored_step": restored_step, "base_checkpoint_sha256": file_sha256(inputs["base_checkpoint"])})
    path = root / "checkpoints/final.pt"
    io_started = time.perf_counter()
    _save(path, checkpoint)
    manifest = _manifest_row(checkpoint, path, root)
    checkpoint_io_seconds = time.perf_counter() - io_started
    reload_started = time.perf_counter()
    reload_check = _reload_evidence(model, path, loader, checkpoint, device)
    _synchronize(device)
    reload_seconds = time.perf_counter() - reload_started
    metadata = {key: checkpoint[key] for key in ("checkpoint_id", "model_id", "condition", "phase", "step", "base_model_id", "feature_pipeline_id", "experiment_id")}
    metadata.update({"checkpoint": "checkpoints/final.pt", "method": method, "restored_step": restored_step,
                     "schedule_id": schedule["schedule_id"]})
    cost = {**STANDARD_COST, "unlearn_seconds": seconds, "replay_seconds": seconds if method == "M3" else None,
            "gradient_updates": expected_updates, "checkpoint_bytes": path.stat().st_size,
            "evaluation_seconds": reload_seconds, "checkpoint_io_seconds": checkpoint_io_seconds}
    return _finish(root, config, [manifest], [reload_check], exposure, training_history, cost, metadata, started, inputs)
