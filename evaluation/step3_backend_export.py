"""팀 체크포인트로 A의 전체 코호트를 추론한다. 누락된 모델은 학습하지 않는다.

분류 확률은 각 상태의 CNN, 검색 특징은 항상 별도의 고정 Base CNN을 쓴다.
실험 NPZ의 Retain1000을 전체9500이라고 바꾸지 않고 원본 이미지에서 추론한다.
"""

import importlib.util
import json
from pathlib import Path
import sys
import time

from contracts.step2 import (ProjectError, ensure_new_files, file_sha256, make_result,
                             prepare_output_dir, sha256_json, write_json)
from contracts.step3 import load_preparation, read_json, validate_step3_config
from data_pipeline.step2_loaders import ImageBatchLoader
from .step2_backend import read_backend_bank
from .step2_neighbors import BackendNeighborIndex
from .step2_validation import _cosine, compare_state_dicts, validate_memory_bank, validate_prediction_records
from .step3_checkpoint import load_tensor_state


class _CanonicalIndex:
    """공통 JSON 규격의 거리/sample_id 순서. 기존 A 검증기와 같은 계산이다."""
    def __init__(self, bank):
        self.entries = bank["entries"]

    def query(self, vector, sample_id):
        entries = {entry["sample_id"]: entry for entry in self.entries}
        nearest = sorted((_cosine(vector, entry["feature_vector"]), entry["sample_id"])
                         for entry in self.entries if entry["sample_id"] != sample_id)[:5]
        if len(nearest) != 5:
            raise ProjectError("INVALID_CONFIG", "공통 JSON 검색에는 자기 제외 후 후보5개가 필요합니다.")
        votes = [0.0] * 10
        for _, sid in nearest:
            votes[entries[sid]["class_id"]] += 0.2
        return [sid for _, sid in nearest], [distance for distance, _ in nearest], votes


def _model(code, state, model_profile):
    import torch
    name = "_a_step3_external_" + file_sha256(code)[:16]
    spec = importlib.util.spec_from_file_location(name, code)
    if spec is None or spec.loader is None:
        raise ProjectError("INVALID_CONFIG", "외부 cnn.py를 읽을 수 없습니다.")
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        with torch.random.fork_rng(devices=[]):
            net = (module.BaseCNN() if model_profile == "b_step2_base_cnn_v1" else module.SpecCNN()).cpu()
        net.load_state_dict(state, strict=True)
        if not callable(getattr(net, "features", None)) or not callable(getattr(net, "classifier", None)):
            raise ValueError("SpecCNN needs features and classifier")
        return net.eval()
    except Exception as exc:
        raise ProjectError("VALIDATION_FAILED", "선택한 팀 CNN과 체크포인트가 맞지 않습니다.", {"reason": str(exc)}) from exc
    finally:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous


def export_backend_step3(config, inputs, output_dir, on_progress=None):
    """필수: preparation_dir, backend_dir, raw_dir, base_checkpoint, full_bank,
    before_checkpoint, reference_checkpoint. M2/M3는 after_checkpoint도 필수다.

    선택: retained_bank, dataset_factory(worker 검증 주입), extra_reference_checkpoints.
    backend_history_v1 파일은 config.checkpoint_profile로 명시한다. 다른 파트가
    저장하지 않은 M2/M3 상태를 Reference·Original로 대체하거나 재학습하지 않는다.
    """
    started = time.perf_counter()
    config = validate_step3_config(config, "evaluate")
    if config.get("history") not in ("early", "late") or config.get("method") not in ("M1", "M2", "M3"):
        raise ProjectError("INVALID_CONFIG", "내보낼 history와 M1/M2/M3를 명시하세요.")
    if config.get("reference_policy") not in ("paired_original", "paired_finetuned"):
        raise ProjectError("INVALID_CONFIG", "Reference 정책을 명시하세요.")
    if config["reference_policy"] == "paired_finetuned" and config["method"] != "M2":
        raise ProjectError("INVALID_CONFIG", "paired_finetuned는 M2에 사용합니다.")
    for key in ("source_experiment_id", "source_base_model_id", "comparison_group_id", "model_variant"):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ProjectError("INVALID_CONFIG", "내보내기 출처 설정이 필요합니다.", {"field": key})
    if config["model_variant"] not in ("B0", "B1", "B2", "B3"):
        raise ProjectError("INVALID_CONFIG", "model_variant는 B0~B3입니다.")
    if any(key in config for key in ("before_context", "after_context", "reference_context")):
        raise ProjectError("INVALID_CONFIG", "내보내기는 파일 해시로 문맥을 생성합니다. 기존 평가 context 대신 전용 export 설정을 사용하세요.")
    required = ("preparation_dir", "backend_dir", "raw_dir", "base_checkpoint", "full_bank", "before_checkpoint", "reference_checkpoint")
    if not isinstance(inputs, dict) or any(not isinstance(inputs.get(key), (str, Path)) for key in required):
        raise ProjectError("INVALID_CONFIG", "전체 추론에 필요한 준비·코드·원본·bank·모델 경로가 필요합니다.")
    if inputs.get("dataset_factory") is not None and not callable(inputs["dataset_factory"]):
        raise ProjectError("INVALID_CONFIG", "dataset_factory는 worker용 callable이어야 합니다.")
    after_path = inputs.get("after_checkpoint")
    if after_path is None and config["method"] == "M1":
        after_path = inputs["before_checkpoint"]
    if not isinstance(after_path, (str, Path)) or not Path(after_path).is_file():
        raise ProjectError("NOT_FOUND", "M2/M3의 실제 after 체크포인트가 필요합니다. 기존 백엔드는 이 가중치를 저장하지 않을 수 있습니다.")
    policies = config.get("extra_reference_policies", [])
    extras = inputs.get("extra_reference_checkpoints", {})
    if not isinstance(extras, dict) or set(extras) != set(policies):
        raise ProjectError("CONFLICT", "추가 Reference 정책과 체크포인트가 정확히 대응해야 합니다.")
    for key in policies:
        if key == "paired_finetuned" and config["method"] != "M2":
            raise ProjectError("INVALID_CONFIG", "M2 이외에는 FT Reference를 사용할 수 없습니다.")
        if not isinstance(extras[key], (str, Path)) or not Path(extras[key]).is_file():
            raise ProjectError("NOT_FOUND", "추가 Reference 실제 체크포인트가 없습니다.", {"reference_policy": key})
    names = ("forget", "retain", "validation", "public_test")
    requested = config.get("eval_sets", list(names))
    if (not isinstance(requested, list)
            or any(not isinstance(name, str) or name not in names for name in requested)
            or not {"forget", "retain", "public_test"} <= set(requested)
            or len(set(requested)) != len(requested)):
        raise ProjectError("INVALID_CONFIG", "전체 Forget/Retain/Public Test와 선택적 Validation을 내보냅니다. Holdout은 지원하지 않습니다.")
    batch_size = config.get("batch_size", 128)
    if type(batch_size) is not int or not 1 <= batch_size <= 1024:
        raise ProjectError("INVALID_CONFIG", "batch_size는 1~1024 정수여야 합니다.")
    prepared = load_preparation(config, inputs["preparation_dir"])
    model_profile = config.get("model_profile", "backend_spec_cnn_v1")
    bank_profile = config.get("bank_profile", "backend_npz_v1")
    if model_profile not in ("backend_spec_cnn_v1", "b_step2_base_cnn_v1") or bank_profile not in ("backend_npz_v1", "canonical_v1"):
        raise ProjectError("INVALID_CONFIG", "명시적인 CNN/bank 프로필을 선택하세요.")
    code = Path(inputs["backend_dir"]) / ("base_cnn.py" if model_profile == "b_step2_base_cnn_v1" else "cnn.py")
    checkpoints = {"base": Path(inputs["base_checkpoint"]), "before": Path(inputs["before_checkpoint"]),
                   "after": Path(after_path), "reference": Path(inputs["reference_checkpoint"]),
                   **{"extra_" + policy: Path(path) for policy, path in extras.items()}}
    for path in [code, Path(inputs["full_bank"]), *checkpoints.values()]:
        if not path.is_file():
            raise ProjectError("NOT_FOUND", "전체 추론 입력 파일이 없습니다.", {"path": str(path)})
    hashes = {name: file_sha256(path) for name, path in checkpoints.items()}
    hashes.update(external_cnn=file_sha256(code), full_bank=file_sha256(inputs["full_bank"]))
    profile = config.get("checkpoint_profile", "tensor_only")
    states, checkpoint_reports = {}, {}
    for role, path in checkpoints.items():
        states[role], checkpoint_reports[role] = load_tensor_state(path, checkpoint_profile=profile)
    before_step = config.get("before_step", 200)
    after_step = config.get("after_step", 50 if config["method"] == "M2" else before_step if config["method"] == "M1" else 200)
    reference_step = config.get("reference_step", after_step if config["reference_policy"] == "paired_finetuned" else before_step)
    steps = {"before": before_step, "after": after_step, "reference": reference_step,
             **{"extra_" + policy: before_step if policy == "paired_original" else after_step for policy in policies}}
    if any(type(step) is not int or step < 0 for step in steps.values()):
        raise ProjectError("INVALID_CONFIG", "내보낼 모델 Step은 0 이상 정수여야 합니다.")
    for role, step in steps.items():
        if "step" in checkpoint_reports[role] and checkpoint_reports[role]["step"] != step:
            raise ProjectError("CONFLICT", "체크포인트에 저장된 Step과 내보내기 설정이 다릅니다.", {"role": role, "expected": step, "actual": checkpoint_reports[role]["step"]})
    # history 체크포인트의 condition은 학습 계보다. FT/Replay 뒤에도 after는
    # 원래 history, 모든 정책의 Reference는 r_history로 저장해야 한다.
    # 순수 tensor에는 이 metadata가 없으므로 호출자 선언 이상의 인증은 안 한다.
    expected_conditions = {role: (config["history"] if role in ("before", "after") else "r_" + config["history"])
                           for role in steps}
    for role, expected in expected_conditions.items():
        if checkpoint_reports[role].get("condition", expected) != expected:
            raise ProjectError("CONFLICT", "체크포인트의 Early/Late 계보가 설정과 다릅니다.",
                               {"role": role, "expected": expected, "actual": checkpoint_reports[role]["condition"]})
    if config["method"] == "M1":
        compare_state_dicts(states["before"], states["after"])
    bank_config = dict(config)
    bank_config.pop("memory_state", None)
    if bank_profile == "canonical_v1":
        full = read_json(inputs["full_bank"])
        if not isinstance(full, dict) or full.get("neighbor_policy", "distance_sample_id_v1") != "distance_sample_id_v1":
            raise ProjectError("CONFLICT", "canonical_v1은 공통 JSON bank의 거리/sample_id 순서를 사용합니다.")
        # B-STEP2 full_bank는 학습 때 사용한 준비 metadata와 체크포인트의
        # 바이트 해시를 함께 저장한다. 존재하는 출처 필드는 반드시 대조한다.
        for field, expected in (("checkpoint_sha256", hashes["base"]),
                                ("preparation_sha256", file_sha256(Path(inputs["preparation_dir"]) / "data_preparation.json"))):
            if field in full and full[field] != expected:
                raise ProjectError("CONFLICT", "공통 bank의 원본 출처 해시가 다릅니다.", {"field": field})
        validate_memory_bank(full, prepared["selection"], config=bank_config)
    else:
        full = read_backend_bank(bank_config, inputs["preparation_dir"], inputs["full_bank"],
                                 checkpoint_path=inputs["base_checkpoint"])
    retained = {**full, "bank_id": "bank_" + sha256_json({"source": hashes["full_bank"], "snapshot": "base_entries"})[:16],
                "entries": [entry for entry in full["entries"] if entry["role"] == "base"],
                "evaluation_snapshot": "base_entries_only", "production_deletion_provenance_verified": False}
    if inputs.get("retained_bank") is not None:
        if not isinstance(inputs["retained_bank"], (str, Path)) or not Path(inputs["retained_bank"]).is_file():
            raise ProjectError("NOT_FOUND", "삭제 후 bank 경로가 잘못됐거나 파일이 없습니다.")
        actual = (read_json(inputs["retained_bank"]) if bank_profile == "canonical_v1" else
                  read_backend_bank(bank_config, inputs["preparation_dir"], inputs["retained_bank"],
                                    checkpoint_path=inputs["base_checkpoint"], retained_only=True))
        if {e["sample_id"]: e for e in retained["entries"]} != {e["sample_id"]: e for e in actual["entries"]}:
            raise ProjectError("CONFLICT", "제공한 삭제 후 bank가 원래 Base 특징을 보존하지 않습니다.")
        retained = actual
        hashes["retained_bank"] = file_sha256(inputs["retained_bank"])
    validate_memory_bank(full, prepared["selection"], config=bank_config)
    validate_memory_bank(retained, prepared["selection"], config=bank_config, retained_only=True)
    loader = ImageBatchLoader(inputs["preparation_dir"], inputs["raw_dir"], inputs.get("dataset_factory"))
    models = {role: _model(code, state, model_profile) for role, state in states.items()}
    original_states = {role: {key: tensor.clone() for key, tensor in model.state_dict().items()} for role, model in models.items()}
    import torch
    roles = [role for role in checkpoints if role != "base"]
    contexts = {}
    for role in roles:
        bank = full if role == "before" else retained
        phase = "original" if role == "before" else config["method"] if role == "after" else "reference"
        contexts[role] = {"experiment_id": "exp_" + sha256_json({"source": config["source_experiment_id"], "role": role,
                             "history": config["history"], "method": config["method"], "checkpoint": hashes[role], "bank": bank["bank_id"]})[:16],
                          "model_id": "model_" + hashes[role][:16], "checkpoint_id": "ckpt_" + hashes[role][:16],
                          "phase": phase, "step": steps[role],
                          "memory_bank_id": bank["bank_id"], "feature_pipeline_id": full["feature_pipeline_id"]}
    records = {role: [] for role in roles}
    queries = {}
    index_class = _CanonicalIndex if bank_profile == "canonical_v1" else BackendNeighborIndex
    indices = {"before": index_class(full), "retained": index_class(retained)}
    expected_ids = [sid for name in requested for sid in prepared["sets"][name]]
    with torch.inference_mode():
        for name in requested:
            ids = prepared["sets"][name]
            for start in range(0, len(ids), batch_size):
                batch = loader.load(ids[start:start + batch_size])
                frozen = models["base"].features(batch["inputs"]).cpu().tolist()
                for sid, vector in zip(batch["sample_ids"], frozen):
                    queries[sid] = vector
                for role in roles:
                    net = models[role]
                    probs = torch.softmax(net.classifier(net.features(batch["inputs"])), dim=1).cpu().tolist()
                    index = indices["before" if role == "before" else "retained"]
                    for sid, vector, model_probs in zip(batch["sample_ids"], frozen, probs):
                        neighbor_ids, distances, knn = index.query(vector, sid)
                        records[role].append({"schema_version": config["schema_version"], "run_mode": config["run_mode"],
                            **contexts[role], "sample_id": sid, "eval_set": name, "modality": "image", "class_names": config["class_names"],
                            "model_probs": model_probs, "knn_probs": knn, "combined_probs": [.8*a+.2*b for a,b in zip(model_probs, knn)],
                            "neighbor_ids": neighbor_ids, "neighbor_distances": distances})
                if on_progress is not None:
                    on_progress({"stage": "export_backend_step3", "current": len(queries), "total": len(expected_ids), "unit": "sample"})
    validations = {}
    for role in roles:
        bank = full if role == "before" else retained
        validations[role] = validate_prediction_records(records[role], bank, expected_context=contexts[role],
                                                         expected_sample_ids=expected_ids, query_features=queries)
    if any(not torch.equal(tensor, models[role].state_dict()[key]) for role, state in original_states.items() for key, tensor in state.items()):
        raise ProjectError("CONFLICT", "추론 중 모델 tensor가 변경됐습니다.")
    if any(file_sha256(path) != hashes[role] for role, path in checkpoints.items()) or file_sha256(code) != hashes["external_cnn"]:
        raise ProjectError("CONFLICT", "추론 중 모델 또는 외부 코드가 변경됐습니다.")
    if file_sha256(inputs["full_bank"]) != hashes["full_bank"] or load_preparation(config, inputs["preparation_dir"])["input_hashes"] != prepared["input_hashes"]:
        raise ProjectError("CONFLICT", "추론 중 bank 또는 준비 자료가 변경됐습니다.")
    if "retained_bank" in hashes and file_sha256(inputs["retained_bank"]) != hashes["retained_bank"]:
        raise ProjectError("CONFLICT", "추론 중 삭제 후 bank가 변경됐습니다.")
    comparison = dict(config)
    comparison.pop("evaluation", None)
    comparison.update(original_model_id=contexts["before"]["model_id"], model_id=contexts["after"]["model_id"],
                      reference_model_id=contexts["reference"]["model_id"], experiment_id=contexts["after"]["experiment_id"],
                      before_context=contexts["before"], after_context=contexts["after"], reference_context=contexts["reference"], eval_sets=requested)
    comparison["extra_reference_contexts"] = {policy: contexts["extra_"+policy] for policy in policies}
    files = {role: (role + "_predictions.jsonl") for role in ("before", "after", "reference")}
    files.update({"extra_"+policy: "references/"+policy+"_predictions.jsonl" for policy in policies})
    output_names = ["before_bank.json", "retained_bank.json", "query_features.json", "comparison_config.json",
                    "evaluation_inputs.json", "export_report.json", *files.values()]
    output = prepare_output_dir(output_dir)
    ensure_new_files(output, output_names)
    write_json(output/"before_bank.json", full)
    write_json(output/"retained_bank.json", retained)
    write_json(output/"query_features.json", {"feature_pipeline_id": full["feature_pipeline_id"], "features": queries})
    for role, name in files.items():
        path = output/name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x",encoding="utf-8",newline="\n") as stream:
            for record in records[role]:
                stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n")
    write_json(output/"comparison_config.json",comparison)
    write_json(output/"evaluation_inputs.json", {"before_predictions":files["before"],"after_predictions":files["after"],
               "reference_predictions":files["reference"],"extra_reference_predictions":{p:files["extra_"+p] for p in policies},
               "preparation_dir":"caller supplies original A preparation", "mia_samples":"caller supplies preselected MIA manifest"})
    write_json(output/"export_report.json", {"schema_version":config["schema_version"],"run_mode":config["run_mode"],
        "scope":"full_cohort_inference", "coverage":{name:len(prepared["sets"][name]) for name in requested},
        "checkpoint_reports":checkpoint_reports,"input_sha256":hashes,"prediction_validations":validations,
        "declared_steps":steps, "expected_checkpoint_conditions":expected_conditions,
        "model_profile":model_profile,"bank_profile":bank_profile,
        "tensor_only_step_source":"caller before_step/after_step/reference_step or documented protocol default; not training proof",
        "query_features":"frozen Base CNN, independently of each classification CNN", "evaluation_snapshots_only":True,
        "missing_model_retrained":False,"checkpoint_state_restored":False,"source_registry_ids_verified":False,
        "training_provenance_verified":False,"holdout_accessed":False,"gradient_updates":0})
    return make_result([{"kind":"backend_step3_export","path":name} for name in output_names], time.perf_counter()-started,
                       metadata={"run_mode":config["run_mode"],"scope":"full_cohort_inference","coverage":{name:len(prepared["sets"][name]) for name in requested}})
