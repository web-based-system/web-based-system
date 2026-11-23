"""Step3의 예측 독립 MIA 표본 고정과 loss 기반 ROC-AUC 평가.

Episode를 Member=1, 클래스 분포가 같은 Public Test를 Non-member=0으로
사용한다. 점수는 항상 -CrossEntropy이며 결과에 따라 부호를 뒤집지 않는다.
모델·Flask·DB·scikit-learn에 의존하지 않고 Holdout 정답을 읽지 않는다.
"""

from collections import Counter
import json
import math
from numbers import Real
from pathlib import Path
import random
import re
import time

from contracts.step2 import (
    CLASS_NAMES, SCHEMA_VERSION, ProjectError, emit_progress, ensure_new_files,
    file_sha256, make_result, prepare_output_dir, sha256_json, write_csv, write_json,
)
from contracts.step3 import load_preparation, validate_step3_config
from data_pipeline.step2_data import read_strict_csv


SAMPLE_FIELDS = ["sample_id", "eval_set", "member", "label"]
POLICY = "class_matched_sorted_ids_random_sample_v1"
PURPOSE = "step3_mia_members_and_nonmembers_v1"
LOSS_EPSILON = 1e-12
ATOL = 1e-6
PREDICTION_TYPES = ("model", "knn", "combined")
OUTPUTS = ["mia/mia_samples.json", "mia/mia_samples.csv", "mia/sampling_report.json"]


def _fail(message, *, code="INVALID_CONFIG", **details):
    raise ProjectError(code, message, details)


def _json(path):
    try:
        with Path(path).open("r", encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, UnicodeError, ValueError) as error:
        raise ProjectError("INVALID_CONFIG", "MIA JSON을 읽을 수 없습니다.", {"path": str(path), "reason": str(error)}) from error


def _size(config):
    overrides = ("mia_samples_per_class", "mia_samples_per_group")
    if config["run_mode"] == "research" and any(key in config for key in overrides):
        _fail("연구용 MIA 표본 수는 S1=500/500, S2=200/200으로 고정됩니다.")
    key = "mia_samples_per_class" if config["scenario"] == "S1" else "mia_samples_per_group"
    other = overrides[1] if key == overrides[0] else overrides[0]
    if other in config:
        _fail("다른 시나리오의 MIA 표본 수 옵션을 사용할 수 없습니다.", field=other)
    count = config.get(key, 50 if config["scenario"] == "S1" else 200)
    if type(count) is not int or count <= 0:
        _fail("MIA 표본 수는 양의 정수여야 합니다.", field=key)
    return count


def _manifest(config, prepared):
    count = _size(config)
    sets, labels = prepared["sets"], prepared["labels"]
    groups = {}
    for group in ("forget", "public_test"):
        ids = sets.get(group)
        if not isinstance(ids, list) or not ids or len(ids) != len(set(ids)):
            _fail("MIA 후보 평가 집합이 없거나 중복됐습니다.", eval_set=group)
        by_class = {class_id: [] for class_id in range(10)}
        for sample_id in ids:
            label = labels.get((group, sample_id))
            if type(label) is not int or label not in range(10):
                _fail("MIA 후보의 정답이 없거나 잘못됐습니다.", sample_id=sample_id)
            by_class[label].append(sample_id)
        groups[group] = {class_id: sorted(values) for class_id, values in by_class.items()}
    if set(sets["forget"]) & set(sets["public_test"]):
        _fail("MIA Member와 Non-member 후보가 겹칩니다.")
    if config["run_mode"] == "research":
        expected = [50] * 10 if config["scenario"] == "S1" else [500 if c == 3 else 0 for c in range(10)]
        if [len(groups["forget"][c]) for c in range(10)] != expected:
            _fail("연구용 Episode 후보의 클래스 분포가 다릅니다.")
        if [len(groups["public_test"][c]) for c in range(10)] != [200] * 10:
            _fail("연구용 Public Test 후보는 클래스당 200개여야 합니다.")
    seed_material = {"seed": config["seed"], "purpose": PURPOSE}
    derived_seed = int(sha256_json(seed_material), 16)
    rng = random.Random(derived_seed)
    samples = []
    for class_id in (range(10) if config["scenario"] == "S1" else (3,)):
        for group, member in (("forget", 1), ("public_test", 0)):
            candidates = groups[group][class_id]
            if len(candidates) < count:
                _fail("MIA의 클래스 대응 표본 수를 충족할 수 없습니다.", eval_set=group, class_id=class_id, required=count, actual=len(candidates))
            # 후보와 최종 기록을 정렬한다. 표본 선택은 예측·손실과 무관하다.
            selected = sorted(rng.sample(candidates, count))
            samples.extend({"sample_id": sid, "eval_set": group, "member": member, "label": class_id} for sid in selected)
    samples.sort(key=lambda row: (-row["member"], row["label"], row["sample_id"]))
    payload = {
        "schema_version": SCHEMA_VERSION, "run_mode": config["run_mode"],
        "dataset_id": config["dataset_id"], "dataset_version": config["dataset_version"],
        "seed": config["seed"], "scenario": config["scenario"],
        "class_names": list(CLASS_NAMES[config["dataset_id"]]),
        "source_profile": config.get("source_profile", "pipeline_v1"),
        "memory_selection_policy": config.get("memory_selection_policy", "a_python_v1"),
        "preparation_sha256": file_sha256(Path(prepared["root"]) / "data_preparation.json"),
        "preparation_output_hashes": dict(prepared["metadata"]["output_hashes"]),
        "selection_policy": POLICY,
        "selection_seed": config["seed"], "rng_purpose": PURPOSE,
        "rng_seed_sha256": sha256_json(seed_material),
        "candidate_order": "canonical sample_id ascending within class",
        "selection_scope": "prediction-independent labels and IDs only; shared across histories and methods",
        "score_policy": "negative_cross_entropy", "loss_probability_floor": LOSS_EPSILON,
        "member_value": 1, "nonmember_value": 0,
        "counts": {"members": sum(row["member"] for row in samples),
                   "nonmembers": sum(1 - row["member"] for row in samples),
                   "per_selected_class_per_group": count},
        "samples": samples,
    }
    payload["manifest_content_hash"] = sha256_json(payload)
    return payload


def _verify_manifest_content(manifest):
    """상위 공개 계산 함수도 잘못된 manifest를 그대로 신뢰하지 않는다."""
    if not isinstance(manifest, dict):
        _fail("MIA manifest는 객체여야 합니다.")
    body = {key: value for key, value in manifest.items() if key != "manifest_content_hash"}
    try:
        digest = sha256_json(body)
    except (TypeError, ValueError) as error:
        raise ProjectError("INVALID_CONFIG", "MIA manifest에 JSON이 아닌 값이 있습니다.") from error
    if manifest.get("manifest_content_hash") != digest:
        _fail("MIA manifest 내용 해시가 다릅니다.", code="CONFLICT")
    dataset = manifest.get("dataset_id")
    if (manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("run_mode") not in ("mock", "research")
            or not isinstance(dataset, str) or dataset not in CLASS_NAMES or manifest.get("dataset_version") != "v1"
            or manifest.get("class_names") != CLASS_NAMES[dataset]
            or type(manifest.get("seed")) is not int or manifest["seed"] not in (21, 42)
            or manifest.get("scenario") not in ("S1", "S2")
            or manifest.get("selection_policy") != POLICY or manifest.get("rng_purpose") != PURPOSE
            or manifest.get("score_policy") != "negative_cross_entropy"
            or manifest.get("loss_probability_floor") != LOSS_EPSILON
            or type(manifest.get("member_value")) is not int or manifest["member_value"] != 1
            or type(manifest.get("nonmember_value")) is not int or manifest["nonmember_value"] != 0):
        _fail("MIA manifest의 설정·점수 정책이 다릅니다.")
    if (type(manifest.get("selection_seed")) is not int or manifest["selection_seed"] != manifest["seed"]
            or manifest.get("rng_seed_sha256") != sha256_json({"seed": manifest["seed"], "purpose": PURPOSE})
            or manifest.get("source_profile") not in ("pipeline_v1", "lsy_step1")
            or manifest.get("memory_selection_policy") not in ("a_python_v1", "backend_numpy_v1")):
        _fail("MIA manifest의 선정 시드·호환 프로필이 다릅니다.")
    rows = manifest.get("samples")
    if not isinstance(rows, list) or not rows:
        _fail("MIA 표본 명단이 비어 있습니다.")
    seen, counts = set(), {0: Counter(), 1: Counter()}
    for row in rows:
        if not isinstance(row, dict) or set(row) != set(SAMPLE_FIELDS):
            _fail("MIA 표본 행의 필드가 다릅니다.")
        member, label, sid = row["member"], row["label"], row["sample_id"]
        group = "forget" if member == 1 else "public_test"
        source = "train" if member == 1 else "test"
        if (type(member) is not int or member not in (0, 1) or type(label) is not int or label not in range(10)
                or row["eval_set"] != group or not isinstance(sid, str)
                or re.fullmatch(re.escape(dataset + "_v1_" + source + "_") + r"[0-9]{6}", sid) is None
                or sid in seen):
            _fail("MIA 표본 ID·라벨·소속·중복이 잘못됐습니다.")
        seen.add(sid)
        counts[member][label] += 1
    if counts[0] != counts[1] or not counts[0]:
        _fail("MIA Member/Non-member의 클래스 분포가 다릅니다.")
    declared = manifest.get("counts")
    if (not isinstance(declared, dict) or any(type(declared.get(key)) is not int or declared[key] <= 0 for key in ("members", "nonmembers", "per_selected_class_per_group"))
            or declared.get("members") != sum(counts[1].values())
            or declared.get("nonmembers") != sum(counts[0].values())):
        _fail("MIA 표본 개수 기록이 다릅니다.")
    required_classes = set(range(10)) if manifest["scenario"] == "S1" else {3}
    if set(counts[1]) != required_classes or len(set(counts[1].values())) != 1:
        _fail("MIA 표본의 시나리오별 클래스 구성이 다릅니다.")
    expected_count = 50 if manifest["scenario"] == "S1" else 200
    actual_count = next(iter(counts[1].values()))
    if declared.get("per_selected_class_per_group") != actual_count:
        _fail("MIA 클래스별 표본 수 기록이 다릅니다.")
    if manifest["run_mode"] == "research" and actual_count != expected_count:
        _fail("연구용 MIA 필수 표본 수와 다릅니다.")
    return rows


def prepare_mia_samples(config, inputs, output_dir, on_progress=None):
    """예측을 읽기 전에 고정할 MIA 명단과 해시 보고서를 배타 생성한다."""
    started = time.perf_counter()
    config = validate_step3_config(config, operation="prepare_data")
    if not isinstance(inputs, dict) or not isinstance(inputs.get("preparation_dir"), (str, Path)):
        _fail("inputs.preparation_dir가 필요합니다.")
    prepared = load_preparation(config, inputs["preparation_dir"])
    manifest = _manifest(config, prepared)
    _verify_manifest_content(manifest)
    emit_progress(on_progress, "select_mia_samples", len(manifest["samples"]), len(manifest["samples"]), "sample")
    output = prepare_output_dir(output_dir)
    ensure_new_files(output, OUTPUTS)
    write_json(output / OUTPUTS[0], manifest)
    write_csv(output / OUTPUTS[1], manifest["samples"], SAMPLE_FIELDS)
    report = {
        "schema_version": SCHEMA_VERSION, "run_mode": config["run_mode"],
        "selection_policy": POLICY, "selection_seed": manifest["selection_seed"],
        "manifest_content_hash": manifest["manifest_content_hash"],
        "manifest_file_sha256": file_sha256(output / OUTPUTS[0]),
        "samples_csv_sha256": file_sha256(output / OUTPUTS[1]),
        "preparation_sha256": manifest["preparation_sha256"], "counts": manifest["counts"],
        "selection_uses_predictions": False, "selection_time_order_provenance_verified": False,
        "class_distributions_matched": True,
        "holdout_accessed": False,
        "scope": "deterministic MIA sample selection; not a trained model or membership inference result",
    }
    write_json(output / OUTPUTS[2], report)
    return make_result([{"kind": "mia_samples" if name.endswith("mia_samples.json") else "mia_sample_ids" if name.endswith(".csv") else "mia_sampling_report", "path": name} for name in OUTPUTS],
                       time.perf_counter() - started, metadata={"run_mode": config["run_mode"], "counts": manifest["counts"], "manifest_content_hash": manifest["manifest_content_hash"]})


def load_mia_samples(config, preparation_dir, path):
    """동일 준비 자료·정책에서 다시 선정해 고정된 표본 명단을 대조한다."""
    config = validate_step3_config(config)
    manifest = _json(path)
    _verify_manifest_content(manifest)
    prepared = load_preparation(config, preparation_dir)
    expected = _manifest(config, prepared)
    if manifest != expected:
        _fail("MIA 표본 명단이 설정·준비 자료·선정 정책과 다릅니다.", code="CONFLICT")
    # JSON만 별도 전달할 수도 있다. 보고서가 함께 있으면 실제 파일 바이트와
    # CSV도 검사한다. 보고서 부재 시에도 의미 해시와 정확한 재선정은 필수다.
    path = Path(path)
    report_path = path.parent / "sampling_report.json"
    if report_path.is_file():
        report = _json(report_path)
        if (not isinstance(report, dict) or report.get("manifest_file_sha256") != file_sha256(path)
                or report.get("manifest_content_hash") != manifest["manifest_content_hash"]):
            _fail("MIA 명단 파일과 저장된 해시 보고서가 다릅니다.", code="CONFLICT")
        csv_path = path.parent / "mia_samples.csv"
        if not csv_path.is_file() or report.get("samples_csv_sha256") != file_sha256(csv_path):
            _fail("MIA CSV 명단과 저장된 해시 보고서가 다릅니다.", code="CONFLICT")
        # 해시를 다시 기록해도 CSV와 JSON이 서로 다른 명단이면 안 된다.
        # B/C가 어느 형식을 소비하든 ID·역할·라벨·행 순서가 정확히 같아야 한다.
        csv_rows = read_strict_csv(csv_path, SAMPLE_FIELDS)
        expected_rows = [{field: str(row[field]) for field in SAMPLE_FIELDS} for row in manifest["samples"]]
        if csv_rows != expected_rows:
            _fail("MIA CSV와 JSON 표본 명단의 내용·순서가 다릅니다.", code="CONFLICT")
    return manifest


def _probability(vector, field):
    if not isinstance(vector, (list, tuple)) or len(vector) != 10:
        _fail("MIA 확률은 클래스 순서의 길이10 배열이어야 합니다.", field=field)
    result = []
    for value in vector:
        if isinstance(value, bool) or not isinstance(value, Real):
            _fail("MIA 확률은 실수여야 합니다.", field=field)
        value = float(value)
        if not math.isfinite(value) or not 0 <= value <= 1:
            _fail("MIA 확률은 0~1 유한 값이어야 합니다.", field=field)
        result.append(value)
    if abs(math.fsum(result) - 1.0) > ATOL:
        _fail("MIA 확률 합은 허용 오차1e-6 이내에서1이어야 합니다.", field=field)
    return result


def _roc_auc(scored):
    """동률을 한 번에 반영한 ROC 사다리꼴 면적; 점수 부호를 변경하지 않는다."""
    members = sum(row["member"] for row in scored)
    nonmembers = len(scored) - members
    if not members or not nonmembers:
        _fail("ROC-AUC에는 Member와 Non-member가 모두 필요합니다.")
    ranked = sorted(scored, key=lambda row: (-row["score"], row["sample_id"]))
    coordinates = [{"threshold": None, "fpr": 0.0, "tpr": 0.0}]
    true_positive = false_positive = 0
    index = 0
    while index < len(ranked):
        score = ranked[index]["score"]
        while index < len(ranked) and ranked[index]["score"] == score:
            true_positive += ranked[index]["member"]
            false_positive += 1 - ranked[index]["member"]
            index += 1
        coordinates.append({"threshold": score, "fpr": false_positive / nonmembers, "tpr": true_positive / members})
    auc = math.fsum((right["fpr"] - left["fpr"]) * (left["tpr"] + right["tpr"]) / 2
                    for left, right in zip(coordinates, coordinates[1:]))
    if not math.isfinite(auc) or not 0 <= auc <= 1:
        _fail("계산된 ROC-AUC가 유한한0~1 값이 아닙니다.")
    return auc, coordinates, members, nonmembers


def calculate_mia(records, sample_manifest, *, prediction_types=("model",)):
    """검증된 고정 표본의 -CE 점수·ROC와 AUC를 계산한다.

    records는 전체 평가 코호트를 포함할 수 있으나 고정 표본의 ID는 정확히
    한 번 있어야 한다. 이 함수는 학습 출처나 최근접 이웃을 인증하지 않는다.
    """
    samples = _verify_manifest_content(sample_manifest)
    if (not isinstance(prediction_types, (list, tuple)) or not prediction_types
            or any(not isinstance(kind, str) or kind not in PREDICTION_TYPES for kind in prediction_types)
            or len(prediction_types) != len(set(prediction_types))):
        _fail("MIA prediction_types는 중복 없는 model/knn/combined 목록이어야 합니다.")
    if not isinstance(records, (list, tuple)) or not records:
        _fail("MIA 예측은 비어 있지 않은 레코드 목록이어야 합니다.")
    indexed = {}
    context = None
    for row in records:
        if not isinstance(row, dict) or not isinstance(row.get("sample_id"), str) or not row["sample_id"]:
            _fail("MIA 예측의 sample_id가 없습니다.")
        sid = row["sample_id"]
        if sid in indexed:
            _fail("MIA 예측 sample_id가 중복됐습니다.", code="CONFLICT", sample_id=sid)
        if (row.get("schema_version") != SCHEMA_VERSION or row.get("run_mode") != sample_manifest["run_mode"]
                or row.get("class_names") != sample_manifest["class_names"]
                or row.get("eval_set") not in ("forget", "retain", "validation", "public_test")
                or row.get("modality") != "image"):
            _fail("MIA 예측의 모드·클래스 순서·평가 집합이 다릅니다.")
        for field in ("experiment_id", "model_id", "checkpoint_id", "phase", "memory_bank_id", "feature_pipeline_id"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                _fail("MIA 예측 문맥의 식별자가 없습니다.", field=field)
        if type(row.get("step")) is not int or row["step"] < 0:
            _fail("MIA 예측 step은0이상 정수여야 합니다.")
        source = "test" if row["eval_set"] == "public_test" else "train"
        prefix = sample_manifest["dataset_id"] + "_v1_" + source + "_"
        if re.fullmatch(re.escape(prefix) + r"[0-9]{6}", sid) is None:
            _fail("MIA 예측의 데이터셋·버전·원본 ID가 다릅니다.")
        current = tuple(row.get(key) for key in ("experiment_id", "model_id", "checkpoint_id", "phase", "step", "memory_bank_id", "feature_pipeline_id"))
        if context is None:
            context = current
        if current != context:
            _fail("MIA 입력에 서로 다른 예측 문맥이 섞였습니다.", code="CONFLICT")
        for kind in prediction_types:
            _probability(row.get(kind + "_probs"), kind + "_probs")
        indexed[sid] = row
    result = {"metrics": [], "scores": [], "roc": []}
    for kind in prediction_types:
        scored = []
        for sample in samples:
            sid = sample["sample_id"]
            row = indexed.get(sid)
            if row is None or row["eval_set"] != sample["eval_set"]:
                _fail("MIA 고정 표본의 예측 ID·평가 소속이 누락되거나 다릅니다.", code="CONFLICT", sample_id=sid)
            probabilities = _probability(row[kind + "_probs"], kind + "_probs")
            loss = -math.log(max(probabilities[sample["label"]], LOSS_EPSILON))
            scored.append({"prediction_type": kind, **sample, "loss": loss, "score": -loss})
        auc, coordinates, n_members, n_nonmembers = _roc_auc(scored)
        result["scores"].extend(scored)
        result["roc"].extend({"prediction_type": kind, **point} for point in coordinates)
        result["metrics"].append({"prediction_type": kind, "auc": auc, "n_members": n_members, "n_nonmembers": n_nonmembers, "n_samples": n_members + n_nonmembers})
    return result
