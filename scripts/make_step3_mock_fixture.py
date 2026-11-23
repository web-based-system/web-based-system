"""모델 학습 없이 Step3 일정·MIA·비교 CLI를 실행할 작은 mock 자료를 만든다."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts.step2 import CLASS_NAMES, ProjectError, file_sha256, write_csv, write_json
from data_pipeline.step2_data import SAMPLE_MAP_FIELDS


def make_fixture(output_dir):
    root = Path(output_dir).resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ProjectError("CONFLICT", "mock 출력은 비어 있는 새 폴더여야 합니다.")
    root.mkdir(parents=True, exist_ok=True)
    prepared = root / "preparation"
    names = CLASS_NAMES["cifar10"]
    def sid(source, index):
        return f"cifar10_v1_{source}_{index:06d}"
    sets = {
        "retain": [sid("train", i) for i in range(100)],
        "forget": [sid("train", i) for i in range(100, 110)],
        "validation": [sid("train", i) for i in range(110, 120)],
        "public_test": [sid("test", i) for i in range(20)],
        "holdout": [sid("test", i) for i in range(20, 30)],
    }
    sample_map, labels, selection, deletion = [], [], [], []
    for group, ids in sets.items():
        for sample_id in ids:
            _, _, source, number = sample_id.split("_")
            index, label = int(number), int(number) % 10
            sample_map.append({"sample_id": sample_id, "source_sample_id": f"cifar10_{source}_{index:06d}",
                               "dataset_id": "cifar10", "dataset_version": "v1", "source_split": source,
                               "source_index": index, "split": "train" if group in ("forget", "retain") else group})
            if group != "holdout":
                labels.append({"eval_set": group, "sample_id": sample_id, "label": label})
            if group in ("forget", "retain"):
                role = "episode" if group == "forget" else "base"
                deletion.append({"sample_id": sample_id, "role": role})
                if role == "episode" or index < 10:
                    selection.append({"sample_id": sample_id, "class_id": label, "role": role})
    write_csv(prepared / "sample_id_map.csv", sample_map, SAMPLE_MAP_FIELDS)
    write_csv(prepared / "evaluation_labels.csv", labels, ["eval_set", "sample_id", "label"])
    write_csv(prepared / "memory_selection.csv", selection, ["sample_id", "class_id", "role"])
    write_csv(prepared / "deletion_manifest.csv", deletion, ["sample_id", "role"])
    write_json(prepared / "eval_sets.json", sets)
    base_config = {"schema_version": "1.1", "run_mode": "mock", "dataset_id": "cifar10", "dataset_version": "v1",
                   "seed": 21, "scenario": "S1", "source_profile": "pipeline_v1", "memory_selection_policy": "a_python_v1"}
    write_json(prepared / "data_preparation.json", {
        **base_config, "class_names": names, "operation": "prepare_data", "split_id": "split_mock_step3",
        "deletion_request_id": "del_mock_step3", "fixture": True,
        "fixture_scope": "synthetic IDs and labels only; no official data or trained model",
        "output_hashes": {name: file_sha256(prepared / name) for name in
                          ("sample_id_map.csv", "evaluation_labels.csv", "memory_selection.csv", "deletion_manifest.csv", "eval_sets.json")},
    })
    def context(tag, phase, step, bank):
        return {"experiment_id": "exp_mock_" + tag, "model_id": "model_mock_" + tag,
                "checkpoint_id": "ckpt_mock_" + tag, "phase": phase, "step": step,
                "memory_bank_id": bank, "feature_pipeline_id": "feat_mock_fixed"}
    contexts = {
        "before": context("original", "original", 200, "bank_mock_full"),
        "after": context("m2", "fine_tuning", 50, "bank_mock_retained"),
        "reference": context("reference_ft", "fine_tuning", 50, "bank_mock_retained"),
        "reference_original": context("reference_original", "original", 200, "bank_mock_retained"),
    }
    config = {
        **base_config, "history": "early", "reference_history": "early", "method": "M2", "model_variant": "B1",
        "experiment_id": contexts["after"]["experiment_id"], "comparison_group_id": "cmp_mock_step3",
        "original_model_id": contexts["before"]["model_id"], "model_id": contexts["after"]["model_id"],
        "reference_model_id": contexts["reference"]["model_id"],
        "before_context": contexts["before"], "after_context": contexts["after"], "reference_context": contexts["reference"],
        "extra_reference_contexts": {"paired_original": contexts["reference_original"]},
        "evaluation": {"reference_policy": "paired_finetuned", "extra_reference_policies": ["paired_original"],
                       "prediction_types": ["model", "knn", "combined"], "mia_prediction_types": ["model"]},
        "schedule_sizes": {"batch_size": 5, "core_batches": 16, "fill_batches": 8, "episode_repeats": 4, "finetune_batches": 5},
        "mia_samples_per_class": 1, "eval_sets": ["forget", "retain", "validation", "public_test"],
    }
    write_json(root / "config.json", config)
    for stage, stage_context in contexts.items():
        with (root / (stage + "_predictions.jsonl")).open("x", encoding="utf-8", newline="\n") as stream:
            for row in labels:
                group, label = row["eval_set"], row["label"]
                # 시뮬레이션 확률이다. 실제 특징/이웃이나 학습 결과로 표시하지 않는다.
                truth_probability = ({"forget": 0.9, "public_test": 0.5}.get(group, 0.8) if stage == "before"
                                     else {"after": 0.65, "reference": 0.6, "reference_original": 0.7}[stage])
                model = [(1.0 - truth_probability) / 9] * 10
                model[label] = truth_probability
                knn = [0.1] * 10
                stream.write(json.dumps({
                    "schema_version": "1.1", "run_mode": "mock", **stage_context,
                    "sample_id": row["sample_id"], "eval_set": group, "modality": "image", "class_names": names,
                    "model_probs": model, "knn_probs": knn,
                    "combined_probs": [0.8 * a + 0.2 * b for a, b in zip(model, knn)],
                }, ensure_ascii=False, allow_nan=False) + "\n")
    write_json(root / "MOCK_ONLY.json", {
        "run_mode": "mock", "training_performed": False, "exposure_log_generated": False,
        "purpose": "Step3 interfaces and arithmetic; not research evidence",
        "extra_reference_predictions": {"paired_original": "reference_original_predictions.jsonl"},
    })
    return {"root": str(root), "config": str(root / "config.json"), "preparation_dir": str(prepared)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(make_fixture(args.output_dir), ensure_ascii=False))
        return 0
    except ProjectError as exc:
        print(json.dumps({"error": exc.to_dict()}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
