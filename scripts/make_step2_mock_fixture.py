"""모델을 실행하지 않는 소규모 계약 예제. 모든 파일은 run_mode=mock이다.

12개 합성 메모리·2개 합성 예측·작은 tensor checkpoint를 만든다. CNN 학습,
실제 특징 추출, 정식 연구 메모리라는 의미가 없으며 Step 2 완료 증거가 아니다.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from contracts.step2 import ensure_new_files, file_sha256, prepare_output_dir, write_csv, write_json


def create_fixture(output_dir):
    import torch
    output = prepare_output_dir(output_dir)
    names = ["config.json", "before_bank.json", "after_bank.json", "before_predictions.jsonl", "after_predictions.jsonl", "before_checkpoint.pt", "after_checkpoint.pt", "query_features.json", "preparation/memory_selection.csv", "preparation/evaluation_labels.csv", "preparation/eval_sets.json", "preparation/data_preparation.json"]
    ensure_new_files(output, names)
    def vector(label):
        return [1.0 if i == label else 0.0 for i in range(128)]
    entries = [{"sample_id": f"svhn_v1_train_{i * 1000:06d}", "class_id": i, "role": "base", "feature_vector": vector(i)} for i in range(10)]
    entries += [{"sample_id": f"svhn_v1_train_{60000 + i:06d}", "class_id": 3, "role": "episode", "feature_vector": vector(3)} for i in range(2)]
    names_classes = [str(i) for i in range(10)]
    before = {"schema_version": "1.1", "run_mode": "mock", "bank_id": "bank_demo_full", "feature_pipeline_id": "feat_demo_frozen", "class_names": names_classes, "entries": entries}
    after = {**before, "bank_id": "bank_demo_retained", "entries": [entry for entry in entries if entry["role"] == "base"]}
    queries = [("svhn_v1_train_070010", 0), ("svhn_v1_train_070011", 3)]
    features = {sample_id: vector(label) for sample_id, label in queries}
    def predictions(bank):
        result = []
        for sample_id, label in queries:
            # 손으로 대조할 수 있는 one-hot 예제: 같은 클래스 거리 0, 다른 클래스 거리 1.
            ordered = sorted((0.0 if entry["class_id"] == label else 1.0, entry["sample_id"], entry["class_id"]) for entry in bank["entries"] if entry["sample_id"] != sample_id)[:5]
            votes = Counter(item[2] for item in ordered)
            knn = [votes[c] / 5 for c in range(10)]
            model = [0.7 if c == label else 0.3 / 9 for c in range(10)]
            result.append({"schema_version": "1.1", "run_mode": "mock", "experiment_id": "exp_demo_step2", "model_id": "model_demo_step2", "checkpoint_id": "ckpt_demo_before" if bank is before else "ckpt_demo_after", "phase": "base", "step": 0, "sample_id": sample_id, "eval_set": "validation", "modality": "image", "class_names": names_classes, "memory_bank_id": bank["bank_id"], "feature_pipeline_id": bank["feature_pipeline_id"], "model_probs": model, "knn_probs": knn, "combined_probs": [0.8 * a + 0.2 * b for a, b in zip(model, knn)], "neighbor_ids": [item[1] for item in ordered], "neighbor_distances": [item[0] for item in ordered]})
        return result
    config = {"schema_version": "1.1", "run_mode": "mock", "dataset_id": "svhn", "dataset_version": "v1", "seed": 21, "scenario": "S1", "experiment_id": "exp_demo_step2", "memory_base_per_class": 1, "memory_episode_count": 2, "eval_sets": ["validation"]}
    write_json(output / "config.json", config)
    write_json(output / "before_bank.json", before)
    write_json(output / "after_bank.json", after)
    write_json(output / "query_features.json", {"feature_pipeline_id": before["feature_pipeline_id"], "features": features})
    import json
    for name, bank in (("before_predictions.jsonl", before), ("after_predictions.jsonl", after)):
        with (output / name).open("x", encoding="utf-8", newline="\n") as stream:
            for record in predictions(bank):
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    state = {"linear.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3), "num_batches_tracked": torch.tensor(2, dtype=torch.int64)}
    torch.save({"state_dict": state, "description": "mock before"}, output / "before_checkpoint.pt")
    torch.save({"model_state_dict": state, "description": "mock after; metadata differs but tensors unchanged"}, output / "after_checkpoint.pt")
    prepared = output / "preparation"
    write_csv(prepared / "memory_selection.csv", [{key: entry[key] for key in ("sample_id", "class_id", "role")} for entry in entries], ["sample_id", "class_id", "role"])
    write_csv(prepared / "evaluation_labels.csv", [{"eval_set": "validation", "sample_id": sample_id, "label": label} for sample_id, label in queries], ["eval_set", "sample_id", "label"])
    write_json(prepared / "eval_sets.json", {"validation": [item[0] for item in queries]})
    metadata = {**config, "class_names": names_classes, "split_id": "split_demo_only", "deletion_request_id": "del_demo_only", "fixture": True,
                "output_hashes": {name: file_sha256(prepared / name) for name in ("memory_selection.csv", "evaluation_labels.csv", "eval_sets.json")}}
    write_json(prepared / "data_preparation.json", metadata)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    print(create_fixture(args.output_dir))
