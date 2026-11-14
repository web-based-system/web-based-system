"""Step 2 canonical ID를 공식 원본의 CPU 이미지 배치로 해석한다.

torch/torchvision은 실제 배치를 읽을 때만 import한다. 웹·DB 의존성이 없으며
다운로드하지 않는다. Holdout 경로는 정답 없는 별도 메서드로 제한한다.
"""

import json
from pathlib import Path

from contracts.step2 import CLASS_NAMES, ProjectError, file_sha256, validate_config
from .step2_data import SAMPLE_MAP_FIELDS, canonical_sample_id, read_strict_csv


class ImageBatchLoader:
    """prepare_data의 출력과 원본을 연결하는 재사용 가능한 이미지 로더.

    Parameters
    ----------
    preparation_dir: prepare_data가 생성한 여섯 파일의 작업 폴더.
    raw_dir: 이미 내려받은 CIFAR-10/SVHN 원본 폴더. 자동 다운로드하지 않는다.
    dataset_factory: 선택적 테스트 주입 함수 ``(dataset_id, source_split, raw_dir)``.
        반환 Dataset은 len()과 ``dataset[index] -> (RGB uint8 PIL/array, label)``을
        지원해야 한다. 연구 실행은 기본 공식 torchvision 로더를 사용한다.

    load()는 canonical/source ID를 명시적 매핑으로 해석해 canonical ID,
    float32 NCHW 입력, int64 라벨을 반환한다. load_holdout()은 labels 키가 없다.
    """

    def __init__(self, preparation_dir, raw_dir, dataset_factory=None):
        self.preparation_dir = Path(preparation_dir).resolve()
        self.raw_dir = Path(raw_dir).resolve()
        self._factory = dataset_factory
        self._datasets = {}
        self.metadata = self._read_json("data_preparation.json")
        validate_config(self.metadata, operation="prepare_data")
        self.dataset_id = self.metadata["dataset_id"]
        self.dataset_version = self.metadata["dataset_version"]
        if self.metadata.get("class_names") != list(CLASS_NAMES[self.dataset_id]):
            raise ProjectError("INVALID_CONFIG", "준비 자료의 클래스 순서가 다릅니다.")
        hashes = self.metadata.get("output_hashes", {})
        for name in ("sample_id_map.csv", "evaluation_labels.csv", "eval_sets.json"):
            path = self.preparation_dir / name
            if not path.is_file():
                raise ProjectError("NOT_FOUND", "준비 자료가 없습니다.", {"file": name})
            if hashes.get(name) != file_sha256(path):
                raise ProjectError("CONFLICT", "준비 자료가 기록 후 변경됐습니다.", {"file": name})
        self.samples = {}
        self.source_to_canonical = {}
        for row in read_strict_csv(self.preparation_dir / "sample_id_map.csv", SAMPLE_MAP_FIELDS):
            try:
                index = int(row["source_index"])
            except ValueError as error:
                raise ProjectError("INVALID_CONFIG", "원본 인덱스가 정수가 아닙니다.") from error
            source_split, split = row["source_split"], row["split"]
            if row["dataset_id"] != self.dataset_id or row["dataset_version"] != self.dataset_version or index < 0:
                raise ProjectError("INVALID_CONFIG", "ID 매핑의 데이터셋·버전·인덱스가 다릅니다.")
            if split not in ("train", "validation", "public_test", "holdout") or source_split != ("train" if split in ("train", "validation") else "test"):
                raise ProjectError("INVALID_CONFIG", "ID 매핑의 분할 출처가 다릅니다.")
            expected = canonical_sample_id(self.dataset_id, self.dataset_version, source_split, index)
            source_id = (f"{self.dataset_id}-{source_split}-{index:05d}"
                         if self.metadata.get("source_profile", "pipeline_v1") == "lsy_step1"
                         else f"{self.dataset_id}_{source_split}_{index:06d}")
            if row["sample_id"] != expected or row["source_sample_id"] != source_id:
                raise ProjectError("INVALID_CONFIG", "canonical/source ID와 원본 인덱스가 다릅니다.")
            if expected in self.samples or source_id in self.source_to_canonical:
                raise ProjectError("INVALID_CONFIG", "ID 매핑에 중복이 있습니다.")
            self.samples[expected] = {**row, "source_index": index}
            self.source_to_canonical[source_id] = expected
        self.eval_sets = self._read_json("eval_sets.json")
        self._validate_eval_sets()
        self.labels = {}
        for row in read_strict_csv(self.preparation_dir / "evaluation_labels.csv", ["eval_set", "sample_id", "label"]):
            sample_id, eval_set = row["sample_id"], row["eval_set"]
            if eval_set == "holdout" or eval_set not in ("forget", "retain", "validation", "public_test"):
                raise ProjectError("INVALID_CONFIG", "일반 로더에 Holdout/알 수 없는 평가 정답을 전달할 수 없습니다.")
            if sample_id not in self._eval_ids[eval_set] or sample_id in self.labels:
                raise ProjectError("INVALID_CONFIG", "평가 정답 ID의 소속·중복이 잘못됐습니다.", {"sample_id": sample_id})
            try:
                label = int(row["label"])
            except ValueError as error:
                raise ProjectError("INVALID_CONFIG", "라벨이 정수가 아닙니다.") from error
            if str(label) != row["label"] or label not in range(10):
                raise ProjectError("INVALID_CONFIG", "정답 라벨은 0~9 정수여야 합니다.")
            self.labels[sample_id] = label
        expected_labels = set().union(*(set(self.eval_sets[name]) for name in ("forget", "retain", "validation", "public_test")))
        if set(self.labels) != expected_labels:
            raise ProjectError("INVALID_CONFIG", "평가 정답 ID가 준비된 비-Holdout 집합과 다릅니다.")

    def _read_json(self, name):
        try:
            with (self.preparation_dir / name).open(encoding="utf-8") as stream:
                result = json.load(stream)
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ProjectError("INVALID_CONFIG", "준비 JSON을 읽을 수 없습니다.", {"file": name, "reason": str(error)}) from error
        if not isinstance(result, dict):
            raise ProjectError("INVALID_CONFIG", "준비 JSON은 객체여야 합니다.", {"file": name})
        return result

    def _validate_eval_sets(self):
        expected = {"forget", "retain", "validation", "public_test", "holdout"}
        if set(self.eval_sets) != expected:
            raise ProjectError("INVALID_CONFIG", "평가 집합 키가 다릅니다.")
        seen = set()
        for name, ids in self.eval_sets.items():
            if not isinstance(ids, list) or any(not isinstance(sid, str) for sid in ids):
                raise ProjectError("INVALID_CONFIG", "평가 ID는 문자열 목록이어야 합니다.")
            if len(ids) != len(set(ids)) or seen & set(ids):
                raise ProjectError("INVALID_CONFIG", "평가 집합 안/사이에 중복 ID가 있습니다.")
            seen.update(ids)
            expected_split = "train" if name in ("forget", "retain") else name
            if any(sid not in self.samples or self.samples[sid]["split"] != expected_split for sid in ids):
                raise ProjectError("INVALID_CONFIG", "평가 ID의 분할이 매핑과 다릅니다.", {"eval_set": name})
        if seen != set(self.samples):
            raise ProjectError("INVALID_CONFIG", "평가 집합이 전체 ID 매핑을 덮지 않습니다.")
        self._eval_ids = {name: set(ids) for name, ids in self.eval_sets.items()}

    def resolve_sample_id(self, sample_id):
        """저장된 양방향 매핑으로 canonical ID를 반환한다. 추측해 ID를 고치지 않는다."""
        if not isinstance(sample_id, str):
            raise ProjectError("INVALID_CONFIG", "sample_id는 문자열이어야 합니다.")
        canonical = sample_id if sample_id in self.samples else self.source_to_canonical.get(sample_id)
        if canonical is None:
            raise ProjectError("NOT_FOUND", "준비 자료에 없는 sample_id입니다.", {"sample_id": sample_id})
        return canonical

    def _dataset(self, source_split):
        if source_split not in self._datasets:
            try:
                if self._factory is not None:
                    dataset = self._factory(self.dataset_id, source_split, self.raw_dir)
                else:
                    from torchvision.datasets import CIFAR10, SVHN
                    dataset = CIFAR10(root=str(self.raw_dir), train=source_split == "train", download=False) if self.dataset_id == "cifar10" else SVHN(root=str(self.raw_dir), split=source_split, download=False)
            except ImportError as error:
                raise ProjectError("RUN_FAILED", "이미지 배치에는 torch/torchvision이 필요합니다.", {"reason": str(error)}) from error
            except (RuntimeError, OSError) as error:
                raise ProjectError("NOT_FOUND", "공식 원본을 읽을 수 없습니다. 자동 다운로드하지 않습니다.", {"raw_dir": str(self.raw_dir), "reason": str(error)}) from error
            self._datasets[source_split] = dataset
        return self._datasets[source_split]

    @staticmethod
    def _torch():
        try:
            import torch
            return torch
        except ImportError as error:
            raise ProjectError("RUN_FAILED", "이미지 배치를 읽으려면 torch가 필요합니다.") from error

    @staticmethod
    def _normalize(image, torch):
        try:
            import numpy as np
        except ImportError as error:
            raise ProjectError("RUN_FAILED", "이미지 정규화에는 numpy가 필요합니다.") from error
        array = np.array(image, copy=True)
        # uint8 RGB만 받으므로 이미 정규화된 float 입력의 이중 정규화를 차단한다.
        if array.shape != (32, 32, 3) or array.dtype != np.uint8:
            raise ProjectError("INVALID_CONFIG", "원본 이미지는 uint8 RGB 32x32여야 합니다.")
        tensor = torch.from_numpy(array).permute(2, 0, 1).to(dtype=torch.float32).div(255.0)
        return tensor.sub(0.5).div(0.5)

    def _batch(self, canonical_ids, with_labels):
        torch = self._torch()
        tensors, labels = [], []
        for sample_id in canonical_ids:
            meta = self.samples[sample_id]
            dataset = self._dataset(meta["source_split"])
            index = meta["source_index"]
            if index >= len(dataset):
                raise ProjectError("NOT_FOUND", "원본 인덱스가 Dataset 범위를 벗어납니다.", {"sample_id": sample_id})
            image, original_label = dataset[index]
            if with_labels and int(original_label) != self.labels[sample_id]:
                raise ProjectError("CONFLICT", "준비 정답과 공식 원본 라벨이 다릅니다.", {"sample_id": sample_id})
            tensors.append(self._normalize(image, torch))
            if with_labels:
                labels.append(self.labels[sample_id])
        result = {"sample_ids": list(canonical_ids), "inputs": torch.stack(tensors) if tensors else torch.empty((0, 3, 32, 32), dtype=torch.float32)}
        if with_labels:
            result["labels"] = torch.tensor(labels, dtype=torch.int64)
        return result

    def load(self, sample_ids):
        """비-Holdout 배치: {sample_ids, inputs(float32 NCHW), labels(int64)}."""
        if not hasattr(sample_ids, "__iter__") or isinstance(sample_ids, (str, bytes)):
            raise ProjectError("INVALID_CONFIG", "sample_ids에는 문자열이 아닌 ID 목록을 전달하세요.")
        canonical = [self.resolve_sample_id(sid) for sid in sample_ids]
        if any(self.samples[sid]["split"] == "holdout" for sid in canonical):
            raise ProjectError("CONFLICT", "Holdout은 정답 없는 load_holdout으로 읽으세요.")
        return self._batch(canonical, with_labels=True)

    def load_holdout(self, sample_ids=None):
        """Holdout 입력 전용: labels 키와 정답 파일 접근이 전혀 없다."""
        if sample_ids is not None and (not hasattr(sample_ids, "__iter__") or isinstance(sample_ids, (str, bytes))):
            raise ProjectError("INVALID_CONFIG", "sample_ids에는 ID 목록을 전달하세요.")
        canonical = list(self.eval_sets["holdout"]) if sample_ids is None else [self.resolve_sample_id(sid) for sid in sample_ids]
        if any(self.samples[sid]["split"] != "holdout" for sid in canonical):
            raise ProjectError("CONFLICT", "load_holdout에는 Holdout ID만 전달하세요.")
        return self._batch(canonical, with_labels=False)
