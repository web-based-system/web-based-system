"""팀 모델 코드의 NumPy 검색 규칙을 A에서 독립적으로 다시 검사한다.

기본 A 계약의 거리/ID 정렬과 별개인 명시적 ``backend_numpy_v1`` 프로필이다.
bank 행 순서, float32 계산, 자기 제외를 보존하며 화면용 반올림은 하지 않는다.
CNN 학습이나 bank 항목의 선택/삭제를 수행하지 않는다.
"""

from contracts.step2 import ProjectError


class BackendNeighborIndex:
    """한 bank를 한 번만 배열로 변환해 여러 쿼리의 검색을 재계산한다."""

    def __init__(self, bank):
        try:
            import numpy as np
        except ImportError as error:
            raise ProjectError("DEPENDENCY_MISSING", "backend_numpy_v1 검색 검사에는 numpy가 필요합니다") from error
        self.np = np
        entries = bank.get("entries", [])
        if not entries:
            raise ProjectError("INVALID_CONFIG", "검색 bank가 비어 있습니다")
        self.ids = [row["sample_id"] for row in entries]
        self.labels = np.asarray([row["class_id"] for row in entries], dtype=np.int64)
        if len(set(self.ids)) != len(self.ids) or np.any((self.labels < 0) | (self.labels >= 10)):
            raise ProjectError("INVALID_CONFIG", "검색 bank의 ID 또는 클래스가 잘못됐습니다")
        with np.errstate(over="ignore", invalid="ignore"):
            features = np.asarray([row["feature_vector"] for row in entries], dtype=np.float32)
        if features.shape != (len(entries), 128) or not np.isfinite(features).all():
            raise ProjectError("INVALID_CONFIG", "backend 특징은 유한한 float32 128차원이어야 합니다")
        self.positions = {sid: i for i, sid in enumerate(self.ids)}
        with np.errstate(over="ignore"):
            norms = np.linalg.norm(features, axis=1, keepdims=True)
        if not np.isfinite(norms).all():
            raise ProjectError("INVALID_CONFIG", "backend float32 특징 norm이 overflow했습니다")
        self.normalized = features / np.maximum(norms, 1e-12)

    def query(self, query_vector, sample_id):
        np = self.np
        with np.errstate(over="ignore", invalid="ignore"):
            query = np.asarray(query_vector, dtype=np.float32)
        if query.shape != (128,) or not np.isfinite(query).all():
            raise ProjectError("INVALID_CONFIG", "쿼리 특징은 유한한 float32 128차원이어야 합니다")
        # 실제 backend는 k=5와 고정 분모를 사용한다. 작은 mock도 후보5개를
        # 충족해야 하며, 부족한 bank의 투표를 임의로 다른 규칙으로 바꾸지 않는다.
        if len(self.ids) - (sample_id in self.positions) < 5:
            raise ProjectError("INVALID_CONFIG", "backend 검색에는 자기 제외 후 후보가 5개 이상 필요합니다")
        with np.errstate(over="ignore"):
            norm = float(np.linalg.norm(query))
        if not np.isfinite(norm):
            raise ProjectError("INVALID_CONFIG", "backend float32 쿼리 norm이 overflow했습니다")
        query = query / max(norm, 1e-12)
        distances = 1.0 - self.normalized @ query
        if sample_id in self.positions:
            distances[self.positions[sample_id]] = np.inf
        order = np.argsort(distances, kind="stable")[:5]
        probs = np.bincount(self.labels[order], minlength=10) / 5
        return ([self.ids[i] for i in order], [float(distances[i]) for i in order], probs.tolist())


def backend_neighbors(bank, query_vector, sample_id):
    """편의 함수. 여러 행을 처리할 때는 BackendNeighborIndex를 재사용한다."""
    return BackendNeighborIndex(bank).query(query_vector, sample_id)
