
import csv
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from history import (
    DEFAULT_CONFIG,
    make_batches,
    plan,
    exposure_rows,
)

TRAIN_PATH = ROOT / "data" / "labeled" / "train_labels.csv"
REQUEST_PATH = ROOT / "data" / "forget_requests.csv"
LOG_DIR = ROOT / "data" / "history_logs"

SEED = 21
CONDITIONS = ("early", "late", "r_early", "r_late")
FIELDS = ("condition", "step", "batch_set", "position", "sample_id")


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(name, result):
    print(f"[{'PASS' if result else 'FAIL'}] {name}")
    assert result, f"검증 실패: {name}"


def normalize(rows):
    """CSV 문자열과 파이썬 정수를 같은 형식으로 변환"""
    return [
        tuple(str(row[field]) for field in FIELDS)
        for row in rows
    ]


def digest(rows):
    """로그 내용을 비교하기 위한 SHA-256 해시"""
    content = "\n".join(
        "\x1f".join(row) for row in normalize(rows)
    )
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def verify(dataset, scenario, train_rows, request_rows):
    print(f"\n===== {dataset} / {scenario} =====")

    train_ids = [
        row["sample_id"] for row in train_rows
        if row["dataset"] == dataset
    ]

    episode_ids = [
        row["sample_id"] for row in request_rows
        if row["dataset"] == dataset
        and row["scenario"] == scenario
    ]

    episode_set = set(episode_ids)
    base_ids = [
        sample_id for sample_id in train_ids
        if sample_id not in episode_set
    ]

    # 1. 동일한 설정으로 두 번 배치 생성
    config = DEFAULT_CONFIG.copy()

    batches1 = make_batches(
        base_ids, episode_ids, SEED, config
    )
    batches2 = make_batches(
        base_ids, episode_ids, SEED, config
    )

    # 2. 같은 시드에서 생성된 로그 비교
    rows1 = []
    rows2 = []

    for condition in CONDITIONS:
        rows1.extend(exposure_rows(condition, batches1))
        rows2.extend(exposure_rows(condition, batches2))

    check(
        "동일 시드 로그 재현성",
        normalize(rows1) == normalize(rows2)
    )

    # 3. 저장된 CSV와 재생성한 로그 비교
    log_path = (
        LOG_DIR / dataset / scenario / "exposure_log.csv"
    )
    saved_rows = read_csv(log_path)

    check(
        "저장된 CSV와 학습 계획 일치",
        normalize(saved_rows) == normalize(rows1)
    )

    # 4. Early/Late의 공통 배치 내용 비교
    early = plan("early", batches1)
    late = plan("late", batches1)

    for batch_name in ("B_core", "E"):
        early_batches = [
            tuple(str(s) for s in ids)
            for name, ids in early
            if name == batch_name
        ]
        late_batches = [
            tuple(str(s) for s in ids)
            for name, ids in late
            if name == batch_name
        ]

        check(
            f"Early/Late {batch_name} 배치 일치",
            early_batches == late_batches
        )

    # 5. 검증 결과 해시 출력
    print(f"SHA-256: {digest(saved_rows)}")
    print(f"[완료] {dataset} / {scenario}")


def main():
    train_rows = read_csv(TRAIN_PATH)
    request_rows = read_csv(REQUEST_PATH)

    for dataset in ("cifar10", "svhn"):
        for scenario in ("S1", "S2"):
            verify(dataset, scenario, train_rows, request_rows)

    print("\n모든 노출 로그 재현성 검증 통과!")


if __name__ == "__main__":
    main()
