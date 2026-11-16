
import csv
import sys
from pathlib import Path
from collections import Counter

# 프로젝트 경로
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from history import (
    DEFAULT_CONFIG,
    make_batches,
    exposure_rows,
    episode_exposure,
)

TRAIN_PATH = ROOT / "data" / "labeled" / "train_labels.csv"
REQUEST_PATH = ROOT / "data" / "forget_requests.csv"

OUTPUT_DIR = ROOT / "data" / "history_logs"


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def generate(dataset, scenario, train_rows, request_rows):
    print(f"\n===== {dataset} / {scenario} =====")

    # 1. 실제 Train / Episode ID 준비
    train_ids = [
        row["sample_id"]
        for row in train_rows
        if row["dataset"] == dataset
    ]

    episode_ids = [
        row["sample_id"]
        for row in request_rows
        if row["dataset"] == dataset
        and row["scenario"] == scenario
    ]

    episode_set = set(episode_ids)
    base_ids = [
        sample_id for sample_id in train_ids
        if sample_id not in episode_set
    ]

    # 2. 이전 검증과 동일한 설정으로 배치 생성
    batches = make_batches(
        base_ids,
        episode_ids,
        seed=21,
        config=DEFAULT_CONFIG.copy(),
    )

    # 3. 출력 디렉터리 생성
    output_dir = OUTPUT_DIR / dataset / scenario
    output_dir.mkdir(parents=True, exist_ok=True)

    # 4. 네 가지 학습 조건의 노출 로그 생성
    log_path = output_dir / "exposure_log.csv"

    conditions = ("early", "late", "r_early", "r_late")
    all_rows = []

    for condition in conditions:
        rows = exposure_rows(condition, batches)
        all_rows.extend(rows)

    # 5. CSV 파일 저장
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "condition", "step", "batch_set",
                "position", "sample_id"
            ],
        )
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"로그 저장: {log_path}")

    # 6. 로그 검증
    assert len(all_rows) == 4 * 200 * 50

    for condition in conditions:
        rows = [
            row for row in all_rows
            if row["condition"] == condition
        ]

        assert len(rows) == 10000
        assert set(row["step"] for row in rows) == set(range(1, 201))

        counts = Counter(
            row["sample_id"]
            for row in rows
            if row["sample_id"] in episode_set
        )

        expected_count = 4 if condition in ("early", "late") else 0

        if expected_count == 4:
            assert len(counts) == 500
            assert all(count == 4 for count in counts.values())
        else:
            assert len(counts) == 0

        print(f"[PASS] {condition}: 로그 {len(rows)}행")

    # 7. Episode 이미지별 노출 정보 검증
    for condition in ("early", "late"):
        exposure = episode_exposure(
            condition, batches, episode_ids
        )

        assert len(exposure) == 500
        assert all(info["count"] == 4 for info in exposure.values())

        if condition == "early":
            assert all(
                1 <= info["first_step"] <= info["last_step"] <= 40
                for info in exposure.values()
            )
        else:
            assert all(
                161 <= info["first_step"] <= info["last_step"] <= 200
                for info in exposure.values()
            )

        print(f"[PASS] {condition}: Episode 노출 정보")

    print(f"[완료] {dataset} / {scenario}")


def main():
    train_rows = read_csv(TRAIN_PATH)
    request_rows = read_csv(REQUEST_PATH)

    for dataset in ("cifar10", "svhn"):
        for scenario in ("S1", "S2"):
            generate(dataset, scenario, train_rows, request_rows)

    print("\n모든 노출 로그 생성 및 검증 완료!")


if __name__ == "__main__":
    main()
