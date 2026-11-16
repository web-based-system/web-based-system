
import csv
import sys
from pathlib import Path
from collections import Counter

# 프로젝트 경로 설정
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from history import DEFAULT_CONFIG, make_batches, plan

TRAIN_PATH = ROOT / "data" / "labeled" / "train_labels.csv"
REQUEST_PATH = ROOT / "data" / "forget_requests.csv"


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(name, condition):
    result = "PASS" if condition else "FAIL"
    print(f"[{result}] {name}")
    if not condition:
        raise AssertionError(name)


def verify(dataset, scenario, train_rows, request_rows):
    print(f"\n===== {dataset} / {scenario} =====")

    # 1. 해당 데이터셋의 Train ID 추출
    train_ids = [
        row["sample_id"]
        for row in train_rows
        if row["dataset"] == dataset
    ]

    # 2. 해당 데이터셋·시나리오의 Episode ID 추출
    episode_ids = [
        row["sample_id"]
        for row in request_rows
        if row["dataset"] == dataset
        and row["scenario"] == scenario
    ]

    # 3. Base = Train - Episode
    episode_set = set(episode_ids)
    base_ids = [
        sample_id
        for sample_id in train_ids
        if sample_id not in episode_set
    ]

    check("Train 10,000장", len(train_ids) == 10000)
    check("Train ID 중복 없음", len(set(train_ids)) == 10000)
    check("Episode 500장", len(episode_ids) == 500)
    check("Episode ID 중복 없음", len(episode_set) == 500)
    check("Episode가 Train에 포함", episode_set <= set(train_ids))
    check("Base 9,500장", len(base_ids) == 9500)
    check("Base/Episode 분리", not (set(base_ids) & episode_set))

    # 4. 실제 ID로 배치 생성
    config = DEFAULT_CONFIG.copy()
    batches = make_batches(base_ids, episode_ids, 42, config)

    expected = {
        "B_core": 160,
        "B_fill": 40,
        "E": 40,
        "retain": 50,
    }

    for name, count in expected.items():
        check(f"{name} 배치 수", len(batches[name]) == count)
        check(
            f"{name} 배치 크기",
            batches[name].shape[1] == 50
        )

    # 5. 학습 조건별 검증
    for condition in ("early", "late", "r_early", "r_late"):
        steps = plan(condition, batches)
        check(f"{condition}: 200 Step", len(steps) == 200)

        counts = Counter(
            str(sample_id)
            for _, ids in steps
            for sample_id in ids
            if str(sample_id) in episode_set
        )

        if condition in ("early", "late"):
            check(
                f"{condition}: Episode 각각 4회",
                len(counts) == 500
                and all(v == 4 for v in counts.values())
            )
        else:
            check(
                f"{condition}: Episode 사용 0회",
                len(counts) == 0
            )

    print(f"[완료] {dataset} / {scenario}")


def main():
    train_rows = read_csv(TRAIN_PATH)
    request_rows = read_csv(REQUEST_PATH)

    for dataset in ("cifar10", "svhn"):
        for scenario in ("S1", "S2"):
            verify(dataset, scenario, train_rows, request_rows)

    print("\n모든 실제 데이터 검증 통과!")


if __name__ == "__main__":
    main()
