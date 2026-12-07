# Train/Manifest/forget_requests.csv를 읽고 요청 4개를 다시 선택해 대조한다.
# validate_labels와 함께 실행해야 원본 라벨 진위와 Holdout까지 검증된다.
# select_episode를 재사용하므로 동일 생성기의 회귀 검증이며 다른 알고리즘의 독립 구현은 아니다.
import csv
from collections import Counter, defaultdict
from pathlib import Path

from create_episode import select_episode


# 기존 코드와 같은 데이터 경로를 사용한다.
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"


def read_csv(path, expected_fields):
    """파일 존재 여부와 열 구성을 검사하고 CSV를 읽는다."""

    # 헤더 순서를 포함해 엄격히 검사한다. 데이터 값은 문자열로 반환하고 호출부가 int로 해석한다.
    if not path.exists():
        raise FileNotFoundError(f"파일이 없습니다: {path}")

    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames != expected_fields:
            raise ValueError(
                f"{path.name}: 열 구성이 잘못됐습니다.\n"
                f"필요한 열: {expected_fields}\n"
                f"실제 열: {reader.fieldnames}"
            )

        rows = list(reader)

    # 빈 값이나 열 개수가 맞지 않는 행을 검사한다.
    for line_number, row in enumerate(rows, start=2):
        if None in row or any(
            value is None or value.strip() == ""
            for value in row.values()
        ):
            raise ValueError(
                f"{path.name}: {line_number}행에 잘못된 값이 있습니다."
            )

    return rows


def main():
    # 읽기 전용이다. 요청 그룹/개수/원본 연결을 검사한 뒤 동일 seed의 선택 집합과 비교한다.
    # 요청 CSV 행 순서는 검사하지 않지만 파일 바이트 비교 단계에서는 순서 차이도 실패한다.
    # 실제 저장된 Train, 분할 명단, 삭제 요청을 읽는다.
    train_rows = read_csv(
        DATA_DIR / "labeled" / "train_labels.csv",
        [
            "sample_id",
            "dataset",
            "source_split",
            "source_index",
            "label",
        ],
    )

    manifest_rows = read_csv(
        DATA_DIR / "manifests" / "split_manifest.csv",
        [
            "sample_id",
            "dataset",
            "source_split",
            "source_index",
            "split",
            "seed",
        ],
    )

    request_rows = read_csv(
        DATA_DIR / "forget_requests.csv",
        [
            "request_id",
            "dataset",
            "seed",
            "scenario",
            "sample_id",
        ],
    )

    # 분할에 사용한 시드는 하나이며 21 또는 42여야 한다.
    seeds = {int(row["seed"]) for row in manifest_rows}

    if len(seeds) != 1 or not seeds.issubset({21, 42}):
        raise ValueError("Manifest의 시드가 잘못됐습니다.")

    seed = seeds.pop()

    # Train과 Manifest의 ID 중복 여부를 검사한다.
    train_by_id = {
        row["sample_id"]: row
        for row in train_rows
    }
    manifest_ids = [
        row["sample_id"]
        for row in manifest_rows
    ]

    if len(train_by_id) != len(train_rows):
        raise ValueError("Train 정답 파일에 중복 ID가 있습니다.")

    if len(manifest_ids) != len(set(manifest_ids)):
        raise ValueError("Manifest에 중복 ID가 있습니다.")

    manifest_train = {
        row["sample_id"]: row
        for row in manifest_rows
        if row["split"] == "train"
    }

    if set(train_by_id) != set(manifest_train):
        raise ValueError("Train과 Manifest의 ID가 다릅니다.")

    # 같은 ID의 데이터셋·원본 출처·인덱스가 일치해야 한다.
    for sample_id, row in train_by_id.items():
        meta = manifest_train[sample_id]

        for field in ("dataset", "source_split", "source_index"):
            if row[field] != meta[field]:
                raise ValueError(
                    f"{sample_id}: {field} 정보가 다릅니다."
                )

        if row["source_split"] != "train":
            raise ValueError("Train에 공식 test 데이터가 있습니다.")

    datasets = ("cifar10", "svhn")
    scenarios = ("S1", "S2")

    if {row["dataset"] for row in train_rows} != set(datasets):
        raise ValueError("Train의 데이터셋 구성이 잘못됐습니다.")

    # 요청 ID를 기준으로 CSV 행들을 묶는다.
    grouped_requests = defaultdict(list)

    for row in request_rows:
        grouped_requests[row["request_id"]].append(row)

    # 현재 분할 시드에 대응하는 요청 4개가 정확히 있어야 한다.
    expected_request_ids = {
        f"{dataset}_seed{seed}_{scenario}"
        for dataset in datasets
        for scenario in scenarios
    }

    if set(grouped_requests) != expected_request_ids:
        raise ValueError(
            "삭제 요청 구성이 잘못됐습니다.\n"
            f"필요한 요청: {sorted(expected_request_ids)}\n"
            f"실제 요청: {sorted(grouped_requests)}"
        )

    for dataset_name in datasets:
        selected_train = [
            row for row in train_rows
            if row["dataset"] == dataset_name
        ]

        train_ids = {
            row["sample_id"]
            for row in selected_train
        }

        # 기준이 되는 Train 자체의 수량과 분포도 확인한다.
        train_counts = Counter(
            int(row["label"])
            for row in selected_train
        )

        if (
            len(train_ids) != 10000
            or train_counts != {
                class_id: 1000
                for class_id in range(10)
            }
        ):
            raise ValueError(
                f"{dataset_name}: Train 수량·클래스 분포 오류"
            )

        for scenario in scenarios:
            request_id = (
                f"{dataset_name}_seed{seed}_{scenario}"
            )
            rows = grouped_requests[request_id]

            # 요청에 기록된 설정이 요청 ID 및 분할 설정과 같아야 한다.
            for row in rows:
                if (
                    row["dataset"] != dataset_name
                    or row["scenario"] != scenario
                    or int(row["seed"]) != seed
                ):
                    raise ValueError(
                        f"{request_id}: 요청 설정이 잘못됐습니다."
                    )

            episode_ids = {
                row["sample_id"]
                for row in rows
            }

            # 500행이면서 서로 다른 ID도 500개여야 한다.
            if len(rows) != 500 or len(episode_ids) != 500:
                raise ValueError(
                    f"{request_id}: Episode 수량 또는 중복 오류"
                )

            # 다른 데이터셋이나 평가 집합의 ID가 들어가면 안 된다.
            if not episode_ids.issubset(train_ids):
                raise ValueError(
                    f"{request_id}: 해당 Train 밖의 ID가 있습니다."
                )

            # 해당 요청의 Episode를 제외한 Train이 Base다.
            base_ids = train_ids - episode_ids

            if len(base_ids) != 9500:
                raise ValueError(
                    f"{request_id}: Base는 9,500장이어야 합니다."
                )

            if (
                base_ids & episode_ids
                or base_ids | episode_ids != train_ids
            ):
                raise ValueError(
                    f"{request_id}: Base/Episode 구성이 잘못됐습니다."
                )

            # S1/S2의 Episode 클래스 분포를 검사한다.
            episode_counts = Counter(
                int(train_by_id[sample_id]["label"])
                for sample_id in episode_ids
            )

            expected_counts = (
                {class_id: 50 for class_id in range(10)}
                if scenario == "S1"
                else {3: 500}
            )

            if episode_counts != expected_counts:
                raise ValueError(
                    f"{request_id}: Episode 클래스 분포 오류"
                )

            # 생성 당시와 같은 함수·시드로 선택한 ID를 재현한다.
            # create_episode.py를 import해도 main은 실행되지 않는다.
            reproduced_ids = select_episode(
                selected_train,
                scenario,
                seed,
            )

            if episode_ids != reproduced_ids:
                raise ValueError(
                    f"{request_id}: 저장된 ID와 재생성 ID가 다릅니다."
                )

            print(f"\n[{request_id}]")
            print("  Episode: 500장, 중복 없음")
            print("  해당 Train에 포함: 통과")
            print("  시나리오별 클래스 분포: 통과")
            print("  Base: 9,500장")
            print("  Base/Episode 합집합 = Train: 통과")
            print("  동일 시드의 삭제 대상 재현: 통과")

    # 모든 요청 검증을 통과한 경우에만 최종 성공 메시지를 출력한다.
    print("\n삭제 요청 4개 검증 완료")
    print(f"사용한 시드: {seed}")
    print(f"전체 요청 대상 행: {len(request_rows):,}행")


if __name__ == "__main__":
    main()
