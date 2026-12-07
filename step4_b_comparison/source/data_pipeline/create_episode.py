# 저장된 Train/Manifest -> 요청 4개(총 2,000행)의 forget_requests.csv를 만든다.
# Base 파일은 만들지 않는다. 각 요청의 Base는 해당 Train ID 집합 - Episode ID 집합이다.
# Episode는 실제 파일/학습 정보를 삭제하는 동작이 아니라 이후 삭제 실험에 쓸 선택 명단이다.
import csv
import random
from collections import Counter
from pathlib import Path


# 앞서 생성한 데이터 경로를 그대로 사용한다.
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

TRAIN_PATH = DATA_DIR / "labeled" / "train_labels.csv"
MANIFEST_PATH = DATA_DIR / "manifests" / "split_manifest.csv"
OUTPUT_PATH = DATA_DIR / "forget_requests.csv"


def read_csv(path):
    """CSV 파일을 읽어 행별 딕셔너리 목록으로 반환한다."""

    # DictReader의 값은 모두 문자열이다. 정수 비교가 필요한 호출부에서 int()로 변환한다.
    # 이 보조 함수에는 열/빈 값 검사가 없으며 별도 validate_* 스크립트가 이를 보완한다.
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def validate_train(train_rows, dataset_name):
    """데이터셋별 Train의 개수, 클래스 분포, ID를 검사한다."""

    # 데이터셋 하나만 필터한 행을 받는 전제다. 원본 정답의 진위는 이 함수가 확인하지 않는다.
    if len(train_rows) != 10000:
        raise ValueError(
            f"{dataset_name}: Train은 10,000장이어야 합니다."
        )

    sample_ids = [row["sample_id"] for row in train_rows]

    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError(
            f"{dataset_name}: Train에 중복 ID가 있습니다."
        )

    # Train은 클래스마다 정확히 1,000장이어야 한다.
    class_counts = Counter(
        int(row["label"]) for row in train_rows
    )
    expected_counts = {
        class_id: 1000
        for class_id in range(10)
    }

    if class_counts != expected_counts:
        raise ValueError(
            f"{dataset_name}: Train의 클래스별 수량이 잘못됐습니다."
        )


def select_episode(train_rows, scenario, seed):
    """시나리오에 맞게 Train에서 Episode 500개 ID를 선택한다."""

    # 호출마다 RNG를 재생성하므로 데이터셋/시나리오 간 난수 상태를 공유하지 않는다.
    # 결과는 set이라 순서가 없다. CSV로 저장할 때 별도로 ID를 사전순 정렬한다.
    # 전역 난수 상태를 바꾸지 않는 독립적인 난수 생성기다.
    rng = random.Random(seed)

    episode_ids = set()

    for class_id in range(10):
        # CSV 행 순서가 달라져도 선택 결과가 같도록 ID를 정렬한다.
        candidates = sorted(
            row["sample_id"]
            for row in train_rows
            if int(row["label"]) == class_id
        )

        if scenario == "S1":
            # 10개 클래스에서 각각 50장씩 선택한다.
            count = 50
        elif scenario == "S2":
            # 클래스 3에서만 500장을 선택한다.
            count = 500 if class_id == 3 else 0
        else:
            raise ValueError("시나리오는 S1 또는 S2여야 합니다.")

        # sample은 같은 ID를 중복 선택하지 않는다.
        # S2도 0~9 모든 클래스에서 sample을 호출한다. count=0 호출을 포함한 현재 흐름을 유지한다.
        selected = rng.sample(candidates, count)
        episode_ids.update(selected)

    return episode_ids


def validate_partition(train_rows, episode_ids, scenario):
    """Base/Episode의 수량, 합집합, 교집합, 클래스 분포를 검사한다."""

    # 유효한 Train과 S1/S2를 받는 내부 계약이다. 여기서는 S1 이외를 S2 분포로 판단한다.
    # 실제 생성 호출에서는 select_episode가 먼저 시나리오 이름을 검사한다.
    train_ids = {
        row["sample_id"]
        for row in train_rows
    }

    # 삭제 대상이 모두 Train 안에 있는지 확인한다.
    if not episode_ids.issubset(train_ids):
        raise ValueError("Episode에 Train 밖의 ID가 있습니다.")

    # Train에서 Episode를 제외하면 Base가 된다.
    base_ids = train_ids - episode_ids

    if len(episode_ids) != 500:
        raise ValueError("Episode는 500장이어야 합니다.")

    if len(base_ids) != 9500:
        raise ValueError("Base는 9,500장이어야 합니다.")

    if base_ids & episode_ids:
        raise ValueError("Base와 Episode에 중복 ID가 있습니다.")

    if base_ids | episode_ids != train_ids:
        raise ValueError("Base와 Episode의 합집합이 Train과 다릅니다.")

    # 선택된 Episode의 클래스 분포도 검사한다.
    episode_counts = Counter(
        int(row["label"])
        for row in train_rows
        if row["sample_id"] in episode_ids
    )

    if scenario == "S1":
        expected_counts = {
            class_id: 50
            for class_id in range(10)
        }
    else:
        expected_counts = {3: 500}

    if episode_counts != expected_counts:
        raise ValueError("Episode의 클래스별 수량이 잘못됐습니다.")

    return base_ids


def main():
    # seed는 함수 인자/환경변수가 아니라 split_manifest.csv 전체 행에서 도출한다.
    # 파일 생성 전 모든 요청을 메모리에서 검사하지만, 최종 CSV 쓰기 자체는 원자적이지 않다.
    # 앞 단계의 분할 파일이 있어야 실행할 수 있다.
    if not TRAIN_PATH.exists() or not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            "먼저 split_dataset.py를 실행해 분할 파일을 생성하세요."
        )

    # 기존 삭제 요청을 실수로 덮어쓰지 않는다.
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            "data/forget_requests.csv가 이미 있습니다. "
            "기존 결과를 보관한 뒤 새로 생성할지 확인하세요."
        )

    train_rows = read_csv(TRAIN_PATH)
    manifest_rows = read_csv(MANIFEST_PATH)

    # 실제 분할에 사용된 시드를 Manifest에서 읽는다.
    # split_dataset.py의 SEED와 따로 입력해 불일치하는 일을 막는다.
    seeds = {int(row["seed"]) for row in manifest_rows}

    if len(seeds) != 1:
        raise ValueError("Manifest에 여러 시드가 섞여 있습니다.")

    seed = seeds.pop()

    if seed not in (21, 42):
        raise ValueError("명세서의 시드 21 또는 42를 사용하세요.")

    # Train 정답 파일과 Manifest가 같은 Train을 가리키는지 확인한다.
    # 이 dict는 Manifest의 중복 Train ID를 덮을 수 있으므로 전체 파일 검사는 validate_labels도 실행한다.
    manifest_train = {
        row["sample_id"]: row
        for row in manifest_rows
        if row["split"] == "train"
    }

    train_ids = [row["sample_id"] for row in train_rows]

    if (
        len(train_ids) != len(set(train_ids))
        or set(train_ids) != set(manifest_train)
    ):
        raise ValueError("Train 정답 파일과 Manifest의 ID가 다릅니다.")

    for row in train_rows:
        meta = manifest_train[row["sample_id"]]

        # ID뿐 아니라 데이터셋과 원본 인덱스도 대응해야 한다.
        for field in ("dataset", "source_split", "source_index"):
            if row[field] != meta[field]:
                raise ValueError(
                    f"{row['sample_id']}: {field} 정보가 다릅니다."
                )

        if row["source_split"] != "train":
            raise ValueError("Train에 공식 test 데이터가 섞여 있습니다.")

    expected_datasets = {"cifar10", "svhn"}

    if {row["dataset"] for row in train_rows} != expected_datasets:
        raise ValueError("CIFAR-10과 SVHN의 Train이 모두 필요합니다.")

    request_rows = []

    for dataset_name in ("cifar10", "svhn"):
        # 두 데이터셋의 Train을 따로 처리한다.
        selected_train = [
            row for row in train_rows
            if row["dataset"] == dataset_name
        ]

        validate_train(selected_train, dataset_name)

        for scenario in ("S1", "S2"):
            episode_ids = select_episode(
                selected_train, scenario, seed
            )

            # 같은 설정으로 다시 선택했을 때 같은 결과인지 확인한다.
            repeated_ids = select_episode(
                selected_train, scenario, seed
            )

            if episode_ids != repeated_ids:
                raise ValueError("Episode 선택 재현에 실패했습니다.")

            base_ids = validate_partition(
                selected_train, episode_ids, scenario
            )

            # 데이터셋·시드·시나리오로 삭제 요청 하나를 식별한다.
            request_id = (
                f"{dataset_name}_seed{seed}_{scenario}"
            )

            # 요청 하나에 Episode ID 500개를 연결한다.
            # CSV 행 순서도 재현되도록 정렬한다.
            for sample_id in sorted(episode_ids):
                request_rows.append({
                    "request_id": request_id,
                    "dataset": dataset_name,
                    "seed": seed,
                    "scenario": scenario,
                    "sample_id": sample_id,
                })

            # 구성 결과를 터미널에 출력한다.
            base_counts = Counter(
                int(row["label"])
                for row in selected_train
                if row["sample_id"] in base_ids
            )
            episode_counts = Counter(
                int(row["label"])
                for row in selected_train
                if row["sample_id"] in episode_ids
            )

            print(f"\n[{dataset_name} / {scenario}]")
            print(f"  Base: {len(base_ids):,}장")
            print(f"  Episode: {len(episode_ids):,}장")
            print(
                "  Base 클래스 분포:",
                dict(sorted(base_counts.items())),
            )
            print(
                "  Episode 클래스 분포:",
                dict(sorted(episode_counts.items())),
            )
            print("  중복 ID: 0건")
            print("  합집합 = Train: 통과")
            print("  동일 시드 재현: 통과")

    # 모든 데이터셋과 시나리오의 검증이 끝난 뒤 파일로 저장한다.
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "request_id",
                "dataset",
                "seed",
                "scenario",
                "sample_id",
            ],
        )
        writer.writeheader()
        writer.writerows(request_rows)

    print(f"\n사용한 시드: {seed}")
    print("삭제 요청: 4개")
    print(f"삭제 요청 대상 행: {len(request_rows):,}행")
    print(f"저장 위치: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
