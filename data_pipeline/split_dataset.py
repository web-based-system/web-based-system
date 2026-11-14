# 원본 -> 분할 명단/정답 CSV 6개 + Holdout PNG 1,000개를 만드는 생성기다.
# 직접 실행은 SEED=21이며 CLI 인자 파서는 없다. API는 모듈의 경로/SEED를 바꿔 호출한다.
# 상세 CSV 열 순서와 결정적 난수 호출 순서는 이 폴더 README의 재구현 계약을 따른다.
import csv
import random
from collections import Counter
from pathlib import Path

from torchvision.datasets import CIFAR10, SVHN


# 같은 원본과 시드로 실행하면 같은 분할이 생성된다.
SEED = 21

# 현재 코드 파일을 기준으로 명세서의 데이터 경로를 설정한다.
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"


def save_csv(path, rows, fieldnames):
    """행 목록을 지정한 열만 포함하는 CSV 파일로 저장한다."""

    # UTF-8(BOM 없음), csv 기본 excel dialect(행 끝 CRLF)로 기록한다.
    # extrasaction=ignore이므로 메모리의 label/seed 등 추가 키는 지정 열 밖으로 새지 않는다.
    # 이 함수 자체는 덮어쓰므로 호출 전 main()의 산출물 존재 검사가 보호 장치다.
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def select_indices(labels, split_sizes, rng):
    """클래스마다 정해진 수를 뽑아 서로 겹치지 않게 분할한다."""

    # labels는 공식 원본 인덱스 순 배열이다. rng는 외부에서 전달된 동일 객체를 계속 소비한다.
    # split_sizes의 삽입 순서가 선택 구간을 결정하므로 순서를 바꾸면 같은 seed도 결과가 달라진다.
    selected = {split: [] for split in split_sizes}

    for class_id in range(10):
        # 해당 클래스에 속한 원본 인덱스를 모은다.
        indices = [
            index
            for index, label in enumerate(labels)
            if int(label) == class_id
        ]

        # 필요한 수량이 원본에 있는지 먼저 확인한다.
        required = sum(split_sizes.values())

        if len(indices) < required:
            raise ValueError(
                f"클래스 {class_id}: "
                f"{required}장이 필요하지만 {len(indices)}장만 있습니다."
            )

        # 같은 시드에서는 같은 순서로 섞인다.
        rng.shuffle(indices)

        # 한 목록을 앞에서부터 나누므로 분할 사이에 중복되지 않는다.
        start = 0

        for split, count in split_sizes.items():
            end = start + count
            selected[split].extend(indices[start:end])
            start = end

    return selected


def make_rows(dataset_name, sources, labels, seed):
    """한 데이터셋의 네 집합 명단을 만든다."""

    # 데이터셋마다 RNG를 새로 만들되 train/test 처리 사이에는 다시 시드하지 않는다.
    # sources 인자는 현재 함수 내부에서 사용하지 않는다(호출 인터페이스 유지용).
    rng = random.Random(seed)
    rows = []

    # Train과 Validation은 공식 train에서 뽑는다.
    # Public Test와 Holdout은 공식 test에서 뽑는다.
    source_rules = {
        "train": {
            "train": 1000,
            "validation": 200,
        },
        "test": {
            "public_test": 200,
            "holdout": 50,
        },
    }

    for source_split, split_sizes in source_rules.items():
        selected = select_indices(
            labels[source_split],
            split_sizes,
            rng,
        )

        for split, indices in selected.items():
            # CSV의 행 순서도 일정하게 유지한다.
            for index in sorted(indices):
                rows.append({
                    "sample_id": (
                        f"{dataset_name}_{source_split}_{index:06d}"
                    ),
                    "dataset": dataset_name,
                    "source_split": source_split,
                    "source_index": index,
                    "split": split,
                    "label": int(labels[source_split][index]),
                    "seed": seed,
                })

    return rows


def validate_rows(rows):
    """분할 수량, 클래스 균형, 출처, ID 중복을 검사한다."""

    # 한 데이터셋의 메모리 행을 검사한다. 실제 원본 라벨과 파일 대응은 validate_labels가 검사한다.
    # seed 허용 범위나 sample_id 문자열 형식을 여기서 검사하지 않는 점을 구분한다.
    expected_counts = {
        "train": 10000,
        "validation": 2000,
        "public_test": 2000,
        "holdout": 500,
    }

    # 같은 이미지가 두 집합에 포함되거나 중복 기록되지 않았는지 확인한다.
    sample_ids = [row["sample_id"] for row in rows]

    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("분할 명단에 중복 ID가 있습니다.")

    for split, expected_count in expected_counts.items():
        selected = [
            row for row in rows
            if row["split"] == split
        ]

        if len(selected) != expected_count:
            raise ValueError(f"{split}: 전체 수량이 잘못됐습니다.")

        # 모든 클래스가 같은 수량인지 확인한다.
        class_counts = Counter(row["label"] for row in selected)
        expected_distribution = {
            class_id: expected_count // 10
            for class_id in range(10)
        }

        if class_counts != expected_distribution:
            raise ValueError(f"{split}: 클래스별 수량이 잘못됐습니다.")

        # 각 집합이 올바른 공식 원본에서 추출됐는지 확인한다.
        expected_source = (
            "train"
            if split in ("train", "validation")
            else "test"
        )

        if any(
            row["source_split"] != expected_source
            for row in selected
        ):
            raise ValueError(f"{split}: 원본 출처가 잘못됐습니다.")


def main():
    # 실행 순서: 기존 CSV 차단 -> 공식 원본 로드 -> 각 데이터셋 생성/재생성/검사
    # -> CSV 저장 -> Holdout PNG 저장. 여러 파일 쓰기는 원자적 트랜잭션이 아니다.
    # 기존 분할을 실수로 바꾸지 않도록 덮어쓰기를 막는다.
    output_files = [
        DATA_DIR / "manifests" / "split_manifest.csv",
        DATA_DIR / "labeled" / "train_labels.csv",
        DATA_DIR / "labeled" / "validation_labels.csv",
        DATA_DIR / "labeled" / "public_test_labels.csv",
        DATA_DIR / "holdout" / "holdout_inputs.csv",
        DATA_DIR / "holdout" / "holdout_labels.csv",
    ]

    # PNG만 남은 폴더는 이 검사 대상이 아니며, 중간 실패 후 CSV가 하나라도 있으면 재실행이 막힌다.
    if any(path.exists() for path in output_files):
        raise FileExistsError(
            "분할 파일이 이미 있습니다. "
            "기존 결과를 보관한 뒤 새로 생성할지 확인하세요."
        )

    # 이전 단계에서 다운로드한 공식 원본을 불러온다.
    # download=False이므로 원본이 없으면 오류가 발생한다.
    sources = {
        "cifar10": {
            "train": CIFAR10(
                root=str(RAW_DIR), train=True, download=False
            ),
            "test": CIFAR10(
                root=str(RAW_DIR), train=False, download=False
            ),
        },
        "svhn": {
            "train": SVHN(
                root=str(RAW_DIR), split="train", download=False
            ),
            "test": SVHN(
                root=str(RAW_DIR), split="test", download=False
            ),
        },
    }

    all_rows = []

    # 삽입 순서 cifar10 -> svhn을 유지해 전체 CSV의 데이터셋별 행 순서를 고정한다.
    for dataset_name, dataset_sources in sources.items():
        # CIFAR-10과 SVHN은 라벨을 저장하는 속성 이름이 다르다.
        if dataset_name == "cifar10":
            labels = {
                split: dataset.targets
                for split, dataset in dataset_sources.items()
            }
        else:
            labels = {
                split: dataset.labels
                for split, dataset in dataset_sources.items()
            }

        # 분할 명단을 생성하고 같은 설정의 재생성 결과와 비교한다.
        rows = make_rows(
            dataset_name, dataset_sources, labels, SEED
        )
        repeated_rows = make_rows(
            dataset_name, dataset_sources, labels, SEED
        )

        if rows != repeated_rows:
            raise ValueError("동일 시드의 분할 재현에 실패했습니다.")

        validate_rows(rows)
        all_rows.extend(rows)

        print(f"\n[{dataset_name}] 분할 검증 완료")

        for split in ("train", "validation", "public_test", "holdout"):
            count = sum(row["split"] == split for row in rows)
            print(f"  {split}: {count:,}장")

    # 전체 분할 명단에는 정답 열을 넣지 않는다.
    # 특히 Holdout 정답이 일반 명단을 통해 노출되지 않게 한다.
    manifest_fields = [
        "sample_id", "dataset", "source_split",
        "source_index", "split", "seed",
    ]

    save_csv(output_files[0], all_rows, manifest_fields)

    # 학습·검증·공개 테스트의 정답을 각각 저장한다.
    label_fields = [
        "sample_id", "dataset", "source_split",
        "source_index", "label",
    ]

    for split in ("train", "validation", "public_test"):
        selected = [
            row for row in all_rows
            if row["split"] == split
        ]

        save_csv(
            DATA_DIR / "labeled" / f"{split}_labels.csv",
            selected,
            label_fields,
        )

    # Train/Validation/Public Test 이미지는 복사하지 않으며 source_index로 원본을 찾아 읽는다.
    # Holdout 이미지를 실제 PNG로 저장한다.
    # 파일명에는 클래스 정답을 포함하지 않는다.
    holdout_rows = [
        row for row in all_rows
        if row["split"] == "holdout"
    ]

    input_rows = []

    for row in holdout_rows:
        relative_path = (
            Path("holdout")
            / "inputs"
            / f"{row['sample_id']}.png"
        )
        image_path = DATA_DIR / relative_path
        image_path.parent.mkdir(parents=True, exist_ok=True)

        dataset = sources[row["dataset"]]["test"]
        image, _ = dataset[row["source_index"]]
        image.save(image_path)

        input_rows.append({
            "sample_id": row["sample_id"],
            "input_path": relative_path.as_posix(),
        })

    # Holdout 입력에는 ID와 이미지 경로만 저장한다.
    save_csv(
        DATA_DIR / "holdout" / "holdout_inputs.csv",
        input_rows,
        ["sample_id", "input_path"],
    )

    # Holdout 정답은 별도 파일로 보관한다.
    # 이후 학습·설정 선택 코드에서는 이 파일을 읽지 않는다.
    save_csv(
        DATA_DIR / "holdout" / "holdout_labels.csv",
        holdout_rows,
        ["sample_id", "label"],
    )

    print(f"\n사용한 시드: {SEED}")
    print("분할 간 중복 ID: 0건")
    print("동일 시드 분할 재현: 통과")
    print(f"Holdout 이미지 저장: {len(input_rows):,}장")
    print(f"저장 위치: {DATA_DIR}")


if __name__ == "__main__":
    main()
