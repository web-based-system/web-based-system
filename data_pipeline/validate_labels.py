# CSV 6개와 공식 원본의 라벨/ID/집합 관계를 검사하는 읽기 전용 진입점이다.
# 성공하면 메시지만 출력한다. 예외는 잡지 않으므로 실패 시 traceback과 비정상 종료가 발생한다.
# PNG 파일의 존재는 검사하지만 픽셀 내용/파일 해시는 여기서 비교하지 않는다.
import csv
from collections import Counter
from pathlib import Path

from torchvision.datasets import CIFAR10, SVHN


# 앞서 사용한 데이터 경로를 그대로 사용한다.
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"

DATASETS = ("cifar10", "svhn")

# 데이터셋 하나당 필요한 이미지 수다.
EXPECTED_COUNTS = {
    "train": 10000,
    "validation": 2000,
    "public_test": 2000,
    "holdout": 500,
}


def read_csv(path, expected_fields):
    """CSV의 열 구성을 확인하고 행 목록을 반환한다."""

    # expected_fields와 헤더의 값/순서가 모두 같아야 한다. 추가 열도 허용하지 않는다.
    if not path.exists():
        raise FileNotFoundError(f"파일이 없습니다: {path}")

    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        # 정답이 없어야 하는 파일에 label 열이 추가됐는지도 검사한다.
        if reader.fieldnames != expected_fields:
            raise ValueError(
                f"{path.name}: 열 구성이 잘못됐습니다.\n"
                f"필요한 열: {expected_fields}\n"
                f"실제 열: {reader.fieldnames}"
            )

        rows = list(reader)

    # 행에 값이 빠졌거나 열 개수보다 많은 값이 있는지 확인한다.
    for line_number, row in enumerate(rows, start=2):
        if None in row or any(
            value is None or value.strip() == ""
            for value in row.values()
        ):
            raise ValueError(
                f"{path.name}: {line_number}행에 잘못된 값이 있습니다."
            )

    return rows


def index_by_id(rows, filename):
    """중복 ID를 검사하고 ID로 행을 찾을 수 있게 만든다."""

    # 같은 sample_id가 두 번 나오면 즉시 실패하며 결과 dict는 원래 행 객체를 가리킨다.
    indexed = {}

    for row in rows:
        sample_id = row["sample_id"]

        if sample_id in indexed:
            raise ValueError(
                f"{filename}: 중복 ID가 있습니다: {sample_id}"
            )

        indexed[sample_id] = row

    return indexed


def load_original_labels():
    """저장된 공식 원본에서 정답 배열을 읽는다."""

    # 반환 형태는 labels[dataset][source_split][source_index]다. 전처리/학습 transform은 적용하지 않는다.
    # 이미 다운로드한 원본만 사용한다.
    cifar_train = CIFAR10(
        root=str(RAW_DIR), train=True, download=False
    )
    cifar_test = CIFAR10(
        root=str(RAW_DIR), train=False, download=False
    )

    # CIFAR-10은 targets 속성에 정답이 들어 있다.
    original_labels = {
        "cifar10": {
            "train": cifar_train.targets,
            "test": cifar_test.targets,
        }
    }

    # CIFAR 이미지 데이터가 더 이상 필요하지 않으므로 참조를 해제한다.
    del cifar_train, cifar_test

    svhn_train = SVHN(
        root=str(RAW_DIR), split="train", download=False
    )
    svhn_test = SVHN(
        root=str(RAW_DIR), split="test", download=False
    )

    # SVHN은 labels 속성에 정답이 들어 있다.
    # torchvision이 이미 라벨을 0~9로 처리한다.
    original_labels["svhn"] = {
        "train": svhn_train.labels,
        "test": svhn_test.labels,
    }

    return original_labels


def main():
    # 단계: 엄격한 CSV 읽기/ID 인덱싱 -> Manifest 메타데이터/시드 -> 정답·입력 연결
    # -> 공식 라벨 대조 -> 데이터셋/분할별 전체 수량 및 클래스 균형 검사.
    # 전체 분할 명단에는 정답 열이 없어야 한다.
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

    manifest = index_by_id(
        manifest_rows, "split_manifest.csv"
    )

    # Manifest의 데이터셋·분할·원본 출처·ID 형식을 검사한다.
    for row in manifest_rows:
        dataset_name = row["dataset"]
        split = row["split"]

        if dataset_name not in DATASETS:
            raise ValueError(f"알 수 없는 데이터셋: {dataset_name}")

        if split not in EXPECTED_COUNTS:
            raise ValueError(f"알 수 없는 분할: {split}")

        expected_source = (
            "train"
            if split in ("train", "validation")
            else "test"
        )

        if row["source_split"] != expected_source:
            raise ValueError(
                f"{row['sample_id']}: 공식 원본 출처가 잘못됐습니다."
            )

        index = int(row["source_index"])

        if index < 0:
            raise ValueError("원본 인덱스는 음수일 수 없습니다.")

        expected_id = (
            f"{dataset_name}_{expected_source}_{index:06d}"
        )

        if row["sample_id"] != expected_id:
            raise ValueError(
                f"{row['sample_id']}: ID와 원본 인덱스가 다릅니다."
            )

    # 하나의 시드로 생성된 분할인지 확인한다.
    seeds = {int(row["seed"]) for row in manifest_rows}

    if len(seeds) != 1 or not seeds.issubset({21, 42}):
        raise ValueError("분할 시드는 21 또는 42 중 하나여야 합니다.")

    # 세 정답 파일의 ID·메타데이터를 Manifest와 대조한다.
    all_answers = {}

    label_fields = [
        "sample_id",
        "dataset",
        "source_split",
        "source_index",
        "label",
    ]

    for split in ("train", "validation", "public_test"):
        filename = f"{split}_labels.csv"

        rows = read_csv(
            DATA_DIR / "labeled" / filename,
            label_fields,
        )
        answers = index_by_id(rows, filename)

        expected_ids = {
            sample_id
            for sample_id, meta in manifest.items()
            if meta["split"] == split
        }

        if set(answers) != expected_ids:
            raise ValueError(
                f"{filename}: Manifest와 정답 파일의 ID가 다릅니다."
            )

        for sample_id, answer in answers.items():
            meta = manifest[sample_id]

            for field in (
                "dataset", "source_split", "source_index"
            ):
                if answer[field] != meta[field]:
                    raise ValueError(
                        f"{filename}: {sample_id}의 "
                        f"{field} 정보가 다릅니다."
                    )

            all_answers[sample_id] = answer["label"]

    # Holdout 입력에는 ID와 이미지 경로만 있어야 한다.
    input_rows = read_csv(
        DATA_DIR / "holdout" / "holdout_inputs.csv",
        ["sample_id", "input_path"],
    )
    inputs = index_by_id(input_rows, "holdout_inputs.csv")

    # Holdout 정답은 별도 파일에서 읽는다.
    holdout_rows = read_csv(
        DATA_DIR / "holdout" / "holdout_labels.csv",
        ["sample_id", "label"],
    )
    holdout_answers = index_by_id(
        holdout_rows, "holdout_labels.csv"
    )

    expected_holdout_ids = {
        sample_id
        for sample_id, meta in manifest.items()
        if meta["split"] == "holdout"
    }

    # 입력·정답·Manifest가 모두 같은 Holdout을 가리켜야 한다.
    if (
        set(inputs) != expected_holdout_ids
        or set(holdout_answers) != expected_holdout_ids
    ):
        raise ValueError(
            "Holdout 입력·정답·Manifest의 ID가 서로 다릅니다."
        )

    # 서로 다른 ID에 같은 이미지 경로가 연결되지 않았는지 검사한다.
    input_paths = [
        row["input_path"] for row in input_rows
    ]

    if len(input_paths) != len(set(input_paths)):
        raise ValueError("Holdout 이미지 경로가 중복됐습니다.")

    for sample_id, row in inputs.items():
        # 앞서 split_dataset.py에서 사용한 경로 규칙과 대조한다.
        expected_path = (
            f"holdout/inputs/{sample_id}.png"
        )

        if row["input_path"] != expected_path:
            raise ValueError(
                f"{sample_id}: Holdout 이미지 경로가 잘못됐습니다."
            )

        if not (DATA_DIR / row["input_path"]).is_file():
            raise FileNotFoundError(
                f"Holdout 이미지가 없습니다: {row['input_path']}"
            )

    for sample_id, row in holdout_answers.items():
        all_answers[sample_id] = row["label"]

    # CSV에 기록된 정답을 공식 원본 정답과 직접 대조한다.
    original_labels = load_original_labels()

    for sample_id, label_text in all_answers.items():
        meta = manifest[sample_id]
        label = int(label_text)

        if label not in range(10):
            raise ValueError(
                f"{sample_id}: 정답은 0~9여야 합니다."
            )

        labels = original_labels[
            meta["dataset"]
        ][meta["source_split"]]

        index = int(meta["source_index"])

        if index >= len(labels):
            raise ValueError(
                f"{sample_id}: 원본 인덱스 범위를 벗어났습니다."
            )

        if label != int(labels[index]):
            raise ValueError(
                f"{sample_id}: 저장된 정답과 공식 원본 정답이 다릅니다."
            )

    # 데이터셋별·분할별 수량과 클래스 균형을 검사한다.
    for dataset_name in DATASETS:
        print(f"\n[{dataset_name}]")

        for split, expected_count in EXPECTED_COUNTS.items():
            selected_ids = [
                sample_id
                for sample_id, meta in manifest.items()
                if meta["dataset"] == dataset_name
                and meta["split"] == split
            ]

            if len(selected_ids) != expected_count:
                raise ValueError(
                    f"{dataset_name}/{split}: 수량이 잘못됐습니다."
                )

            class_counts = Counter(
                int(all_answers[sample_id])
                for sample_id in selected_ids
            )
            expected_distribution = {
                class_id: expected_count // 10
                for class_id in range(10)
            }

            if class_counts != expected_distribution:
                raise ValueError(
                    f"{dataset_name}/{split}: "
                    "클래스별 수량이 잘못됐습니다."
                )

            print(
                f"  {split}: {len(selected_ids):,}개 "
                "정답·ID·클래스 분포 정상"
            )

    print("\n전체 분할 ID 중복: 없음")
    print("저장된 정답과 공식 원본 정답: 일치")
    print("Holdout 입력에 정답 열: 없음")
    print("Holdout 입력·정답 ID 대응: 일치")
    print("Holdout 이미지 파일: 모두 존재")
    print("정답 파일 검증 완료")


if __name__ == "__main__":
    main()
