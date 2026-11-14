# 현재 원본/결과/소스의 바이트를 식별하는 JSON 증거 기록기다(데이터 생성기는 아니다).
# 코드 주석·줄바꿈 변경도 해시를 바꾼다. 기존 기록을 보존한 뒤 새 기록을 만들어야 한다.
# 모든 라벨/요청의 정합성을 재검사하지 않으므로 validate_labels/validate_requests를 먼저 실행한다.
import csv
import hashlib
import json
import platform
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path


# 기존 코드와 같은 데이터 경로를 사용한다.
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"

OUTPUT_PATH = DATA_DIR / "manifests" / "dataset_manifest.json"


def read_csv(path):
    """기존 CSV 파일을 읽는다."""

    # 헤더/빈 값의 엄격한 검사는 별도 검증기에 맡기며 이 함수는 문자열 행 목록만 반환한다.
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def calculate_sha256(path):
    """파일 내용을 조금씩 읽어 SHA-256 해시를 계산한다."""

    digest = hashlib.sha256()

    # 원본 파일은 크기 때문에 전체를 한 번에 읽지 않는다.
    with path.open("rb") as file:
        while True:
            block = file.read(1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def describe_file(path):
    """프로젝트 기준 상대 경로, 크기, 해시를 반환한다."""

    # PROJECT_DIR 밖의 파일은 relative_to에서 실패한다. 경로는 운영체제와 무관하게 /를 사용한다.
    return {
        "path": path.relative_to(PROJECT_DIR).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": calculate_sha256(path),
    }


def main():
    # 기록 순서: 기존 JSON 차단 -> 필수 파일 -> seed/수량/요청 설정 -> 원본/입력
    # -> 실제 패키지 버전 -> 각 파일 해시 -> JSON 저장. 환경에 패키지가 없으면 version()이 실패한다.
    # 이전 기록을 실수로 덮어쓰지 않도록 한다.
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            "dataset_manifest.json이 이미 있습니다. "
            "기존 기록을 보관한 뒤 다시 생성할지 확인하세요."
        )

    # 지금까지 생성했어야 하는 데이터 파일이다.
    required_files = [
        DATA_DIR / "manifests" / "split_manifest.csv",
        DATA_DIR / "labeled" / "train_labels.csv",
        DATA_DIR / "labeled" / "validation_labels.csv",
        DATA_DIR / "labeled" / "public_test_labels.csv",
        DATA_DIR / "holdout" / "holdout_inputs.csv",
        DATA_DIR / "holdout" / "holdout_labels.csv",
        DATA_DIR / "forget_requests.csv",
    ]

    # 결과 재생성에 사용하는 코드도 함께 식별한다.
    # verify_reproducibility.py, backend/frontend, README는 현재 해시 기록 범위에 없다.
    # record_dataset.py 소스는 포함하지만 생성되는 dataset_manifest.json은 포함하지 않는다.
    code_names = [
        "load_dataset.py",
        "split_dataset.py",
        "create_episode.py",
        "validate_labels.py",
        "validate_requests.py",
        "record_dataset.py",
    ]
    code_files = [
        PROJECT_DIR / "data_pipeline" / name
        for name in code_names
    ]

    for path in required_files + code_files:
        if not path.is_file():
            raise FileNotFoundError(f"필요한 파일이 없습니다: {path}")

    # 실제 저장된 분할 설정을 읽는다.
    # 시드를 별도로 입력하지 않아 기록과 실제 데이터의 불일치를 막는다.
    split_rows = read_csv(required_files[0])
    seeds = {int(row["seed"]) for row in split_rows}

    if len(seeds) != 1 or not seeds.issubset({21, 42}):
        raise ValueError("분할 시드는 21 또는 42 중 하나여야 합니다.")

    seed = seeds.pop()

    # 데이터셋별로 실제 저장된 분할 개수를 집계한다.
    split_counts = defaultdict(Counter)

    for row in split_rows:
        split_counts[row["dataset"]][row["split"]] += 1

    expected_counts = {
        "train": 10000,
        "validation": 2000,
        "public_test": 2000,
        "holdout": 500,
    }

    if set(split_counts) != {"cifar10", "svhn"}:
        raise ValueError("데이터셋 구성이 잘못됐습니다.")

    for dataset_name, counts in split_counts.items():
        if dict(counts) != expected_counts:
            raise ValueError(
                f"{dataset_name}: 분할 수량이 잘못됐습니다."
            )

    # 실제 삭제 요청의 설정과 수량을 기록한다.
    request_rows = read_csv(DATA_DIR / "forget_requests.csv")
    requests = {}

    for row in request_rows:
        if int(row["seed"]) != seed:
            raise ValueError("분할 시드와 삭제 요청 시드가 다릅니다.")

        request_id = row["request_id"]

        settings = {
            "dataset": row["dataset"],
            "seed": int(row["seed"]),
            "scenario": row["scenario"],
        }

        if request_id not in requests:
            requests[request_id] = {
                **settings,
                "episode_count": 0,
            }

        if any(
            requests[request_id][key] != value
            for key, value in settings.items()
        ):
            raise ValueError(
                f"{request_id}: 같은 요청에 다른 설정이 섞여 있습니다."
            )

        requests[request_id]["episode_count"] += 1

    expected_ids = {
        f"{dataset}_seed{seed}_{scenario}"
        for dataset in ("cifar10", "svhn")
        for scenario in ("S1", "S2")
    }

    if set(requests) != expected_ids:
        raise ValueError("삭제 요청 구성이 잘못됐습니다.")

    if any(
        request["episode_count"] != 500
        for request in requests.values()
    ):
        raise ValueError("요청별 Episode는 500장이어야 합니다.")

    # 원본 파일을 확인한다.
    # CIFAR-10 압축파일이 있으면 그것도 함께 기록한다.
    cifar_dir = RAW_DIR / "cifar-10-batches-py"
    cifar_files = [
        cifar_dir / f"data_batch_{number}"
        for number in range(1, 6)
    ]
    cifar_files.extend([
        cifar_dir / "test_batch",
        cifar_dir / "batches.meta",
    ])

    svhn_files = [
        RAW_DIR / "train_32x32.mat",
        RAW_DIR / "test_32x32.mat",
    ]

    raw_files = cifar_files + svhn_files

    for path in raw_files:
        if not path.is_file():
            raise FileNotFoundError(f"원본 파일이 없습니다: {path}")

    archive = RAW_DIR / "cifar-10-python.tar.gz"

    if archive.is_file():
        raw_files.append(archive)

    # 실제 사용되는 Holdout 이미지도 해시 기록에 포함한다.
    input_rows = read_csv(
        DATA_DIR / "holdout" / "holdout_inputs.csv"
    )
    holdout_images = []

    for row in input_rows:
        sample_id = row["sample_id"]
        expected_path = f"holdout/inputs/{sample_id}.png"

        if row["input_path"] != expected_path:
            raise ValueError(
                f"{sample_id}: Holdout 이미지 경로가 잘못됐습니다."
            )

        image_path = DATA_DIR / row["input_path"]

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Holdout 이미지가 없습니다: {image_path}"
            )

        holdout_images.append(image_path)

    if (
        len(holdout_images) != 1000
        or len(set(holdout_images)) != 1000
    ):
        raise ValueError("Holdout 이미지는 중복 없이 1,000개여야 합니다.")

    # 현재 가상환경에 실제 설치된 패키지 버전을 읽는다.
    environment = {
        "python": platform.python_version(),
        "packages": {
            package: version(package)
            for package in ("torch", "torchvision", "scipy", "Pillow")
        },
    }

    # requirements.txt가 있으면 환경 기록의 근거로 함께 식별한다.
    requirements_path = PROJECT_DIR / "requirements.txt"

    if requirements_path.is_file():
        code_files.append(requirements_path)

    print("원본 파일 해시 계산 중...")
    raw_records = [
        describe_file(path)
        for path in sorted(raw_files)
    ]

    print("분할·정답·삭제 요청 파일 해시 계산 중...")
    data_records = [
        describe_file(path)
        for path in sorted(required_files)
    ]

    print("Holdout 이미지 1,000개 해시 계산 중...")
    image_records = [
        describe_file(path)
        for path in sorted(holdout_images)
    ]

    print("코드 파일 해시 계산 중...")
    code_records = [
        describe_file(path)
        for path in sorted(code_files)
    ]

    # 출처, 설정, 환경, 파일 식별 정보를 하나로 묶는다.
    # 실행 시각·절대 경로는 넣지 않아 독립 재실행 비교를 쉽게 한다.
    manifest = {
        "schema_version": 1,
        "datasets": {
            "cifar10": {
                "source_url": (
                    "https://www.cs.toronto.edu/~kriz/cifar.html"
                ),
                "loader": "torchvision.datasets.CIFAR10",
                "source_splits": ["train", "test"],
            },
            "svhn": {
                "source_url": (
                    "http://ufldl.stanford.edu/housenumbers/"
                ),
                "loader": "torchvision.datasets.SVHN",
                "source_splits": ["train", "test"],
                "label_range": [0, 9],
            },
        },
        "configuration": {
            "seed": seed,
            "split_counts": {
                dataset: dict(counts)
                for dataset, counts in split_counts.items()
            },
            "class_counts_per_dataset": {
                "train": 1000,
                "validation": 200,
                "public_test": 200,
                "holdout": 50,
            },
            "split_sources": {
                "train": "official_train",
                "validation": "official_train",
                "public_test": "official_test",
                "holdout": "official_test",
            },
            "base_count_per_request": 9500,
            "episode_count_per_request": 500,
            "scenario_rules": {
                "S1": "50 samples from each of 10 classes",
                "S2": "500 samples from class 3",
            },
            "deletion_requests": requests,
        },
        "environment": environment,
        "hash_algorithm": "SHA-256",
        "files": {
            "raw": raw_records,
            "data": data_records,
            "holdout_images": image_records,
            "code_and_requirements": code_records,
        },
    }

    # 여기서 "이 파일"은 출력 JSON이다. 위 code_names에 있는 Python 기록기 소스는 해시 대상이다.
    # 이 파일 자체의 해시는 포함하지 않는다.
    # 자신의 해시를 기록하면 파일 내용이 다시 바뀌기 때문이다.
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            manifest,
            file,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        file.write("\n")

    print("\n실험 기록 생성 완료")
    print(f"사용한 시드: {seed}")
    print(f"원본 파일: {len(raw_records)}개")
    print(f"데이터 CSV: {len(data_records)}개")
    print(f"Holdout 이미지: {len(image_records):,}개")
    print(f"저장 위치: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
