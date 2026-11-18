# 원본 확보 전용 진입점이다. 분할 CSV, 삭제 요청, 모델, DB는 만들지 않는다.
# import 시 torchvision이 필요하지만 네트워크/파일 저장은 load_datasets() 호출 때 시작한다.
# 함수 안에서 경로를 계산하므로 CWD가 아니라 이 파일의 실제 위치가 기준이다.
from pathlib import Path
from torchvision.datasets import CIFAR10, SVHN


def load_datasets():
    # 반환 계약: datasets["cifar10"|"svhn"]["train"|"test"]는 torchvision Dataset.
    # transform을 지정하지 않아 각 __getitem__은 (PIL 이미지, 정수 라벨)을 반환한다.
    # download=True의 재사용/무결성 검사는 각 torchvision 로더에 위임한다.
    # 현재 Python 파일의 부모의 부모를 프로젝트 최상위 폴더로 사용한다.
    # 터미널을 어느 위치에서 실행하더라도 데이터 저장 위치를 일정하게 유지한다.
    project_dir = Path(__file__).resolve().parent.parent

    # 명세서에서 지정한 원본 데이터 저장 폴더를 생성한다.
    raw_dir = project_dir / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # CIFAR-10의 공식 학습 데이터를 다운로드하고 불러온다.
    # 이미 정상적으로 다운로드되어 있다면 기존 데이터를 사용한다.
    print("\n[1/4] CIFAR-10 학습 데이터 로딩")
    cifar10_train = CIFAR10(
        root=str(raw_dir),
        train=True,
        download=True,
    )

    # CIFAR-10의 공식 테스트 데이터를 불러온다.
    print("\n[2/4] CIFAR-10 테스트 데이터 로딩")
    cifar10_test = CIFAR10(
        root=str(raw_dir),
        train=False,
        download=True,
    )

    # SVHN의 공식 학습 데이터를 다운로드하고 불러온다.
    # torchvision은 숫자 0의 라벨을 이미 0으로 처리하므로
    # 라벨을 별도로 변환하지 않는다.
    print("\n[3/4] SVHN 학습 데이터 로딩")
    svhn_train = SVHN(
        root=str(raw_dir),
        split="train",
        download=True,
    )

    # SVHN의 공식 테스트 데이터를 불러온다.
    # 이번 과제에서는 SVHN의 extra 데이터는 사용하지 않는다.
    print("\n[4/4] SVHN 테스트 데이터 로딩")
    svhn_test = SVHN(
        root=str(raw_dir),
        split="test",
        download=True,
    )

    # 다른 코드에서도 데이터셋을 사용할 수 있도록 딕셔너리로 묶는다.
    datasets = {
        "cifar10": {
            "train": cifar10_train,
            "test": cifar10_test,
        },
        "svhn": {
            "train": svhn_train,
            "test": svhn_test,
        },
    }

    # 출력 순서는 cifar10 train/test 다음 svhn train/test이다.
    # 이 출력은 로딩 확인용이며 파일 기반 검증을 대신하지 않는다.
    # 각 데이터셋의 개수와 첫 번째 샘플을 확인한다.
    print("\n========== 로딩 결과 ==========")

    for dataset_name, splits in datasets.items():
        for split_name, dataset in splits.items():
            image, label = dataset[0]

            print(
                f"{dataset_name} / {split_name}: "
                f"{len(dataset):,}장, "
                f"이미지 크기={image.size}, "
                f"첫 번째 라벨={label}"
            )

    print(f"\n원본 데이터 저장 위치: {raw_dir}")

    # 불러온 데이터셋을 호출한 쪽으로 반환한다.
    return datasets


# 이 파일을 직접 실행했을 때만 다운로드·로딩 함수를 실행한다.
# 다른 파일에서 import할 때는 자동으로 실행되지 않는다.
if __name__ == "__main__":
    datasets = load_datasets()
