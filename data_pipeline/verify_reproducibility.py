import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"


def calculate_sha256(path):
    """파일을 조금씩 읽어 SHA-256 해시를 계산한다."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def check_recorded_files():
    """기록 당시와 현재 파일이 같은지 먼저 검사한다."""

    manifest_path = (
        DATA_DIR / "manifests" / "dataset_manifest.json"
    )

    if not manifest_path.is_file():
        raise FileNotFoundError(
            "먼저 record_dataset.py를 실행하세요."
        )

    with manifest_path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    seed = manifest.get("configuration", {}).get("seed")
    if type(seed) is not int or seed not in (21, 42):
        raise ValueError("기록된 분할 시드는 정수 21 또는 42여야 합니다.")

    # 원본·CSV·이미지·코드가 기록 후 바뀌지 않았는지 검사한다.
    for records in manifest["files"].values():
        for record in records:
            path = PROJECT_DIR / record["path"]

            if not path.is_file():
                raise FileNotFoundError(
                    f"기록된 파일이 없습니다: {path}"
                )

            if calculate_sha256(path) != record["sha256"]:
                raise ValueError(
                    f"기록 이후 변경된 파일: {record['path']}\n"
                    "변경 이유를 확인한 뒤 실험 기록을 갱신하세요."
                )

    print("[1/3] 기록된 원본·데이터·코드 해시: 일치", flush=True)
    return seed


def run_script(module_name, temporary_project, seed):
    """별도 Python 프로세스로 기존 코드를 실행한다."""
    if type(seed) is not int or seed not in (21, 42):
        raise ValueError("재현 시드는 정수 21 또는 42여야 합니다.")

    # 원래 프로젝트의 코드를 그대로 불러오되,
    # 출력 위치만 임시 프로젝트로 변경한다.
    #
    # 원본 데이터는 기존 data/raw를 사용하므로
    # 다운로드하거나 큰 원본 파일을 복사하지 않는다.
    runner = """
import importlib
import sys
from pathlib import Path

project_dir = Path(sys.argv[1])
temporary_project = Path(sys.argv[2])
module_name = sys.argv[3]
seed = int(sys.argv[4])

sys.path.insert(0, str(project_dir / "data_pipeline"))
module = importlib.import_module(module_name)

module.PROJECT_DIR = temporary_project
module.DATA_DIR = temporary_project / "data"

if module_name in ("split_dataset", "validate_labels"):
    module.RAW_DIR = project_dir / "data" / "raw"

if module_name == "split_dataset":
    # Reproduce the recorded seed rather than the script's development default.
    module.SEED = seed

if module_name == "create_episode":
    module.TRAIN_PATH = (
        module.DATA_DIR / "labeled" / "train_labels.csv"
    )
    module.MANIFEST_PATH = (
        module.DATA_DIR / "manifests" / "split_manifest.csv"
    )
    module.OUTPUT_PATH = (
        module.DATA_DIR / "forget_requests.csv"
    )

module.main()
"""

    print(f"\n재실행: {module_name}.py", flush=True)

    # 현재 가상환경의 Python을 사용한다.
    # 코드에서 오류가 발생하면 즉시 중단한다.
    subprocess.run(
        [
            sys.executable,
            "-c",
            runner,
            str(PROJECT_DIR),
            str(temporary_project),
            module_name,
            str(seed),
        ],
        cwd=str(temporary_project),
        check=True,
    )


def compare_files(temporary_data):
    """기존 결과와 독립 재생성 결과를 파일 단위로 비교한다."""

    csv_paths = [
        "manifests/split_manifest.csv",
        "labeled/train_labels.csv",
        "labeled/validation_labels.csv",
        "labeled/public_test_labels.csv",
        "holdout/holdout_inputs.csv",
        "holdout/holdout_labels.csv",
        "forget_requests.csv",
    ]

    # CSV 7개의 내용이 바이트 단위로 같은지 확인한다.
    for relative_path in csv_paths:
        original = DATA_DIR / relative_path
        recreated = temporary_data / relative_path

        if not original.is_file() or not recreated.is_file():
            raise FileNotFoundError(
                f"비교할 파일이 없습니다: {relative_path}"
            )

        if calculate_sha256(original) != calculate_sha256(recreated):
            raise ValueError(
                f"독립 재현성 불일치: {relative_path}"
            )

    # Holdout 이미지의 파일 목록도 같아야 한다.
    original_images = {
        path.relative_to(DATA_DIR).as_posix()
        for path in (DATA_DIR / "holdout" / "inputs").glob("*.png")
    }
    recreated_images = {
        path.relative_to(temporary_data).as_posix()
        for path in (
            temporary_data / "holdout" / "inputs"
        ).glob("*.png")
    }

    if (
        len(original_images) != 1000
        or original_images != recreated_images
    ):
        raise ValueError("Holdout 이미지 목록이 다릅니다.")

    # 파일명뿐 아니라 실제 이미지 파일 내용도 비교한다.
    for relative_path in sorted(original_images):
        if (
            calculate_sha256(DATA_DIR / relative_path)
            != calculate_sha256(temporary_data / relative_path)
        ):
            raise ValueError(
                f"Holdout 이미지 불일치: {relative_path}"
            )

    print("\n[3/3] 기존 결과와 독립 재생성 결과 비교", flush=True)
    print("CSV 7개: 모두 일치", flush=True)
    print("Holdout 이미지 1,000개: 모두 일치", flush=True)


def main():
    # 재실행에 필요한 기존 코드가 있는지 확인한다.
    modules = (
        "split_dataset",
        "create_episode",
        "validate_labels",
        "validate_requests",
    )

    for module_name in modules:
        path = PROJECT_DIR / "data_pipeline" / f"{module_name}.py"

        if not path.is_file():
            raise FileNotFoundError(f"코드 파일이 없습니다: {path}")

    if not RAW_DIR.is_dir():
        raise FileNotFoundError("data/raw 폴더가 없습니다.")

    print("기록된 파일 해시를 확인합니다.", flush=True)
    recorded_seed = check_recorded_files()

    # 임시 폴더를 사용해 기존 분할·정답·삭제 요청을 보호한다.
    # 검증 종료 후 임시로 생성한 파일은 자동으로 정리된다.
    with tempfile.TemporaryDirectory(
        prefix="project6_reproduction_"
    ) as temporary_directory:
        temporary_project = Path(temporary_directory)

        print(
            "\n[2/3] 별도 프로세스에서 데이터 결과를 재생성합니다.",
            flush=True,
        )

        # load_dataset.py는 실행하지 않는다.
        # 이미 받은 원본을 사용해 분할부터 재실행한다.
        for module_name in modules:
            run_script(module_name, temporary_project, recorded_seed)

        compare_files(temporary_project / "data")

    print("\n독립 재현성 검증: 통과", flush=True)
    print("기존 데이터 파일은 변경하지 않았습니다.", flush=True)


if __name__ == "__main__":
    main()
