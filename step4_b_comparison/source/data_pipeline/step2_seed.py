"""기존 Step 1 코드를 재사용해 다른 시드를 별도 폴더에 생성·독립 검증한다.

원본 다운로드와 기존 data/ 변경을 하지 않는다. 기존 verifier의 seed 21 고정
제약을 우회하여 성공으로 표시하는 대신, 각 자식 프로세스에 seed를 명시한다.
이 새 진입점의 기록은 기존 dataset_manifest.json과 구분한다.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from contracts.step2 import (
    ProjectError, emit_progress, ensure_new_files, file_sha256, make_result,
    prepare_output_dir, validate_config, write_json,
)

CSV_NAMES = [
    "manifests/split_manifest.csv", "labeled/train_labels.csv",
    "labeled/validation_labels.csv", "labeled/public_test_labels.csv",
    "holdout/holdout_inputs.csv", "holdout/holdout_labels.csv", "forget_requests.csv",
]

# 원본 함수는 변경하지 않는다. import 때 계산되는 모든 관련 경로와 SEED를
# 독립 프로세스에서 명시하므로 다른 작업의 모듈 전역 상태를 오염시키지 않는다.
RUNNER = r'''
import importlib, sys
from pathlib import Path
pipeline, output, raw, seed, name = sys.argv[1:]
sys.path.insert(0, pipeline)
m = importlib.import_module(name)
m.DATA_DIR = Path(output)
if hasattr(m, "RAW_DIR"): m.RAW_DIR = Path(raw)
if name == "split_dataset": m.SEED = int(seed)
if name == "create_episode":
    m.TRAIN_PATH = m.DATA_DIR / "labeled/train_labels.csv"
    m.MANIFEST_PATH = m.DATA_DIR / "manifests/split_manifest.csv"
    m.OUTPUT_PATH = m.DATA_DIR / "forget_requests.csv"
m.main()
'''


def prepare_seed_data(config, inputs, output_dir, on_progress=None):
    """inputs.data_dir의 raw를 재사용하여 두 데이터셋을 함께 생성한다.

    output_dir가 비어 있어야 한다. 임시 생성 결과와 별도 프로세스로 한 번 더
    생성한 CSV 7개·PNG 1,000개를 비교한 뒤 provenance JSON을 쓴다.
    """
    started = time.perf_counter()
    config = validate_config(config, "prepare_data")
    if config.get("source_profile", "pipeline_v1") != "pipeline_v1":
        raise ProjectError("INVALID_CONFIG", "seed-data는 pipeline_v1 생성기입니다. LSY export는 prepare로 읽으세요")
    if not isinstance(inputs, dict) or not inputs.get("data_dir"):
        raise ProjectError("INVALID_CONFIG", "inputs.data_dir에 기존 Step 1 데이터 루트를 지정하세요")
    source_data = Path(inputs["data_dir"]).resolve()
    raw = source_data / "raw"
    if not raw.is_dir():
        raise ProjectError("NOT_FOUND", "기존 raw 디렉터리가 없습니다. 이 작업은 다운로드하지 않습니다")
    output = Path(output_dir).resolve()
    if output == source_data or output == raw or output.is_relative_to(raw):
        raise ProjectError("CONFLICT", "기존 데이터 루트/원본 안에는 생성할 수 없습니다")
    if output.exists() and not output.is_dir():
        raise ProjectError("CONFLICT", "새 시드 출력 경로가 디렉터리가 아닙니다")
    if output.exists() and any(output.iterdir()):
        raise ProjectError("CONFLICT", "새 시드 출력 폴더가 비어 있지 않습니다")
    output = prepare_output_dir(output)
    ensure_new_files(output, CSV_NAMES + ["step2_seed_record.json"])
    pipeline = Path(__file__).resolve().parent
    seed = config["seed"]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    modules = ("split_dataset", "create_episode", "validate_labels", "validate_requests")

    def generate(root, label):
        for number, name in enumerate(modules, 1):
            emit_progress(on_progress, label + ":" + name, number, len(modules), "script")
            result = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", "-c", RUNNER,
                 str(pipeline), str(root), str(raw), str(seed), name],
                env=env, capture_output=True,
            )
            if result.returncode:
                raise ProjectError("RUN_FAILED", "시드 데이터 생성/검증에 실패했습니다", {
                    "module": name, "returncode": result.returncode,
                    "traceback": result.stderr.decode("utf-8", errors="replace")[-6000:],
                })

    generate(output, "generate")
    with tempfile.TemporaryDirectory(prefix="a_step2_seed_check_", dir=output.parent) as temporary:
        repeated = Path(temporary)
        generate(repeated, "independent")
        for name in CSV_NAMES:
            if file_sha256(output / name) != file_sha256(repeated / name):
                raise ProjectError("VALIDATION_FAILED", "시드 CSV 독립 재생성이 다릅니다", {"path": name})
        images = sorted((output / "holdout/inputs").glob("*.png"))
        repeated_images = sorted((repeated / "holdout/inputs").glob("*.png"))
        if len(images) != 1000 or [p.name for p in images] != [p.name for p in repeated_images]:
            raise ProjectError("VALIDATION_FAILED", "시드 Holdout 이미지 목록이 다릅니다")
        for first, second in zip(images, repeated_images):
            if file_sha256(first) != file_sha256(second):
                raise ProjectError("VALIDATION_FAILED", "시드 Holdout PNG가 다릅니다", {"path": first.name})
    # raw 자체의 파일 해시는 재사용하는 기존 Manifest를 함께 보존해 추적한다.
    # 이 기록을 기존 Step 1 verifier가 읽을 dataset_manifest.json으로 위장하지 않는다.
    source_manifest = source_data / "manifests/dataset_manifest.json"
    source_record = {"path": str(source_manifest), "sha256": file_sha256(source_manifest)} if source_manifest.is_file() else None
    record = {
        "schema_version": "1.1", "run_mode": config["run_mode"], "seed": seed,
        "datasets": ["cifar10", "svhn"], "source_data_dir": str(source_data),
        "source_dataset_manifest": source_record,
        "independent_reproduction": {"csv_count": 7, "png_count": 1000, "status": "pass"},
        "source_code_sha256": {name + ".py": file_sha256(pipeline / (name + ".py")) for name in modules},
        "output_sha256": {name: file_sha256(output / name) for name in CSV_NAMES},
        "raw_provenance_note": "Source manifest reference is recorded; no claim of revalidating all original download hashes.",
    }
    write_json(output / "step2_seed_record.json", record)
    return make_result([
        {"kind": "seed_data", "path": name} for name in CSV_NAMES
    ] + [{"kind": "verification", "path": "step2_seed_record.json"}], time.perf_counter() - started,
        metadata={"seed": seed, "csv_count": 7, "png_count": 1000, "run_mode": config["run_mode"]})
