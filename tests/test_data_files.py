"""명세서 3·4·16장 데이터 파일 검사 (실제 분할 산출물. 없으면 건너뜀).

  분할 간 중복 0 · 분할 크기 · Holdout 입력/정답 ID 대응 · 정답 열 분리 · Base/Episode 정확성 ·
  dataset_manifest.json 해시 · 같은 시드 분할 재생성(slow) · 학습 코드가 Holdout 정답을 읽지 않음
"""
import csv
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

import pytest

from conftest import ROOT, data_dirs

DIRS = data_dirs()
needs_data = pytest.mark.skipif(not DIRS, reason="분할 산출물이 없습니다 (POST /api/splits/generate 또는 split_dataset.py)")


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@needs_data
@pytest.mark.parametrize("d", DIRS, ids=lambda d: d.name)
def test_split_sizes_and_no_overlap(d):
    rows = read(d / "manifests" / "split_manifest.csv")
    seen = Counter(r["sample_id"] for r in rows)
    assert max(seen.values()) == 1  # 분할 간 중복 ID 0
    counts = Counter((r["dataset"], r["split"]) for r in rows)
    for ds in ("cifar10", "svhn"):
        assert counts[(ds, "train")] == 10000 and counts[(ds, "validation")] == 2000
        assert counts[(ds, "public_test")] == 2000 and counts[(ds, "holdout")] == 500
    assert not {"label", "true_label"} & set(rows[0])  # 분할 명단에는 정답 열이 없음


@needs_data
@pytest.mark.parametrize("d", DIRS, ids=lambda d: d.name)
def test_holdout_inputs_and_labels_are_separate_and_match(d):
    inputs = read(d / "holdout" / "holdout_inputs.csv")
    labels = read(d / "holdout" / "holdout_labels.csv")
    assert set(inputs[0]) == {"sample_id", "input_path"}  # 입력 파일에는 ID·경로만
    assert {r["sample_id"] for r in inputs} == {r["sample_id"] for r in labels}
    assert all((d / r["input_path"]).is_file() for r in inputs)


@needs_data
@pytest.mark.parametrize("d", DIRS, ids=lambda d: d.name)
def test_base_episode_requests(d):
    train = read(d / "labeled" / "train_labels.csv")
    reqs = {}
    for r in read(d / "forget_requests.csv"):
        reqs.setdefault(r["request_id"], []).append(r)
    assert len(reqs) == 4
    for rid, rows in reqs.items():
        ds = rows[0]["dataset"]
        ds_train = {r["sample_id"]: int(r["label"]) for r in train if r["dataset"] == ds}
        ep = [r["sample_id"] for r in rows]
        assert len(ep) == len(set(ep)) == 500
        assert set(ep) <= set(ds_train)  # Base = Train − Episode → 합집합은 Train, 중복 0
        cls = Counter(ds_train[s] for s in ep)
        if rows[0]["scenario"] == "S1":
            assert set(cls.values()) == {50} and len(cls) == 10
        else:
            assert cls == {3: 500}


@needs_data
@pytest.mark.parametrize("d", DIRS, ids=lambda d: d.name)
def test_dataset_manifest_hashes(d):
    path = d / "manifests" / "dataset_manifest.json"
    if not path.is_file():
        pytest.skip("dataset_manifest.json 이 아직 없습니다 (분할 API 또는 record_dataset.py 가 만듦)")
    m = json.loads(path.read_text(encoding="utf-8"))
    for rec in m["files"]["data"]:
        assert sha(ROOT / rec["path"]) == rec["sha256"], rec["path"]
    assert m["configuration"]["seed"] in (21, 42)


@pytest.mark.slow
@needs_data
def test_same_seed_regenerates_identical_split():
    """같은 시드로 임시 폴더에 다시 만들면 분할·정답·삭제 요청 파일이 바이트 단위로 같아야 합니다."""
    import create_episode
    import split_dataset

    d = DIRS[0]
    seed = int(read(d / "manifests" / "split_manifest.csv")[0]["seed"])
    saved_s = (split_dataset.DATA_DIR, split_dataset.SEED)
    saved_e = (create_episode.DATA_DIR, create_episode.TRAIN_PATH, create_episode.MANIFEST_PATH,
               create_episode.OUTPUT_PATH)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        try:
            split_dataset.DATA_DIR, split_dataset.SEED = tmp, seed
            split_dataset.main()
            create_episode.DATA_DIR = tmp
            create_episode.TRAIN_PATH = tmp / "labeled" / "train_labels.csv"
            create_episode.MANIFEST_PATH = tmp / "manifests" / "split_manifest.csv"
            create_episode.OUTPUT_PATH = tmp / "forget_requests.csv"
            create_episode.main()
        finally:
            split_dataset.DATA_DIR, split_dataset.SEED = saved_s
            (create_episode.DATA_DIR, create_episode.TRAIN_PATH, create_episode.MANIFEST_PATH,
             create_episode.OUTPUT_PATH) = saved_e
        for rel in ("manifests/split_manifest.csv", "labeled/train_labels.csv", "labeled/validation_labels.csv",
                    "labeled/public_test_labels.csv", "holdout/holdout_inputs.csv", "holdout/holdout_labels.csv",
                    "forget_requests.csv"):
            assert sha(tmp / rel) == sha(d / rel), rel


def test_training_code_never_reads_holdout_labels():
    """holdout_labels.csv 는 최종 평가(holdout_api 의 채점)·내보내기·데이터 준비 코드에서만 나와야 합니다 (명세서 3.2)."""
    # app.py: 분할 요약의 클래스 개수만 (모델 입력 아님) · holdout_api.py: 채점 단계 · export_api.py: 확인 후 내보내기
    # holdout_files_api.py: 정답 파일 올리기·교체(관리) · holdout_extra_api.py: 최종 평가가 끝난 뒤 Holdout 기준 MIA
    allowed = {"holdout_api.py", "export_api.py", "app.py", "holdout_files_api.py", "holdout_extra_api.py"}
    for p in (ROOT / "backend").glob("*.py"):
        if "holdout_labels" in p.read_text(encoding="utf-8"):
            assert p.name in allowed, p.name
    for name in ("cnn.py", "history.py", "improve.py", "m4.py", "memory_bank.py", "ablation.py"):
        assert "holdout" not in (ROOT / "backend" / name).read_text(encoding="utf-8").lower(), name
