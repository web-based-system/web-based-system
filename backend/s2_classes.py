"""S2 (Class-Concentrated) 삭제 요청을 클래스 0~9 아무거나로 만들 수 있게 합니다.

data_pipeline/create_episode.py 의 S2 는 클래스 3 에서 500장으로 고정되어 있습니다.
팀 파이프라인 코드와 산출물(forget_requests.csv)은 그대로 두고, 클래스 3 이 아닌 S2 만
이 파일이 같은 규칙으로 뽑아 따로 저장합니다.

- 클래스 3 : 지금까지와 같습니다. 요청 ID cifar10_seed21_S2, Episode 는 forget_requests.csv
- 다른 클래스 : 요청 ID cifar10_seed21_S2_c0 처럼 뒤에 _c{클래스} 를 붙이고,
  Episode 는 artifacts/deletion_requests/{요청 ID}.csv 에 forget_requests.csv 와 같은 열로 저장
- 선택 규칙은 create_episode.select_episode 와 같습니다 (random.Random(seed), 클래스 0~9 순서,
  정렬한 후보에서 rng.sample). 그래서 대상 클래스를 3 으로 주면 create_episode.py 와 같은 500장이 나옵니다.

Flask 없이 동작하는 순수 계산 코드입니다.
"""

import csv
import random
from pathlib import Path

PIPELINE_TARGET_CLASS = 3  # create_episode.py 가 고정한 S2 대상 클래스
EPISODE_SIZE = 500
NUM_CLASSES = 10
OUT_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "deletion_requests"
FIELDS = ["request_id", "dataset", "seed", "scenario", "sample_id"]


def is_extra(scenario, target_class):
    """create_episode.py 산출물에 없는 (클래스 3 이 아닌) S2 인가."""
    return scenario == "S2" and target_class != PIPELINE_TARGET_CLASS


def request_id(dataset_id, seed, scenario, target_class=None):
    """삭제 요청 ID. 클래스 3 의 S2 와 S1 은 create_episode.py 규칙 그대로입니다."""
    base = f"{dataset_id}_seed{seed}_{scenario}"
    return f"{base}_c{target_class}" if is_extra(scenario, target_class) else base


def is_extra_id(deletion_request_id):
    """요청 ID 가 이 파일이 만든 S2 (…_S2_c{k}) 인가."""
    head, sep, tail = deletion_request_id.rpartition("_S2_c")
    return bool(sep) and tail.isdigit()


def csv_path(deletion_request_id):
    return OUT_DIR / f"{deletion_request_id}.csv"


def select_episode(train_rows, seed, target_class):
    """create_episode.select_episode 의 S2 와 같은 규칙으로 대상 클래스에서 500장을 뽑습니다."""
    rng = random.Random(seed)
    episode = set()
    for class_id in range(NUM_CLASSES):
        candidates = sorted(r["sample_id"] for r in train_rows if int(r["label"]) == class_id)
        count = EPISODE_SIZE if class_id == target_class else 0
        episode.update(rng.sample(candidates, count))
    return episode


def ensure_episode(train_rows, dataset_id, seed, target_class):
    """Episode CSV 가 없으면 만들고, 그 경로를 돌려줍니다 (있으면 덮어쓰지 않습니다)."""
    rid = request_id(dataset_id, seed, "S2", target_class)
    path = csv_path(rid)
    if path.is_file():
        return path
    episode = select_episode(train_rows, seed, target_class)
    if len(episode) != EPISODE_SIZE:
        raise ValueError(f"클래스 {target_class} 의 Train 이 {EPISODE_SIZE}장보다 적습니다")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for sample_id in sorted(episode):
            writer.writerow({"request_id": rid, "dataset": dataset_id, "seed": seed,
                             "scenario": "S2", "sample_id": sample_id})
    tmp.replace(path)
    return path


def episode_ids(deletion_request_id):
    """이 파일이 저장한 Episode sample_id 목록 (정렬)."""
    path = csv_path(deletion_request_id)
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return sorted(r["sample_id"] for r in csv.DictReader(f))
