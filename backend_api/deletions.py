"""삭제 요청 만들기 (명세서 4장).

분할의 Train 10,000장을 Base 9,500장과 Episode(삭제 대상) 500장으로 나눕니다.
  S1 Balanced Random     : 클래스마다 50장씩, 총 500장
  S2 Class-Concentrated  : 한 클래스(기본 3)에서 500장. 그 클래스의 나머지 500장은 Base 에 남습니다.
seed 가 같으면 언제나 같은 Episode 가 나옵니다.
"""

import csv
import os

import numpy as np

import splits

EPISODE_SIZE = 500
SCENARIOS = {"S1": "Balanced Random", "S2": "Class-Concentrated"}

"""분할의 train_labels.csv 를 읽어 (이미지 ID 목록, 라벨 배열)을 돌려줍니다."""
#분할하기 전 train_labels.csv를 읽어 이미지 ID, 라벨 배열 등 정보를 반환하는 함수
def read_train(split_folder):
    path = os.path.join(splits.SPLIT_DIR, split_folder, "labeled", "train_labels.csv")
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r["image_id"] for r in rows], np.array([int(r["label"]) for r in rows])

# 
def folder_name(scenario, seed, target_class):
    name = f"{scenario}_seed{seed}"
    if scenario == "S2":
        name += f"_class{target_class}"
    return name

"""Base / Episode 를 나눠 파일로 저장하는 함수"""
def generate(split_folder, scenario, seed, target_class=3, num_classes=10):
    ids, labels = read_train(split_folder)
    rng = np.random.default_rng(seed)

    if scenario == "S1":
        per_class = EPISODE_SIZE // num_classes
        picked = []
        for c in range(num_classes):
            picked.extend(
                rng.choice(
                    np.flatnonzero(labels == c), size=per_class, replace=False
                ).tolist()
            )
    else:  # S2
        candidates = np.flatnonzero(labels == target_class)
        if len(candidates) < EPISODE_SIZE:
            raise ValueError(
                f"클래스 {target_class} 의 Train 이미지가 {len(candidates)}장뿐이라 500장을 뽑을 수 없습니다"
            )
        picked = rng.choice(candidates, size=EPISODE_SIZE, replace=False).tolist()

    picked = set(picked)
    episode = [(ids[i], int(labels[i])) for i in range(len(ids)) if i in picked]
    base = [(ids[i], int(labels[i])) for i in range(len(ids)) if i not in picked]

    folder = os.path.join(
        split_folder, "deletion", folder_name(scenario, seed, target_class)
    )
    root = os.path.join(splits.SPLIT_DIR, folder)
    episode_path = os.path.join(root, "episode.csv")
    splits.write_csv(episode_path, ["image_id", "label"], episode)
    splits.write_csv(os.path.join(root, "base.csv"), ["image_id", "label"], base)

    # 명세서 4장 '필수 데이터 검증'
    episode_ids = {i for i, _ in episode}
    base_ids = {i for i, _ in base}
    checks = {
        "overlap_ids": len(episode_ids & base_ids),
        "union_equals_train": (episode_ids | base_ids) == set(ids),
        "episode_is_500": len(episode) == EPISODE_SIZE,
    }

    return {
        "folder": folder,
        "episode_sha256": splits.sha256(episode_path),
        "base_count": len(base),
        "episode_count": len(episode),
        "base_class_counts": np.bincount(
            [l for _, l in base], minlength=num_classes
        ).tolist(),
        "episode_class_counts": np.bincount(
            [l for _, l in episode], minlength=num_classes
        ).tolist(),
        "checks": checks,
    }

#삭제 대상 이미지 목록 ID반환을 위한 함수
def read_episode(folder):
    """삭제 대상 이미지 목록 [{"image_id", "label"}, ...]"""
    with open(
        os.path.join(splits.SPLIT_DIR, folder, "episode.csv"), encoding="utf-8"
    ) as f:
        return [
            {"image_id": r["image_id"], "label": int(r["label"])}
            for r in csv.DictReader(f)
        ]
