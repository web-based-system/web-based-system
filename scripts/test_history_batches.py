import sys
from pathlib import Path
from collections import Counter

# 프로젝트 최상위 디렉터리
ROOT = Path(__file__).resolve().parent.parent

# backend 디렉터리를 모듈 검색 경로에 추가
sys.path.insert(0, str(ROOT / "backend"))

from history import DEFAULT_CONFIG, make_batches, plan

# 1. 테스트용 이미지 ID 생성
base_ids = [f"base_{i:05d}" for i in range(9500)]
episode_ids = [f"episode_{i:05d}" for i in range(500)]

config = DEFAULT_CONFIG.copy()
seed = 42


# 2. 기존 함수로 배치 생성
batches = make_batches(base_ids, episode_ids, seed, config)


# 3. 검증 함수
def check(name, condition):
    result = "PASS" if condition else "FAIL"
    print(f"[{result}] {name}")
    assert condition, f"{name} 검증 실패"


# 4. 배치 개수 검증
print("\n=== 배치 개수 검증 ===")

expected = {
    "B_core": 160,
    "B_fill": 40,
    "E": 40,
    "retain": 50,
}

for name, count in expected.items():
    check(f"{name} 배치 수", len(batches[name]) == count)
    check(f"{name} 배치 크기", batches[name].shape[1] == 50)


# 5. Early/Late 학습 순서 검증
print("\n=== 학습 순서 검증 ===")

early = plan("early", batches)
late = plan("late", batches)

check("Early 200 Step", len(early) == 200)
check("Late 200 Step", len(late) == 200)

check(
    "Early 첫 40 Step = Episode",
    all(name == "E" for name, _ in early[:40])
)

check(
    "Late 마지막 40 Step = Episode",
    all(name == "E" for name, _ in late[160:])
)


# 6. Episode 이미지 사용 횟수 검증
print("\n=== Episode 사용 횟수 검증 ===")

for condition in ("early", "late"):
    steps = plan(condition, batches)

    counts = Counter(
        str(sample_id)
        for _, ids in steps
        for sample_id in ids
        if str(sample_id) in set(episode_ids)
    )

    check(
        f"{condition}: Episode 500장 각각 4회",
        len(counts) == 500
        and all(count == 4 for count in counts.values())
    )


# 7. Reference에서 Episode 미사용 확인
print("\n=== Reference 검증 ===")

episode_set = set(episode_ids)

for condition in ("r_early", "r_late"):
    used = [
        str(sample_id)
        for _, ids in plan(condition, batches)
        for sample_id in ids
        if str(sample_id) in episode_set
    ]

    check(f"{condition}: Episode 사용 0회", len(used) == 0)


# 8. 동일 시드 재현성 확인
print("\n=== 재현성 검증 ===")

batches_again = make_batches(
    base_ids, episode_ids, seed, config
)

check(
    "동일 시드에서 배치 일치",
    all(
        (batches[name] == batches_again[name]).all()
        for name in batches
    )
)

print("\n모든 검증 통과!")
