
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"

sys.path.insert(0, str(BACKEND))

from history import (
    DEFAULT_CONFIG,
    CHECKPOINT_STEPS,
    SCHEDULES,
    REFERENCE_OF,
    make_batches,
    plan,
)


def check(name, condition):
    result = "PASS" if condition else "FAIL"
    print(f"[{result}] {name}")
    assert condition, name


def get_function(tree, name):
    return next(
        (
            node for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == name
        ),
        None,
    )


def called_functions(node):
    names = set()

    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            func = child.func

            if isinstance(func, ast.Name):
                names.add(func.id)
            elif isinstance(func, ast.Attribute):
                names.add(func.attr)

    return names


def verify_config():
    print("\n===== 학습 설정 검증 =====")

    check(
        "Batch Size = 50",
        DEFAULT_CONFIG["batch_size"] == 50
    )
    check(
        "학습률 = 0.0003",
        DEFAULT_CONFIG["lr"] == 0.0003
    )
    check(
        "Episode 반복 횟수 = 4",
        DEFAULT_CONFIG["episode_repeat"] == 4
    )
    check(
        "총 200 Step",
        DEFAULT_CONFIG["core_batches"]
        + DEFAULT_CONFIG["fill_batches"] == 200
    )
    check(
        "Checkpoint 저장 시점",
        tuple(CHECKPOINT_STEPS) == (0, 40, 100, 160, 200)
    )


def verify_schedule():
    print("\n===== 학습 조건 검증 =====")

    expected = {
        "early": ("E", "B_core"),
        "late": ("B_core", "E"),
        "r_early": ("B_fill", "B_core"),
        "r_late": ("B_core", "B_fill"),
    }

    check("학습 일정 구성", SCHEDULES == expected)

    check(
        "Reference 대응 관계",
        REFERENCE_OF == {
            "early": "r_early",
            "late": "r_late",
        }
    )

    # 실제 학습 순서 생성 함수도 확인
    base_ids = [f"base_{i}" for i in range(9500)]
    episode_ids = [f"episode_{i}" for i in range(500)]

    batches = make_batches(
        base_ids,
        episode_ids,
        42,
        DEFAULT_CONFIG.copy(),
    )

    for condition in expected:
        steps = plan(condition, batches)

        check(
            f"{condition}: 200 Step",
            len(steps) == 200
        )


def verify_code_structure():
    print("\n===== 학습 코드 구조 검증 =====")

    source = (BACKEND / "history.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)

    start_fn = get_function(tree, "start_from_base")
    train_fn = get_function(tree, "train_steps")
    run_fn = get_function(tree, "run_condition")
    save_fn = get_function(tree, "save_checkpoint")
    load_fn = get_function(tree, "load_checkpoint")

    check(
        "필수 학습 함수 존재",
        all(fn is not None for fn in (
            start_fn, train_fn, run_fn, save_fn, load_fn
        ))
    )

    check(
        "Base 모델 로딩 함수 호출",
        "load_model" in called_functions(start_fn)
    )

    check(
        "Adam Optimizer 초기화",
        "Adam" in called_functions(start_fn)
    )

    check(
        "학습 Step 실행",
        "train_steps" in called_functions(run_fn)
    )

    check(
        "Checkpoint 저장 함수 호출",
        "save_checkpoint" in called_functions(run_fn)
    )

    check(
        "Checkpoint 복원 함수 호출",
        "load_state_dict" in called_functions(load_fn)
    )

    # 저장 딕셔너리의 키를 정적 분석
    saved_keys = set()

    for node in ast.walk(save_fn):
        if isinstance(node, ast.Dict):
            for key in node.keys:
                if isinstance(key, ast.Constant):
                    if isinstance(key.value, str):
                        saved_keys.add(key.value)

    required = {
        "model",
        "optimizer",
        "torch_rng",
        "numpy_rng",
        "condition",
        "step",
        "batch_sets",
    }

    check(
        "Checkpoint 필수 필드 포함",
        required <= saved_keys
    )


def main():
    verify_config()
    verify_schedule()
    verify_code_structure()

    print("\n모든 학습 설정 및 코드 구조 검증 통과!")


if __name__ == "__main__":
    main()
