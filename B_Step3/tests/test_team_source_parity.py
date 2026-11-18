"""동봉한 팀 원본과 수정 배치 생성기의 선택·순서가 같은지 확인한다."""
import ast
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_pipeline.step3_schedule import make_batches


@pytest.mark.parametrize("seed", [21, 42])
def test_batch_selection_matches_pinned_team_source(seed):
    tree = ast.parse((ROOT / "vendor/team_main/backend/history.py").read_text(encoding="utf-8"))
    original = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "make_batches")
    space = {"np": np}
    exec(compile(ast.Module(body=[original], type_ignores=[]), "pinned_team_make_batches", "exec"), space)
    base = [f"cifar10_v1_train_{index:06d}" for index in range(9500)]
    episode = [f"cifar10_v1_train_{index:06d}" for index in range(9500, 10000)]
    original_batches = space["make_batches"](base, episode, seed, {"batch_size": 50, "core_batches": 160,
                                                                 "fill_batches": 40, "episode_repeat": 4, "ft_steps": 50})
    actual = make_batches(base, episode, seed)
    assert set(actual) == set(original_batches)
    for name, expected in original_batches.items():
        assert actual[name] == expected.tolist()
