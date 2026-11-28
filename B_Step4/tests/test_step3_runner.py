"""Colab 호출 인자, 작업 재사용과 변경 탐지를 검사한다."""
import ast
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from contracts.step2 import ProjectError
from scripts.reproduce import ConditionRun, summarize


def _run(tmp_path):
    config = {"schema_version": "1.1", "run_mode": "mock", "dataset_id": "cifar10",
              "dataset_version": "v1", "seed": 21, "scenario": "S1", "device": "cpu"}
    source = {"checkpoint_sha256": "a" * 64, "preparation_sha256": "b" * 64}
    return ConditionRun(tmp_path / "mock_outputs", "cifar10_seed21_S1", config, source)


def test_resume_hash_validation_and_input_tampering(tmp_path):
    run = _run(tmp_path)
    source = tmp_path / "source.json"
    source.write_text("{}", encoding="utf-8")
    calls = []

    def action(config, inputs, output, callback):
        calls.append(config)
        (output / "value.json").write_text("{}", encoding="utf-8")
        return {"artifacts": [{"kind": "fixture", "path": "value.json"}], "cost": {}, "metadata": {}}

    first, _ = run.job("fixture", run.config, {"source": source}, action)
    second, _ = run.job("fixture", run.config, {"source": source}, action)
    assert first == second and len(calls) == 1
    (first / "value.json").write_text('{"changed":true}', encoding="utf-8")
    with pytest.raises(ProjectError):
        run.job("fixture", run.config, {"source": source}, action)


def test_verification_index_mutation_does_not_invalidate_itself(tmp_path):
    run = _run(tmp_path)
    calls = []

    def action(config, inputs, output, callback):
        calls.append(config)
        return {"artifacts": [], "cost": {}, "metadata": {"b_step3_status": "MOCK_VALIDATED"}}

    config = {**run.config, "operation": "evaluate"}
    first, _ = run.job("verification", config, {"condition_index": run.path}, action)
    run.index["status"] = "MOCK_VALIDATED"
    run.index["research_verified"] = False
    run.index["verification_report"] = "mock_evidence"
    run.save()
    second, _ = run.job("verification", config, {"condition_index": run.path}, action)
    assert first == second and len(calls) == 1


def test_notebook_all_selector_excludes_individual_arguments():
    notebook = json.loads((ROOT / "notebooks/B_Step3_Colab.ipynb").read_text(encoding="utf-8"))
    code = next("".join(cell["source"]) for cell in notebook["cells"]
                if cell["cell_type"] == "code" and "def cli_args(" in "".join(cell["source"]))
    function = next(node for node in ast.parse(code).body if isinstance(node, ast.FunctionDef) and node.name == "cli_args")
    space = {"sys": sys, "SOURCE_ROOT": Path("B_Step3"), "STEP2_ROOT": Path("B_Step2"),
             "RAW_DIR": Path("raw"), "OUTPUT_ROOT": Path("artifacts"), "DATASET": "cifar10",
             "SEED": 21, "SCENARIO": "S1", "DEVICE": "cuda"}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "notebook_cli", "exec"), space)
    single = space["cli_args"]("--check-inputs")
    full = space["cli_args"]("--all", "--check-inputs")
    assert "--dataset" in single and "--seed" in single and "--scenario" in single
    assert "--all" in full and not {"--dataset", "--seed", "--scenario"}.intersection(full)


def test_mock_result_cannot_complete_research_summary(tmp_path):
    run = _run(tmp_path)
    run.index["status"] = "MOCK_VALIDATED"
    run.index["research_verified"] = False
    run.save()
    result = summarize(run.root)
    assert result["status"] == "PARTIAL" and result["passed_conditions"] == 0


def test_verification_input_snapshot_is_immutable(tmp_path, monkeypatch):
    from scripts.reproduce import verify_snapshot
    from validation import step3_verify
    from contracts.step2 import file_sha256
    run = _run(tmp_path)
    output = run.root / "exp_mock_verification"
    output.mkdir()

    def validator(config, inputs, target, on_progress):
        snapshot = Path(inputs["condition_index"])
        assert snapshot.parent.parent == run.root
        record = {"condition_index_sha256": file_sha256(snapshot)}
        (target / "verification_report.json").write_text(json.dumps(record), encoding="utf-8")
        return {"artifacts": [], "cost": {}, "metadata": {"b_step3_status": "MOCK_VALIDATED"}}

    monkeypatch.setattr(step3_verify, "verify_condition", validator)
    verify_snapshot(run.config, {"condition_index": run.path}, output)
    initial = file_sha256(output / "condition_index.json")
    run.index["status"] = "MOCK_VALIDATED"
    run.save()
    assert file_sha256(output / "condition_index.json") == initial
    assert file_sha256(run.path) != initial
