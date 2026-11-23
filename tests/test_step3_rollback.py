"""M3 예측 일치 검사와 실제 상태 복원 증명의 경계를 확인한다."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from contracts.step2 import ProjectError
from evaluation.step3 import validate_rollback_predictions
from tests.test_step3_metrics import make_metric_fixture


class Step3RollbackTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="step3_rollback_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config, self.inputs, rows = make_metric_fixture(self.root)
        self.config["method"] = "M3"
        self.after = copy.deepcopy(rows["reference"])
        for row in self.after:
            row.update(self.config["after_context"])
        self.save()

    def save(self):
        Path(self.inputs["after_predictions"]).write_text(json.dumps(self.after), encoding="utf-8")

    def test_equal_predictions_pass_but_do_not_claim_state_restoration(self):
        result = validate_rollback_predictions(self.config, self.inputs, self.root / "output")
        report = json.loads((self.root / "output/validation/rollback_reference_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "pass")
        self.assertFalse(report["checkpoint_state_restoration_verified"])
        self.assertEqual(result["cost"]["gradient_updates"], 0)

    def test_changed_probability_and_different_memory_snapshot_are_rejected(self):
        for kind in ("model", "knn", "combined"):
            self.after[0][kind + "_probs"][0] += 0.0001
            self.after[0][kind + "_probs"][1] -= 0.0001
        self.save()
        with self.assertRaises(ProjectError):
            validate_rollback_predictions(self.config, self.inputs, self.root / "changed")
        self.config["after_context"]["memory_bank_id"] = "bank_other"
        with self.assertRaises(ProjectError):
            validate_rollback_predictions(self.config, self.inputs, self.root / "other_bank")

    def test_fixed_relative_and_absolute_tolerance(self):
        for row in self.after:
            for kind in ("model", "knn", "combined"):
                row[kind + "_probs"][0] += 1e-8
                row[kind + "_probs"][1] -= 1e-8
        self.save()
        validate_rollback_predictions(self.config, self.inputs, self.root / "tolerated")


if __name__ == "__main__":
    unittest.main()
