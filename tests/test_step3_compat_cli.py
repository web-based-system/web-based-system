"""새 호환 CLI가 팀 파일과 기존 A 평가 함수를 끝까지 연결하는지 검사한다."""

import contextlib
import csv
import io
import json
import unittest

from scripts.a_step3 import main
from tests import test_step3_backend as backend_fixture
from tests import test_step3_schedule_compat as schedule_fixture


class Step3CompatibilityCliTests(unittest.TestCase):
    def invoke(self, args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(args)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_backend_schedule_import_and_four_condition_log_cli(self):
        fixture = schedule_fixture.Step3ScheduleCompatibilityTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        config = fixture.root / "config.json"
        config.write_text(json.dumps(fixture.config), encoding="utf-8")
        output = fixture.root / "cli_schedule"
        code, _, error = self.invoke(["import-backend-schedule", "--config", str(config),
            "--preparation-dir", str(fixture.prepared), "--output-dir", str(output),
            "--batches", str(fixture.bank_file), "--schedule-profile", "backend_history_numpy_v1"])
        self.assertEqual(code, 0, error)
        exposure = fixture.root / "exposure.csv"
        with exposure.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=schedule_fixture.FIELDS)
            writer.writeheader()
            writer.writerows(fixture.exposure_rows())
        validation = fixture.root / "cli_log"
        code, _, error = self.invoke(["validate-exposure", "--config", str(config),
            "--preparation-dir", str(fixture.prepared), "--output-dir", str(validation),
            "--schedule", str(output / "schedules/batch_schedule.json"),
            "--exposure-log", str(exposure), "--schedule-name", "r_early",
            "--schedule-profile", "backend_history_numpy_v1", "--exposure-profile", "backend_history_v1"])
        self.assertEqual(code, 0, error)
        report = json.loads((validation / "schedules/exposure_validation.json").read_text(encoding="utf-8"))
        self.assertEqual(report["schedule_name"], "reference_early")
        self.assertFalse(report["training_execution_provenance_verified"])

    def test_saved_experiment_import_mia_and_subset_evaluation_cli(self):
        fixture = backend_fixture.Step3BackendTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        config = fixture.root / "config.json"
        config.write_text(json.dumps(fixture.config), encoding="utf-8")
        common = ["--config", str(config), "--preparation-dir", str(fixture.prepared_path)]
        converted = fixture.root / "cli_converted"
        code, _, error = self.invoke(["import-backend", *common, "--experiment-dir", str(fixture.source),
                                     "--output-dir", str(converted)])
        self.assertEqual(code, 0, error)
        mia = fixture.root / "cli_mia"
        code, _, error = self.invoke(["prepare-mia", *common, "--output-dir", str(mia)])
        self.assertEqual(code, 0, error)
        output = fixture.root / "cli_subset"
        code, _, error = self.invoke(["evaluate-backend", *common, "--experiment-dir", str(fixture.source),
            "--mia-samples", str(mia / "mia/mia_samples.json"), "--output-dir", str(output)])
        self.assertEqual(code, 0, error)
        report = json.loads((output / "backend_subset_evaluation_report.json").read_text(encoding="utf-8"))
        self.assertFalse(report["formal_step3_completion"])
        self.assertEqual(report["scope"], "backend_saved_subset")
        with (output / "metrics/metrics.csv").open(encoding="utf-8", newline="") as stream:
            groups = {row["eval_set"] for row in csv.DictReader(stream)}
        self.assertIn("retain_bank", groups)
        self.assertNotIn("retain", groups)


if __name__ == "__main__":
    unittest.main()
