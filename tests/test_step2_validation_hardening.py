"""M1 입력 증거의 누락/변경과 비유한 checkpoint를 통과시키지 않는다."""

from collections import Counter
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest

from contracts.step2 import ProjectError
from evaluation.step2_validation import (
    compare_state_dicts, validate_m1, validate_memory_bank, validate_prediction_records,
)
from tests import test_step2_validation as fixture


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
class Step2ValidationHardeningTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        self.before, self.selection = fixture.bank_fixture()
        self.after = copy.deepcopy(self.before)
        self.after["bank_id"] = "bank_retained_hardening"
        self.after["entries"] = [row for row in self.after["entries"] if row["role"] == "base"]
        self.before_rows = fixture.predictions(self.before)
        self.after_rows = fixture.predictions(self.after)
        self.query_id = "query_demo_1"
        self.queries = {self.query_id: fixture.feature(3)}
        self.state = {"layer.weight": torch.tensor([[0.0, 1.0]]), "counter": torch.tensor(0)}

    def run_m1(self, **overrides):
        values = dict(before_bank=self.before, after_bank=self.after, selection_rows=self.selection,
                      before_predictions=self.before_rows, after_predictions=self.after_rows,
                      before_checkpoint=self.state, after_checkpoint=self.state, config=fixture.MOCK_CONFIG)
        values.update(overrides)
        return validate_m1(**values)

    def test_legacy_call_keeps_limited_scope_and_queries_are_not_invented(self):
        report = self.run_m1()
        self.assertFalse(report["nearest_neighbors_recomputed"])
        self.assertIsNone(report["query_features_unchanged"])
        self.assertIsNone(report["query_feature_atol"])
        self.assertTrue(report["team_neighbor_policy_compatible"])

    def test_two_query_snapshots_recompute_both_banks_and_confirm_frozen_features(self):
        report = self.run_m1(before_query_features=self.queries, after_query_features=copy.deepcopy(self.queries))
        self.assertTrue(report["nearest_neighbors_recomputed"])
        self.assertTrue(report["before_predictions"]["nearest_neighbors_recomputed"])
        self.assertTrue(report["after_predictions"]["nearest_neighbors_recomputed"])
        self.assertTrue(report["query_features_unchanged"])
        self.assertEqual(report["query_feature_atol"], 1e-6)

    def test_query_snapshot_must_be_present_on_both_sides(self):
        for key in ("before_query_features", "after_query_features"):
            with self.subTest(key=key), self.assertRaises(ProjectError) as caught:
                self.run_m1(**{key:self.queries})
            self.assertEqual(caught.exception.code, "INVALID_CONFIG")

    def test_query_coverage_rejects_extra_missing_and_malformed_ids(self):
        for phase in ("before", "after"):
            for changed in ({}, {**self.queries, "unexpected_query": fixture.feature(3)},
                            {0: fixture.feature(3)}, [(self.query_id, fixture.feature(3))]):
                values = {"before_query_features":self.queries,"after_query_features":self.queries,
                          phase+"_query_features":changed}
                with self.subTest(phase=phase, kind=type(changed).__name__), self.assertRaises(ProjectError):
                    self.run_m1(**values)

    def test_changed_query_is_rejected_even_when_each_snapshot_is_independently_valid(self):
        changed = {self.query_id: fixture.feature(4)}
        after_rows = fixture.predictions(self.after, query=fixture.feature(4))
        validate_prediction_records(self.before_rows, self.before, query_features=self.queries)
        validate_prediction_records(after_rows, self.after, query_features=changed)
        with self.assertRaises(ProjectError) as caught:
            self.run_m1(after_predictions=after_rows, before_query_features=self.queries, after_query_features=changed)
        self.assertEqual(caught.exception.code, "CONFLICT")
        self.assertIn("frozen query features", caught.exception.message)

    def test_frozen_query_equality_uses_the_declared_absolute_tolerance(self):
        # 크기만 바뀌어 cosine 이웃은 같더라도 query 자체는 독립적으로 대조한다.
        for delta, accepted in ((0.5e-6, True),(2e-6, False)):
            changed = copy.deepcopy(self.queries)
            changed[self.query_id][3] += delta
            values = dict(before_query_features=self.queries,after_query_features=changed,
                          after_predictions=fixture.predictions(self.after,query=changed[self.query_id]))
            if accepted:
                self.assertTrue(self.run_m1(**values)["query_features_unchanged"])
            else:
                with self.assertRaises(ProjectError) as caught:
                    self.run_m1(**values)
                self.assertIn("frozen query features",caught.exception.message)

    def test_false_nearest_neighbors_are_rejected_only_when_evidence_is_supplied(self):
        for phase, bank in (("before", self.before),("after",self.after)):
            rows = copy.deepcopy(self.before_rows if phase == "before" else self.after_rows)
            chosen = sorted(bank["entries"], key=lambda entry:entry["sample_id"])[-5:]
            rows[0]["neighbor_ids"] = [entry["sample_id"] for entry in chosen]
            rows[0]["neighbor_distances"] = [1.0] * 5
            counts = Counter(entry["class_id"] for entry in chosen)
            rows[0]["knn_probs"] = [counts[c] / 5 for c in range(10)]
            rows[0]["combined_probs"] = [0.08 + 0.2*p for p in rows[0]["knn_probs"]]
            values = {phase+"_predictions":rows}
            self.assertFalse(self.run_m1(**values)["nearest_neighbors_recomputed"])
            with self.subTest(phase=phase), self.assertRaises(ProjectError):
                self.run_m1(**values, before_query_features=self.queries, after_query_features=self.queries)

    def test_query_vectors_must_be_128_finite_numbers_and_zero_is_valid(self):
        for vector in ([0.0]*127, [float("nan")]*128, [float("inf")]*128, [True]*128):
            with self.subTest(value=str(vector[:1])), self.assertRaises(ProjectError):
                self.run_m1(before_query_features={self.query_id:vector}, after_query_features={self.query_id:vector})
        zero = [0.0] * 128
        report = self.run_m1(before_predictions=fixture.predictions(self.before,query=zero),
                             after_predictions=fixture.predictions(self.after,query=zero),
                             before_query_features={self.query_id:zero},after_query_features={self.query_id:zero})
        self.assertTrue(report["query_features_unchanged"])

    def test_finite_zero_and_integer_checkpoint_buffers_still_compare(self):
        report = compare_state_dicts(self.state, copy.deepcopy(self.state))
        self.assertTrue(report["state_dict_equal"])

    def test_nonfinite_checkpoint_tensors_fail_for_plain_and_supported_wrapper_formats(self):
        for value in (float("nan"),float("inf"),-float("inf"),complex(1,float("inf"))):
            state = {"layer.weight":self.torch.tensor([value])}
            for wrapped in (state,{"state_dict":state},{"model_state_dict":state,"step":0}):
                with self.subTest(value=str(value),wrapper=list(wrapped)), self.assertRaises(ProjectError):
                    compare_state_dicts(wrapped,wrapped)
        with tempfile.TemporaryDirectory(prefix="step2_nonfinite_") as temporary:
            path = Path(temporary)/"bad.pt"
            self.torch.save({"model_state_dict":{"weight":self.torch.tensor([float("inf")])}},path)
            with self.assertRaises(ProjectError):
                compare_state_dicts(path,path)

    def test_backend_compatibility_success_does_not_claim_team_tie_policy(self):
        bank = copy.deepcopy(self.before)
        bank["neighbor_policy"] = "backend_numpy_v1"
        memory_report = validate_memory_bank(bank,self.selection,config=fixture.MOCK_CONFIG)
        prediction_report = validate_prediction_records(fixture.predictions(bank),bank)
        self.assertEqual(memory_report["status"],"pass")
        self.assertEqual(prediction_report["status"],"pass")
        self.assertFalse(memory_report["team_neighbor_policy_compatible"])
        self.assertFalse(prediction_report["team_neighbor_policy_compatible"])
        self.assertTrue(validate_memory_bank(self.before,self.selection,config=fixture.MOCK_CONFIG)["team_neighbor_policy_compatible"])


if __name__ == "__main__":
    unittest.main()
