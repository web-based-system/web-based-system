"""합성 계약 검증과 실제 tensor 비교를 분리한다. mock은 연구 완료 증거가 아니다."""

from collections import Counter
import copy
import importlib.util
import math
from pathlib import Path
import tempfile
import unittest

from contracts.step2 import ProjectError
from evaluation.step2_validation import (
    compare_state_dicts,
    validate_m1,
    validate_memory_bank,
    validate_prediction_records,
)


NAMES = [str(i) for i in range(10)]
MOCK_CONFIG = {"schema_version": "1.1", "run_mode": "mock", "class_names": NAMES,
               "memory_base_per_class": 1, "memory_episode_count": 2, "scenario": "S1"}


def feature(label):
    return [1.0 if i == label else 0.0 for i in range(128)]


def bank_fixture(*, research=False):
    entries = []
    per_class = 100 if research else 1
    episodes = 50 if research else 0
    for class_id in range(10):
        for i in range(per_class):
            entries.append({"sample_id": f"cifar10_v1_train_{class_id * 1000 + i:06d}",
                            "class_id": class_id, "role": "base", "feature_vector": feature(class_id)})
        for i in range(episodes):
            entries.append({"sample_id": f"cifar10_v1_train_{class_id * 1000 + 900 + i:06d}",
                            "class_id": class_id, "role": "episode", "feature_vector": feature(class_id)})
    if not research:
        for i in range(2):
            entries.append({"sample_id": f"cifar10_v1_train_{90000 + i:06d}", "class_id": 3,
                            "role": "episode", "feature_vector": feature(3)})
    bank = {"schema_version": "1.1", "run_mode": "research" if research else "mock",
            "bank_id": "bank_demo_full", "feature_pipeline_id": "feat_demo_frozen",
            "class_names": NAMES[:], "entries": entries}
    selection = [{"sample_id": entry["sample_id"], "class_id": str(entry["class_id"]), "role": entry["role"]}
                 for entry in entries]
    return bank, selection


def predictions(bank, sample_ids=("query_demo_1",), query=None):
    query = feature(3) if query is None else query
    rows = []
    for sample_id in sample_ids:
        candidates = []
        for entry in bank["entries"]:
            if entry["sample_id"] == sample_id:
                continue
            vector = entry["feature_vector"]
            norm = math.sqrt(sum(x * x for x in query)) * math.sqrt(sum(x * x for x in vector))
            distance = 1.0 if norm == 0 else 1.0 - sum(x * y for x, y in zip(query, vector)) / norm
            candidates.append((distance, entry["sample_id"], entry["class_id"]))
        neighbors = sorted(candidates)[:5]
        counts = Counter(item[2] for item in neighbors)
        knn = [counts[c] / len(neighbors) for c in range(10)]
        model = [0.1] * 10
        rows.append({
            "schema_version": "1.1", "run_mode": bank["run_mode"],
            "experiment_id": "exp_demo_1", "model_id": "model_demo_1",
            "checkpoint_id": "ckpt_demo_1", "phase": "base", "step": 0,
            "sample_id": sample_id, "eval_set": "public_test", "modality": "image",
            "class_names": NAMES[:], "memory_bank_id": bank["bank_id"],
            "feature_pipeline_id": bank["feature_pipeline_id"],
            "model_probs": model, "knn_probs": knn,
            "combined_probs": [0.8 * a + 0.2 * b for a, b in zip(model, knn)],
            "neighbor_ids": [item[1] for item in neighbors],
            "neighbor_distances": [item[0] for item in neighbors],
        })
    return rows


class MemoryBankValidationTests(unittest.TestCase):
    def setUp(self):
        self.bank, self.selection = bank_fixture()

    def test_mock_is_explicit_and_does_not_claim_feature_provenance(self):
        report = validate_memory_bank(self.bank, self.selection, config=MOCK_CONFIG)
        self.assertEqual((report["base_count"], report["episode_count"]), (10, 2))
        self.assertEqual(report["run_mode"], "mock")
        self.assertFalse(report["features_source_provenance_verified"])

    def test_full_research_s1_counts(self):
        bank, selection = bank_fixture(research=True)
        report = validate_memory_bank(bank, selection, config={"run_mode": "research", "scenario": "S1"})
        self.assertEqual(report["n_entries"], 1500)
        self.assertEqual(report["base_class_counts"], [100] * 10)

    def test_small_bank_cannot_pass_as_research(self):
        self.bank["run_mode"] = "research"
        with self.assertRaises(ProjectError):
            validate_memory_bank(self.bank, self.selection)

    def test_research_size_override_is_rejected(self):
        bank, selection = bank_fixture(research=True)
        for value in (1, 100):
            with self.subTest(value=value), self.assertRaises(ProjectError):
                validate_memory_bank(bank, selection, config={"memory_base_per_class": value})

    def test_unknown_class_order_is_rejected_without_config(self):
        self.bank["class_names"] = list(reversed(NAMES))
        with self.assertRaises(ProjectError):
            validate_memory_bank(self.bank, self.selection)

    def test_dataset_config_enforces_class_order_without_class_names(self):
        validate_memory_bank(self.bank, self.selection, config={"dataset_id": "svhn"})
        with self.assertRaises(ProjectError):
            validate_memory_bank(self.bank, self.selection, config={"dataset_id": "cifar10"})

    def test_config_binds_bank_and_feature_resource_ids(self):
        validate_memory_bank(self.bank, self.selection, config={
            "memory_bank_id": self.bank["bank_id"], "feature_pipeline_id": self.bank["feature_pipeline_id"]})
        for field, value in (("memory_bank_id", "bank_other"), ("feature_pipeline_id", "feat_other")):
            with self.subTest(field=field), self.assertRaises(ProjectError):
                validate_memory_bank(self.bank, self.selection, config={field: value})

    def test_scenario_distribution_is_checked(self):
        bank, selection = bank_fixture(research=True)
        with self.assertRaises(ProjectError):
            validate_memory_bank(bank, selection, config={"scenario": "S2"})

    def test_retained_bank_matches_exact_original_base(self):
        self.bank["entries"] = [entry for entry in self.bank["entries"] if entry["role"] == "base"]
        report = validate_memory_bank(self.bank, self.selection, config=MOCK_CONFIG, retained_only=True)
        self.assertEqual(report["episode_count"], 0)

    def test_bank_role_and_label_must_match_selection(self):
        for field, value in (("role", "episode"), ("class_id", 9)):
            bank = copy.deepcopy(self.bank)
            bank["entries"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ProjectError):
                validate_memory_bank(bank, self.selection)

    def test_corrupt_features_are_rejected(self):
        for value in ([0.0] * 127, [float("nan")] * 128, [float("inf")] * 128, [True] * 128):
            bank = copy.deepcopy(self.bank)
            bank["entries"][0]["feature_vector"] = value
            with self.subTest(value=repr(value[:1])), self.assertRaises(ProjectError):
                validate_memory_bank(bank, self.selection)

    def test_duplicate_or_missing_memory_id_is_rejected(self):
        for action in ("duplicate", "missing"):
            bank = copy.deepcopy(self.bank)
            if action == "duplicate":
                bank["entries"].append(bank["entries"][0])
            else:
                bank["entries"].pop()
            with self.subTest(action=action), self.assertRaises(ProjectError):
                validate_memory_bank(bank, self.selection)

    def test_malformed_metadata_reports_project_error(self):
        for field in ("run_mode", "schema_version", "class_names"):
            bank = copy.deepcopy(self.bank)
            bank[field] = []
            with self.subTest(field=field), self.assertRaises(ProjectError):
                validate_memory_bank(bank, self.selection)


class PredictionValidationTests(unittest.TestCase):
    def setUp(self):
        self.bank, self.selection = bank_fixture()
        self.rows = predictions(self.bank)

    def test_all_contracts_and_recomputed_neighbors(self):
        report = validate_prediction_records(self.rows, self.bank,
            expected_context={"experiment_id": "exp_demo_1", "class_names": NAMES},
            expected_sample_ids={"query_demo_1"}, query_features={"query_demo_1": feature(3)})
        self.assertTrue(report["nearest_neighbors_recomputed"])

    def test_no_query_features_does_not_claim_nearestness(self):
        self.assertFalse(validate_prediction_records(self.rows, self.bank)["nearest_neighbors_recomputed"])

    def test_self_excluded_for_in_bank_query(self):
        sample_id = self.bank["entries"][0]["sample_id"]
        rows = predictions(self.bank, [sample_id])
        validate_prediction_records(rows, self.bank)
        rows[0]["neighbor_ids"][0] = sample_id
        with self.assertRaises(ProjectError):
            validate_prediction_records(rows, self.bank)

    def test_nan_negative_probability_or_wrong_sum_is_rejected(self):
        for vector in ([float("nan")] * 10, [-0.1] + [1.1 / 9] * 9, [0.2] * 10):
            rows = copy.deepcopy(self.rows)
            rows[0]["model_probs"] = vector
            with self.subTest(vector=repr(vector[:1])), self.assertRaises(ProjectError):
                validate_prediction_records(rows, self.bank)

    def test_combined_formula_and_cnn_alias_are_checked(self):
        for action in ("combined", "cnn"):
            rows = copy.deepcopy(self.rows)
            if action == "combined":
                rows[0]["combined_probs"] = [0.1] * 10
            else:
                rows[0]["cnn_probs"] = [1.0] + [0.0] * 9
            with self.subTest(action=action), self.assertRaises(ProjectError):
                validate_prediction_records(rows, self.bank)

    def test_class_order_and_context_must_match(self):
        for field, value in (("class_names", list(reversed(NAMES))), ("memory_bank_id", "bank_other"),
                             ("feature_pipeline_id", "feat_other"), ("run_mode", "research")):
            rows = copy.deepcopy(self.rows)
            rows[0][field] = value
            with self.subTest(field=field), self.assertRaises(ProjectError):
                validate_prediction_records(rows, self.bank)

    def test_mixed_contexts_duplicate_and_missing_coverage(self):
        rows = predictions(self.bank, ["query_1", "query_2"])
        rows[1]["checkpoint_id"] = "ckpt_other"
        with self.assertRaises(ProjectError):
            validate_prediction_records(rows, self.bank)
        with self.assertRaises(ProjectError):
            validate_prediction_records(self.rows * 2, self.bank)
        with self.assertRaises(ProjectError):
            validate_prediction_records(self.rows, self.bank, expected_sample_ids=["missing_query"])

    def test_wrong_neighbor_count_duplicate_or_vote_fails(self):
        for action in ("count", "duplicate", "vote"):
            rows = copy.deepcopy(self.rows)
            if action == "count":
                rows[0]["neighbor_ids"].pop()
                rows[0]["neighbor_distances"].pop()
            elif action == "duplicate":
                rows[0]["neighbor_ids"][1] = rows[0]["neighbor_ids"][0]
            else:
                rows[0]["knn_probs"] = [0.1] * 10
                rows[0]["combined_probs"] = [0.1] * 10
            with self.subTest(action=action), self.assertRaises(ProjectError):
                validate_prediction_records(rows, self.bank)

    def test_cosine_distance_ties_use_id_order(self):
        rows = copy.deepcopy(self.rows)
        self.assertEqual(rows[0]["neighbor_distances"][:2], [0.0, 0.0])
        rows[0]["neighbor_ids"][0], rows[0]["neighbor_ids"][1] = rows[0]["neighbor_ids"][1], rows[0]["neighbor_ids"][0]
        with self.assertRaises(ProjectError):
            validate_prediction_records(rows, self.bank)

    def test_actual_global_nearestness_requires_query_features(self):
        rows = copy.deepcopy(self.rows)
        # 형식/투표는 맞지만 실제 최근접 후보가 아닌 5개 이웃을 구성한다.
        chosen = sorted(self.bank["entries"], key=lambda entry: entry["sample_id"])[-5:]
        chosen = sorted(chosen, key=lambda entry: entry["sample_id"])
        rows[0]["neighbor_ids"] = [entry["sample_id"] for entry in chosen]
        rows[0]["neighbor_distances"] = [1.0] * 5
        counts = Counter(entry["class_id"] for entry in chosen)
        rows[0]["knn_probs"] = [counts[c] / 5 for c in range(10)]
        rows[0]["combined_probs"] = [0.08 + 0.2 * value for value in rows[0]["knn_probs"]]
        validate_prediction_records(rows, self.bank)
        with self.assertRaises(ProjectError):
            validate_prediction_records(rows, self.bank, query_features={"query_demo_1": feature(3)})

    def test_zero_vectors_use_distance_one_policy(self):
        zero = [0.0] * 128
        rows = predictions(self.bank, query=zero)
        report = validate_prediction_records(rows, self.bank, query_features={"query_demo_1": zero})
        self.assertEqual(report["zero_vector_cosine_policy"], "distance_one")

    def test_large_finite_vectors_do_not_overflow_cosine(self):
        query = [1e308 if i == 3 else 0.0 for i in range(128)]
        validate_prediction_records(self.rows, self.bank, query_features={"query_demo_1": query})

    def test_malformed_eval_set_or_expected_id_is_project_error(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["eval_set"] = []
        with self.assertRaises(ProjectError):
            validate_prediction_records(rows, self.bank)
        with self.assertRaises(ProjectError):
            validate_prediction_records(self.rows, self.bank, expected_sample_ids=[[]])


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
class M1ValidationTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        self.bank, self.selection = bank_fixture()
        self.after = copy.deepcopy(self.bank)
        self.after["bank_id"] = "bank_demo_retained"
        self.after["entries"] = [entry for entry in self.after["entries"] if entry["role"] == "base"]
        self.before_rows = predictions(self.bank)
        self.after_rows = predictions(self.after)
        self.state = {"layer.weight": torch.tensor([[1.0, 2.0]]), "counter": torch.tensor(4)}

    def run_m1(self, **overrides):
        values = dict(before_bank=self.bank, after_bank=self.after, selection_rows=self.selection,
                      before_predictions=self.before_rows, after_predictions=self.after_rows,
                      before_checkpoint=self.state, after_checkpoint=self.state, config=MOCK_CONFIG)
        values.update(overrides)
        return validate_m1(**values)

    def test_valid_m1_compares_actual_tensors(self):
        report = self.run_m1()
        self.assertTrue(report["cnn_state"]["state_dict_equal"])
        self.assertEqual(report["after_bank"]["episode_count"], 0)
        self.assertFalse(report["nearest_neighbors_recomputed"])

    def test_m1_global_bank_id_binds_before_and_allows_new_after_bank(self):
        config = {**MOCK_CONFIG, "memory_bank_id": self.bank["bank_id"],
                  "feature_pipeline_id": self.bank["feature_pipeline_id"]}
        report = self.run_m1(config=config)
        self.assertNotEqual(report["before_bank"]["bank_id"], report["after_bank"]["bank_id"])
        with self.assertRaises(ProjectError):
            self.run_m1(config={**config, "memory_bank_id": "bank_wrong_before"})
        with self.assertRaises(ProjectError):
            self.run_m1(config={**config, "feature_pipeline_id": "feat_wrong"})

    def test_m1_explicit_snapshot_ids_bind_each_bank(self):
        config = {**MOCK_CONFIG, "before_memory_bank_id": self.bank["bank_id"],
                  "after_memory_bank_id": self.after["bank_id"]}
        self.run_m1(config=config)
        for field in ("before_memory_bank_id", "after_memory_bank_id"):
            with self.subTest(field=field), self.assertRaises(ProjectError):
                self.run_m1(config={**config, field: "bank_wrong_snapshot"})

    def test_same_bank_id_or_changed_base_feature_fails(self):
        for action in ("id", "feature"):
            after = copy.deepcopy(self.after)
            if action == "id":
                after["bank_id"] = self.bank["bank_id"]
            else:
                after["entries"][0]["feature_vector"][0] = 2.0
            with self.subTest(action=action), self.assertRaises(ProjectError):
                self.run_m1(after_bank=after)

    def test_changed_weights_shape_dtype_or_keys_fail(self):
        states = [
            {**self.state, "layer.weight": self.torch.tensor([[1.0, 3.0]])},
            {**self.state, "layer.weight": self.torch.tensor([1.0, 2.0])},
            {**self.state, "layer.weight": self.state["layer.weight"].double()},
            {"layer.weight": self.state["layer.weight"]},
        ]
        for state in states:
            with self.subTest(keys=list(state)), self.assertRaises(ProjectError):
                compare_state_dicts(self.state, state)

    def test_checkpoint_metadata_may_differ_but_state_must_match(self):
        with tempfile.TemporaryDirectory() as temporary:
            before, after = Path(temporary) / "before.pt", Path(temporary) / "after.pt"
            self.torch.save({"state_dict": self.state, "step": 1}, before)
            self.torch.save({"model_state_dict": self.state, "step": 99}, after)
            self.assertNotEqual(before.read_bytes(), after.read_bytes())
            report = compare_state_dicts(before, after)
            self.assertEqual(report["before_state_sha256"], report["after_state_sha256"])

    def test_changed_cnn_probabilities_or_cohort_fails(self):
        after_rows = copy.deepcopy(self.after_rows)
        after_rows[0]["model_probs"] = [1.0] + [0.0] * 9
        after_rows[0]["combined_probs"] = [0.8 * a + 0.2 * b for a, b in zip(after_rows[0]["model_probs"], after_rows[0]["knn_probs"])]
        with self.assertRaises(ProjectError):
            self.run_m1(after_predictions=after_rows)
        after_rows = predictions(self.after, ["other_query"])
        with self.assertRaises(ProjectError):
            self.run_m1(after_predictions=after_rows)

    def test_non_tensor_checkpoint_does_not_use_unsafe_fallback(self):
        with self.assertRaises(ProjectError):
            compare_state_dicts({"unexpected": object()}, self.state)


if __name__ == "__main__":
    unittest.main()
