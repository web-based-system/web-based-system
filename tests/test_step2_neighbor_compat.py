"""실제 backend 프로필의 행 순서/float32와 기본 A 규칙을 분리해 검사한다."""

import copy
import unittest

import numpy as np

from contracts.step2 import ProjectError
from evaluation.step2_neighbors import BackendNeighborIndex
from evaluation.step2_validation import validate_prediction_records


def fixture():
    # 같은 거리에서 ID 오름차순과 파일 순서가 반대로 되도록 만든다.
    bank = {
        "schema_version": "1.1", "run_mode": "mock", "bank_id": "bank_test",
        "feature_pipeline_id": "feature_test", "class_names": [str(i) for i in range(10)],
        "neighbor_policy": "backend_numpy_v1",
        "entries": [{"sample_id": sid, "class_id": i % 10, "role": "base",
                     "feature_vector": [1.0] + [0.0] * 127}
                    for i, sid in enumerate(["z", "y", "x", "w", "v", "u"])],
    }
    query = [1.0] + [0.0] * 127
    ids, distances, knn = BackendNeighborIndex(bank).query(query, "query")
    model = [0.1] * 10
    record = {
        "schema_version": "1.1", "run_mode": "mock", "experiment_id": "exp_test",
        "model_id": "model_test", "checkpoint_id": "checkpoint_test", "phase": "base", "step": 0,
        "sample_id": "query", "eval_set": "validation", "modality": "image",
        "class_names": bank["class_names"], "memory_bank_id": bank["bank_id"],
        "feature_pipeline_id": bank["feature_pipeline_id"], "model_probs": model,
        "knn_probs": knn, "combined_probs": [0.8 * a + 0.2 * b for a, b in zip(model, knn)],
        "neighbor_ids": ids, "neighbor_distances": distances,
    }
    return bank, query, record


class NeighborCompatibilityTests(unittest.TestCase):
    def test_declared_backend_ties_preserve_bank_order_and_recompute(self):
        bank, query, row = fixture()
        self.assertEqual(row["neighbor_ids"], ["z", "y", "x", "w", "v"])
        report = validate_prediction_records([row], bank, query_features={"query": query})
        self.assertTrue(report["nearest_neighbors_recomputed"])
        self.assertEqual(report["neighbor_policy"], "backend_numpy_v1")

    def test_default_id_sort_contract_is_not_relaxed(self):
        bank, query, row = fixture()
        del bank["neighbor_policy"]
        with self.assertRaises(ProjectError):
            validate_prediction_records([row], bank, query_features={"query": query})

    def test_same_vote_but_wrong_neighbor_membership_is_rejected(self):
        bank, query, row = fixture()
        row["neighbor_ids"] = ["z", "y", "x", "w", "u"]
        row["knn_probs"] = [0.2 if c in (0, 1, 2, 3, 5) else 0.0 for c in range(10)]
        row["combined_probs"] = [0.8 * a + 0.2 * b for a, b in zip(row["model_probs"], row["knn_probs"])]
        with self.assertRaises(ProjectError):
            validate_prediction_records([row], bank, query_features={"query": query})

    def test_float32_matches_external_backend_formula_with_self_exclusion(self):
        bank, _, _ = fixture()
        rng = np.random.default_rng(21)
        features = rng.normal(size=(8, 128)).astype(np.float32)
        bank["entries"] = [{"sample_id": str(i), "class_id": i, "role": "base",
                            "feature_vector": vector.tolist()} for i, vector in enumerate(features)]
        normalized = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
        query = features[3]
        distances = 1.0 - normalized @ (query / max(float(np.linalg.norm(query)), 1e-12))
        distances[3] = np.inf
        expected = np.argsort(distances, kind="stable")[:5]
        ids, actual_distances, probs = BackendNeighborIndex(bank).query(query, "3")
        self.assertEqual(ids, [str(i) for i in expected])
        self.assertEqual(actual_distances, distances[expected].tolist())
        self.assertEqual(probs, (np.bincount(expected, minlength=10) / 5).tolist())

    def test_rounded_probabilities_and_unknown_policy_remain_errors(self):
        bank, _, row = fixture()
        row["model_probs"][0] += 0.0001
        with self.assertRaises(ProjectError):
            validate_prediction_records([row], bank)
        row["model_probs"][0] -= 0.0001
        bank["neighbor_policy"] = "loose_rounding"
        with self.assertRaises(ProjectError):
            validate_prediction_records([row], bank)

    def test_zero_vector_and_insufficient_candidates(self):
        bank, _, _ = fixture()
        index = BackendNeighborIndex(bank)
        self.assertEqual(index.query([0.0] * 128, "z")[1], [1.0] * 5)
        bank = copy.deepcopy(bank)
        bank["entries"].pop()
        with self.assertRaises(ProjectError):
            BackendNeighborIndex(bank).query([0.0] * 128, "z")

    def test_float32_norm_overflow_is_rejected_instead_of_false_neighbors(self):
        bank, _, _ = fixture()
        index = BackendNeighborIndex(bank)
        with self.assertRaises(ProjectError):
            index.query([1e30] * 128, "query")
        bank["entries"][0]["feature_vector"] = [1e30] * 128
        with self.assertRaises(ProjectError):
            BackendNeighborIndex(bank)


if __name__ == "__main__":
    unittest.main()
