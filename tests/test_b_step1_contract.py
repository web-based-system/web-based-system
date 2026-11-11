"""Negative controls ensure corrupted fixture relationships are rejected."""
import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.b_step1_contract import ContractError, load_bundle, validate_bundle


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = load_bundle(ROOT / 'fixtures')

    def test_valid_fixture(self):
        self.assertGreater(len(validate_bundle(self.original)), 0)

    def reject(self, edit):
        bundle = copy.deepcopy(self.original)
        edit(bundle)
        with self.assertRaises(ContractError):
            validate_bundle(bundle)

    def row(self, bundle, after=False):
        return bundle['predictions_after_m1' if after else 'predictions_before']['items'][0]

    def test_research_masquerade(self):
        self.reject(lambda b: b['predictions_before'].__setitem__('run_mode', 'research'))

    def test_missing_required_model_id(self):
        self.reject(lambda b: self.row(b).pop('model_id'))

    def test_probability_dimension(self):
        self.reject(lambda b: self.row(b)['model_probs'].pop())

    def test_probability_sum(self):
        self.reject(lambda b: self.row(b)['model_probs'].__setitem__(0, 0.2))

    def test_nonfinite_probability(self):
        self.reject(lambda b: self.row(b)['model_probs'].__setitem__(0, float('nan')))

    def test_boolean_probability(self):
        self.reject(lambda b: self.row(b)['model_probs'].__setitem__(0, True))

    def test_class_order(self):
        self.reject(lambda b: self.row(b)['class_names'].reverse())

    def test_duplicate_sample_id(self):
        self.reject(lambda b: b['predictions_before']['items'][1].__setitem__('sample_id', self.row(b)['sample_id']))

    def test_self_neighbor(self):
        self.reject(lambda b: self.row(b)['neighbor_ids'].__setitem__(0, self.row(b)['sample_id']))

    def test_unsorted_neighbors(self):
        self.reject(lambda b: self.row(b)['neighbor_ids'].reverse())

    def test_cosine_distance(self):
        self.reject(lambda b: self.row(b)['neighbor_distances'].__setitem__(0, 1.5))

    def test_uniform_vote(self):
        self.reject(lambda b: self.row(b).__setitem__('knn_probs', [0.1] * 10))

    def test_combination(self):
        self.reject(lambda b: self.row(b).__setitem__('combined_probs', [0.1] * 10))

    def test_argmax(self):
        self.reject(lambda b: self.row(b)['predicted_labels'].__setitem__('model', 9))

    def test_label_leak(self):
        self.reject(lambda b: self.row(b).__setitem__('label', 0))

    def test_m1_model_change_even_with_valid_probabilities(self):
        def edit(bundle):
            row = self.row(bundle, after=True)
            row['model_probs'][0] -= 0.01
            row['model_probs'][1] += 0.01
            row['combined_probs'] = [0.8*m + 0.2*k for m, k in zip(row['model_probs'], row['knn_probs'])]
        self.reject(edit)

    def test_m1_old_bank_id(self):
        self.reject(lambda b: self.row(b, after=True).__setitem__('memory_bank_id', 'bank_demo_full'))

    def test_m1_episode_neighbor(self):
        self.reject(lambda b: self.row(b, after=True)['neighbor_ids'].__setitem__(0, 'cifar10_v1_train_000001'))

    def test_feature_pipeline_mismatch(self):
        self.reject(lambda b: self.row(b).__setitem__('feature_pipeline_id', 'feat_demo_changed'))

    def test_history_invented_metrics(self):
        self.reject(lambda b: b['history']['items'][0].__setitem__('accuracy', 0.9))

    def test_wrong_checkpoint_steps(self):
        self.reject(lambda b: b['history']['items'][1].__setitem__('step', 41))

    def test_config_ft_on_m1(self):
        self.reject(lambda b: b['experiment_config'].__setitem__('method_params', {'steps': 50}))


if __name__ == '__main__':
    unittest.main()
