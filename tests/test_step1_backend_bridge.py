from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.step1_backend_bridge import sample_identity, validate_training_rows, load_training_inputs


class BackendBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = [(f'cifar10-train-{c*1000+i:05d}', c) for c in range(10) for i in range(1000)]
        cls.episode = [row for i, row in enumerate(cls.train) if i % 1000 < 50]
        cls.base = [row for i, row in enumerate(cls.train) if i % 1000 >= 50]

    def test_versioned_id_preserves_source_index(self):
        result = sample_identity('cifar10-train-00123', 'cifar10', 'v1')
        self.assertEqual(result['sample_id'], 'cifar10_v1_train_000123')
        self.assertEqual(result['source_index'], 123)

    def test_reject_dataset_mismatch(self):
        with self.assertRaises(ValueError):
            sample_identity('svhn-train-00123', 'cifar10', 'v1')

    def test_reject_source_index_aliases(self):
        for image_id in ('cifar10-train-0', 'cifar10-train-000000'):
            with self.subTest(image_id=image_id), self.assertRaises(ValueError):
                sample_identity(image_id, 'cifar10', 'v1')
        self.assertEqual(sample_identity('svhn-train-100000', 'svhn', 'v1')['source_index'], 100000)

    def test_require_explicit_version(self):
        with self.assertRaises(ValueError):
            sample_identity('cifar10-train-00123', 'cifar10', '')

    def test_balanced_partition(self):
        validate_training_rows(self.train, self.base, self.episode, 'S1')

    def test_reject_missing_train_row(self):
        with self.assertRaises(ValueError):
            validate_training_rows(self.train[:-1], self.base, self.episode, 'S1')

    def test_reject_duplicate_train_id(self):
        bad = list(self.train)
        bad[-1] = bad[-2]
        with self.assertRaises(ValueError):
            validate_training_rows(bad, self.base, self.episode, 'S1')

    def test_reject_changed_base_label(self):
        bad = list(self.base)
        bad[0] = (bad[0][0], 9)
        with self.assertRaises(ValueError):
            validate_training_rows(self.train, bad, self.episode, 'S1')

    def test_reject_wrong_scenario_distribution(self):
        with self.assertRaises(ValueError):
            validate_training_rows(self.train, self.base, self.episode, 'S2', 3)

    def test_reject_foreign_request(self):
        with self.assertRaises(ValueError):
            load_training_inputs({'id':1,'dataset':'cifar10'}, {'split_id':2,'dataset':'cifar10'}, '.',
                                 dataset_version='v1',run_mode='mock')

    def test_reject_escaping_artifact(self):
        with self.assertRaises(ValueError):
            load_training_inputs({'id':1,'dataset':'cifar10','files':{'labeled':['data/splits/../../train_labels.csv']}},
                                 {'split_id':1,'dataset':'cifar10'}, '.',dataset_version='v1',run_mode='mock')


if __name__ == '__main__':
    unittest.main()
