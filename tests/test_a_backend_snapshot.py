import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from data_pipeline.backend_snapshot import create_selector
from data_pipeline.identifiers import make_sample_id


class BackendSnapshotTests(unittest.TestCase):
    def setUp(self):
        temp_root = Path(__file__).resolve().parents[1] / '.test-tmp'
        temp_root.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix='backend-snapshot-', dir=temp_root)
        self.root = Path(self.temp.name)
        self.split = self.root / 'split'
        self.deletion = self.root / 'deletion'
        self.labels = {'train': np.arange(20, dtype=np.int64) % 10,
                       'test': np.arange(20, dtype=np.int64) % 10}
        self.selections = {'train': [2, 4], 'validation': [6], 'public_test': [3], 'holdout': [8]}
        self.sources = {'train': 'train', 'validation': 'train', 'public_test': 'test', 'holdout': 'test'}
        manifest = [(self.legacy(self.sources[name], index), name, self.sources[name], index)
                    for name, indices in self.selections.items() for index in indices]
        self.write(self.split/'manifests/split_manifest.csv',
                   ['image_id', 'split', 'source_part', 'source_index'], manifest)
        for name, indices in self.selections.items():
            part = self.sources[name]
            relative = f'labeled/{name}_labels.csv' if name != 'holdout' else 'holdout/holdout_labels.csv'
            self.write(self.split/relative, ['image_id', 'label'],
                       [(self.legacy(part, index), int(self.labels[part][index])) for index in indices])
        self.write(self.split/'holdout/holdout_inputs.csv', ['image_id', 'source_part', 'source_index'],
                   [(self.legacy('test', 8), 'test', 8)])
        self.write(self.deletion/'episode.csv', ['image_id', 'label'], [(self.legacy('train', 2), 2)])
        self.write(self.deletion/'base.csv', ['image_id', 'label'], [(self.legacy('train', 4), 4)])
        self.selector = create_selector(dataset_id='cifar10', dataset_version='v1', seed=21,
                                        scenario='S1', split_dir=self.split, deletion_dir=self.deletion)

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def legacy(part, index):
        return f'cifar10-{part}-{index:05d}'

    @staticmethod
    def write(path, fields, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerows(rows)

    def train_args(self):
        return [make_sample_id('cifar10', 'v1', 'train', i) for i in (2, 4)], [2, 4]

    def test_preserves_saved_original_indices_and_episode(self):
        self.assertEqual(self.selector.select_splits(self.labels, 21), self.selections)
        self.assertEqual(self.selector.select_episode(*self.train_args(), 'S1', 21),
                         [make_sample_id('cifar10', 'v1', 'train', 2)])

    def test_reject_changed_original_label(self):
        self.labels['train'][2] = 7
        with self.assertRaises(ValueError):
            self.selector.select_splits(self.labels, 21)

    def test_reject_seed_and_scenario_mismatches(self):
        with self.assertRaises(ValueError):
            self.selector.select_splits(self.labels, 42)
        with self.assertRaises(ValueError):
            self.selector.select_episode(*self.train_args(), 'S2', 21)

    def test_reject_unknown_config_scenario(self):
        with self.assertRaises(ValueError):
            create_selector(dataset_id='cifar10', seed=21, scenario='other',
                            split_dir=self.split, deletion_dir=self.deletion)

    def test_reject_duplicate_manifest_ids(self):
        path = self.split/'manifests/split_manifest.csv'
        with path.open('a', encoding='utf-8', newline='') as stream:
            csv.writer(stream).writerow((self.legacy('train', 2), 'train', 'train', 2))
        with self.assertRaises(ValueError):
            self.selector.select_splits(self.labels, 21)

    def test_reject_source_index_beyond_original(self):
        self.write(self.split/'manifests/split_manifest.csv',
                   ['image_id', 'split', 'source_part', 'source_index'],
                   [(self.legacy('train', 99), 'train', 'train', 99)])
        with self.assertRaises(ValueError):
            self.selector.select_splits(self.labels, 21)

    def test_reject_legacy_id_alias(self):
        self.write(self.split/'manifests/split_manifest.csv',
                   ['image_id', 'split', 'source_part', 'source_index'],
                   [('cifar10-train-2', 'train', 'train', 2)])
        with self.assertRaises(ValueError):
            self.selector.select_splits(self.labels, 21)

    def test_reject_holdout_inputs_not_matching_labels(self):
        self.write(self.split/'holdout/holdout_inputs.csv', ['image_id', 'source_part', 'source_index'],
                   [(self.legacy('test', 9), 'test', 9)])
        with self.assertRaises(ValueError):
            self.selector.select_splits(self.labels, 21)

    def test_reject_deleted_episode_file(self):
        (self.deletion/'episode.csv').unlink()
        with self.assertRaises(FileNotFoundError):
            self.selector.select_episode(*self.train_args(), 'S1', 21)

    def test_reject_episode_still_in_base(self):
        self.write(self.deletion/'base.csv', ['image_id', 'label'],
                   [(self.legacy('train', 2), 2), (self.legacy('train', 4), 4)])
        with self.assertRaises(ValueError):
            self.selector.select_episode(*self.train_args(), 'S1', 21)

    def test_reject_different_caller_train(self):
        with self.assertRaises(ValueError):
            self.selector.select_episode([make_sample_id('cifar10', 'v1', 'train', 2)], [2], 'S1', 21)


if __name__ == '__main__':
    unittest.main()
