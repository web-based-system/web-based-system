"""Import a saved legacy Dataset API selection without selecting different images.

This is a selector adapter, not an API or database integration. The caller supplies
the actual split and deletion folders and the corresponding seed/scenario. The
normal A pipeline must still validate the required sizes and class distributions.
"""
import csv
from pathlib import Path
import re

from .identifiers import make_sample_id


_SOURCES = {'train': 'train', 'validation': 'train', 'public_test': 'test', 'holdout': 'test'}


class BackendSnapshotSelector:
    def __init__(self, dataset_id, seed, scenario, split_dir, deletion_dir, dataset_version='v1'):
        if dataset_id not in ('cifar10', 'svhn'):
            raise ValueError('Unsupported snapshot dataset')
        if type(seed) is not int or seed < 0:
            raise ValueError('Snapshot seed must be a nonnegative integer')
        if scenario not in ('S1', 'S2'):
            raise ValueError('Snapshot scenario must be S1 or S2')
        # Validate version through the shared canonical-ID implementation.
        make_sample_id(dataset_id, dataset_version, 'train', 0)
        self.dataset_id = dataset_id
        self.dataset_version = dataset_version
        self.seed = seed
        self.scenario = scenario
        self.split_dir = Path(split_dir).resolve()
        self.deletion_dir = Path(deletion_dir).resolve()

    def _read(self, root, relative, fields):
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Snapshot file escapes its configured directory')
        with path.open(encoding='utf-8', newline='') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != fields:
                raise ValueError(f'{relative}: expected columns {fields}')
            rows = list(reader)
        if any(None in row or any(value is None for value in row.values()) for row in rows):
            raise ValueError(f'{relative}: malformed CSV row')
        return rows

    def _identity(self, image_id):
        match = re.fullmatch(re.escape(self.dataset_id) + r'-(train|test)-(\d+)', image_id)
        if not match:
            raise ValueError('Snapshot image ID belongs to a different dataset or format')
        part, index = match[1], int(match[2])
        if image_id != f'{self.dataset_id}-{part}-{index:05d}':
            raise ValueError('Noncanonical legacy image ID could alias another image')
        return part, index

    def _label_rows(self, root, relative):
        result = {}
        for row in self._read(root, relative, ['image_id', 'label']):
            image_id = row['image_id']
            self._identity(image_id)
            label = int(row['label'])
            if image_id in result or not 0 <= label < 10:
                raise ValueError(f'{relative}: duplicate ID or invalid class label')
            result[image_id] = label
        return result

    def _check_seed(self, seed):
        if type(seed) is not int or seed != self.seed:
            raise ValueError('Requested seed differs from the explicitly configured snapshot seed')

    def select_splits(self, labels, seed):
        self._check_seed(seed)
        groups = {name: [] for name in _SOURCES}
        seen = set()
        expected = {name: {} for name in _SOURCES}
        rows = self._read(self.split_dir, 'manifests/split_manifest.csv',
                          ['image_id', 'split', 'source_part', 'source_index'])
        for row in rows:
            name = row['split']
            if name not in _SOURCES:
                raise ValueError('Unknown split in snapshot manifest')
            part, index = self._identity(row['image_id'])
            if (part != _SOURCES[name] or row['source_part'] != part
                    or int(row['source_index']) != index or row['image_id'] in seen):
                raise ValueError('Snapshot source identity, membership or uniqueness mismatch')
            if part not in labels or index >= len(labels[part]):
                raise ValueError('Snapshot source index is outside the supplied original data')
            label = labels[part][index]
            if int(label) != label or not 0 <= int(label) < 10:
                raise ValueError('Source label is not a class index in 0..9')
            seen.add(row['image_id'])
            groups[name].append(index)
            expected[name][row['image_id']] = int(label)
        for name in _SOURCES:
            relative = (f'labeled/{name}_labels.csv' if name != 'holdout'
                        else 'holdout/holdout_labels.csv')
            if self._label_rows(self.split_dir, relative) != expected[name]:
                raise ValueError(f'{name}: labels or IDs disagree with supplied original data')
        inputs = self._read(self.split_dir, 'holdout/holdout_inputs.csv',
                            ['image_id', 'source_part', 'source_index'])
        input_ids = set()
        for row in inputs:
            part, index = self._identity(row['image_id'])
            if (part != 'test' or row['source_part'] != part or int(row['source_index']) != index
                    or row['image_id'] in input_ids):
                raise ValueError('Holdout input source identity or uniqueness mismatch')
            input_ids.add(row['image_id'])
        if input_ids != set(expected['holdout']):
            raise ValueError('Holdout inputs and labels have different IDs')
        return groups

    def select_episode(self, train_ids, train_labels, scenario, seed):
        self._check_seed(seed)
        if scenario != self.scenario:
            raise ValueError('Requested scenario differs from the configured snapshot scenario')
        if len(train_ids) != len(train_labels) or len(set(train_ids)) != len(train_ids):
            raise ValueError('Train IDs and labels must align uniquely')
        current_train = dict(zip(train_ids, train_labels))
        legacy_train = self._label_rows(self.split_dir, 'labeled/train_labels.csv')

        def canonical(rows):
            result = {}
            for image_id, label in rows.items():
                part, index = self._identity(image_id)
                if part != 'train':
                    raise ValueError('Base/Episode must contain official train images')
                result[make_sample_id(self.dataset_id, self.dataset_version, part, index)] = label
            return result

        if canonical(legacy_train) != current_train:
            raise ValueError('Caller Train differs from the saved snapshot Train')
        episode = canonical(self._label_rows(self.deletion_dir, 'episode.csv'))
        base = canonical(self._label_rows(self.deletion_dir, 'base.csv'))
        if set(episode) & set(base) or {**base, **episode} != current_train:
            raise ValueError('Saved Base/Episode do not partition Train with unchanged labels')
        # Keep the snapshot's episode order; the pipeline independently validates
        # required cardinalities and scenario-specific class distributions.
        return list(episode)


def create_selector(**options):
    return BackendSnapshotSelector(**options)
