"""Read current Step 1 backend CSVs as B inputs, without Flask/DB dependencies."""
import csv
from pathlib import Path
import re


def sample_identity(image_id, dataset_id, dataset_version):
    if dataset_id not in ('cifar10', 'svhn') or not re.fullmatch(r'v[1-9][0-9]*', dataset_version):
        raise ValueError('Explicit supported dataset and internal version are required')
    match = re.fullmatch(re.escape(dataset_id) + r'-(train|test)-(\d+)', image_id)
    if not match:
        raise ValueError('Image ID does not match the selected dataset')
    source_split, source_index = match[1], int(match[2])
    if image_id != f'{dataset_id}-{source_split}-{source_index:05d}':
        raise ValueError('Noncanonical backend image ID could alias another sample')
    return {'sample_id': f'{dataset_id}_{dataset_version}_{source_split}_{source_index:06d}',
            'backend_image_id': image_id, 'dataset_id': dataset_id, 'dataset_version': dataset_version,
            'source_split': source_split, 'source_index': source_index}


def _rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['image_id', 'label']:
            raise ValueError('Expected current backend image_id,label columns')
        return [(row['image_id'], int(row['label'])) for row in reader]


def validate_training_rows(train, base, episode, scenario, target_class=3):
    if scenario not in ('S1', 'S2'):
        raise ValueError('Unknown scenario')
    for name, rows, size in [('train', train, 10000), ('base', base, 9500), ('episode', episode, 500)]:
        if len(rows) != size or len({row[0] for row in rows}) != size:
            raise ValueError(name + ': missing or duplicate IDs')
        if any(type(label) is not int or not 0 <= label < 10 for _, label in rows):
            raise ValueError(name + ': invalid class label')
    counts = lambda rows: [sum(label == c for _, label in rows) for c in range(10)]
    if counts(train) != [1000] * 10:
        raise ValueError('Train class counts differ from Step 1 requirements')
    expected = [50] * 10 if scenario == 'S1' else [500 if c == target_class else 0 for c in range(10)]
    if counts(episode) != expected:
        raise ValueError('Episode class counts do not match the scenario')
    train_map, base_map, episode_map = dict(train), dict(base), dict(episode)
    if set(base_map) & set(episode_map) or set(base_map) | set(episode_map) != set(train_map):
        raise ValueError('Base/Episode do not partition Train')
    if {**base_map, **episode_map} != train_map:
        raise ValueError('Labels changed between Train and Base/Episode')


def load_training_inputs(split, deletion, split_root, *, dataset_version, run_mode):
    """Explicitly bind current API integer IDs and CSVs to a versioned B input.

    A caller must declare provenance/run_mode. Passing research does not certify
    the dataset's origin; only structural properties are checked here.
    """
    if run_mode not in ('mock', 'research'):
        raise ValueError('Explicit mock/research run_mode is required')
    if split['id'] != deletion['split_id'] or split['dataset'] != deletion['dataset']:
        raise ValueError('Deletion request belongs to another split/dataset')
    root = Path(split_root).resolve()

    def resolve_path(public_path):
        prefix = 'data/splits/'
        if not isinstance(public_path, str) or not public_path.replace('\\', '/').startswith(prefix):
            raise ValueError('Unexpected backend artifact path')
        relative = public_path.replace('\\', '/')[len(prefix):]
        target = (root / relative).resolve()
        if not target.is_relative_to(root):
            raise ValueError('Artifact escapes split root')
        return target

    train_paths = [p for p in split['files']['labeled'] if p.replace('\\', '/').endswith('/train_labels.csv')]
    if len(train_paths) != 1:
        raise ValueError('Exactly one Train labels file is required')
    train = _rows(resolve_path(train_paths[0]))
    base = _rows(resolve_path(deletion['files']['base']))
    episode = _rows(resolve_path(deletion['files']['episode']))
    validate_training_rows(train, base, episode, deletion['scenario'], deletion.get('target_class', 3))
    items = []
    for role, rows in [('base', base), ('episode', episode)]:
        for image_id, label in rows:
            identity = sample_identity(image_id, split['dataset'], dataset_version)
            if identity['source_split'] != 'train':
                raise ValueError('Training input contains an official test sample')
            items.append(dict(identity, label=label, role=role))
    return {'schema_version': '1.1', 'run_mode': run_mode, 'dataset_id': split['dataset'],
            'dataset_version': dataset_version, 'backend_split_id': split['id'],
            'backend_deletion_request_id': deletion['id'], 'scenario': deletion['scenario'],
            'items': items}
