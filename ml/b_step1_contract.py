"""Local proposal for PDF v1.1 mock fixtures; not the team's official contract."""
from collections import Counter
import json
import math
from pathlib import Path
import re

CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
ATOL = 1e-6


class ContractError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ContractError(message)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def close(a, b):
    return len(a) == len(b) and all(abs(x - y) <= ATOL for x, y in zip(a, b))


def cosine(a, b):
    return max(0.0, min(2.0, 1 - sum(x*y for x, y in zip(a, b)) /
                        math.sqrt(sum(x*x for x in a) * sum(x*x for x in b))))


def probability(values, where):
    require(isinstance(values, list) and len(values) == 10, where + ': expected 10 probabilities')
    require(all(number(x) and 0 <= x <= 1 for x in values), where + ': invalid probability')
    require(abs(sum(values) - 1) <= ATOL, where + ': probabilities must sum to 1')


def load_bundle(root):
    def reject_constant(value):
        raise ContractError('Non-standard JSON constant: ' + value)
    names = ('experiment_config', 'b_local_inputs', 'predictions_before', 'predictions_after_m1', 'history')
    return {name: json.loads((Path(root) / (name + '.json')).read_text(encoding='utf-8'),
                            parse_constant=reject_constant) for name in names}


def validate_bundle(bundle):
    """Raise ContractError on a broken invariant; return verified check names."""
    checks = []
    for name, doc in bundle.items():
        require(isinstance(doc, dict), name + ': expected object')
        require(doc.get('schema_version') == '1.1' and doc.get('run_mode') == 'mock', name + ': mock v1.1 required')
    checks.append('all documents explicitly use mock schema 1.1')
    cfg = bundle['experiment_config']
    require(cfg.get('operation') == 'unlearn' and cfg.get('method') == 'M1', 'config: M1 unlearn required')
    require(cfg.get('dataset_id') == 'cifar10' and cfg.get('dataset_version') == 'v1', 'config: dataset mismatch')
    require(type(cfg.get('seed')) is int and cfg['seed'] == 21, 'config: development seed 21 required')
    require(cfg.get('scenario') == 'S1' and cfg.get('history') == 'early' and cfg.get('model_variant') == 'B1', 'config: development conditions mismatch')
    for key in ('split_id', 'deletion_request_id', 'base_model_id', 'original_model_id', 'reference_model_id', 'memory_bank_id', 'comparison_group_id'):
        require(isinstance(cfg.get(key), str) and '_demo_' in cfg[key], 'config: missing demo resource ' + key)
    require(cfg.get('method_params') == {}, 'config: M1 does not perform fine-tuning')
    require(cfg.get('evaluation') == {'reference_policy': 'paired_original', 'extra_reference_policies': [], 'prediction_types': ['model', 'knn', 'combined']}, 'config: reference/prediction policy mismatch')
    checks.append('M1 config has required resource IDs and paired-original policy')
    local = bundle['b_local_inputs']
    require(local.get('scope') == 'B-local synthetic proposal; not A-owned samples.json', 'inputs: local scope missing')
    require(local.get('class_names') == CLASS_NAMES, 'inputs: class order mismatch')
    require(local.get('feature_pipeline_id') == 'feat_demo_fixed', 'inputs: fixed feature pipeline mismatch')
    samples = local.get('items')
    require(isinstance(samples, list) and len(samples) == 20, 'inputs: expected 20 mock samples')
    by_id = {}
    for item in samples:
        require(isinstance(item, dict), 'inputs: invalid sample')
        sid = item.get('sample_id')
        require(isinstance(sid, str) and re.fullmatch(r'cifar10_v1_train_\d{6}', sid), 'inputs: invalid sample ID')
        require(sid not in by_id, 'inputs: duplicate sample ID')
        require(type(item.get('class_id')) is int and 0 <= item['class_id'] < 10, 'inputs: invalid class ID')
        require(item.get('role') in ('base', 'episode'), 'inputs: invalid role')
        vec = item.get('feature_vector')
        require(isinstance(vec, list) and len(vec) == 128 and all(number(x) for x in vec), 'inputs: invalid synthetic feature')
        require(sum(x*x for x in vec) > 0, 'inputs: zero feature')
        by_id[sid] = item
    require(Counter(x['class_id'] for x in samples) == {i: 2 for i in range(10)}, 'inputs: class balance mismatch')
    require(Counter((x['class_id'], x['role']) for x in samples) == {(i, role): 1 for i in range(10) for role in ('base', 'episode')}, 'inputs: per-class role mismatch')
    checks.append('20 unique synthetic sample IDs, two per class, one base and one episode')
    checks.append('mock feature vectors are finite, nonzero and 128-dimensional')
    frames = []
    for name, bank_id, method in [('predictions_before', cfg['memory_bank_id'], 'M0'), ('predictions_after_m1', 'bank_demo_retain', 'M1')]:
        frame = bundle[name]
        require(frame.get('method') == method, name + ': method mismatch')
        require(frame.get('comparison_group_id') == cfg['comparison_group_id'], name + ': comparison group mismatch')
        require(frame.get('deletion_request_id') == cfg['deletion_request_id'], name + ': deletion request mismatch')
        rows = frame.get('items')
        require(isinstance(rows, list) and len(rows) == 20, name + ': expected 20 rows')
        require(all(type(frame.get(key)) is int for key in ('total', 'limit', 'offset')) and frame.get('total') == 20 and frame.get('limit') == 20 and frame.get('offset') == 0, name + ': pagination mismatch')
        memory = samples if method == 'M0' else [x for x in samples if x['role'] == 'base']
        rows_by_id = {}
        for row in rows:
            require(isinstance(row, dict), name + ': expected prediction object')
            sid = row.get('sample_id')
            require(isinstance(sid, str) and sid in by_id and sid not in rows_by_id, name + ': unknown/duplicate sample')
            rows_by_id[sid] = row
            require(not any(key in row for key in ('label', 'labels', 'class_id', 'true_label', 'ground_truth')), name + ': prediction contains ground truth')
            expected = {'schema_version': '1.1', 'run_mode': 'mock', 'experiment_id': 'exp_demo_before' if method == 'M0' else 'exp_demo_after_m1', 'model_id': cfg['original_model_id'], 'checkpoint_id': 'ckpt_demo_original_200', 'phase': 'additional_training', 'step': 200, 'modality': 'image', 'class_names': CLASS_NAMES, 'memory_bank_id': bank_id, 'feature_pipeline_id': local['feature_pipeline_id'], 'eval_set': 'forget' if by_id[sid]['role'] == 'episode' else 'retain'}
            for key, value in expected.items():
                require(row.get(key) == value and (key != 'step' or type(row.get(key)) is int), name + ': metadata mismatch: ' + key)
            for field in ('model_probs', 'knn_probs', 'combined_probs'):
                probability(row.get(field), name + '.' + field)
            if 'cnn_probs' in row:
                probability(row['cnn_probs'], name + '.cnn_probs')
                require(close(row['cnn_probs'], row['model_probs']), name + ': cnn alias mismatch')
            ranked = sorted(((cosine(by_id[sid]['feature_vector'], item['feature_vector']), item['sample_id']) for item in memory if item['sample_id'] != sid), key=lambda x: (x[0], x[1]))[:5]
            require(row.get('neighbor_ids') == [x[1] for x in ranked], name + ': k=5/self-exclusion/distance ordering mismatch')
            distances = row.get('neighbor_distances')
            require(isinstance(distances, list) and len(distances) == 5 and all(number(x) and 0 <= x <= 2 for x in distances), name + ': invalid cosine distances')
            require(close(distances, [x[0] for x in ranked]), name + ': cosine distance mismatch')
            votes = Counter(by_id[x[1]]['class_id'] for x in ranked)
            require(close(row['knn_probs'], [votes[i]/5 for i in range(10)]), name + ': uniform k-NN vote mismatch')
            require(close(row['combined_probs'], [0.8*m + 0.2*k for m, k in zip(row['model_probs'], row['knn_probs'])]), name + ': 0.8/0.2 combination mismatch')
            labels = row.get('predicted_labels')
            require(isinstance(labels, dict) and all(type(labels.get(kind)) is int for kind in ('model', 'knn', 'combined')), name + ': predicted labels must be integers')
            require(labels == {kind: max(range(10), key=lambda i: row[kind + '_probs'][i]) for kind in ('model', 'knn', 'combined')}, name + ': argmax mismatch')
        require(set(rows_by_id) == set(by_id), name + ': sample coverage mismatch')
        frames.append(rows_by_id)
    checks.extend(['prediction metadata matches config, class order and sample IDs', 'all probability vectors are finite normalized 10-class arrays', 'neighbors are exactly five, exclude self and obey cosine distance with ID ties', 'k-NN probabilities equal uniform neighbor votes', 'combined probabilities equal 0.8 model + 0.2 k-NN', 'predicted labels match argmax with first-index tie breaking', 'prediction records contain no ground-truth labels'])
    require(all(frames[0][sid]['model_probs'] == frames[1][sid]['model_probs'] for sid in by_id), 'M1 changed model probabilities')
    require(any(not close(frames[0][sid]['combined_probs'], frames[1][sid]['combined_probs']) for sid in by_id), 'M1 fixture must illustrate a changed combined prediction')
    require(all(by_id[n]['role'] == 'base' for row in frames[1].values() for n in row['neighbor_ids']), 'M1 retained an episode neighbor')
    checks.append('M1 keeps CNN/checkpoint identity and uses a new retain-only mock memory bank')
    hist = bundle['history']
    require(hist.get('experiment_id') == 'exp_demo_before' and hist.get('model_id') == cfg['original_model_id'], 'history: resource mismatch')
    require(hist.get('history') == cfg['history'] and hist.get('schedule_id') == 'schedule_demo_early', 'history: schedule mismatch')
    history_rows = hist.get('items')
    require(isinstance(history_rows, list) and [x.get('step') for x in history_rows] == [0, 40, 100, 160, 200], 'history: checkpoint steps mismatch')
    for item in history_rows:
        require(type(item['step']) is int and item.get('phase') == 'additional_training', 'history: step/phase mismatch')
        require(item.get('checkpoint_id') == 'ckpt_demo_original_' + str(item['step']), 'history: checkpoint mismatch')
        require(item.get('loss') is None and item.get('accuracy') is None and item.get('prediction_gap') is None and item.get('status') == 'pending', 'history: uncomputed metrics must be null/pending')
    checks.append('history links correct checkpoints and leaves uncomputed metrics null/pending')
    return checks
