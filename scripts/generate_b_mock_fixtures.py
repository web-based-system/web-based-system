"""Deterministically build B-local synthetic PDF v1.1 contract proposals."""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.b_step1_contract import CLASS_NAMES, cosine, validate_bundle


def build():
    common = {'schema_version': '1.1', 'run_mode': 'mock'}
    cfg = dict(common, operation='unlearn', dataset_id='cifar10', dataset_version='v1', split_id='split_demo_001', deletion_request_id='del_demo_s1', seed=21, scenario='S1', history='early', model_variant='B1', method='M1', base_model_id='model_demo_base', original_model_id='model_demo_original_early', reference_model_id='model_demo_reference_early', memory_bank_id='bank_demo_full', comparison_group_id='cmp_demo_001', method_params={}, evaluation={'reference_policy': 'paired_original', 'extra_reference_policies': [], 'prediction_types': ['model', 'knn', 'combined']})
    samples = []
    for c in range(10):
        for role_index, role in enumerate(('base', 'episode')):
            vector = [0.0] * 128
            vector[c] = 1.0
            vector[10] = (c + 1) / 20
            vector[11] = role_index / 20
            samples.append({'sample_id': 'cifar10_v1_train_' + format(2*c + role_index, '06d'), 'class_id': c, 'role': role, 'feature_vector': vector})
    local = dict(common, scope='B-local synthetic proposal; not A-owned samples.json', class_names=CLASS_NAMES, feature_pipeline_id='feat_demo_fixed', items=samples)
    def predictions(after):
        memory = [x for x in samples if x['role'] == 'base'] if after else samples
        items = []
        for sample in samples:
            ranked = sorted(((cosine(sample['feature_vector'], item['feature_vector']), item['sample_id'], item['class_id']) for item in memory if item['sample_id'] != sample['sample_id']), key=lambda x: (x[0], x[1]))[:5]
            votes = Counter(x[2] for x in ranked)
            model = [0.55 if i == sample['class_id'] else 0.05 for i in range(10)]
            knn = [votes[i]/5 for i in range(10)]
            combined = [round(0.8*m + 0.2*k, 12) for m, k in zip(model, knn)]
            row = dict(common, experiment_id='exp_demo_after_m1' if after else 'exp_demo_before', model_id=cfg['original_model_id'], checkpoint_id='ckpt_demo_original_200', phase='additional_training', step=200, sample_id=sample['sample_id'], eval_set='forget' if sample['role'] == 'episode' else 'retain', modality='image', class_names=CLASS_NAMES, memory_bank_id='bank_demo_retain' if after else 'bank_demo_full', feature_pipeline_id=local['feature_pipeline_id'], model_probs=model, knn_probs=knn, combined_probs=combined, neighbor_ids=[x[1] for x in ranked], neighbor_distances=[x[0] for x in ranked])
            row['predicted_labels'] = {kind: max(range(10), key=lambda i: row[kind + '_probs'][i]) for kind in ('model', 'knn', 'combined')}
            items.append(row)
        return dict(common, method='M1' if after else 'M0', comparison_group_id=cfg['comparison_group_id'], deletion_request_id=cfg['deletion_request_id'], items=items, total=20, limit=20, offset=0)
    history = dict(common, experiment_id='exp_demo_before', model_id=cfg['original_model_id'], history='early', schedule_id='schedule_demo_early', items=[{'step': step, 'phase': 'additional_training', 'checkpoint_id': 'ckpt_demo_original_' + str(step), 'loss': None, 'accuracy': None, 'prediction_gap': None, 'status': 'pending'} for step in (0, 40, 100, 160, 200)])
    return {'experiment_config': cfg, 'b_local_inputs': local, 'predictions_before': predictions(False), 'predictions_after_m1': predictions(True), 'history': history}


if __name__ == '__main__':
    bundle = build()
    validate_bundle(bundle)
    target = ROOT / 'fixtures'
    target.mkdir(parents=True, exist_ok=True)
    for name, doc in bundle.items():
        (target / (name + '.json')).write_text(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print('Wrote 5 explicitly synthetic B-local fixture files.')
