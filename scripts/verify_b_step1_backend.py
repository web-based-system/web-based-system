"""Exercise main's six Step 1 APIs with isolated synthetic data and B CSV consumption."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=ROOT / 'reports/backend_step1_validation.json')
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / 'backend_api'))
    from ml.step1_backend_bridge import load_training_inputs
    config = json.loads((ROOT / 'fixtures/backend_step1_requests.json').read_text(encoding='utf-8'))
    report = {'checked_at_utc': datetime.now(timezone.utc).isoformat(), 'backend_base_commit': config['backend_base_commit'],
              'run_mode': 'mock', 'label_source': 'synthetic arrays injected only in this process',
              'downloaded_data': False, 'retrained_model': False, 'checks': [], 'cases': [],
              'known_limits': ['Not actual dataset verification', 'No prediction/history/model API in main',
                               'D UI and whole-team S1-10 remain unverified',
                               'Concurrent duplicate creation, cached artifact integrity, float-seed errors remain C follow-up']}
    examples = []

    def check(name, condition):
        report['checks'].append({'name': name, 'status': 'PASS' if condition else 'FAIL'})
        if not condition:
            raise AssertionError(name)

    # Temp DB/data never overwrite the backend's default instance/data folders.
    temp_parent = ROOT / '.test-tmp'
    temp_parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='b-step1-', dir=temp_parent) as tmp:
        runtime = Path(tmp)
        previous_database = os.environ.get('DATABASE_URL')
        os.environ['DATABASE_URL'] = 'sqlite:///' + (runtime / 'api.db').as_posix()
        module = None
        old_loader = None
        try:
            import numpy as np
            import app as module
            module.app.config['TESTING'] = True
            old_loader = module.datasets.load_labels
            original_split_root = module.splits.SPLIT_DIR
            module.splits.SPLIT_DIR = str(runtime / 'splits')
            # Counts do not assert official label distributions; no torchvision import.
            arrays = {(dataset, part): np.arange(50000 if part == 'train' else 10000, dtype=np.int64) % 10
                      for dataset in config['dataset_ids'] for part in ('train', 'test')}
            module.datasets.load_labels = lambda dataset, part: arrays[(dataset, part)]
            cli = module.app.test_cli_runner()
            initialized = cli.invoke(args=['init-db'])
            check('init-db CLI creates fresh tables', initialized.exit_code == 0)
            client = module.app.test_client()

            def call(method, route, payload=None, expected=200):
                response = client.open(route, method=method, json=payload)
                check(method + ' ' + route + ' status ' + str(expected), response.status_code == expected)
                body = response.get_json()
                examples.append({'method': method, 'path': route, 'request': payload, 'status': response.status_code, 'response': body})
                return body

            routes = config['routes']
            listed = call('GET', routes['datasets'])
            check('required datasets are listed', set(config['dataset_ids']) <= {item['id'] for item in listed})
            for dataset in config['dataset_ids']:
                summary = call('GET', routes['summary'].format(dataset_id=dataset))
                check(dataset + ' synthetic summary', summary['train']['count'] == 50000 and summary['test']['count'] == 10000)
                for seed in config['seeds']:
                    payload = {'dataset': dataset, 'seed': seed}
                    split = call('POST', routes['generate_split'], payload, expected=201)
                    check(dataset + ' split counts', {s['name']:s['count'] for s in split['sets']} == {'train':10000,'validation':2000,'public_test':2000,'holdout':500})
                    check(dataset + ' no split overlap', split['checks'] == {'duplicate_ids':0, 'sizes_ok':True})
                    queried = call('GET', routes['split'].format(id=split['id']))
                    check('split GET agrees with creation', queried == split)
                    cached = call('POST', routes['generate_split'], payload)
                    check('sequential split re-use', cached['id'] == split['id'])
                    check('same seed re-generates selection', module.splits.pick(dataset, seed) == module.splits.pick(dataset, seed))
                    for scenario in config['scenarios']:
                        payload = {'split_id':split['id'], 'scenario':scenario, 'seed':seed}
                        if scenario == 'S2':
                            payload['target_class'] = config['target_class']
                        deletion = call('POST', routes['create_deletion'], payload, expected=201)
                        detail = call('GET', routes['deletion'].format(id=deletion['id']))
                        cached = call('POST', routes['create_deletion'], payload)
                        check('sequential deletion re-use', cached['id'] == deletion['id'])
                        bridge = load_training_inputs(split, deletion, module.splits.SPLIT_DIR,
                                                      dataset_version=config['dataset_version'], run_mode='mock')
                        episode = {i['backend_image_id']:i['label'] for i in bridge['items'] if i['role']=='episode'}
                        check('B input matches deletion detail', episode == {i['image_id']:i['label'] for i in detail['episode_images']})
                        check('B IDs uniquely preserve all source indices', len({i['sample_id'] for i in bridge['items']}) == 10000)
                        check('Base/Episode counts', deletion['base_count'] == 9500 and deletion['episode_count'] == 500)
                        report['cases'].append({'dataset_id':dataset, 'seed':seed, 'scenario':scenario,
                                                'backend_split_id':split['id'], 'backend_deletion_request_id':deletion['id'],
                                                'base_count':9500, 'episode_count':500, 'manifest_sha256':split['manifest_sha256'],
                                                'episode_sha256':deletion['episode_sha256'], 'first_b_input':bridge['items'][0]})
            initialized = cli.invoke(args=['init-db'])
            check('init-db preserves existing rows', initialized.exit_code == 0)
            with module.app.app_context():
                check('four splits/eight requests preserved', module.Split.query.count()==4 and module.DeletionRequest.query.count()==8)
            call('GET', routes['split'].format(id=99999), expected=404)
            call('POST', routes['generate_split'], {'dataset':'unknown','seed':21}, expected=400)
            report['status'] = 'PASS'
        except Exception as exc:
            report['status'] = 'FAIL'
            report['error'] = f'{type(exc).__name__}: {exc}'
        finally:
            if module is not None:
                if old_loader is not None:
                    module.datasets.load_labels = old_loader
                    module.splits.SPLIT_DIR = original_split_root
                with module.app.app_context():
                    module.db.session.remove()
                    module.db.engine.dispose()
            if previous_database is None:
                os.environ.pop('DATABASE_URL', None)
            else:
                os.environ['DATABASE_URL'] = previous_database
    report['packages'] = {}
    for package in ('Flask','flask-restx','Flask-SQLAlchemy','SQLAlchemy','numpy'):
        try:
            report['packages'][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            report['packages'][package] = 'not installed'
    report['source_sha256'] = {str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted((ROOT/'backend_api').glob('*.py'))}
    report['passed'] = sum(c['status']=='PASS' for c in report['checks'])
    report['failed'] = sum(c['status']=='FAIL' for c in report['checks'])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    output = ROOT / 'artifacts/b_step1_backend_mock'
    output.mkdir(parents=True,exist_ok=True)
    (output/'api_examples.json').write_text(json.dumps({'run_mode':'mock','backend_base_commit':config['backend_base_commit'],'requests':examples},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(f"Backend Step 1: {report['status']}; {report['passed']} checks; {len(report['cases'])} cases")
    if report.get('error'):
        print(report['error'])
    return 0 if report['status']=='PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
