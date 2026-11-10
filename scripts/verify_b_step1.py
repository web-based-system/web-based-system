"""Check B-local mock fixtures and negative controls, without ML dependencies."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.b_step1_contract import load_bundle, validate_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixtures', type=Path, default=ROOT / 'fixtures')
    parser.add_argument('--report', type=Path, default=ROOT / 'artifacts' / 'exp_demo_contract_validation' / 'validation_report.json')
    args = parser.parse_args()
    report = {'schema_version': '1.1', 'run_mode': 'mock', 'scope': 'B-local fixture contract proposal only; no team integration or research completion claim', 'checked_at_utc': datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'), 'checks': [], 'status': 'FAIL'}
    try:
        report['checks'] = [{'name': name, 'status': 'PASS'} for name in validate_bundle(load_bundle(args.fixtures))]
        report['fixture_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.fixtures.glob('*.json'))}
        suite = unittest.defaultTestLoader.discover(str(ROOT / 'tests'), pattern='test_b_step1_contract.py')
        stream = io.StringIO()
        result = unittest.TextTestRunner(stream=stream, verbosity=1).run(suite)
        report['negative_control_suite'] = {'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors), 'output': stream.getvalue(), 'note': 'Suite uses checked-in fixtures; --fixtures changes only the direct validation input.'}
        report['status'] = 'PASS' if result.wasSuccessful() else 'FAIL'
    except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
        report['error'] = str(exc)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(report['status'] + ': ' + str(len(report['checks'])) + ' contract checks; ' + str(report.get('negative_control_suite', {}).get('tests_run', 0)) + ' unittest cases.')
    print('Report: ' + str(args.report))
    print('Scope: B-local mock only; S1-10 team integration remains unverified.')
    if 'error' in report:
        print(report['error'])
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
