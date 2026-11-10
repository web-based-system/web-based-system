"""Run saved-evidence, mock-contract and current-main API validation separately."""
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


def main():
    for script in ('audit_handoff.py','compare_cnn_reference.py','verify_b_step1.py','verify_b_step1_backend.py'):
        result=subprocess.run([sys.executable,'-B','-X','utf8',str(ROOT/'scripts'/script)],cwd=ROOT)
        if result.returncode:
            return result.returncode
    sys.path.insert(0,str(ROOT))
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test_*.py')
    stream=io.StringIO()
    result=unittest.TextTestRunner(stream=stream,verbosity=1).run(suite)
    report={'checked_at_utc':datetime.now(timezone.utc).isoformat(),'backend_base_commit':'769292d',
            'status':'PASS' if result.wasSuccessful() else 'FAIL','tests_run':result.testsRun,
            'failures':len(result.failures),'errors':len(result.errors),'output':stream.getvalue(),
            'note':'Includes the same 23 canonical contract tests also run by verify_b_step1.py; do not double count.'}
    (ROOT/'reports/b_step1_unit_tests.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(f"Unit tests: {report['status']}, {result.testsRun} tests")
    if not result.wasSuccessful():
        print(stream.getvalue())
        return 1
    fieldnames=['check_id','step','status','owner','experiment_id','evidence_path','checked_at_utc','notes']
    rows=[['S1-01',1,'PASS','B','','reports/evidence_audit.json',report['checked_at_utc'],'Historical public baseline evidence verified; no retraining'],
          ['S1-02',1,'BLOCKED','B+C','','ml/docs/PUBLIC_CODE_SOURCES.md',report['checked_at_utc'],'New CNN comparison reference pinned; original historical commit and C review remain unverified']]
    for check_id,owner in [('S1-03','A'),('S1-04','A'),('S1-05','A'),('S1-06','A'),('S1-07','A+C'),('S1-08','A'),('S1-09','C+D')]:
        rows.append([check_id,1,'NOT_RUN',owner,'','','','Real data / UI evidence not verified by synthetic API checks'])
    rows.append(['S1-10',1,'BLOCKED','A+B+C+D','','reports/backend_step1_validation.json',report['checked_at_utc'],'B inputs consume current six APIs in eight mock cases; prediction/history APIs and D UI are absent'])
    with (ROOT/'verification_results.csv').open('w',encoding='utf-8',newline='') as output:
        writer=csv.writer(output)
        writer.writerow(fieldnames)
        writer.writerows(rows)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
