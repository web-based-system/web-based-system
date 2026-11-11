"""Validate the pinned aran algorithm through the full local A pipeline."""
from datetime import datetime,timezone
import io
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data_pipeline.io import file_hash,write_json

def main():
    report={"status":"FAIL","checked_at_utc":datetime.now(timezone.utc).isoformat(),"run_mode":"mock",
            "upstream_branch":"aran","upstream_commit":"70721a52e4cfa360a14eb04846ce0af9517f1fc2",
            "base_commit":"4b27ea539081e75bcb9ead66fb99ca08a38cd15d",
            "api_interface_source":"18dd7ff",
            "preserved_branch_head":"b4880ba80722786ee79280209211aa225cf575d0",
            "python":platform.python_version(),"downloaded_official_data":False,"push_performed_by_validator":False,
            "formal_data_status":"NOT_RUN","joint_team_status":"BLOCKED"}
    parent=ROOT/".test-tmp"
    parent.mkdir(exist_ok=True)
    previous_demo=ROOT/"artifacts/a_step1_demo/bundle.json"
    before=file_hash(previous_demo) if previous_demo.is_file() else None
    try:
        with tempfile.TemporaryDirectory(dir=parent,prefix="aran-matrix-") as directory:
            output=Path(directory)/"matrix"
            result=subprocess.run([sys.executable,"-B","-X","utf8",str(ROOT/"scripts/prepare_a_step1_matrix.py"),
                                   "--config",str(ROOT/"configs/a_step1_aran_mock.json"),"--output",str(output)],cwd=ROOT)
            if result.returncode:
                raise RuntimeError("Aran matrix CLI failed")
            matrix=json.loads((output/"matrix_report.json").read_text(encoding="utf-8"))
            assert matrix["status"]=="PASS" and len(matrix["cases"])==8
            report["cases"]=matrix["cases"]
            report["exact_regeneration"]="All 8 cases: bundle IDs, CSV/image hashes and source mapping files identical"
            ids={}
            for case in matrix["cases"]:
                meta=json.loads((output/case["case"]/"bundle.json").read_text(encoding="utf-8"))
                source=json.loads((output/case["case"]/"selection_source.json").read_text(encoding="utf-8"))
                validation=json.loads((output/case["case"]/"validation_report.json").read_text(encoding="utf-8"))
                assert source["commit"]==report["upstream_commit"] and validation["status"]=="PASS"
                assert {"selection_source.json","upstream_id_map.csv"} <= set(meta["files"])
                key=meta["dataset_id"],meta["seed"]
                assert ids.setdefault(key,meta["split_id"])==meta["split_id"]
            if before:
                old=json.loads(previous_demo.read_text(encoding="utf-8"))
                assert ids[("cifar10",21)]!=old["split_id"],"Do not reuse an existing split ID for another algorithm"
                assert file_hash(previous_demo)==before
                report["previous_demo_preserved"]=True
        suite=unittest.defaultTestLoader.discover(str(ROOT/"tests"),pattern="test_*.py")
        stream=io.StringIO()
        result=unittest.TextTestRunner(stream=stream,verbosity=1).run(suite)
        report["unit_tests"]={"status":"PASS" if result.wasSuccessful() else "FAIL","run":result.testsRun,
                              "failures":len(result.failures),"errors":len(result.errors),
                              "skipped":len(result.skipped),"output":stream.getvalue()}
        if not result.wasSuccessful():
            raise RuntimeError(stream.getvalue())
        report["status"]="PASS"
    except Exception as exc:
        report["error"]=str(exc)
    report["source_sha256"]={p.relative_to(ROOT).as_posix():file_hash(p)
        for folder in ("data_pipeline","configs","backend","frontend") for p in sorted((ROOT/folder).rglob("*"))
        if p.is_file() and p.suffix in (".py",".json",".html",".md",".txt",".zip") and "__pycache__" not in p.parts}
    write_json(ROOT/"reports/a_step1_aran_validation.json",report)
    print(f'Aran integration: {report["status"]}; {len(report.get("cases",[]))} mock cases; {report.get("unit_tests",{}).get("run","not run")} unit tests')
    if report.get("error"):
        print(report["error"])
    return 0 if report["status"]=="PASS" else 1

if __name__=="__main__":
    raise SystemExit(main())
