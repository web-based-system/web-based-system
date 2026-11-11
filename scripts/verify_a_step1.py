"""Verify A's 8 mock cases, exact regeneration, legacy import and full unit suite."""
from datetime import datetime, timezone
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data_pipeline import prepare_data
from data_pipeline.io import write_json
from data_pipeline.providers import SyntheticProvider
from data_pipeline.validation import validate_bundle

def main():
    report={"checked_at_utc":datetime.now(timezone.utc).isoformat(),"run_mode":"mock","status":"FAIL",
            "downloaded_official_data":False,"push_performed_by_validator":False,"cases":[],
            "formal_data_status":"NOT_RUN","joint_team_status":"BLOCKED"}
    parent=ROOT/".test-tmp"
    parent.mkdir(exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=parent,prefix="a-matrix-") as temp:
            temp=Path(temp)
            split_ids={}
            for dataset in ("cifar10","svhn"):
                for seed in (21,42):
                    for scenario in ("S1","S2"):
                        config={"schema_version":"1.1","operation":"prepare_data","run_mode":"mock","dataset_id":dataset,
                                "dataset_version":"v1","seed":seed,"scenario":scenario,"source":{"type":"synthetic"}}
                        name=f"{dataset}_{seed}_{scenario}"
                        result=prepare_data(config,{},temp/name)
                        again=prepare_data(config,{},temp/(name+"_repeat"))
                        first=json.loads((temp/name/"bundle.json").read_text(encoding="utf-8"))
                        second=json.loads((temp/(name+"_repeat")/"bundle.json").read_text(encoding="utf-8"))
                        assert first==second,"Regenerated content identities/file hashes differ"
                        assert first["files"]==second["files"]
                        prior=split_ids.setdefault((dataset,seed),result["split_id"])
                        assert prior==result["split_id"],"Scenario changed the source split"
                        validated=validate_bundle(temp/name,SyntheticProvider(dataset))
                        report["cases"].append({"dataset_id":dataset,"seed":seed,"scenario":scenario,"status":"PASS",
                                                "split_id":result["split_id"],"deletion_request_id":result["deletion_request_id"],
                                                "exact_bundle_regeneration":True,"split_counts":validated["split_counts"],
                                                "base_count":validated["base_count"],"episode_count":validated["episode_count"]})
                        print(name+": PASS (including exact regenerated file hashes)",flush=True)
            for dataset in ("cifar10","svhn"):
                assert split_ids[(dataset,21)]!=split_ids[(dataset,42)],"Changing seed did not change split"
            if (ROOT/"backend_api/splits.py").is_file():
                # Exercise the saved-CSV adapter with the actual existing backend generator.
                sys.path.insert(0,str(ROOT/"backend_api"))
                import datasets, splits, deletions
                provider=SyntheticProvider()
                with patch.object(datasets,"load_labels",lambda dataset, part: provider.get_labels(part)),patch.object(splits,"SPLIT_DIR",str(temp/"legacy")):
                    old=splits.generate("cifar10",21)
                    deletion=deletions.generate(old["folder"],"S1",21)
                    options={"dataset_id":"cifar10","dataset_version":"v1","seed":21,"scenario":"S1",
                             "split_dir":str(temp/"legacy"/old["folder"]),"deletion_dir":str(temp/"legacy"/deletion["folder"])}
                    config={"schema_version":"1.1","run_mode":"mock","dataset_id":"cifar10","dataset_version":"v1",
                            "seed":21,"scenario":"S1","source":{"type":"synthetic"},
                            "selector":{"factory":"data_pipeline.backend_snapshot:create_selector","options":options}}
                    prepare_data(config,{},temp/"imported")
                    for filename in ("split_manifest.csv","train_labels.csv","validation_labels.csv","public_test_labels.csv",
                                     "private/holdout_labels.csv","deletion_manifest.csv"):
                        assert (temp/"imported"/filename).read_bytes()==(temp/"cifar10_21_S1"/filename).read_bytes(),filename
                    report["legacy_backend_import"]={"status":"PASS","preserved_selection_and_labels":True,
                                                     "scope":"existing generator + CSV adapter, synthetic labels; not API/DB/UI"}
            else:
                report["legacy_backend_import"]={"status":"NOT_RUN","reason":"The latest aran base removed backend_api; CSV adapter unit tests still run"}
        suite=unittest.defaultTestLoader.discover(str(ROOT/"tests"),pattern="test_*.py")
        stream=io.StringIO()
        result=unittest.TextTestRunner(stream=stream,verbosity=1).run(suite)
        report["unit_tests"]={"run":result.testsRun,"failures":len(result.failures),"errors":len(result.errors),
                              "status":"PASS" if result.wasSuccessful() else "FAIL","output":stream.getvalue()}
        assert result.wasSuccessful(),stream.getvalue()
        report["status"]="PASS"
    except Exception as exc:
        report["error"]=str(exc)
    write_json(ROOT/"reports/a_step1_validation.json",report)
    rows=[]
    for check_id in range(3,9):
        rows.append({"check_id":f"S1-{check_id:02d}","step":1,"status":"NOT_RUN","owner":"A+C" if check_id==7 else "A",
                     "experiment_id":"","evidence_path":"reports/a_step1_validation.json","checked_at_utc":report["checked_at_utc"],
                     "notes":"Mock implementation checks only; official source dataset execution remains pending"})
    for check_id,owner in [("S1-09","C+D"),("S1-10","A+B+C+D")]:
        rows.append({"check_id":check_id,"step":1,"status":"BLOCKED","owner":owner,"experiment_id":"",
                     "evidence_path":"reports/a_step1_validation.json","checked_at_utc":report["checked_at_utc"],
                     "notes":"Actual-data API / D UI / all-module joint evidence still required"})
    path=ROOT/"reports/a_step1_verification_results.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f'A Step 1: {report["status"]}; {len(report["cases"])} mock cases; unit tests {report.get("unit_tests",{}).get("run","not run")}')
    if report.get("error"):
        print(report["error"])
    return 0 if report["status"]=="PASS" else 1

if __name__=="__main__":
    raise SystemExit(main())
