"""Run and regenerate all 8 A preparation cases with explicit mock/research config."""
import argparse
import copy
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data_pipeline import prepare_data, ProjectError
from data_pipeline.io import write_json
from data_pipeline.selection import selector_for_matrix

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    report={"status":"FAIL","checked_at_utc":datetime.now(timezone.utc).isoformat(),"cases":[]}
    created=False
    try:
        config=json.loads(args.config.read_text(encoding="utf-8"))
        selector_for_matrix(config.get("selector"),config["dataset_id"],config["dataset_version"])
        args.output.mkdir(parents=True,exist_ok=False)
        created=True
        report["run_mode"]=config["run_mode"]
        for dataset in ("cifar10","svhn"):
            for seed in (21,42):
                for scenario in ("S1","S2"):
                    selected=copy.deepcopy(config)
                    selected.update(dataset_id=dataset,seed=seed,scenario=scenario)
                    selected["selector"]=selector_for_matrix(config.get("selector"),dataset,config["dataset_version"])
                    name=f"{dataset}_seed{seed}_{scenario}"
                    first=prepare_data(selected,{},args.output/name)
                    prepare_data(selected,{},args.output/(name+"_repeat"))
                    meta=json.loads((args.output/name/"bundle.json").read_text(encoding="utf-8"))
                    repeated=json.loads((args.output/(name+"_repeat")/"bundle.json").read_text(encoding="utf-8"))
                    if meta!=repeated:
                        raise ProjectError("NOT_REPRODUCIBLE","Regenerated IDs or hashes differ",{"case":name})
                    report["cases"].append({"case":name,"status":"PASS","split_id":first["split_id"],
                                            "deletion_request_id":first["deletion_request_id"],"exact_regeneration":True})
                    print(name+": PASS",flush=True)
        report["status"]="PASS"
        report["scope"]="Local A data and regeneration; C/D and whole-team completion are separate"
    except Exception as exc:
        report["error"]=exc.as_dict() if isinstance(exc,ProjectError) else {"message":str(exc)}
    if created:
        write_json(args.output/"matrix_report.json",report)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return 0 if report["status"]=="PASS" else 1

if __name__=="__main__":
    raise SystemExit(main())
