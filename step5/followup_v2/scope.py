"""All final experiments here are additive. Do not overwrite prior data, models or results."""
import hashlib
import sys
import os
from pathlib import Path
from contextlib import contextmanager
import tempfile
import time

HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]
SUP=WORK/"step5/supplement_v1"
sys.path.insert(0,str(SUP))
import common as su
from common import save, read, records, table, now, sha, rel, require, hist, sha256_json

ROOT=HERE/"results"
OLD=WORK/"step5/results"
PRIOR=SUP/"results"
LOCK=ROOT/"plan.json"
ARM=["v2","fixed60","rate60","no_restore","common_rate"]
ARCHIVE=["M0","M1","M2","M3","M4"]
HOLD=["v2","v1","Ref"]
KINDS=["model","knn","combined"]
KEY="M4_20on_100off"
DESIGN={
  "status": "Additional locked image evaluation after the first final assessment. No reselection.",
  "primary": KEY,
  "v2": "Previous validation winner, frozen. Older: 20 steps at 0.000025, use best monitored CE at 10/20. Recent: 100 at 0.0003.",
  "fixed60": "Remove all exposure history. Adam 0.0002 × 60 steps. Same 120 updates per early/late pair.",
  "rate60": "Keep v2 rates, 60/60 steps without monitoring.",
  "no_restore": "Keep v2 rates and caps. Use last weights without monitoring.",
  "common_rate": "Same per-case steps and monitoring as v2. Both rates 0.0002. Only remove rate adaptation.",
  "schedule": "Identical wide_decay Originals, retain-only memory, paired_original references, unchanged Retain batch prefixes and seed-specific validation monitor. Aegis unchanged.",
  "standard_sets": "Use the already fixed Forget, Retain, Validation and Public Test. Public Test is reused, not new evidence independent of the previous study. Use exactly the previous class-matched MIA IDs.",
  "new_holdout": "Supplementary student-managed label-masked assessment. One shared set per dataset, 50 per class. Restrict to official test IDs never in any prior Public Test or Holdout for either seed/scenario. Remove exact duplicate images, also checking the entire official train. All v1/v2 and paired_original checkpoints on the same inputs.",
  "salt": "project6-followup-v2-2026-v1/",
  "choice": "Select lowest salted SHA256 of canonical ID per class. Never replace the archived split or choose a policy using results.",
  "raw_scores": "Three probability kinds. Primary comparisons are classifier-only. Reduce within each history then average histories with equal weight."
}


def guard_predict():
    def audit(event,args):
        if event!="open" or not isinstance(args[0], (bytes,str)):return
        path=Path(os.path.abspath(os.fsdecode(args[0])))
        require("private" not in path.parts and path.name not in
                ["test_batch","test_32x32.mat","evaluation_labels.csv","holdout_labels.csv"]
                and "final_eval" not in path.parts,"Prohibited data access during prediction")
    sys.addaudithook(audit)


def check(f,h):
    require(sha(f)==h,"Hash mismatch: "+str(f))


@contextmanager
def stage(name):
    dest=ROOT/name
    require(not dest.exists(),"Refusing to overwrite "+str(dest))
    with tempfile.TemporaryDirectory(dir=ROOT) as scratch:
        out=Path(scratch)/name
        out.mkdir()
        start=now()
        t=time.perf_counter()
        yield out
        dig={f.relative_to(out).as_posix():sha(f) for f in sorted(out.rglob("*")) if f.is_file()}
        save(out/"receipt.json",dict(plan_sha256=sha(LOCK),started=start,finished=now(),
                                      seconds=time.perf_counter()-t,files=dig))
        out.rename(dest)
    print(name,"saved",len(dig),"files",flush=True)


def verify(name,private=False):
    folder=ROOT/name
    receipt=read(folder/"receipt.json")
    check(LOCK,receipt["plan_sha256"])
    for k,h in receipt["files"].items():
        if private or not k.startswith("private/"):check(folder/k,h)
    return receipt


def freeze_plan():
    require(not ROOT.exists(),"New output folder required")
    previous=read(PRIOR/"verification.json")
    require(previous["status"]=="PASS" and not previous["public_test_evaluated"]
            and not previous["holdout_evaluated"],"Validation-only requirement failed")
    registered={}
    for name in ["selection.json","confirmation.json","equal_budget.json","protocol.json"]:
        val=previous["files"][name]
        check(PRIOR/name,val)
        registered[rel(PRIOR/name)]=val
    registered.update(read(PRIOR/"protocol.json")["hashes"])
    require(read(PRIOR/"selection.json")["picks"]["best_A_100"]==KEY,"Not the locked validation candidate")
    cases=[]
    for x in read(PRIOR/"confirmation.json")["cases"]:
        item=next(r for r in x["results"] if KEY in r["policy_ids"])
        registered[item["path"]]=item["sha256"]
        c=x["case"]
        name=c["id"].rsplit("_",1)[0]
        idx=read(su.WIDE/"indexes"/(name+".json"))
        base=rel(Path(idx["source"]["base_checkpoint"]))
        registered[base]=idx["source"]["checkpoint_sha256"]
        cases.append(dict(**c,profile=name,base_path=base,selected_checkpoint=item["path"],
                          selected=item["selected"], source=idx["source"]))
    for k in ["scope.py","train.py"]:
        registered[rel(HERE/k)]=sha(HERE/k)
    require(len(cases)==16,"Incomplete v2 checkpoint list")
    for k,h in registered.items():check(WORK/k,h)
    ROOT.mkdir()
    save(LOCK,dict(locked_at=now(),selection_at=previous["locked_at"],design=DESIGN,cases=cases,
                   hashes=registered,model_reselection=False,finalization_id=hist._identity("final")))


def verify_plan():
    plan=read(LOCK)
    require(plan["design"]==DESIGN,"Experiment plan changed")
    for k,h in plan["hashes"].items():check(WORK/k,h)
    return plan
