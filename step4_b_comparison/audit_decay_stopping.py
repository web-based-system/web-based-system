"""Recheck the exact saved experiments with the stopping rule stored in the Base model."""
import importlib.util
import math
import shutil
import sys
import uuid
from pathlib import Path

import torch

from collect import check, metric_map, read_csv
from run import EXPECTED_PROFILES, HERE, OUT, file_sha256, freeze, read_json, threadpool_limits, update_json
from run_decay_pairs import CAMPAIGN, NEW_PAIRS, log_event
from contracts.step2 import sha256_json


ROOT = OUT / "formal/decay_stop"
AUDITS = CAMPAIGN / "verification"
REVISED = CAMPAIGN / "verifier_v2/step3_verify.py"
ORIGINAL = HERE / "source/validation/step3_verify.py"
RULE = "validation_loss_patience1_restore_best"


def verifier():
    before = 'e.config.get("base_candidate") == "stopping"'
    after = 'e.base["model_config"].get("stopping") == "' + RULE + '"'
    legacy = ORIGINAL.read_text(encoding="utf8")
    check(legacy.count(before)==2 and REVISED.read_text(encoding="utf8")==legacy.replace(before,after),
          "the audit only changes the two early-stopping branches")
    spec = importlib.util.spec_from_file_location("decay_stopping_verifier_v2", REVISED)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_saved_base(index, profile):
    source = index["source"]
    base = Path(source["training_dir"])
    config = read_json(base / "config.json")
    check(config["base_candidate"]=="decay_stop" and config["model_config"]["stopping"]==RULE
          and config["model_config"]["weight_decay"]==0.0001, (profile,"registered recipe"))
    history = read_csv(base / "training_history.csv")
    losses = [float(r["validation_loss"]) for r in history]
    executed = len(history)
    selected = min(range(1,executed+1),key=lambda n: losses[n-1])
    check(all(math.isfinite(v) for v in losses) and 1<=executed<=5, (profile,"validation loss"))
    first_pause = next((n for n in range(2,executed+1) if losses[n-1]>=min(losses[:n-1])),5)
    check(executed==first_pause and all(int(r["epoch"])==n and int(r["step"])==190*n for n,r in enumerate(history,1)),
          (profile,"actual stop and updates"))
    cp_path = Path(source["base_checkpoint"])
    cp = torch.load(cp_path,map_location="cpu",weights_only=True)
    weights = torch.load(base/"checkpoints/base_weights.pt",map_location="cpu",weights_only=True)
    check(weights.keys()==cp["model_state_dict"].keys() and all(torch.equal(w,cp["model_state_dict"][k]) for k,w in weights.items()),
          (profile,"saved weights"))
    cost = read_json(base/"cost.json")
    manifest, = read_csv(base/"checkpoint_manifest.csv")
    schedule = read_json(base/"schedules/base_batches.json")
    selected_step = selected*190
    check(cp["epoch"]==cost["selected_epoch"]==selected and cp["step"]==int(manifest["step"])==schedule["selected_step"]==selected_step
          and cost["trained_epochs"]==executed and cost["gradient_updates"]==len(schedule["batches"])==executed*190
          and cp["checkpoint_id"]==manifest["checkpoint_id"] and cost["checkpoint_bytes"]==cp_path.stat().st_size
          and file_sha256(cp_path)==source["checkpoint_sha256"]==manifest["sha256"]
          and cp["schedule_id"]==schedule["checkpoint_schedule_id"]=="schedule_"+sha256_json(schedule["batches"][:selected_step])[:16]
          and all(float(s["step"])==selected_step for s in cp["optimizer_state_dict"]["state"].values()), (profile,"restored checkpoint and cost"))
    row = history[selected-1]
    for h in ("early","late"):
        m = metric_map(ROOT/index["jobs"]["evaluate_"+h+"_step000"]["path"])
        check(math.isclose(m["validation","model","accuracy",""],float(row["validation_accuracy"]),abs_tol=1e-7)
              and math.isclose(m["validation","model","cross_entropy",""],losses[selected-1],abs_tol=1e-5),
              (profile,h,"Base checkpoint versus validation scores at selected epoch"))
    return {"executed_epochs":executed,"selected_epoch":selected,"gradient_updates":executed*190,
            "selected_checkpoint_step":selected_step,"base_checkpoint_sha256":source["checkpoint_sha256"]}


def audited_index(profile, index=None):
    path = ROOT/"indexes"/(profile+".json")
    index = read_json(path) if index is None else index
    audit = read_json(AUDITS/(profile+".json"))
    reviewed = ROOT/audit["verification_report"]
    r = read_json(reviewed)
    check(audit["source_index_sha256"]==file_sha256(path)==r["condition_index_sha256"]
          and audit["verifier_sha256"]==file_sha256(REVISED) and audit["report_sha256"]==file_sha256(reviewed)
          and audit["id"]==index["comparison_group_id"] and r["research_verified"] and r["b_step3_status"]=="PASS"
          and not r["failures"] and sum(c["status"]=="PASS" for c in r["checks"])==12,(profile,"independent verification"))
    return {**index,"status":r["b_step3_status"],"research_verified":r["research_verified"],"verification_report":audit["verification_report"]}


def audit(profile, module):
    index_path = ROOT/"indexes"/(profile+".json")
    index = read_json(index_path)
    if (AUDITS/(profile+".json")).exists():
        audited_index(profile,index)
        return
    original_report = ROOT/index["verification_report"]
    original = read_json(original_report)
    failures = {item["check_id"] for item in original["failures"]}
    check(failures.issubset({"S3-01","S3-12"}) and len(index["jobs"])==61,(profile,"all other original checks"))
    details = verify_saved_base(index,profile)
    out = ROOT/("exp_"+str(uuid.uuid4()))
    out.mkdir()
    snapshot = out/"condition_index.json"
    shutil.copyfile(index_path,snapshot)
    cfg = {**read_json(original_report.parent/"config.json"),"experiment_id":out.name,"job_id":"job_"+str(uuid.uuid4()),
           "verifier_sha256":file_sha256(REVISED),"prior_verification_id":original_report.parent.name}
    result = module.verify_condition(cfg,{"condition_index":snapshot},out)
    report = out/"verification_report.json"
    check(result["metadata"]["research_verified"] and not read_json(report)["failures"],(profile,"corrected verification failed",report))
    record = {**details,"profile":profile,"id":index["comparison_group_id"],"source_index_sha256":file_sha256(index_path),
              "original_verification_report":index["verification_report"],"original_failures":sorted(failures),
              "verifier_sha256":file_sha256(REVISED),"verification_report":report.relative_to(ROOT).as_posix(),"report_sha256":file_sha256(report)}
    freeze(AUDITS/(profile+".json"),record)
    audited_index(profile,index)
    print("Verified",profile,details["executed_epochs"],details["selected_epoch"],flush=True)


def main():
    ready_only = "--ready" in sys.argv
    AUDITS.mkdir(parents=True,exist_ok=True)
    module = verifier()
    freeze(CAMPAIGN/"verification_revision.json",{
        "scope":"Verification only, all eight decay_stop conditions. Both initial and revised reports retained.",
        "change":"S3-01 and S3-12 select the existing early-stopping checks from the recorded Base stopping policy instead of a single candidate name.",
        "original_sha256":file_sha256(ORIGINAL),"revised_sha256":file_sha256(REVISED),
        "checks":12,"additional_evidence":"History, cost, optimizer step, saved weights, scheduled batches and both step-0 validation predictions."})
    with threadpool_limits(limits=1):
        for profile in EXPECTED_PROFILES:
            idx = ROOT/"indexes"/(profile+".json")
            if ready_only and (not idx.exists() or not read_json(idx).get("verification_report")):
                continue
            audit(profile,module)
    if ready_only:
        return
    evaluated = read_json(CAMPAIGN/"evaluated.json")
    check(evaluated["status"]=="EVALUATED" and evaluated["protocol_sha256"]==file_sha256(CAMPAIGN/"protocol.json")
          and evaluated["selection_sha256"]==file_sha256(CAMPAIGN/"validation_selection.json"),"frozen study")
    completed = []
    for item in evaluated["new"]:
        profile,key = item["profile"],item["candidate"]
        root = OUT/"formal"/key
        idx = audited_index(profile) if key=="decay_stop" else read_json(root/"indexes"/(profile+".json"))
        check(idx["status"]=="PASS" and idx["research_verified"] and idx["comparison_group_id"]==item["id"],(profile,key))
        completed.append({**item,"verification":idx["verification_report"],"verified_status":"PASS"})
    check(len(completed)==24 and {(d["profile"],d["candidate"]) for d in completed}=={(p,k) for p in EXPECTED_PROFILES for k in NEW_PAIRS},"coverage")
    freeze(CAMPAIGN/"formal_completion.json",{"status":"PASS","run_mode":"research","new":completed,
           "protocol_sha256":evaluated["protocol_sha256"],"selection_sha256":evaluated["selection_sha256"],
           "verification_revision_sha256":file_sha256(CAMPAIGN/"verification_revision.json")})
    log_event("All 24 research conditions passed, including all eight independently reverified stopping-policy cases.")


if __name__=="__main__":
    main()
