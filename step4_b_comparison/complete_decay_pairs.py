"""Resume from run_decay_pairs.py's frozen Base validation receipt and finish all audits."""
from contextlib import redirect_stdout

import run
from run_decay_pairs import CAMPAIGN, NEW_PAIRS, log_event


def main():
    plan = run.read_json(CAMPAIGN / "protocol.json")
    protocol_hash = run.file_sha256(CAMPAIGN / "protocol.json")
    val_file = CAMPAIGN / "validation_selection.json"
    validation = run.read_json(val_file)
    if (plan["new_pairs"] != NEW_PAIRS or validation["protocol_sha256"] != protocol_hash
            or plan["source_sha256"] != run.implementation_hash()
            or plan["runner_sha256"] != run.file_sha256(run.HERE / "run_decay_pairs.py")):
        raise ValueError("The frozen inputs or recipe source changed")
    selection_hash = run.file_sha256(val_file)
    run.BASE_CANDIDATES.update({k:v["changes"] for k,v in NEW_PAIRS.items()})
    raw = run.WORK / "raw"
    with (CAMPAIGN/"execution.log").open("a",encoding="utf8",buffering=1) as out, redirect_stdout(out), run.threadpool_limits(limits=1):
        runtime = run.gpu_report()
        if runtime != plan["runtime"]:
            raise ValueError("Runtime mismatch")
        sources = {s["profile"]:s for s in run.validate_inputs(run.WORK/"B_Step2",raw,run.EXPECTED_PROFILES)}
        completed = []
        for profile in run.EXPECTED_PROFILES:
            for key in NEW_PAIRS:
                root = run.OUT / "formal" / key
                config = run.config_for(profile,"B2",runtime,base_candidate=key,protocol_sha256=protocol_hash,
                                        locked_selection_sha256=selection_hash)
                stage = run.candidate_base(profile,key,sources[profile],runtime,raw,protocol_hash)
                if stage["checkpoint_sha256"] != validation["validation"][profile][key]["checkpoint_sha256"]:
                    raise ValueError((profile,key,"selected Base"))
                index_file = root/"indexes"/(profile+".json")
                previous = run.read_json(index_file) if index_file.exists() else {}
                if previous.get("verification_report") and len(previous.get("jobs",{}))==61:
                    index = run.ConditionRun(root,profile,{**config, **{k:stage[k] for k in (
                        "source_profile","memory_selection_policy","split_id","split_hash","deletion_request_id",
                        "deletion_request_hash","base_model_id","feature_pipeline_id")}},stage).index
                else:
                    index = run.execute_condition(root,profile,config,stage,raw)
                report = run.read_json(root/index["verification_report"])
                failures = {r["check_id"] for r in report["failures"]}
                if failures and (key!="decay_stop" or not failures.issubset({"S3-01","S3-12"})):
                    raise ValueError((key,profile,failures))
                if not failures and (index["status"]!="PASS" or not index["research_verified"]):
                    raise ValueError((key,profile,index["status"]))
                completed.append({"profile":profile,"candidate":key,"id":index["comparison_group_id"],
                                  "initial_verification":index["verification_report"],"initial_status":index["status"]})
                if not previous.get("verification_report"):
                    log_event(f"Formal evaluation {len(completed)}/24 {profile} {key} (initial verifier {index['status']})")
        run.freeze(CAMPAIGN/"evaluated.json",{"status":"EVALUATED","new":completed,"protocol_sha256":protocol_hash,
                   "selection_sha256":selection_hash})
        log_event("All 24 experiments evaluated; stopping-rule verification is recorded separately.")


if __name__=="__main__":
    main()
    from audit_decay_stopping import main as finish_verification
    finish_verification()
