"""Reproduce B3 validation, checkpoint pairing and formal inference from the selected B2."""
import argparse
import csv
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

from ft import B, CHANGES, DEFAULT, NAMES, ROOT, SETTINGS, WORK, check, fit
from contracts.step2 import file_sha256, sha256_json
from ml import predict
from ml.history_training import _read_checkpoint
from ml.step3_prediction import EVAL_SETS, cache_context
from scripts.reproduce import ConditionRun, EXPECTED_PROFILES, implementation_hash, read_json, update_json
from scripts.run_step4 import PILOT, config_for, endpoint, evaluate, freeze, gpu_report, linked, predict_path
from step4_review import select_candidate
from threadpoolctl import threadpool_limits
import torch


OUT = ROOT/"results"
PARENT = B/"results/formal/wide_decay"
RAW = WORK/"raw"


def event(text):
    line=datetime.now(timezone.utc).isoformat(timespec="seconds")+" "+text
    print(line, file=sys.__stdout__, flush=True)
    with (OUT/"events.log").open("a",encoding="utf8") as f:
        print(line,file=f)


def job_dir(root, index, name):
    return root/index["jobs"][name]["path"]


def job_checkpoint(root,index,name):
    d=job_dir(root,index,name)
    return d/read_json(d/"run_result.json")["metadata"]["checkpoint"]


def recorded(root,index,name,relative):
    entry=index["jobs"][name]
    wanted=next(item for item in entry["files"] if item["path"]==relative)
    p=root/entry["path"]/relative
    check(p.is_file() and p.stat().st_size==wanted["bytes"] and file_sha256(p)==wanted["sha256"],f"bad input {name}/{relative}")
    return p


class Parent:
    def __init__(self, profile):
        self.profile=profile
        self.index=read_json(PARENT/"indexes"/(profile+".json"))
        self.source=self.index["source"]
        check(self.index["status"]=="PASS" and self.index["research_verified"],"unverified B2")
        base=Path(self.source["base_checkpoint"])
        check(file_sha256(base)==self.source["checkpoint_sha256"],"B2 Base sha256")
        cfg=read_json(Path(self.source["training_dir"])/"config.json")
        check(cfg["base_candidate"]=="wide_decay" and cfg["model_config"]["weight_decay"]==.0001
              and cfg["model_config"]["architecture"]=="WideBaseCNN","selected B2 differs")
        self.prepared=Path(self.source["preparation_dir"])
        self.common={"preparation_dir":self.prepared, "raw_dir":RAW,"base_checkpoint":base,
                     "schedule":recorded(PARENT,self.index,"schedule","schedules/batch_schedule.json")}
        self.full=recorded(PARENT,self.index,"retain_bank","memory_bank/full_bank.json")
        self.retain=recorded(PARENT,self.index,"retain_bank","memory_bank/retain_bank.json")
        self.endpoints={}
        self.default={}
        for h in ("early","late"):
            for name in (h,"r_"+h):
                location=endpoint(PARENT,self.index,name)
                d=job_dir(PARENT,self.index,"train_"+name)
                self.endpoints[name]=recorded(PARENT,self.index,"train_"+name,location.relative_to(d).as_posix())
            name="unlearn_"+h+"_M2"
            self.default[h]=recorded(PARENT,self.index,name,"checkpoints/final.pt")

    def run(self, root, key, stage, runtime, protocol, locked=None):
        options={"base_candidate":"wide_decay","ft_candidate":key,"ft_settings":{**DEFAULT,**CHANGES.get(key,{})},
                 "step4_stage":stage,"protocol_sha256":protocol}
        if locked:
            options["locked_settings_sha256"]=locked
        cfg=linked(config_for(self.profile,"B2" if key=="default" else "B3",runtime,**options),self.source)
        return ConditionRun(root/key,self.profile,cfg,self.source)


def fit_job(run,parent,h,*,reference=False,matched=None):
    name=("reference_" if reference else "original_")+h
    source=parent.endpoints[("r_" if reference else "")+h]
    config={**run.config,"operation":"unlearn","method":"M2","history":h,"model_role":"reference" if reference else "original"}
    if matched:
        config["matched_early_stop"]=matched
    d,_=run.job(name,config,{**parent.common,"checkpoint":source,"bank":parent.full,"retain_bank":parent.retain},fit)
    return d


def check_pair(parent,h,key,original,ref):
    m=read_json(original/"method_config.json"); t=read_json(ref/"method_config.json")
    default=read_json(job_dir(PARENT,parent.index,"unlearn_"+h+"_M2")/"method_config.json")
    check(m["source_checkpoint_sha256"]==default["source_checkpoint_sha256"]==file_sha256(parent.endpoints[h])
          and t["source_checkpoint_sha256"]==file_sha256(parent.endpoints["r_"+h]),"paired B2 checkpoints")
    for field in ("ft_batches_sha256","effective_batches_sha256","params","planned","executed","selected","trainable_parameters"):
        check(m[field]==t[field],f"mismatched Original/Reference {field}")
    standard=read_json(parent.common["schedule"])["batches"]["retain"]
    trace=read_json(original/"ft_trace.json")["batches"]
    if key!="balanced":
        common=min(50,len(trace))
        check(trace[:common]==standard[:common],"default FT prefix")
    else:
        check(trace!=standard,"balanced sampler must change exposures")
    for d in (original,ref):
        with (d/"schedules/exposure_log.csv").open(encoding="utf-8-sig",newline="") as f:
            log=list(csv.DictReader(f))
        check([x["sample_id"] for x in log]==[sid for batch in trace for sid in batch] and all(x["role"]=="base" for x in log),
              "actual Original/Reference exposure")
        check(read_json(d/"checkpoints/reload_checks.json")["checks"][0]["status"]=="PASS","checkpoint reload")
    if key=="layers":
        check(set(m["trainable_tensors"])=={"classifier.weight","classifier.bias"} and m["trainable_parameters"]==1290,"layer restriction")
    return {k:m[k] for k in ("source_checkpoint_sha256","ft_batches_sha256","planned","executed","selected","trainable_parameters")}


def train_pair(parent,key,runtime,protocol):
    run=parent.run(OUT/"models",key,"fit",runtime,protocol)
    evidence={}
    for h in ("early","late"):
        original=fit_job(run,parent,h)
        decision=read_json(original/"method_config.json")
        match={k:decision[k] for k in ("executed","selected")} if key=="stop" else None
        ref=fit_job(run,parent,h,reference=True,matched=match)
        evidence[h]=check_pair(parent,h,key,original,ref)
    run.index.update(status="PASS",research_verified=True,pairing=evidence);run.save()
    return run


def predict_one(run,parent,name,cp,bank,h,method,caches,val=False):
    subsets=["validation"] if val else list(EVAL_SETS)
    if bank not in caches:
        caches[bank]=cache_context(parent.prepared,RAW,parent.common["base_checkpoint"],bank,"cuda",eval_sets=subsets)
    cfg={**run.config,"operation":"predict","history":h,"method":method,"eval_sets":subsets}
    folder,_=run.job("predict_"+name,cfg,{**parent.common,"checkpoint":cp,"bank":bank,"context":caches[bank]},predict)
    return folder/"predictions/model_predictions.parquet"


def parity(parent,runtime,protocol):
    run=parent.run(OUT/"parity","default","parity",runtime,protocol)
    folder=fit_job(run,parent,"early")
    old=_read_checkpoint(parent.default["early"]); new=_read_checkpoint(folder/"checkpoints/final.pt")
    check(all(torch.equal(old["model_state_dict"][k],v) for k,v in new["model_state_dict"].items()),"default implementation parity")
    check(old["executed_plan"]==new["executed_plan"],"default actual plan parity")
    freeze(OUT/"default_parity.json",{"status":"PASS","profile":PILOT,"history":"early","parameter_max_difference":0,
                                      "baseline_checkpoint_sha256":file_sha256(parent.default["early"]),
                                      "replay_checkpoint_sha256":file_sha256(folder/"checkpoints/final.pt")})


def select(parent,runtime,protocol):
    default=parent.run(OUT/"validation","default","validation",runtime,protocol)
    cache={}; prior={}; candidates={k:[] for k in NAMES}
    for h in ("early","late"):
        before=predict_one(default,parent,h+"_before",parent.endpoints[h],parent.full,h,"M0",cache,True)
        target=predict_one(default,parent,h+"_target",parent.endpoints["r_"+h],parent.retain,h,None,cache,True)
        current=predict_one(default,parent,h+"_default",parent.default[h],parent.retain,h,"M2",cache,True)
        candidates["default"].append(evaluate(default,h+"_default",parent.prepared,h,current,target,before,validation_only=True))
        prior[h]=(target,before)
    for k in CHANGES:
        train=train_pair(parent,k,runtime,protocol)
        run=parent.run(OUT/"validation",k,"validation",runtime,protocol)
        for h,(target,before) in prior.items():
            cp=job_checkpoint(train.root,train.index,"original_"+h)
            current=predict_one(run,parent,h,cp,parent.retain,h,"M2",cache,True)
            candidates[k].append(evaluate(run,h,parent.prepared,h,current,target,before,validation_only=True))
        event(f"Validation-only Early/Late complete: {k}")
    return select_candidate(candidates,OUT/"validation_selection.json",baseline="default",max_accuracy_drop=0,
                            settings={k:{**DEFAULT,**CHANGES.get(k,{})} for k in NAMES})


def formal(parent,runtime,protocol,locked):
    cache={}; receipts=[]
    for key in CHANGES:
        start=time.perf_counter()
        train=train_pair(parent,key,runtime,protocol)
        run=parent.run(OUT/"formal",key,"formal",runtime,protocol,locked)
        for h in ("early","late"):
            current=predict_one(run,parent,h,job_checkpoint(train.root,train.index,"original_"+h),parent.retain,h,"M2",cache)
            ref_ft=predict_one(run,parent,"r_"+h,job_checkpoint(train.root,train.index,"reference_"+h),parent.retain,h,"M2",cache)
            before=recorded(PARENT,parent.index,"predict_"+h+"_step200","predictions/model_predictions.parquet")
            target=recorded(PARENT,parent.index,"predict_r_"+h+"_step200","predictions/model_predictions.parquet")
            for policy,ref in (("paired_original",target),("paired_finetuned",ref_ft)):
                folder=evaluate(run,h+"_"+policy,parent.prepared,h,current,ref,before,policy=policy)
                er=read_json(folder/"metrics/evaluation_report.json")
                check(er["holdout_accessed"] is False and er["reference_policy"]==policy and er["run_mode"]=="research"
                      and er["prediction_rows"]==14000 and set(er["eval_sets"])==set(EVAL_SETS),"formal cohort / policy")
        run.index.update(status="PASS",research_verified=True,training_group=train.index["comparison_group_id"])
        run.save(); receipts.append({"profile":parent.profile,"candidate":key,"group":run.index["comparison_group_id"]})
        event(f"Formal PASS {parent.profile} {key} ({time.perf_counter()-start:.1f}s)")
    return receipts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parity-only",action="store_true")
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"execution.log").open("a",encoding="utf8",buffering=1) as log, redirect_stdout(log), threadpool_limits(limits=1):
        runtime=gpu_report()
        pair_root=B/"results/pairs"
        old=read_json(pair_root/"validation_selection.json")
        check(old["winner"]=="wide_decay" and old["protocol_sha256"]==file_sha256(pair_root/"protocol.json"),"B2 selection changed")
        check(runtime==read_json(pair_root/"protocol.json")["runtime"],"different hardware or package versions")
        parent=Parent(PILOT)
        spec={"run_mode":"research","base":"wide_decay","base_selection_sha256":file_sha256(pair_root/"validation_selection.json"),
              "profiles":EXPECTED_PROFILES,"pilot":PILOT,"baseline":DEFAULT,"changes":CHANGES,"optimizer":"fresh Adam",
              "history":["early","late"],"batch_size":50,"early_stopping":{"monitor":"Validation CNN cross-entropy",
              "interval":10,"patience":2,"max":50,"eligible_after":10,"min_delta":0,"restore_best":True,
              "reference":"replay actual Original prefix and restore its selected count"},
              "steps_schedule":"original 50 batches, then 2500 additional random unique Retain IDs from remaining pool",
              "balanced_schedule":"per seed, 250 unique Retain IDs per class; 5 per class per 50-image batch",
              "selection":{"scope":"pilot, both histories, Validation-only CNN vs paired_original",
              "rule":"existing select_candidate: nondecreasing accuracy in both histories; minimum mean validation gap then accuracy/loss; if none eligible, highest mean validation accuracy; report baseline preference separately"},
              "reference":["paired_original","paired_finetuned"],"runtime":runtime,"implementation_sha256":implementation_hash(),
              "ft_sha256":file_sha256(ROOT/"ft.py"),"runner_sha256":file_sha256(__file__)}
        protocol_file=OUT/"protocol.json"
        freeze(protocol_file,spec);protocol=file_sha256(protocol_file)
        parity(parent,runtime,protocol)
        event("Default M2 checkpoint replay and exposure parity PASS")
        if args.parity_only:return
        selection=select(parent,runtime,protocol)
        locked=file_sha256(OUT/"validation_selection.json")
        event("Validation selection locked: "+selection["selected_candidate"]+"; preference: "+selection["validation_preference"])
        all_cases=[]
        for profile in EXPECTED_PROFILES:
            all_cases.extend(formal(Parent(profile),runtime,protocol,locked))
            event(f"Completed {len(all_cases)}/40 candidate-profile groups")
        freeze(OUT/"completion.json",{"status":"PASS","protocol_sha256":protocol,"selection_sha256":locked,"cases":all_cases})
        event("All 40 groups / 80 Original + 80 matched Reference FT runs verified")


if __name__=="__main__":
    main()
