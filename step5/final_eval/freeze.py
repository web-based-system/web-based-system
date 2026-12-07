"""Bind every final model, feature extractor, bank, split and code revision before prediction."""
from pathlib import Path

from common import (CFG, DATA, HERE, ROOT, TEXT, WORK, file_sha256, now, read, records, rel,
                    require, save, sha256_json, stage, table, verify)
from ml.history_training import _read_checkpoint
from ml.step2 import load_bank
from scripts.reproduce import implementation_hash
from train_text import uid

PRIOR = WORK/"step5/results"
PAIR = WORK/"step4_b_comparison/results/formal/wide_decay"


def lockfiles(manifest):
    require(manifest["image_code"] == implementation_hash(), "Changed image model code")
    for path,sha in manifest["file_hashes"].items():
        require(file_sha256(WORK/path)==sha, "Changed since freeze: "+path)


def register(root):
    verify("data")
    verify("text")
    cases, locked = [], {}
    def keep(path,expected=None):
        key=rel(path)
        if key not in locked:
            locked[key]=file_sha256(path)
        require(expected is None or expected==locked[key],"File changed: "+key)
        return locked[key]
    for f in ["config.json","common.py","freeze.py","predict.py","prepare.py","train_text.py"]:
        keep(HERE/f)
    env=read(TEXT/"environment.json")
    keep(HERE/"train_text.py",env["train_code_sha256"])
    keep(DATA/"receipt.json",env["data_receipt"])
    keep(TEXT/"receipt.json")
    check=read(PRIOR/"report/verification.json")
    require(check["status"]=="PASS" and not check["holdout_accessed"],"Prior results are not qualified")
    vfile=PRIOR/"validation_selection.json"
    policy=read(vfile)
    require(policy["cohort"]=="validation" and not policy["holdout_used"] and not policy["public_test_used"],
            "Unqualified selection")
    selection=keep(vfile,check["selection_sha256"])
    require(implementation_hash()==read(PRIOR/"protocol.json")["previous_code"],"Changed image implementation")
    for f in [WORK/"step5/design.json",PRIOR/"report/verification.json",PRIOR/"protocol.json"]:
        keep(f)
    index=PRIOR/"report/checkpoint_manifest.csv"
    keep(index,check["hashes"][index.name])
    old=records(index)
    require(len(old)==16,"Expected 16 final image models")
    images=read(DATA/"image_sources.json")
    for row in old:
        profile,history=row["profile"],row["history"]
        dataset,seed,scenario=profile.split("_")
        key=f"{dataset}_{seed}"
        ifile=PAIR/"indexes"/(profile+".json")
        keep(ifile)
        previous=read(ifile)
        source=previous["source"]
        feature_id=source["feature_pipeline_id"]
        require(images[dataset][key]["split_sha256"]==source["split_hash"],"Inconsistent original split")
        prep=Path(source["preparation_dir"])
        keep(prep/"data_preparation.json",source["preparation_sha256"])
        for fmt in ("eval_sets.json","sample_id_map.csv"):
            keep(prep/fmt,read(prep/"data_preparation.json")["output_hashes"][fmt])
        base=Path(source["base_checkpoint"])
        feature=dict(path=rel(base),sha256=keep(base,source["checkpoint_sha256"]))
        memory=dict(path=row["memory_path"],sha256=keep(WORK/row["memory_path"],row["memory_sha256"]),
                    memory_bank_id=row["memory_bank_id"],feature_pipeline_id=feature_id,count=1000)
        bank=load_bank(WORK/memory["path"])
        entries=bank["entries"]
        ids={r["sample_id"] for r in entries}
        retain=set(read(prep/"eval_sets.json")["retain"])
        require(len(entries)==len(ids)==1000 and ids<=retain and all(r["role"]=="base" for r in entries)
                and bank["bank_id"]==memory["memory_bank_id"] and bank["feature_pipeline_id"]==feature_id,
                "Incorrect memory bank")
        require(row["selection_sha256"]==selection and row["method"]=="M4","Incorrect selection")
        job=previous["jobs"]["train_r_"+history]
        rfile="checkpoints/r_"+history+"_step200.pt"
        refpath=PAIR/job["path"]/rfile
        rsha=next(f["sha256"] for f in job["files"] if f["path"]==rfile)
        targets={}
        for method,path,digest in (("M4",WORK/row["path"],row["sha256"]),("Ref",refpath,rsha)):
            keep(path,digest)
            cp=_read_checkpoint(path)
            require(cp["base_model_id"]==row["base_model_id"]==source["base_model_id"]
                    and cp["base_checkpoint_sha256"]==feature["sha256"]
                    and cp["feature_pipeline_id"]==feature_id and cp["schedule_id"]==row["schedule_id"]
                    and cp["config"]["class_names"]==bank["class_names"]
                    and cp["preparation_sha256"]==source["preparation_sha256"]
                    and cp["step"]==(250 if method=="M4" else 200),"Mismatched image model")
            info={k:cp[k] for k in ["model_id","experiment_id","phase","step","checkpoint_id","config_hash"]}
            if method=="M4":
                require(all(str(v)==row[k] for k,v in info.items()) and cp["history"]==history
                        and cp["policy"]["selection_sha256"]==selection
                        and cp["policy"]["rates"]==policy["adaptive"]["rates"],"Mismatched policy")
                group=cp["config"]["comparison_group_id"]
                rate=cp["training_config"]["learning_rate"]
            else:
                require(cp["condition"]=="r_"+history and cp["experiment_id"]==job["experiment_id"],
                        "Wrong matched reference")
            targets[method]=dict(path=rel(path),sha256=digest,bank="retain",**info)
        cases.append(dict(case_id=profile+"_"+history,profile=profile,history=history,modality="image",
            seed=int(seed[4:]),scenario=scenario,dataset_id=dataset,comparison_group_id=group,holdout_key=key,
            holdout_n=500,primary="M4",learning_rate=rate,feature_pipeline_id=feature_id,feature=feature,
            banks={"retain":memory},class_names=bank["class_names"],targets=targets,holdout_methods=["M4","Ref"]))
    for seed in CFG["sampling"]["seeds"]:
        info=read(TEXT/str(seed)/"metadata.json")
        group="cmp_"+sha256_json([info["base_model_id"],info["deletion_request_id"],info["schedule_id"]])[:24]
        for history in ("early","late"):
            profile=f"aegis2_seed{seed}_text_stratified"
            specs=dict(M0=history,M1=history,M2=history+"_ft",Ref="r_"+history,RefFT="r_"+history+"_ft")
            targets={k:dict(**info["targets"][src],bank="full" if k=="M0" else "retain") for k,src in specs.items()}
            # M0/M1 use the same MLP, with distinct experiments and bank snapshots.
            targets["M1"]["experiment_id"]=uid("exp")
            cases.append(dict(case_id=profile+"_"+history,profile=profile,history=history,modality="text",seed=seed,
                scenario=CFG["text"]["scenario"],dataset_id="aegis2",comparison_group_id=group,holdout_key="aegis2",
                holdout_n=100,primary="M2",learning_rate=CFG["text"]["ft_lr"],
                feature_pipeline_id=info["feature_pipeline_id"],feature=info["pipeline"],banks=info["banks"],
                class_names=CFG["sampling"]["labels"],targets=targets,holdout_methods=["M2","Ref","RefFT"]))
    require(len(cases)==len({c["case_id"] for c in cases})==20,"Duplicate case")
    rows=[]
    for c in cases:
        f=DATA/c["holdout_key"]/"holdout_inputs.csv"
        source_sha=keep(f)
        require(len(records(f))==c["holdout_n"],"Invalid input manifest")
        keep(WORK/c["feature"]["path"],c["feature"]["sha256"])
        for b in c["banks"].values():
            keep(WORK/b["path"],b["sha256"])
        for method,model in c["targets"].items():
            keep(WORK/model["path"],model["sha256"])
            if method not in c["holdout_methods"]:
                continue
            b=c["banks"][model["bank"]]
            rows.append(dict(case_id=c["case_id"],method=method,checkpoint_id=model["checkpoint_id"],
                model_id=model["model_id"],experiment_id=model["experiment_id"],phase=model["phase"],step=model["step"],
                path=model["path"],sha256=model["sha256"],config_hash=model["config_hash"],
                feature_pipeline_id=c["feature_pipeline_id"],feature_sha256=c["feature"]["sha256"],
                memory_bank_id=b["memory_bank_id"],memory_sha256=b["sha256"],holdout_inputs_sha256=source_sha))
    table(root/"frozen_models.csv",rows)
    require(len(rows)==44,"Incomplete Holdout checkpoint list")
    save(root/"manifest.json",dict(finalization_id=uid("final"),finalized_at=now(),cases=cases,
        schema_version="1.1",run_mode="research",scope=CFG["holdout"],environment=env,
        model_index_sha256=file_sha256(root/"frozen_models.csv"),file_hashes=locked,image_code=implementation_hash()))
    print("Frozen 20 primary + 24 Reference configurations")


if __name__=="__main__":
    with stage("finalization") as out:
        register(out)
