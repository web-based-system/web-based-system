"""Offline predictions on frozen checkpoints. Never open Holdout labels or official raw data."""
import json
import os
import sys
from collections import defaultdict

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image
from threadpoolctl import threadpool_limits

from common import DATA, KINDS, ROOT, WORK, file_sha256, now, read, records, require, save, stage, table, verify
from freeze import lockfiles
from ml import history_training as hist
from ml.step2 import NeighborIndex, load_bank
from data_pipeline.step2_loaders import ImageBatchLoader
from train_text import build_model, uid


def prohibit_private():
    private=[os.path.normcase(str(path))+os.sep for path in (DATA/"private",WORK/"raw")]
    def audit(event,args):
        if event!="open" or not isinstance(args[0],(str,bytes)):
            return
        p=os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
        require(not any(p.startswith(prefix) for prefix in private)
                and os.path.basename(p)!="holdout_labels.csv", "Private data access in prediction stage")
    sys.addaudithook(audit)


def masked_inputs(case):
    folder=DATA/case["holdout_key"]
    items=records(folder/"holdout_inputs.csv")
    ids, inputs=[], []
    suffix=".png" if case["modality"]=="image" else ".txt"
    for r in items:
        require(set(r)=={"sample_id","input_path"} and r["input_path"]=="inputs/"+r["sample_id"]+suffix,
                "Only sample ID and input path are allowed")
        ids.append(r["sample_id"])
        path=folder/r["input_path"]
        if suffix==".png":
            with Image.open(path) as im:
                inputs.append(ImageBatchLoader._normalize(im,torch))
        else:
            inputs.append(path.read_bytes().decode("utf8"))
    require(len(ids)==len(set(ids))==case["holdout_n"],"Invalid Holdout IDs")
    return ids,inputs


def prepare_queries(case):
    ids,inputs=masked_inputs(case)
    sets=["holdout"]*len(ids)
    if case["modality"]=="image":
        base=hist._read_checkpoint(WORK/case["feature"]["path"])
        require(base["feature_pipeline_id"]==case["feature_pipeline_id"],"Wrong Base extractor")
        model=hist.build_model(base["model_config"])
        model.load_state_dict(base["model_state_dict"])
        model.eval().to("cuda")
        x=torch.stack(inputs).to("cuda")
        features=torch.cat([model.extract_features(b) for b in x.split(128)]).cpu().numpy()
    else:
        roles={r["sample_id"]:r["role"] for r in records(DATA/"aegis2"/str(case["seed"])/"deletion_manifest.csv")}
        for cohort in ("train","validation","public_test"):
            for row in read(DATA/"aegis2"/(cohort+".json")):
                sid=row["sample_id"]
                ids.append(sid)
                inputs.append(row["text"])
                sets.append(("forget" if roles[sid]=="episode" else "retain") if cohort=="train" else cohort)
        pipe=joblib.load(WORK/case["feature"]["path"])
        features=pipe.transform(inputs).astype("float32")
        x=torch.as_tensor(features,device="cuda")
        bank=case["banks"]["full"]
        with np.load(WORK/bank["path"],allow_pickle=False) as data:
            ix=np.isin(sets,["forget","retain"])
            require(np.array_equal(np.array(ids)[ix],data["ids"]) and
                    np.allclose(features[ix],data["features"],atol=1e-6,rtol=0),"Bank feature drift")
    require(len(ids)==len(set(ids)) and features.shape==(len(ids),128) and np.isfinite(features).all(),
            "Bad query features")
    return ids,sets,x,features


def neighbors(c,ids,sets,features,bank_kind):
    spec=c["banks"][bank_kind]
    path=WORK/spec["path"]
    if c["modality"]=="image":
        mem=load_bank(path)
    else:
        with np.load(path,allow_pickle=False) as data:
            mem={"entries":[dict(sample_id=str(i),class_id=int(l),feature_vector=x)
                            for i,l,x in zip(data["ids"],data["labels"],data["features"])]}
    nb=NeighborIndex(mem)
    require(len(nb.ids)==spec["count"] and len(set(nb.ids))==spec["count"],"Bad memory size")
    contexts=[]
    for sid,group,f in zip(ids,sets,features):
        if bank_kind=="full" and group=="holdout":
            contexts.append(None)
            continue
        votes,nids,dist=nb.search(sid,f)
        contexts.append(dict(knn_probs=votes[:len(c["class_names"])],neighbor_ids=nids,neighbor_distances=dist))
    return contexts


def emit(root,c,ids,sets,x,cache,final):
    run=uid("pred")
    out=root/c["case_id"]
    out.mkdir()
    started=now()
    all_rows,main_csv,ref_csv=[],[],[]
    for method,spec in c["targets"].items():
        cp=hist._read_checkpoint(WORK/spec["path"])
        require(cp["model_id"]==spec["model_id"] and cp["checkpoint_id"]==spec["checkpoint_id"]
                and cp["feature_pipeline_id"]==c["feature_pipeline_id"], "Wrong model")
        model=hist.build_model(cp["model_config"]) if c["modality"]=="image" else build_model()
        model.load_state_dict(cp["model_state_dict"])
        model.eval().to("cuda")
        # Only the registered final models are run on Holdout. No M0/M1 Holdout predictions.
        idx=[i for i,s in enumerate(sets) if s!="holdout" or method in c["holdout_methods"]]
        p=torch.cat([model(b).softmax(1) for b in x[idx].split(128)]).cpu().numpy().astype("float64")
        require(p.shape==(len(idx),len(c["class_names"])) and np.isfinite(p).all()
                and np.max(abs(p.sum(1)-1))<1e-6,"Invalid softmax probabilities")
        bank=c["banks"][spec["bank"]]
        header={k:spec[k] for k in ["experiment_id","model_id","checkpoint_id","phase","step"]}
        header.update(schema_version="1.1",run_mode="research",case_id=c["case_id"],method=method,modality=c["modality"],
            class_names=c["class_names"],memory_bank_id=bank["memory_bank_id"],feature_pipeline_id=c["feature_pipeline_id"])
        for prob,i in zip(p,idx):
            context=cache[spec["bank"]][i]
            mixed=(.8*prob + .2*np.asarray(context["knn_probs"])).tolist()
            row=dict(**header,sample_id=ids[i],eval_set=sets[i],model_probs=prob.tolist(),combined_probs=mixed,**context)
            all_rows.append(row)
            if sets[i]=="holdout":
                section=main_csv if method==c["primary"] else ref_csv
                for kind in KINDS:
                    v=row[kind+"_probs"]
                    section.append(dict(sample_id=ids[i],model_id=spec["model_id"],prediction_type=kind,
                                        predicted_label=int(np.argmax(v)),
                                        probabilities_json=json.dumps(v,separators=(",",":"),allow_nan=False)))
    require(len(main_csv)==3*c["holdout_n"] and len(ref_csv)==len(main_csv)*(len(c["holdout_methods"])-1),
            "Missing Holdout rows")
    pq.write_table(pa.Table.from_pylist(all_rows),out/"model_predictions.parquet",compression="zstd")
    table(out/"holdout_predictions.csv",main_csv)
    table(out/"reference_predictions.csv",ref_csv)
    print(c["case_id"],"predictions",len(all_rows),"primary Holdout CSV rows",len(main_csv),flush=True)
    return dict(case_id=c["case_id"],primary=c["primary"],finalization_id=final["finalization_id"],
                predictions_artifact_id=run,started=started,completed=now(),parquet_rows=len(all_rows),
                holdout_csv_rows=len(main_csv),ref_csv_rows=len(ref_csv),
                checkpoint_sha256=c["targets"][c["primary"]]["sha256"],
                predictions_sha256=file_sha256(out/"holdout_predictions.csv"))


@torch.inference_mode()
def predict(root):
    verify("finalization")
    f=ROOT/"finalization/manifest.json"
    final=read(f)
    lockfiles(final)
    verify("data")
    verify("text")
    batches=defaultdict(list)
    for c in final["cases"]:
        batches[c["profile"]].append(c)
    log,zeros=[],{}
    for profile,cases in batches.items():
        a=cases[0]
        hist._seed(a["seed"])
        ids,sets,x,features=prepare_queries(a)
        zeros[profile]={s:int((np.linalg.norm(features[np.asarray(sets)==s],axis=1)==0).sum()) for s in sorted(set(sets))}
        cache={}
        for c in cases:
            require(c["feature"]==a["feature"] and c["feature_pipeline_id"]==a["feature_pipeline_id"],"Extractor drift")
            contexts={}
            for k,b in c["banks"].items():
                if b["sha256"] not in cache:
                    cache[b["sha256"]]=neighbors(c,ids,sets,features,k)
                contexts[k]=cache[b["sha256"]]
            log.append(emit(root,c,ids,sets,x,contexts,final))
    lockfiles(final)
    table(root/"prediction_log.csv", log)
    save(root/"run.json",dict(finalization_id=final["finalization_id"],manifest_sha256=file_sha256(f),
         batch_size=128,device=torch.cuda.get_device_name(0),zero_query_vectors=zeros,
         primary_holdout_rows=sum(r["holdout_csv_rows"] for r in log),
         reference_holdout_rows=sum(r["ref_csv_rows"] for r in log),
         private_and_raw_file_access_blocked=True,gradient_updates=0))


if __name__=="__main__":
    prohibit_private()
    with stage("predictions") as out, threadpool_limits(limits=1):
        predict(out)
