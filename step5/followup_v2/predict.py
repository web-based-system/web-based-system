"""Predict before scoring. Old test results are not used to set any parameters."""
from scope import *
import json
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image
from ml.step2 import NeighborIndex, load_bank
from threadpoolctl import threadpool_limits

PRED="predictions/model_predictions.parquet"


def old_prediction(c,arm):
    h=c["history"]
    is_main=arm not in ["Ref","M0","M1"]
    base=OLD/"formal" if is_main else su.WIDE
    if arm=="Ref": job="predict_r_"+h+"_step200"
    elif arm=="M0":job="predict_"+h+"_step200"
    else: job=f"predict_{h}_{arm}"
    index=base/"indexes"/(c["profile"]+".json")
    if is_main:
        status=read(OLD/"report/verification.json")
        check(OLD/"completion.json",status["completion_sha256"])
        ref=next(g for g in read(OLD/"completion.json")["groups"] if g["profile"]==c["profile"])
        check(index,ref["index_sha256"])
    result=read(index)["jobs"][job]
    file=base/result["path"]/PRED
    check(file,next(x["sha256"] for x in result["files"] if x["path"]==PRED))
    return file


def norm(x):
    return torch.from_numpy(np.ascontiguousarray(x)).float().div_(255).sub_(.5).div_(.5).cuda()


def frozen(desc):
    check(WORK/desc["path"],desc["sha256"])
    cp=hist._read_checkpoint(WORK/desc["path"])
    require(cp["checkpoint_id"]==desc["checkpoint_id"] and cp["model_id"]==desc["model_id"],"Wrong model")
    return su.model(cp).eval()


def get_probs(net,tensors):
    p=torch.cat([net(b).softmax(1) for group in tensors for b in group.split(256)]).cpu().numpy().astype("float64")
    require(np.isfinite(p).all() and np.max(abs(p.sum(1)-1))<1e-6,"Nonfinite model output")
    return p


def aslist(p):
    return pa.ListArray.from_arrays(np.arange(len(p)+1,dtype=np.int32)*p.shape[1],pa.array(p.ravel()))


def vals(t,k):
    col=t[k+"_probs"].combine_chunks()
    require(np.all(np.diff(col.offsets.to_numpy())==10),"Wrong class count")
    return col.values.to_numpy().reshape(-1,10)


def mapped_inputs(t,c,pixels):
    ids=t["sample_id"].to_pylist()
    sets=t["eval_set"].to_pylist()
    cohort_order=list(dict.fromkeys(sets))
    groups=read(su.PREP/c["profile"]/"eval_sets.json")
    require(len(ids)==len(set(ids))==14000 and set(cohort_order)=={"retain","forget","validation","public_test"},
            "Incorrect number of archived rows")
    result=[]
    offset=0
    for part in cohort_order:
        keys=groups[part]
        require(ids[offset:offset+len(keys)]==keys and sets[offset:offset+len(keys)]==[part]*len(keys),"Archive ordering")
        offset+=len(keys)
        if part=="public_test":
            with np.load(ROOT/"data"/c["dataset"]/f'public{c["seed"]}.npz') as data:
                require(list(data["ids"])==keys,"Different public test")
                result.append(norm(data["pixels"]))
        else:
            result.append(norm(pixels[su.ix(keys,c["dataset"])]))
    return result


def standard(folder,c,models,pixels):
    path=old_prediction(c,"M4")
    template=pq.read_table(path)
    require(set(template["memory_bank_id"].to_pylist())=={c["memory_bank_id"]} and
            set(template["checkpoint_id"].to_pylist())=={models["v1"]["checkpoint_id"]},"Wrong source bank")
    tensors=mapped_inputs(template,c,pixels)
    parity=float(np.max(abs(get_probs(frozen(models["v1"]),tensors)-vals(template,"model"))))
    require(parity<=1e-6,"Changed Validation/Public inputs, ordering or normalization")
    memory=vals(template,"knn")
    times={}
    for m in ARM:
        start=time.perf_counter()
        cp=models[m]
        p=get_probs(frozen(cp),tensors)
        dest=folder/m
        dest.mkdir()
        cols={k:pa.array([cp[k]]*len(p)) for k in ("checkpoint_id","model_id","experiment_id","step","phase")}
        cols.update(model_probs=aslist(p),combined_probs=aslist(.8*p+.2*memory))
        table_out=pa.table({k:(cols[k] if k in cols else template[k]) for k in template.schema.names})
        table_out=table_out.append_column("arm",pa.array([m]*len(p)))
        pq.write_table(table_out,dest/"model_predictions.parquet",compression="zstd")
        times[m]=time.perf_counter()-start
    return dict(v1_max_absolute_difference=parity,context_from=rel(path),context_sha256=sha(path),
                prediction_save_seconds=times)


def holdout(folder,c,models,plan):
    source=ROOT/"data"/c["dataset"]
    mask=records(source/"holdout_inputs.csv")
    arrays=[]
    for r in mask:
        require(set(r)=={"sample_id","input_path"} and r["input_path"]=="inputs/"+r["sample_id"]+".png","Unmasked input")
        with Image.open(source/r["input_path"]) as im: arrays.append(np.asarray(im).transpose(2,0,1))
    ids=[r["sample_id"] for r in mask]
    require(len(ids)==len(set(ids))==500,"Incomplete Holdout")
    x=norm(np.stack(arrays))
    base=su.model(hist._read_checkpoint(WORK/c["base_path"])).eval()
    f=torch.cat([base.extract_features(b) for b in x.split(256)]).cpu().numpy()
    bank=load_bank(WORK/c["files"]["retain_bank"])
    require(bank["bank_id"]==c["memory_bank_id"] and bank["feature_pipeline_id"]==c["source"]["feature_pipeline_id"],
            "Inconsistent features")
    knn=NeighborIndex(bank)
    contexts=[knn.search(sid,v) for sid,v in zip(ids,f)]
    dest=folder/"holdout"
    dest.mkdir()
    all_rows,log=[],[]
    for m in HOLD:
        start=now()
        meta=models[m]
        p=get_probs(frozen(meta),[x])
        header={k:meta[k] for k in ("model_id","checkpoint_id","experiment_id","step","phase")}
        header.update(schema_version="1.1",run_mode="research",case_id=c["id"],arm=m,modality="image",
                      eval_set="holdout",method="M4" if m!="Ref" else None,class_names=bank["class_names"],
                      memory_bank_id=bank["bank_id"],feature_pipeline_id=bank["feature_pipeline_id"])
        rows=[]
        for sid,v,(votes,neighbors,dist) in zip(ids,p,contexts):
            record=dict(**header,sample_id=sid,model_probs=v.tolist(),knn_probs=votes,
                        combined_probs=(.8*v+.2*np.asarray(votes)).tolist(),neighbor_ids=neighbors,neighbor_distances=dist)
            all_rows.append(record)
            for kind in KINDS:
                prob=record[kind+"_probs"]
                rows.append(dict(sample_id=sid,model_id=meta["model_id"],prediction_type=kind,
                                 predicted_label=int(np.argmax(prob)),probabilities_json=json.dumps(prob,separators=(",",":"))))
        (dest/m).mkdir()
        file=dest/m/"holdout_predictions.csv"
        table(file,rows)
        log.append(dict(case_id=c["id"],arm=m,finalization_id=plan["finalization_id"],
            predictions_artifact_id=hist._identity("pred"),model_id=meta["model_id"],checkpoint_id=meta["checkpoint_id"],
            model_sha256=meta["sha256"],config_hash=meta["config_hash"],memory_sha256=sha(WORK/c["files"]["retain_bank"]),
            base_sha256=sha(WORK/c["base_path"]),input_sha256=sha(source/"holdout_inputs.csv"),
            started=start,completed=now(),n=len(rows),prediction_sha256=sha(file)))
    pq.write_table(pa.Table.from_pylist(all_rows),dest/"model_predictions.parquet",compression="zstd")
    return log


@torch.inference_mode()
def main():
    guard_predict()
    hist._seed(21)
    plan=verify_plan()
    verify("data")
    verify("models")
    checks={k:sha(ROOT/k/"receipt.json") for k in ["models","data"]}
    info=read(ROOT/"models/method_config.json")
    stamp=ROOT/"finalization.json"
    require(not stamp.exists(),"Already finalized")
    save(stamp,dict(finalization_id=plan["finalization_id"],frozen_at=now(),code_sha256=sha(HERE/"predict.py"),
         plan_sha256=sha(LOCK),receipts=checks,batch_size=256,training_updates=0,
         new_holdout_evaluation=HOLD,all_method_parameters_sha256=sha(ROOT/"models/method_config.json")))
    with stage("predictions") as out, threadpool_limits(limits=1):
        reports,log={},[]
        for ds in su.DATASETS:
            pixels=su.dataset(ds)[0]
            for c in plan["cases"]:
                if c["dataset"]!=ds:continue
                cid=c["id"];folder=out/cid;folder.mkdir()
                reports[cid]=standard(folder,c,info[cid],pixels)
                log.extend(holdout(folder,c,info[cid],plan))
                print("Saved",cid,"70000 comparison + 4500 masked CSV rows",flush=True)
        table(out/"holdout_log.csv",log)
        save(out/"prediction_log.json",dict(locked_sha256=sha(stamp),cases=reports,
            total_standard_rows=16*5*14000,total_holdout_csv_rows=len(log)*1500,
            v1_max_abs_diff=max(u["v1_max_absolute_difference"] for u in reports.values())))


if __name__=="__main__":main()
