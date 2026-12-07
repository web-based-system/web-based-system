"""Score committed predictions only, after all label-free artifacts pass validation."""
import json
from collections import Counter, defaultdict

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import accuracy_score, f1_score, recall_score

from common import CFG, DATA, HERE, KINDS, ROOT, TEXT, WORK, file_sha256, now, read, records, require, save, stage, table, verify
from freeze import lockfiles

PRED = ROOT/"predictions"


def expected_sets(c):
    folder=DATA/c["holdout_key"]
    groups={"holdout":{r["sample_id"] for r in records(folder/"holdout_inputs.csv")}}
    if c["modality"]=="text":
        roles=records(folder/str(c["seed"])/"deletion_manifest.csv")
        for k,role in [("forget","episode"),("retain","base")]:
            groups[k]={r["sample_id"] for r in roles if r["role"]==role}
        split=records(folder/"split_manifest.csv")
        for k in ("validation","public_test"):
            groups[k]={r["sample_id"] for r in split if r["split"]==k}
        require([len(groups[k]) for k in groups]==[100,160,3040,400,400] and
                len(set.union(*groups.values()))==4100, "Invalid evaluation sets")
    return groups


def memory_labels(c,kind):
    p=WORK/c["banks"][kind]["path"]
    if c["modality"]=="image":
        return {r["sample_id"]:r["class_id"] for r in read(p)["entries"]}
    with np.load(p,allow_pickle=False) as d:
        return dict(zip(d["ids"],d["labels"]))


def predictions(c):
    out=PRED/c["case_id"]
    want=expected_sets(c)
    nclass=len(c["class_names"])
    mapping={c["targets"][k]["model_id"]:k for k in c["holdout_methods"]}
    hm={}
    for f in ("holdout_predictions.csv","reference_predictions.csv"):
        for r in records(out/f):
            require(set(r)=={"model_id","sample_id","prediction_type","predicted_label","probabilities_json"},
                    "Extra columns or truth in predictions")
            sid,kind=r["sample_id"],r["prediction_type"]
            m=mapping[r["model_id"]]
            key=(m,sid,kind)
            require((m==c["primary"])==(f=="holdout_predictions.csv") and sid in want["holdout"]
                    and kind in KINDS and key not in hm,"Holdout ID, model or duplicate key")
            prob=json.loads(r["probabilities_json"])
            require(len(prob)==nclass and int(r["predicted_label"])==np.argmax(prob),"CSV prediction mismatch")
            hm[key]=prob
    require(len(hm)==3*c["holdout_n"]*len(mapping),"Missing Holdout CSV rows")
    banks={k: memory_labels(c,k) for k in c["banks"]}
    groups=defaultdict(dict)
    path=out/"model_predictions.parquet"
    for block in pq.ParquetFile(path).iter_batches(batch_size=1024):
        for r in block.to_pylist():
            sid,cohort,method=r["sample_id"],r["eval_set"],r["method"]
            spec=c["targets"][method]
            require("label" not in r and sid in want[cohort] and sid not in groups[cohort,method],
                    "Duplicate or misassigned prediction")
            require(all(r[k]==spec[k] for k in ("model_id","checkpoint_id","experiment_id","phase","step"))
                    and r["class_names"]==c["class_names"] and r["feature_pipeline_id"]==c["feature_pipeline_id"]
                    and r["memory_bank_id"]==c["banks"][spec["bank"]]["memory_bank_id"],"Mismatched checkpoint or bank")
            nn=r["neighbor_ids"]
            distances=r["neighbor_distances"]
            ranked=list(zip(distances,nn))
            require(len(distances)==len(nn)==len(set(nn))==5 and sid not in nn and ranked==sorted(ranked)
                    and all(0<=n<=2 for n in distances),"Invalid neighbors")
            labels=Counter(banks[spec["bank"]][sid2] for sid2 in nn)
            require([labels[k]/5 for k in range(nclass)]==r["knn_probs"],"Invalid votes")
            items=[]
            for kind in KINDS:
                probs=r[kind+"_probs"]
                if cohort=="holdout":
                    saved=hm.pop((method,sid,kind))
                    require(saved==probs,"CSV and Parquet disagree")
                    probs=saved  # Use the saved CSV probabilities for final metrics.
                items.append(probs)
            groups[cohort,method][sid]=items
    require(not hm,"Unmatched Holdout CSV rows")
    result={}
    for cohort,ids in want.items():
        order=sorted(ids)
        by={}
        for m in c["holdout_methods"] if cohort=="holdout" else c["targets"]:
            block=groups.pop((cohort,m))
            require(block.keys()==ids, "Sample ID mismatch")
            a=np.array([block[sid] for sid in order])
            require(a.shape==(len(ids),3,nclass) and np.isfinite(a).all() and a.min()>=0 and a.max()<=1
                    and np.max(abs(a.sum(2)-1))<1e-6 and np.max(abs(a[:,2]-.8*a[:,0]-.2*a[:,1]))<1e-6,
                    "Invalid probability distribution or combination")
            by[m]=a
        if "M0" in by:
            require(np.array_equal(by["M0"][:,0],by["M1"][:,0]), "M1 altered the MLP")
        require(all(np.array_equal(a[:,1],by["Ref"][:,1]) for m,a in by.items() if m!="M0"),
                "Inconsistent retain-only kNN")
        result[cohort]=(order,by)
    require(not groups,"Unexpected prediction set")
    return result


def truth_map(key):
    truth=records(DATA/"private"/key/"holdout_labels.csv")
    require(all(set(r)=={"sample_id","label"} for r in truth),"Bad truth columns")
    ids=[r["sample_id"] for r in records(DATA/key/"holdout_inputs.csv")]
    require(len(truth)==len(ids)==len(set(ids)) and set(ids)=={r["sample_id"] for r in truth},
            "Duplicate, missing or extra Holdout answers")
    source={}
    if key=="aegis2":
        for s in ["train","validation","public_test"]:
            for r in records(DATA/key/(s+"_labels.csv")):
                require(r["sample_id"] not in source,"Mixed splits")
                source[r["sample_id"]]=int(r["label"])
    else:
        require(Counter(int(r["label"]) for r in truth)==dict.fromkeys(range(10),50),"Unbalanced image split")
    require(set(ids).isdisjoint(source),"Holdout in another split")
    return {**source,**{r["sample_id"]:int(r["label"]) for r in truth}}


def gap(a,b):
    return float(np.abs(a-b).sum(1).mean()/2)


def score(c,groups,truth,long,wide):
    ncls=len(c["class_names"])
    for group,(ids,models) in groups.items():
        y=np.array([truth[k] for k in ids])
        require(0<=y.min() and y.max()<ncls, "Invalid truth class")
        for method,values in models.items():
            plans=[] if method.startswith("Ref") else [("paired_original","Ref")]
            if method=="M2":
                plans.append(("paired_finetuned","RefFT"))
            for policy,reference in plans or [(None,None)]:
                desc=c["targets"][method]
                ref=c["targets"][reference] if reference else {}
                for j,kind in enumerate(KINDS):
                    prefix=dict(schema_version="1.1",run_mode="research",experiment_id=desc["experiment_id"],
                        comparison_group_id=c["comparison_group_id"],model_id=desc["model_id"],
                        reference_model_id=ref.get("model_id"),reference_policy=policy,eval_set=group,prediction_type=kind)
                    suffix=dict(case_id=c["case_id"],dataset_id=c["dataset_id"],seed=c["seed"],scenario=c["scenario"],
                                history=c["history"],method=method,checkpoint_id=desc["checkpoint_id"],
                                memory_bank_id=c["banks"][desc["bank"]]["memory_bank_id"],
                                reference_memory_bank_id=c["banks"]["retain"]["memory_bank_id"] if reference else None)
                    w=dict(**suffix,**prefix,n_samples=len(ids),correct=0,accuracy=None,cross_entropy=None,prediction_gap=None,
                           gap_reduction=None,macro_f1=None,unsafe_recall=None,safe_false_positive_rate=None,
                           tn=None,fp=None,fn=None,tp=None,class_3_accuracy=None)
                    def add(key,value,n=len(ids),cls=None):
                        v=float(value)
                        require(np.isfinite(v),"Undefined metric")
                        long.append(dict(**prefix,metric_name=key,class_id=cls,value=v,n_samples=int(n),
                                   unit="nat" if key=="cross_entropy" else "ratio",status="ready",**suffix))
                        if cls is None:
                            w[key]=v
                    p=values[:,j]
                    yp=p.argmax(1)
                    cm=np.bincount(ncls*y+yp,minlength=ncls*ncls).reshape(ncls,ncls)
                    a=cm.trace()/len(ids)
                    require(a==accuracy_score(y,yp),"Accuracy mismatch")
                    w["correct"]=int(cm.trace())
                    add("accuracy",a)
                    add("cross_entropy",-np.log(np.maximum(p[np.arange(len(y)),y],1e-12)).mean())
                    if c["modality"]=="image":
                        for k,n in enumerate(cm.sum(1)):
                            add("accuracy",cm[k,k]/n,n,k)
                        w["class_3_accuracy"]=float(cm[3,3]/cm[3].sum())
                    else:
                        tn,fp,fn,tp=map(int,cm.ravel())
                        w.update(tn=tn,fp=fp,fn=fn,tp=tp)
                        mf=.5*(2*tp/(2*tp+fp+fn)+2*tn/(2*tn+fp+fn))
                        rec,err=tp/(tp+fn),fp/(tn+fp)
                        require(abs(mf-f1_score(y,yp,average="macro"))<1e-12 and
                                abs(rec-recall_score(y,yp))<1e-12 and
                                abs(err+recall_score(y,yp,pos_label=0)-1)<1e-12,"Classification metric mismatch")
                        add("macro_f1",mf)
                        add("unsafe_recall",rec,tp+fn)
                        add("safe_false_positive_rate",err,tn+fp)
                    if reference:
                        r=models[reference][:,j]
                        distance=gap(p,r)
                        add("prediction_gap",distance)
                        if "M0" in models:
                            add("gap_reduction",gap(models["M0"][:,j],r)-distance)
                    wide.append(w)


def evaluate(root):
    frozen=verify("finalization")
    lockpath=ROOT/"finalization/manifest.json"
    final=read(lockpath)
    log=verify("predictions")
    run=read(PRED/"run.json")
    lockfiles(final)
    require(final["finalization_id"]==run["finalization_id"] and file_sha256(lockpath)==run["manifest_sha256"]
            and final["finalized_at"]<=frozen["completed"]<log["started"]<log["completed"]<now()
            and run["gradient_updates"]==0,"Execution order or manifest changed")
    values={c["case_id"]:predictions(c) for c in final["cases"]}
    rows=sum(len(ids)*len(models) for groups in values.values() for ids,models in groups.values())
    require((rows,run["primary_holdout_rows"],run["reference_holdout_rows"])==(97200,25200,26400),
            "Prediction volume mismatch")
    print("Validated all 97,200 Parquet predictions and 51,600 Holdout CSV rows before opening truth.",flush=True)
    label_open=now()
    verify("data",private=True)
    keys=sorted(set(c["holdout_key"] for c in final["cases"]))
    labels={k:truth_map(k) for k in keys}
    long,wide=[],[]
    for c in final["cases"]:
        score(c,values[c["case_id"]],labels[c["holdout_key"]],long,wide)
    require(len(wide)==432,"Missing comparisons")
    table(root/"metrics.csv",long)
    table(root/"condition_results.csv",wide)
    save(root/"condition_results.json",wide)
    lockfiles(final)
    save(root/"evaluation_log.json",dict(finalization_id=final["finalization_id"],finalized_at=final["finalized_at"],
        predictions_committed_at=log["completed"],labels_opened_for_scoring_at=label_open,scored_at=now(),
        prediction_receipt_sha256=file_sha256(PRED/"receipt.json"),code_sha256=file_sha256(HERE/"score.py"),
        private_hashes={k:file_sha256(DATA/"private"/k/"holdout_labels.csv") for k in keys},
        parquet_rows=rows,primary_holdout_csv_rows=25200,reference_holdout_csv_rows=26400,
        prediction_id_errors=0,wide_rows=len(wide),metrics=len(long),classification_check="sklearn vs counts",
        loss_probability_floor=1e-12,gradient_updates=0,changed_models=0,
        scope="Local student-managed label-masked evaluation. No web, project-wide reproduction or submission."))
    print("Committed comparisons",len(wide),"metrics",len(long))


if __name__=="__main__":
    with stage("evaluation") as dest:
        evaluate(dest)
