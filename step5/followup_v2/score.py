"""Join committed predictions by ID. Check metrics against an independent implementation."""
import json
import math
from collections import Counter

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from scope import *
from predict import old_prediction, vals
from evaluation.step3_metrics import select_mia_samples
from check_metrics import probabilities, audit

P=ROOT/"predictions"
COHORTS=["forget","retain","validation","public_test"]


def hold_read(c,model):
    ids=[r["sample_id"] for r in records(ROOT/"data"/c["dataset"]/"holdout_inputs.csv")]
    folder=P/c["id"]/"holdout"
    batch=pq.read_table(folder/"model_predictions.parquet").to_pylist()
    require(len(batch)==1500 and len(ids)==len(set(ids))==500,"Incomplete Holdout")
    bank=read(WORK/c["files"]["retain_bank"])
    classes={r["sample_id"]:r["class_id"] for r in bank["entries"]}
    rows={}
    for r in batch:
        m,sid=r["arm"],r["sample_id"]
        require((m,sid) not in rows and "label" not in r and
                all(r[k]==model[m][k] for k in ["model_id","step","checkpoint_id","experiment_id"])
                and r["memory_bank_id"]==bank["bank_id"], "Checkpoint or answer contamination")
        nn=r["neighbor_ids"]
        distances=list(zip(r["neighbor_distances"],nn))
        require(sid not in nn and len(set(nn))==len(nn)==5 and distances==sorted(distances),"Bad kNN")
        freq=Counter(classes[x] for x in nn)
        require(r["knn_probs"]==[freq[i]/5 for i in range(10)],"Incorrect memory votes")
        rows[m,sid]=r
    results={}
    for m in HOLD:
        files=records(folder/m/"holdout_predictions.csv")
        pred={}
        for r in files:
            k,s=r["prediction_type"],r["sample_id"]
            require(set(r)=={"sample_id","model_id","prediction_type","predicted_label","probabilities_json"}
                    and r["model_id"]==model[m]["model_id"] and (k,s) not in pred,"Unmasked or duplicate CSV")
            prob=json.loads(r["probabilities_json"])
            require(prob==rows[m,s][k+"_probs"] and np.argmax(prob)==int(r["predicted_label"]),
                    "CSV not identical to prediction table")
            pred[k,s]=prob
        result={k:np.array([pred[k,s] for s in ids]) for k in KINDS}
        require(len(files)==1500 and all(np.isfinite(a).all() and np.all((0<=a)&(a<=1)) and
                np.max(abs(a.sum(axis=1)-1))<=1e-6 for a in result.values()),"Invalid predictions")
        require(np.array_equal(.8*result["model"]+.2*result["knn"],result["combined"]), "Wrong mixing")
        results[m]=result
    return ids,results


def metric_rows(c,arm,model,p,ref,before,y,group,auc=None,auc_n=0):
    result=[]
    header=dict(schema_version="1.1",run_mode="research",experiment_id=model[arm]["experiment_id"],
                comparison_group_id=c["group"],model_id=model[arm]["model_id"],
                reference_model_id=model["Ref"]["model_id"] if arm!="Ref" else None,
                reference_policy="paired_original" if arm!="Ref" else None,case_id=c["id"],
                arm=arm,checkpoint_id=model[arm]["checkpoint_id"],memory_bank_id=c["memory_bank_id"],
                reference_memory_bank_id=c["memory_bank_id"] if arm!="Ref" else None,eval_set=group)
    for k in KINDS:
        def add(key,v,n=len(y),class_id=""):
            result.append(dict(**header,prediction_type=k,metric_name=key,class_id=class_id,
                               value=float(v),n_samples=int(n),unit="nat" if key=="cross_entropy" else "ratio",status="ready"))
        a=p[k]
        ok=a.argmax(1)==y
        add("accuracy",ok.sum()/len(y))
        for tag in np.unique(y):
            use=y==tag
            add("accuracy",ok[use].mean(),use.sum(),str(tag))
        add("cross_entropy",-np.log(np.maximum(a[np.arange(len(y)),y],1e-12)).mean())
        if arm!="Ref":
            g=abs(a-ref[k]).sum()/(2*len(y))
            add("prediction_gap",g)
            if before is not None:add("gap_reduction",abs(before[k]-ref[k]).sum()/(2*len(y))-g)
        if k=="model" and group=="forget" and auc is not None:add("mia_auc",auc,auc_n)
    return result


def fields(c,m):
    return dict(case_id=c["id"],dataset=c["dataset"],seed=c["seed"],scenario=c["scenario"],history=c["history"],arm=m)


def standard(c,models,archived,full,measures,miap,log):
    folder=su.PREP/c["profile"]
    meta=read(folder/"data_preparation.json")
    labfile=folder/"evaluation_labels.csv"
    check(labfile,meta["output_hashes"][labfile.name])
    labels={(r["eval_set"],r["sample_id"]):int(r["label"]) for r in records(labfile)}
    target=select_mia_samples(labels,meta)
    require(len(target)==(1000 if c["scenario"]=="S1" else 400),"Wrong MIA sample count")
    before,ref=[probabilities(old_prediction(c,k)) for k in ("M0","Ref")]
    keys=ref["keys"]
    tags=np.array([labels[k] for k in keys])
    require(len(keys)==len(labels)==14000 and keys==before["keys"],"Wrong standard set")
    pos={k:i for i,k in enumerate(keys)}
    sel=[pos[r["eval_set"],r["sample_id"]] for r in target]
    membership=np.array([r["membership"] for r in target])
    groups=np.array([k[0] for k in keys])
    err=0.
    nnew=nold=0
    def filt(p,g):
        return {k:p[k][groups==g] for k in KINDS}
    for arm in ARCHIVE+ARM:
        tick=time.perf_counter()
        if arm in ARCHIVE:
            src=archived[c["id"],arm]
            pf=old_prediction(c,arm)
            require(rel(pf)==src["prediction_path"],"Inconsistent archive")
            mf=WORK/src["metric_path"]
            current=probabilities(pf)
            met=records(mf)
            sm=records(mf.parent/"mia_samples.csv")
            data,n,e=audit(current,ref,before,labels,target,met,sm,arm)
            require(data==src["data"],"Archived results changed")
            nold+=n
            alias="v1" if arm=="M4" else arm
            rt=models.get(alias,{})
            kind="replay in previous run" if arm=="M3" else "update and monitor" if rt else "no updates"
            full.append(dict(**fields(c,alias),data=data,source=rel(pf),source_sha256=sha(pf),
                updates=src["updates"],selected=src["updates"],rate=rt.get("rate"),
                base_train_seconds=src["base_train_seconds"],checkpoint_bytes=src["cost"].get("checkpoint_bytes"),
                reference_train_seconds=src["reference_train_seconds"],fit_scope=kind,
                fit_seconds=rt.get("fit_seconds",src["cost"].get("replay_seconds")),
                historical_memory_seconds=src["cost"].get("memory_seconds"),
                prediction_seconds=src["prediction_seconds"],evaluation_seconds=src["evaluation_seconds"]))
        else:
            pf=P/c["id"]/arm/"model_predictions.parquet"
            cp=models[arm]
            current=probabilities(pf)
            require(current["keys"]==keys,"Prediction order mismatch")
            scores=np.log(np.maximum(current["model"][sel,tags[sel]],1e-12))
            npos=membership.sum()
            auc=(rankdata(scores)[membership==1].sum()-npos*(npos+1)/2)/(npos*(len(scores)-npos))
            require(abs(auc-roc_auc_score(membership,scores))<1e-12, "MIA AUC mismatch")
            sm=[dict(**{k:str(v) for k,v in x.items()},cross_entropy=float(-scores[i]),
                     score=float(scores[i]),case_id=c["id"],arm=arm,model_id=cp["model_id"],experiment_id=cp["experiment_id"])
                for i,x in enumerate(target)]
            miap.extend(sm)
            met=[]
            for cohort in COHORTS:
                met.extend(metric_rows(c,arm,models,filt(current,cohort),filt(ref,cohort),filt(before,cohort),
                                       tags[groups==cohort],cohort,auc,len(target)))
            data,n,e=audit(current,ref,before,labels,target,met,sm,arm)
            nnew+=n
            measures.extend(met)
            old=archived[c["id"],"M4"]
            full.append(dict(**fields(c,arm),data=data,source=rel(pf),source_sha256=sha(pf),
                updates=cp["executed"],selected=cp["selected"],rate=cp["rate"],fit_scope="update and monitor",
                fit_seconds=cp["fit_seconds"],checkpoint_bytes=cp["checkpoint_bytes"],
                base_train_seconds=old["base_train_seconds"],reference_train_seconds=old["reference_train_seconds"],
                historical_memory_seconds=old["cost"]["memory_seconds"],memory_processing="reuse M4 retain snapshot",
                prediction_seconds=log["prediction_save_seconds"][arm],evaluation_seconds=time.perf_counter()-tick))
        err=max(err,e)
    return nold,nnew,err


def assess_hold(c,models,joined,answers,values,results):
    ids,outputs=joined
    require(set(ids)==answers.keys() and len(ids)==500,"Answer mismatch")
    y=np.array([answers[k] for k in ids])
    require(all(np.bincount(y)==50),"Wrong label counts")
    worst=0.
    for arm,probs in outputs.items():
        rows=metric_rows(c,arm,models,probs,outputs["Ref"],None,y,"holdout")
        result={}
        for kind in KINDS:
            pred=probs[kind]
            cm=np.bincount(10*y+pred.argmax(1),minlength=100).reshape(10,10)
            score=dict(class_accuracy=(cm.diagonal()/cm.sum(1)).tolist(),accuracy=float(cm.trace()/500),
                       cross_entropy=math.fsum(-math.log(max(v,1e-12)) for v in pred[range(500),y])/500)
            if arm!="Ref":
                score["prediction_gap"]=float(abs(pred-outputs["Ref"][kind]).sum(1).mean()/2)
            result[kind]=score
        for x in rows:
            score=result[x["prediction_type"]]
            got=score["class_accuracy"][int(x["class_id"])] if x["class_id"] else score[x["metric_name"]]
            worst=max(worst,abs(got-x["value"]))
            require(abs(x["value"]-got)<1e-12,"Holdout metric error")
        results.append(dict(**fields(c,arm),data=result,samples=500,
                      source=rel(P/c["id"]/"holdout"/arm/"holdout_predictions.csv")))
        values.extend(rows)
    return worst


def source_truth(ds):
    from torchvision.datasets import CIFAR10,SVHN
    from PIL import Image
    folder=ROOT/"data"/ds
    answers=records(ROOT/"data/private"/ds/"holdout_labels.csv")
    ids={r["sample_id"]:int(r["label"]) for r in answers}
    require(len(answers)==len(ids)==500 and Counter(ids.values())==dict.fromkeys(range(10),50),"Label errors")
    source=read(ROOT/"data/dataset_manifest.json")["datasets"][ds]
    check(WORK/source["official_source"],source["sha256"])
    db=CIFAR10(WORK/"raw",train=False) if ds=="cifar10" else SVHN(WORK/"raw",split="test")
    for seed in (21,42):
        for sc in ("S1","S2"):
            old=read(su.PREP/f"{ds}_seed{seed}_{sc}"/"eval_sets.json")
            require(not set(ids).intersection(sum(old.values(),[])), "Additional data overlaps original splits")
    for sid,y in ids.items():
        orig,tag=db[int(sid.rsplit("_",1)[-1])]
        with Image.open(folder/"inputs"/(sid+".png")) as im:
            require(int(tag)==y and np.array_equal(im,orig),"Incorrect image or answer")
    return ids


def ablation(full):
    data={(x["case_id"],x["arm"]):x for x in full}
    out=[]
    for cid in sorted({k[0] for k in data}):
        t=data[cid,"v2"]
        for ref in ["M2","M3","v1",*ARM[1:]]:
            base=data[cid,ref]
            for k in KINDS:
                a,b=t["data"][k],base["data"][k]
                out.append(dict(case_id=cid,method="M4",arm="v2",control=ref,prediction_type=k,
                  updates=t["updates"],control_updates=base["updates"],
                  forget_gap_delta=a["forget"]["prediction_gap"]-b["forget"]["prediction_gap"],
                  retain_accuracy_delta=a["retain"]["accuracy"]-b["retain"]["accuracy"],
                  public_test_accuracy_delta=a["public_test"]["accuracy"]-b["public_test"]["accuracy"],
                  auc_distance_delta=(abs(a["forget"]["mia_auc"]-.5)-abs(b["forget"]["mia_auc"]-.5)) if k=="model" else None))
    return out


def main():
    plan=verify_plan()
    stamps=read(ROOT/"finalization.json")
    preds=verify("predictions")
    log=read(P/"prediction_log.json")
    check(ROOT/"finalization.json",log["locked_sha256"])
    check(LOCK,stamps["plan_sha256"])
    check(HERE/"predict.py",stamps["code_sha256"])
    for label,val in stamps["receipts"].items():check(ROOT/label/"receipt.json",val)
    jobs=verify("models")
    models=read(ROOT/"models/method_config.json")
    require(plan["selection_at"]<plan["locked_at"]<jobs["finished"]<stamps["frozen_at"]<
            preds["started"]<preds["finished"]<now(),"Invalid finalization order")
    parts={c["id"]:hold_read(c,models[c["id"]]) for c in plan["cases"]}
    entered=now()
    with (ROOT/"scoring_attempts.jsonl").open("a",encoding="utf-8") as file:
        print(json.dumps(dict(event="Reading saved answers for this scoring attempt",started=entered,
              scorer_sha256=sha(HERE/"score.py"),prediction_receipt_sha256=sha(P/"receipt.json"))),file=file)
    verify("data",private=True)
    answers={ds:source_truth(ds) for ds in su.DATASETS}
    old=OLD/"report/condition_results.json"
    check(old,read(old.parent/"verification.json")["hashes"][old.name])
    indexed={(x["profile"]+"_"+x["history"],x["arm"]):x for x in read(old)["cases"]}
    scores,full,held,heval,miap,checks=[],[],[],[],[],[]
    err=0.
    with stage("scoring") as out:
        for case in plan["cases"]:
            cid=case["id"]
            case["group"]=indexed[cid,"M4"]["group"]
            checks.append(standard(case,models[cid],indexed,full,scores,miap,log["cases"][cid]))
            err=max(err,checks[-1][2],assess_hold(case,models[cid],parts[cid],answers[case["dataset"]],heval,held))
            print("Checked",cid,flush=True)
        require(len(scores)==12440 and len(heval)==1824 and len(full)==160 and len(held)==48,
                f"Incomplete results: {len(scores)}, {len(heval)}, {len(full)}, {len(held)}")
        save(out/"conditions.json",dict(standard=full,fresh_holdout=held))
        table(out/"metrics.csv",scores+heval)
        table(out/"mia_samples.csv",miap)
        table(out/"ablation_results.csv",ablation(full))
        verify_plan()
        verify("models")
        audit_result=dict(status="PASS",plan_locked_at=plan["locked_at"],finalized_at=stamps["frozen_at"],
            predictions_committed_at=preds["finished"],labels_opened_in_successful_scoring_run=entered,scoring_completed_at=now(),
            scoring_attempt_log_sha256=sha(ROOT/"scoring_attempts.jsonl"),
            scientific_scope="Local supplementary evaluation only. Original results unchanged. No new model selection.",
            students_managed_labels=True,official_team_approval=False,scoring_code_sha256=sha(HERE/"score.py"),
            data_code_sha256=sha(HERE/"data.py"),prediction_receipt_sha256=sha(P/"receipt.json"),
            old_holdout_used_for_scoring=False,public_test_reused=True,aegis_rerun=False,
            masked_original_image_checks=1000,id_mismatches=0,earlier_test_or_holdout_overlap=0,
            masked_csv_rows=log["total_holdout_csv_rows"],new_standard_rows=log["total_standard_rows"],
            original_m4_prob_max_diff=log["v1_max_abs_diff"],old_reference_equals_rollback=16,
            old_metrics_checked=sum(x[0] for x in checks),new_metrics_checked=len(scores),
            new_holdout_metrics_checked=len(heval),maximum_error=err)
        save(out/"verification.json",audit_result)
        print("Complete",len(full),len(held),"max error",err,flush=True)


if __name__=="__main__":main()
