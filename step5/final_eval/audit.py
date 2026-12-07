"""Cross-check source labels, actual exposure records and metrics. No fitting or predictions."""
import math
from collections import Counter, defaultdict
from itertools import chain

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from sklearn.metrics import f1_score
from torchvision.datasets import CIFAR10, SVHN

from common import CFG, DATA, HERE, KINDS, ROOT, TEXT, WORK, file_sha256, now, read, records, require, save, sha256_json, stage, table, verify
from freeze import lockfiles
from prepare import digest, normalized


def check_source():
    folder=DATA/"aegis2"
    official={}
    for split,expected in CFG["source"]["sha256"].items():
        path=WORK/"raw/aegis2"/(split+".json")
        require(file_sha256(path)==expected,"Changed raw data")
        official[split]=read(path)
    truth={"aegis2":{}}
    counts={}
    all_records=[]
    for cohort,n in CFG["sampling"]["split_counts"].items():
        hold=cohort=="holdout"
        where=DATA/"private/aegis2" if hold else folder
        rows=read(where/("provenance.json" if hold else cohort+".json"))
        answers={r["sample_id"]:int(r["label"]) for r in records(where/(cohort+"_labels.csv"))}
        require(len(answers)==len(rows)==n,"Wrong size")
        for row in rows:
            sid=row["sample_id"]
            split=row["source_split"]
            r=official[split][row["source_index"]]
            require(split==("test" if cohort in ("holdout","public_test") else cohort)
                    and r["id"]==row["row_id"] and r["response"]==row["text"]
                    and digest(normalized(r["prompt"]))==row["conversation_id"]
                    and digest(normalized(r["response"]))==row["response_digest"]
                    and r["response_label_source"]==row["label_source"]
                    and r["response_label"]==row["original_label"]==CFG["sampling"]["labels"][answers[sid]]
                    and row["label"]==answers[sid],"Incorrect Aegis mapping")
            if hold:
                require((folder/"inputs"/(sid+".txt")).read_bytes()==r["response"].encode("utf-8"),"Text input mismatch")
            truth["aegis2"][sid]=int(r["response_label"]=="unsafe")
            all_records.append(row)
        counts[cohort]=dict(n=n,safe=n-sum(answers.values()),unsafe=sum(answers.values()),
                           source_counts=dict(Counter(r["label_source"] for r in rows)),
                           unsafe_sources=dict(Counter(r["label_source"] for r in rows if r["label"])))
    for key in ("row_id","sample_id","response_digest","conversation_id"):
        require(len({r[key] for r in all_records})==4100, "Aegis overlap: "+key)
    sources=read(DATA/"image_sources.json")
    for name in ("cifar10","svhn"):
        ds=CIFAR10(WORK/"raw",train=False) if name=="cifar10" else SVHN(WORK/"raw",split="test")
        require(file_sha256(WORK/sources[name]["source"])==sources[name]["source_sha256"],"Changed image source")
        for seed in (21,42):
            key=f"{name}_seed{seed}"
            labels=records(DATA/"private"/key/"holdout_labels.csv")
            for scenario in ("S1","S2"):
                sets=read(WORK/"B_Step2/artifacts/prepared"/(key+"_"+scenario)/"eval_sets.json")
                ids=set(sets["holdout"])
                require({r["sample_id"] for r in labels}==ids and len(labels)==len(ids)==500
                        and all(ids.isdisjoint(s) for k,s in sets.items() if k!="holdout"),"Holdout split mismatch")
            truth[key]={}
            for r in labels:
                sid=r["sample_id"]
                im,y=ds[int(sid.split("_")[-1])]
                with Image.open(DATA/key/"inputs"/(sid+".png")) as q:
                    require(np.array_equal(im,q) and y==int(r["label"]),"Image or answer mismatch")
                truth[key][sid]=int(y)
    return truth,counts


def check_training():
    summary,episodes=[],[]
    for seed in (21,42):
        folder=TEXT/str(seed)
        info=read(folder/"metadata.json")
        role={r["sample_id"]:r["role"] for r in records(DATA/"aegis2"/str(seed)/"deletion_manifest.csv")}
        base=[k for k,v in role.items() if v=="base"]
        ep={k for k,v in role.items() if v=="episode"}
        episodes.append(ep)
        require(sha256_json(base)==info["pipeline"]["fit_ids_sha256"],"Base fit ID mismatch")
        schedule=read(folder/"batch_schedule.json")
        blocks=schedule["blocks"]
        sequence=lambda k: list(chain.from_iterable(blocks[k]))
        require(Counter(sequence("Base"))==dict.fromkeys(base,5)
                and Counter(sequence("E"))==dict.fromkeys(ep,4)
                and len(set(sequence("FT")))==800 and set(sequence("FT"))<=set(base)
                and set(sequence("B_core")+sequence("B_fill"))==set(base),"Batch content mismatch")
        orders={"early":["E","B_core"],"late":["B_core","E"],"r_early":["B_fill","B_core"],
                "r_late":["B_core","B_fill"]}
        require(all(schedule["runs"][name]==order for name,order in orders.items()),"Wrong history")
        ex=iter(records(folder/"exposure_log.csv"))
        loss=iter(records(folder/"training_history.csv"))
        observed=[]
        for name,parts in schedule["runs"].items():
            step=100 if name.endswith("_ft") else 0
            ep_steps=[]
            for part in parts:
                for batch in blocks[part]:
                    step+=1
                    log=next(loss)
                    require(log["condition"]==name and int(log["step"])==step and math.isfinite(float(log["loss"])),
                            "Step mismatch")
                    for pos,sid in enumerate(batch):
                        r=next(ex)
                        require((r["condition"],int(r["step"]),int(r["batch_position"]),r["sample_id"],r["role"],r["block"])
                                ==(name,step,pos,sid,role[sid],part),"Actual exposure mismatch")
                        if sid in ep:ep_steps.append(step)
            expected=range(1,21) if name=="early" else range(81,101) if name=="late" else ()
            require(set(ep_steps)==set(expected) and len(ep_steps)==len(expected)*32,"Episode window mismatch")
            observed.append(dict(condition=name,episode_count=len(ep_steps),episode_steps=sorted(set(ep_steps))))
        require(next(loss,None) is None and next(ex,None) is None,"Unexpected updates")
        with np.load(folder/"full_bank.npz") as a, np.load(folder/"retain_bank.npz") as b:
            mask=np.isin(a["ids"], base)
            require(set(a["ids"])==set(role) and list(b["ids"])==base and
                    all(np.array_equal(a[k][mask],b[k]) for k in ["labels","features","roles"]),"Invalid retained memory")
        cp=records(folder/"checkpoint_manifest.csv")
        require(len(cp)==info["checkpoint_reload_count"]==25 and all(
                [int(r["step"]) for r in cp if r["condition"]==m]==[0,20,50,80,100] for m in orders),
                "Checkpoint timeline mismatch")
        summary.append(dict(seed=seed,exposure=observed,fit_ids=len(base),deleted=len(ep),
                         retain_memory=len(base),reference_episode_count=0,checkpoint_reload_count=len(cp)))
    return summary,len(episodes[0]&episodes[1])


def recompute(cases,truth):
    """Independent aggregation directly from Parquet and official labels."""
    rows=records(ROOT/"evaluation/metrics.csv")
    pending=defaultdict(list)
    for r in rows:
        pending[r["case_id"]].append(r)
    maximum=0.
    val_error=0.
    for c in cases:
        name=c["case_id"]
        cols=["method","eval_set","sample_id"]+[k+"_probs" for k in KINDS]
        data=pq.read_table(ROOT/"predictions"/name/"model_predictions.parquet",columns=cols).to_pylist()
        parts=defaultdict(list)
        for r in data: parts[r["method"],r["eval_set"]].append(r)
        arrays={}
        ids={}
        for (m,e),rs in parts.items():
            rs.sort(key=lambda r:r["sample_id"])
            keys=[r["sample_id"] for r in rs]
            require(e not in ids or ids[e]==keys,"Unpaired Reference")
            ids[e]=keys
            for k in KINDS: arrays[m,e,k]=np.asarray([r[k+"_probs"] for r in rs])
        if c["modality"]=="text":
            with np.load(TEXT/str(c["seed"])/"validation_predictions.npz") as val:
                require(list(val["sample_ids"])==ids["validation"],"Wrong validation IDs")
                for m,cp in c["targets"].items():
                    v=val[cp["condition"]+"_"+str(cp["step"])]
                    delta=float(abs(v-arrays[m,"validation","model"]).max())
                    require(delta<=1e-6,"Validation inference mismatch")
                    val_error=max(val_error,delta)
        tags={e:np.array([truth[c["holdout_key"]][sid] for sid in keys]) for e,keys in ids.items()}
        for row in pending.pop(name):
            m,e,k,metric=(row[u] for u in ("method","eval_set","prediction_type","metric_name"))
            y=tags[e]
            p=arrays[m,e,k]
            assigned=p.argmax(axis=1)
            n=len(y)
            if metric=="accuracy":
                sel=np.ones(n,bool) if not row["class_id"] else y==int(row["class_id"])
                n=int(sel.sum())
                v=np.count_nonzero(assigned[sel]==y[sel])/n
            elif metric=="macro_f1":
                v=f1_score(y,assigned,average="macro")
            elif metric in ("unsafe_recall","safe_false_positive_rate"):
                sel=y==int(metric=="unsafe_recall")
                n=int(sel.sum())
                v=np.count_nonzero(assigned[sel])/n
            elif metric=="cross_entropy":
                v=math.fsum(-math.log(max(x,1e-12)) for x in p[np.arange(n),y])/n
            elif metric in ("prediction_gap","gap_reduction"):
                target="RefFT" if row["reference_policy"]=="paired_finetuned" else "Ref"
                ref=arrays[target,e,k]
                v=abs(p-ref).sum()/(2*n)
                if metric=="gap_reduction":v=abs(arrays["M0",e,k]-ref).sum()/(2*n)-v
            else:
                raise ValueError("Unknown metric: "+metric)
            diff=abs(float(row["value"])-v)
            require(diff<1e-12 and int(row["n_samples"])==n,"Metric value or denominator mismatch")
            maximum=max(maximum,diff)
    require(len(rows)==3288 and not pending,"Missing metric sets")
    return len(rows),float(maximum),val_error


def audit(out):
    receipts={k:verify(k,private=True) for k in ["data","text","finalization","predictions","evaluation"]}
    timeline=list(receipts.values())
    require(all(x["completed"]<=y["started"] for x,y in zip(timeline,timeline[1:])),"Stage order mismatch")
    chk=read(ROOT/"evaluation/evaluation_log.json")
    require(file_sha256(HERE/"score.py")==chk["code_sha256"] and
            file_sha256(ROOT/"predictions/receipt.json")==chk["prediction_receipt_sha256"] and
            chk["finalized_at"]<chk["predictions_committed_at"]<chk["labels_opened_for_scoring_at"],
            "Evaluation order mismatch")
    final=read(ROOT/"finalization/manifest.json")
    lockfiles(final)
    truth,counts=check_source()
    training,overlap=check_training()
    n,error,delta=recompute(final["cases"],truth)
    result=dict(status="PASS",scope="Local consistency checks only. Conversation grouping uses a proxy.",
             checked_at=now(),finalization_id=final["finalization_id"],code_sha256=file_sha256(HERE/"audit.py"),
             evaluation_receipt_sha256=file_sha256(ROOT/"evaluation/receipt.json"),text_source_checks=4100,
             image_source_checks=2000,text_counts=counts,training=training,episode_overlap_between_seeds=overlap,
             source_id_errors=0,recomputed_metrics=n,max_absolute_error=error,validation_probability_max_diff=delta,
             frozen_files=len(final["file_hashes"]),frozen_hash_changes=0,official_team_signoff=False,
             external_blind=False,web_reproduction_submission_excluded=True)
    save(out/"verification.json",result)
    checks=[
        ("S5-AEGIS-01","A","local_pass","data/aegis2/dataset_manifest.json"),
        ("S5-AEGIS-02","A","local_pass_proxy_only","data/aegis2/split_manifest.csv"),
        ("S5-AEGIS-03","B","local_pass","text/{seed}/metadata.json"),
        ("S5-AEGIS-04","B","local_pass","text/{seed}/exposure_log.csv"),
        ("S5-AEGIS-05","A","local_pass","evaluation/metrics.csv"),
        ("S5-AEGIS-06","A+B","local_pass","../config.json"),
        ("S5-AEGIS-07","C+D","excluded",""),
        ("S5-HOLDOUT-01","A+B","local_pass","finalization/manifest.json"),
        ("S5-HOLDOUT-02","B+C","local_pass","predictions/prediction_log.csv"),
        ("S5-HOLDOUT-03","B+C","local_pass","predictions/{case_id}/holdout_predictions.csv"),
        ("S5-HOLDOUT-04","A","local_pass","evaluation/evaluation_log.json"),
        ("S5-HOLDOUT-05","A+B+C","stored_locally_submission_excluded","evaluation/receipt.json"),
        ("S5-HOLDOUT-06","all","student_managed_masked_evaluation","audit/verification.json")]
    table(out/"verification_results.csv",[dict(check_id=i,owner=r,status=s,evidence=e) for i,r,s,e in checks])
    print("Metrics",n,"max error",error,"validation max error",delta,"source labels and masked inputs matched",flush=True)


if __name__=="__main__":
    with stage("audit") as out:
        audit(out)
