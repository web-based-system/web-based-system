"""Recheck scores and selection against raw validation probabilities. No model fitting."""
import math
from compare import *


def metric_check(p,q,y,r):
    require(len(y)==1000 and all(np.bincount(y)==100),"Expected a balanced half of Validation")
    value=float(np.abs(np.float64(p)-np.float64(q)).sum())/(2*len(y))
    ent=math.fsum(-math.log(max(float(pr),1e-12)) for pr in p[np.arange(len(y)),y])/len(y)
    labels=p.argmax(1)
    diff=max(abs(value-r["gap"]),abs(ent-r["loss"]))
    require(diff<1e-12 and (labels==y).sum()==r["correct"] and r["accuracy"]==r["correct"]/1000
            and all(np.bincount(y[y==labels],minlength=10)==r["class_correct"]),"Incorrect metric")
    return diff


def review():
    plan=read(STORE/"protocol.json")
    check_hashes(plan)
    traces=read(STORE/"traces.json")
    sel=read(STORE/"selection.json")
    live=read(STORE/"confirmation.json")
    bonus=read(STORE/"equal_budget.json")
    require(sha(STORE/"selection.json")==live["selection_sha256"]==bonus["selection_sha256"]
            and sha(STORE/"protocol.json")==sel["protocol_sha256"] and
            sha(STORE/"traces.json")==sel["traces_sha256"] and sha(STORE/"ranked_rules.csv")==sel["ranking_sha256"]
            and sha(STORE/"matched/plan.json")==bonus["plan_hash"]
            and sha(HERE/"equal_budget.py")==read(STORE/"matched/plan.json")["code_sha256"],"Changed after selection")
    require(plan["started"]<sel["selected_at"]<live["started"]<live["completed"]<bonus["completed"], "Bad order")
    ranking,picks=rank(traces)
    require(picks==sel["picks"] and len(ranking)==192 and
            [{k:str(v) for k,v in d.items()} for d in ranking]==records(STORE/"ranked_rules.csv"),"Ranking mismatch")
    errors=[]
    for r in traces:
        f=WORK/r["raw_path"]
        require(sha(f)==r["sha256"],"Corrupted selection data")
        with np.load(f) as data:
            for rule,trail in r["trails"].items():
                for a in trail:
                    key=rule+"_"+str(a["step"])
                    error=metric_check(data[key],data["reference"],data["score_labels"],a["score"])
                    errors.append(error)
                    require(ce(data[key+"_monitor"],data["monitor_labels"])==a["monitor_ce"],"Monitor mismatch")
    saves,checks=0,0
    rows=[]
    fitted=[]
    for phase,pack in (("live",live),("matched",bonus)):
        for item in pack["cases"]:
            c=item["case"]
            ds,seed,sc=c["dataset"],c["seed"],c["scenario"]
            source=part(ds,seed,sc)
            other=part(ds,42 if seed==21 else 21,sc)
            path=WORK/item["path"]
            require(sha(path)==item["sha256"],"Changed prediction file")
            with np.load(path) as data:
                si=set(data["score_ids"])
                mo=set(data["monitor_ids"])
                require(si.isdisjoint(mo) and (si|mo)==set(source["validation"])
                        and si.isdisjoint(sum(other.values(),[])), "Overlap between scoring sets")
                batches=data["retain_batches"].tolist()
                require(len(set(sum(batches,[])))==5000 and set(sum(batches,[]))<=set(source["retain"]),
                        "Wrong FT examples")
                for r in item["results"]:
                    errors.append(metric_check(data[r["key"]],data["reference"],data["score_labels"],r))
                    last,best=r["executed"],r["selected"]
                    require(len(r["batch_losses"])==last and sha256_json(batches[:last])==r["executed_id_hash"]
                            and sha256_json(batches[:best])==r["restored_id_hash"], "Update mismatch")
                    obs=[x["loss"] for x in r["monitor"]]
                    if r["stop"]=="off":
                        require(not obs and best==last==r["cap"], "Unexpected stop")
                    else:
                        checks+=1
                        require(best==10*(np.argmin(obs)+1) and last==10*len(obs), "Incorrect restored step")
                        require(all(i-int(np.argmin(obs[:i+1]))<2 for i in range(len(obs)-1)),
                                "Late stop")
                        require(last==r["cap"] or last-best==20, "Premature stop")
                    if "checkpoint_id" in r:
                        require(sha(WORK/r["path"])==r["sha256"] and picks["best_A_100"] in r["policy_ids"],
                                "Wrong saved candidate")
                        saves+=1
                    fitted.append(last)
                    for pid in r["policy_ids"]:
                        row={k:r[k] for k in ["rule","rate","cap","stop","executed","selected","checks",
                                               "correct","accuracy","gap","loss","update_and_monitor_seconds"]}
                        row.update(phase=phase,policy_id=pid,case_id=c["id"],dataset=ds,seed=seed,
                                   scenario=sc,history=c["history"],early_terminated=last<r["cap"],restored=best<last,
                                   minimum_ce=min(obs) if obs else None,final_monitor_ce=obs[-1] if obs else None,
                                   raw_path=item["path"],array_name=r["key"])
                        row.update({f"class{i}":n/100 for i,n in enumerate(r["class_correct"])})
                        rows.append(row)
    require(saves==16 and len(fitted)==136 and len(errors)==376 and len(rows)==160,"Incomplete study")
    table(STORE/"condition_detail.csv",rows)
    save(STORE/"report_data.json",dict(ranking=ranking,rows=rows,selection=picks))
    summary=dict(status="PASS",checked_at=now(),scope="Exploratory validation only, CNN vs paired_original",
                 locked_at=sel["selected_at"],candidates=len(ranking),eligible=sel["number_eligible"],
                 probe_updates=2400,probe_fits=24,confirmation_fits=len(fitted)-32,matched_fits=32,
                 live_updates=sum(fitted),early_stopping_live_runs=checks,retained_candidate_checkpoints=saves,
                 old_model_tensor_exact=16,old_baseline_tensor_exact=16,recomputed_score_sets=len(errors),
                 max_error=max(errors),cross_seed_overlap_of_scoring_ids_with_train_or_validation=0,
                 public_test_evaluated=False,holdout_evaluated=False,old_final_model_changes=0,
                 files={k:sha(STORE/k) for k in ["protocol.json","selection.json","traces.json","ranked_rules.csv",
                                                  "confirmation.json","equal_budget.json","report_data.json","condition_detail.csv"]})
    save(STORE/"verification.json",summary)
    print("VERIFIED",saves,"new model states",len(errors),"score sets",sum(fitted)+2400,"updates",
          "maximum metric discrepancy",max(errors))


if __name__=="__main__":
    guarded()
    review()
