"""Diagnostic controls matched to the selected model's mean number of updates."""
from compare import *


def run():
    lock=read(STORE/"protocol.json")
    check_hashes(lock)
    selection=read(STORE/"selection.json")
    key=selection["picks"]["best_A_100"]
    require(key==identifier("M4",20,100,"on","off"),"Not the expected locked rule")
    tag=sha(STORE/"selection.json")
    (STORE/"matched").mkdir()
    plan=dict(created=now(),code_sha256=sha(HERE/"equal_budget.py"),selection_sha256=tag,
              purpose="After selection, diagnostic only. Do not include these in the ranking.",
              controls=["M4_60off_60off","fixed_60off_60off"])
    save(STORE/"matched/plan.json",plan)
    traces={t["case"]["id"]:t for t in read(STORE/"traces.json")}
    cases=[]
    for seed in (21,42):
        for ctx in feed(lock["cases"],seed):
            name=ctx.case["id"]
            q=infer(model(ctx.cp["reference"]),ctx.xv)
            raw=dict(score_ids=ctx.score,score_labels=ctx.yv,reference=q,monitor_ids=ctx.monitor,retain_batches=ctx.batches)
            rows=[]
            for policy in plan["controls"]:
                rule=policy.split("_")[0]
                res,p=real(ctx,(rule,60,"off"),keep=False)
                if seed==21:
                    with np.load(WORK/traces[name]["raw_path"]) as f:
                        require(np.array_equal(p,f[rule+"_60"]),"Budget match failed")
                res.update(stats(p,q,ctx.yv),policy_ids=[policy],key=rule)
                raw[rule]=p
                rows.append(res)
            file=STORE/"matched"/(name+".npz")
            np.savez_compressed(file,**raw)
            cases.append(dict(case=ctx.case,results=rows,path=rel(file),sha256=sha(file)))
        print("Budget controls complete",seed,flush=True)
    require(sha(STORE/"selection.json")==tag,"Policy changed")
    save(STORE/"equal_budget.json",dict(completed=now(),selection_sha256=tag,plan_hash=sha(STORE/"matched/plan.json"),cases=cases))


if __name__=="__main__":
    guarded()
    hist._seed(21)
    run()
