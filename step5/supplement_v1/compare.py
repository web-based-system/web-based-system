"""Select using seed 21, then confirm only frozen rules against the original model."""
from collections import defaultdict
from statistics import fmean

from common import *


def feed(cases,seed):
    for ds in DATASETS:
        pixels,tags=dataset(ds)
        a,b=partition(ds,seed,tags)
        for case in cases:
            if case["seed"]==seed and case["dataset"]==ds:
                yield setup(case,pixels,tags,a,b)


def trace(ctx):
    c=ctx.case
    print("Explore",c["id"],flush=True)
    q=infer(model(ctx.cp["reference"]),ctx.xv)
    npz=dict(reference=q, monitor_ids=ctx.monitor,score_ids=ctx.score,score_labels=ctx.yv,monitor_labels=ctx.ym,
             executed_batch_ids=ctx.batches)
    result={}
    for r in CFG["lr_rules"]:
        net,optim,rate=setup_run(ctx,r)
        run=[]
        for step in range(10,101,10):
            losses=ten_updates(ctx,net,optim,step)
            if step==50: matches(ctx,r,net)
            screen=infer(net,ctx.xm)
            pred=infer(net,ctx.xv)
            key=f"{r}_{step}"
            npz[key]=pred
            npz[key+"_monitor"]=screen
            run.append(dict(step=step,rate=rate,monitor_ce=ce(screen,ctx.ym),score=stats(pred,q,ctx.yv),
                            batch_losses=losses))
        result[r]=run
    p=STORE/"trials"/(c["id"]+".npz")
    np.savez_compressed(p,**npz)
    return dict(case=c,trails=result,raw_path=rel(p),sha256=sha(p),actual_updates=300)


def summary(measurements):
    rows=measurements
    avg=lambda k:fmean(x[k] for x in rows)
    return dict(accuracy=sum(x["correct"] for x in rows)/(len(rows)*1000),gap=avg("gap"),
                loss=avg("loss"),executed=avg("executed"),selected=avg("selected"),checks=avg("checks"),
                early_count=sum(x["executed"]<x["cap"] for x in rows),
                restore_count=sum(x["selected"]<x["executed"] for x in rows))


def rank(runs):
    items=[]
    for policy in choices():
        obs=[]
        for trial in runs:
            case=trial["case"]
            name,cap,stop=spec(policy,case)
            obs.append(dict(case=case["id"],dataset=case["dataset"],**prefix(name,cap,stop,trial["trails"][name])))
        dsets={k:summary([r for r in obs if r["dataset"]==k]) for k in DATASETS}
        items.append(dict(**policy,**summary(obs),max_cap=max(policy["old_cap"],policy["new_cap"]),
                          **{k+"_accuracy":dsets[k]["accuracy"] for k in DATASETS},
                          **{k+"_gap":dsets[k]["gap"] for k in DATASETS}))
    old=next(x for x in items if x["id"]==M4)
    for x in items:
        x["max_deficit"]=max(0,*[old[k+"_accuracy"]-x[k+"_accuracy"] for k in DATASETS])
        x["eligible"]=x["max_deficit"]==0
    items.sort(key=lambda x:(x["max_deficit"],x["gap"],-x["accuracy"],x["loss"],x["executed"],x["checks"],
                             x["max_cap"],x["old_cap"]+x["new_cap"],x["id"]))
    best=lambda fn:next(x["id"] for x in items if fn(x))
    history=lambda x:x["uses_history"]
    stop_on=lambda x:"on" in (x["old_stop"],x["new_stop"])
    win=dict(original=M4,baseline=M2,fixed=FIXED,all_best=items[0]["id"],
             best_A_100=best(history),
             best_A_50=best(lambda x:history(x) and x["max_cap"]<=50),
             equal_updates=best(lambda x: history(x) and x["old_cap"]+x["new_cap"]==100 and not stop_on(x)),
             history_free=best(lambda x:not history(x)),
             stop_enabled=best(lambda x:history(x) and stop_on(x)))
    # Freeze additional single-factor comparisons at the winning caps/rates, before seed 42.
    t=next(x for x in items if x["id"]==win["best_A_100"])
    r,i,j=t["rule"],t["old_cap"],t["new_cap"]
    win.update(stopping_removed=identifier(r,i,j,"off","off"),
               same_caps_with_stopping=identifier(r,i,j,"on","on"),
               both_50=identifier(r,50,50,t["old_stop"],t["new_stop"]))
    return items,win


def select():
    require(not STORE.exists(),"Use a fresh output directory")
    cases,locked=saved_inputs()
    plan=dict(started=now(),device=torch.cuda.get_device_name(0),torch=str(torch.__version__),
              cuda=torch.version.cuda,cases=cases,hashes=locked,design=CFG,policies=choices(),
              public_test_evaluated=False,holdout_evaluated=False)
    require(len(plan["policies"])==192, "Incomplete grid")
    (STORE/"trials").mkdir(parents=True)
    save(STORE/"protocol.json",plan)
    runs=[trace(ctx) for ctx in feed(cases,CFG["fit_seed"])]
    require(len(runs)==8,"Wrong selection sources")
    scores,picks=rank(runs)
    save(STORE/"traces.json",runs)
    table(STORE/"ranked_rules.csv",scores)
    sel=dict(selected_at=now(),protocol_sha256=sha(STORE/"protocol.json"),traces_sha256=sha(STORE/"traces.json"),
             ranking_sha256=sha(STORE/"ranked_rules.csv"),picks=picks,
             chosen=[s for s in scores if s["id"] in picks.values()],
             number_eligible=sum(x["eligible"] for x in scores),candidates=len(scores),
             actual_fits=24,actual_updates=2400,selection_seed=21,replication_seed_evaluated=False)
    save(STORE/"selection.json",sel)
    print("Locked",sel["selected_at"],picks,flush=True)


def real(ctx,settings,keep):
    """Check the stopping decision during training. Score only AFTER loading the chosen step."""
    rule,cap,stop=settings
    net,opt,rate=setup_run(ctx,rule)
    stopper=Stopper()
    monitor_log=[]
    losses=[]
    selected=cap
    snap=None
    torch.cuda.synchronize()
    start=time.perf_counter()
    for step in range(10,cap+1,10):
        losses.extend(ten_updates(ctx,net,opt,step))
        if stop=="on":
            mc=ce(infer(net,ctx.xm),ctx.ym)
            monitor_log.append(dict(step=step,loss=mc))
            improved,finish=stopper.check(step,mc)
            if improved:
                selected=step
                snap=(copy.deepcopy(net.state_dict()),copy.deepcopy(opt.state_dict()),hist._rng_state())
            if finish:break
    if snap is not None:
        net.load_state_dict(snap[0])
        opt.load_state_dict(snap[1])
        hist._restore_rng(snap[2])
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    if selected==50:matches(ctx,rule,net)
    p=infer(net,ctx.xv)
    s=dict(rule=rule,cap=cap,stop=stop,executed=step,selected=selected,rate=rate,checks=len(monitor_log),
           monitor=monitor_log,update_and_monitor_seconds=elapsed,batch_losses=losses,
           executed_id_hash=sha256_json(ctx.batches[:step]),restored_id_hash=sha256_json(ctx.batches[:selected]))
    if keep:
        cp=ctx.cp["original"]
        path=STORE/"live"/(ctx.case["id"]+".pt")
        payload=dict(model_id=hist._identity("model"),checkpoint_id=hist._identity("ckpt"),
            experiment_id=hist._identity("exp"),phase="fine_tuning",scope="exploratory_validation_only",
            step=200+selected,parent_checkpoint_id=cp["checkpoint_id"],base_model_id=cp["base_model_id"],
            feature_pipeline_id=cp["feature_pipeline_id"],memory_bank_id=ctx.case["memory_bank_id"],
            model_state_dict=net.state_dict(),optimizer_state_dict=opt.state_dict(),rng_state=hist._rng_state(),
            model_config=cp["model_config"],params=s.copy(),schedule_id=cp["schedule_id"],
            batch_schedule=ctx.batches,executed_batches=ctx.batches[:step],selection_sha256=sha(STORE/"selection.json"))
        torch.save(payload,path)
        reload=hist._read_checkpoint(path)
        require(np.array_equal(infer(model(reload),ctx.xv),p),"Reload differs")
        s.update(path=rel(path),sha256=sha(path),checkpoint_id=payload["checkpoint_id"])
    return s,p


def confirm():
    plan=read(STORE/"protocol.json")
    locked=read(STORE/"selection.json")
    check_hashes(plan)
    for f,k in [("protocol.json","protocol_sha256"),("traces.json","traces_sha256"),("ranked_rules.csv","ranking_sha256")]:
        require(sha(STORE/f)==locked[k],"Changed selection evidence")
    selection_hash=sha(STORE/"selection.json")
    trials={x["case"]["id"]:x for x in read(STORE/"traces.json")}
    (STORE/"live").mkdir()
    start=now()
    out=[]
    for seed in [21,42]:
        for ctx in feed(plan["cases"],seed):
            c=ctx.case
            by_params=defaultdict(list)
            for pol in locked["chosen"]:by_params[spec(pol,c)].append(pol["id"])
            print("Live",c["id"],len(by_params),"fits",flush=True)
            q=infer(model(ctx.cp["reference"]),ctx.xv)
            raw=dict(monitor_ids=ctx.monitor,score_ids=ctx.score,score_labels=ctx.yv,reference=q,
                     retain_batches=ctx.batches)
            results=[]
            for n,(key,using) in enumerate(by_params.items()):
                result,p=real(ctx,key,locked["picks"]["best_A_100"] in using)
                result.update(stats(p,q,ctx.yv))
                item=f"fit{n}"
                raw[item]=p
                result.update(key=item,policy_ids=using)
                if seed==21:
                    first=trials[c["id"]]
                    prefix_result=prefix(*key,first["trails"][key[0]])
                    require(all(result[k]==v for k,v in prefix_result.items()),"Online stop versus trace mismatch")
                    with np.load(WORK/first["raw_path"]) as f:
                        require(np.array_equal(f[f'{key[0]}_{result["selected"]}'],p),"Prefix replay mismatch")
                results.append(result)
            f=STORE/"live"/(c["id"]+".npz")
            np.savez_compressed(f,**raw)
            out.append(dict(case=c,results=results,path=rel(f),sha256=sha(f)))
    check_hashes(plan)
    require(selection_hash==sha(STORE/"selection.json"),"Post-evaluation tuning")
    save(STORE/"confirmation.json",dict(started=start,completed=now(),cases=out,selection_sha256=selection_hash))
    print("Live runs complete",len(out),sum(len(x["results"]) for x in out),flush=True)


if __name__=="__main__":
    guarded()
    hist._seed(21)
    require(torch.cuda.is_available(),"CUDA required")
    if sys.argv[1:] == ["select"]:select()
    elif sys.argv[1:] == ["confirm"]:confirm()
    else:raise ValueError("Expected select or confirm")
