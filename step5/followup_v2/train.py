"""Recheck the chosen candidate and build its controls using only Train and Validation."""
from scope import *
import copy
import platform
import numpy as np
import torch
from supplement_v1.compare import feed


def run(ctx,arm,out,previous):
    old=ctx.case["timing"]["bin"]=="older"
    settings={
        "v2":("M4",20 if old else 100,old),
        "v1":("M4",50,False),"M2":("M2",50,False),
        "fixed60":("fixed",60,False),"rate60":("M4",60,False),
        "no_restore":("M4",20 if old else 100,False),
        "common_rate":("fixed",20 if old else 100,old)
    }
    r,cap,monitor=settings[arm]
    case=ctx.case
    source=ctx.cp["original"]
    model,opt,lr=su.setup_run(ctx,r)
    stopper=su.Stopper()
    costs,log=[],[]
    snap=None
    selected=cap
    torch.cuda.synchronize()
    tick=time.perf_counter()
    for i in range(10,cap+1,10):
        costs.extend(su.ten_updates(ctx,model,opt,i))
        if monitor:
            err=su.ce(su.infer(model,ctx.xm),ctx.ym)
            log.append(dict(step=i,loss=err))
            keep,stop=stopper.check(i,err)
            if keep:
                selected=i
                snap=(copy.deepcopy(model.state_dict()),copy.deepcopy(opt.state_dict()),hist._rng_state())
            if stop:break
    if snap:
        model.load_state_dict(snap[0])
        opt.load_state_dict(snap[1])
        hist._restore_rng(snap[2])
    torch.cuda.synchronize()
    duration=time.perf_counter()-tick
    require(len(costs)==cap==i,"Effective compute mismatch")
    cid=case["id"]
    info=dict(arm=arm,case_id=cid,rate=lr,cap=cap,executed=i,selected=selected,monitor=log,
              batch_losses=costs,gradient_updates=i,fit_seconds=duration,batch_sha256=sha256_json(ctx.batches[:i]),
              monitor_sha256=sha256_json(ctx.monitor),timing=case["timing"] if arm not in ["fixed60","M2"] else None)
    path=case["selected_checkpoint"] if arm=="v2" else case["files"].get({"v1":"M4","M2":"M2"}.get(arm))
    if path:
        file=WORK/path
        cp=hist._read_checkpoint(file)
        require(cp["parent_checkpoint_id"]==source["checkpoint_id"] and cp["step"]==200+selected
                and all(torch.equal(t.cpu(),cp["model_state_dict"][name]) for name,t in model.state_dict().items()),
                "Frozen model no longer matches replay")
    else:
        cp=dict(model_id=hist._identity("model"),checkpoint_id=hist._identity("ckpt"),
                experiment_id=hist._identity("exp"),phase="fine_tuning",step=200+selected,
                method="M4",arm=arm,base_model_id=source["base_model_id"],parent_checkpoint_id=source["checkpoint_id"],
                memory_bank_id=case["memory_bank_id"],feature_pipeline_id=source["feature_pipeline_id"],
                history=case["history"],model_state_dict=model.state_dict(),optimizer_state_dict=opt.state_dict(),
                rng_state=hist._rng_state(),model_config=source["model_config"],params=copy.deepcopy(info),
                batch_schedule=ctx.batches,executed_batches=ctx.batches[:i],schedule_id=source["schedule_id"],
                plan_sha256=sha(LOCK))
        file=out/(cid+"_"+arm+".pt")
        torch.save(cp,file)
        path=rel(ROOT/"models"/file.name)
    pred=su.infer(model,ctx.xv)
    saved=hist._read_checkpoint(file)
    require(np.array_equal(su.infer(su.model(saved),ctx.xv),pred),"Checkpoint reload differs")
    if arm!="common_rate":
        required={"v2":KEY,"fixed60":"fixed_60off_60off","rate60":"M4_60off_60off",
                  "v1":su.M4,"M2":su.M2,"no_restore":"M4_20off_100off"}[arm]
        a,key=previous[required]
        require(np.array_equal(a[key],pred),"Validation result differs from original locked study")
    info.update({k:cp[k] for k in ["model_id","checkpoint_id","phase","step","experiment_id"]})
    info.update(checkpoint_bytes=file.stat().st_size,path=path,sha256=sha(file),
                config_hash=sha256_json([sha(LOCK),cid,arm,lr,cap,monitor,selected]),
                schedule_id=source["schedule_id"],base_model_id=source["base_model_id"])
    return info


def main():
    # Guard refuses test source files, public metrics/predictions and old final assessment paths.
    su.guarded()
    hist._seed(21)
    require(torch.cuda.is_available(),"GPU required")
    if not LOCK.exists():freeze_plan()
    plan=verify_plan()
    prior=[read(PRIOR/(f+".json"))["cases"] for f in ("confirmation","equal_budget")]
    meta,manifest={},[]
    with stage("models") as out:
        # Warm up first-step CUDA/Adam overhead without changing any training inputs.
        v=torch.nn.Parameter(torch.ones(1,device="cuda"))
        selftest=torch.optim.Adam([v],lr=.001)
        v.sum().backward()
        selftest.step()
        for seed in [21,42]:
            for ctx in feed(plan["cases"],seed):
                cid=ctx.case["id"]
                previous={}
                for pack in prior:
                    p=next(r for r in pack if r["case"]["id"]==cid)
                    check(WORK/p["path"],p["sha256"])
                    with np.load(WORK/p["path"]) as raw:
                        for item in p["results"]:
                            data={item["key"]:raw[item["key"]]}
                            for name in item["policy_ids"]:previous[name]=(data,item["key"])
                order=ARM+["v1","M2"]
                shift=len(meta)%len(order)
                meta[cid]={}
                for arm in order[shift:]+order[:shift]:
                    info=run(ctx,arm,out,previous)
                    meta[cid][arm]=info
                    manifest.append({k:info[k] for k in ("case_id","arm","checkpoint_id","model_id","experiment_id",
                       "phase","step","path","sha256","base_model_id","schedule_id","config_hash","executed","selected")})
                ref=ctx.cp["reference"]
                path=ctx.case["files"]["reference"]
                meta[cid]["Ref"]=dict(path=path,sha256=sha(WORK/path),
                    **{k:ref[k] for k in ("model_id","checkpoint_id","experiment_id","phase","step","config_hash")})
                print(cid,"all methods verified",flush=True)
        save(out/"method_config.json",meta)
        table(out/"checkpoint_manifest.csv",manifest)
        save(out/"environment.json",dict(device=torch.cuda.get_device_name(0),torch=str(torch.__version__),
             cuda=torch.version.cuda,python=platform.python_version(),numpy=np.__version__,deterministic=True,
             stage="train-only",new_policy_trials=0,weight_matched=48,checked_validation_models=96,
             jobs=len(manifest),gradient_updates=sum(x["executed"] for x in manifest)))


if __name__=="__main__":main()
