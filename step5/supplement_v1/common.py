"""Validation-only image experiments, isolated from the previously evaluated settings."""
import copy
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torchvision.datasets import CIFAR10, SVHN
from torchvision.datasets.utils import check_integrity

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
STORE = HERE / "results"
OLD = WORK / "step5/results"
WIDE = WORK / "step4_b_comparison/results/formal/wide_decay"
PREP = WORK / "B_Step2/artifacts/prepared"
sys.path.insert(0, str(HERE.parent))
from method import exposure_timing, hist, batches_for, DEFAULT, file_sha256 as sha, sha256_json


def require(ok, why):
    if not ok:
        raise ValueError(why)


def now():
    return datetime.now(timezone.utc).isoformat()


def read(f):
    return json.loads(f.read_text("utf-8"))


def records(f):
    with f.open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


def save(f, x):
    f.parent.mkdir(exist_ok=True, parents=True)
    with f.open("x", encoding="utf-8") as h:
        json.dump(x, h, ensure_ascii=False, allow_nan=False, indent=2)


def table(f, rows):
    with f.open("x", encoding="utf-8-sig", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def rel(f):
    return f.relative_to(WORK).as_posix()


def guarded():
    # Training archives and split-ID schedules are allowed, old evaluation values are not.
    prefixes = [os.path.normcase(str(f)) + os.sep for f in
                [WORK/"step5/final_eval", WORK/"raw/aegis2", WORK/"outputs"]]
    blocked = {"test_batch", "test_32x32.mat", "evaluation_labels.csv", "condition_results.json",
               "holdout_labels.csv", "holdout_predictions.csv", "public_test_labels.csv", "metrics.csv"}
    def audit(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        path = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
        require(not any(path.startswith(d) for d in prefixes) and os.path.basename(path) not in blocked
                and not path.endswith(".parquet"), "Access blocked in validation-only experiment")
    sys.addaudithook(audit)


CFG = read(HERE/"design.json")
DATASETS = ["cifar10", "svhn"]
BINS = ["older", "recent"]
def identifier(rule, early, late, es, ls):
    return f"{rule}_{early}{es}_{late}{ls}"


def choices():
    return [dict(id=identifier(r,i,j,a,b),rule=r,old_cap=i,new_cap=j,old_stop=a,new_stop=b,
                 uses_history=(r=="M4" or i!=j or a!=b))
            for r,i,j,a,b in product(CFG["lr_rules"],CFG["caps"],CFG["caps"],CFG["stop"],CFG["stop"])]


M4 = identifier("M4",50,50,"off","off")
M2 = identifier("M2",50,50,"off","off")
FIXED = identifier("fixed",50,50,"off","off")


def spec(policy, case):
    i=BINS.index(case["timing"]["bin"])
    prefix="old_" if i==0 else "new_"
    return policy["rule"],policy[prefix+"cap"],policy[prefix+"stop"]


class TrainCIFAR(CIFAR10):
    def _check_integrity(self):
        # The usual torchvision training integrity check also opens the official Test file.
        return self.train and all(check_integrity(os.path.join(self.root,self.base_folder,f),md)
                                  for f,md in self.train_list)


def dataset(ds):
    if ds=="cifar10":
        data = TrainCIFAR(WORK/"raw", train=True, download=False)
        return data.data.transpose(0,3,1,2), np.array(data.targets)
    data = SVHN(WORK/"raw", split="train",download=False)
    return data.data, np.array(data.labels)


def part(ds,seed,sc):
    folder=PREP/f"{ds}_seed{seed}_{sc}"
    prep=read(folder/"data_preparation.json")
    file=folder/"eval_sets.json"
    require(sha(file)==prep["output_hashes"][file.name],"Split digest mismatch")
    sets=read(file)
    return {k:sets[k] for k in ("retain","forget","validation")}


def ix(ids,ds):
    i=np.array([int(s.rsplit("_",1)[-1]) for s in ids])
    require(all(s==f"{ds}_v1_train_{n:06}" for s,n in zip(ids,i)), "Nontrain ID")
    return i


def partition(ds,seed,tags):
    group=part(ds,seed,"S1")
    other=part(ds,42 if seed==21 else 21,"S1")
    banned=set(sum(other.values(),[]))
    ids=group["validation"]
    require(len(set(ids))==len(ids)==2000 and set(ids).isdisjoint(group["retain"]+group["forget"]),"Mixed splits")
    labels=tags[ix(ids,ds)]
    candidates=[s for s in ids if s not in banned]
    candidates.sort(key=lambda s:hashlib.sha256(("v1/"+s).encode()).hexdigest())
    mapping=dict(zip(ids,labels))
    score={s for k in range(10) for s in [t for t in candidates if mapping[t]==k][:100]}
    require(len(score)==1000 and all(np.count_nonzero(labels==k)==200 for k in range(10)),"Invalid class sizes")
    return [s for s in ids if s not in score],[s for s in ids if s in score]


def saved_inputs():
    from scripts.reproduce import implementation_hash
    result = {}
    def add(f,digest=None):
        path=rel(f)
        val=sha(f)
        require(digest is None or val==digest,"Stored checkpoint mismatch: "+path)
        result[path]=val
        return path
    oldcheck=read(OLD/"report/verification.json")
    selection=OLD/"validation_selection.json"
    require(read(OLD/"protocol.json")["previous_code"]==implementation_hash(), "Changed original ML implementation")
    add(selection, oldcheck["selection_sha256"])
    p=read(selection)
    require([p["adaptive"]["rates"][k] for k in BINS]==CFG["lr_rules"]["M4"] and
            [p["no_history"]["rates"][k] for k in BINS]==CFG["lr_rules"]["fixed"], "Changed prior settings")
    manifest=OLD/"report/checkpoint_manifest.csv"
    add(manifest, oldcheck["hashes"][manifest.name])
    cases=[]
    for r in records(manifest):
        profile,h=r["profile"],r["history"]
        ds,seed,sc=profile.split("_")
        ipath=WIDE/"indexes"/(profile+".json")
        add(ipath)
        info=read(ipath)
        files={"M4":add(WORK/r["path"],r["sha256"]), "retain_bank":add(WORK/r["memory_path"],r["memory_sha256"])}
        prep=PREP/profile
        add(prep/"data_preparation.json",info["source"]["preparation_sha256"])
        add(prep/"eval_sets.json",read(prep/"data_preparation.json")["output_hashes"]["eval_sets.json"])
        for method,job,suffix in [("M2",f"unlearn_{h}_M2","final.pt"), ("original","train_"+h,h+"_step200.pt"),
                                   ("reference","train_r_"+h,"r_"+h+"_step200.pt")]:
            task=info["jobs"][job]
            name="checkpoints/"+suffix
            files[method]=add(WIDE/task["path"]/name,next(x["sha256"] for x in task["files"] if x["path"]==name))
        cases.append(dict(id=profile+"_"+h,dataset=ds,seed=int(seed[4:]),scenario=sc,history=h,files=files,
                          base_model_id=r["base_model_id"],memory_bank_id=r["memory_bank_id"]))
    for f in [HERE/"design.json",HERE/"common.py",HERE/"compare.py",WORK/"step5/method.py",WORK/"step5/design.json",
              WORK/"step4_c_comparison/ft.py",OLD/"protocol.json",WORK/"raw/train_32x32.mat",
              *sorted((WORK/"raw/cifar-10-batches-py").glob("data_batch_*"))]:
        add(f)
    require(len({c["id"] for c in cases})==16,"Expected sixteen cases")
    return cases,result


def check_hashes(lock):
    for k,v in lock["hashes"].items():
        require(sha(WORK/k)==v,"Input changed: "+k)


def setup(case,pixels,tags,train_ids,val_ids):
    ds,seed,sc,h=[case[k] for k in ("dataset","seed","scenario","history")]
    ids=part(ds,seed,sc)
    require(set(train_ids+val_ids)==set(ids["validation"]),"Validation mismatch between scenarios")
    episode=set(ids["forget"])
    retain=set(ids["retain"])
    require(len(episode)==500 and len(retain)==9500 and not episode & retain and
            not (episode | retain) & set(train_ids+val_ids),"Mixed training and Validation")
    cp={k:hist._read_checkpoint(WORK/f) for k,f in case["files"].items() if k!="retain_bank"}
    source,ref=cp["original"],cp["reference"]
    require(all(p["base_model_id"]==case["base_model_id"] and p["history"]==h and
                p["batch_schedule"]==source["batch_schedule"] for p in cp.values()),"Model lineage mismatch")
    require(source["step"]==ref["step"]==200 and cp["M4"]["parent_checkpoint_id"]==source["checkpoint_id"]
            and all(sid in retain for batch in ref["executed_plan"] for sid in batch["sample_ids"]),
            "Reference or parent mismatch")
    bank=read(WORK/case["files"]["retain_bank"])
    require(bank["bank_id"]==case["memory_bank_id"] and len(bank["entries"])==1000 and
            all(r["sample_id"] in retain for r in bank["entries"]),"Wrong memory snapshot")
    case["timing"]=exposure_timing(source["executed_plan"],episode)
    store=SimpleNamespace(ids=ids["retain"]+ids["forget"],episode_ids=episode)
    batches=batches_for(dict(DEFAULT,steps=100),source["batch_schedule"],store,seed)
    require(batches[:50]==[r["sample_ids"] for r in cp["M4"]["executed_plan"][-50:]],"Changed retain schedule")
    flat=sum(batches,[])
    def load(sids):
        pos=ix(sids,ds)
        xs=torch.from_numpy(np.ascontiguousarray(pixels[pos])).float().div_(255).sub_(.5).div_(.5)
        return xs.to("cuda"),tags[pos].astype(np.int64)
    x,y=load(flat)
    xm,ym=load(train_ids)
    xv,yv=load(val_ids)
    return SimpleNamespace(case=case,seed=seed,cp=cp,batches=batches,x=x,y=torch.tensor(y,device="cuda"),
        xm=xm,ym=ym,xv=xv,yv=yv,monitor=train_ids,score=val_ids)


def model(cp):
    net=hist.build_model(cp["model_config"]).cuda()
    net.load_state_dict(cp["model_state_dict"])
    return net


@torch.no_grad()
def infer(net,x):
    net.eval()
    arr=torch.cat([net(b).softmax(1) for b in x.split(256)]).cpu().numpy()
    require(arr.shape==(1000,10) and np.isfinite(arr).all() and np.all(abs(arr.sum(1)-1)<1e-6),"Bad prediction")
    return arr


def ce(p,y):
    return float(-np.log(np.maximum(p[np.arange(len(y)),y].astype("float64"),1e-12)).mean())


def stats(p,q,y):
    correct=(p.argmax(1)==y)
    return dict(accuracy=float(correct.mean()),correct=int(correct.sum()),loss=ce(p,y),
                gap=float((np.abs(p.astype("float64")-q).sum(1)*.5).mean()),
                class_correct=np.bincount(y[correct],minlength=10).tolist())


class Stopper:
    def __init__(self):
        self.misses=0
        self.best=float("inf")
        self.selected=None

    def check(self,step,loss):
        improved=loss<self.best-CFG["min_delta"]
        self.misses = 0 if improved else self.misses+1
        if improved:
            self.best,self.selected=loss,step
        return improved,self.misses>=CFG["patience"]


def prefix(rule,cap,stop,trail):
    stopper=Stopper()
    for item in trail:
        step=item["step"]
        improved,end=stopper.check(step,item["monitor_ce"])
        if improved:best=item
        if step==cap or (stop=="on" and end):
            chosen=best if stop=="on" else item
            return dict(rule=rule,cap=cap,stop=stop,executed=step,selected=chosen["step"],
                        checks=(step//10 if stop=="on" else 0),**chosen["score"])
    raise RuntimeError("Incomplete trajectory")


def setup_run(ctx,rule):
    hist._seed(ctx.seed)
    net=model(ctx.cp["original"])
    rate=CFG["lr_rules"][rule][BINS.index(ctx.case["timing"]["bin"])]
    opt=torch.optim.Adam(net.parameters(),lr=rate)
    return net,opt,rate


def ten_updates(ctx,net,opt,step):
    net.train()
    losses=[]
    for i in range(step-10,step):
        b=slice(50*i,50*(i+1))
        opt.zero_grad(set_to_none=True)
        loss=torch.nn.functional.cross_entropy(net(ctx.x[b]),ctx.y[b])
        loss.backward()
        opt.step()
        losses.append(loss.detach())
    batch=torch.stack(losses).cpu().numpy()
    require(np.isfinite(batch).all(),"Nonfinite loss")
    return batch.tolist()


def matches(ctx,rule,net):
    if rule not in ("M2","M4"):
        return
    a=net.state_dict()
    b=ctx.cp[rule]["model_state_dict"]
    require(a.keys()==b.keys() and all(torch.equal(a[k].cpu(),b[k]) for k in a),"Old "+rule+" replay differs")
