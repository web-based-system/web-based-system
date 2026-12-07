"""Custodian only. Select additional images deterministically and isolate answers."""
from collections import Counter
from scope import *
from PIL import Image
from torchvision.datasets import CIFAR10, SVHN
import numpy as np


def h(pixels):
    return hashlib.sha256(pixels.tobytes()).hexdigest()


def prepare(out,ds):
    base=WORK/"raw"
    if ds=="cifar10":
        pool=CIFAR10(base,train=False)
        src=base/"cifar-10-batches-py/test_batch"
        images,y=pool.data.transpose(0,3,1,2),np.array(pool.targets)
    else:
        pool=SVHN(base,split="test")
        src=base/"test_32x32.mat"
        images,y=pool.data,np.array(pool.labels)
    recorded=read(WORK/"step5/final_eval/results/data/image_sources.json")
    check(src,recorded[ds]["source_sha256"])
    folder=out/ds
    (folder/"inputs").mkdir(parents=True)
    excluded=set()
    for seed in [21,42]:
        public=None
        for sc in ["S1","S2"]:
            groups=read(su.PREP/(f"{ds}_seed{seed}_{sc}")/"eval_sets.json")
            excluded.update(groups["public_test"])
            excluded.update(groups["holdout"])
            require(public is None or public==groups["public_test"],"Wrong Public Test split")
            public=groups["public_test"]
        order=[int(s.rsplit("_",1)[-1]) for s in public]
        np.savez_compressed(folder/f"public{seed}.npz",ids=np.array(public),pixels=images[order])
    train={h(x) for x in su.dataset(ds)[0]}
    hashes=list(map(h,images))
    dup=Counter(hashes)
    groups=[[] for _ in range(10)]
    for i,pixel_hash in enumerate(hashes):
        sid=f"{ds}_v1_test_{i:06}"
        if sid in excluded or pixel_hash in train or dup[pixel_hash]>1:continue
        choice=hashlib.sha256((DESIGN["salt"]+sid).encode()).hexdigest()
        groups[int(y[i])].append((choice,sid,i))
    chosen=sorted([v for g in groups for v in sorted(g)[:50]],key=lambda v:v[1])
    require(len(chosen)==500 and min(map(len,groups))>=50 and not excluded & {s for _,s,_ in chosen},
            "Not enough unused test samples")
    mask,labels,manifest=[],[],[]
    for _,s,i in chosen:
        file="inputs/"+s+".png"
        Image.fromarray(images[i].transpose(1,2,0)).save(folder/file)
        mask.append(dict(sample_id=s,input_path=file))
        labels.append(dict(sample_id=s,label=int(y[i])))
        manifest.append(dict(sample_id=s,dataset_id=ds,dataset_version="v1",source_index=i,source_split="test",
                             split="holdout",pixel_sha256=hashes[i]))
    private=out/"private"/ds
    private.mkdir(parents=True)
    table(folder/"holdout_inputs.csv",mask)
    table(folder/"split_manifest.csv",manifest)
    table(private/"holdout_labels.csv",labels)
    x=dict(dataset_id=ds,official_source=rel(src),sha256=sha(src),original_n=len(y),
           previous_test_ids_excluded=len(excluded),eligible=sum(map(len,groups)),
           min_available_per_class=min(map(len,groups)),selected=500,per_class=50,
           overlap_all_stored_public_and_holdout=0,exact_duplicates=0,shared_across_8_conditions=True)
    print(ds,"excluded",len(excluded),"selected",500,flush=True)
    return x


if __name__=="__main__":
    verify_plan()
    verify("models")
    with stage("data") as out:
        datasets={ds:prepare(out,ds) for ds in ["cifar10","svhn"]}
        save(out/"dataset_manifest.json",dict(code_sha256=sha(HERE/"data.py"),salt=DESIGN["salt"],
              model_receipt_sha256=sha(ROOT/"models/receipt.json"),datasets=datasets))
