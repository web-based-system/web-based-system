"""Train the two Aegis histories and their controls without reading test labels."""
import copy
import platform
import time
import uuid
from collections import Counter

import joblib
import numpy as np
import sklearn
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
from threadpoolctl import threadpool_limits
from torch import nn

from common import CFG, DATA, HERE, TEXT, file_sha256, read, records, rel, require, save, sha256_json, stage, table
from ml.history_training import _seed, _rng_state


def uid(kind):
    return kind + "_" + str(uuid.uuid4())


def build_model():
    inp, hidden, out = CFG["text"]["mlp"]
    return nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(), nn.Linear(hidden, out))


def schedule(seed, roles):
    cfg = CFG["text"]
    rng = np.random.default_rng(seed)
    base = [k for k in roles if roles[k] == "base"]
    episode = [k for k in roles if roles[k] == "episode"]
    require((len(base), len(episode)) == (3040, 160), "Invalid train split")
    def perm(ids):
        return rng.permutation(ids).tolist()
    def batches(flat):
        return np.asarray(flat).reshape(-1, cfg["batch_size"]).tolist()
    blocks = dict(Base=batches(sum([perm(base) for _ in range(cfg["base_epochs"])], [])),
                  E=batches(sum([perm(episode) for _ in range(cfg["episode_repeats"])], [])))
    order = perm(base)
    blocks.update(B_core=batches(order[:2560]), B_fill=batches(order[2560:] + perm(order[:2560])[:160]),
                  FT=batches(perm(base)[:cfg["batch_size"] * cfg["ft_steps"]]))
    runs = dict(base=["Base"], early=["E","B_core"], late=["B_core","E"],
                r_early=["B_fill","B_core"], r_late=["B_core","B_fill"])
    runs.update({name + "_ft": ["FT"] for name in list(runs)[1:]})
    return dict(blocks=blocks, runs=runs, seed=seed, batch_size=cfg["batch_size"])


def train(root, seed):
    start = time.perf_counter()
    cfg = CFG["text"]
    _seed(seed)
    src = DATA/"aegis2"
    receipt = read(DATA/"receipt.json")
    for f in ["train.json", "validation.json", "forget_requests.csv", f"{seed}/deletion_manifest.csv"]:
        require(file_sha256(src/f) == receipt["files"]["aegis2/"+f], "Data changed since preparation")
    dest = root / str(seed)
    dest.mkdir()
    folder = TEXT / str(seed)
    train_rows = read(src/"train.json")
    val_rows = read(src/"validation.json")
    ids = [r["sample_id"] for r in train_rows]
    index = {sid:i for i, sid in enumerate(ids)}
    roles = {r["sample_id"]:r["role"] for r in records(src/str(seed)/"deletion_manifest.csv")}
    request = {r["deletion_request_id"] for r in records(src/"forget_requests.csv") if int(r["seed"])==seed}
    require(len(request)==1 and list(roles)==ids, "Invalid request")
    batch = schedule(seed, roles)
    save(dest/"batch_schedule.json", batch)
    config_hash = file_sha256(HERE/"config.json")
    base_id = uid("model")
    common = dict(config_hash=config_hash, seed=seed, feature_pipeline_id=uid("feature"),
                  base_model_id=base_id, schedule_id="schedule_"+sha256_json(batch)[:16],
                  deletion_request_id=request.pop(), schedule_sha256=file_sha256(dest/"batch_schedule.json"))
    base = np.array([roles[sid]=="base" for sid in ids])
    y = np.array([r["label"] for r in train_rows], dtype="int64")
    params = {**cfg["tfidf"], "ngram_range":tuple(cfg["tfidf"]["ngram_range"])}
    pipe = make_pipeline(TfidfVectorizer(**params), TruncatedSVD(cfg["svd"],random_state=seed),
                         Normalizer(norm=cfg["feature_norm"]))
    fit_ids = np.asarray(ids)[base].tolist()
    pipe.fit([train_rows[index[sid]]["text"] for sid in fit_ids])
    joblib.dump(pipe,dest/"features.joblib",compress=3)
    features = pipe.transform([r["text"] for r in train_rows]).astype("float32")
    val_features = pipe.transform([r["text"] for r in val_rows]).astype("float32")
    require(features.shape==(3200,128) and np.isfinite(features).all(), "Bad training features")
    pipeline = dict(path=rel(folder/"features.joblib"), sha256=file_sha256(dest/"features.joblib"),
                    fitted_on="base", fit_ids_sha256=sha256_json(fit_ids), fit_n=len(fit_ids),
                    vocabulary_size=len(pipe[0].vocabulary_), variance=float(pipe[1].explained_variance_ratio_.sum()),
                    train_zero_vectors=int((np.linalg.norm(features,axis=1)==0).sum()))
    banks = {}
    for role,sel in [("full",np.ones(len(ids),bool)), ("retain",base)]:
        file = role + "_bank.npz"
        np.savez_compressed(dest/file,ids=np.array(ids)[sel],labels=y[sel],features=features[sel],
                            roles=np.asarray(list(roles.values()))[sel])
        banks[role] = dict(path=rel(folder/file),sha256=file_sha256(dest/file),memory_bank_id=uid("bank"),
                           feature_pipeline_id=common["feature_pipeline_id"],count=int(sel.sum()))
    x = torch.as_tensor(features,device="cuda")
    y_train = torch.as_tensor(y,device="cuda")
    xv = torch.as_tensor(val_features,device="cuda")
    yv = torch.tensor([r["label"] for r in val_rows],device="cuda")
    initial = build_model().to("cuda")
    states, ends, val_predictions = {}, {}, {}
    val_log, losses, manifest, exposures = [], [], [], []
    timings, zero_states = {}, []
    for name,blocks in batch["runs"].items():
        timer = time.perf_counter()
        ft = name.endswith("_ft")
        phase = "base" if name=="base" else "fine_tuning" if ft else "history"
        lr = cfg["ft_lr" if ft else "base_lr" if name=="base" else "history_lr"]
        parent = name[:-3] if ft else "base"
        model = copy.deepcopy(initial)
        if phase!="base":
            model.load_state_dict(states[parent])
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        run = dict(condition=name,phase=phase,model_id=base_id if name=="base" else uid("model"),
                   experiment_id=uid("exp"))
        if phase=="history":
            require(not optimizer.state, "Unreset Adam")
            zero_states.append({k:v.clone() for k,v in model.state_dict().items()})
        plan = [(block,b) for block in blocks for b in batch["blocks"][block]]
        require(len(plan)=={"base":475,"history":100,"fine_tuning":25}[phase], "Wrong step count")
        save_at = set(cfg["save_steps"]) if phase=="history" else {len(plan)}
        names = []
        update_seconds = 0.0
        for step_idx in range(len(plan)+1):
            step = step_idx + (cfg["history_steps"] if ft else 0)
            if step_idx:
                block, samples = plan[step_idx-1]
                actual = [index[sid] for sid in samples]
                names.extend(samples)
                train_start = time.perf_counter()
                model.train()
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(x[actual]),y_train[actual])
                loss.backward()
                optimizer.step()
                value=float(loss.detach())
                update_seconds += time.perf_counter()-train_start
                losses.append(dict(**run,step=step,block=block,lr=lr,batch_size=len(actual),loss=value))
                exposures.extend(dict(**run,step=step,batch_position=j,sample_id=ids[i],role=roles[ids[i]],block=block)
                                 for j,i in enumerate(actual))
            if step_idx not in save_at and not (name=="base" and step_idx and step_idx % 95==0):
                continue
            model.eval()
            with torch.no_grad():
                logits=model(xv)
                probs=logits.softmax(1).cpu().numpy()
                ce=float(nn.functional.cross_entropy(logits,yv))
            tags=yv.cpu().numpy()
            best=probs.argmax(1)
            key=f"{name}_{step}"
            val_predictions[key]=probs
            refid=""
            if step_idx in save_at:
                filename=key+".pt"
                refid=uid("ckpt")
                meta=dict(**common, **run,checkpoint_id=refid,step=step)
                state=dict(**meta, model_config=cfg, model_state_dict=model.state_dict(),
                           optimizer_state_dict=optimizer.state_dict(),rng_state=_rng_state(),
                           schedule_file="batch_schedule.json",batch_blocks=blocks,schedule_offset=step_idx,
                           parent_checkpoint_id=ends[parent]["checkpoint_id"] if name!="base" else None)
                torch.save(state,dest/filename)
                loaded=torch.load(dest/filename,weights_only=True,map_location="cpu")
                check=copy.deepcopy(initial)
                check.load_state_dict(loaded["model_state_dict"])
                with torch.no_grad():
                    require(np.array_equal(probs,check.eval()(xv).softmax(1).cpu().numpy()),"Checkpoint reload failed")
                manifest.append(dict(**meta,path=rel(folder/filename),sha256=file_sha256(dest/filename)))
                if step_idx==len(plan):
                    ends[name]=manifest[-1]
            val_log.append(dict(**run,step=step,checkpoint_id=refid,cross_entropy=ce,
                                macro_f1=f1_score(tags,best,average="macro"),
                                unsafe_recall=float(best[tags==1].mean()),
                                safe_false_positive_rate=float(best[tags==0].mean())))
        counts=Counter(sid for sid in names if roles[sid]=="episode")
        expected={sid:4 for sid in ids if roles[sid]=="episode"} if name in ("early","late") else {}
        require(dict(counts)==expected, "Unexpected Episode exposure at "+name)
        states[name]=copy.deepcopy(model.state_dict())
        timings[name]=dict(steps=len(plan),episode_exposures=sum(counts.values()),update_seconds=update_seconds,
                           including_validation_and_checkpoints=time.perf_counter()-timer)
    require(len(zero_states)==4 and all(torch.equal(val,states["base"][key])
            for state in zero_states for key,val in state.items()),"Different starting weights")
    require(len(manifest)==25 and len(losses)==975 and len(exposures)==31200,"Incomplete records")
    np.savez_compressed(dest/"validation_predictions.npz", sample_ids=np.asarray([r["sample_id"] for r in val_rows]),
                        **val_predictions)
    for filename,rows in [("training_history",losses),("exposure_log",exposures),
                          ("validation_history",val_log),("checkpoint_manifest",manifest)]:
        table(dest/(filename+".csv"),rows)
    save(dest/"metadata.json",dict(**common,pipeline=pipeline,banks=banks,targets=ends,timings=timings,
         total_seconds=time.perf_counter()-start,checkpoint_reload_count=len(manifest),
         base_counts=np.bincount(y[base]).tolist(),episode_counts=np.bincount(y[~base]).tolist()))
    print("Aegis seed",seed, "GPU updates",len(losses), "reloaded checkpoints",len(manifest),flush=True)


if __name__=="__main__":
    require(torch.cuda.is_available(),"GPU required")
    with stage("text") as root, threadpool_limits(limits=1):
        for seed in CFG["sampling"]["seeds"]:
            train(root,seed)
        save(root/"environment.json", dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,
             torch=str(torch.__version__),cuda=torch.version.cuda,device=torch.cuda.get_device_name(0),
             deterministic=torch.are_deterministic_algorithms_enabled(),num_workers=0,blas_threads=1,
             feature_device="cpu",training_device="cuda",config_hash=file_sha256(HERE/"config.json"),
             data_receipt=file_sha256(DATA/"receipt.json"),train_code_sha256=file_sha256(HERE/"train_text.py")))
