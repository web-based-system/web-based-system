"""Single-factor M2 variants on the frozen wide + weight-decay B2 histories."""
import copy
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
B = WORK / "step4_b_comparison"
sys.path.insert(0, str(B / "source"))
from contracts.step2 import file_sha256, sha256_json, validate_config, write_json
from ml import history_training as hist
from ml.step2 import _evaluate
from ml.step3 import _deletion_snapshot
from ml.step4_models import build_model


DEFAULT = {"learning_rate": 0.0001, "steps": 50, "stopping": "fixed", "layers": "all", "retain": "random"}
CHANGES = {
    "lr": {"learning_rate": 0.0002},
    "steps": {"steps": 100},
    "stop": {"stopping": "val_ce_every10_patience2_restore_best"},
    "layers": {"layers": "classifier_only"},
    "balanced": {"retain": "five_per_class_per_batch"},
}
NAMES = {"default": "B2 기본 M2", "lr": "학습률 변경", "steps": "Step 수 변경",
         "stop": "조기 종료", "layers": "분류층만 학습", "balanced": "Retain 클래스 균형"}
SETTINGS = {"default": "Adam 0.0001 · 50스텝 · 전체 계층 · 무작위 Retain",
            "lr": "학습률 0.0001 → 0.0002", "steps": "50 → 100스텝",
            "stop": "Validation Loss 10스텝 간격 · 인내 2회 · 최저 Loss 복원",
            "layers": "전체 계층 → 최종 분류층", "balanced": "무작위 → 매 배치 클래스별 5장"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def batches_for(settings, schedule, store, seed):
    standard = schedule["batches"]["retain"]
    all_ids = sorted(set(store.ids) - store.episode_ids)
    rng = np.random.default_rng(seed)
    if settings["retain"] == "five_per_class_per_batch":
        bins = [[] for _ in range(10)]
        for sid in all_ids:
            bins[int(store.labels[store.index[sid]])].append(sid)
        by_class = [rng.choice(items, 250, replace=False).reshape(50, 5) for items in bins]
        batches = [rng.permutation(np.concatenate([a[i] for a in by_class])).tolist() for i in range(50)]
        for batch in batches:
            check(Counter(int(store.labels[store.index[s]]) for s in batch) == {i:5 for i in range(10)}, "unbalanced batch")
    elif settings["steps"] == 100:
        used = {s for row in standard for s in row}
        extra = rng.choice(sorted(set(all_ids) - used), 2500, replace=False).reshape(50, 50).tolist()
        batches = standard + extra
    else:
        batches = standard
    flat = [sid for batch in batches for sid in batch]
    check(len(batches) == settings["steps"] and all(len(b)==50 for b in batches), "FT batch shape")
    check(len(set(flat)) == len(flat) and set(flat) <= set(all_ids), "FT data must be unique Retain IDs")
    return batches


def fit(config, inputs, output_dir, on_progress=None):
    started = time.perf_counter()
    config = validate_config(config)
    key = config["ft_candidate"]
    settings = {**DEFAULT, **CHANGES.get(key, {})}
    check(key in NAMES and config["ft_settings"] == settings and config["method"] == "M2", "unregistered FT recipe")
    loader, schedule, base, device = hist._context(config, inputs)
    source = hist._read_checkpoint(inputs["checkpoint"])
    condition = source["condition"]
    is_ref = config.get("model_role") == "reference"
    check(condition == ("r_" if is_ref else "") + config["history"], "source history or role")
    check(source["step"] == 200 and source["phase"] == ("reference" if is_ref else "original")
          and source["base_checkpoint_sha256"] == file_sha256(inputs["base_checkpoint"])
          and source["base_model_id"] == base["model_id"] and source["feature_pipeline_id"] == base["feature_pipeline_id"]
          and source["config"]["base_candidate"] == "wide_decay" and source["batch_schedule"] == schedule
          and source["executed_plan"] == schedule["plans"][condition], "B2 endpoint lineage")
    config = {**config, "model_id": hist._identity("model"), "device": str(device)}
    out = hist._output(output_dir, ["checkpoints/final.pt","method_config.json","ft_trace.json"])
    hist._write_config(out, config)
    bank, memory_seconds = _deletion_snapshot(config, inputs, out)
    store = hist.ImageStore(loader)
    hist._seed(config["seed"])
    model = build_model(base["model_config"]).to(device)
    model.load_state_dict(source["model_state_dict"])
    if settings["layers"] == "classifier_only":
        model.features.requires_grad_(False)
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    setup = time.perf_counter()
    batches = batches_for(settings, schedule, store, config["seed"])
    selection_seconds = time.perf_counter()-setup
    plan = [{"step":201+i, "batch_set":"retain", "sample_ids":ids} for i,ids in enumerate(batches)]
    early = key == "stop"
    matched = config.get("matched_early_stop")
    check(bool(matched) == (early and is_ref), "reference stopping rule")
    limit = matched["executed"] if matched else len(plan)
    validation = loader.load(loader.eval_sets["validation"]) if early and not is_ref else None
    exposure, history, observations = [], [], []
    best_loss, bad_checks, best_step, snapshot, val_seconds = float("inf"), 0, limit, None, 0.0
    hist._synchronize(device)
    t0 = time.perf_counter()
    interval = 10 if early else limit
    for start in range(0,limit,interval):
        end = min(start+interval, limit)
        hist._execute(model,optimizer,plan[start:end],store,device,condition,exposure,history,on_progress,200+limit,config)
        if not early:
            continue
        if is_ref:
            save = end == matched["selected"]
        else:
            tval = time.perf_counter()
            with torch.inference_mode():
                loss, acc = _evaluate(model,validation["inputs"],validation["labels"],device)
            hist._synchronize(device)
            val_seconds += time.perf_counter()-tval
            check(np.isfinite(loss), "nonfinite validation loss")
            observations.append({"step":end, "loss":loss, "accuracy":acc})
            save = loss < best_loss
            bad_checks = 0 if save else bad_checks+1
            if save:
                best_loss = loss
        if save:
            best_step = end
            snapshot = (copy.deepcopy(model.state_dict()),copy.deepcopy(optimizer.state_dict()),hist._rng_state())
        if not is_ref and bad_checks >= 2:
            break
    if early:
        check(snapshot is not None, "missing chosen stopping checkpoint")
        model.load_state_dict(snapshot[0]); optimizer.load_state_dict(snapshot[1]); hist._restore_rng(snapshot[2])
    hist._synchronize(device)
    ft_seconds = time.perf_counter()-t0
    executed = len(history)
    check(len(exposure)==executed*50 and all(r["role"]=="base" for r in exposure), "Retain exposure")
    check(not matched or (executed, best_step)==(matched["executed"],matched["selected"]), "reference effective budget")
    state = model.state_dict()
    changed = [name for name,value in source["model_state_dict"].items() if not torch.equal(value,state[name].detach().cpu())]
    check(changed and set(changed)<=set(trainable),"updated a frozen tensor")
    training_config = {"optimizer":"Adam", "batch_size":50, "reset_optimizer":True, **settings}
    method = {"schema_version":"1.1", "run_mode":config["run_mode"],"source_condition":condition,
              "restored_step":200,"schedule_id":schedule["schedule_id"],
              "method":"M2","model_role":source["phase"],"history":config["history"],"params":training_config,
              "source_checkpoint_id":source["checkpoint_id"],"source_checkpoint_sha256":file_sha256(inputs["checkpoint"]),
              "base_checkpoint_sha256":source["base_checkpoint_sha256"],"schedule_hash":schedule["schedule_hash"],
              "protocol_sha256":config["protocol_sha256"],"planned":len(plan),"executed":executed,"selected":best_step,
              "ft_batches_sha256":sha256_json(batches[:executed]),"effective_batches_sha256":sha256_json(batches[:best_step]),
              "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
              "total_parameters":sum(p.numel() for p in model.parameters()), "trainable_tensors":trainable,"changed_tensors":changed,
              "validation_checks":observations, "stopped_early":executed<len(plan),"validation_seconds":val_seconds,
              "retain_selection_seconds":selection_seconds,"ft_seconds":ft_seconds,"matched_original":matched,
              "holdout_accessed":False}
    write_json(out/"method_config.json",method)
    write_json(out/"ft_trace.json",{"batches":batches[:executed],"validation":observations,
                                   "method":key,"fit_code_sha256":file_sha256(__file__)})
    config_hash = hist._protocol_hash(config,schedule,inputs,training_config)
    cp = hist._checkpoint(model,optimizer,config,base,schedule,condition,"fine_tuning",200+best_step,config["model_id"],
                          hist._identity("ckpt"),config_hash,training_config,source["executed_plan"]+plan[:best_step])
    cp.update(parent_checkpoint_id=source["checkpoint_id"],method="M2",restored_step=200,
              base_checkpoint_sha256=source["base_checkpoint_sha256"],ft_executed_updates=executed)
    path=out/"checkpoints/final.pt"
    timer=time.perf_counter(); hist._save(path,cp)
    manifest=hist._manifest_row(cp,path,out); io_seconds=time.perf_counter()-timer
    timer=time.perf_counter(); reload_check=hist._reload_evidence(model,path,loader,cp,device)
    hist._synchronize(device); reload_seconds=time.perf_counter()-timer
    meta={k:cp[k] for k in ("checkpoint_id","model_id","condition","phase","step","base_model_id","feature_pipeline_id","experiment_id")}
    meta.update(checkpoint="checkpoints/final.pt",method="M2",schedule_id=schedule["schedule_id"],ft_trace="ft_trace.json",
                bank="memory_bank/retain_bank.json",memory_bank_id=bank["bank_id"])
    cost={**hist.STANDARD_COST,"unlearn_seconds":ft_seconds+memory_seconds+selection_seconds,"gradient_updates":executed,
          "checkpoint_bytes":path.stat().st_size,"memory_seconds":memory_seconds,"evaluation_seconds":reload_seconds,
          "ft_seconds":ft_seconds,"selection_seconds":selection_seconds,"checkpoint_io_seconds":io_seconds}
    return hist._finish(out,config,[manifest],[reload_check],exposure,history,cost,meta,started,inputs)
