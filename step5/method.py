"""History-aware M4 on the frozen STEP4 CNN. Uses the team's worker signature."""
import sys
import time
from collections import Counter
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK / "step4_c_comparison"))
from ft import batches_for, DEFAULT
from contracts.step2 import ProjectError, file_sha256, sha256_json, validate_config, write_json
from ml import history_training as hist
from ml.step3 import unlearn as baseline_unlearn, _deletion_snapshot
from scripts.reproduce import read_json, update_json

DESIGN = read_json(HERE / "design.json")


def require(ok, message):
    if not ok:
        raise ProjectError("CONFLICT", message)


def exposure_timing(plan, episode_ids):
    """Use only the sample IDs and update numbers of actually executed batches."""
    counts = Counter()
    seen = []
    require(len(plan) == 200 and len(episode_ids) == 500, "Unexpected history length or request")
    for step, row in enumerate(plan, 1):
        require(row["step"] == step, "Missing or unordered history step")
        hits = [sid for sid in row["sample_ids"] if sid in episode_ids]
        if hits:
            counts.update(hits)
            seen.append(step)
    require(set(counts) == episode_ids and set(counts.values()) == {4}, "Invalid Episode counts")
    last = seen[-1]
    return {"first": seen[0], "last": last, "age": len(plan) - last,
            "bin": "older" if last <= len(plan) * DESIGN["midpoint_fraction"] else "recent"}


def choose_rate(rates, plan, episode_ids):
    if set(rates) == {"constant"}:
        return rates["constant"], None
    require(set(rates) == {"older", "recent"}, "M4 requires both exposure bins")
    timing = exposure_timing(plan, episode_ids)
    return rates[timing["bin"]], timing


def policies(lock):
    adaptive = lock["adaptive"]["rates"]
    return {"M4": adaptive, "no_history": {"constant": lock["no_history"]["rates"]["older"]},
            "swapped": {"older": adaptive["recent"], "recent": adaptive["older"]}}


def unlearn(config, inputs, output_dir, on_progress=None):
    if config.get("method") != "M4":
        return baseline_unlearn(config, inputs, output_dir, on_progress)
    started = time.perf_counter()
    cfg = validate_config(config)
    arm, rates = cfg["arm"], cfg["method_params"]["rates"]
    require(all(rate in DESIGN["rates"] for rate in rates.values()), "Undeclared learning rate")
    if cfg["step5_stage"] == "validation":
        require(cfg["seed"] == DESIGN["selection_seed"] and arm == "trial" and set(rates) == {"constant"},
                "Validation requires a predeclared, single-rate trial")
    else:
        lock = read_json(inputs["selection"])
        require(file_sha256(inputs["selection"]) == cfg["selection_sha256"]
                and lock["protocol_sha256"] == cfg["protocol_sha256"]
                and rates == policies(lock)[arm], "Frozen policy mismatch")
    loader, schedule, base, device = hist._context(cfg, inputs)
    source = hist._read_checkpoint(inputs["checkpoint"])
    h = cfg["history"]
    require(source["phase"] == "original" and source["condition"] == h and source["step"] == 200
            and source["base_checkpoint_sha256"] == file_sha256(inputs["base_checkpoint"])
            and source["feature_pipeline_id"] == base["feature_pipeline_id"]
            and source["base_model_id"] == base["model_id"]
            and source["config"]["base_candidate"] == "wide_decay"
            and source["batch_schedule"] == schedule
            and source["executed_plan"] == schedule["plans"][h], "Incompatible Original")
    cfg = {**cfg, "model_id": cfg.get("model_id") or hist._identity("model"),
           "experiment_id": cfg.get("experiment_id") or hist._identity("exp"), "device": str(device)}
    out = hist._output(output_dir, ["checkpoints/final.pt", "method_config.json"])
    require(all(p.name == "config.json" for p in out.iterdir()), "Choose a new job directory")
    hist._write_config(out, cfg)
    bank, memory_seconds = _deletion_snapshot(cfg, inputs, out)
    store = hist.ImageStore(loader)
    t0 = time.perf_counter()
    rate, timing = choose_rate(rates, source["executed_plan"], store.episode_ids)
    policy_seconds = time.perf_counter() - t0
    batches = batches_for(DEFAULT, schedule, store, cfg["seed"])
    plan = [{"step": 201 + i, "batch_set": "retain", "sample_ids": ids} for i, ids in enumerate(batches)]
    hist._seed(cfg["seed"])
    model = hist.build_model(base["model_config"]).to(device)
    model.load_state_dict(source["model_state_dict"])
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    exposure, history = [], []
    hist._synchronize(device)
    t0 = time.perf_counter()
    hist._execute(model, optimizer, plan, store, device, h, exposure, history, on_progress, 250, cfg)
    hist._synchronize(device)
    ft_seconds = time.perf_counter() - t0
    require(len(history) == 50 and len(exposure) == 2500 and all(r["role"] == "base" for r in exposure),
            "M4 budget or deletion violation")
    params = dict(hist.FT_CONFIG, learning_rate=rate, steps=50, reset_optimizer=True)
    policy = dict(arm=arm, rates=rates, timing=timing, midpoint_fraction=DESIGN["midpoint_fraction"],
                  protocol_sha256=cfg["protocol_sha256"], selection_sha256=cfg.get("selection_sha256"))
    write_json(out / "method_config.json", {
        "schema_version": "1.1", "run_mode": cfg["run_mode"], "method": "M4", "history": h,
        "params": params, "policy": policy, "source_checkpoint_id": source["checkpoint_id"],
        "source_checkpoint_sha256": file_sha256(inputs["checkpoint"]),
        "base_checkpoint_sha256": source["base_checkpoint_sha256"], "schedule_hash": schedule["schedule_hash"],
        "ft_batches_sha256": sha256_json(batches), "memory_bank_id": bank["bank_id"],
        "implementation_sha256": file_sha256(__file__), "holdout_accessed": False})
    config_hash = hist._protocol_hash(cfg, schedule, inputs, dict(params, policy=policy))
    cp = hist._checkpoint(model, optimizer, cfg, base, schedule, h, "fine_tuning", 250, cfg["model_id"],
                          hist._identity("ckpt"), config_hash, params, source["executed_plan"] + plan)
    cp.update(parent_checkpoint_id=source["checkpoint_id"], method="M4", policy=policy, restored_step=200,
              base_checkpoint_sha256=source["base_checkpoint_sha256"])
    path = out / "checkpoints/final.pt"
    t0 = time.perf_counter()
    hist._save(path, cp)
    manifest = hist._manifest_row(cp, path, out)
    io_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    reload = hist._reload_evidence(model, path, loader, cp, device)
    hist._synchronize(device)
    meta = {k: cp[k] for k in ("checkpoint_id", "model_id", "condition", "phase", "step", "base_model_id",
                                "feature_pipeline_id", "experiment_id", "schedule_id", "method")}
    meta.update(checkpoint="checkpoints/final.pt", bank="memory_bank/retain_bank.json", memory_bank_id=bank["bank_id"])
    cost = {**hist.STANDARD_COST, "unlearn_seconds": memory_seconds + policy_seconds + ft_seconds,
            "gradient_updates": len(history), "memory_seconds": memory_seconds, "ft_seconds": ft_seconds,
            "policy_seconds": policy_seconds, "checkpoint_bytes": path.stat().st_size,
            "checkpoint_io_seconds": io_seconds, "evaluation_seconds": time.perf_counter() - t0}
    result = hist._finish(out, cfg, [manifest], [reload], exposure, history, cost, meta, started, inputs)
    result["artifacts"].extend([{"kind": "method_config", "path": "method_config.json"},
                                {"kind": "memory_bank", "path": meta["bank"]}])
    update_json(out / "run_result.json", result)
    return result
