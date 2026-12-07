"""Fit the six predeclared rates per seed-21 history and lock the policy on Validation."""
import itertools
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime, timezone
from statistics import fmean

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from method import DESIGN, HERE, WORK, exposure_timing, hist, require, unlearn
from run import B, Parent, PARENT, recorded, job_dir
from scripts.reproduce import ConditionRun, EXPECTED_PROFILES, implementation_hash, read_json
from scripts.run_step4 import config_for, freeze, gpu_report, linked
from contracts.step2 import file_sha256
from evaluation.step2_metrics import LOSS_EPSILON

OUT = HERE / "results"
PROTOCOL = OUT / "protocol.json"
SELECTION = OUT / "validation_selection.json"
PROFILES = list(EXPECTED_PROFILES)
HISTORIES = ("early", "late")


def event(text):
    entry = datetime.now(timezone.utc).isoformat(timespec="milliseconds") + " " + text
    with (OUT / "events.log").open("a", encoding="utf8") as f:
        print(entry, file=f)
    print(entry, file=sys.__stdout__, flush=True)


def protocol(runtime):
    pairs = B / "results/pairs"
    prior = read_json(pairs / "validation_selection.json")
    require(prior["winner"] == "wide_decay" and prior["protocol_sha256"] == file_sha256(pairs / "protocol.json"),
            "Selected CNN changed")
    paths = [HERE / "method.py", HERE / "design.json", HERE / "select_policy.py",
             WORK / "step4_c_comparison/run.py", WORK / "step4_c_comparison/ft.py",
             pairs / "validation_selection.json", WORK / "step4_c_comparison/results/validation_selection.json",
             WORK / "output/reference/Project 6.pdf", WORK / "output/reference/팀_공통_개발_규격_v1.1.pdf"]
    return {"schema_version": "1.1", "run_mode": "research", "design": DESIGN, "runtime": runtime,
            "profiles": PROFILES, "previous_code": implementation_hash(),
            "sha256": {p.relative_to(WORK).as_posix(): file_sha256(p) for p in paths}}


def begin_group(parent, runtime, stage, **fields):
    cfg = linked(config_for(parent.profile, "B2", runtime, base_candidate="wide_decay",
                            protocol_sha256=file_sha256(PROTOCOL), step5_stage=stage, **fields), parent.source)
    return ConditionRun(OUT / stage, parent.profile, cfg, parent.source)


def inputs_for(parent, h):
    return {**parent.common, "bank": parent.full, "retain_bank": parent.retain, "checkpoint": parent.endpoints[h]}


def same_weights(a, b):
    u, v = a["model_state_dict"], b["model_state_dict"]
    return u.keys() == v.keys() and all(torch.equal(u[k], v[k]) for k in u)


@torch.inference_mode()
def infer(cp, inputs):
    model = hist.build_model(cp["model_config"]).cuda()
    model.load_state_dict(cp["model_state_dict"])
    model.eval()
    return torch.cat([model(x.cuda()).softmax(1).cpu() for x in inputs.split(256)]).numpy()


def statistics(p, q, y):
    p, q = p.astype("float64"), q.astype("float64")
    require(p.shape == q.shape == (2000, 10) and np.isfinite(p).all() and np.isfinite(q).all(),
            "Bad Validation predictions")
    return {"correct": int((p.argmax(axis=1) == y).sum()),
            "gap": float((0.5 * np.abs(p - q).sum(axis=1)).mean()),
            "loss": float(-np.log(np.maximum(p[np.arange(len(y)), y], LOSS_EPSILON)).mean())}


def trials(parent, runtime):
    group = begin_group(parent, runtime, "validation")
    loader, schedule, _, _ = hist._context(group.config, parent.common)
    batch = loader.load(loader.eval_sets["validation"])
    y = batch["labels"].numpy()
    rows = []
    for h in HISTORIES:
        src, ref = [hist._read_checkpoint(parent.endpoints[name]) for name in (h, "r_" + h)]
        require(ref["executed_plan"] == schedule["plans"]["r_" + h] and
                ref["base_checkpoint_sha256"] == src["base_checkpoint_sha256"], "Invalid Reference")
        timing = exposure_timing(src["executed_plan"], set(loader.eval_sets["forget"]))
        q = infer(ref, batch["inputs"])
        probs, evaluations = [], []
        for i, rate in enumerate(DESIGN["rates"]):
            cfg = {**group.config, "method": "M4", "operation": "unlearn", "history": h, "arm": "trial",
                   "method_params": {"rates": {"constant": rate}}}
            folder, _ = group.job(f"{h}_{i}", cfg, inputs_for(parent, h), unlearn)
            cp = hist._read_checkpoint(folder / "checkpoints/final.pt")
            if rate == DESIGN["baseline_rate"]:
                require(same_weights(cp, hist._read_checkpoint(parent.default[h])), "Default M2 parity failure")
            p = infer(cp, batch["inputs"])
            probs.append(p)
            evaluations.append({"index": i, "rate": rate, "experiment_id": cp["experiment_id"],
                                **statistics(p, q, y)})
        name = f"{parent.profile}_{h}.npz"
        path = group.root / name
        data = dict(ids=batch["sample_ids"], labels=y, reference=q, model=np.stack(probs), rates=DESIGN["rates"])
        if path.exists():
            with np.load(path) as saved:
                require(all(np.array_equal(saved[k], data[k]) for k in data), "Validation replay mismatch")
        else:
            np.savez_compressed(path, **data)
        rows.append({"profile": parent.profile, "dataset": group.config["dataset_id"], "history": h,
                     "timing": timing, "reference_sha256": file_sha256(parent.endpoints["r_" + h]),
                     "original_sha256": file_sha256(parent.endpoints[h]), "raw_path": "validation/" + name,
                     "raw_sha256": file_sha256(path), "metrics": evaluations})
        event(f"Validation {parent.profile} {h}: 6 rates, baseline tensors identical")
    group.index.update(status="PASS", research_verified=True)
    group.save()
    return rows


def rank_candidates(rows):
    rates = DESIGN["rates"]
    baseline = rates.index(DESIGN["baseline_rate"])
    datasets = sorted({row["dataset"] for row in rows})
    expected = {(p, h) for p in PROFILES if f"_seed{DESIGN['selection_seed']}_" in p for h in HISTORIES}
    require(len(rows) == 8 and {(r["profile"], r["history"]) for r in rows} == expected, "Wrong selection scope")
    result = []
    for i, j in itertools.product(range(len(rates)), repeat=2):
        pair = {"older": i, "recent": j}
        scores = [r["metrics"][pair[r["timing"]["bin"]]] for r in rows]
        deltas = {ds: sum(score["correct"] - r["metrics"][baseline]["correct"]
                         for r, score in zip(rows, scores) if r["dataset"] == ds) / 8000 for ds in datasets}
        result.append({"rates": {"older": rates[i], "recent": rates[j]},
                       "arm": "adaptive" if i != j else "no_history",
                       "accuracy_delta": deltas, "max_shortfall": max(0, -min(deltas.values())),
                       "accuracy": sum(s["correct"] for s in scores) / 16000,
                       "gap": fmean(s["gap"] for s in scores), "loss": fmean(s["loss"] for s in scores)})
    result.sort(key=lambda s: (s["max_shortfall"], s["gap"], -s["accuracy"], s["loss"],
                                s["rates"]["older"], s["rates"]["recent"]))
    return {"adaptive": next(s for s in result if s["arm"] == "adaptive"),
            "no_history": next(s for s in result if s["arm"] == "no_history"),
            "overall_preference": result[0]["arm"], "ranked": result}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "execution.log").open("a", encoding="utf8", buffering=1) as log, redirect_stdout(log), threadpool_limits(1):
        runtime = gpu_report()
        freeze(PROTOCOL, protocol(runtime))
        event("Validation start. Protocol SHA256 " + file_sha256(PROTOCOL))
        start = time.perf_counter()
        rows = []
        for profile in PROFILES:
            if f"_seed{DESIGN['selection_seed']}_" in profile:
                rows.extend(trials(Parent(profile), runtime))
        summary = rank_candidates(rows)
        freeze(SELECTION, {"protocol_sha256": file_sha256(PROTOCOL), "cohort": "validation",
                           "public_test_used": False, "holdout_used": False, "trials": rows, **summary})
        event(f"Policy locked {file_sha256(SELECTION)} after {time.perf_counter() - start:.2f}s")
        event(f"M4 {summary['adaptive']} and no_history {summary['no_history']}")


if __name__ == "__main__":
    main()
