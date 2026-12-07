"""Apply the locked STEP5 policy and both controls on each of the 16 Originals."""
import time
from contextlib import redirect_stdout

from threadpoolctl import threadpool_limits

from method import exposure_timing, policies, unlearn
from select_policy import (
    OUT, PARENT, PROFILES, HISTORIES, SELECTION, PROTOCOL, Parent, begin_group, event, file_sha256,
    freeze, gpu_report, hist, inputs_for, protocol, rank_candidates, read_json, recorded, require, same_weights,
)
from evaluation.step3_metrics import evaluate
from ml import predict
from ml.step3_prediction import cache_context, EVAL_SETS

ARMS = ["M2", "M3", "M4", "no_history", "swapped"]
PRED = "predictions/model_predictions.parquet"


def checked_lock(runtime):
    require(read_json(PROTOCOL) == protocol(runtime), "Protocol, source or compute environment changed")
    lock = read_json(SELECTION)
    require(lock["protocol_sha256"] == file_sha256(PROTOCOL) and lock["cohort"] == "validation"
            and lock["public_test_used"] is False and lock["holdout_used"] is False, "Invalid selection")
    for trial in lock["trials"]:
        require(file_sha256(OUT / trial["raw_path"]) == trial["raw_sha256"], "Invalid Validation file")
    for key, value in rank_candidates(lock["trials"]).items():
        require(lock[key] == value, "Selection could not be reproduced")
    return lock


def fit_all(group, parent, h, arms, lock):
    common = inputs_for(parent, h)
    results = {}
    for arm in arms:
        method = arm if arm in ("M2", "M3") else "M4"
        cfg = {**group.config, "method": method, "arm": arm, "history": h, "operation": "unlearn"}
        inputs = dict(common)
        if method == "M4":
            cfg["method_params"] = {"rates": policies(lock)[arm]}
            inputs["selection"] = SELECTION
        if method == "M3":
            step = 0 if h == "early" else 160
            inputs["rollback_checkpoint"] = recorded(PARENT, parent.index, "train_" + h,
                                                     f"checkpoints/{h}_step{step:03d}.pt")
        folder, result = group.job(f"fit_{h}_{arm}", cfg, inputs, unlearn)
        path = folder / result["metadata"]["checkpoint"]
        if method in ("M2", "M3"):
            target = parent.default[h] if method == "M2" else parent.endpoints["r_" + h]
            require(same_weights(hist._read_checkpoint(path), hist._read_checkpoint(target)),
                    "Baseline replay/Reference equivalence failed: " + method)
        results[arm] = path
    return results


def measure(group, parent, h, arm, checkpoint, context, before, reference):
    method = arm if arm in ("M2", "M3") else "M4"
    cfg = {**group.config, "history": h, "arm": arm, "method": method, "eval_sets": list(EVAL_SETS)}
    pred, _ = group.job(f"predict_{h}_{arm}", {**cfg, "operation": "predict"},
                        {**parent.common, "bank": parent.retain, "checkpoint": checkpoint, "context": context},
                        predict)
    ev, _ = group.job(f"evaluate_{h}_{arm}", {**cfg, "operation": "evaluate", "reference_policy": "paired_original"},
                      {"preparation_dir": parent.prepared, "before_predictions": before,
                       "reference_predictions": reference, "predictions": pred / PRED}, evaluate)
    report = read_json(ev / "metrics/evaluation_report.json")
    require(report["holdout_accessed"] is False and report["prediction_rows"] == 14000
            and report["context"]["method"] == method and report["context"]["history"] == h
            and report["reference_policy"] == "paired_original"
            and report["context"]["memory_bank_id"] == report["reference"]["memory_bank_id"]
            and set(report["eval_sets"]) == set(EVAL_SETS), "Evaluation group mismatch")
    return report["mia"]["selection_sha256"]


def compare(profile, runtime, lock):
    parent = Parent(profile)
    group = begin_group(parent, runtime, "formal", selection_sha256=file_sha256(SELECTION),
                        step5_runner_sha256=file_sha256(__file__))
    ctx = cache_context(parent.prepared, parent.common["raw_dir"], parent.common["base_checkpoint"],
                        parent.retain, "cuda")
    for h in HISTORIES:
        tic = time.perf_counter()
        schedule = hist._read_checkpoint(parent.endpoints[h])["executed_plan"]
        timing = exposure_timing(schedule, set(ctx["loader"].eval_sets["forget"]))
        require((timing["first"], timing["last"]) == ((1, 40) if h == "early" else (161, 200)), "Incorrect timing")
        shift = (PROFILES.index(profile) * 2 + HISTORIES.index(h)) % len(ARMS)
        order = ARMS[shift:] + ARMS[:shift]
        checkpoints = fit_all(group, parent, h, order, lock)
        before = recorded(PARENT, parent.index, f"predict_{h}_step200", PRED)
        ref = recorded(PARENT, parent.index, f"predict_r_{h}_step200", PRED)
        mia = set()
        for arm, cp in checkpoints.items():
            mia.add(measure(group, parent, h, arm, cp, ctx, before, ref))
        require(len(mia) == 1, "Inconsistent member/nonmember samples")
        event(f"Formal PASS {profile} {h} | {len(order)} arms | {time.perf_counter()-tic:.2f}s")
    group.index.update(status="PASS", research_verified=True)
    group.save()
    return {"profile": profile, "group": group.index["comparison_group_id"],
            "index_sha256": file_sha256(group.path)}


def main():
    with (OUT / "execution.log").open("a", encoding="utf8", buffering=1) as log, redirect_stdout(log), threadpool_limits(1):
        runtime = gpu_report()
        lock = checked_lock(runtime)
        start = time.perf_counter()
        event("Formal start | locked selection SHA256 " + file_sha256(SELECTION))
        groups = [compare(profile, runtime, lock) for profile in PROFILES]
        freeze(OUT / "completion.json", {"status": "PASS", "protocol_sha256": file_sha256(PROTOCOL),
                                        "selection_sha256": file_sha256(SELECTION), "groups": groups})
        event(f"Formal complete | 80 runs and evaluations | {time.perf_counter()-start:.2f}s")


if __name__ == "__main__":
    main()
