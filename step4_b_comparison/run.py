"""Run the B1-controlled STEP4 CNN comparisons. Run with the project's CUDA Python."""
import csv
import json
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
SRC = HERE / "source"
OUT = HERE / "results"
OLD = WORK / "step4_results"
sys.path.insert(0, str(SRC))

from contracts.step2 import file_sha256
from ml.step2 import train
from ml.step4_models import BASE_CANDIDATES
from scripts.reproduce import (ConditionRun, EXPECTED_PROFILES, execute_condition, implementation_hash,
                               read_json, update_json, validate_inputs)
from scripts.run_step4 import PILOT, config_for, freeze, gpu_report, verify_recorded_job
from threadpoolctl import threadpool_limits


def event(message):
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(stamp, message, file=sys.__stdout__, flush=True)
    with (OUT / "events.log").open("a", encoding="utf-8") as stream:
        print(stamp, message, file=stream)


def existing_base(profile, variant):
    root = OLD / "base" / variant
    job = read_json(root / "indexes" / f"{profile}.json")["jobs"]["train_base"]
    verify_recorded_job(root / job["path"], job)
    return root / job["path"]


def candidate_base(profile, candidate, source, runtime, raw, protocol):
    config = config_for(profile, "B2", runtime, base_candidate=candidate, protocol_sha256=protocol)
    run = ConditionRun(OUT / "base" / candidate, profile, config, source)
    folder, _ = run.job("train_base", {**run.config, "operation": "train_base"},
                        {"preparation_dir": source["preparation_dir"], "raw_dir": raw}, train)
    checkpoint = folder / "checkpoints/base.pt"
    bank = folder / "memory_bank/full_bank.json"
    memory = read_json(bank)
    return {**source, "training_dir": str(folder), "base_checkpoint": str(checkpoint), "bank": str(bank),
            "base_model_id": memory["model_id"], "feature_pipeline_id": memory["feature_pipeline_id"],
            "checkpoint_sha256": file_sha256(checkpoint)}


def validation_row(folder):
    with (folder / "training_history.csv").open(encoding="utf-8-sig", newline="") as stream:
        history = list(csv.DictReader(stream))
    selected = read_json(folder / "cost.json").get("selected_epoch", len(history))
    row = history[selected - 1]
    return {"accuracy": float(row["validation_accuracy"]), "loss": float(row["validation_loss"]),
            "selected_epoch": selected, "executed_epochs": len(history),
            "history_sha256": file_sha256(folder / "training_history.csv"),
            "checkpoint_sha256": file_sha256(folder / "checkpoints/base.pt")}


def main():
    OUT.mkdir(exist_ok=True)
    raw = WORK / "raw"
    with (OUT / "execution.log").open("a", encoding="utf-8", buffering=1) as log, redirect_stdout(log), threadpool_limits(limits=1):
        runtime = gpu_report()
        sources = {row["profile"]: row for row in validate_inputs(WORK / "B_Step2", raw, EXPECTED_PROFILES)}
        protocol_path = OUT / "protocol.json"
        freeze(protocol_path, {"profiles": EXPECTED_PROFILES, "selection_profile": PILOT, "run_mode": "research",
             "selection_rule": "Among five candidates, maximize selected-checkpoint Base validation accuracy on the pilot, then minimize validation cross entropy, then use listed candidate order.",
             "baseline": "B1", "candidate_order": ["wide", "lr", "weight_decay", "augmentation", "stopping"],
             "weight_decay": {"weight_decay": 0.0001, "source": "original STEP4 B2"},
             "candidates": BASE_CANDIDATES, "augmentation": {"training_only": True, "reflect_padding": 4,
                  "uniform_random_crop_size": 32, "cifar10_flip_probability": 0.5, "svhn_flip_probability": 0},
             "early_stopping": {"max_epochs": 5, "monitor": "validation_loss", "min_delta": 0,
                  "patience": 1, "restore_best": True},
             "selection_data": ["validation"], "formal_metrics_data": ["forget", "retain", "validation", "public_test"],
             "histories": ["early", "late", "r_early", "r_late"], "methods": ["M0","M1","M2","M3"],
             "fine_tuning": {"optimizer": "Adam", "learning_rate": 0.0001, "updates": 50, "batch_size": 50},
             "runtime": runtime, "cpu_threadpool_limit": 1,
             "source_sha256": implementation_hash(), "runner_sha256": file_sha256(__file__)})
        protocol = file_sha256(protocol_path)
        event("GPU preflight and 8 STEP2 inputs verified. Starting Base validation.")
        stages = {}
        validation = {}
        for profile in EXPECTED_PROFILES:
            stages[profile] = {}
            validation[profile] = {key: validation_row(existing_base(profile, variant))
                                   for key, variant in (("baseline", "B1"), ("weight_decay", "B2"))}
            for candidate in BASE_CANDIDATES:
                item = candidate_base(profile, candidate, sources[profile], runtime, raw, protocol)
                stages[profile][candidate] = item
                validation[profile][candidate] = validation_row(Path(item["training_dir"]))
            event(f"Base validation complete {profile}")
        candidates = read_json(protocol_path)["candidate_order"]
        winner = min(candidates, key=lambda key: (-validation[PILOT][key]["accuracy"], validation[PILOT][key]["loss"],
                                                  candidates.index(key)))
        locked = OUT / "validation_selection.json"
        freeze(locked, {"selection_profile": PILOT, "winner": winner, "validation": validation,
                        "protocol_sha256": protocol})
        event(f"Validation selection frozen: {winner}. Starting formal histories and evaluation.")
        formal_rows = []
        for profile in EXPECTED_PROFILES:
            for candidate in BASE_CANDIDATES:
                start = time.perf_counter()
                root = OUT / "formal" / candidate
                config = config_for(profile, "B2", runtime, base_candidate=candidate,
                                    protocol_sha256=protocol, locked_selection_sha256=file_sha256(locked))
                index = execute_condition(root, profile, config, stages[profile][candidate], raw)
                if index["status"] != "PASS" or not index["research_verified"]:
                    raise RuntimeError(f"Verification failed for {profile}/{candidate}: {index.get('verification_report')}")
                formal_rows.append({"profile": profile, "candidate": candidate, "id": index["comparison_group_id"],
                                    "verification": index["verification_report"]})
                event(f"Formal PASS {len(formal_rows)}/32 {profile} {candidate} ({time.perf_counter()-start:.1f}s)")
        # Verify stored baseline and weight-decay outputs against their original per-job hashes.
        for profile in EXPECTED_PROFILES:
            for variant in ("B1", "B2"):
                root = OLD / "formal" / variant
                index = read_json(root / "indexes" / f"{profile}.json")
                if not index["research_verified"] or index["status"] != "PASS":
                    raise RuntimeError(f"Missing original verified experiment: {variant}/{profile}")
                for job in index["jobs"].values():
                    verify_recorded_job(root / job["path"], job)
        update_json(OUT / "formal_completion.json", {"new": formal_rows, "reused_verified_profiles": 16,
                    "run_mode": "research", "protocol_sha256": protocol, "selection_sha256": file_sha256(locked)})
        event("32 new formal conditions and 16 reused conditions verified.")


if __name__ == "__main__":
    main()
