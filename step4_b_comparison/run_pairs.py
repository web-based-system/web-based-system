"""Run the two preregistered B2 pairs against the original single-factor experiments."""
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

from run import (
    BASE_CANDIDATES, EXPECTED_PROFILES, OUT, PILOT, WORK, candidate_base, config_for,
    execute_condition, file_sha256, freeze, gpu_report, implementation_hash, read_json,
    threadpool_limits, validate_inputs, validation_row,
)


PAIR_RESULTS = OUT / "pairs"
PAIRS = {
    "wide_decay": {
        "name": "채널 확대 + 가중치 감쇠",
        "parents": ["wide", "weight_decay"],
        "changes": {"architecture": "WideBaseCNN", "weight_decay": 0.0001},
        "settings": "채널 32→64를 64→128로 확대, Adam weight decay 0→0.0001",
        "reason": "대표 조건에서 채널 확대의 Train−Val 차이는 21.12%p, 가중치 감쇠 단독은 16.47%p였다. 더 넓은 CNN에 감쇠를 적용해 일반화 변화를 확인한다.",
    },
    "wide_aug": {
        "name": "채널 확대 + 데이터 증강",
        "parents": ["wide", "augmentation"],
        "changes": {"architecture": "WideBaseCNN", "augmentation": "reflect_crop4_dataset_flip"},
        "settings": "채널 32→64를 64→128로 확대, 패딩 4px 후 자르기, CIFAR-10만 50% 좌우 반전",
        "reason": "대표 조건에서 증강 단독의 Val Loss는 1.179, B1은 1.208이었다. 채널 확대에 같은 학습 전용 증강을 적용해 일반화 변화를 확인한다.",
    },
}


def report(message):
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    line = f"{stamp} {message}"
    print(line, file=sys.__stdout__, flush=True)
    with (PAIR_RESULTS / "events.log").open("a", encoding="utf-8") as stream:
        print(line, file=stream)


def best(validation, candidates):
    return min(candidates, key=lambda k: (-validation[k]["accuracy"], validation[k]["loss"], candidates.index(k)))


def main():
    PAIR_RESULTS.mkdir(exist_ok=True)
    original_protocol = OUT / "protocol.json"
    original_selection = OUT / "validation_selection.json"
    previous = read_json(original_protocol)
    singles = read_json(original_selection)
    if file_sha256(original_protocol) != singles["protocol_sha256"] or implementation_hash() != previous["source_sha256"]:
        raise ValueError("Original training protocol or implementation changed.")
    order = previous["candidate_order"] + list(PAIRS)
    # Registration lasts for this process. The original runner retains its single-factor catalog.
    BASE_CANDIDATES.update({key: pair["changes"] for key, pair in PAIRS.items()})
    raw = WORK / "raw"
    with (PAIR_RESULTS / "execution.log").open("a", encoding="utf-8", buffering=1) as log, redirect_stdout(log), threadpool_limits(limits=1):
        runtime = gpu_report()
        if runtime != previous["runtime"]:
            raise ValueError("The GPU environment differs from the recorded controls.")
        spec_path = PAIR_RESULTS / "protocol.json"
        freeze(spec_path, {
            "run_mode": "research", "pairs": PAIRS, "profiles": EXPECTED_PROFILES, "selection_profile": PILOT,
            "original_protocol_sha256": file_sha256(original_protocol),
            "single_validation_sha256": file_sha256(original_selection),
            "source_sha256": implementation_hash(), "runner_sha256": file_sha256(__file__),
            "original_runner_sha256": file_sha256(Path(__file__).with_name("run.py")),
            "selection_inputs": ["base_validation_accuracy", "base_validation_cross_entropy"],
            "hypothesis_inputs": ["single_factor_pilot_validation", "single_factor_pilot_train_validation_gap"],
            "selection_rule": "Highest pilot Base validation accuracy, then lowest validation cross-entropy, then candidate order; retain the previous single on an exact tie.",
            "candidate_order": order, "reuse_controls": ["baseline", *previous["candidate_order"]],
            "fine_tuning": previous["fine_tuning"], "histories": previous["histories"], "methods": previous["methods"],
            "augmentation": previous["augmentation"], "runtime": runtime, "cpu_threadpool_limit": 1,
        })
        protocol_sha = file_sha256(spec_path)
        report("Frozen two pair recipes. Verifying eight STEP2 inputs and starting Base training.")
        sources = {s["profile"]: s for s in validate_inputs(WORK / "B_Step2", raw, EXPECTED_PROFILES)}
        stages = {}
        validation = {}
        for profile in EXPECTED_PROFILES:
            stages[profile] = {}
            validation[profile] = dict(singles["validation"][profile])
            for key in PAIRS:
                stage = candidate_base(profile, key, sources[profile], runtime, raw, protocol_sha)
                stages[profile][key] = stage
                validation[profile][key] = validation_row(Path(stage["training_dir"]))
            report(f"Base validation complete {profile}")
        pair_winner = best(validation[PILOT], list(PAIRS))
        winner = best(validation[PILOT], order)
        locked_path = PAIR_RESULTS / "validation_selection.json"
        freeze(locked_path, {"selection_profile": PILOT, "single_winner": singles["winner"],
                             "pair_winner": pair_winner, "winner": winner, "validation": validation,
                             "protocol_sha256": protocol_sha})
        locked_sha = file_sha256(locked_path)
        report(f"Validation selection frozen. Pair winner {pair_winner}, overall winner {winner}. Starting histories.")
        completed = []
        for profile in EXPECTED_PROFILES:
            for key in PAIRS:
                started = time.perf_counter()
                config = config_for(profile, "B2", runtime, base_candidate=key, protocol_sha256=protocol_sha,
                                    locked_selection_sha256=locked_sha)
                index = execute_condition(OUT / "formal" / key, profile, config, stages[profile][key], raw)
                if index["status"] != "PASS" or not index["research_verified"]:
                    raise ValueError(f"Formal verification failed: {profile}/{key}")
                completed.append({"profile": profile, "candidate": key, "id": index["comparison_group_id"],
                                  "verification": index["verification_report"]})
                report(f"Formal PASS {len(completed)}/{len(PAIRS)*len(EXPECTED_PROFILES)} {profile} {key} ({time.perf_counter()-started:.1f}s)")
        freeze(PAIR_RESULTS / "formal_completion.json", {"new": completed, "run_mode": "research",
                                                         "protocol_sha256": protocol_sha, "selection_sha256": locked_sha})
        report("All pair conditions research-verified.")


if __name__ == "__main__":
    main()
