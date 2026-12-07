"""Base-model comparisons with a fixed Adam weight decay and default M2."""
import sys
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

import run
from run_pairs import best


CAMPAIGN = run.OUT / "decay_pairs"
CONTROL = "weight_decay"
EXISTING = "wide_decay"
NEW_PAIRS = {
    "decay_lr": {
        "name": "가중치 감쇠 + 학습률 조정",
        "changes": {"weight_decay": 0.0001, **run.BASE_CANDIDATES["lr"]},
        "settings": "가중치 감쇠 0.0001, Base Adam 학습률 0.001 → 0.0005",
        "reason": "가중치 감쇠를 고정하고 Base 학습률을 절반으로 줄일 때의 효과를 비교한다.",
    },
    "decay_aug": {
        "name": "가중치 감쇠 + 데이터 증강",
        "changes": {"weight_decay": 0.0001, **run.BASE_CANDIDATES["augmentation"]},
        "settings": "가중치 감쇠 0.0001, 반사 패딩 4px·무작위 자르기, CIFAR-10만 좌우 반전 50%",
        "reason": "가중치 감쇠를 고정하고 기존 학습 전용 이미지 증강을 추가할 때의 효과를 비교한다.",
    },
    "decay_stop": {
        "name": "가중치 감쇠 + 학습 중단",
        "changes": {"weight_decay": 0.0001, **run.BASE_CANDIDATES["stopping"]},
        "settings": "가중치 감쇠 0.0001, 최대 5에포크, 검증 손실 1회 비개선 시 중단·최저 손실 가중치 복원",
        "reason": "가중치 감쇠를 고정하고 검증 손실 기준 중단·복원에 따른 성능과 계산 비용을 비교한다.",
    },
}


def log_event(message):
    line = datetime.now(timezone.utc).isoformat(timespec="seconds") + " " + message
    print(line, file=sys.__stdout__, flush=True)
    with (CAMPAIGN / "events.log").open("a", encoding="utf8") as stream:
        print(line, file=stream)


def main():
    CAMPAIGN.mkdir(parents=True, exist_ok=True)
    prior_root = run.OUT / "pairs"
    prior = run.read_json(prior_root / "protocol.json")
    prior_selection = run.read_json(prior_root / "validation_selection.json")
    prior_completion = run.read_json(prior_root / "formal_completion.json")
    if (prior_completion["protocol_sha256"] != run.file_sha256(prior_root / "protocol.json")
            or prior_completion["selection_sha256"] != run.file_sha256(prior_root / "validation_selection.json")
            or prior["source_sha256"] != run.implementation_hash() or prior_selection["winner"] != EXISTING):
        raise ValueError("Original controls or training implementation have changed")
    run.BASE_CANDIDATES.update({key: recipe["changes"] for key, recipe in NEW_PAIRS.items()})
    raw = run.WORK / "raw"
    with (CAMPAIGN / "execution.log").open("a", encoding="utf8", buffering=1) as output, redirect_stdout(output), run.threadpool_limits(limits=1):
        runtime = run.gpu_report()
        if runtime != prior["runtime"]:
            raise ValueError("The CUDA runtime differs from the original comparison")
        protocol_file = CAMPAIGN / "protocol.json"
        run.freeze(protocol_file, {
            "run_mode": "research", "control": CONTROL, "existing_pair": EXISTING, "new_pairs": NEW_PAIRS,
            "existing_pair_config": prior["pairs"][EXISTING], "selection_profile": run.PILOT,
            "profiles": run.EXPECTED_PROFILES, "runtime": runtime, "cpu_threadpool_limit": 1,
            "fixed_base_weight_decay": 0.0001, "fine_tuning": prior["fine_tuning"],
            "methods": prior["methods"], "histories": prior["histories"], "reference_policies": ["paired_original", "paired_finetuned"],
            "selection_rule": "Rank the four pairs by pilot Base validation accuracy, then loss; ties keep the existing pair first. Supplementary comparison.",
            "formal_primary": "M2, CNN, paired_original; unweighted mean across eight profiles and Early/Late. Reference for deltas is decay alone.",
            "source_sha256": run.implementation_hash(), "runner_sha256": run.file_sha256(__file__),
            "previous_protocol_sha256": prior_completion["protocol_sha256"],
            "previous_selection_sha256": prior_completion["selection_sha256"],
        })
        protocol_hash = run.file_sha256(protocol_file)
        sources = {s["profile"]: s for s in run.validate_inputs(run.WORK / "B_Step2", raw, run.EXPECTED_PROFILES)}
        log_event("Protocol recorded. Starting the three new Base recipes over eight existing profiles.")
        stages, validation = {}, {}
        for profile in run.EXPECTED_PROFILES:
            stages[profile] = {}
            validation[profile] = {key: prior_selection["validation"][profile][key] for key in (CONTROL, EXISTING)}
            for key in NEW_PAIRS:
                stage = run.candidate_base(profile, key, sources[profile], runtime, raw, protocol_hash)
                stages[profile][key] = stage
                validation[profile][key] = run.validation_row(Path(stage["training_dir"]))
            log_event(f"Base complete for {profile}")
        ranking = [EXISTING, *NEW_PAIRS]
        pilot = validation[run.PILOT]
        ranking.sort(key=lambda key: (-pilot[key]["accuracy"], pilot[key]["loss"]))
        receipt = CAMPAIGN / "validation_selection.json"
        run.freeze(receipt, {"selection_profile": run.PILOT, "selection_eval_set": "validation",
                            "public_test_used_for_selection": False, "holdout_used_for_selection": False,
                            "pair_ranking": ranking, "pair_winner": ranking[0], "winner": best(pilot, [CONTROL, EXISTING, *NEW_PAIRS]),
                            "validation": validation, "protocol_sha256": protocol_hash})
        selection_hash = run.file_sha256(receipt)
        log_event("Base validation ranking frozen. Starting Early/Late histories and M0–M3.")
        completed = []
        for profile in run.EXPECTED_PROFILES:
            for key in NEW_PAIRS:
                config = run.config_for(profile, "B2", runtime, base_candidate=key,
                                        protocol_sha256=protocol_hash, locked_selection_sha256=selection_hash)
                root = run.OUT / "formal" / key
                index = run.execute_condition(root, profile, config, stages[profile][key], raw)
                if not index["research_verified"] or index["status"] != "PASS":
                    raise ValueError((profile, key, index.get("verification_report")))
                completed.append({"profile": profile, "candidate": key, "id": index["comparison_group_id"],
                                  "verification": index["verification_report"]})
                log_event(f"Formal PASS {len(completed)}/24 {profile} {key}")
        run.freeze(CAMPAIGN / "formal_completion.json", {"status": "PASS", "run_mode": "research", "new": completed,
                   "protocol_sha256": protocol_hash, "selection_sha256": selection_hash})
        log_event("All 24 new formal conditions passed.")


if __name__ == "__main__":
    main()
