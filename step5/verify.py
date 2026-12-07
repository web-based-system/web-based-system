"""Verify hashes, exposure, paired results and all scores, then build STEP5 analysis tables."""
import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from check_metrics import KINDS, audit, probabilities, records
from compare import ARMS, PRED, checked_lock
from method import DESIGN, WORK, exposure_timing, policies, choose_rate
from select_policy import (OUT, PARENT, PROFILES, HISTORIES, PROTOCOL, SELECTION, Parent, file_sha256,
                           job_dir, read_json, recorded, require, statistics, hist)
from contracts.step2 import sha256_json
from evaluation.step3_metrics import select_mia_samples
from scripts.reproduce import update_json

FORMAL = OUT / "formal"
C = WORK / "step4_c_comparison/results"
ALL = ["M0", "M1", "M2", "M4", "no_history", "swapped", "M3", "B3_100"]
REPORT = OUT / "report"


def rel(path):
    return path.relative_to(WORK).as_posix()


def csv_out(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def checked_index(root, profile, all_files=False):
    index = read_json(root / "indexes" / (profile + ".json"))
    require(index["status"] == "PASS" and index["research_verified"], "Incomplete " + profile)
    if all_files:
        for job in index["jobs"].values():
            for entry in job["files"]:
                p = root / job["path"] / entry["path"]
                require(p.stat().st_size == entry["bytes"] and file_sha256(p) == entry["sha256"], str(p))
    return index


def check_validation(lock):
    for profile in sorted({trial["profile"] for trial in lock["trials"]}):
        idx = checked_index(OUT / "validation", profile, all_files=True)
        require(len(idx["jobs"]) == 12, "Incorrect number of trials")
        for trial in [t for t in lock["trials"] if t["profile"] == profile]:
            with np.load(OUT / trial["raw_path"]) as f:
                require(len(set(f["ids"])) == 2000 and list(f["rates"]) == DESIGN["rates"], "Validation cohort")
                for m in trial["metrics"]:
                    values = statistics(f["model"][m["index"]], f["reference"], f["labels"])
                    require(all(v == m[k] for k, v in values.items()), "Validation score mismatch")


def trace(path, plan, episode_ids):
    actual = records(path)
    expected = [(r["step"], j, sid) for r in plan for j, sid in enumerate(r["sample_ids"])]
    observed = [(int(r["step"]), int(r["position"]), r["sample_id"]) for r in actual]
    require(expected == observed, "Actual sample order does not match checkpoint/schedule")
    require(all((r["role"] == "episode") == (r["sample_id"] in episode_ids) for r in actual),
            "Invalid exposure role")


def files(arm, parent, index, h):
    """Resolve sources for current jobs and historical baselines without relabeling their IDs."""
    if arm in ARMS:
        return tuple(job_dir(FORMAL, index, f"{prefix}_{h}_{arm}") for prefix in ("fit", "predict", "evaluate"))
    if arm == "B3_100":
        models, formal = C / "models/steps", C / "formal/steps"
        fit, scores = [checked_index(root, parent.profile) for root in (models, formal)]
        fit_dir = recorded(models, fit, "original_" + h, "checkpoints/final.pt").parents[1]
        pred_dir = recorded(formal, scores, "predict_" + h, PRED).parents[1]
        ev_dir = recorded(formal, scores, "evaluate_" + h + "_paired_original", "metrics/metrics.csv").parents[1]
        return fit_dir, pred_dir, ev_dir
    tag = "step200" if arm == "M0" else "M1"
    fit_dir = job_dir(PARENT, parent.index, "train_" + h if arm == "M0" else f"unlearn_{h}_M1")
    pred_dir = recorded(PARENT, parent.index, f"predict_{h}_{tag}", PRED).parents[1]
    ev_dir = recorded(PARENT, parent.index, f"evaluate_{h}_{tag}", "metrics/metrics.csv").parents[1]
    return fit_dir, pred_dir, ev_dir


def check_fit(folder, arm, h, schedule, original_sha, episode_ids, lock):
    recipe = read_json(folder / "method_config.json")
    cp = hist._read_checkpoint(folder / "checkpoints/final.pt")
    require(recipe["source_checkpoint_sha256"] == original_sha
            and recipe["schedule_hash"] == schedule["schedule_hash"], "Original or batch schedule differs")
    require(read_json(folder / "checkpoints/reload_checks.json")["checks"][0]["status"] == "PASS", "Reload")
    if arm == "M3":
        require(cp["executed_plan"] == schedule["plans"]["r_" + h], "Replay plan mismatch")
        plan = cp["executed_plan"][0 if h == "early" else 160:]
    else:
        require(cp["executed_plan"][:200] == schedule["plans"][h], "Original history changed")
        plan = cp["executed_plan"][200:]
        require(len(plan) == (100 if arm == "B3_100" else 50)
                and [r["sample_ids"] for r in plan[:50]] == schedule["batches"]["retain"], "FT batch/budget")
        rate = DESIGN["baseline_rate"]
        if arm in policies(lock):
            rate, timing = choose_rate(policies(lock)[arm], cp["executed_plan"][:200], episode_ids)
            require(recipe["policy"]["timing"] == timing and recipe["policy"]["arm"] == arm
                    and recipe["policy"]["selection_sha256"] == file_sha256(SELECTION), "M4 decision")
        require(recipe["params"]["learning_rate"] == rate, "Incorrect learning rate")
    trace(folder / "schedules/exposure_log.csv", plan, set())
    require(all(sid not in episode_ids for r in plan for sid in r["sample_ids"]), "Deleted sample reused")
    return recipe["params"]["learning_rate"], len(plan)


def check_secondary(parent, h, arm, before, current, labels, mia):
    if arm == "M2":
        root, index = PARENT, parent.index
        pred_name, ev_name = f"predict_r_{h}_ft", f"evaluate_{h}_M2_paired_finetuned"
    else:
        root = C / "formal/steps"
        index = checked_index(root, parent.profile)
        pred_name, ev_name = f"predict_r_{h}", f"evaluate_{h}_paired_finetuned"
    pred = recorded(root, index, pred_name, PRED)
    ev = recorded(root, index, ev_name, "metrics/metrics.csv")
    meta = read_json(ev.parent / "evaluation_report.json")
    require(meta["reference_policy"] == "paired_finetuned" and meta["reference_prediction_sha256"] == file_sha256(pred),
            "Wrong FT Reference")
    data, count, error = audit(current, probabilities(pred), before, labels, mia, records(ev),
                               records(ev.parent / "mia_samples.csv"), arm)
    return {"profile": parent.profile, "history": h, "arm": arm, "reference_policy": "paired_finetuned",
            "reference_model_id": meta["reference"]["model_id"], "reference_prediction": rel(pred),
            "metrics": rel(ev), "metrics_checked": count, "max_error": error, "data": data}


def check_profile(profile, lock):
    parent = Parent(profile)
    index = checked_index(FORMAL, profile, all_files=True)
    require(len(index["jobs"]) == 30, "Incomplete profile")
    schedule = read_json(parent.common["schedule"])
    meta = read_json(parent.prepared / "data_preparation.json")
    label_path = parent.prepared / "evaluation_labels.csv"
    require(file_sha256(label_path) == meta["output_hashes"][label_path.name], "Label source changed")
    labels = {(r["eval_set"], r["sample_id"]): int(r["label"]) for r in records(label_path)}
    episode = {sid for split, sid in labels if split == "forget"}
    mia = select_mia_samples(labels, meta)
    base_cost = read_json(Path(parent.source["training_dir"]) / "cost.json")
    rows, secondary = [], []
    for h in HISTORIES:
        orig_sha = file_sha256(parent.endpoints[h])
        timing = exposure_timing(schedule["plans"][h], episode)
        for k in (h, "r_" + h):
            log = recorded(PARENT, parent.index, "train_" + k, "schedules/exposure_log.csv")
            trace(log, schedule["plans"][k], episode)
        require(all(sid not in episode for row in schedule["plans"]["r_" + h] for sid in row["sample_ids"]),
                "Episode in Reference")
        p0, pr = [recorded(PARENT, parent.index, f"predict_{key}_step200", PRED) for key in (h, "r_" + h)]
        before, ref = probabilities(p0), probabilities(pr)
        ref_cost = read_json(job_dir(PARENT, parent.index, "train_r_" + h) / "cost.json")
        shared = {"profile": profile, "dataset": meta["dataset_id"], "seed": meta["seed"],
                  "scenario": meta["scenario"], "history": h, "last_step": timing["last"],
                  "source_sha256": orig_sha, "request_sha256": meta["deletion_request_hash"],
                  "split_sha256": meta["split_hash"], "reference_prediction_sha256": file_sha256(pr),
                  "base_train_seconds": base_cost["base_train_seconds"],
                  "reference_train_seconds": ref_cost["additional_train_seconds"],
                  "reference_prediction_seconds": read_json(pr.parents[1] / "cost.json")["evaluation_seconds"]}
        for arm in ALL:
            fit, pred, ev = files(arm, parent, index, h)
            rate, steps = (None, 0) if arm in ("M0", "M1") else check_fit(fit, arm, h, schedule, orig_sha, episode, lock)
            er = read_json(ev / "metrics/evaluation_report.json")
            require(er["reference_prediction_sha256"] == shared["reference_prediction_sha256"]
                    and er["current_prediction_sha256"] == file_sha256(pred / PRED)
                    and er["reference_policy"] == "paired_original" and not er["holdout_accessed"]
                    and er["mia"]["selection_sha256"] == sha256_json(mia), "Incompatible evaluation")
            if arm != "M0":
                require(er["before_prediction_sha256"] == file_sha256(p0)
                        and er["context"]["memory_bank_id"] == er["reference"]["memory_bank_id"], "Wrong common baseline")
            current = probabilities(pred / PRED)
            if arm in ("M2", "M3"):
                old = probabilities(recorded(PARENT, parent.index, f"predict_{h}_{arm}", PRED))
                require(current["keys"] == old["keys"] and all(np.array_equal(old[k], current[k]) for k in KINDS),
                        "Baseline numerical parity")
            if arm in ("M2", "M4", "no_history", "swapped") and meta["seed"] == DESIGN["selection_seed"]:
                trial = next(t for t in lock["trials"] if t["profile"] == profile and t["history"] == h)
                idx = [i for i, k in enumerate(current["keys"]) if k[0] == "validation"]
                with np.load(OUT / trial["raw_path"]) as f:
                    require(np.array_equal(f["model"][DESIGN["rates"].index(rate)], current["model"][idx])
                            and np.array_equal(f["reference"], ref["model"][idx])
                            and f["ids"].tolist() == [current["keys"][i][1] for i in idx], "Validation replay")
            if arm in ("M2", "B3_100"):
                secondary.append(check_secondary(parent, h, arm, before, current, labels, mia))
            metric_path = ev / "metrics/metrics.csv"
            data, n, error = audit(current, ref, before, labels, mia, records(metric_path),
                                   records(ev / "metrics/mia_samples.csv"), arm)
            cost = read_json(fit / "run_result.json")["cost"]
            if arm not in ("M0", "M1"):
                require(cost["gradient_updates"] == steps, "Measured update count")
                require(cost["checkpoint_bytes"] == (fit / "checkpoints/final.pt").stat().st_size, "Checkpoint size")
            rows.append({**shared, "arm": arm, "updates": steps, "lr": rate, "cost": cost,
                         "prediction_seconds": read_json(pred / "cost.json")["evaluation_seconds"],
                         "evaluation_seconds": read_json(ev / "cost.json")["evaluation_seconds"],
                         "metrics_checked": n, "max_error": error, "data": data,
                         "metric_path": rel(metric_path), "prediction_path": rel(pred / PRED),
                         "fit_path": rel(fit), "reference_model_id": er["reference"]["model_id"],
                         "checkpoint_id": er["context"]["checkpoint_id"], "memory_bank_id": er["context"]["memory_bank_id"],
                         "experiment_id": er["experiment_id"], "group": index["comparison_group_id"]})
    print("Recomputed", profile, flush=True)
    return rows, secondary


def ablation_rows(rows):
    by_key = {(r["profile"], r["history"], r["arm"]): r for r in rows}
    result = []
    for r in rows:
        if r["arm"] != "M4":
            continue
        for name in ("no_history", "swapped"):
            t = by_key[r["profile"], r["history"], name]
            entry = {k: r[k] for k in ("profile", "dataset", "seed", "scenario", "history", "source_sha256",
                                         "reference_model_id", "memory_bank_id", "group", "experiment_id")}
            entry.update(component="last_episode_step", method="M4", control=name, history_used=True,
                         control_uses_history=name == "swapped", control_experiment_id=t["experiment_id"],
                         prediction_type="model", reference_policy="paired_original", lr=r["lr"], control_lr=t["lr"],
                         updates=r["updates"], control_updates=t["updates"], seconds=r["cost"]["unlearn_seconds"],
                         control_seconds=t["cost"]["unlearn_seconds"])
            for cohort in ("forget", "retain", "public_test"):
                for metric in ("accuracy", "prediction_gap", "gap_reduction", "cross_entropy", "mia_auc"):
                    if metric not in r["data"]["model"][cohort]:
                        continue
                    a, b = [v["data"]["model"][cohort][metric] for v in (r, t)]
                    key = f"{cohort}_{metric}"
                    entry[key] = a
                    entry["control_" + key] = b
                    entry["delta_" + key] = a - b
            result.append(entry)
    return result


def output(rows, secondary, lock):
    REPORT.mkdir(exist_ok=True)
    checked = rows + secondary
    measured = [r for r in rows if r["arm"] in ARMS]
    require(len(rows) == 128 and len(secondary) == 32 and len(measured) == 80, "Missing a comparison")
    update_json(REPORT / "condition_results.json", {"cases": rows, "paired_finetuned": secondary})
    csv_out(REPORT / "ablation_results.csv", ablation_rows(rows))
    models = []
    for r in measured:
        if r["arm"] != "M4":
            continue
        folder = WORK / r["fit_path"]
        cp, = records(folder / "checkpoint_manifest.csv")
        cp["path"] = rel(folder / cp["path"])
        require(cp["checkpoint_id"] == r["checkpoint_id"] and cp["sha256"] == file_sha256(WORK / cp["path"]),
                "Model digest mismatch")
        bank = folder / "memory_bank/retain_bank.json"
        models.append({**cp, "profile": r["profile"], "history": r["history"], "method": "M4",
                       "memory_bank_id": r["memory_bank_id"], "memory_path": rel(bank),
                       "memory_sha256": file_sha256(bank), "selection_sha256": file_sha256(SELECTION)})
    csv_out(REPORT / "checkpoint_manifest.csv", models)
    notes = [
        ("step5/design.json", "방향 A의 입력·판단·실행·비용 정의, 시드 21 Validation으로 선정"),
        (rel(REPORT / "condition_results.json"), "동일 Original에서 M2·M3·M4 및 대조군 2개 실행"),
        (rel(OUT / "completion.json"), "두 데이터셋·시드·시나리오·이력 조합 16개 확인"),
        (rel(REPORT / "ablation_results.csv"), "동일한 50배치로 이력 제거 및 반대 배정 평가"),
        (rel(SELECTION), "선정 파일 해시와 정식 평가 재실행 일치, 개선·악화값 보존"),
        (rel(REPORT / "condition_results.json"), "공통 및 FT Reference 분리, 시간·수량·메모리 스냅샷 검사"),
    ]
    date = datetime.now(timezone.utc).isoformat()
    checks = [dict(check_id=f"S5-METHOD-{i:02d}", step=5, status="PASS", owner="B",
                   experiment_id=r["experiment_id"], evidence_path=path, checked_at_utc=date, notes=note)
              for r in measured if r["arm"] == "M4" for i, (path, note) in enumerate(notes, 1)]
    csv_out(REPORT / "verification_results.csv", checks)
    summary = {"status": "PASS", "scope": "STEP5 S5-METHOD-01~06, local B checks",
               "checked_at_utc": date, "protocol_sha256": file_sha256(PROTOCOL),
               "selection_sha256": file_sha256(SELECTION), "completion_sha256": file_sha256(OUT / "completion.json"),
               "validation_fits": sum(len(t["metrics"]) for t in lock["trials"]),
               "validation_pair_rules": len(lock["ranked"]),
               "formal_fits": len(measured), "formal_updates": sum(r["updates"] for r in measured),
               "new_prediction_rows": len(measured)*14000, "archived_comparisons": len(rows) - len(measured),
               "archived_m2_b3_auxiliary_refs": len(secondary),
               "new_ready_metrics": sum(r["metrics_checked"] for r in measured),
               "all_ready_metrics": sum(r["metrics_checked"] for r in checked),
               "max_metric_error": max(r["max_error"] for r in checked),
               "m2_replay_exact": 16, "m3_reference_exact": 16, "val_formal_matches": 32,
               "holdout_accessed": False, "aegis_executed": False,
               "hashes": {p: file_sha256(REPORT / p) for p in
                          ("condition_results.json", "ablation_results.csv", "checkpoint_manifest.csv",
                           "verification_results.csv")}}
    update_json(REPORT / "verification.json", summary)
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, help="Verify a single completed profile without exporting")
    args = parser.parse_args()
    lock = checked_lock(read_json(PROTOCOL)["runtime"])
    if args.profile:
        check_profile(args.profile, lock)
        return
    completion = read_json(OUT / "completion.json")
    require(completion["selection_sha256"] == file_sha256(SELECTION) and completion["status"] == "PASS"
            and [g["profile"] for g in completion["groups"]] == PROFILES, "Incomplete formal run")
    check_validation(lock)
    rows, secondary = [], []
    for group in completion["groups"]:
        profile = group["profile"]
        require(group["index_sha256"] == file_sha256(FORMAL / "indexes" / (profile + ".json")), "Index changed")
        main_scores, extra = check_profile(profile, lock)
        rows.extend(main_scores)
        secondary.extend(extra)
    output(rows, secondary, lock)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
