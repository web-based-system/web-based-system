"""Assemble the fixed-weight-decay panel using the existing STEP4 metrics and costs."""
import sys
from collections import Counter
from pathlib import Path

import torch

from collect import OLD, OUT, REPORT, check, collect_case, read_json, update_json
from run import EXPECTED_PROFILES, PILOT, file_sha256, verify_recorded_job
from run_decay_pairs import CAMPAIGN, CONTROL, EXISTING, NEW_PAIRS
from audit_decay_stopping import audited_index


LABELS = {CONTROL: "가중치 감쇠 단독", EXISTING: "가중치 감쇠 + 채널 확대",
          **{key: recipe["name"] for key, recipe in NEW_PAIRS.items()}}
TABS = ("A", "B", "B-2", "C", "epochs", "timeline")
DEST = REPORT / "decay_pairs"


def formal_root(key):
    return OLD / "formal/B2" if key == CONTROL else OUT / "formal" / key


def verify_group(profile, key, protocol, selection):
    root = formal_root(key)
    index = read_json(root / "indexes" / (profile + ".json"))
    if key == "decay_stop":
        index = audited_index(profile, index)
    check(index["status"] == "PASS" and index["research_verified"] and index["run_mode"] == "research",
          (key, profile, "unverified research index"))
    for entry in index["jobs"].values():
        verify_recorded_job(root / entry["path"], entry)
    source = index["source"]
    base = Path(source["training_dir"])
    check(file_sha256(base / "checkpoints/base.pt") == source["checkpoint_sha256"]
          == selection["validation"][profile][key]["checkpoint_sha256"], (key, profile, "base checkpoint"))
    control_root = formal_root(CONTROL)
    control = read_json(control_root / "indexes" / (profile + ".json"))
    ref_source = control["source"]
    for field in ("split_hash", "deletion_request_hash", "preparation_sha256"):
        check(source[field] == ref_source[field], (key, profile, field))
    ctl_base = Path(ref_source["training_dir"])
    expected = read_json(ctl_base / "config.json")["model_config"]
    actual = read_json(base / "config.json")["model_config"]
    changes = (protocol["existing_pair_config"]["changes"] if key == EXISTING else
               protocol["new_pairs"][key]["changes"] if key in NEW_PAIRS else {})
    check(actual == {**expected, **changes} and actual["weight_decay"] == 0.0001, (key, profile, "fixed decay"))
    check(len({k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k)}) == int(key != CONTROL),
          (key, profile, "one change versus control"))
    schedule_path = "schedules/batch_schedule.json"
    schedule = read_json(root / index["jobs"]["schedule"]["path"] / schedule_path)
    ref = read_json(control_root / control["jobs"]["schedule"]["path"] / schedule_path)
    check(all(schedule[k] == ref[k] for k in ("plans", "batches", "schedule_hash")), (key, profile, "schedule"))
    for history in ("early", "late"):
        cfg = read_json(root / index["jobs"]["unlearn_" + history + "_M2"]["path"] / "method_config.json")
        assert_default = {"optimizer": "Adam", "reset_optimizer": True, "batch_size": 50, "steps": 50, "learning_rate": 0.0001}
        check(cfg["params"] == assert_default, (key, profile, history, "default M2"))
    return index, base, ctl_base


def make_tables(profiles, preview):
    protocol = read_json(CAMPAIGN / "protocol.json")
    selection = read_json(CAMPAIGN / "validation_selection.json")
    check(selection["protocol_sha256"] == file_sha256(CAMPAIGN / "protocol.json")
          and not selection["public_test_used_for_selection"] and not selection["holdout_used_for_selection"], "selection")
    if not preview:
        results = read_json(CAMPAIGN / "formal_completion.json")
        check(results["status"] == "PASS" and results["selection_sha256"] == file_sha256(CAMPAIGN / "validation_selection.json")
              and {(r["profile"], r["candidate"]) for r in results["new"]} == {(p, k) for p in profiles for k in NEW_PAIRS},
              "three new verified candidates per profile")
    source_path = REPORT / "pairs/tables.json"
    legacy_tables = read_json(source_path)
    legacy_names = {CONTROL: "Regularization", EXISTING: protocol["existing_pair_config"]["name"]}
    tables = {name: [] for name in TABS}
    for key, display in LABELS.items():
        for profile in profiles:
            index, base, control_base = verify_group(profile, key, protocol, selection)
            case = {name: [] for name in TABS}
            if key in NEW_PAIRS:
                collect_case(profile, key, selection, case, NEW_PAIRS[key], verified_index=index)
            else:
                for tab in TABS:
                    t = legacy_tables[tab]
                    case[tab] = [record for row in t["rows"]
                                 if (record := dict(zip(t["headers"], row, strict=True)))["후보"] == legacy_names[key]
                                 and record["조건"] == profile]
            single, = case["A"]
            check(single["실험 그룹 ID"] == index["comparison_group_id"]
                  and single["Base 모델 ID"] == index["source"]["base_model_id"]
                  and single["체크포인트 SHA256"] == index["source"]["checkpoint_sha256"], (key, profile, "Base row"))
            check(len(case["B"]) == 20 and len(case["C"]) == 16 and len(case["timeline"]) == 20, (key, profile, "coverage"))
            check(len(case["epochs"]) == single["실행 에포크"], (key, profile, "curve"))
            for row in case["B"]:
                tag = row["시점"].lower() + "_" + ("step200" if row["방법"] == "M0" else row["방법"])
                suffix = "_paired_finetuned" if row["Reference 정책"] == "paired_finetuned" else ""
                check(row["평가 실험 ID"] == index["jobs"]["evaluate_" + tag + suffix]["experiment_id"], (key, profile, tag))
            single.pop("B1과 가중치 동일(중단 후보)", None)
            single["선택 여부"] = "단독 기준" if key == CONTROL else "조합 " + str(selection["pair_ranking"].index(key) + 1) + "위"
            single["기록 출처"] = "이번 실행" if key in NEW_PAIRS else "기존 실험 재사용"
            cost_row, = case["B-2"]
            cost_row["검증 절차"] = "저장된 Base 중단 규칙으로 12항목 재검증" if key=="decay_stop" else "기본 12항목 검증"
            cost_row["최초 검증 리포트(중단 후보)"] = None
            if key=="decay_stop":
                first=read_json(formal_root(key)/"indexes"/(profile+".json"))["verification_report"]
                cost_row["최초 검증 리포트(중단 후보)"] = (formal_root(key)/first).relative_to(OUT.parent.parent).as_posix()
            single["감쇠 단독과 가중치 동일(중단 후보)"] = None
            if key == "decay_stop":
                weights = torch.load(base / "checkpoints/base.pt", map_location="cpu", weights_only=True)["model_state_dict"]
                prior = torch.load(control_base / "checkpoints/base.pt", map_location="cpu", weights_only=True)["model_state_dict"]
                same_weights = all(torch.equal(v, prior[k]) for k, v in weights.items())
                single["감쇠 단독과 가중치 동일(중단 후보)"] = "일치" if same_weights else "다름"
            for tab in TABS:
                for row in case[tab]:
                    row["후보"] = display
                    tables[tab].append(row)
        print(display, flush=True)
    comparison_key = lambda r: tuple(r[k] for k in ("조건", "시점", "방법", "예측 기준", "Reference 정책"))
    controls = {comparison_key(r): r for r in tables["B"] if r["후보"] == LABELS[CONTROL]}
    old_columns = ("Test Δ(pp)", "Forget Gap Δ", "MIA 거리 Δ", "개선·악화(B1 대비)")
    for row in tables["B"]:
        for field in old_columns:
            row.pop(field, None)
        ref = controls[comparison_key(row)]
        row["Test Δ(pp)"] = 100 * (row["Test Acc"] - ref["Test Acc"])
        row["Retain Δ(pp)"] = 100 * (row["Retain Acc"] - ref["Retain Acc"])
        row["Forget Gap Δ"] = row["Forget Gap"] - ref["Forget Gap"]
        row["MIA 거리"] = abs(row["MIA AUC"] - 0.5)
        row["MIA 거리 Δ"] = row["MIA 거리"] - abs(ref["MIA AUC"] - 0.5)
        signed = [("Test", row["Test Δ(pp)"]), ("Retain", row["Retain Δ(pp)"]),
                  ("Gap", -row["Forget Gap Δ"]), ("MIA", -row["MIA 거리 Δ"])]
        row["개선·악화(감쇠 단독 대비)"] = "기준" if row["후보"] == LABELS[CONTROL] else " / ".join(
            f"{label} " + ("개선" if val > 1e-10 else "악화" if val < -1e-10 else "동일") for label, val in signed)
    groups = len(profiles) * len(LABELS)
    check(len(tables["A"]) == len(tables["B-2"]) == len({r["실험 그룹 ID"] for r in tables["A"]}) == groups, "group count")
    check(len({(r["후보"], *comparison_key(r)) for r in tables["B"]}) == groups * 20, "unique metric cells")
    check(Counter(r["Reference 정책"] for r in tables["B"]) == {"paired_original": groups * 16, "paired_finetuned": groups * 4}, "reference policies")
    check(all(r["Rollback 일치"] == "일치" for r in tables["B"] if r["방법"] == "M3"), "rollback checks")
    payload = {}
    for name, data in tables.items():
        cols = list(data[0])
        check(all(set(r) == set(cols) for r in data), (name, "schema"))
        payload[name] = {"headers": cols, "rows": [[r[c] for c in cols] for r in data]}
    folder = DEST / "preview" if preview else DEST
    folder.mkdir(parents=True, exist_ok=True)
    update_json(folder / "tables.json", {"profiles": list(profiles), "labels": LABELS,
                "ranked": selection["pair_ranking"], "pilot": PILOT, "tables": payload,
                "prior_tables_sha256": file_sha256(source_path), "selection_sha256": file_sha256(CAMPAIGN / "validation_selection.json")})


if __name__ == "__main__":
    pilot_only = "--preview" in sys.argv
    make_tables([PILOT] if pilot_only else EXPECTED_PROFILES, pilot_only)
