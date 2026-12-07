"""Build the team's A, B, B-2 and C tables from verified, local research artifacts."""
import csv
import json
import math
import sys
from pathlib import Path
from statistics import fmean

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "source"))
from contracts.step2 import file_sha256, sha256_json
from scripts.reproduce import EXPECTED_PROFILES, read_json, update_json
from scripts.run_step4 import PILOT

OUT = HERE / "results"
OLD = HERE.parent / "step4_results"
REPORT = HERE / "report"
NAMES = {"baseline": "B1 기본", "wide": "채널 확대", "lr": "학습률 조정", "weight_decay": "Regularization",
         "augmentation": "데이터 증강", "stopping": "학습 중단"}
SETTINGS = {"baseline": "Conv 32→64, Adam 0.001, 5에포크", "wide": "Conv 32→64를 64→128로 확대",
            "lr": "Adam 학습률 0.001→0.0005", "weight_decay": "Adam weight decay 0→0.0001",
            "augmentation": "반사 패딩 4px 후 32×32 무작위 자르기, CIFAR-10만 50% 좌우 반전",
            "stopping": "최대 5에포크, Validation Loss 1회 비개선 시 중단·최저 Loss 가중치 복원"}
REASONS = {"baseline":"팀 기본 CNN과 기본 FT의 기준점",
           "wide":"특징 차원을 128로 고정하고 합성곱 채널 수를 늘릴 때의 정확도와 비용을 비교",
           "lr":"Optimizer를 Adam으로 고정하고 Base 업데이트 크기만 절반으로 줄였을 때 수렴을 비교",
           "weight_decay":"기존 인계본 B2의 가중치 패널티가 과적합과 삭제 후 성능에 미치는 영향 비교",
           "augmentation":"위치 변화에 견디는 정도를 확인하고 SVHN 숫자의 좌우 방향은 보존",
           "stopping":"기본 5에포크 예산 안에서 Validation Loss가 더 이상 낮아지지 않을 때의 성능과 학습 비용 비교"}
GROUPS = {"forget": "Forget", "retain": "Retain", "public_test": "Test"}
KINDS = {"model": "CNN", "combined": "결합"}


def check(value, message):
    if not value:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def metric_map(job):
    rows = read_csv(job / "metrics/metrics.csv")
    return {(r["eval_set"], r["prediction_type"], r["metric_name"], r["class_id"]): float(r["value"])
            for r in rows if r["status"] == "ready"}


def prob_table(path):
    columns = ["sample_id", "model_probs", "combined_probs"]
    table = pq.read_table(path, columns=columns)
    ids = table.column(0).to_pylist()
    arrays = {kind: np.asarray(table.column(i).combine_chunks().values).reshape(len(ids), 10)
              for i, kind in enumerate(KINDS, 1)}
    return ids, arrays


def auc_on_fixed_sample(ids, arrays, sample_path):
    samples = read_csv(sample_path)
    lookup = {sid: i for i, sid in enumerate(ids)}
    positions = np.array([lookup[r["sample_id"]] for r in samples])
    labels = np.array([int(r["label"]) for r in samples])
    truth = [int(r["membership"]) for r in samples]
    return {kind: float(roc_auc_score(truth, np.log(np.maximum(data[positions, labels], 1e-12))))
            for kind, data in arrays.items()}


def collect_case(profile, key, selection, tables, pair=None, *, verified_index=None):
    old = {"baseline": "B1", "weight_decay": "B2"}.get(key)
    root = OLD / "formal" / old if old else OUT / "formal" / key
    idx = verified_index if verified_index is not None else read_json(root / "indexes" / f"{profile}.json")
    check(idx["research_verified"] and idx["status"] == "PASS", (profile, key))
    source = idx["source"]
    base = Path(source["training_dir"])
    job = lambda name: root / idx["jobs"][name]["path"]
    predict = lambda name: job("predict_" + name) / "predictions/model_predictions.parquet"
    base_config = read_json(base / "config.json")
    costs = {name: read_json(job(name) / "cost.json") for name in idx["jobs"] if (job(name) / "cost.json").is_file()}
    bc = read_json(base / "cost.json")
    cp = torch.load(base / "checkpoints/base.pt", map_location="cpu", weights_only=True)
    model_count = sum(t.numel() for t in cp["model_state_dict"].values())
    val = selection["validation"][profile][key]
    check(file_sha256(base / "training_history.csv") == val["history_sha256"]
          and source["checkpoint_sha256"] == val["checkpoint_sha256"], "Base validation checkpoint mismatch")
    history = read_csv(base / "training_history.csv")
    chosen_epoch = val["selected_epoch"]
    current = history[chosen_epoch - 1]
    best_acc_epoch = max(range(1, len(history) + 1), key=lambda x: float(history[x-1]["validation_accuracy"]))
    meta = read_json(Path(source["preparation_dir"]) / "data_preparation.json")
    forget_labels = {r["sample_id"]:int(r["label"]) for r in read_csv(Path(source["preparation_dir"])/"evaluation_labels.csv")
                     if r["eval_set"]=="forget"}
    check(len(forget_labels)==500, "Forget labels")
    common = {"조건": profile, "데이터셋": "CIFAR-10" if profile.startswith("cifar10") else "SVHN",
              "시드": meta["seed"], "시나리오": meta["scenario"], "후보": pair["name"] if pair else NAMES[key],
              "B": "B1" if key == "baseline" else "B2"}
    group_id = idx["comparison_group_id"]
    ids_cols = {"실험 그룹 ID": group_id, "Base 실험 ID": base_config["experiment_id"],
                "Base 모델 ID": source["base_model_id"], "분할 ID": source["split_id"], "삭제 요청 ID": source["deletion_request_id"]}
    ref_root = OLD / "formal" / "B1"
    ref = read_json(ref_root / "indexes" / f"{profile}.json")
    ref_folder = Path(ref["source"]["training_dir"])
    if pair:
        original_config = read_json(ref_folder / "config.json")["model_config"]
        actual = base_config["model_config"]
        changed = {field for field in original_config.keys() | actual.keys() if actual.get(field) != original_config.get(field)}
        check(changed == set(pair["changes"]) and len(changed) == 2, "Expected exactly the registered pair of changes")
        check(actual == {**original_config, **pair["changes"]}, "Pair differs from original single-factor settings")
    environment = read_json(base/"environment.json")
    ref_env = read_json(ref_folder/"environment.json")
    check(all(environment[k]==ref_env[k] for k in ("device","gpu_name","torch","numpy","cuda_version","python",
                                                    "num_workers","deterministic_algorithms")), "B1 runtime mismatch")
    same_weights = None
    if key=="stopping":
        original = torch.load(ref_folder/"checkpoints/base.pt",map_location="cpu",weights_only=True)
        same_weights = all(torch.equal(v,original["model_state_dict"][k]) for k,v in cp["model_state_dict"].items())
        check(same_weights==(chosen_epoch==5), "stopping checkpoint weights and B1")
        del original
    del cp
    compare_keys = ("preparation_sha256","split_id","split_hash","deletion_request_id","deletion_request_hash")
    check(all(source[k] == ref["source"][k] for k in compare_keys), "B1 pairing mismatch")
    check(file_sha256(base/"training_ids.csv") == file_sha256(ref_folder/"training_ids.csv"), "Base sample order")
    batches = read_json(base/"schedules/base_batches.json")["batches"]
    ref_batches = read_json(ref_folder/"schedules/base_batches.json")["batches"]
    check(batches == ref_batches[:len(batches)], "Base minibatches differ")
    sch_path = "schedules/batch_schedule.json"
    sch = read_json(job("schedule")/sch_path)
    ref_sch = read_json(ref_root/ref["jobs"]["schedule"]["path"]/sch_path)
    check(sch["plans"] == ref_sch["plans"] and sch["batches"] == ref_sch["batches"], "histories or FT batches differ")
    test_acc = metric_map(job("evaluate_early_step000"))[("public_test","model","accuracy","")]
    selected = "기준" if key == "baseline" else "선택" if key == selection["winner"] else "비선택"
    if pair:
        selected = "조합 1위" if key == selection["pair_winner"] else "조합 2위"
    a = {**common, "바꾼 설정": pair["settings"] if pair else SETTINGS[key], "선택 여부": selected, "Val Acc": val["accuracy"],
         "Val Loss": val["loss"], "Base Test Acc": test_acc, "Base 학습(초)": bc["base_train_seconds"],
         "선택 에포크": chosen_epoch, "실행 에포크": len(history), "최고 Val Acc 에포크": best_acc_epoch,
         "파라미터 수": model_count, "체크포인트(MB)": bc["checkpoint_bytes"]/1e6,
         "Train Acc": float(current["train_accuracy"]), "Train-Val 차이(pp)": 100*(float(current["train_accuracy"])-val["accuracy"]),
         "Base 업데이트": bc["gradient_updates"], **ids_cols, "체크포인트 SHA256": source["checkpoint_sha256"],
         "기록 출처": "조합 신규 실행" if pair else ("기존 검증 결과" if old else "신규 실행"),
         "변경 근거": pair["reason"] if pair else REASONS[key],
         "B1과 가중치 동일(중단 후보)":same_weights}
    tables["A"].append(a)
    for row in history:
        tables["epochs"].append({**common, "에포크": int(row["epoch"]), "누적 업데이트": int(row["step"]),
               "Train Acc": float(row["train_accuracy"]), "Val Acc": float(row["validation_accuracy"]),
               "Train Loss": float(row["train_loss"]), "Val Loss": float(row["validation_loss"]),
               "선택 에포크": int(row["epoch"]) == chosen_epoch, "Base 모델 ID": source["base_model_id"]})
    # Sum each measured stage once. Keep Reference generation separately visible.
    train_s = {h: costs["train_"+h]["additional_train_seconds"] for h in ("early","late","r_early","r_late")}
    pred_s = sum(c.get("evaluation_seconds") or 0 for name,c in costs.items() if name.startswith("predict_"))
    metric_s = sum(c.get("evaluation_seconds") or 0 for name,c in costs.items() if name.startswith("evaluate_"))
    ref_pred = sum(c["evaluation_seconds"] for name,c in costs.items() if name.startswith("predict_r_"))
    ref_metric = sum(c["evaluation_seconds"] for name,c in costs.items() if name.endswith("_paired_finetuned"))
    mem_s = bc["memory_seconds"] + sum(c.get("memory_seconds") or 0 for c in costs.values())
    ckpt_bytes = bc["checkpoint_bytes"] + sum(c.get("checkpoint_bytes") or 0 for c in costs.values())
    ref_ft = sum(costs["reference_ft_"+h]["unlearn_seconds"] for h in ("early","late"))
    tables["B-2"].append({**common, "상태": "PASS", "실행 모드": idx["run_mode"], "Base 학습(초)": bc["base_train_seconds"],
         "이력 학습 합계(초)": sum(train_s.values()), "Early 학습(초)": train_s["early"], "Late 학습(초)": train_s["late"],
         "R_early 학습(초)": train_s["r_early"], "R_late 학습(초)": train_s["r_late"],
         "Reference FT 작업(초)": ref_ft, "Memory Bank 처리(초)": mem_s, "평가 실행(초)": pred_s+metric_s,
         "예측(초)": pred_s, "지표 계산(초)": metric_s, "Reference 예측(초·포함)":ref_pred,
         "FT Reference 추가 평가(초·포함)":ref_metric, "전체 체크포인트(MB)": ckpt_bytes/1e6,
         "전체 체크포인트(bytes)": ckpt_bytes, "장비": environment["gpu_name"], "PyTorch":environment["torch"],
         "CUDA":environment["cuda_version"],
         **ids_cols, "이력·FT 일정 해시":sch["schedule_hash"], "실행 Base 배치 해시":sha256_json(batches),
         "검증 리포트": str((root / idx["verification_report"]).relative_to(HERE.parent))})
    for h in ("early","late"):
        reference_acc={}
        ref_ids, ref_arrays = prob_table(predict("r_"+h+"_step200"))
        for policy, path in (("paired_original",None),("paired_finetuned",predict("r_"+h+"_ft"))):
            ref_keys, prob = (ref_ids, ref_arrays) if path is None else prob_table(path)
            lookup={sid:i for i,sid in enumerate(ref_keys)}
            selected=np.array([lookup[sid] for sid in forget_labels])
            targets=np.fromiter(forget_labels.values(),dtype=int)
            reference_acc[policy]={kind:float(np.mean(np.argmax(array[selected],axis=1)==targets))
                                   for kind,array in prob.items()}
        for step in (0,40,100,160,200):
            mm = metric_map(job(f"evaluate_{h}_step{step:03}"))
            for kind,label in KINDS.items():
                tables["timeline"].append({**common, "시점": h.title(), "업데이트": step, "예측 기준": label,
                  **{f"{g} Gap": mm[(s,kind,"prediction_gap","")] for s,g in GROUPS.items()}, "실험 그룹 ID": group_id})
        for method in ("M0","M1","M2","M3"):
            tag = h + "_" + ("step200" if method=="M0" else method)
            prediction_ids, arrays = prob_table(predict(tag))
            eval_job = job("evaluate_"+tag)
            auc = auc_on_fixed_sample(prediction_ids, arrays, eval_job/"metrics/mia_samples.csv")
            max_diff = {}
            if method == "M3":
                check(ref_ids == prediction_ids, "M3/Reference sample order")
                max_diff = {k: float(np.abs(arrays[k]-ref_arrays[k]).max()) for k in KINDS}
                for k in KINDS:
                    check(np.allclose(arrays[k],ref_arrays[k],atol=1e-6,rtol=1e-5), "M3 probabilities")
            cost = {} if method=="M0" else costs["unlearn_"+h+"_"+method]
            updates = cost.get("gradient_updates",0)
            ft_time = (cost["unlearn_seconds"]-cost["memory_seconds"] if method=="M2" else
                       cost["replay_seconds"] if method=="M3" else None)
            for policy in (("paired_original","paired_finetuned") if method=="M2" else ("paired_original",)):
                ev = eval_job if policy=="paired_original" else job(f"evaluate_{h}_M2_paired_finetuned")
                info = read_json(ev/"metrics/evaluation_report.json")
                check(info["reference_policy"] == policy and info["holdout_accessed"] is False
                      and info["run_mode"] == "research", "evaluation provenance")
                m = metric_map(ev)
                check(math.isclose(auc["model"],m["forget","model","mia_auc",""],abs_tol=1e-10), "MIA sample mismatch")
                for kind,label in KINDS.items():
                    head = {**common, "시점": h.title(), "방법": method, "FT 설정": "Adam 0.0001, 50×50" if method=="M2" else None,
                            "예측 기준": label, "Reference 정책": policy}
                    b = {**head, **{f"{g} Acc":m[s,kind,"accuracy",""] for s,g in GROUPS.items()},
                         **{f"{g} Loss":m[s,kind,"cross_entropy",""] for s,g in GROUPS.items()},
                         **{f"{g} Gap":m[s,kind,"prediction_gap",""] for s,g in GROUPS.items()},
                         "Gap 감소(M0 대비)":m.get(("forget",kind,"gap_reduction","")), "Δ Gap(기본 M2 대비·B3만)":None,
                         "MIA AUC":auc[kind], "MIA 종류":"팀 기본 CNN" if kind=="model" else "결합 확률 보조",
                         "FT·Replay(초)":ft_time, "삭제 작업(초)":cost.get("unlearn_seconds"),
                         "Grad Update":updates, "방법 체크포인트(MB)":cost["checkpoint_bytes"]/1e6 if cost else None,
                         "Rollback 일치":"일치" if method=="M3" else None, "최대 확률차":max_diff.get(kind),
                         "평가 실험 ID":info["experiment_id"], "비교 모델 ID":info["reference"]["model_id"],
                         "모델 ID":info["context"]["model_id"], **ids_cols,
                         "Reference Forget Acc":reference_acc[policy][kind],
                         "Forget Acc−Reference(pp)":100*(m["forget",kind,"accuracy",""]-reference_acc[policy][kind])}
                    tables["B"].append(b)
                    if policy=="paired_original":
                        classes = [m["public_test",kind,"accuracy",str(c)] for c in range(10)]
                        weakest = [meta["class_names"][i] for i,v in enumerate(classes) if v==min(classes)]
                        tables["C"].append({**head, **{str(i):v for i,v in enumerate(classes)}, "매크로 평균":fmean(classes),
                                           "전체 Test Acc":b["Test Acc"], "최저 클래스":", ".join(map(str,weakest)),
                                           "평가 실험 ID":info["experiment_id"], "실험 그룹 ID":group_id})


def export_tables(tables, full=True, folder=None, group_count=48):
    bidx = {(r["조건"],r["시점"],r["방법"],r["예측 기준"],r["Reference 정책"]):r for r in tables["B"] if r["B"]=="B1"}
    for r in tables["B"]:
        base = bidx[(r["조건"],r["시점"],r["방법"],r["예측 기준"],r["Reference 정책"])]
        r["Test Δ(pp)"] = 100*(r["Test Acc"]-base["Test Acc"])
        r["Forget Gap Δ"] = r["Forget Gap"]-base["Forget Gap"]
        r["MIA 거리 Δ"] = abs(r["MIA AUC"]-0.5)-abs(base["MIA AUC"]-0.5)
        fields = (("Test",r["Test Δ(pp)"]),("Gap",-r["Forget Gap Δ"]),("MIA",-r["MIA 거리 Δ"]))
        def direction(change):
            return "개선" if change>1e-10 else "악화" if change < -1e-10 else "동일"
        r["개선·악화(B1 대비)"] = "기준" if r["B"]=="B1" else " / ".join(k+" "+direction(d) for k,d in fields)
    if full:
        per_group = {"A":1, "B":20, "B-2":1, "C":16, "timeline":20}
        check(all(len(tables[k]) == rows * group_count for k, rows in per_group.items()), "incomplete matrix")
    catalog = {}
    if folder is None:
        folder = REPORT if full else HERE / "tmp" / "table_preview"
    folder.mkdir(exist_ok=True,parents=True)
    for name,rows in tables.items():
        columns = list(rows[0])
        with (folder / f"{name}.csv").open("w",encoding="utf-8-sig",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        catalog[name] = {"headers":columns,"rows":[[r[c] for c in columns] for r in rows]}
    update_json(folder / "tables.json",catalog)


def collect_pairs():
    pair_root = OUT / "pairs"
    protocol = read_json(pair_root / "protocol.json")
    selection = read_json(pair_root / "validation_selection.json")
    completion = read_json(pair_root / "formal_completion.json")
    check(file_sha256(pair_root / "protocol.json") == completion["protocol_sha256"] == selection["protocol_sha256"]
          and file_sha256(pair_root / "validation_selection.json") == completion["selection_sha256"], "pair provenance")
    pairs = protocol["pairs"]
    expected = {(profile, key) for profile in EXPECTED_PROFILES for key in pairs}
    check({(r["profile"], r["candidate"]) for r in completion["new"]} == expected, "missing completed pair")
    original = read_json(REPORT / "tables.json")
    tables = {key: [dict(zip(t["headers"], r, strict=True)) for r in t["rows"]] for key, t in original.items()}
    single_count = len(tables["A"])
    check(single_count == 48 and len(tables["B"]) == 960, "original B1 and single-factor tables")
    for profile in EXPECTED_PROFILES:
        for key, pair in pairs.items():
            collect_case(profile, key, selection, tables, pair)
        print(profile, flush=True)
    export_tables(tables, folder=REPORT / "pairs", group_count=single_count + len(expected))


if __name__=="__main__":
    if "--pairs" in sys.argv:
        collect_pairs()
        sys.exit(0)
    preview = "--preview" in sys.argv
    selection = read_json(OUT / "validation_selection.json")
    if not preview:
        check(len(read_json(OUT/"formal_completion.json")["new"])==32, "formal comparison is still running")
    tables = {k:[] for k in ("A","B","B-2","C","epochs","timeline")}
    for profile in ([PILOT] if preview else EXPECTED_PROFILES):
        for key in NAMES:
            if preview and key not in ("baseline","weight_decay"):
                idx=OUT/"formal"/key/"indexes"/f"{profile}.json"
                if not idx.exists() or not read_json(idx)["research_verified"]:
                    continue
            collect_case(profile,key,selection,tables)
        print(profile,flush=True)
    export_tables(tables,not preview)
