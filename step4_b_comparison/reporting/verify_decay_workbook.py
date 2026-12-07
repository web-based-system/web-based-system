"""Reopen the exported workbook and reconcile all cells and both historical controls."""
import json
import math
import os
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path
from statistics import fmean

from openpyxl import load_workbook
from verify_outputs import SHEETS, equivalent, sha, verify, verify_native_tables


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT.parent / "outputs/step4_b_comparison"
FILENAME = "B_STEP4_B_가중치감쇠_고정_4조합_비교.xlsx"
OLD_XLSX = OUTPUT / "B_STEP4_B_전체실험기록.xlsx"
KEY = {"A": (), "B": ("시점", "방법", "예측 기준", "Reference 정책"), "B-2": (),
       "C": ("시점", "방법", "예측 기준", "Reference 정책"), "epochs": ("에포크",),
       "timeline": ("시점", "업데이트", "예측 기준")}


def records_in_sheet(sheet):
    rows = sheet.iter_rows(min_row=4, values_only=True)
    cols = list(next(rows))
    return cols, [dict(zip(cols, r, strict=True)) for r in rows]


def check_previous(spec, records):
    names = {"Regularization": spec["labels"]["weight_decay"], "채널 확대 + 가중치 감쇠": spec["labels"]["wide_decay"]}
    old = load_workbook(OLD_XLSX, read_only=True, data_only=True)
    changed = {"후보", "기록 출처", "선택 여부", "B1과 가중치 동일(중단 후보)",
               "Test Δ(pp)", "Forget Gap Δ", "MIA 거리 Δ", "개선·악화(B1 대비)"}
    try:
        for tab, sheet_name in SHEETS.items():
            cols, source = records_in_sheet(old[sheet_name])
            fields = ("조건", "후보", *KEY[tab])
            to_key = lambda r: tuple(r[f] for f in fields)
            saved = {to_key(r): r for r in records[tab] if r["후보"] in names.values()}
            n = 0
            for r in source:
                if r["조건"] not in spec["profiles"] or r["후보"] not in names:
                    continue
                r["후보"] = names[r["후보"]]
                actual = saved[to_key(r)]
                for field in cols:
                    if field not in changed:
                        verify(equivalent(r[field], actual[field]), (tab, to_key(r), field, "historical workbook"))
                n += 1
            verify(n == len(saved), (tab, "all historical records"))
    finally:
        old.close()


def check_summary(sheet, formulas, spec, rows):
    keys = list(spec["labels"])
    names = spec["labels"]
    primary = [r for r in rows["B"] if (r["방법"],r["예측 기준"],r["Reference 정책"]) == ("M2","CNN","paired_original")]
    means, distances = {}, {}

    def match_cells(line, first, values):
        for i, exp in enumerate(values, first):
            cell = sheet.cell(line, i)
            verify(isinstance(cell.value, (float,int)) and math.isclose(cell.value, exp, abs_tol=1e-10),
                   (cell.coordinate, cell.value, exp))
            verify(formulas.cell(line, i).data_type == "f", (cell.coordinate, "formula missing"))

    for line,key in enumerate(keys,5):
        base = [r for r in rows["A"] if r["후보"] == names[key]]
        m2 = [r for r in primary if r["후보"] == names[key]]
        verify(len(base) == len(spec["profiles"]) and len(m2) == 2*len(base), (key, "primary coverage"))
        pilot, = [r for r in base if r["조건"] == spec["pilot"]]
        vals = [pilot["Val Acc"],fmean(r["Val Acc"] for r in base)]
        vals += [fmean(r[f] for r in m2) for f in ("Test Acc","Retain Acc","Forget Gap","MIA AUC")]
        vals += [fmean(r["Base 학습(초)"] for r in base)]
        verify(sheet.cell(line,1).value == names[key], (key, "summary title"))
        match_cells(line,3,vals)
        means[key] = vals
        distances[key] = fmean(abs(r["MIA AUC"] - 0.5) for r in m2)
    best_test = max(keys[2:], key=lambda k: means[k][2])
    lowest_gap = min(keys[2:], key=lambda k: means[k][4])
    displayed = sheet["B11"].value
    verify(isinstance(displayed,str) and ("Test 정확도 최고  "+names[best_test]) in displayed
           and ("Forget Gap 최저  "+names[lowest_gap]) in displayed and formulas["B11"].data_type=="f",
           "new pair comparison caption")
    comparisons = [(key, "weight_decay") for key in keys[1:]] + [(key, "wide_decay") for key in keys[2:]]
    for line,(key,reference) in enumerate(comparisons,14):
        diffs = [a-b for a,b in zip(means[key],means[reference],strict=True)]
        vals = [100*d for d in diffs[:4]] + [diffs[4],distances[key]-distances[reference],diffs[6]]
        match_cells(line,3,vals)
    line = 25
    for key in keys:
        for dataset in dict.fromkeys(r["데이터셋"] for r in rows["A"]):
            for hist in ("Early","Late"):
                m2 = [r for r in primary if (r["후보"],r["데이터셋"],r["시점"]) == (names[key],dataset,hist)]
                vals = [fmean(r[f] for r in m2) for f in ("Test Acc","Retain Acc","Forget Acc","Forget Gap","MIA AUC","삭제 작업(초)")]
                match_cells(line,4,vals)
                line += 1
    stop = [r for r in rows["A"] if r["후보"] == names["decay_stop"]]
    counts = [len(stop),sum(r["실행 에포크"] < 5 for r in stop),sum(r["선택 에포크"] < 5 for r in stop),
              sum(r["감쇠 단독과 가중치 동일(중단 후보)"] == "일치" for r in stop)]
    match_cells(line+3,2,counts)
    verify(sheet.cell(line+1,1).value == "검증손실이 커져서 중단된 경우", "stopping section title")
    restored = {}
    for base in stop:
        history = [r for r in rows["epochs"] if r["조건"] == base["조건"] and r["후보"] == base["후보"]]
        last = max(history, key=lambda r: r["에포크"])
        best = min(history, key=lambda r: (r["Val Loss"], r["에포크"]))
        verify((last["에포크"], best["에포크"]) == (base["실행 에포크"], base["선택 에포크"]),
               (base["조건"], "epoch history and checkpoint"))
        if best["에포크"] < last["에포크"]:
            key = (base["데이터셋"], base["시드"], base["시나리오"])
            restored[key] = [last["에포크"], best["에포크"], best["Val Loss"], last["Val Loss"],
                             last["Val Loss"] - best["Val Loss"]]
    for row_number in range(line+6, line+6+len(restored)):
        key = tuple(sheet.cell(row_number, col).value for col in (2, 3, 4))
        verify(key in restored, (key, "unique stopping case"))
        expected = restored.pop(key)
        match_cells(row_number, 5, expected)
        outcome = "조기 종료" if expected[0] < 5 else "5에포크 완료 후 복원"
        verify(sheet.cell(row_number, 1).value == outcome and formulas.cell(row_number, 1).data_type == "f",
               (key, "actual stopping outcome"))
    verify(not restored, "all earlier checkpoints are listed")
    return means, counts


def main():
    preview = "--preview" in sys.argv
    report = ROOT / "report/decay_pairs"
    scratch = ROOT / "tmp/decay_sheet"
    if preview:
        report, scratch = report / "preview", scratch / "preview"
    spec = json.loads((report / "tables.json").read_bytes())
    path = scratch / "staged.xlsx"
    verify_native_tables(path, spec["tables"])
    book = load_workbook(path, read_only=True, data_only=True)
    formulas = load_workbook(path, read_only=False, data_only=False)
    try:
        verify(book.sheetnames == ["비교 요약", *SHEETS.values()], "guide sheets")
        stored = {}
        for tab, name in SHEETS.items():
            source = spec["tables"][tab]
            cols, recs = records_in_sheet(book[name])
            verify(cols == source["headers"] and len(recs) == len(source["rows"]), (name, "shape"))
            for i,(row,want) in enumerate(zip(recs,source["rows"],strict=True),5):
                verify(all(equivalent(x,y) for x,y in zip(want,row.values(),strict=True)), (name,i))
            stored[tab] = recs
        check_previous(spec,stored)
        groups = len(spec["profiles"])*5
        coverage = {tab:len(recs) for tab,recs in stored.items()}
        verify([coverage[k] for k in ("A","B","B-2","C","timeline")]==[groups,groups*20,groups,groups*16,groups*20],"matrix")
        verify(len({r["평가 실험 ID"] for r in stored["B"]})==10*groups,"evaluation IDs")
        verify(all(r["상태"]=="PASS" and r["실행 모드"]=="research" for r in stored["B-2"]),"formal run mode")
        verify(Counter(r["Reference 정책"] for r in stored["B"])=={"paired_original":16*groups,"paired_finetuned":4*groups},"references")
        m0 = {(r["조건"],r["후보"],r["시점"]):r for r in stored["B"] if r["방법"]=="M0" and r["예측 기준"]=="CNN"}
        for r in stored["B"]:
            if r["방법"]=="M1" and r["예측 기준"]=="CNN":
                ref=m0[r["조건"],r["후보"],r["시점"]]
                verify(all(math.isclose(ref[f],r[f],abs_tol=1e-12) for f in ("Test Acc","Retain Acc","Forget Gap","MIA AUC")),"M0/M1 CNN")
            if r["방법"]=="M3":
                verify(r["Rollback 일치"]=="일치" and r["최대 확률차"]<=1e-5,"rollback")
        means, counts = check_summary(book["비교 요약"],formulas["비교 요약"],spec,stored)
    finally:
        book.close()
        formulas.close()
    receipt={"status":"PASS","groups":groups,"rows":coverage,"sha256":sha(path),"historical_workbook_sha256":sha(OLD_XLSX),
             "summary_columns":["대표 Val Acc","전체 Val Acc","M2 Test Acc","M2 Retain Acc","M2 Forget Gap","M2 MIA AUC","Base 학습(초)"],
             "summary":means,"stopping_counts":dict(zip(("profiles","ended_before_5","restored_epoch_1_to_4","same_weights_as_control"),counts,strict=True))}
    if not preview:
        OUTPUT.mkdir(exist_ok=True,parents=True)
        with tempfile.NamedTemporaryFile(dir=OUTPUT, prefix="decay_", suffix=".tmp", delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            shutil.copyfile(path,temp)
            verify(sha(temp)==receipt["sha256"], "delivery copy")
            os.replace(temp,OUTPUT / FILENAME)
        finally:
            temp.unlink(missing_ok=True)
    (report / "workbook_verification.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(json.dumps(receipt,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
