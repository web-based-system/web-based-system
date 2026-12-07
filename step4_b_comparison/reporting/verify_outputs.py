"""Check complete coverage, stored Excel values and final PDF text against research records."""
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean
from xml.etree import ElementTree
from zipfile import ZipFile

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT/"report"
XLSX = ROOT.parent/"outputs/step4_b_comparison/B_STEP4_B_전체실험기록.xlsx"
PDF = ROOT.parent/"output/pdf/B_STEP4_B_모델개선_5항목_비교.pdf"
SHEETS={"A":"표 A CNN 학습","B":"표 B 삭제 결과","B-2":"표 B-2 실험 비용","C":"표 C 클래스별",
        "epochs":"에포크별 학습","timeline":"시점별 Gap"}


def verify(condition,message):
    if not condition: raise ValueError(message)


def equivalent(want,got):
    if isinstance(want,float): return isinstance(got,(int,float)) and math.isclose(want,got,abs_tol=1e-12)
    return want==got


def sha(path):
    with path.open("rb") as stream: return hashlib.file_digest(stream,"sha256").hexdigest()


def verify_native_tables(path, data):
    with ZipFile(path) as archive:
        verify(archive.testzip() is None,"intact Excel package")
        objects={}
        for name in archive.namelist():
            if name.startswith("xl/tables/") and name.endswith(".xml"):
                table=ElementTree.fromstring(archive.read(name))
                objects[table.get("displayName")]=table
        verify(len(objects)==len(SHEETS),"all six native Excel tables")
        for key,t in data.items():
            table=objects["Data"+key.replace("-","")]
            end=get_column_letter(len(t["headers"]))+str(4+len(t["rows"]))
            verify(table.get("ref")=="A4:"+end,"Excel table covers all appended rows: "+key)
            verify([c.get("name") for c in table.findall("{*}tableColumns/{*}tableColumn")]==t["headers"],
                   "native table headers: "+key)
            verify(table.find("{*}tableStyleInfo").get("name")=="TableStyleLight9","original native table style")
        for i in range(1,len(SHEETS)+2):
            sheet=ElementTree.fromstring(archive.read(f"xl/worksheets/sheet{i}.xml"))
            pane=sheet.find(".//{*}pane")
            verify(pane is not None and pane.get("state")=="frozen" and pane.get("topLeftCell")=="A5","frozen heading")
            verify(not any(c.get("t")=="e" for c in sheet.iterfind(".//{*}c")),"saved formula error")


def verify_pair_summary(book, records, selection, protocol):
    a, b = records["A"], records["B"]
    names = list(dict.fromkeys(r["후보"] for r in a))
    by_key = dict(zip(["baseline", *protocol["candidate_order"]], names, strict=True))
    pilot = {r["후보"]:r for r in a if r["조건"]==selection["selection_profile"]}
    m2 = {name:[r for r in b if r["후보"]==name and r["방법"]=="M2" and r["예측 기준"]=="CNN"
                and r["Reference 정책"]=="paired_original"] for name in names}
    base_acc = fmean(r["Test Acc"] for r in m2[by_key["baseline"]])
    expected = {}
    for name in names:
        base = [r for r in a if r["후보"]==name]
        test = fmean(r["Test Acc"] for r in m2[name])
        expected[name] = (pilot[name]["Val Acc"],fmean(r["Val Acc"] for r in base),test,
                          (test-base_acc)*100, fmean(r["Forget Gap"] for r in m2[name]),
                          fmean(r["MIA AUC"] for r in m2[name]),fmean(r["Base 학습(초)"] for r in base))
    summary = list(book["비교 요약"].values)
    for row in summary[4:4+len(names)]:
        verify(row[1]==pilot[row[0]]["선택 여부"] and all(equivalent(x,y) for x,y in
               zip(expected[row[0]],row[2:9],strict=True)), "all summary values and selections")
    expected_comparisons = {}
    for key, pair in protocol["pairs"].items():
        name = pair["name"]
        verify(by_key[key]==name and len(pair["changes"])==2, "pair configuration")
        verify(pilot[name]["선택 여부"]==("조합 1위" if key==selection["pair_winner"] else "조합 2위"), "pair rank")
        for parent in pair["parents"]:
            other = by_key[parent]
            p,s = expected[name], expected[other]
            retention = fmean(r["Retain Acc"] for r in m2[name])-fmean(r["Retain Acc"] for r in m2[other])
            mia_distance = fmean(abs(r["MIA AUC"]-.5) for r in m2[name])-fmean(abs(r["MIA AUC"]-.5) for r in m2[other])
            expected_comparisons[name,other] = [100*(p[0]-s[0]),100*(p[1]-s[1]),100*(p[2]-s[2]),100*retention,
                                                p[4]-s[4],mia_distance,p[6]-s[6]]
    observed = {tuple(row[:2]):row[2:9] for row in summary if tuple(row[:2]) in expected_comparisons}
    verify(set(observed)==set(expected_comparisons), "all pair-to-parent comparisons")
    for key, differences in expected_comparisons.items():
        verify(all(equivalent(x,y) for x,y in zip(differences,observed[key],strict=True)),"pair-to-parent result")
    for pair in protocol["pairs"].values():
        name=pair["name"]
        for dataset in ("CIFAR-10","SVHN"):
            aa=[r for r in a if r["후보"]==name and r["데이터셋"]==dataset]
            bb=[r for r in m2[name] if r["데이터셋"]==dataset]
            verify(len(aa)==4 and len(bb)==8,"four dataset profiles and two histories")
            test=fmean(r["Test Acc"] for r in bb)
            differences=[100*(test-fmean(r["Test Acc"] for r in m2[by_key[k]] if r["데이터셋"]==dataset))
                         for k in ("baseline","wide")]
            metrics=[fmean(r["Val Acc"] for r in aa),test,*differences,fmean(r["Forget Gap"] for r in bb),
                     fmean(r["MIA AUC"] for r in bb),fmean(r["Base 학습(초)"] for r in aa)]
            matched=[row for row in summary if row[:2]==(name,dataset)]
            verify(len(matched)==1 and all(equivalent(x,y) for x,y in zip(metrics,matched[0][2:9],strict=True)),
                   "dataset summary values")
    verify(any(len(row)>1 and row[0]=="전체 B2 선택" and by_key[selection["winner"]] in row[1] for row in summary),"overall winner")
    compare_rows = {(r["조건"],r["후보"]): r for r in records["B-2"]}
    for (profile,name),r in compare_rows.items():
        control=compare_rows[profile, by_key["baseline"]]
        verify(all(r[k]==control[k] for k in ("분할 ID","삭제 요청 ID","장비","CUDA","PyTorch")), "shared controls")
    return {"single_winner":by_key[selection["single_winner"]], "pair_winner":by_key[selection["pair_winner"]],
            "overall_winner":by_key[selection["winner"]], "pair_to_parent_comparisons":len(expected_comparisons)}


def main():
    install="--install-pairs" in sys.argv
    paired=install or (REPORT/"pairs/tables.json").is_file()
    folder=REPORT/"pairs" if paired else REPORT
    target=ROOT/"tmp/pair_workbook/pairs_staged.xlsx" if install else XLSX
    data=json.loads((folder/"tables.json").read_bytes())
    groups=64 if paired else 48
    if paired:
        original=json.loads((REPORT/"tables.json").read_bytes())
        for key,old in original.items():
            verify(data[key]["headers"]==old["headers"] and data[key]["rows"][:len(old["rows"])]==old["rows"],
                   "unchanged single-factor records: "+key)
        verify_native_tables(target,data)
    book=load_workbook(target,read_only=True,data_only=True)
    verify(book.sheetnames==["비교 요약",*SHEETS.values()],"worksheet order")
    records={}
    for code,name in SHEETS.items():
        want=data[code]
        iterator=book[name].iter_rows(min_row=4,values_only=True)
        verify(list(next(iterator))==want["headers"],f"column names: {name}")
        n=0
        for n,(actual,expected) in enumerate(zip(iterator,want["rows"],strict=True),1):
            verify(len(actual)==len(expected) and all(equivalent(a,b) for a,b in zip(expected,actual)),f"{name} row {n}")
        records[code]=[dict(zip(want["headers"],r)) for r in want["rows"]]
    a,b,cost,c=(records[k] for k in ("A","B","B-2","C"))
    checks={"A":len(a),"B":len(b),"B-2":len(cost),"C":len(c),"epochs":len(records["epochs"]),"timeline":len(records["timeline"])}
    verify([checks[k] for k in ("A","B","B-2","C","timeline")]==[groups,groups*20,groups,groups*16,groups*20],"template coverage")
    verify(len(set(r["Base 모델 ID"] for r in a))==groups and len({r["실험 그룹 ID"] for r in cost})==groups,"distinct models/groups")
    verify(len({r["평가 실험 ID"] for r in b})==groups*10,"evaluation IDs and two prediction kinds")
    verify(Counter(r["Reference 정책"] for r in b)=={"paired_original":groups*16,"paired_finetuned":groups*4},"reference coverage")
    verify(all(r["상태"]=="PASS" and r["실행 모드"]=="research" for r in cost),"verified research rows")
    j={(r["조건"],r["후보"],r["시점"],r["방법"],r["예측 기준"],r["Reference 정책"]):r for r in b}
    verify(len(j)==len(b),"unique comparison keys")
    for r in b:
        if r["방법"]=="M1" and r["예측 기준"]=="CNN":
            original=j[r["조건"],r["후보"],r["시점"],"M0","CNN","paired_original"]
            for col in ("Forget Acc","Retain Acc","Test Acc","Forget Loss","Forget Gap","MIA AUC"):
                verify(equivalent(original[col],r[col]),"M1 must preserve CNN")
        if r["방법"]=="M2": verify(r["Grad Update"]==50,"M2 updates")
        if r["방법"]=="M3":
            # collect.py checks each probability against atol=1e-6, rtol=1e-5.
            verify(0<=r["최대 확률차"]<=1e-6+1e-5 and r["Rollback 일치"]=="일치","M3/Reference")
            verify(r["Grad Update"]==(200 if r["시점"]=="Early" else 40),"M3 updates")
    for line in book["비교 요약"].iter_rows(min_row=5,max_row=4+groups//8,values_only=True):
        name=line[0]
        match=[r for r in b if r["후보"]==name and r["방법"]=="M2" and r["예측 기준"]=="CNN" and r["Reference 정책"]=="paired_original"]
        verify(len(match)==16 and equivalent(fmean(r["Test Acc"] for r in match),line[4]),"summary accuracy")
        verify(equivalent(fmean(r["Forget Gap"] for r in match),line[6]),"summary gap")
    pdf=PdfReader(PDF)
    texts=[page.extract_text() for page in pdf.pages]
    verify(len(texts)==8 and all(f"{i} / 8" in text for i,text in enumerate(texts,1)),"PDF pages")
    for number,phrase in ((1,"다섯 항목"),(2,"표 A"),(3,"표 B"),(4,"표 B"),(5,"표 B-2"),(6,"표 C"),(7,"항목별"),(8,"팀 화면")):
        verify(phrase in texts[number-1],f"PDF heading {number}")
    pilot=next(r for r in a if r["조건"]=="cifar10_seed21_S1" and r["선택 여부"]=="선택")
    verify(pilot["후보"] in texts[0] and f"{pilot['Val Acc']*100:.2f}%" in texts[0],"PDF selected validation accuracy")
    receipt={"status":"PASS","rows":checks,"pdf_pages":len(texts),"xlsx_sha256":sha(target),"pdf_sha256":sha(PDF),
             "primary_B_rows":groups*16,"paired_finetuned_B_rows":groups*4,"model_profile_groups":groups,
             "maximum_M3_probability_difference":max(r["최대 확률차"] for r in b if r["방법"]=="M3")}
    if paired:
        pair_root=ROOT/"results/pairs"
        protocol=json.loads((pair_root/"protocol.json").read_bytes())
        selection=json.loads((pair_root/"validation_selection.json").read_bytes())
        receipt.update(verify_pair_summary(book,records,selection,protocol))
        receipt.update({"workbook_tables":"pairs/tables.json","pdf_scope":"original five single-factor candidates",
                        "original_model_profile_groups":48,"new_pair_model_profile_groups":16})
    book.close()
    receipt_path=REPORT/"report_verification.json"
    if install:
        previous=json.loads(receipt_path.read_bytes())
        verify(sha(XLSX) in {previous["xlsx_sha256"],receipt["xlsx_sha256"]},"the current workbook was independently modified")
        os.replace(target,XLSX)
    temporary=receipt_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    os.replace(temporary,receipt_path)
    print(receipt)


if __name__=="__main__":
    main()
