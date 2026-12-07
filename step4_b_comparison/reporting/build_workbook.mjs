import fs from "node:fs/promises";
import { existsSync } from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const previewOnly = process.argv.includes("--preview");
const pairsFolder = path.join(root, "report", "pairs");
const pairMode = !previewOnly && (process.argv.includes("--pairs") || existsSync(path.join(pairsFolder, "tables.json")));
const here = previewOnly ? path.join(root, "tmp", "table_preview") : (pairMode ? pairsFolder : path.join(root, "report"));
const dest = previewOnly ? here : path.join(root, "..", "outputs", "step4_b_comparison");
await fs.mkdir(dest, { recursive: true });
const { dir } = path.parse(process.execPath);
const bundledModules = path.resolve(dir, "..", "node_modules");
const requireBundled = createRequire(path.join(bundledModules, "_workbook_.cjs"));
const { Workbook, SpreadsheetFile } = await import(pathToFileURL(requireBundled.resolve("@oai/artifact-tool")).href);
const input = JSON.parse(await fs.readFile(path.join(here, "tables.json"), "utf8"));
const readPairRecord = async name => JSON.parse(await fs.readFile(path.join(root,"results","pairs",name+".json"),"utf8"));
const protocol = pairMode ? await readPairRecord("protocol") : null;
const selection = pairMode ? await readPairRecord("validation_selection") : null;
const wb = Workbook.create();
const navy = "#213756", blue = "#21538B", gray = "#485A6E", light = "#EAF0F6";
const sheets = { A:"표 A CNN 학습", B:"표 B 삭제 결과", "B-2":"표 B-2 실험 비용", C:"표 C 클래스별", epochs:"에포크별 학습", timeline:"시점별 Gap" };
const notes = {
  A:"Val·Test는 저장된 Base CNN의 정확도입니다. 선택은 CIFAR-10 · seed 21 · S1의 Val Acc, 동률이면 Val Loss 순입니다. Test는 보고용입니다.",
  B:"paired_original은 M0~M3 공통 기준, paired_finetuned는 M2 보조 비교입니다. 결합 MIA는 같은 표본에 대한 보조값입니다. B3 전용 칸과 해당하지 않는 비용은 비워 두었습니다.",
  "B-2":"한 행은 모델·데이터 조건 한 건입니다. 이력 학습에는 두 Original과 두 Reference가 들어갑니다. 평가 시간은 예측과 지표 계산의 합입니다. MB는 1,000,000 bytes입니다.",
  C:"CIFAR-10의 0~9는 airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck입니다. SVHN은 숫자 0~9입니다. 클래스별 열은 Public Test 정확도입니다.",
  epochs:"학습 데이터와 Validation은 매 에포크 증강 없이 평가했습니다. 선택 에포크는 실제로 다음 단계에 전달한 가중치입니다.",
  timeline:"각 Step의 Original과 같은 Step의 R_early 또는 R_late를 비교합니다. 모델은 Early/Late마다 같은 Base에서 시작합니다."
};
if (pairMode) {
  notes.A="CIFAR-10 · seed 21 · S1의 Val Acc, 동률이면 Val Loss로 선택했습니다. ‘선택’은 단일 1위, ‘조합 1위·2위’는 두 항목 조합의 순위입니다. Test는 보고용입니다.";
  notes["B-2"]+=" 단일과 조합의 측정일이 다릅니다.";
}
const alphabet = i => { let s=""; for (i++; i; i=Math.floor((i-1)/26)) s=String.fromCharCode(65+(i-1)%26)+s; return s; };
const summary = wb.worksheets.add("비교 요약");
const tabs = {};
for (const [key,name] of Object.entries(sheets)) tabs[key]=wb.worksheets.add(name);

function heading(sheet, title, note, width) {
  sheet.showGridLines = false;
  const main=sheet.getRangeByIndexes(0,0,1,width); main.merge();
  main.values=[[title]];
  main.format.fill=navy; main.format.font={name:"Malgun Gothic",size:16,bold:true,color:"#FFFFFF"};
  main.format.rowHeight=36; main.format.verticalAlignment="center";
  const sub=sheet.getRangeByIndexes(1,0,1,width); sub.merge(); sub.values=[[note]];
  sub.format.fill=light; sub.format.font={name:"Malgun Gothic",size:10,color:gray};
  sub.format.rowHeight=31; sub.format.verticalAlignment="center"; sub.format.wrapText=true;
}
function formatHeader(row) {
  row.format.fill=blue; row.format.font={name:"Malgun Gothic",size:10,bold:true,color:"#FFFFFF"};
  row.format.rowHeight=29; row.format.verticalAlignment="center"; row.format.wrapText=true;
}
function formatFor(h) {
  if (/Acc$|^\d$|매크로 평균/.test(h)) return "0.00%";
  if (/Gap|AUC|Loss|거리 Δ/.test(h)) return "0.0000;[Red]-0.0000;0.0000";
  if (/\(pp\)|\(초|\(MB\)/.test(h)) return "0.00;[Red]-0.00;0.00";
  if (/파라미터|업데이트|Grad Update|bytes|에포크|시드/.test(h)) return "#,##0";
  return null;
}
function colWidth(h) {
  if (pairMode && h==="후보") return 196;
  if (h.includes("SHA256") || h.includes("해시")) return 470;
  if (h==="검증 리포트") return 540;
  if (h==="바꾼 설정" || h==="변경 근거") return 510;
  if (h.includes(" ID")) return /분할|삭제 요청/.test(h)?205:337;
  if (h.includes("개선·악화")) return 260;
  if (h==="조건") return 155;
  if (h==="Reference 정책" || h==="FT 설정" || h==="장비") return 201;
  if (h==="최저 클래스") return 132;
  return Math.max(78,Math.min(206,Array.from(h).reduce((n,c)=>n+(c.charCodeAt(0)>255?13:7),24)));
}
for (const [key, data] of Object.entries(input)) {
  const sheet=tabs[key], w=data.headers.length, n=data.rows.length;
  heading(sheet,sheets[key],notes[key],Math.min(9,w));
  const area=sheet.getRangeByIndexes(3,0,n+1,w);
  area.values=[data.headers,...data.rows];
  area.format.font={name:"Malgun Gothic",size:10,color:navy};
  const table=sheet.tables.add(area.address.split("!").pop(),true,"Data"+key.replace("-",""));
  table.style="TableStyleLight9";
  formatHeader(sheet.getRangeByIndexes(3,0,1,w));
  sheet.getRangeByIndexes(4,0,n,w).format.rowHeight=19;
  for (const [i,h] of data.headers.entries()) {
    const col=sheet.getRangeByIndexes(3,i,n+1,1); col.format.columnWidthPx=colWidth(h);
    const fmt=formatFor(h);
    if (fmt) sheet.getRangeByIndexes(4,i,n,1).setNumberFormat(fmt);
  }
  if (pairMode && key==="A") {
    const pairNames = new Set(Object.values(protocol.pairs).map(recipe=>recipe.name));
    for (const [i,row] of data.rows.entries()) {
      if (!pairNames.has(row[data.headers.indexOf("후보")])) continue;
      sheet.getRangeByIndexes(i+4,0,1,w).format.rowHeight=38;
      for (const h of ["바꾼 설정","변경 근거"])
        sheet.getRangeByIndexes(i+4,data.headers.indexOf(h),1,1).format.wrapText=true;
    }
  }
  sheet.freezePanes.freezeRows(4);
}

const names=[...new Set(input.A.rows.map(r=>r[input.A.headers.indexOf("후보")]))];
const headers=["후보","선택","대표 Val Acc","전체 Val Acc","M2 Test Acc","B1 대비(pp)","M2 Forget Gap","M2 MIA AUC","Base 학습(초)"];
heading(summary,"B. 모델 개선 비교","대표 조건은 CIFAR-10 · seed 21 · S1입니다. 전체 평균은 데이터 조건에 같은 가중치를 주었습니다. M2는 Early/Late, CNN 단독, 기본 Reference 기준입니다.",9);
summary.getRange("A4:I4").values=[headers]; formatHeader(summary.getRange("A4:I4"));
function by(key, criteria) {
  const t=input[key]; return t.rows.map((r,i)=>({r,i})).filter(({r})=>Object.entries(criteria).every(([k,v])=>r[t.headers.indexOf(k)]===v)).map(x=>x.i);
}
function calc(key,field,indices) {
  const col=alphabet(input[key].headers.indexOf(field));
  const refs=indices.map(i=>"'"+sheets[key]+"'!"+col+(i+5));
  if (!refs.length) throw Error("Missing sources "+key+" "+field);
  return refs.length===1?"="+refs[0]:"=AVERAGE("+refs.join(",")+")";
}
for (const [i,name] of names.entries()) {
  const row=5+i, all=by("A",{"후보":name}), pilot=by("A",{"후보":name,"조건":"cifar10_seed21_S1"});
  const m2=by("B",{"후보":name,"방법":"M2","예측 기준":"CNN","Reference 정책":"paired_original"});
  const values=[name,input.A.rows[pilot[0]][input.A.headers.indexOf("선택 여부")]];
  summary.getRange("A"+row+":B"+row).values=[values];
  summary.getRange("C"+row+":I"+row).formulas=[[
    calc("A","Val Acc",pilot),calc("A","Val Acc",all),calc("B","Test Acc",m2),"=100*(E"+row+"-$E$5)",
    calc("B","Forget Gap",m2),calc("B","MIA AUC",m2),calc("A","Base 학습(초)",all)
  ]];
  if (values[1]==="선택" || values[1]==="조합 1위") summary.getRange("A"+row+":I"+row).format.fill="#D9EEE6";
}
const widths = pairMode ? [196,126,118,120,126,132,149,138,136] : [150,83,114,119,122,123,138,125,133];
for (const [i,width] of widths.entries())
  summary.getRangeByIndexes(3,i,names.length+1,1).format.columnWidthPx=width;
const last=4+names.length;
summary.getRange("A5:I"+last).format.font={name:"Malgun Gothic",size:11,color:navy};
summary.getRange("A5:I"+last).format.rowHeight=29;
summary.getRange("C5:E"+last).setNumberFormat("0.00%");
summary.getRange("F5:F"+last).setNumberFormat("+0.00;-0.00;0.00");
summary.getRange("G5:H"+last).setNumberFormat("0.0000");
summary.getRange("I5:I"+last).setNumberFormat("0.00");
const reading=[
  ["표 A","바꾼 설정, 학습·검증 곡선의 선택 에포크, 최초 학습 시간과 체크포인트를 확인할 수 있습니다."],
  ["표 B","방법과 예측 기준을 같게 두고 비교하세요. Forget Gap은 작을수록, Gap 감소(M0 대비)는 클수록 좋습니다."],
  ["표 B-2","한 실험의 두 Original과 두 Reference 학습 비용, 메모리 처리, 예측·평가와 저장 비용을 담았습니다."],
  ["표 C","클래스 번호별 Public Test 정확도와 가장 낮은 클래스를 기록했습니다."],
  ["비교 기준","MIA는 0.5에 가까울수록 구분이 어렵습니다. Forget 정확도는 해당 Reference와의 차이를 함께 보세요."],
  ["실행 기록","평가 실험 ID · 비교 그룹 ID · Base 모델 ID · 분할 ID · 삭제 요청 ID로 저장 결과를 찾을 수 있습니다."]
];
let readingStart=last+3;
let deltaStart=0;
let deltaCount=0;
if (pairMode) {
  const keys=["baseline",...protocol.candidate_order];
  if (keys.length!==names.length) throw new Error("Candidate catalog differs from workbook");
  const display=new Map(keys.map((key,i)=>[key,names[i]]));
  const position=new Map(names.map((name,i)=>[name,5+i]));
  const parentRows=Object.values(protocol.pairs).flatMap(pair=>
    pair.parents.map(parent=>[pair.name,display.get(parent)]));
  const titleRow=last+2, headerRow=titleRow+1;
  const title=summary.getRange("A"+titleRow+":I"+titleRow);
  title.merge(); title.values=[["두 항목 조합과 각 단일 항목의 차이   ·   Δ = 조합 − 단일"]];
  title.format.fill=navy; title.format.font={name:"Malgun Gothic",size:11,bold:true,color:"#FFFFFF"};
  title.format.rowHeight=25; title.format.verticalAlignment="center";
  const band=summary.getRange("A"+headerRow+":I"+headerRow);
  band.values=[["조합","비교 단일 항목","대표 Val Δ(%p)","전체 Val Δ(%p)","M2 Test Δ(%p)","M2 Retain Δ(%p)","M2 Forget Gap Δ","M2 MIA 거리 Δ","Base 학습 Δ(초)"]];
  formatHeader(band);
  deltaStart=headerRow+1; deltaCount=parentRows.length;
  function m2Average(name,field) {
    return calc("B",field,by("B",{"후보":name,"방법":"M2","예측 기준":"CNN","Reference 정책":"paired_original"})).slice(1);
  }
  for (const [i,[pair,parent]] of parentRows.entries()) {
    const p=position.get(pair), s=position.get(parent), r=deltaStart+i;
    if (!p || !s) throw new Error("Missing recorded parent for "+pair);
    summary.getRange("A"+r+":B"+r).values=[[pair,parent]];
    const delta=col=>"=100*("+col+p+"-"+col+s+")";
    summary.getRange("C"+r+":I"+r).formulas=[[
      delta("C"),delta("D"),delta("E"),"=100*("+m2Average(pair,"Retain Acc")+"-"+m2Average(parent,"Retain Acc")+")",
      "=G"+p+"-G"+s,"="+m2Average(pair,"MIA 거리 Δ")+"-"+m2Average(parent,"MIA 거리 Δ"),"=I"+p+"-I"+s
    ]];
    summary.getRange("A"+r+":I"+r).format.rowHeight=25;
    summary.getRange("A"+r+":I"+r).format.font={name:"Malgun Gothic",size:10,color:navy};
    summary.getRange("C"+r+":F"+r).setNumberFormat("+0.00;-0.00;0.00");
    summary.getRange("G"+r+":H"+r).setNumberFormat("+0.0000;-0.0000;0.0000");
    summary.getRange("I"+r).setNumberFormat("+0.00;-0.00;0.00");
  }
  const datasetTitleRow=deltaStart+deltaCount+1, datasetHeaderRow=datasetTitleRow+1;
  const datasetTitle=summary.getRange("A"+datasetTitleRow+":I"+datasetTitleRow);
  datasetTitle.merge(); datasetTitle.values=[["데이터셋별 조합 결과   ·   시드 21·42 및 S1·S2 평균, M2는 Early·Late 포함"]];
  datasetTitle.format.fill=navy; datasetTitle.format.font={name:"Malgun Gothic",size:11,bold:true,color:"#FFFFFF"};
  datasetTitle.format.rowHeight=25; datasetTitle.format.verticalAlignment="center";
  const datasetHeader=summary.getRange("A"+datasetHeaderRow+":I"+datasetHeaderRow);
  datasetHeader.values=[["조합","데이터셋","Base Val Acc","M2 Test Acc","B1 대비(%p)","채널 단독 대비(%p)","M2 Forget Gap","M2 MIA AUC","Base 학습(초)"]];
  formatHeader(datasetHeader);
  let r=datasetHeaderRow;
  for (const pair of Object.values(protocol.pairs)) {
    for (const dataset of ["CIFAR-10","SVHN"]) {
      r++;
      const m2rows=name=>by("B",{"후보":name,"데이터셋":dataset,"방법":"M2","예측 기준":"CNN","Reference 정책":"paired_original"});
      const base=by("A",{"후보":pair.name,"데이터셋":dataset}), m2=m2rows(pair.name);
      if (base.length!==4 || m2.length!==8) throw new Error("Incomplete dataset comparison for "+pair.name);
      summary.getRange("A"+r+":B"+r).values=[[pair.name,dataset]];
      const deltaVs=name=>"=100*(D"+r+"-"+calc("B","Test Acc",m2rows(name)).slice(1)+")";
      summary.getRange("C"+r+":I"+r).formulas=[[
        calc("A","Val Acc",base),calc("B","Test Acc",m2),deltaVs(display.get("baseline")),deltaVs(display.get("wide")),
        calc("B","Forget Gap",m2),calc("B","MIA AUC",m2),calc("A","Base 학습(초)",base)
      ]];
      const area=summary.getRange("A"+r+":I"+r);
      area.format.rowHeight=25; area.format.font={name:"Malgun Gothic",size:10,color:navy};
      summary.getRange("C"+r+":D"+r).setNumberFormat("0.00%");
      summary.getRange("E"+r+":F"+r).setNumberFormat("+0.00;-0.00;0.00");
      summary.getRange("G"+r+":H"+r).setNumberFormat("0.0000");
      summary.getRange("I"+r).setNumberFormat("0.00");
    }
  }
  readingStart=r+2;
  reading.unshift(["전체 B2 선택",display.get(selection.winner)+"  ·  대표 조건 Val Acc로 선택. ‘선택’은 기존 단일 1위, ‘조합 1위’는 두 조합 중 1위입니다."],
    ["조합 비교","가중치 감쇠 단독은 Regularization입니다. MIA 거리는 조건별 |AUC−0.5|의 평균입니다. Gap·MIA 거리·시간의 음수 차이는 감소를 뜻합니다."],
    ["시간 비교","단일 항목과 조합의 시간은 같은 RTX 5070 Ti에서 다른 날 측정했습니다. 시간 차이에는 실행 시점에 따른 변동이 포함될 수 있습니다."]);
}
for (const [i,[label,detail]] of reading.entries()) {
  const r=readingStart+i;
  summary.getRange("A"+r).values=[[label]];
  const span=summary.getRange("B"+r+":I"+r);span.merge();span.values=[[detail]];
  summary.getRange("A"+r+":I"+r).format.font={name:"Malgun Gothic",size:10,color:gray};
  summary.getRange("A"+r).format.font={name:"Malgun Gothic",size:10,bold:true,color:blue};
  summary.getRange("A"+r+":I"+r).format.rowHeight=24;
}
summary.freezePanes.freezeRows(4);
wb.recalculate();
const numbers=summary.getRange("C5:I"+last).values;
if (!numbers.every(r=>r.every(v=>typeof v==="number" && Number.isFinite(v)))) throw Error("Summary formula calculation failed: "+JSON.stringify(numbers));
if (pairMode && !summary.getRangeByIndexes(deltaStart-1,2,deltaCount,7).values.every(
  r=>r.every(v=>typeof v==="number" && Number.isFinite(v)))) throw new Error("Pair differences must be numeric");
for (const [i,name] of names.entries()) {
  const t=input.B;const indexes=by("B",{"후보":name,"방법":"M2","예측 기준":"CNN","Reference 정책":"paired_original"});
  const expected=indexes.reduce((s,j)=>s+t.rows[j][t.headers.indexOf("Test Acc")],0)/indexes.length;
  if (Math.abs(numbers[i][2]-expected)>1e-11) throw Error("M2 average mismatch: "+name);
}
const check = await wb.inspect({kind:"table",sheetId:summary.name,range:"A4:I"+last,tableMaxRows:8,tableMaxCols:9,maxChars:400});
console.log(check.ndjson);
const scratch=path.join(root,"tmp",pairMode?"pair_workbook":"pdfs");
await fs.mkdir(scratch,{recursive:true});
const png=await wb.render({sheetName:summary.name,range:"A1:I"+(readingStart+reading.length-1+Number(pairMode)),scale:1,format:"png"});
await fs.writeFile(path.join(scratch,pairMode?"workbook_pairs.png":previewOnly?"workbook_pilot.png":"workbook_summary.png"),new Uint8Array(await png.arrayBuffer()));
if (pairMode) {
  const inspected=await wb.inspect({kind:"match",searchTerm:"#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",
    options:{useRegex:true,maxResults:10},summary:"Workbook formula errors"});
  console.log(inspected.ndjson);
  const chunks=Object.entries(input);
  for (const [key,table] of chunks) {
    const row=5+table.rows.findIndex(r=>r[table.headers.indexOf("후보")]===Object.values(protocol.pairs)[0].name);
    const image=await wb.render({sheetName:sheets[key],range:"A"+row+":L"+(row+2),scale:1,format:"png"});
    await fs.writeFile(path.join(scratch,"pair_detail_"+key+".png"),new Uint8Array(await image.arrayBuffer()));
  }
}
const out=await SpreadsheetFile.exportXlsx(wb);
const file=path.join(dest,previewOnly?"pilot_layout.xlsx":"B_STEP4_B_전체실험기록.xlsx");
const staged=path.join(scratch,pairMode?"pairs_staged.xlsx":previewOnly?"pilot_export.xlsx":"verified_tables.xlsx");
await out.save(staged);
if (pairMode) {
  console.log("Staged for verification: "+staged);
} else {
  await fs.copyFile(staged,file);
  console.log(file);
}
