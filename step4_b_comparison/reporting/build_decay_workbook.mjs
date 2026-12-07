import fs from "node:fs/promises";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const preview = process.argv.includes("--preview");
const inputs = path.join(root, "report", "decay_pairs", preview ? "preview" : "");
const data = JSON.parse(await fs.readFile(path.join(inputs, "tables.json"), "utf8"));
const scratch = path.join(root, "tmp", "decay_sheet");
const target = preview ? path.join(scratch, "preview") : scratch;
await fs.mkdir(target, { recursive: true });
const bundledModules = path.resolve(path.dirname(process.execPath), "..", "node_modules");
const requireBundled = createRequire(path.join(bundledModules, "workbook.cjs"));
const { Workbook, SpreadsheetFile } = await import(pathToFileURL(requireBundled.resolve("@oai/artifact-tool")).href);

const wb = Workbook.create();
const summary = wb.worksheets.add("비교 요약");
const tabs = {
  A: ["표 A CNN 학습", "대표 검증 순위는 CIFAR-10·시드 21·S1의 Base Val Acc, 동률이면 Val Loss 순서입니다. 실행 에포크와 채택한 가중치의 에포크를 함께 기록했습니다."],
  B: ["표 B 삭제 결과", "같은 조건·시점·방법·예측 기준·Reference 정책의 감쇠 단독과 비교합니다. M0~M3 공통 비교는 paired_original, 같은 FT를 받은 Reference와의 M2 보조 비교는 paired_finetuned입니다."],
  "B-2": ["표 B-2 실험 비용", "한 행은 하나의 모델·데이터 조건입니다. Original과 Reference의 학습 시간, 메모리 처리, 예측·평가, 체크포인트 용량을 기록했습니다. MB는 1,000,000바이트입니다."],
  C: ["표 C 클래스별", "Public Test 클래스별 정확도입니다. CIFAR-10의 0~9는 airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck이며 SVHN은 숫자 0~9입니다."],
  epochs: ["에포크별 학습", "학습·검증 성능은 매 에포크 끝에 증강 없이 측정했습니다. 선택 에포크는 이후 Early·Late 학습에 전달한 가중치입니다."],
  timeline: ["시점별 Gap", "같은 시점의 Original과 대응 Reference의 Prediction Gap입니다. 학습 시점은 Early와 Late, 업데이트는 0·40·100·160·200입니다."],
};
const navy = "#213756", blue = "#21538B", pale = "#EAF0F6", ink = "#304358";
const font = (size, color = ink, bold = false) => ({ name: "Malgun Gothic", size, color, bold });
const width = [220, 136, 126, 128, 124, 131, 142, 128, 123];
const pct = "0.00%";
const num4 = "0.0000";
const signed2 = "+0.00;-0.00;0.00";
const signed4 = "+0.0000;-0.0000;0.0000";
const names = data.labels;
const allKeys = Object.keys(names);
const label = key => names[key];
const title = (sheet, row, text, w, isMain = false) => {
  const area = sheet.getRangeByIndexes(row - 1, 0, 1, w);
  area.merge();
  area.values = [[text]];
  area.format.fill = navy;
  area.format.font = font(isMain ? 16 : 11, "#FFFFFF", true);
  area.format.rowHeight = isMain ? 35 : 25;
  area.format.verticalAlignment = "center";
};
const note = (sheet, row, text, w) => {
  const area = sheet.getRangeByIndexes(row - 1, 0, 1, w);
  area.merge();
  area.values = [[text]];
  area.format.fill = pale;
  area.format.font = font(10);
  area.format.rowHeight = 31;
  area.format.wrapText = true;
  area.format.verticalAlignment = "center";
};
const styleHeader = area => {
  area.format.fill = blue;
  area.format.font = font(10, "#FFFFFF", true);
  area.format.rowHeight = 31;
  area.format.verticalAlignment = "center";
  area.format.wrapText = true;
};
const header = (sheet, row, fields) => {
  const range = sheet.getRangeByIndexes(row - 1, 0, 1, fields.length);
  range.values = [fields];
  styleHeader(range);
};
function letter(n) {
  let out = "";
  for (n++; n > 0; n = Math.floor((n - 1) / 26)) out = String.fromCharCode(65 + (n - 1) % 26) + out;
  return out;
}
function columnWidth(field) {
  if (field === "후보") return 209;
  if (field === "조건") return 159;
  if (field === "바꾼 설정" || field === "변경 근거") return 460;
  if (field.includes("해시") || field.includes("SHA256")) return 481;
  if (field.includes("검증 리포트")) return 590;
  if (field === "검증 절차") return 285;
  if (field.includes(" ID")) return /분할|삭제 요청/.test(field) ? 210 : 324;
  if (field.includes("개선·악화")) return 310;
  if (field.includes("기록 출처") || field === "MIA 종류" || field === "최저 클래스") return 154;
  if (field === "Reference 정책" || field === "FT 설정" || field === "장비") return 195;
  return Math.max(83, Math.min(220, Array.from(field).reduce((n,c) => n + (c.charCodeAt(0) > 127 ? 13 : 7), 24)));
}
function numberFormat(field) {
  if (/Acc$|^[0-9]$|매크로 평균|클래스 정확도/.test(field)) return pct;
  if (/최대 확률차/.test(field)) return "0.0E+00";
  if (/차이\(pp\)|\(%?pp\)|Acc−Reference/.test(field)) return signed2;
  if (/Gap|거리|AUC|Loss/.test(field)) return field.includes("Δ") ? signed4 : num4;
  if (/\(초|\(MB/.test(field)) return "0.00";
  if (/파라미터 수|업데이트|Grad Update|bytes|에포크|시드/.test(field) && !/동일|선택 에포크$/.test(field)) return "#,##0";
  return null;
}
const sheetObjects = {};
for (const [key, [name, description]] of Object.entries(tabs)) {
  const s = wb.worksheets.add(name);
  sheetObjects[key] = s;
  s.showGridLines = false;
  const { headers, rows } = data.tables[key];
  const n = rows.length;
  const w = headers.length;
  title(s, 1, name, Math.min(9,w), true);
  note(s, 2, description, Math.min(9,w));
  const area = s.getRangeByIndexes(3, 0, n + 1, w);
  area.values = [headers, ...rows];
  area.format.font = font(10);
  area.format.verticalAlignment = "center";
  const table = s.tables.add(area.address.split("!").at(-1), true, "Data" + key.replace("-",""));
  table.style = "TableStyleLight9";
  styleHeader(s.getRangeByIndexes(3,0,1,w));
  s.getRangeByIndexes(4,0,n,w).format.rowHeight = key === "A" ? 35 : 20;
  headers.forEach((h,i) => {
    s.getRangeByIndexes(3,i,n+1,1).format.columnWidthPx = columnWidth(h);
    const body = s.getRangeByIndexes(4,i,n,1);
    if (numberFormat(h)) body.setNumberFormat(numberFormat(h));
    if (key === "A" && ["바꾼 설정","변경 근거"].includes(h)) body.format.wrapText = true;
  });
  s.freezePanes.freezeRows(4);
}

function source(key, field) {
  const t = data.tables[key];
  const i = t.headers.indexOf(field);
  if (i < 0) throw new Error(key + " missing " + field);
  const col = letter(i);
  return "'" + tabs[key][0] + "'!$" + col + "$5:$" + col + "$" + (4 + t.rows.length);
}
function criteria(key, fields) {
  return Object.entries(fields).map(([h,v]) => source(key,h) + "," + v).join(",");
}
const average = (key, field, filters) => "AVERAGEIFS(" + source(key,field) + "," + criteria(key,filters) + ")";
const count = (key, filters) => "COUNTIFS(" + criteria(key,filters) + ")";
const primary = { "방법": '"M2"', "예측 기준": '"CNN"', "Reference 정책": '"paired_original"' };
function deletionTime(key, dataset, history) {
  const table=data.tables.B;
  const criteria={"후보":label(key),"데이터셋":dataset,"시점":history,"방법":"M2","예측 기준":"CNN","Reference 정책":"paired_original"};
  const checks=Object.entries(criteria).map(([h,v])=>[table.headers.indexOf(h),v]);
  const refs=[];
  const col=letter(table.headers.indexOf("삭제 작업(초)"));
  table.rows.forEach((row,i)=>{
    if (checks.every(([index,v])=>row[index]===v)) refs.push("'"+tabs.B[0]+"'!$"+col+"$"+(5+i));
  });
  if (!refs.length) throw Error("Missing M2 cost for "+key+" "+dataset+" "+history);
  return refs.length===1 ? refs[0] : "AVERAGE("+refs.join(",")+")";
}
const pilotFilter = '"' + data.pilot + '"';
const pos = key => 5 + allKeys.indexOf(key);
summary.showGridLines = false;
title(summary,1,"가중치 감쇠를 고정한 B 모델 개선 실험",9,true);
note(summary,2,"Base Adam의 가중치 감쇠는 모두 0.0001입니다. M2는 Early·Late, CNN, paired_original의 단순 평균입니다. 기본 미세조정은 Adam 0.0001, 50스텝입니다.",9);
width.forEach((w,i) => { summary.getRangeByIndexes(3,i,1,1).format.columnWidthPx = w; });
header(summary,4,["모델 설정","구분 · 검증 순위","대표 Val Acc","전체 Val Acc","M2 Test Acc","M2 Retain Acc","M2 Forget Gap","M2 MIA AUC","Base 학습(초)"]);
function bodyRow(r) {
  const area=summary.getRange("A"+r+":I"+r);
  area.format.font=font(10);
  area.format.rowHeight=25;
  area.format.verticalAlignment="center";
}
for (const key of allKeys) {
  const r=pos(key), selector={ "후보": "$A"+r };
  const tag=key==="weight_decay" ? "단독 기준" : (key==="wide_decay" ? "기존" : "신규")+" · "+(data.ranked.indexOf(key)+1)+"위";
  summary.getRange("A"+r+":B"+r).values=[[label(key),tag]];
  const m2={...selector,...primary};
  summary.getRange("C"+r+":I"+r).formulas=[[
    average("A","Val Acc",{...selector,"조건":pilotFilter}), average("A","Val Acc",selector),
    average("B","Test Acc",m2), average("B","Retain Acc",m2), average("B","Forget Gap",m2),
    average("B","MIA AUC",m2), average("A","Base 학습(초)",selector),
  ].map(x=>"="+x)];
  bodyRow(r);
  if (key===data.ranked[0]) summary.getRange("A"+r+":I"+r).format.fill="#D9EEE6";
  summary.getRange("C"+r+":F"+r).setNumberFormat(pct);
  summary.getRange("G"+r+":H"+r).setNumberFormat(num4);
  summary.getRange("I"+r).setNumberFormat("0.00");
}
note(summary,10,"대표 Val은 CIFAR-10·시드 21·S1입니다. 네 조합의 순위는 대표 Val 정확도, 동률이면 손실 순입니다. 전체 Val은 각 데이터 조건에 같은 비중을 주었습니다.",9);
summary.getRange("A11").values=[["신규 세 조합의 M2 결과"]];
const takeaway=summary.getRange("B11:I11");
takeaway.merge();
takeaway.formulas=[['="Test 정확도 최고  "&INDEX($A$7:$A$9,MATCH(MAX($E$7:$E$9),$E$7:$E$9,0))&" ("&TEXT(MAX($E$7:$E$9),"0.00%")&")     /     Forget Gap 최저  "&INDEX($A$7:$A$9,MATCH(MIN($G$7:$G$9),$G$7:$G$9,0))&" ("&TEXT(MIN($G$7:$G$9),"0.0000")&")"']];
bodyRow(11);
summary.getRange("A11").format.font=font(10,blue,true);

title(summary,12,"감쇠 단독 및 기존 채널 확대 조합과의 차이",9);
header(summary,13,["조합","비교 기준","대표 Val Δ(%p)","전체 Val Δ(%p)","M2 Test Δ(%p)","M2 Retain Δ(%p)","Forget Gap Δ","MIA 거리 Δ","Base 학습 Δ(초)"]);
const contrasts=[...allKeys.slice(1).map(k=>[k,"weight_decay"]),...allKeys.slice(2).map(k=>[k,"wide_decay"])];
let row=14;
for (const [k,ref] of contrasts) {
  const r=row++, a=pos(k), b=pos(ref);
  summary.getRange("A"+r+":B"+r).values=[[label(k),ref==="weight_decay"?"감쇠 단독":"감쇠 + 채널 확대"]];
  const diff=c=>"100*("+c+a+"-"+c+b+")";
  const dist=n=>average("B","MIA 거리",{"후보":"$A$"+n,...primary});
  summary.getRange("C"+r+":I"+r).formulas=[[
    diff("C"),diff("D"),diff("E"),diff("F"),"G"+a+"-G"+b,dist(a)+"-"+dist(b),"I"+a+"-I"+b,
  ].map(x=>"="+x)];
  bodyRow(r);
  summary.getRange("C"+r+":F"+r).setNumberFormat(signed2);
  summary.getRange("G"+r+":H"+r).setNumberFormat(signed4);
  summary.getRange("I"+r).setNumberFormat(signed2);
}
note(summary,21,"차이는 왼쪽 조합에서 비교 기준을 뺀 값입니다. Forget Gap과 MIA 거리(|AUC−0.5|)는 작을수록 좋습니다. MIA 거리는 조건·시점별로 계산한 뒤 평균했습니다.",9);
title(summary,23,"데이터셋과 학습 시점별 M2 성능",9);
header(summary,24,["모델 설정","데이터셋","학습 시점","Test Acc","Retain Acc","Forget Acc","Forget Gap","MIA AUC","삭제 작업(초)"]);
row=25;
const datasets=[...new Set(data.tables.A.rows.map(r=>r[data.tables.A.headers.indexOf("데이터셋")]))];
for (const key of allKeys) {
  for (const dataset of datasets) {
    for (const history of ["Early","Late"]) {
      const r=row++;
      summary.getRange("A"+r+":C"+r).values=[[label(key),dataset,history]];
      const filters={...primary,"후보":"$A"+r,"데이터셋":"$B"+r,"시점":"$C"+r};
      const rates=["Test Acc","Retain Acc","Forget Acc","Forget Gap","MIA AUC"].map(h=>"="+average("B",h,filters));
      summary.getRange("D"+r+":I"+r).formulas=[[...rates,"="+deletionTime(key,dataset,history)]];
      bodyRow(r);
      summary.getRange("D"+r+":F"+r).setNumberFormat(pct);
      summary.getRange("G"+r+":H"+r).setNumberFormat(num4);
      summary.getRange("I"+r).setNumberFormat("0.00");
    }
  }
}
row++;
title(summary,row++,"검증손실이 커져서 중단된 경우",9);
header(summary,row++,["모델 설정","전체 조건 수","5에포크 전 종료","1~4에포크 채택","단독과 가중치 동일"]);
const stopRow=row++;
summary.getRange("A"+stopRow).values=[[label("decay_stop")]];
const stop={"후보":"$A"+stopRow};
summary.getRange("B"+stopRow+":E"+stopRow).formulas=[[
  count("A",stop),count("A",{...stop,"실행 에포크":'"<5"'}),count("A",{...stop,"선택 에포크":'"<5"'}),
  count("A",{...stop,"감쇠 단독과 가중치 동일(중단 후보)":'"일치"'}),
].map(x=>"="+x)];
bodyRow(stopRow);
note(summary,row++,"기본 CNN은 최대 5에포크로 설정했습니다. 매 에포크가 끝날 때 검증 손실이 이전 최솟값보다 낮아지지 않으면 학습을 멈추고, 검증 손실이 가장 낮았던 에포크의 가중치를 복원했습니다.",9);
const baseTable = data.tables.A;
const restoredCases = baseTable.rows
  .map(values => Object.fromEntries(baseTable.headers.map((field, i) => [field, values[i]])))
  .filter(record => record["후보"] === label("decay_stop") && record["선택 에포크"] < record["실행 에포크"])
  .sort((left, right) => left["실행 에포크"] - right["실행 에포크"]);
if (restoredCases.length) {
  summary.getRangeByIndexes(row - 1, 2, restoredCases.length + 1, 2).format.horizontalAlignment = "center";
  header(summary, row++, ["학습 결과", "데이터셋", "시드", "시나리오", "실행 에포크", "선택 에포크", "선택 시 검증 손실", "마지막 검증 손실", "검증 손실 증가량"]);
}
for (const record of restoredCases) {
  const r = row++;
  const filters = {"후보": "$A$"+stopRow, "데이터셋": "$B"+r, "시드": "$C"+r, "시나리오": "$D"+r};
  summary.getRange("B"+r+":D"+r).values = [[record["데이터셋"], record["시드"], record["시나리오"]]];
  summary.getRange("A"+r).formulas = [['=IF(E'+r+'<5,"조기 종료","5에포크 완료 후 복원")']];
  summary.getRange("E"+r+":I"+r).formulas = [[
    "="+average("A","실행 에포크",filters),
    "="+average("A","선택 에포크",filters),
    "="+average("epochs","Val Loss",{...filters,"에포크":"$F"+r}),
    "="+average("epochs","Val Loss",{...filters,"에포크":"$E"+r}),
    "=H"+r+"-G"+r,
  ]];
  bodyRow(r);
  summary.getRange("E"+r+":F"+r).setNumberFormat("0");
  summary.getRange("G"+r+":H"+r).setNumberFormat(num4);
  summary.getRange("I"+r).setNumberFormat(signed4);
}
summary.freezePanes.freezeRows(4);
wb.recalculate();
for (const [start,end] of [["C5","I9"],["C14","I20"],["D25","I"+(24+allKeys.length*datasets.length*2)],["B"+stopRow,"E"+stopRow]]) {
  const vals=summary.getRange(start+":"+end).values;
  if (!vals.flat().every(n=>typeof n==="number" && Number.isFinite(n))) {
    const bad=vals.findIndex(r=>r.some(n=>typeof n!=="number" || !Number.isFinite(n)));
    throw Error("Summary formula failed at "+start+":"+end+"; row offset "+bad+" "+JSON.stringify(vals[bad]));
  }
}
async function render(name,range,filename,scale=1) {
  const png=await wb.render({sheetName:name,range,scale,format:"png"});
  await fs.writeFile(path.join(target,filename+".png"),new Uint8Array(await png.arrayBuffer()));
}
await render(summary.name,"A1:I21","summary");
await render(summary.name,"A23:I"+(row-1),"groups");
for (const [key,s] of Object.entries(sheetObjects)) {
  await render(s.name,"A1:I7","detail_"+key);
}
const workbook=await SpreadsheetFile.exportXlsx(wb);
await workbook.save(path.join(target,"staged.xlsx"));
console.log("Saved",path.join(target,"staged.xlsx"),"profiles",data.profiles.length);
