import fs from "node:fs/promises";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const modules = path.resolve(path.dirname(process.execPath), "..", "node_modules");
const resolve = createRequire(path.join(modules, "builder.cjs"));
const {Workbook, SpreadsheetFile} = await import(pathToFileURL(resolve.resolve("@oai/artifact-tool")));
const results = path.join(here, "results");
const preview = path.join(results, "review");
const dest = path.join(here, "..", "outputs", "step5_m4");
await fs.mkdir(preview, {recursive: true});
await fs.mkdir(dest, {recursive: true});
const read = async name => JSON.parse(await fs.readFile(path.join(results, name), "utf-8"));
const {cases, paired_finetuned: secondary} = await read("report/condition_results.json");
const lock = await read("validation_selection.json");
if (cases.length !== 128 || secondary.length !== 32) throw Error("Incomplete comparisons");

const wb = Workbook.create();
const names = {"M0":"M0 삭제 전", "M1":"M1 메모리 삭제", "M2":"M2 기본", "M4":"M4 이력 사용",
  "no_history":"이력 제거", "swapped":"반대 배정", "M3":"M3 복원", "B3_100":"B3 고정 100회"};
const arms = ["M2", "M4", "no_history", "swapped", "M3", "B3_100", "M0", "M1"];
const [summary, groups, selection, raw, cost, detail] =
  ["비교 요약", "조건별 차이", "검증 후보", "이력별 결과", "실행 비용", "예측 세부"].map(n=>wb.worksheets.add(n));
const font = "Malgun Gothic", navy = "#233B50", blue = "#336B87", ice = "#EDF4F8", ink = "#172F43";
const green = "#E3F3EE", orange = "#FBEDE4";
const pct = "0.00%", gap="0.0000", delta="+0.0000;-0.0000;0.0000";
const points="+0.00;-0.00;0.00", sec="0.000", lr="0.000000", integer="#,##0";
const ds = {cifar10:"CIFAR-10",svhn:"SVHN"};
const history = {early:"Early",late:"Late"};
const key = r=>[ds[r.dataset],r.seed,r.scenario,history[r.history],names[r.arm]];
const col = i=>String.fromCharCode(66+i);
const cell = (s, addr, text)=>{s.getRange(addr).values=[[text]];};
function start(s,title,widths) {
  s.showGridLines=false;
  s.getRange("A1").format.columnWidth=2.625;
  widths.forEach((v,i)=>{s.getRange(col(i)+"1").format.columnWidth=v;});
  const titleRange=s.getRange("B2:"+col(widths.length-1)+"2");
  titleRange.format.font={name:font,size:14,bold:true,color:navy};
  titleRange.format.rowHeight=24;
  titleRange.format.borders={bottom:{style:"thin",color:"#B2C6D2"}};
  cell(s,"B2",title);
  textLine(s,3,s.name);
}
function textLine(s,row,txt) {
  cell(s,"B"+row,txt);
  const line=s.getRange("B"+row);
  line.format.font={name:font,size:10,color:blue,italic:true};
  line.format.rowHeight=16;
}
function section(s,row,end,txt) {
  const r=s.getRange("B"+row+":"+end+row);
  cell(s,"B"+row,txt);
  r.format.fill=navy;
  r.format.font={name:font,size:10,color:"#FFFFFF",bold:true};
  r.format.rowHeight=21;
  s.getRange("A"+row).values=[["x"]];
  s.getRange("A"+row).format.font={name:font,size:10,color:"#CAD6DE"};
  s.getRange("B"+(row+1)).format.rowHeight=6;
}
function table(s,row,headers,values,formats,id) {
  const n=values.length, end=col(headers.length-1);
  const head=s.getRange("B"+row+":"+end+row);
  head.values=[headers];
  const body=s.getRangeByIndexes(row,1,n,headers.length);
  body.values=values;
  if(id){
    const t=s.tables.add("B"+row+":"+end+(row+n),true,id);
    t.style="TableStyleLight1";
    t.showBandedRows=false;
    t.showFilterButton=true;
    s.freezePanes.freezeRows(row);
  }
  head.format.fill="#F2F2F2";
  head.format.font={name:font,size:10,bold:true,color:navy};
  head.format.horizontalAlignment="center";
  head.format.rowHeight=14;
  body.format.font={name:font,size:10,color:ink};
  body.format.rowHeight=14;
  for(const [c,fmt] of Object.entries(formats)){
    const r=s.getRange(c+(row+1)+":"+c+(row+n));
    r.setNumberFormat(fmt);
    r.format.horizontalAlignment="right";
  }
  if (headers[1]==="시드") {
    s.getRange("C"+(row+1)+":C"+(row+n)).format.horizontalAlignment="center";
    if (headers[2]==="시나리오") s.getRange("D"+(row+1)+":E"+(row+n)).format.horizontalAlignment="center";
  }
}
function shade(s,range,increaseGood) {
  for (const up of [true,false]) {
    s.getRange(range).conditionalFormats.add("cellIs",{
      operator:up?"greaterThan":"lessThan",formula:0,
      format:{fill:up===increaseGood?green:orange}
    });
  }
}
function average(s,c,criteria){
  const last=s===raw?134:s===detail?1926:102;
  const field=k=>"'"+s.name+"'!$"+k+"$7:$"+k+"$"+last;
  return "AVERAGEIFS("+[field(c), ...Object.entries(criteria).flatMap(([k,v])=>[field(k),v])].join(",")+")";
}
const ids=["데이터셋","시드","시나리오","이력","방법"];
const widths=[15,9,13,10,21];
const index=new Map(cases.map(r=>[[r.profile,r.history,r.arm].join(" "),r]));
const sourceNote="원자료는 condition_results.json과 각 평가의 metrics.csv입니다. 데이터셋, 시드, 시나리오, 이력, 방법으로 조회합니다.";
start(raw,"한 이력에서 각 삭제 방법이 낸 결과",[...widths,15,12,16,16,15,15,15,14,14,16,16,14,16,16,16,17,16,50]);
textLine(raw,5,sourceNote);
const observations=cases.map(r=>{
  const m=r.data.model, k=r.data.combined, f=m.forget;
  return [...key(r),r.lr,r.updates,f.prediction_gap,f.gap_reduction??null,m.public_test.accuracy,m.retain.accuracy,
    f.accuracy,f.mia_auc,null,m.retain.prediction_gap,m.public_test.prediction_gap,m.public_test.cross_entropy,
    k.public_test.accuracy,k.forget.prediction_gap,k.retain.accuracy,m.validation.prediction_gap,m.validation.accuracy,
    r.experiment_id];
});
table(raw,6,[...ids,"학습률","갱신 수","Forget Gap","Gap 감소량","Test 정확도","Retain 정확도","Forget 정확도",
  "MIA AUC","0.5 거리","Retain Gap","Test Gap","Test 손실","결합 Test","결합 Gap","결합 Retain","검증 Gap","검증 정확도","평가 ID"],
  observations,{C:integer,G:lr,H:integer,I:gap,J:delta,K:pct,L:pct,M:pct,N:gap,O:gap,P:gap,Q:gap,R:gap,S:pct,T:gap,U:pct,V:gap,W:pct},"HistoryData");
raw.getRange("O7:O134").formulas=cases.map((_,i)=>["=ABS(N"+(7+i)+"-0.5)"]);
raw.freezePanes.freezeColumns(6);
shade(raw,"J7:J134",true);

start(cost,"갱신 시간과 전체 작업 시간의 차이",[...widths,11,14,15,15,14,15,15,15,15,15,16,17,16,17,17,15]);
textLine(cost,5,"시간은 초, 파일 크기는 바이트입니다. 갱신 구간은 미세조정 또는 재학습입니다. Base와 Reference는 공통 기록이며 B3는 STEP4 기록입니다.");
const trained=cases.filter(r=>r.updates>0);
const costRows=trained.map(r=>{
  const c=r.cost;
  return [...key(r), r.updates,c.unlearn_seconds,c.memory_seconds,c.policy_seconds??null,null,c.elapsed_seconds,
    r.prediction_seconds,r.evaluation_seconds,c.checkpoint_io_seconds,c.evaluation_seconds,c.checkpoint_bytes,
    r.base_train_seconds,r.reference_train_seconds,r.reference_prediction_seconds,c.selection_seconds??null,
    r.arm==="B3_100"?"STEP4":"STEP5"];
});
table(cost,6,[...ids,"갱신 수","삭제 실행","메모리 처리","정책 판단","갱신 구간","작업 전체","예측 생성","지표 계산","파일 저장","재로드 검증",
  "용량 (byte)","Base 학습","Ref 학습","Ref 예측","배치 선택","실행 단계"],costRows,
  {G:integer,H:sec,I:sec,J:"0.000000",K:sec,L:sec,M:sec,N:sec,O:sec,P:sec,Q:integer,R:sec,S:sec,T:sec,U:"0.000000"},"ExecutionCost");
cost.getRange("K7:K102").formulas=trained.map((_,i)=>["=H"+(7+i)+"-I"+(7+i)+"-J"+(7+i)+"-U"+(7+i)]);
cost.freezePanes.freezeColumns(6);

start(detail,"집합별 지표와 클래스별 정확도",[...widths,18,15,15,14,14,15,16,...Array(10).fill(12),50]);
textLine(detail,5,"공통 Reference가 본 비교 기준입니다. FT Reference는 M2와 B3의 보조 평가입니다. 빈 클래스는 해당 집합에서 표본이 0개입니다.");
const classRows=[];
for (const r of [...cases,...secondary]) {
  const main=index.get([r.profile,r.history,r.arm].join(" "));
  for (const [k,sets] of Object.entries(r.data)){
    for (const [name,m] of Object.entries(sets)){
      classRows.push([...key(main),r.reference_policy?"FT Reference":"공통 Reference",
        {model:"CNN",combined:"결합",knn:"메모리"}[k],name,m.accuracy,m.cross_entropy,m.prediction_gap,
        m.gap_reduction??null,...m.class_accuracy,r.reference_model_id]);
    }
  }
}
table(detail,6,[...ids,"비교 기준","예측 종류","평가 집합","정확도","손실","Gap","Gap 감소량",
  ...Array.from({length:10},(_,i)=>"클래스 "+i),"Reference ID"],classRows,
  {J:pct,K:gap,L:gap,M:delta,...Object.fromEntries([..."NOPQRSTUVW"].map(c=>[c,pct]))},"ClassResults");
detail.freezePanes.freezeColumns(6);

start(selection,"시드 21에서 비교한 학습률 배정 36가지",[10,19,15,15,17,15,13,16,16,15,23]);
textLine(selection,5,"출처는 validation_selection.json입니다. 정확도 차이는 각 데이터셋의 기본 M2 대비 %p입니다. 순위는 확정 당시 기록입니다.");
const candidates=lock.ranked.map((c,i)=>{
  const a=c.rates;
  let label="";
  if(a.older===lock.adaptive.rates.older && a.recent===lock.adaptive.rates.recent) label=names.M4;
  else if(a.recent===lock.adaptive.rates.older && a.older===lock.adaptive.rates.recent) label=names.swapped;
  else if(a.older===a.recent && a.older===lock.no_history.rates.older) label=names.no_history;
  else if(a.older===0.0001 && a.recent===0.0001) label=names.M2;
  return [i+1,c.arm==="adaptive"?"이력별 배정":"공통 학습률",a.older,a.recent,c.accuracy,c.gap,c.loss,
    c.accuracy_delta.cifar10*100,c.accuracy_delta.svhn*100,c.max_shortfall===0?"충족":"미달",label];
});
table(selection,6,["순위","배정 방식","Early LR","Late LR","검증 정확도","검증 Gap","검증 손실","CIFAR 차이","SVHN 차이","정확도 기준","정식 비교"],
  candidates,{B:integer,D:lr,E:lr,F:pct,G:gap,H:gap,I:points,J:points},"ValPolicies");
shade(selection,"I7:J42",true);
section(selection,44,"L","설정 선정 기준");
textLine(selection,46,"각 데이터셋의 평균 검증 정확도가 기본 M2 이상인 후보 중 두 데이터셋의 평균 검증 Gap이 가장 작은 후보를 골랐습니다.");
textLine(selection,47,"시드 21의 8개 이력에서 학습률 6개씩 48회 학습했습니다. 같은 결과를 이력별로 묶어 30개 배정과 6개 고정 정책을 구성했습니다.");
textLine(selection,48,"이력별 배정과 공통 학습률에서 각각 한 가지를 선정했습니다. 시드 42는 이 결정 이후에 평가했습니다.");

start(summary,"M4의 삭제 효과와 정확도",[23,11,15,15,15,13,13,15,15]);
textLine(summary,5,"16개 이력을 같은 비중으로 평균했습니다. CNN과 공통 Reference가 기준입니다. 결합 Test에는 CNN 80%와 메모리 예측 20%를 씁니다.");
table(summary,6,["방법","평균 갱신","Forget Gap","Test 정확도","Retain 정확도","MIA AUC","0.5 거리","삭제 실행(초)","결합 Test"],
  arms.map(arm=>[names[arm],...Array(8).fill(null)]),{C:integer,D:gap,E:pct,F:pct,G:gap,H:gap,I:sec,J:pct});
for(let i=0;i<arms.length;i++){
  const n=i+7, where={F:"$B"+n};
  for(const [out,src] of Object.entries({C:"H",D:"I",E:"K",F:"L",G:"N",H:"O",J:"S"})){
    summary.getRange(out+n).formulas=[["="+average(raw,src,where)]];
  }
  if(i<6) summary.getRange("I"+n).formulas=[["="+average(cost,"H",where)]];
}
summary.getRange("B8:J8").format.fill=green;
summary.getRange("B8:J8").format.font.bold=true;
textLine(summary,16,"Forget Gap은 삭제 대상에서 Reference와 다른 정도입니다. 0.5 거리는 이력별 |MIA AUC − 0.5|의 평균입니다. 둘 다 작을수록 좋습니다.");
textLine(summary,17,"M3의 실제 갱신은 Early 200회, Late 40회입니다. B3, M0, M1은 STEP4 기록입니다. 삭제 실행은 메모리 처리와 판단, 갱신에 걸린 시간입니다.");
textLine(summary,19,"M4는 기본 M2보다 평균 Gap이 작습니다. 이력 제거와는 전체 평균이 비슷하며, 두 방법의 우열은 Early와 Late에서 바뀝니다.");
textLine(summary,20,"조건별 차이 시트의 마지막 표에서 S2의 Late 삭제가 남아 있는 클래스 3 이미지에 미친 영향을 확인할 수 있습니다.");
section(summary,22,"J","최종 보고서에 남길 여섯 가지 설계 결정");
const decisions=[
  ["1. 사용할 이력", "삭제 대상이 마지막으로 등장한 스텝을 읽습니다. 총 200스텝 중 100스텝 이하면 오래된 노출로 봅니다."],
  ["2. 조절할 설정", "Early 0.000025, Late 0.0003입니다. 같은 Retain 배치로 전체 계층을 50회 갱신합니다."],
  ["3. 대조군", "이력 제거는 공통 학습률 0.0002를 씁니다. 반대 배정은 두 시점에 사용할 학습률을 서로 바꿉니다."],
  ["4. 선정 기준", "시드 21의 Validation에서 데이터셋별 정확도를 지키며 Gap을 최소화합니다. 시드 42로 재현성을 확인합니다."],
  ["5. 추가 비교", "고정 100회 B3는 별도 예산입니다. 이번 M4는 학습률만 바꾸고 50회를 모두 수행합니다."],
  ["6. 후속 평가", "Aegis는 128→64→2 MLP를 쓰고 별도 정답 가림 100건 확보를 계획했습니다. 이미지 평가는 M4 16개가 대상입니다."]
];
decisions.forEach(([k,v],i)=>{
  const n=24+i;
  cell(summary,"B"+n,k);
  cell(summary,"C"+n,v);
  summary.getRange("B"+n+":J"+n).format.font={name:font,size:10,color:ink};
  summary.getRange("B"+n).format.font.bold=true;
  summary.getRange("B"+n).format.rowHeight=19;
});
textLine(summary,31,"후속 평가의 상세 설정과 근거는 보고서에 있습니다. Aegis, Holdout, 웹 통합은 아직 실행 전입니다.");

start(groups,"M4가 어느 조건에서 더 좋은가",[18,11,12,11,14,15,14,14,14,14,15]);
textLine(groups,5,"차이는 M4에서 비교 방법을 뺀 값입니다. Gap 차이는 음수, Test와 Retain 정확도 차이(%p)는 양수가 유리합니다.");
textLine(groups,6,"이력 제거 대조군은 공통 학습률 0.0002입니다. 맨 오른쪽 열은 M4와 이력 제거 대조군의 MIA 0.5 거리 차이입니다.");
const keys=[["전체","전체","전체","전체"]];
for (const a of ["전체",...Object.values(ds)]){
  if (a!=="전체") keys.push([a,"전체","전체","전체"]);
  for (const h of Object.values(history)) keys.push([a,"전체","전체",h]);
  for (const c of ["S1","S2"]) keys.push([a,"전체",c,"전체"]);
}
for(const seed of [21,42]) keys.push(["전체",seed,"전체","전체"]);
for(const r of cases.filter(r=>r.arm==="M4")) keys.push(key(r).slice(0,4));
const groupLabels=["데이터셋","시드","시나리오","이력","M4 Gap","Gap−M0","Gap−M2","Gap−제거","Test−제거","Retain−제거","거리−제거"];
table(groups,7,groupLabels,keys.map(k=>[...k,...Array(7).fill(null)]),
  {F:gap,G:delta,H:delta,I:delta,J:points,K:points,L:delta});
const formulaRows=keys.map((k,i)=>{
  const n=i+8, where={};
  k.forEach((value,j)=>{if(value!=="전체") where[col(j)]="$"+col(j)+n;});
  const mean=(src,arm)=>average(raw,src,{...where,F:'"'+names[arm]+'"'});
  const diff=(src,factor)=>"=("+mean(src,"M4")+"-"+mean(src,"no_history")+")"+factor;
  return ["="+mean("I","M4"),...["M0","M2","no_history"].map(a=>"=F"+n+"-"+mean("I",a)),
          diff("K","*100"),diff("L","*100"),diff("O","")];
});
groups.getRangeByIndexes(7,5,keys.length,7).formulas=formulaRows;
for(const [c,better] of [["G",false],["H",false],["I",false],["J",true],["K",true],["L",false]]){
  shade(groups,c+"8:"+c+(keys.length+7),better);
}
groups.getRange("B8:E8").format.fill=ice;
groups.freezePanes.freezeRows(7);
groups.freezePanes.freezeColumns(5);
section(groups,42,"L","S2의 Late에서 삭제하지 않은 클래스 3 이미지의 정확도");
textLine(groups,44,"각 조건의 Public Test 200장과 Retain 500장 중 클래스 3을 맞힌 비율입니다. 차이는 M4에서 이력 제거를 뺀 %p입니다.");
const subsets = cases.filter(r=>r.arm==="M4" && r.history==="late" && r.scenario==="S2");
const focused=subsets.flatMap(r=>["Test","Retain"].map(cohort=>[ds[r.dataset],r.seed,cohort,null,null,null,null,null]));
table(groups,45,["데이터셋","시드","집합","기본 M2","M4","이력 제거","M3","차이 (%p)"],
  focused,{E:pct,F:pct,G:pct,H:pct,I:points});
groups.getRange("E46:I53").formulas=focused.map((k,i)=>{
  const n=i+46, cohort=k[2]==="Test"?"public_test":"retain";
  const v=["M2","M4","no_history","M3"].map(arm=>"="+average(detail,"Q",{
    B:"$B"+n,C:"$C"+n,D:'"S2"',E:'"Late"',F:'"'+names[arm]+'"',
    G:'"공통 Reference"',H:'"CNN"',I:'"'+cohort+'"'
  }));
  return [...v,"=(F"+n+"-G"+n+")*100"];
});
shade(groups,"I46:I53",true);

wb.recalculate();
const inspection=await wb.inspect({kind:"table",range:"'비교 요약'!B6:J14",include:"values,formulas",tableMaxRows:9,tableMaxCols:9,maxChars:800});
console.log(inspection.ndjson);
const errors=await wb.inspect({kind:"match",searchTerm:"#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",
  options:{useRegex:true,maxResults:4},maxChars:450});
console.log(errors.ndjson);
for (const [s,r] of [[summary,"A1:J32"],[groups,"A1:L25"],[selection,"A1:L13"],[raw,"A1:N15"],
                       [cost,"A1:N15"],[detail,"A1:N16"]]){
  const blob=await wb.render({sheetName:s.name,range:r,format:"png",scale:1});
  await fs.writeFile(path.join(preview,s.name+".png"),new Uint8Array(await blob.arrayBuffer()));
}
const sample=await wb.render({sheetName:groups.name,range:"A42:L54",format:"png",scale:1});
await fs.writeFile(path.join(preview,"class3.png"),new Uint8Array(await sample.arrayBuffer()));
const output=await SpreadsheetFile.exportXlsx(wb);
const filename=path.join(dest,"B_STEP5_M4_비교결과.xlsx");
await output.save(filename);
try {
  await fs.rename(filename+".inspect.ndjson",path.join(preview,"workbook.inspect.ndjson"));
} catch(e) {
  if(e.code!=="ENOENT") throw e;
}
