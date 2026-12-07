import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
import {fileURLToPath, pathToFileURL} from 'node:url';

const here=path.dirname(fileURLToPath(import.meta.url));
const base=path.resolve(here,'../..');
const tmp=path.join(base,'tmp/step5_excel');
const load=createRequire(path.join(tmp,'loader.cjs'));
const {Workbook,SpreadsheetFile}=await import(pathToFileURL(load.resolve('@oai/artifact-tool')));
const out=path.join(base,'outputs/step5_supplement');
const preview=path.join(tmp,'extra');
for(const d of [out,preview]) await fs.mkdir(d,{recursive:true});
const source=path.join(here,'results');
const read=async f=>JSON.parse(await fs.readFile(path.join(source,f),'utf-8'));
const {ranking,rows,selection:p}=await read('report_data.json');
const audit=await read('verification.json');
const {design}=await read('protocol.json');
if(rows.length!==160||ranking.length!==192||audit.status!=='PASS') throw Error('Incomplete sources');
const keys=[p.original,p.best_A_100,p.stopping_removed,p.same_caps_with_stopping,p.both_50,'M4_60off_60off',
            'fixed_60off_60off',p.history_free,p.fixed,p.baseline];
const alias=['기존 M4','선정 후보','복원 없음','양쪽 검사','Early 검사','이력별 60회','고정 60회','고정 80회','고정 50회','기본 M2'];
const name=k=>alias[keys.indexOf(k)], ds={cifar10:'CIFAR-10',svhn:'SVHN'}, hist={early:'Early',late:'Late'};
const on=v=>v==='on'?'사용':'없음',lrNames={M2:'기본',M4:'이력별',fixed:'고정'};
const wb=Workbook.create();
const [a,c,r,d,n]=['선정 요약','조건별 변화','시드 21 순위','실행 상세','검증 기준'].map(s=>wb.worksheets.add(s));
const navy='#193950',ink='#213C50',blue='#35647E',green='#DFF2EA',bad='#FBE6D9',pale='#EDF3F6';
const pct='0.00%',gap='0.00000',ce='0.0000',lr='0.000000',pp='+0.00;-0.00;0.00',delta='+0.00000;-0.00000;0.00000';
const font=(size=10,color=ink,bold=false)=>({name:'Malgun Gothic',size,color,bold});
const addr=i=>String.fromCharCode(i+66);
const cell=(s,id,val)=>s.getRange(id).values=[[val]], fx=(s,id,expression)=>s.getRange(id).formulas=[['='+expression]];
const rng=(s,loc)=>s.getRange(loc);
function begin(s,title,widths,count){
 s.showGridLines=false;
 rng(s,'A1').format.columnWidth=2.6;
 const box=rng(s,'B1:'+addr(widths.length-1)+count);
 box.format.font=font();box.format.verticalAlignment='center';
 widths.forEach((w,j)=>rng(s,addr(j)+'1').format.columnWidth=w);
 const top=rng(s,'B2:'+addr(widths.length-1)+'2');
 cell(s,'B2',title);top.format.font=font(14,navy,true);top.format.rowHeight=26;
 top.format.borders={bottom:{style:'thin',color:'#9DB7C5'}};
}
function note(s,i,v,warn=false){
 cell(s,'B'+i,v);const rg=rng(s,'B'+i);
 rg.format.rowHeight=20;rg.format.font=font(10,warn?'#A44721':blue,warn);
}
function bar(s,i,end,v){
 const box=rng(s,'B'+i+':'+end+i);box.format.fill=navy;box.format.font=font(10,'#FFFFFF',true);
 box.format.rowHeight=23;cell(s,'B'+i,v);
}
function tab(s,i,heads,values,fmt={},id){
 const end=addr(heads.length-1),top=rng(s,'B'+i+':'+end+i);top.values=[heads];
 const body=s.getRangeByIndexes(i,1,values.length,heads.length);body.values=values;
 if(id){const t=s.tables.add('B'+i+':'+end+(i+values.length),true,id);t.style='TableStyleLight1';
        t.showBandedRows=false;t.showFilterButton=true;s.freezePanes.freezeRows(i);}
 top.format.font=font(10,navy,true);top.format.fill='#E5EBF0';top.format.rowHeight=22;top.format.horizontalAlignment='center';
 body.format.font=font();body.format.rowHeight=19;
 if(!id)for(let j=2;j<=values.length;j+=2)rng(s,'B'+(i+j)+':'+end+(i+j)).format.fill=pale;
 for(const [key,f] of Object.entries(fmt))rng(s,key+(i+1)+':'+key+(i+values.length)).setNumberFormat(f);
}
function color(s,loc,increaseGood){
 for(const upper of [true,false]) rng(s,loc).conditionalFormats.add('cellIs',{operator:upper?'greaterThan':'lessThan',
     formula:0,format:{fill:upper===increaseGood?green:bad}});
}
const buf=n=>Array(n).fill(null);
const fv=(s,v)=>s.getRange(v).format;
rows.sort((x,y)=>keys.indexOf(x.policy_id)-keys.indexOf(y.policy_id)||x.case_id.localeCompare(y.case_id));
begin(d,'실행 상세   |   한 행은 한 설정의 검증 이미지 1,000장',[18,15,10,13,12,15,10,14,11,11,13,13,14,14,11,13,14,15,17,17,37],166);
note(d,3,'종료 규칙을 사용해도 한도까지 학습할 수 있습니다. 실행은 실제 갱신 수, 선택은 최종 가중치가 만들어진 시점입니다.');
note(d,4,'규칙이 꺼져 있으면 종료 판단용 손실을 계산하지 않습니다. 클래스 3의 분모는 100장입니다.');
note(d,5,'실행 시간은 미세조정과 종료 검사·복원만 포함합니다. 초기 모델 로딩, 마지막 채점, 파일 저장은 제외했습니다.');
tab(d,6,['설정','데이터셋','시드','시나리오','이력','학습률','한도','종료 규칙','실행','선택','조기 종료','복원','정답 수','정확도','Gap','손실','클래스 3','실행 초','최저 손실','마지막 손실','규칙 ID'],
 rows.map(x=>[name(x.policy_id),ds[x.dataset],x.seed,x.scenario,hist[x.history],x.rate,x.cap,on(x.stop),x.executed,x.selected,null,null,x.correct,
              null,x.gap,x.loss,x.class3,x.update_and_monitor_seconds,x.minimum_ce??'–',x.final_monitor_ce??'–',x.policy_id]),
 {G:lr,N:'#,##0',O:pct,P:gap,Q:ce,R:pct,S:'0.000',T:'0.000000',U:'0.000000'},'LiveFits');
fv(d,'D7:F166').horizontalAlignment='center';fv(d,'I7:I166').horizontalAlignment='center';
for(const [k,f] of [['L',i=>'IF(J'+i+'<H'+i+',1,0)'],['M',i=>'IF(K'+i+'<J'+i+',1,0)'],['O',i=>'N'+i+"/'검증 기준'!$E$7"]])
  rng(d,k+'7:'+k+'166').formulas=rows.map((_,i)=>['='+f(i+7)]);
const range=k=>"'실행 상세'!$"+k+"$7:$"+k+'$166';
const lit=k=>'"'+k+'"';
const agg=(k,conditions,sum=false)=>(sum?'SUMIFS(':'AVERAGEIFS(')+
   [range(k),...Object.entries(conditions).flatMap(([j,v])=>[range(j),v])].join(',')+')';
begin(r,'후보 192개   |   시드 21에서 확정한 순위',[10,13,14,13,14,13,14,13,13,13,14,14,14,13,13,15,34],198);
note(r,3,'두 데이터셋 각각 기존 M4의 평균 정확도에 도달하면 통과입니다. 통과한 후보 안에서는 Validation Gap이 작은 순서입니다.');
note(r,4,'E는 Early, L은 Late입니다. 두 학습률이 같아도 한도나 종료 규칙을 다르게 정하면 학습 이력을 사용한 방법입니다.');
note(r,5,'원본 순위를 보존했습니다. 미달한 후보의 정렬 기준은 두 데이터셋 중 더 큰 정확도 미달 폭입니다. 시드 42는 선정에 쓰지 않았습니다.');
tab(r,6,['순위','기준 충족','이력 사용','E 학습률','L 학습률','E 한도','L 한도','E 종료','L 종료','평균 실행','평균 Gap','평균 정확도','CIFAR-10','SVHN','평균 손실','미달 폭 (%p)','규칙 ID'],
 ranking.map((x,i)=>[i+1,x.eligible?'통과':'미달',x.uses_history?'사용':'없음',...design.lr_rules[x.rule],x.old_cap,x.new_cap,on(x.old_stop),on(x.new_stop),
   x.executed,x.gap,x.accuracy,x.cifar10_accuracy,x.svhn_accuracy,x.loss,x.max_deficit*100,x.id]),
 {E:lr,F:lr,K:'0.00',L:gap,M:'0.0000%',N:'0.000%',O:'0.000%',P:ce,Q:'0.000'},'PolicyRanking');
fv(r,'B7:R7').fill=green;fv(r,'B7:D198').horizontalAlignment='center';fv(r,'I7:J198').horizontalAlignment='center';

begin(c,'기존 M4와 선정 후보   |   데이터셋·시드·학습 순서별 변화',[15,9,11,10,14,14,14,14,14,14,11,11],26);
note(c,3,'차이는 선정 후보에서 기존 M4를 뺀 값입니다. 초록은 개선, 주황은 악화입니다. Gap은 작아질수록 좋습니다.');
note(c,4,'실행과 선택은 선정 후보의 미세조정 횟수입니다. 선택이 실행보다 작으면 이전 가중치를 복원한 것입니다.');
const cases=rows.filter(x=>x.policy_id===p.original);
tab(c,6,['데이터셋','시드','요청','이력','기존 Gap','후보 Gap','Gap 차이','기존 정확도','후보 정확도','차이 (%p)','실행','선택'],
 cases.map(x=>[ds[x.dataset],x.seed,x.scenario,hist[x.history],...buf(8)]),
 {F:gap,G:gap,H:delta,I:pct,J:pct,K:pp});
fv(c,'C7:E22').horizontalAlignment='center';
for(let j=7;j<=22;j++){
 const scope={C:'B'+j,D:'C'+j,E:'D'+j,F:'E'+j};
 for(const [k,source,m] of [['F','P',0],['G','P',1],['I','O',0],['J','O',1],['L','J',1],['M','K',1]])
     fx(c,k+j,agg(source,{B:lit(alias[m]),...scope}));
 fx(c,'H'+j,'G'+j+'-F'+j);fx(c,'K'+j,'100*(J'+j+'-I'+j+')');
}
color(c,'H7:H22',false);color(c,'K7:K22',true);c.freezePanes.freezeRows(6);
note(c,24,'16개 조건에서 Gap은 12개 개선·4개 악화, 정확도는 7개 개선·3개 동일·6개 악화였습니다.');

begin(n,'추가 실험의 범위와 선정 기준',[17,15,15,15,17,17,18,18],37);
note(n,3,'기존 Holdout 평가를 마친 뒤 수행한 추가 실험입니다. 앞서 평가한 M4와 기존 Test·Holdout 결과는 그대로 보존했습니다.');
bar(n,5,'I','1    각 데이터셋과 시드에서 분류 모델의 검증 이미지 2,000장을 두 집합으로 나눴습니다.');
tab(n,6,['분할','전체','종료 판단','후보 채점','채점 / 클래스'],[['Validation',2000,1000,1000,100]],{C:'#,##0',D:'#,##0',E:'#,##0'});
note(n,8,'채점 이미지에는 다른 시드의 학습·검증에 사용한 ID가 없습니다. 한 시드의 S1·S2와 Early·Late는 같은 검증 이미지를 씁니다.');
note(n,9,'이미 앞선 연구에서 사용한 Validation입니다. 이 추가 실험에서 공개 Test와 Holdout은 열지 않았습니다.',true);
bar(n,11,'I','2    학습률 3쌍 × Early 한도 4개 × Late 한도 4개 × Early 종료 2개 × Late 종료 2개 = 총 192개');
tab(n,12,['학습률 규칙','Early','Late','한도 1','한도 2','한도 3','한도 4'],
  ['M2','fixed','M4'].map(k=>[lrNames[k],...design.lr_rules[k],...design.caps]),{C:lr,D:lr});
note(n,16,'삭제할 이미지가 마지막으로 나온 갱신이 1~100회면 Early 설정, 101~200회면 Late 설정을 적용했습니다.');
note(n,17,'사용으로 표시한 규칙은 10회마다 종료 판단용 손실을 계산합니다. 최저 손실을 두 번 연속 갱신하지 못하면 멈춥니다.');
note(n,18,'한도에 먼저 도달해도 손실이 가장 낮았던 가중치를 복원합니다. 20회 한도에서는 점검이 두 번이라 한도 전에 멈출 수 없습니다.');
note(n,19,'모든 방법은 같은 삭제 전 모델, 유지 데이터 배치 순서, 새 Adam, 전체 CNN 계층을 사용했습니다. 비교 모델은 삭제 대상을 배우지 않았습니다.');
bar(n,21,'I','3    시드 21에서 선택한 뒤 시드 42로 확인했습니다.');
note(n,22,'데이터셋별 검증 정확도가 기존 M4 이상인 규칙 '+audit.eligible+'개 중 평균 Gap을 최소화했습니다. 동률이면 정확도·손실·갱신 수 등을 비교했습니다.');
note(n,23,'Gap은 두 모델의 클래스별 확률 차이의 절댓값을 합해 2로 나눈 뒤 표본별로 평균한 값입니다. 여기서는 검증 이미지의 CNN 확률만 씁니다.');
note(n,24,'기본 탐색은 24개 학습 경로에서 10회 간격의 예측을 저장했습니다. 종료 시점 뒤의 정보는 해당 후보의 판단에 쓰지 않았습니다.');
note(n,25,'선정 후보와 주요 비교 조건을 104회 다시 학습했습니다. 그다음 평균 갱신 수가 60회인 대조군을 32회 추가했고 순위는 바꾸지 않았습니다.');
note(n,26,'설정이 겹칠 때는 같은 실행을 재사용했습니다. 한 데이터셋·시드·시나리오·이력 안에서 같은 학습률·한도·종료 규칙이면 결과도 같습니다.');
note(n,27,'기존 M4와 기본 M2는 각각 16개 조건 모두 50회째 가중치가 이전 기록과 일치했습니다. 선정 후보 체크포인트 16개도 재로딩 검사를 통과했습니다.');
note(n,28,'순위표의 정확도 기준은 데이터셋별 평균에 적용합니다. 개별 조건에서 정확도 또는 Gap이 악화된 경우는 조건별 변화에 표시했습니다.');
bar(n,30,'I','4    원자료는 프로젝트의 step5/supplement_v1/results 폴더에 있습니다.');
note(n,31,'설계와 선정 과정은 protocol.json, selection.json, ranked_rules.csv에 기록했습니다. 학습률·한도·종료 기준은 이번 실험에서 정했습니다.');
note(n,32,'실제 실행의 시간·손실·스텝은 confirmation.json과 equal_budget.json, 조건별 결과와 모든 클래스의 정확도는 condition_detail.csv에 있습니다.');
note(n,33,'검증 이미지별 확률과 ID는 trials, live, matched에 보관했습니다. verification.json은 검산 결과와 파일 해시를 담고 있습니다.');
note(n,34,'실행 상세의 조기 종료·복원 열은 발생하면 1, 없으면 0입니다. 최저·마지막 손실은 종료 판단용, 나머지 지표는 채점용 이미지에서 계산했습니다.');

begin(a,'STEP5 추가 실험   |   학습률·스텝 수·종료 규칙을 함께 조절한 결과',[18,15,15,16,16,16,14,13,13],32);
note(a,3,'검증 데이터만 사용한 추가 비교입니다. 기존 M4의 Test·Holdout 점수를 선정 후보에 적용할 수 없습니다. 표의 Gap은 모두 Validation Gap입니다.',true);
bar(a,5,'J','1    선정 후보  ·  기존 학습률을 유지하고 Early는 20회, Late는 100회로 변경');
tab(a,6,['이력','학습률','최대 갱신','손실 점검','평균 실행','평균 선택','조기 종료 수','복원 수'],[
  ['Early',...buf(2),'10회마다',...buf(4)],['Late',...buf(2),'없음',...buf(4)]
],{C:lr,F:'0.00',G:'0.00'});
for(let j=7;j<=8;j++){
  for(const [k,f] of [['C','G'],['D','H'],['F','J'],['G','K'],['H','L'],['I','M']])
    fx(a,k+j,agg(f,{B:lit(alias[1]),F:'B'+j},['H','I'].includes(k)));
}
fv(a,'E7:E8').horizontalAlignment='center';
note(a,9,'Early 8개 중 3개는 20회까지 학습한 뒤 10회째 가중치를 복원했습니다. 한도보다 일찍 멈춘 경우는 없었습니다.');
bar(a,11,'J','2    기존 M4 대비 검증 성능  ·  Gap 감소율이 양수면 비교 모델과의 예측 차이가 줄었습니다.');
tab(a,12,['범위','기존 Gap','후보 Gap','Gap 감소율','기존 정확도','후보 정확도','차이 (%p)'],
   ['시드 21 선정','시드 42 확인','16조건 평균'].map(k=>[k,...buf(6)]),{C:gap,D:gap,E:pct,F:pct,G:pct,H:pp});
for(let j=13;j<16;j++){
 const s=j===15?{}:{D:j===13?'21':'42'};
 for(const [k,f,m] of [['C','P',0],['D','P',1],['F','O',0],['G','O',1]])
   fx(a,k+j,agg(f,{B:lit(alias[m]),...s}));
 fx(a,'E'+j,'1-D'+j+'/C'+j);fx(a,'H'+j,'ROUND(100*(G'+j+'-F'+j+'),8)');
}
fv(a,'B15:H15').fill=green;
bar(a,17,'J','3    주요 설정과 평균 계산량  ·  Early / Late 순서로 최대 갱신 수를 표시했습니다.');
tab(a,18,['설정','학습률','한도 E / L','종료 규칙','평균 실행','Gap ↓','정확도 ↑','조기 종료 수','복원 수'],
 keys.map((key,i)=>{
  const a=rows.find(r=>r.policy_id===key&&r.history==='early'),l=rows.find(r=>r.policy_id===key&&r.history==='late');
  return [alias[i],lrNames[a.rule],a.cap+' / '+l.cap,a.stop==='on'?(l.stop==='on'?'둘 다':'Early만'):'없음',...buf(5)];
 }),{F:'0.00',G:gap,H:pct});
for(let j=19;j<=28;j++)for(const [k,f] of [['F','J'],['G','P'],['H','O'],['I','L'],['J','M']])
 fx(a,k+j,agg(f,{B:'B'+j},['I','J'].includes(k)));
fv(a,'B20:J20').fill=green;fv(a,'C19:E28').horizontalAlignment='center';
note(a,30,'조건마다 최대 50회만 허용하면 기존 M4가 1위입니다. 선정 후보는 평균 갱신이 20% 더 많으며, 종료 판단용 추론도 추가됩니다.');
note(a,31,'고정 학습률은 0.0002, 기본은 0.0001입니다. 60회 대조군은 선정 후에 추가했습니다. 모든 방법의 조건별 값은 실행 상세를 참조하세요.');
a.freezePanes.freezeRows(3);
console.log((await wb.inspect({kind:'table',range:"'선정 요약'!B12:H15",tableMaxRows:4,tableMaxCols:7,maxChars:600})).ndjson);
console.log((await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#CALC!|not a function',
  options:{useRegex:true,maxResults:2},maxChars:200})).ndjson);
for(const [s,range,id] of [[a,'A1:J31','summary'],[c,'A1:M24','pair'],[n,'A1:I34','design'],
  [d,'A1:O9','case'],[d,'P6:V9','case2'],[r,'A1:O9','rank'],[r,'P6:R9','rank2']]){
 const img=await wb.render({sheetName:s.name,range,scale:1,format:'png'});
 await fs.writeFile(path.join(preview,id+'.png'),new Uint8Array(await img.arrayBuffer()));
}
const file=path.join(out,'STEP5_M4_추가후보_Validation_비교.xlsx');
await(await SpreadsheetFile.exportXlsx(wb)).save(file);
try{await fs.rename(file+'.inspect.ndjson',path.join(preview,'inspect.ndjson'));}catch(e){if(e.code!=='ENOENT')throw e;}
