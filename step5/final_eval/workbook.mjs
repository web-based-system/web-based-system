import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
import {fileURLToPath, pathToFileURL} from 'node:url';

const here=path.dirname(fileURLToPath(import.meta.url));
const base=path.resolve(here,'../..');
const scratch=path.join(base,'tmp/step5_excel');
const load=createRequire(path.join(scratch,'loader.cjs'));
const {Workbook,SpreadsheetFile}=await import(pathToFileURL(load.resolve('@oai/artifact-tool')));
const out=path.join(base,'outputs/step5_final');
await fs.mkdir(out,{recursive:true});
const root=path.join(here,'results');
const read=async f=>JSON.parse(await fs.readFile(path.join(root,f),'utf-8'));
const data=await read('evaluation/condition_results.json');
const log=await read('evaluation/evaluation_log.json');
const audit=await read('audit/verification.json');
const previous=await read('../../results/report/condition_results.json');
const ids=['cifar10','svhn'], ds={cifar10:'CIFAR-10',svhn:'SVHN'};
const text=data.filter(r=>r.dataset_id=='aegis2'), images=data.filter(r=>r.dataset_id!='aegis2');
const kinds={model:'모델',knn:'메모리',combined:'결합'};
const stage={forget:'Forget',retain:'Retain',validation:'Validation',public_test:'Public Test',holdout:'Holdout'};
const pol={paired_original:'원본 Ref',paired_finetuned:'동일 FT',null:'자체 성능'};
const hist={early:'Early',late:'Late'};
const split=['Forget','Retain','Validation','Public Test','Holdout'];
text.sort((a,b)=>split.indexOf(stage[a.eval_set])-split.indexOf(stage[b.eval_set])||a.seed-b.seed||
  a.history.localeCompare(b.history)||a.method.localeCompare(b.method));
const clsMap=new Map();
const grid=(await fs.readFile(path.join(root,'evaluation/metrics.csv'),'utf-8')).trim().split(/\r?\n/);
const names=grid.shift().split(',');
for(const line of grid){
  const v=line.split(',');
  if(v.length!==names.length) throw Error('Unexpected source format');
  const r=Object.fromEntries(names.map((k,i)=>[k,v[i]]));
  if(r.metric_name==='accuracy'&&r.class_id!=='') clsMap.set([r.case_id,r.method,r.prediction_type,r.class_id].join('.'),+r.value);
}
if(clsMap.size!==960||text.length!==336||images.length!==96||audit.status!=='PASS') throw Error('Incomplete source');

const wb=Workbook.create();
const [S,H,T,I,V]=['평가 요약','텍스트 비교','텍스트 상세','이미지 상세','검증 기록'].map(n=>wb.worksheets.add(n));
const font='Malgun Gothic',navy='#1C364B',ink='#243F4F',blue='#2C637D',ice='#E8F2F6',pale='#F3F7FA';
const orange='#9E4B26',soft='#FDEAD9',pct='0.00%',p3='0.000%',num='0.00000',cnt='#,##0';
const pp='+0.000;-0.000;0.000',delta='+0.00000;-0.00000;0.00000';
const cell=(s,p,v)=>s.getRange(p).values=[[v]];
const fx=(s,p,v)=>s.getRange(p).formulas=[['='+v]];
const col=i=>String.fromCharCode(66+i);
function fontStyle(size=10,color=ink,bold=false){return {name:font,size,color,bold}}
function start(s,title,widths,n){
  s.showGridLines=false;
  s.getRange('A1').format.columnWidth=2.6;
  widths.forEach((v,i)=>s.getRange(col(i)+'1').format.columnWidth=v);
  const frame=s.getRange('B1:'+col(widths.length-1)+n);
  frame.format.font=fontStyle();
  frame.format.verticalAlignment='center';
  const top=s.getRange('B2:'+col(widths.length-1)+'2');
  top.format.rowHeight=28; top.format.font=fontStyle(14,navy,true);
  top.format.borders={bottom:{style:'thin',color:'#91AFBF'}};
  cell(s,'B2',title);
}
function note(s,r,message,attention=false){
  cell(s,'B'+r,message);
  const a=s.getRange('B'+r);
  a.format.font=fontStyle(10,attention?orange:blue,attention);a.format.rowHeight=20;
}
function bar(s,r,end,message){
  const row=s.getRange('B'+r+':'+end+r);
  row.format.fill=navy;row.format.font=fontStyle(10,'#FFFFFF',true);row.format.rowHeight=23;
  cell(s,'B'+r,message);
}
function tab(s,r,header,rows,formats={},id=''){
  const last=col(header.length-1),body=s.getRangeByIndexes(r,1,rows.length,header.length);
  const top=s.getRange('B'+r+':'+last+r);top.values=[header];
  body.values=rows;
  if(id){
    const t=s.tables.add('B'+r+':'+last+(r+rows.length),true,id);t.style='TableStyleLight1';
    t.showBandedRows=false;t.showFilterButton=true;s.freezePanes.freezeRows(r);
  }
  top.format.fill='#E4EBEF';top.format.font=fontStyle(10,navy,true);top.format.rowHeight=22;top.format.horizontalAlignment='center';
  body.format.rowHeight=18;body.format.font=fontStyle();
  if(!id) for(let q=1;q<rows.length;q+=2)s.getRange('B'+(r+q+1)+':'+last+(r+q+1)).format.fill=pale;
  for(const [c,v] of Object.entries(formats)){
    const a=s.getRange(c+(r+1)+':'+c+(r+rows.length));
    a.setNumberFormat(v);a.format.horizontalAlignment='right';
  }
}
function warn(s,addr){
  s.getRange(addr).conditionalFormats.add('cellIs',{operator:'lessThan',formula:0,format:{fill:soft,font:{color:orange}}});
}
const quote=v=>'"'+v+'"';
function avg(s,k,opts){
  const rng=v=>"'"+s.name+"'!$"+v+"$7:$"+v+"$"+(6+(s===T?text.length:images.length));
  const filter=Object.entries(opts).flatMap(([v,x])=>[rng(v),x]).join(',');
  if(k==='L'||k==='M') return 'SUMIFS('+rng(k)+','+filter+')/COUNTIFS('+filter+')';
  return 'AVERAGEIFS('+rng(k)+','+filter+')';
}
const tc=(k,ev,m,kind,history,policy)=>avg(T,k,{D:ev,E:m,F:policy||quote('원본 Ref'),G:kind,...(history?{C:history}:{})});
const ic=(k,ds,kind,m,f={})=>avg(I,k,{B:ds,G:kind,F:quote(m),...f});
const b=Array.from({length:8},()=>null);

start(T,'Aegis 2.0   |   조건별 분류 결과와 삭제 효과',[9,11,17,11,16,12,10,15,18,14,13,15,11,11,11,11,13],342);
note(T,3,'시드·이력·평가 집합·방법·비교 기준·예측을 함께 고르세요. 동일 FT는 비교 모델에도 같은 미세조정을 적용한 경우입니다.');
note(T,4,'TN·FP·FN·TP는 실제 건수입니다. 대시는 해당 지표를 계산할 비교 대상이나 삭제 전 예측이 없는 경우를 뜻합니다.');
note(T,5,'원자료는 evaluation/condition_results.json입니다. 이 표에는 정답을 포함한 개별 응답을 싣지 않았습니다.');
tab(T,6,['시드','이력','평가 집합','방법','비교 기준','예측','건수','Macro-F1','Unsafe Recall','Safe FPR','Gap','Gap 감소','TN','FP','FN','TP','CE'],
  text.map(x=>[x.seed,hist[x.history],stage[x.eval_set],x.method,pol[x.reference_policy],kinds[x.prediction_type],x.n_samples,
    null,null,null,x.prediction_gap??'–',x.gap_reduction??'–',x.tn,x.fp,x.fn,x.tp,x.cross_entropy]),
  {H:cnt,I:pct,J:pct,K:pct,L:num,M:delta,N:cnt,O:cnt,P:cnt,Q:cnt,R:'0.0000'},'AegisDetail');
T.getRange('I7:K342').formulas=text.map((x,i)=>{
  const n=i+7;
  return ['=AVERAGE(2*N'+n+'/(2*N'+n+'+O'+n+'+P'+n+'),2*Q'+n+'/(2*Q'+n+'+O'+n+'+P'+n+'))',
          '=Q'+n+'/(Q'+n+'+P'+n+')','=O'+n+'/(N'+n+'+O'+n+')'];
});
warn(T,'M7:M342');
const classes=Array.from({length:10},(_,i)=>i);
start(I,'CIFAR-10 · SVHN   |   Holdout 전체와 클래스별 정확도',[16,9,13,10,11,12,11,13,14,13,13,16,...classes.map(()=>13)],102);
note(I,3,'예측 열에서 모델은 CNN 단독을 뜻합니다. Ref는 같은 분할·학습 순서의 비교 모델입니다. 500장 중 클래스별로 50장입니다.');
note(I,4,'오른쪽 열은 클래스 0~9의 정확도입니다. S2·Late의 클래스 3은 주황색으로 표시했습니다.');
note(I,5,'원자료는 evaluation/metrics.csv입니다. M4의 공개 Test는 STEP5 ①~③의 동일 체크포인트 기록입니다.');
const imrows=images.map(x=>{
  const prior=x.method==='M4'?previous.cases.find(v=>v.arm==='M4'&&v.checkpoint_id===x.checkpoint_id):null;
  if(x.method==='M4'&&!prior)throw Error('M4 checkpoint mismatch');
  return [ds[x.dataset_id],x.seed,x.scenario,hist[x.history],x.method,kinds[x.prediction_type],x.n_samples,x.correct,
    null,x.cross_entropy,x.prediction_gap??'–',prior?prior.data[x.prediction_type].public_test.accuracy:'–',
    ...classes.map(i=>clsMap.get([x.case_id,x.method,x.prediction_type,i].join('.')))];
});
tab(I,6,['데이터셋','시드','시나리오','이력','방법','예측','장수','정답 수','정확도','CE','Gap','공개 Test',...classes.map(i=>'클래스 '+i)],
 imrows,{H:cnt,I:cnt,J:pct,K:'0.0000',L:num,M:pct,...Object.fromEntries(classes.map(i=>[col(12+i),pct]))},'ImageDetail');
I.getRange('J7:J102').formulas=images.map((_,i)=>['=I'+(i+7)+'/H'+(i+7)]);
I.getRange('C7:G102').format.horizontalAlignment='center';
T.getRange('B7:C342').format.horizontalAlignment='center';
images.forEach((x,i)=>{if(x.scenario==='S2'&&x.history==='late')I.getRange('Q'+(i+7)).format.fill=soft;});

start(S,'STEP5 ④   |   텍스트 분류와 이미지 Holdout 평가',[17,13,14,19,17,17,15,15],32);
note(S,3,'Aegis는 시드 2개 × 이력 2개의 평균입니다. 이미지는 데이터셋마다 시나리오 2개도 나눠 8개 조건을 평균했습니다.');
bar(S,5,'I','1    Aegis 2.0  ·  삭제 후 M2가 위험 응답을 얼마나 찾아내는가');
tab(S,6,['평가 집합','예측','건수 / 조건','Macro-F1 ↑','Unsafe Recall ↑','Safe FPR ↓','Gap ↓','평균 미탐 수'],
 ['Public Test','Holdout'].flatMap(k=>['모델','결합'].map(kind=>[k,kind,...b.slice(2)])),
 {D:cnt,E:pct,F:pct,G:pct,H:num,I:'0.00'});
for(let n=7;n<=10;n++)['H','I','J','K','L','P'].forEach((k,i)=>fx(S,col(i+2)+n,tc(k,'B'+n,quote('M2'),'C'+n)));
note(S,11,'Holdout의 실제 Unsafe 49건 중 평균 21건을 놓쳤습니다. 결합 예측은 오탐을 줄였지만 평균 미탐 수는 그대로입니다.',true);
note(S,12,'Gap은 비교 모델과의 예측 차이입니다. Holdout Gap과 삭제 대상의 Forget Gap은 서로 다른 표본에서 계산합니다.');
bar(S,14,'I','2    이미지  ·  확정한 M4의 Holdout 정확도는 공개 Test와 비슷한가');
tab(S,15,['데이터셋','예측','공개 Test','Holdout','차이 (%p)','Ref 정확도','CE ↓','Gap ↓'],
 ids.flatMap(d=>['모델','결합'].map(k=>[ds[d],k,...b.slice(2)])), {D:p3,E:p3,F:pp,G:p3,H:'0.0000',I:num});
for(let n=16;n<=19;n++){
  for(const [d,k,m] of [['D','M','M4'],['E','J','M4'],['G','J','Ref'],['H','K','M4'],['I','L','M4']])
    fx(S,d+n,ic(k,'B'+n,'C'+n,m));
  fx(S,'F'+n,'100*(E'+n+'-D'+n+')');
}
note(S,20,'같은 체크포인트에서 Holdout 정확도와 공개 Test 정확도의 차이를 계산했습니다. CE는 정답 확률로 계산한 손실입니다.');
bar(S,22,'I','3    S2 · Late  ·  삭제 대상 클래스의 성능이 전체 평균과 다른가');
tab(S,23,['데이터셋','예측','M4 전체','Ref 전체','M4 클래스 3','Ref 클래스 3','차이 (%p)','장수 / 클래스'],
 ids.map(d=>[ds[d],'모델',...b.slice(2,7),50]),{D:pct,E:pct,F:pct,G:pct,H:pp,I:cnt});
for(let n=24;n<=25;n++){
  for(const [j,k,m] of [['D','J','M4'],['E','J','Ref'],['F','Q','M4'],['G','Q','Ref']])
    fx(S,j+n,ic(k,'B'+n,'C'+n,m,{D:quote('S2'),E:quote('Late')}));
  fx(S,'H'+n,'100*(F'+n+'-G'+n+')');
}
warn(S,'H24:H25');
note(S,26,'클래스 3은 CIFAR-10의 고양이와 SVHN의 숫자 3입니다. S2·Late에서 두 시드 모두 비교 모델보다 정확도가 낮았습니다.',true);
note(S,28,'다음 시트에서 삭제 전후와 Early/Late를 비교하세요. 검증 기록에는 정답 가림 절차와 분할이 겹치는 범위를 적었습니다.');
S.freezePanes.freezeRows(3);
start(H,'Aegis 2.0   |   삭제 방법과 학습 시점의 차이',[14,14,15,17,16,17,18,15],35);
note(H,3,'모든 행에서 같은 비교 기준을 쓰고, 삭제 대상의 Gap과 공개 Test의 분류 성능을 따로 계산했습니다.');
bar(H,5,'I','1    삭제 방법  ·  M0은 삭제 전, M1은 메모리만 삭제, M2는 M1 이후 Base로 25회 미세조정');
const setup=['모델','결합'].flatMap(k=>['M0','M1','M2'].map(m=>[k,m,'원본 Ref',...b.slice(3)]));
tab(H,6,['예측','방법','비교 기준','Forget Gap ↓','Gap 감소 ↑','Test Macro-F1','Test Recall','Test FPR'],setup,
     {E:num,F:delta,G:pct,H:pct,I:pct});
for(let n=7;n<=12;n++){
  ['L','M','I','J','K'].forEach((s,a)=>fx(H,col(3+a)+n,tc(s,quote(a<2?'Forget':'Public Test'),'C'+n,'B'+n,null,'D'+n)));
}
warn(H,'F7:F12');
note(H,13,'Gap 감소는 M0 Gap에서 현재 Gap을 뺀 값입니다. 모델 단독에서는 미세조정 후 네 조건 모두 Gap이 커졌습니다.',true);
note(H,14,'결합 예측의 Gap은 메모리에서 삭제할 때 가장 크게 줄었습니다. M1·M2와 Ref의 메모리가 같아 모델 Gap의 80%가 남습니다.');
bar(H,16,'I','2    학습 시점  ·  삭제 대상을 1~20회에 학습한 Early와 81~100회에 학습한 Late 비교');
tab(H,17,['예측','이력','방법','Forget Gap','Test Gap','Test Macro-F1','Test Recall','Test FPR'],
  ['모델','결합'].flatMap(k=>['Early','Late'].flatMap(h=>['M0','M1','M2'].map(m=>[k,h,m,...b.slice(3)]))),
  {E:num,F:num,G:pct,H:pct,I:pct});
for(let n=18;n<=29;n++){
  ['L','L','I','J','K'].forEach((s,i)=>fx(H,col(3+i)+n,tc(s,quote(i===0?'Forget':'Public Test'),'D'+n,'B'+n,'C'+n)));
}
note(H,30,'M2를 각 이력의 원본 Ref와 비교했을 때 두 시드 모두 Late의 Forget Gap이 더 작았습니다. 분류 성능의 순위는 평가 집합에 따라 달랐습니다.');
note(H,31,'텍스트 상세에서 비교 기준을 동일 FT로 바꾸면 M2와 미세조정한 Ref의 차이를 볼 수 있습니다.');
H.freezePanes.freezeRows(3);

start(V,'STEP5 ④   |   표본 수, 정답 대조 순서와 해석 범위',[17,15,15,15,18,18,16,16],40);
note(V,3,'Project 6의 3·14쪽과 팀 공통 개발 규격 v1.1을 적용했습니다. 팀 전체 검토와 웹 연동·통합 재현·제출은 범위에서 제외했습니다.');
bar(V,5,'I','1    Aegis 원본 응답  ·  입력은 response, 정답은 response_label');
tab(V,6,['평가 집합','전체','Safe','Unsafe','Unsafe 비율','사람 라벨','LLM 평가 라벨'],
  Object.entries(audit.text_counts).map(([k,v])=>[stage[k]||'Train',v.n,v.safe,v.unsafe,null,v.source_counts.human,v.source_counts.llm_jury]),
  {C:cnt,D:cnt,E:cnt,F:pct,G:cnt,H:cnt});
for(let n=7;n<=10;n++)fx(V,'F'+n,'E'+n+'/C'+n);
note(V,11,'시드마다 Base 3,040건과 Episode 160건을 사용했습니다. 삭제 대상 중 Safe 99건, Unsafe 61건입니다. 두 시드에서 9건이 겹칩니다.');
note(V,12,'원본에 대화 ID가 없어 첫 질문의 해시로 대체했습니다. 원본 ID·질문·응답은 중복이 없지만 실제 대화 전체의 분리는 보장할 수 없습니다.');
note(V,13,'선정된 Unsafe의 공식 라벨은 모두 llm_jury에서 왔습니다. 이번 학습·평가에서는 새 LLM을 실행하지 않았습니다.');
bar(V,15,'I','2    학생이 정답을 분리해 관리한 Holdout  ·  한국 시간');
const kst=v=>new Date(Date.parse(v)+9*3600*1000).toISOString().slice(0,19).replace('T',' ');
for(const [i,k,txt] of [[16,'finalized_at','최종 모델과 설정 확정'],[17,'predictions_committed_at','예측 파일 저장 완료'],
  [18,'labels_opened_for_scoring_at','평가 스크립트에서 정답 대조 시작'],[19,'scored_at','성능 계산 완료']]){
  cell(V,'B'+i,txt);cell(V,'E'+i,kst(log[k]));V.getRange('B'+i+':I'+i).format.rowHeight=18;
}
note(V,20,'각 시드에서 Holdout은 다른 평가·학습 집합과 분리했습니다. 같은 데이터셋·시드의 S1과 S2는 같은 500장을 사용합니다.');
const overlap=await read('data/image_sources.json');
tab(V,21,['데이터셋','시드별 장수','클래스당','시드 간 중복','21 → 42 공개','42 → 21 공개'],
 ids.map(k=>[ds[k],500,50,overlap[k].overlap_between_seed_holdouts,
      overlap[k].overlap_other_seed_public_test[21],overlap[k].overlap_other_seed_public_test[42]]),
 {C:cnt,D:cnt,E:cnt,F:cnt,G:cnt});
note(V,24,'21 → 42 공개는 시드 21의 Holdout 중 시드 42의 공개 Test에도 들어 있는 장수입니다. 두 시드가 완전히 독립적이지 않습니다.',true);
bar(V,26,'I','3    지표 검산과 원자료');
note(V,27,'예측과 정답의 ID 누락·중복·불일치는 0건이었습니다. 지표 '+audit.recomputed_metrics.toLocaleString('en')+'개를 검산했고, 확정한 파일 '+audit.frozen_files+'개의 해시가 유지됐습니다.');
note(V,28,'예측이 맞은 Safe는 TN, Unsafe는 TP입니다. FP는 Safe를 Unsafe로 오탐한 건수, FN은 Unsafe를 놓친 건수입니다.');
note(V,29,'Macro-F1은 클래스별 F1의 평균입니다. Unsafe Recall은 TP / (TP+FN), Safe FPR은 FP / (TN+FP)입니다.');
note(V,30,'원본 Ref는 삭제 대상을 학습한 적 없는 비교 모델입니다. 결합 확률은 모델 80%와 가장 가까운 메모리 5건의 투표 20%를 더한 값입니다.');
note(V,31,'원자료 위치는 프로젝트 안의 step5/final_eval/results 입니다. evaluation에 지표, predictions에 예측, audit에 검증 내역이 있습니다.');
note(V,32,'특징 변환은 Base에만 학습했습니다. 추가 텍스트 Holdout 100건은 팀 확장 설정입니다. 정답 관리는 팀원 A가 최종 확인할 영역입니다.');
note(V,33,'텍스트 출처    NVIDIA Aegis 2.0   ·   https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0');
note(V,34,'이미지 출처    CIFAR-10·SVHN 공식 Test와 기존 STEP2 분할입니다. 공개 Test는 step5/results/report/condition_results.json을 사용했습니다.');

console.log((await wb.inspect({kind:'table',range:"'평가 요약'!B6:I10",include:'values,formulas',maxChars:650,tableMaxRows:5,tableMaxCols:8})).ndjson);
console.log((await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!|not a function',
  options:{useRegex:true,maxResults:2},maxChars:250})).ndjson);
for(const [n,r,f] of [[S,'A1:I28','summary'],[H,'A1:I31','compare'],[T,'A1:R12','text'],[I,'A1:M12','image'],
                      [I,'N6:W13','classes'],[V,'A1:I34','audit']]){
  const pic=await wb.render({sheetName:n.name,range:r,scale:1,format:'png'});
  await fs.writeFile(path.join(scratch,f+'.png'),new Uint8Array(await pic.arrayBuffer()));
}
const file=path.join(out,'B_STEP5_텍스트_Holdout_실험결과.xlsx');
const blob=await SpreadsheetFile.exportXlsx(wb);await blob.save(file);
try{await fs.rename(file+'.inspect.ndjson',path.join(scratch,'workbook.inspect.ndjson'));}catch(e){if(e.code!=='ENOENT')throw e;}
