import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
import {fileURLToPath, pathToFileURL} from 'node:url';

const here=path.dirname(fileURLToPath(import.meta.url));
const base=path.resolve(here,'../..');
const tmp=path.join(base,'tmp/step5_excel');
const load=createRequire(path.join(tmp,'loader.cjs'));
const {Workbook,SpreadsheetFile}=await import(pathToFileURL(load.resolve('@oai/artifact-tool')));
const out=path.join(base,'outputs/step5_followup');
const preview=path.join(tmp,'rerun');
for(const d of [out,preview]) await fs.mkdir(d,{recursive:true});
const source=path.join(here,'results');
const read=async f=>JSON.parse(await fs.readFile(path.join(source,f),'utf-8'));
const {standard,fresh_holdout:hold}=await read("scoring/conditions.json");
const doc=await read("scoring/verification.json");
if(standard.length!==160||hold.length!==48||doc.status!=="PASS")throw Error("Incomplete report");
const wb=Workbook.create();
const [S,H,A,X,U,D]=["결과 요약","조건별 변화","추가 Holdout","삭제 상세","실행 비용","평가 기준"].map(n=>wb.worksheets.add(n));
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
const labels={M0:'M0 삭제 전',M1:'M1 메모리',M2:'기본 M2',M3:'M3 복원',v1:'기존 M4',v2:'새 M4',
  fixed60:'이력 제거',rate60:'학습률만 차등',no_restore:'복원 제외',common_rate:'학습률 통일',Ref:'비교 모델'};
const seq=['v2','v1','M2','M3','fixed60','rate60','no_restore','common_rate','M0','M1','Ref'];
const datasets={cifar10:'CIFAR-10',svhn:'SVHN'}, history={early:'Early',late:'Late'};
const types={model:'CNN',knn:'메모리',combined:'결합'};
const key=r=>[datasets[r.dataset],r.seed,r.scenario,history[r.history],labels[r.arm]];
const order=(a,b)=>seq.indexOf(a.arm)-seq.indexOf(b.arm)||a.case_id.localeCompare(b.case_id);
standard.sort(order);hold.sort(order);
const ids=['데이터셋','시드','요청','이력','방법'];
const quote=s=>'"'+s+'"', blank='–', classes=Array.from({length:10},(_,j)=>j);
let pct3='0.000%';
const mean=(s,k,crit)=>{
 const field=c=>"'"+s.name+"'!$"+c+"$7:$"+c+'$'+(s===X?486:150);
 const terms=Object.entries(crit).flatMap(([k,v])=>[field(k),v]).join(',');
 return 'SUMIFS('+field(k)+','+terms+')/COUNTIFS('+terms+')';
};
const data=standard.flatMap(r=>Object.keys(types).map(k=>{
 const {forget:f,retain:t,public_test:pt,validation:v}=r.data[k];
 return [...key(r),types[k],r.updates,f.prediction_gap,f.gap_reduction??blank,f.accuracy,t.accuracy,pt.accuracy,
   pt.prediction_gap,pt.cross_entropy,f.mia_auc??blank,null,t.class_accuracy[3],pt.class_accuracy[3],v.accuracy,
   v.prediction_gap,t.prediction_gap,f.cross_entropy,t.cross_entropy,r.case_id];
}));
begin(X,'삭제 전후 평가   |   같은 이미지·삭제 요청·학습 이력에서 비교',[15,10,10,12,19,11,10,16,15,13,13,15,15,13,13,17,14,14,15,14,15,14,14,33],486);
note(X,3,'방법과 예측 종류를 먼저 고르세요. Forget은 삭제할 500장, Retain은 유지할 9,500장, 공개 Test는 기존 2,000장입니다.');
note(X,4,'Gap 감소는 같은 비교 모델을 기준으로 삭제 전 Gap에서 현재 Gap을 뺀 값입니다. MIA는 CNN 단독으로만 계산합니다.');
note(X,5,'정확도는 백분율입니다. 검증 열은 2,000장 전체입니다. 후보 선정 당시 채점용 1,000장의 결과는 별도 순위표를 보세요.');
tab(X,6,[...ids,'예측','갱신','Forget Gap','Gap 감소','Forget','Retain','공개 Test','Test Gap','Test 손실','MIA AUC','0.5와 거리',
 '유지 클래스 3','Test 클래스 3','검증 정확도','검증 Gap','Retain Gap','Forget 손실','Retain 손실','조건 ID'],
 data,{I:gap,J:delta,K:pct,L:pct,M:pct,N:gap,O:ce,P:gap,Q:gap,R:pct,S:pct,T:pct,U:gap,V:gap,W:ce,X:ce},'DeletionMetrics');
fv(X,'C7:E486').horizontalAlignment='center';
fv(X,'Y7:Y486').horizontalAlignment='center';
for(let i=0;i<data.length;i++){
 if(data[i][5]==='CNN')fx(X,'Q'+(i+7),'ABS(P'+(i+7)+'-0.5)');
 else cell(X,'Q'+(i+7),blank);
}
begin(A,'추가 Holdout   |   모델 3개를 같은 500장에서 채점',[15,9,11,11,18,12,11,13,13,13,...classes.map(()=>13)],150);
note(A,3,'공식 Test에서 예전에 사용하지 않은 ID를 골랐습니다. 새 M4와 기존 M4, 비교 모델이 모두 이 추가 Holdout의 같은 이미지를 분류했습니다.');
note(A,4,'마지막 열 10개는 클래스별 정확도입니다. 각 클래스의 분모는 50장입니다. S2·Late의 클래스 3은 주황색으로 표시했습니다.');
note(A,5,'표의 Gap은 추가 Holdout에서의 값입니다. 삭제 대상의 Forget Gap은 삭제 상세에 있습니다. 첫 평가에 쓴 기존 Holdout 점수는 섞지 않았습니다.');
const fresh=hold.flatMap(r=>Object.keys(types).map(k=>[...key(r),types[k],r.samples,r.data[k].accuracy,
    r.data[k].prediction_gap??blank,r.data[k].cross_entropy,...r.data[k].class_accuracy]));
tab(A,6,[...ids,'예측','장수','정확도','Gap','손실',...classes.map(i=>'클래스 '+i)],fresh,
   {I:pct,J:gap,K:ce,...Object.fromEntries(classes.map(k=>[addr(k+10),pct]))},'FreshHoldout');
fv(A,'C7:E150').horizontalAlignment='center';
fresh.forEach((r,i)=>{if(r[2]==='S2'&&r[3]==='Late')fv(A,'O'+(7+i)).fill=bad});

begin(U,'계산 비용   |   실제 갱신 수와 선택한 가중치의 시점',[15,9,11,11,18,14,11,11,13,17,15,14,14,13,16,14],166);
note(U,3,'갱신 초는 이번에 측정한 미세조정·손실 검사·가중치 복원 시간입니다. M3는 이전 실험의 재학습 시간입니다. 새 M4의 첫 측정값은 8.55초입니다.');
note(U,4,'Base·비교 학습·메모리 시간은 과거 기록입니다. 메모리는 삭제 후 상태를 재사용했습니다. 이전 시간들을 이번 실행 시간에 더하지 않았습니다.');
note(U,5,'예측·채점 초는 일반 평가 14,000장 기준입니다. 두 시간 모두 M0~M3·기존 M4는 이전 기록입니다. 대시는 미측정 또는 해당 없음입니다.');
tab(U,6,[...ids,'학습률','실행','선택','갱신 초','측정 작업','Base 초','비교 학습 초','메모리 초','예측 초','채점 초','용량 MiB'],
 standard.map(x=>[...key(x),x.rate??blank,x.updates,x.selected,x.fit_seconds??blank,
   x.arm==='M3'?'이전 재학습':['M0','M1'].includes(x.arm)?'갱신 없음':'미세조정',x.base_train_seconds,x.reference_train_seconds,
   x.historical_memory_seconds??blank,x.prediction_seconds,x.evaluation_seconds,x.checkpoint_bytes?x.checkpoint_bytes/1048576:blank]),
 {G:lr,J:'0.000',L:'0.000',M:'0.000',N:'0.000',O:'0.000',P:'0.000',Q:'0.00'},'RunCost');
fv(U,'C7:E166').horizontalAlignment='center';fv(U,'K7:K166').horizontalAlignment='center';
begin(H,'조건별 변화   |   새 M4가 기존 M4보다 나빠진 조건도 표시',[15,9,10,9,14,13,14,13,14,15,15,14],28);
note(H,3,'차이는 새 M4에서 기존 M4를 뺀 값입니다. 초록은 개선, 주황은 악화입니다. 정확도 차이의 단위는 %p입니다.');
note(H,4,'앞쪽 Gap은 삭제 대상에서 계산합니다. 뒤쪽 Holdout 열의 두 정확도는 같은 추가 평가 이미지에서 계산합니다.');
const main=standard.filter(r=>r.arm==='v2');
cell(H,'K5','추가 Holdout 정확도');
fv(H,'K5:M5').fill=navy;fv(H,'K5:M5').font=font(10,'#FFFFFF',true);fv(H,'K5:M5').rowHeight=21;
tab(H,6,[...ids.slice(0,4),'기존 Gap','새 Gap','Gap 차이','유지 차이','Test 차이','기존 M4','새 M4','차이 (%p)'],
 main.map(r=>[...key(r).slice(0,4),...buf(8)]),{F:gap,G:gap,H:delta,I:pp,J:pp,K:pct,L:pct,M:pp});
fv(H,'C7:E22').horizontalAlignment='center'; H.freezePanes.freezeRows(6);
for(let i=7;i<=22;i++){
 const common={B:'B'+i,C:'C'+i,D:'D'+i,E:'E'+i,G:quote('CNN')};
 const by=m=>({...common,F:quote(labels[m])});
 for(const [col,sh,kid] of [['F',X,'v1'],['G',X,'v2'],['K',A,'v1'],['L',A,'v2']])fx(H,col+i,mean(sh,'I',by(kid)));
 for(const [col,k] of [['I','L'],['J','M']]) fx(H,col+i,'ROUND(100*('+mean(X,k,by('v2'))+'-'+mean(X,k,by('v1'))+'),10)');
 fx(H,'H'+i,'G'+i+'-F'+i);fx(H,'M'+i,'ROUND(100*(L'+i+'-K'+i+'),10)');
}
color(H,'H7:H22',false);for(const col of 'IJM')color(H,col+'7:'+col+'22',true);
note(H,24,'삭제 대상의 Gap은 16개 중 11개에서 줄고 5개에서 커졌습니다. 특히 S2·Late에서 개선 폭이 컸습니다.');
note(H,25,'S1은 클래스마다 50장씩, S2는 클래스 3에서만 500장을 삭제합니다. 시드와 요청이 같으면 두 이력의 삭제 대상도 같습니다.');

begin(S,'STEP5 ②~④   |   새 M4의 삭제 효과와 추가 Holdout 평가',[20,13,15,15,17,16,15,15],35);
note(S,3,'CIFAR-10·SVHN × 시드 21·42 × S1·S2 × Early·Late의 16개 조건에 같은 비중을 주었습니다. 새 M4는 앞서 Validation으로 고정했습니다.');
bar(S,5,'I','1    삭제 효과와 비용  ·  CNN 단독  ·  비교 모델은 삭제할 이미지를 처음부터 학습하지 않았습니다.');
tab(S,6,['방법','평균 갱신','Forget Gap ↓','Gap 감소율¹','Retain ↑','공개 Test ↑','MIA AUC','0.5와 거리 ↓'],
 seq.slice(0,8).map(k=>[labels[k],...buf(7)]),{C:'0',D:gap,E:'+0.00%;-0.00%;0.00%',F:pct,G:pct,H:gap,I:gap});
for(let j=7;j<=14;j++){
 for(const [col,src] of [['C','H'],['D','I'],['F','L'],['G','M'],['H','P'],['I','Q']])
    fx(S,col+j,mean(X,src,{F:'B'+j,G:quote('CNN')}));
 fx(S,'E'+j,'1-D'+j+'/$D$8');
}
fv(S,'B7:I7').fill=green;
note(S,15,'¹ 기존 M4의 평균 Forget Gap 대비 감소율입니다. 0.5와 거리는 조건별 |MIA AUC − 0.5|의 평균입니다.');
note(S,16,'새 M4는 기존보다 평균 10회 더 학습했습니다. 평균 Forget Gap이 작아졌지만 MIA의 0.5와 거리는 조금 커졌습니다.',true);
bar(S,18,'I','2    추가 Holdout  ·  기존 평가에서 쓰지 않은 500장을 두 버전과 비교 모델이 함께 분류했습니다.');
tab(S,19,['데이터셋','예측','기존 정확도','새 정확도','차이 (%p)','비교 정확도','기존 Gap','새 Gap'],
 Object.values(datasets).flatMap(v=>['CNN','결합'].map(k=>[v,k,...buf(6)])),
 {D:pct3,E:pct3,F:pp,G:pct3,H:gap,I:gap});
for(let j=20;j<=23;j++){
 for(const [col,k,m] of [['D','I','v1'],['E','I','v2'],['G','I','Ref'],['H','J','v1'],['I','J','v2']])
   fx(S,col+j,mean(A,k,{B:'B'+j,G:'C'+j,F:quote(labels[m])}));
 fx(S,'F'+j,'ROUND(100*(E'+j+'-D'+j+'),10)');
}
color(S,'F20:F23',true);
note(S,24,'첫 Holdout 평가 자료는 그대로 보존했습니다. 추가 Holdout은 데이터셋마다 500장이며, 같은 500장에서 8개 조건을 비교했습니다.');
bar(S,26,'I','3    S2 · Late  ·  삭제 대상과 같은 클래스에 속하는 새로운 이미지의 정확도');
tab(S,27,['데이터셋','클래스 3','기존 정확도','새 정확도','차이 (%p)','비교 정확도','장수'],
 [['CIFAR-10','고양이',...buf(4),50],['SVHN','숫자 3',...buf(4),50]],{D:pct,E:pct,F:pp,G:pct});
for(let j=28;j<=29;j++){
 for(const [col,m] of [['D','v1'],['E','v2'],['G','Ref']])
   fx(S,col+j,mean(A,'O',{B:'B'+j,G:quote('CNN'),F:quote(labels[m]),D:quote('S2'),E:quote('Late')}));
 fx(S,'F'+j,'100*(E'+j+'-D'+j+')');
}
note(S,30,'추가 Holdout에서 두 시드의 CNN 단독 정확도를 평균했습니다. 두 클래스 모두 개선됐지만 고양이 정확도는 여전히 33%입니다.');
note(S,32,'조건별 변화에는 악화된 경우도 표시했습니다. Aegis 텍스트는 별도 모델이므로 이전 평가를 그대로 사용합니다.');
S.freezePanes.freezeRows(3);

begin(D,'실험 범위와 해석   |   학습률, 종료 기준, 비용, 정답 분리',[20,16,16,16,16,17,18,17],38);
note(D,3,'방향 A를 유지한 채 이미지 미세조정 규칙을 바꿨습니다. 기존 모델과 분할, Aegis, 웹 통합, 팀 제출 자료는 변경하지 않았습니다.');
bar(D,5,'I','1    실제 설정  ·  초기 CNN과 유지 데이터의 배치 순서를 고정하고 Adam을 새로 시작했습니다.');
const recipes=['v2','v1','M2','fixed60','rate60','no_restore','common_rate'];
const config=await read('models/method_config.json');
const byHistory=h=>Object.entries(config).find(e=>e[0].endsWith('_'+h))[1];
tab(D,6,['설정','Early 학습률','Late 학습률','Early 한도','Late 한도','Early 점검','Late 점검'],
 recipes.map(k=>{const e=byHistory('early')[k],l=byHistory('late')[k];
  return [labels[k],e.rate,l.rate,e.cap,l.cap,e.monitor.length?'10·20회':'없음',l.monitor.length?'사용':'없음'];}),
 {C:lr,D:lr});
fv(D,'G7:H13').horizontalAlignment='center';
note(D,14,'새 M4는 Early 8건 중 3건에서 20회까지 학습한 뒤 손실이 더 낮았던 10회째 가중치를 복원했습니다. 한도 전에 멈춘 경우는 없었습니다.');
note(D,15,'이력 제거는 모든 이력에서 같은 설정입니다. 이력 쌍의 합계 120회는 새 M4와 같지만 이력별 갱신 수와 검증 비용은 다릅니다.');
note(D,16,'학습률 통일은 새 M4와 이력별 갱신 수와 점검 횟수까지 같게 맞췄습니다. M3는 Early 200회, Late 40회를 재실행한 이전 결과입니다.');
note(D,17,'학습 시점은 실제 배치 기록에서 삭제 대상이 마지막으로 나온 스텝으로 정했습니다. 전체 200회 중 100회 이하면 Early 설정을 적용합니다.');
bar(D,19,'I','2    추가 Holdout은 학생이 정답을 따로 보관한 로컬 평가입니다. 팀이 사용한 첫 Holdout을 대체하지 않습니다.');
const time=v=>new Date(Date.parse(v)+9*3600000).toISOString().slice(0,19).replace('T',' ');
for (const [i,k,txt] of [[20,'plan_locked_at','방법·대조군 확정'],[21,'finalized_at','입력·체크포인트·해시 확정'],
 [22,'predictions_committed_at','전체 예측 저장 완료'],[23,'scoring_completed_at','정답 대조와 검산 완료']]){
 cell(D,'B'+i,txt);cell(D,'E'+i,time(doc[k])+'  한국 시간');fv(D,'B'+i+':I'+i).rowHeight=18;
}
note(D,24,'두 시드의 기존 공개 Test와 Holdout을 합쳐 모든 ID를 제외했습니다. 공식 Train·Test에서 픽셀이 같은 중복도 제외했습니다.');
note(D,25,'정답을 분리한 뒤 예측 파일을 모두 저장했습니다. 첫 채점에서 M1 용량 누락을 확인해 미기록으로 두고, 같은 파일로 다시 채점했습니다.');
note(D,26,'가중치와 예측을 바꾸지 않았습니다. 원본 ID 오류는 0건입니다. 이 결과는 시드와 학습 조건을 바꿔 같은 표본을 평가한 기술 통계입니다.');
bar(D,28,'I','3    지표와 원자료');
note(D,29,'Gap은 두 모델의 클래스별 확률 차이의 절댓값을 더하고 2로 나눈 값의 표본 평균입니다. Forget Gap은 삭제할 이미지에서 계산합니다.');
note(D,30,'같은 메모리를 쓰는 삭제 후 모델과 비교 모델의 결합 Gap은 CNN Gap의 80%입니다. 메모리 Gap 0만으로 모델 삭제를 입증할 수 없습니다.');
note(D,31,'MIA는 음의 분류 손실로 학습에 포함된 표본을 얼마나 구별하는지 봅니다. 같은 표본 ID를 사용해 S1은 500 대 500, S2는 200 대 200입니다.');
note(D,32,'새 M4의 갱신·점검 시간 중앙값은 0.163초, 기존은 0.092초입니다. 첫 측정에 큰 편차가 있어 시간만으로 순위를 정하기 어렵습니다.');
note(D,33,'프로젝트의 step5/followup_v2/results 안에 설정, 체크포인트, 예측, 지표가 있습니다. 정답은 data/private 아래에 별도로 보관했습니다.');
note(D,34,'이 표의 수치는 scoring/conditions.json에서 가져왔습니다. 검산과 오류 처리 기록은 scoring/verification.json과 scoring_attempts.jsonl에 있습니다.');
note(D,35,'앞서 확정된 규칙을 검증했습니다. 추가 Holdout과 재사용한 공개 Test 점수로 모델을 다시 선택하거나 학습 설정을 수정하지 않았습니다.');
console.log((await wb.inspect({kind:'table',range:"'결과 요약'!B6:I9",tableMaxRows:4,tableMaxCols:8,maxChars:440})).ndjson);
console.log((await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#CALC!|not a function',
  options:{useRegex:true,maxResults:2},maxChars:200})).ndjson);
for(const [s,range,id] of [[S,'A1:I32','summary'],[H,'A1:M25','pair'],[D,'A1:I35','design'],
  [X,'A1:Q9','normal'],[X,'R6:Y9','normal2'],[A,'A1:P9','hold'],[U,'A1:Q9','cost']]){
 const img=await wb.render({sheetName:s.name,range,scale:.9,format:'png'});
 await fs.writeFile(path.join(preview,id+'.png'),new Uint8Array(await img.arrayBuffer()));
}
const file=path.join(out,'STEP5_새M4_삭제효과와_추가Holdout.xlsx');
await(await SpreadsheetFile.exportXlsx(wb)).save(file);
try{await fs.rename(file+'.inspect.ndjson',path.join(preview,'inspect.ndjson'));}catch(e){if(e.code!=='ENOENT')throw e;}
