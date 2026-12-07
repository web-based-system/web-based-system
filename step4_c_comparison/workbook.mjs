import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
import {fileURLToPath,pathToFileURL} from 'node:url';

const root=path.dirname(fileURLToPath(import.meta.url));
const preview=process.argv.includes('--preview');
const combo=process.argv.includes('--combination');
const dest=path.join(combo?path.join(root,'combination'):root,'report',preview?'preview':'final');
const packageRoot=path.resolve(path.dirname(process.execPath),'..','node_modules');
const resolve=createRequire(path.join(packageRoot,'_workbook_.cjs'));
const {Workbook,SpreadsheetFile}=await import(pathToFileURL(resolve.resolve('@oai/artifact-tool')).href);
const input=JSON.parse(await fs.readFile(path.join(dest,'tables.json'),'utf8'));
const {tables,keys,names,settings,chosen,preference}=input;
if(combo!==(input.design==='learning_rate_by_steps'))throw Error('Unexpected comparison design');
const highlighted=combo?'lr_steps':chosen;
const wb=Workbook.create(), navy='#213756',blue='#21538B',gray='#3E5267',light='#EAF0F6',green='#D9EEE6';
const pct='0.00%',delta='+0.00;-0.00;0.00',smallDelta='+0.0000;-0.0000;0.0000',four='0.0000',seconds='0.000',integer='#,##0';
const controlName=names.default;
const titles={pairs:'조합 차이',validation:'Validation 선정',A:'표 A 고정 CNN',B:'표 B 삭제 결과',cost:'표 B-2 실험 비용',C:'표 C 클래스별',stops:'조기 종료 이력',common:'공통 학습 비용',controls:'공통 M0 M1 M3'};
const descriptions={
  pairs:'같은 데이터·시드·시나리오·이력 안에서 조합 값에서 비교 설정 값을 뺐습니다. 모든 행은 공통 paired_original Reference 기준입니다. Forget Gap Δ는 음수, Retain·Test 정확도 차이는 양수일 때 개선입니다.',
  A:'B2의 Base CNN 8개를 데이터 조건별로 기록했습니다. 시드와 S1·S2별 Base, 분할, 삭제 요청을 B2에서 그대로 불러왔습니다. Test는 Public Test입니다.',
  B:'한 행은 후보 × 데이터 조건 × Early/Late × 예측 방식 × Reference 정책입니다. 주 비교는 같은 paired_original 기준입니다. Δ는 같은 조건·예측 방식·정책의 B2 기본 M2 대비입니다.',
  cost:'각 조건의 Original과 Reference를 Early·Late에서 미세조정한 비용입니다. Base·이력은 재사용한 비용입니다. Memory Bank 시간은 네 번의 삭제 스냅샷 처리 합계이며, 예측용 공통 캐시 준비 시간은 공통 학습 비용 시트에 있습니다.',
  C:'Public Test의 클래스별 정확도입니다. CIFAR-10의 0~9는 airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck 순이며, SVHN은 숫자 0~9입니다. 같은 B2 대비 변화가 가장 작은 클래스와 S2 삭제 대상인 클래스 3의 변화도 기록했습니다.',
  validation:'CIFAR-10 · seed 21 · S1의 Early와 Late를 비교했습니다. 두 곳 모두 기본 M2 이상의 정확도를 기록한 변경안 중 평균 Validation Gap이 가장 작은 후보를 선정했습니다. 동률이면 평균 정확도, 손실 순입니다.',
  stops:'각 Original의 10스텝 간격 Validation CNN Loss입니다. 2회 연속 비개선이면 종료하고 확인 지점 중 최저 Loss를 복원했습니다. Reference에도 Original과 같은 실행 및 복원 Step을 적용했습니다.',
  common:'모든 후보가 함께 쓰는 B2의 최초·추가 학습 비용입니다. 이력은 Original Early·Late와 Reference Early·Late 합계입니다. B3 공유 예측 캐시의 준비 시간은 각 데이터 조건에서 한 번만 계산했습니다.',
  controls:'같은 B2에서 검증한 M0(삭제 전), M1(메모리만 삭제), M3(이전 체크포인트에서 재실행)입니다. 같은 이력의 Reference와 대조한 M3 결과와 세 방법의 클래스별 Public Test 정확도를 포함합니다.'
};
if(combo){
  descriptions.validation='CIFAR-10·시드 21·S1에서 기존 선정 규칙을 네 설정에 적용한 결과입니다. Early·Late 모두 B2 기본 M2 이상의 정확도를 유지한 후보 중 평균 Validation Gap이 가장 작은 조건을 표시했습니다.';
  descriptions.common='같은 B2 Base 및 이력을 모든 설정에서 재사용했습니다. 기존 단일 변경 실험과 이번 2개 항목 조합의 예측 캐시 준비 시간은 해당 실행에서 각각 측정했습니다.';
}
const summary=wb.worksheets.add('비교 요약'), grouped=wb.worksheets.add('조건별 비교');
const sheets=Object.fromEntries(Object.keys(titles).filter(k=>tables[k]).map(k=>[k,wb.worksheets.add(titles[k])]));
const col=i=>{let a=''; for(i++;i;i=Math.floor((i-1)/26))a=String.fromCharCode(65+(i-1)%26)+a;return a;};
const rect=(s,row,c,height,width)=>s.getRangeByIndexes(row-1,c-1,height,width);
function section(s,row,width,title,sub=false){
  const a=rect(s,row,1,1,width);a.merge();a.values=[[title]];a.format.fill=sub?light:navy;
  a.format.font={name:'Malgun Gothic',size:sub?10:row===1?17:11,color:sub?gray:'#FFFFFF',bold:!sub};
  a.format.verticalAlignment='center';a.format.wrapText=sub;a.format.rowHeight=sub?32:row===1?37:26;
}
function header(s,row,fields){const h=rect(s,row,1,1,fields.length);h.values=[fields];h.format.fill=blue;h.format.font={name:'Malgun Gothic',size:10,bold:true,color:'#FFFFFF'};h.format.wrapText=true;h.format.verticalAlignment='center';h.format.rowHeight=32;}
function intro(s,title,note,w){s.showGridLines=false;section(s,1,w,title);section(s,2,w,note,true);}
function formatFor(h){
  if(h.includes('Δ(pp)')||h.includes('(pp)'))return delta;
  if(h.includes('Δ Gap')||h.includes('거리 Δ')||h.includes('Gap Δ')||h.includes('Loss Δ')||h==='MIA AUC Δ')return smallDelta;
  if(h.endsWith(' Acc')||h==='매크로 평균'||/^\d$/.test(h))return pct;
  if(/Gap|Loss|MIA AUC|최대 확률차/.test(h))return four;
  if(h.includes('(초')||h.includes('(MB)'))return seconds;
  if(/Step|파라미터|업데이트|횟수|에포크|Grad Update|수$/.test(h)&&!h.includes('(E/L)'))return integer;
}
function width(h){
  if(h.includes('SHA256')||h.includes('해시'))return 470;
  if(h.endsWith('ID'))return h.startsWith('분할')||h.startsWith('삭제 요청')?188:325;
  if(h==='바꾼 설정'||h==='FT 설정')return 400;
  if(h==='검증 리포트')return 510;
  if(h==='장비')return 215;
  if(h==='조건')return 154;
  if(h==='후보')return 150;
  if(h==='Reference 정책'||h==='선택 여부'||h.includes('평가 실험'))return 177;
  if(h.includes('최저 변화 클래스'))return 240;
  if(h==='최저 클래스'||h==='기록 출처')return 145;
  if(/^\d$/.test(h))return 80;
  return Math.max(84,Math.min(198,Array.from(h).reduce((n,c)=>n+(c.charCodeAt(0)>255?13:7),27)));
}
for(const [key,t] of Object.entries(tables)){
  const s=sheets[key], w=t.headers.length, n=t.rows.length;
  intro(s,titles[key],descriptions[key],Math.min(9,w));
  const area=rect(s,4,1,n+1,w);area.values=[t.headers,...t.rows];area.format.font={name:'Malgun Gothic',size:10,color:navy};
  const table=s.tables.add(area.address.split('!').pop(),true,'Runs_'+key);table.style='TableStyleLight9';
  header(s,4,t.headers);rect(s,5,1,n,w).format.rowHeight=20;
  for(const [i,h] of t.headers.entries()){
    rect(s,4,i+1,n+1,1).format.columnWidthPx=width(h);const f=formatFor(h);if(f)rect(s,5,i+1,n,1).setNumberFormat(f);
  }
  s.freezePanes.freezeRows(4);
}
const field=(key,h)=>{const i=tables[key].headers.indexOf(h);if(i<0)throw Error('Missing '+key+' '+h);return col(i);};
const asObjects=t=>t.rows.map(row=>Object.fromEntries(t.headers.map((h,i)=>[h,row[i]])));
const valTable=tables.validation;
for(const [meanName,metric] of [['평균 Val Acc','Val Acc'],['평균 Val Gap','Val Gap'],['평균 Val Loss','Val Loss']]){
  const target=field('validation',meanName),source=field('validation',metric);
  sheets.validation.getRange(target+'5:'+target+(4+valTable.rows.length)).formulas=valTable.rows.map((row,i)=>{
    const first=5+i-(i%2);return [`=AVERAGE(${source}$${first}:${source}$${first+1})`];
  });
}
const bData=asObjects(tables.B), bRows=new Map();
if(combo){
  const lookup=new Map(bData.map((v,i)=>[[v['평가 실험 ID'],v['예측 기준']].join('|'),i+5]));
  const pairs=asObjects(tables.pairs);
  for(const [target,source,multiplier] of [['Forget Gap Δ','Forget Gap',1],['Retain Δ(pp)','Retain Acc',100],['Test Δ(pp)','Test Acc',100],['MIA AUC Δ','MIA AUC',1],['FT 시간 Δ(초)','FT·Replay(초)',1],['추가 Step','실행 Step',1]]){
    const c=field('pairs',target),s=field('B',source);
    sheets.pairs.getRange(c+'5:'+c+(pairs.length+4)).formulas=pairs.map(p=>{
      const reference=id=>{const r=lookup.get([p[id],p['예측 기준']].join('|'));if(!r)throw Error('Missing paired metric');return `'${titles.B}'!${s}${r}`;};
      return [`=${multiplier}*(${reference('조합 평가 실험 ID')}-${reference('비교 평가 실험 ID')})`];
    });
  }
}
const matched=r=>[r['조건'],r['시점'],r['예측 기준'],r['Reference 정책']].join('|');
bData.forEach((r,i)=>{if(r['B']==='B2') bRows.set(matched(r),i+5);});
for(const [fieldName,src,mode] of [['Δ Gap(기본 M2 대비)','Forget Gap','gap'],['Retain Δ(pp)','Retain Acc','pp'],['Test Δ(pp)','Test Acc','pp'],['MIA 거리 Δ','MIA AUC','mia']]){
  const c=field('B',src),cc=field('B',fieldName);
  sheets.B.getRange(cc+'5:'+cc+(4+bData.length)).formulas=bData.map((r,i)=>{
    const here=c+(i+5),base=c+'$'+bRows.get(matched(r));
    return [mode==='mia'?`=ABS(${here}-0.5)-ABS(${base}-0.5)`:mode==='pp'?`=100*(${here}-${base})`:`=${here}-${base}`];
  });
}
const classStart=field('C','0'),classEnd=field('C','9'),classAvg=field('C','매크로 평균');
sheets.C.getRange(classAvg+'5:'+classAvg+(4+tables.C.rows.length)).formulas=tables.C.rows.map((r,i)=>[`=AVERAGE(${classStart}${i+5}:${classEnd}${i+5})`]);

const srcRange=(k,f)=>{const c=field(k,f);return `'${titles[k]}'!$${c}$5:$${c}$${4+tables[k].rows.length}`;};
function aggregate(value,criteria,fn='AVERAGEIFS'){
  const args=[];if(value)args.push(srcRange('B',value));
  for(const [k,v] of Object.entries(criteria))args.push(srcRange('B',k),v);
  return '='+fn+'('+args.join(',')+')';
}
const mainDefs=['Test Acc','Test Δ(pp)','Retain Acc','Retain Δ(pp)','Forget Gap','Δ Gap(기본 M2 대비)','MIA AUC','실행 Step','FT·Replay(초)'];
const displayHead=['후보','비교 설정','Public Test Acc','Test Δ (pp)','Retain Acc','Retain Δ (pp)','Forget Gap','Gap Δ','MIA AUC','실행 Step','FT 시간 (초)'];
const short={default:'lr 0.0001 · 50스텝',lr:'lr 0.0002',steps:'100스텝',stop:'Validation 조기 종료',layers:'분류층만 학습',balanced:'클래스당 5장 / 배치'};
if(combo)Object.assign(short,{lr:'0.0002 · 50스텝',steps:'0.0001 · 100스텝',lr_steps:'0.0002 · 100스텝'});
const standard=(name,kind)=>({'후보':name,'예측 기준':kind,'Reference 정책':'"paired_original"'});
const summaryNums=[];
function summaryBlock(start,kind){
  header(summary,start,displayHead);
  for(const [i,k] of keys.entries()){
    const r=start+1+i,area=rect(summary,r,1,1,11);
    rect(summary,r,1,1,2).values=[[names[k],short[k]]];
    rect(summary,r,3,1,9).formulas=[mainDefs.map(f=>aggregate(f,standard('$A'+r,'"'+kind+'"')))];
    area.format.font={name:'Malgun Gothic',size:10,color:navy,bold:k===highlighted};area.format.rowHeight=27;
    if(k===highlighted)area.format.fill=green;
    for(const [j,f] of [pct,delta,pct,delta,four,smallDelta,four,'0.0',seconds].entries())rect(summary,r,j+3,1,1).setNumberFormat(f);
    if(kind==='CNN')summaryNums.push({k,r});
  }
}
const count=input.profiles.length*2;
intro(summary,combo?'C. 미세조정 조합  |  학습률 0.0002 × 100스텝':'C. 미세조정 개선  |  채널 확대 + 가중치 감쇠 B2',`CIFAR-10·SVHN의 데이터 조건 ${input.profiles.length}개 × Early·Late를 같은 비중으로 평균했습니다. 주 지표는 CNN 단독·동일 Reference 대비입니다. 녹색은 ${combo?'새로 실행한 조합':'Validation에서 선정한 후보'}입니다.`,11);
summaryBlock(4,'CNN');
const second=6+keys.length;section(summary,second,11,'결합 예측  |  동일 모델의 CNN 80% + 고정 Memory 확률 20%');summaryBlock(second+1,'결합');
let row=second+keys.length+3;
if(combo){
  section(summary,row++,11,'조합을 적용한 효과  |  조합 값 − 각 비교 설정 값');
  header(summary,row++,['비교 설정','예측 기준','Forget Gap Δ','Retain Δ (pp)','Test Δ (pp)','MIA AUC Δ','FT 시간 Δ (초)','추가 Step','Gap 감소 수','세 지표 동시 충족','이력 수']);
  for(const kind of ['CNN','결합'])for(const key of ['default','lr','steps']){
    const r=row++,filters=[srcRange('pairs','비교 설정'),'$A'+r,srcRange('pairs','예측 기준'),'$B'+r];
    rect(summary,r,1,1,2).values=[[names[key],kind]];
    const gapTest=[srcRange('pairs','Forget Gap Δ'),'"<0"'];
    const counts=extra=>'=COUNTIFS('+[...filters,...extra].join(',')+')';
    const metrics=['Forget Gap Δ','Retain Δ(pp)','Test Δ(pp)','MIA AUC Δ','FT 시간 Δ(초)','추가 Step'];
    rect(summary,r,3,1,9).formulas=[[
      ...metrics.map(h=>'=AVERAGEIFS('+[srcRange('pairs',h),...filters].join(',')+')'),counts(gapTest),
      counts([...gapTest,srcRange('pairs','Retain Δ(pp)'),'">=0"',srcRange('pairs','Test Δ(pp)'),'">=0"']),counts([])]];
    rect(summary,r,1,1,11).format.font={name:'Malgun Gothic',size:10,color:navy};rect(summary,r,1,1,11).format.rowHeight=23;
    [smallDelta,delta,delta,smallDelta,'+0.000;-0.000;0.000',integer,integer,integer,integer].forEach((f,i)=>rect(summary,r,i+3,1,1).setNumberFormat(f));
  }
  row++;
}
section(summary,row++,11,combo?'조합 결과 해석':'선정 결과와 해석');
function note(label,body){
  const labelArea=rect(summary,row,1,1,2);labelArea.merge();labelArea.values=[[label]];
  labelArea.format.font={name:'Malgun Gothic',size:10,color:blue,bold:true};labelArea.format.fill=light;
  const a=rect(summary,row,3,1,9);a.merge();a.values=[[body]];a.format.font={name:'Malgun Gothic',size:10,color:gray};
  a.format.wrapText=true;rect(summary,row++,1,1,11).format.rowHeight=33;
}
const sz=x=>x.toFixed(4),pp=x=>(x>0?'+':'')+x.toFixed(2),dd=x=>(x>0?'+':'')+x.toFixed(4);
const v=asObjects(tables.validation), pick=v.filter(r=>r['후보']===names[chosen]);
const mean=(a,k)=>a.reduce((x,r)=>x+r[k],0)/a.length;
const baseV=v.filter(r=>r['후보']===controlName);
if(combo){
  const joint=input.summaries.lr_steps,base=input.summaries.default['전체'],diff=input.contrasts;
  const newVal=v.filter(r=>r['후보']===names.lr_steps),oldVal=v.filter(r=>r['후보']===names.steps);
  note('실험 범위','기존 단일 변경 결과를 본 뒤 학습률과 스텝 수의 조합을 추가했습니다. B2는 채널 확대 + 가중치 감쇠이며, 네 설정 모두 동일한 B2 체크포인트로 시작했습니다.');
  note('기본 M2와의 차이',`CNN Forget Gap ${sz(base['Forget Gap'])} → ${sz(joint['전체']['Forget Gap'])}. Retain 정확도는 ${pp(joint['전체']['Retain Δ(pp)'])}pp, Public Test는 ${pp(joint['전체']['Test Δ(pp)'])}pp 변했습니다.`);
  note('동일한 100스텝',`학습률만 0.0001에서 0.0002로 올렸을 때 Forget Gap Δ ${dd(diff.steps.CNN['전체']['Forget Gap'])}, Retain ${pp(100*diff.steps.CNN['전체']['Retain Acc'])}pp, Public Test ${pp(100*diff.steps.CNN['전체']['Test Acc'])}pp입니다. 두 설정은 같은 Retain 5,000장을 같은 순서로 학습했습니다.`);
  note('동일한 학습률',`학습률 0.0002에서 50스텝을 100스텝으로 늘리면 Forget Gap Δ ${dd(diff.lr.CNN['전체']['Forget Gap'])}, Retain ${pp(100*diff.lr.CNN['전체']['Retain Acc'])}pp, Public Test ${pp(100*diff.lr.CNN['전체']['Test Acc'])}pp입니다. 추가 50스텝에는 다른 Retain 2,500장을 사용했습니다.`);
  note('기존 B3의 선정 기준',`대표 Validation에서 기본 M2 대비 두 이력의 정확도 유지가 필요합니다. 기본·기존 B3·조합의 평균 Val Gap은 ${sz(mean(baseV,'Val Gap'))}, ${sz(mean(oldVal,'Val Gap'))}, ${sz(mean(newVal,'Val Gap'))}입니다. 같은 기준을 네 설정에 적용한 결과는 ${short[preference]}입니다.`);
  note('Early와 Late',`조합의 기본 M2 대비 Forget Gap Δ는 Early ${dd(joint.Early['Δ Gap(기본 M2 대비)'])}, Late ${dd(joint.Late['Δ Gap(기본 M2 대비)'])}입니다. Public Test 차이는 각각 ${pp(joint.Early['Test Δ(pp)'])}pp, ${pp(joint.Late['Test Δ(pp)'])}pp입니다.`);
  note('통제한 조건','매 배치 50장, 전체 계층, 새 Adam, 무작위 Retain을 사용했습니다. 각 Original·Reference에서 첫 50개 배치와 손실은 학습률 단독 실험과, 전체 100개 배치는 스텝 단독 실험과 일치했습니다.');
}else{
note('Validation으로 선정',`${names[chosen]} (${short[chosen]}). CIFAR-10·시드 21·S1의 평균 Val Acc ${(100*mean(baseV,'Val Acc')).toFixed(2)}% → ${(100*mean(pick,'Val Acc')).toFixed(2)}%, Val Gap ${sz(mean(baseV,'Val Gap'))} → ${sz(mean(pick,'Val Gap'))}.`);
if(input.summaries[chosen]){
  const c=input.summaries[chosen],a=c['전체'];
  note('정식 평가',`선정 후보의 기본 M2 대비 Forget Gap Δ ${dd(a['Δ Gap(기본 M2 대비)'])}, Retain ${pp(a['Retain Δ(pp)'])}pp, Public Test ${pp(a['Test Δ(pp)'])}pp입니다. ${count}개 조건·이력 중 ${a['Gap 개선 수']}개에서 Gap이 줄었고, 그중 ${a['세 지표 동시 충족 수']}개에서 두 정확도도 유지됐습니다.`);
  note('이력에 따른 차이',`선정 후보의 Forget Gap Δ는 Early ${dd(c.Early['Δ Gap(기본 M2 대비)'])}, Late ${dd(c.Late['Δ Gap(기본 M2 대비)'])}입니다. Public Test 차이는 각각 ${pp(c.Early['Test Δ(pp)'])}pp, ${pp(c.Late['Test Δ(pp)'])}pp입니다.`);
  if(c.S1&&c.S2)note('삭제 시나리오 차이',`S1(10개 클래스에서 50장씩 삭제)에서 ${short[chosen]}의 Forget Gap Δ는 ${dd(c.S1['Δ Gap(기본 M2 대비)'])}, Test는 ${pp(c.S1['Test Δ(pp)'])}pp입니다. S2(클래스 3에서 500장 삭제)에서는 Gap ${dd(c.S2['Δ Gap(기본 M2 대비)'])}, Test ${pp(c.S2['Test Δ(pp)'])}pp입니다.`);
}
if(input.summaries.lr) {
  const lr=input.summaries.lr['전체'];
  note('같은 학습 예산',`기본 M2와 학습률 변경은 모두 50회 × 50장, 같은 순서의 Retain 2,500장과 동일한 전체 파라미터를 사용했습니다. 학습률만 두 배로 올린 결과 CNN Forget Gap Δ는 ${dd(lr['Δ Gap(기본 M2 대비)'])}, Test는 ${pp(lr['Test Δ(pp)'])}pp입니다.`);
}
if(input.summaries.lr&&input.summaries.balanced) {
  const a=input.summaries.lr['전체'],b=input.summaries.balanced['전체'];
  note('변경 후보 간 동일 예산',`학습률 변경과 Retain 클래스 균형도 각각 전체 계층을 50회 업데이트했습니다. 두 후보의 Forget Gap은 ${sz(a['Forget Gap'])} / ${sz(b['Forget Gap'])}, Public Test는 ${(100*a['Test Acc']).toFixed(2)}% / ${(100*b['Test Acc']).toFixed(2)}%입니다.`);
}
if(!preview) {
  const best=[...keys].sort((a,b)=>input.summaries[a]['전체']['Forget Gap']-input.summaries[b]['전체']['Forget Gap'])[0];
  const topTest=[...keys].sort((a,b)=>input.summaries[b]['전체']['Test Acc']-input.summaries[a]['전체']['Test Acc'])[0];
  const res=input.summaries[best]['전체'],test=input.summaries[topTest]['전체'];
  note('지표별 최고 설정',`${short[best]}은 평균 Forget Gap이 ${sz(res['Forget Gap'])}로 가장 작았습니다. 평균 Public Test는 ${short[topTest]} (${(100*test['Test Acc']).toFixed(2)}%, ${test['실행 Step']}스텝)가 가장 높았습니다. 최종 B3는 사전에 정한 Validation 기준으로 선정했습니다.`);
}
note('실험에서 정한 값','학습률 0.0002는 인계 코드의 두 변경값 중에서 골랐습니다. 100스텝, 10스텝 간격·인내 2회, 분류층만 학습, 클래스 균형은 팀 가이드의 예시에서 골랐습니다. 균형 배치는 각 클래스에서 5장씩 뽑습니다.');
note('고정한 기본 설정','기본 M2는 Adam 0.0001 · 50스텝 · 배치 50 · 전체 계층 · 무작위 Retain입니다. 100스텝 후보는 같은 50개 배치 뒤에 중복 없는 Retain 2,500장을 추가했습니다. B2의 가중치 감쇠는 Base CNN 학습 때 적용했습니다.');
}
note('Forget Gap과 MIA','Forget Gap은 삭제 대상 이미지에서 예측 확률과 같은 이력의 Reference 확률 간 거리입니다. 작을수록 Reference에 가깝습니다. MIA AUC는 0.5에 가까울수록 멤버 구별이 어렵습니다.');
note('두 Reference 정책','paired_original은 모든 후보가 같은 미세조정 전 Reference를 씁니다. 보조 비교 paired_finetuned는 각 후보와 똑같이 미세조정한 Reference를 씁니다. Gap 감소(M0 대비)는 삭제 전 Gap에서 현재 Gap을 뺀 값입니다.');
note('시간과 데이터',combo?'FT 시간은 Original 한 번의 평균입니다. 기존 세 설정과 이번 조합은 같은 GPU에서 별도로 측정했습니다. 분할당 Forget 500장, Retain 9,500장, Validation·Public Test 각 2,000장을 평가했습니다.':'FT 시간은 Original 한 번의 평균이며 조기 종료 검증 시간을 포함합니다. 기존 B2와 B3의 측정 시점은 다릅니다. 분할당 Forget 500장, Retain 9,500장, Validation·Public Test 각 2,000장을 평가했습니다.');
note('원본 기록','Project 6 §11 및 팀 실험 가이드 13–15·17–20쪽 양식. B2 실험 ID와 B3 학습·평가 ID는 표 B·B-2에, 공통 B2의 M0·M1·M3는 공통 M0 M1 M3 시트에 있습니다.');
for(const [j,w] of [160,163,120,110,111,110,106,104,98,92,113].entries())rect(summary,4,j+1,1,1).format.columnWidthPx=w;
summary.freezePanes.freezeRows(4);

intro(grouped,'조건별 비교  |  같은 B2 기본 M2 대비','데이터셋, 학습 이력, 삭제 시나리오별 평균입니다. CNN·결합은 각각 기본 M2와 비교합니다. Gap 개선은 Δ < 0, 동시 충족은 Gap 감소와 Retain·Public Test 정확도 유지를 모두 만족한 조건 수입니다.',13);
header(grouped,4,['후보','예측 기준','조건 분류','대상','이력 수','Test Acc','Test Δ (pp)','Retain Acc','Retain Δ (pp)','Forget Gap','Gap Δ','Gap 개선 수','세 지표 동시 충족 수']);
const groups=[['전체','전체',null],['데이터셋','CIFAR-10','데이터셋'],['데이터셋','SVHN','데이터셋'],['이력','Early','시점'],['이력','Late','시점'],['시나리오','S1','시나리오'],['시나리오','S2','시나리오']];
let gr=5;
for(const k of keys)for(const kind of ['CNN','결합'])for(const [label,option,criterion] of groups){
  if(criterion&&!bData.some(r=>r[criterion]===option))continue;
  const r=gr++,args=standard('$A'+r,'$B'+r);if(criterion)args[criterion]='$D'+r;
  rect(grouped,r,1,1,4).values=[[names[k],kind,label,option]];
  const imp={...args,'Δ Gap(기본 M2 대비)':'"<0"'};
  rect(grouped,r,5,1,9).formulas=[[
    aggregate(null,args,'COUNTIFS'),...mainDefs.slice(0,6).map(f=>aggregate(f,args)),aggregate(null,imp,'COUNTIFS'),
    aggregate(null,{...imp,'Retain Δ(pp)':'">=0"','Test Δ(pp)':'">=0"'},'COUNTIFS')]];
  if(k===highlighted&&label==='전체')rect(grouped,r,1,1,13).format.fill=green;
}
rect(grouped,5,1,gr-5,13).format.font={name:'Malgun Gothic',size:10,color:navy};rect(grouped,5,1,gr-5,13).format.rowHeight=21;
for(const [j,w] of [158,98,102,107,85,105,100,100,110,100,100,106,148].entries())rect(grouped,4,j+1,1,1).format.columnWidthPx=w;
for(const [j,f] of [pct,delta,pct,delta,four,smallDelta].entries())rect(grouped,5,j+6,gr-5,1).setNumberFormat(f);
grouped.freezePanes.freezeRows(4);

wb.recalculate();
for(const {k,r} of summaryNums){
  const expected=input.summaries[k]['전체'];
  rect(summary,r,3,1,9).values[0].forEach((v,i)=>{if(!Number.isFinite(v)||Math.abs(v-expected[mainDefs[i]])>1e-9)throw Error('Summary mismatch '+k+' '+mainDefs[i]+' '+v+' vs '+expected[mainDefs[i]]);});
}
if(!rect(grouped,5,5,gr-5,9).values.every(a=>a.every(v=>typeof v==='number'&&Number.isFinite(v))))throw Error('Group summary formula did not calculate');
const inspected=await wb.inspect({kind:'table',sheetId:summary.name,range:'A4:K'+(keys.length+4),include:'values,formulas',tableMaxRows:7,tableMaxCols:11,maxChars:550});console.log(inspected.ndjson);
const errors=await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!',options:{useRegex:true,maxResults:8},summary:'Formula audit'});console.log(errors.ndjson);
for(const [s,range,name] of [[summary,'A1:K'+(row-1),'summary'],[sheets.B,'A1:N8','metrics'],[grouped,'A1:M11','groups']]){
  const image=await wb.render({sheetName:s.name,range,scale:1,format:'png'});
  await fs.writeFile(path.join(dest,name+'.png'),new Uint8Array(await image.arrayBuffer()));
}
const file=path.join(dest,'staged.xlsx');const out=await SpreadsheetFile.exportXlsx(wb);await out.save(file);console.log(file);
