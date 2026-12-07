import { Workbook, SpreadsheetFile } from "@oai/artifact-tool";
import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import {fileURLToPath} from 'node:url';

const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..'),scratch=path.join(root,'tmp/step5_excel/team_final'),out=path.join(root,'outputs/step5_team_final');
await fs.mkdir(out,{recursive:true});
const sroot=path.join(root,'step5');
const file=s=>path.join(sroot,s),read=async s=>JSON.parse(await fs.readFile(file(s),'utf8')), hash=async s=>crypto.createHash("sha256").update(await fs.readFile(file(s))).digest('hex');
let refs=[
 'results/validation_selection.json','results/report/condition_results.json','supplement_v1/results/report_data.json','followup_v2/results/scoring/conditions.json','final_eval/results/evaluation/condition_results.json','final_eval/results/evaluation/metrics.csv'
];
let [chk1,chk2,chk3,chk4,res3,res4,sel1,base,p2,data,last,model,settings,config]=await Promise.all(['results/report/verification.json','supplement_v1/results/verification.json','followup_v2/results/scoring/verification.json','final_eval/results/audit/verification.json','followup_v2/results/scoring/receipt.json','final_eval/results/evaluation/receipt.json',...refs.slice(0,5),'followup_v2/results/models/method_config.json','supplement_v1/design.json','final_eval/config.json'].map(read));
const expected=[chk1.selection_sha256,chk1.hashes['condition_results.json'],chk2.files['report_data.json'],res3.files['conditions.json'],res4.files['condition_results.json'],res4.files['metrics.csv']];
for(let i=0;i<refs.length;i++)if(await hash(refs[i])!==expected[i])throw Error("Source mismatch "+refs[i]);
if([chk1,chk2,chk3,chk4].some(d=>d.status!=="PASS"))throw Error("Verification missing");
if((await read('followup_v2/results/models/receipt.json')).files['method_config.json']!==await hash('followup_v2/results/models/method_config.json'))throw Error('model manifest mismatch');
const primary='#233B50',second='#336B87',ink='#21364A',muted='#475F6C',pale='#EFF5F8',shade='#D8EBF2',good='#E1F2EB',warn='#FAE6D5',bronze='#824323',gray='#F2F2F2',family='Malgun Gothic';
const font=(color=ink,bold=false,size=10,italic=false)=>({name:family,color,size,bold,italic});
const gap='0.00000',gd='+0.00000;-0.00000;0.00000',ce='0.0000',pct='0.00%',pct3='0.000%',pp='+0.00;-0.00;0.00',pp3='+0.000;-0.000;0.000',ct='#,##0',dec='0.00',lr='0.000000',sec='0.0000';
const dataNames={cifar10:'CIFAR-10',svhn:'SVHN'},hist={early:'Early',late:'Late'},types={model:'CNN',combined:'결합',knn:'메모리'},cats={forget:'Forget',retain:'Retain',validation:'Validation',public_test:'공개 Test',holdout:'Holdout'};
const arms={M0:'M0',M1:'M1',M2:'M2',M3:'M3',v1:'M4 v1',v2:'M4 v2',fixed60:'이력 제거 60회',rate60:'학습률만 차등',no_restore:'가중치 복원 제외',common_rate:'학습률 통일',no_history:'공통 50회',swapped:'학습률 반대 배정',B3_100:'고정 100회',Ref:'Ref'};
const armOrder=Object.keys(arms).filter(k=>k!='Ref'),classes=Array.from({length:10},(_,i)=>'클래스 '+i);
const sups={M4_20on_100off:arms.v2,M4_50off_50off:arms.v1,M4_20off_100off:arms.no_restore,M4_20on_100on:"양쪽 손실 검사",M4_50on_50off:"Early 50회 검사",fixed_80off_80off:'공통 80회',fixed_50off_50off:arms.no_history,M2_50off_50off:'M2',fixed_60off_60off:arms.fixed60,M4_60off_60off:arms.rate60};
const getid=a=>[dataNames[a.dataset??a.dataset_id],a.seed,a.scenario,hist[a.history]],keys=['데이터셋','시드','요청','이력'];
const pool=data.standard.filter(a=>a.arm==='v2'), on=x=>x==="on"?"사용":"없음";
const q=x=>'"'+x+'"';
function col(n){let v='';for(;n>0;n=Math.floor((n-1)/26))v=String.fromCharCode(65+(n-1)%26)+v;return v;}
const rg=(s,x)=>s.getRange(x), put=(s,x,v)=>rg(s,x).values=[[v]],fmt=(s,x,c)=>rg(s,x).setNumberFormat(c);
let wb, sheets, pre, direct, focus, rawCache, fmtRanges;
function start(){wb=Workbook.create();sheets={};pre=[];direct=[];focus=[];rawCache={};fmtRanges=[];}
function init(name,title,ws,len,role='output',freeze=0,vis=null){
  const s=wb.worksheets.add(name),end=col(ws.length+1);
  sheets[name]={name,end,len,role,freeze,headers:[],raw:role==='input',types:[]};
  s.showGridLines=false;
  if(role==='output')s.tabColor=primary;
  if(role==='support')s.tabColor=second;
  let area=rg(s,'B2:'+end+len);area.format.font=font();area.format.verticalAlignment='center';area.format.rowHeight=14;
  rg(s,'A1').format.columnWidth=2.625;ws.forEach((n,i)=>rg(s,col(i+2)+'1').format.columnWidth=n);
  const top=rg(s,'B2:'+end+'2');top.format.rowHeight=25;top.format.borders={bottom:{style:"thin",color:'#87ABBE'}};top.format.font=font(primary,true,14);
  put(s,'B2',title);put(s,'B3',name);rg(s,'B3').format.font=font(muted);rg(s,'B4').format.rowHeight=6;
  pre.push([name, vis??('A1:'+end+len)]);
  return s;
}
function note(s,r,tx,mode='plain',col='B'){
 const x=col+r;put(s,x,tx);rg(s,x).format.font=font(mode==='warn'?bronze:mode==='bold'?primary:muted,mode==='bold'||mode==='warn',10,mode==='small');
}
function label(s,r,l,t){
 put(s,'B'+r,l);rg(s,'B'+r).format.font=font(second,true);note(s,r,t,'plain','C');
}
function band(s,r,t,c=sheets[s.name].end){
 let box=rg(s,'B'+r+':'+c+r);box.format.fill=primary;box.format.font=font('#FFFFFF',true);box.format.rowHeight=17;box.format.borders={preset:'outside',style:'thin',color:primary};
 put(s,'A'+r,'x');rg(s,'A'+r).format.font=font('#BDCDD7');put(s,'B'+r,t);rg(s,'B'+(r+1)).format.rowHeight=6;
}
const dummy=(n)=>Array(n).fill(null);
const link=(s,c,r)=>"'"+s.name+"'!"+c+r;
function fx(s,a,exp){rg(s,a).formulas=[['='+exp]];if(/^'[^']+'![A-Z]+\d+$/.test(exp))direct.push(s.name+'!'+a);}
function tab(s,r,h,rows,formats,table,first=2){
 const m=sheets[s.name],lo=col(first),hi=col(first+h.length-1),set=lo+r+':'+hi+r,head=rg(s,set),last=r+rows.length;
 if(rows.some(d=>d.length>h.length))throw Error('Too many fields: '+s.name);
 let body=rg(s,lo+(r+1)+':'+hi+last);
 head.values=[h];body.values=rows.map(d=>[...d,...dummy(h.length-d.length)]);
 if(table){
  const tb=s.tables.add(lo+r+':'+hi+last,true,table);tb.style='TableStyleLight1';tb.showBandedRows=false;tb.showFilterButton=true;
  s.freezePanes.freezeRows(r);if(m.freeze)s.freezePanes.freezeColumns(m.freeze);
  m.h=r;m.e=last;m.n=rows.length;m.tbl=table;rawCache[s.name]=[h,...rows];
 }else{for(let i=r+2;i<=last;i+=2)rg(s,lo+i+':'+hi+i).format.fill=pale;}
 head.format.font=font(primary,true);head.format.fill=gray;head.format.horizontalAlignment='center';head.format.rowHeight=14;
 body.format.font=font();body.format.rowHeight=14;
 for(const [cols,style] of Object.entries(formats||{})){
   let [a,b]=cols.split(':');let target=a+(r+1)+':'+(b||a)+last;
   let field=rg(s,target);field.setNumberFormat(style);field.format.horizontalAlignment='right';
   m.types.push(target);
 }
 m.headers.push(set);
 h.forEach((key,k)=>{
   if(['요청','이력','판정','사용','이력 사용','검사 규칙','이전 복원','한도 전 중단','21 판정','v2 손실 검사','E 검사','L 검사','용도','갱신 측정','규칙 ID'].includes(key)&&!(key==='한도 전 중단'&&!table))
     rg(s,col(first+k)+(r+1)+':'+col(first+k)+last).format.horizontalAlignment='center';
 });
}
function emp(s,r,from='B',end=sheets[s.name].end){let box=rg(s,from+r+':'+end+r);box.format.fill=shade;box.format.font=font(primary,true);}
function delta(s,address,up=false){
 for(const pos of [true,false])rg(s,address).conditionalFormats.add('cellIs',{operator:pos?'greaterThan':'lessThan',formula:0,format:{fill:pos===up?good:warn,font:{color:pos===up?'#205948':bronze}}});
}
function field(s,k){const {h,e}=sheets[s.name];return "'"+s.name+"'!$"+k+"$"+(h+1)+":$"+k+"$"+e;}
function avg(s,k,criteria){
 let args=Object.entries(criteria).flatMap(([c,v])=>[field(s,c),v]).join(',');
 const calc='SUMIFS('+field(s,k)+','+args+')/COUNTIFS('+args+')';
 const isPct=({'검증 재실행':'O','삭제 지표':'LMNUYZ','텍스트 지표':'JKLM','추가 이미지':'IMNOPQRSTUV','최초 이미지':'IMNOPQRSTUV'}[s.name]??'').includes(k);
 return isPct?'IFERROR('+calc+',"n.a.")':calc;
}
const find=(s,k,idx,what)=>"INDEX("+field(s,k)+",MATCH("+what+","+field(s,idx)+",0))";
const rateDiff=(x,y)=>'100*('+x+'-'+y+')',reduce=(old,now)=>'IFERROR(1-'+now+'/'+old+',"n.a.")';
function chart(s,rng,begin,end,title,number){
 const ch=s.charts.add('bar',rg(s,rng));ch.setPosition(begin,end);ch.title=title;
 ch.titleTextStyle.typeface=family;ch.titleTextStyle.fontSize=13;ch.legend={position:'top',textStyle:{typeface:family,fontSize:11}};
 ch.xAxis={axisType:'textAxis',textStyle:{typeface:family,fontSize:10},majorGridlines:{visible:false},minorGridlines:{visible:false}};
 ch.yAxis={min:0,numberFormatCode:number,numberFormatSourceLinked:false,textStyle:{typeface:family,fontSize:10},majorGridlines:{color:gray,width:0.5}};
 for (let i=0;i<ch.series.items.length;i++)ch.series.items[i].fill=['#729CB4',primary,'#AC9B84'][i];
}
async function save(code,bookname){
 console.log(code+' recalc');wb.recalculate();
 let ins=await wb.inspect({kind:"region",sheetId:Object.keys(sheets)[0], range:'B5:I23', include:'values,formulas',tableMaxRows:20,tableMaxCols:10,maxChars:5500});
 await fs.writeFile(path.join(scratch,code+'_inspect.txt'),ins.ndjson);
 let err=await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!',options:{useRegex:true,maxResults:40},summary:'errors'});
 console.log(code+' scan',err.ndjson.slice(0,400));
 const dst=path.join(out,bookname);await fs.writeFile(path.join(scratch,code+'.json'),JSON.stringify({bookname,sheets,pre,direct,focus,rawCache}));
 console.log(code+' render');
 for(const [i,[name,area]] of pre.entries()){
   const pic=await wb.render({sheetName:name,range:area,format:'png',scale:1});
   await fs.writeFile(path.join(scratch,code+'-'+String(i).padStart(2,'0')+'.png'),new Uint8Array(await pic.arrayBuffer()));
 }
 const exported=await SpreadsheetFile.exportXlsx(wb);await exported.save(dst);
 try{await fs.rename(dst+'.inspect.ndjson',path.join(scratch,code+'.inspect.ndjson'));}catch(e){if(e.code!=='ENOENT')throw e;}
 console.log('saved '+bookname, (await fs.stat(dst)).size);
}
async function m4(){
 start();
 const S=init('결과 요약','STEP 5   학습 이력에 따라 미세조정한 M4의 삭제 효과',[22,16,16,17,17,17,18,19],33);
 const P=init('M4 선정','① 방향 A에서 M4 v1과 v2를 선정한 과정',[23,18,16,17,17,17,18,18],36);
 const A=init('요소별 비교','② 기존 방법과 비교하고 ③ M4의 설정을 하나씩 바꾼 결과',[22,18,13,15,15,14,14,14,15],39);
 const C=init('조건별 차이','삭제 요청과 학습 시점에 따른 M4 v1과 v2의 차이',[18,13,13,14,14,14,15,16,16,15],41);
 const B=init('예측과 비용','메모리 삭제의 효과와 M4의 이력별 학습 비용',[22,15,16,16,15,17,15,17,16],33);
 const L=init('실험 기준','이미지 평가 기준과 보고서에 남길 여섯 가지 결정',[24,18,17,18,17,18,17,17],37,'support');
 const R=init('학습률 36쌍','1차 검증에서 비교한 Early와 Late의 학습률 쌍',[11,16,17,17,16,16,15,17,16,19,19,15,20],43,'input',3,'A1:N15');
 const T=init('후속 192개','2차 검증에서 비교한 학습률, 스텝 수, 중단과 복원 규칙',[11,25,15,16,16,14,14,14,14,14,15,16,14,16,16,15,15,14,14,15,15,15,16,14],199,'input',3,'A1:N14');
 const V=init('검증 재실행','선정 기준을 고정한 뒤 시드 21과 42에서 측정한 검증 점수',[19,11,11,12,22,26,15,11,13,12,12,12,15,14,14,14,14,13,16,16],167,'input',6,'A1:N13');
 const X=init('삭제 지표','삭제 대상, 유지 대상, 검증 및 공개 Test의 예측 지표',[17,11,11,12,22,15,14,12,16,17,14,15,15,15,16,16,16,16,16,16,16,16,15,16,16],727,'input',6,'A1:O14');
 const U=init('실행 기록','실제 갱신 수, 선택한 가중치와 측정 구간별 비용',[17,11,11,12,22,14,15,12,14,14,15,16,16,14,17,16,18,16,14,18,18,19],215,'input',6,'A1:O16');
 const K=init('클래스 정확도','이미지 클래스별 정확도와 평가 표본 수',[18,11,11,12,15,15,15,15,...Array(10).fill(15)],391,'input',6,'A1:M13');
 pre.push([T.name,'O6:Y15'],[V.name,'O6:U13'],[X.name,'P6:Z14'],[U.name,'P6:W16'],[K.name,'N6:S14']);
 const selected=p2.selection, curr=selected.all_best;
 note(R,5,'후보 36쌍의 원래 순위입니다. 정확도 차이는 각 데이터셋의 기본 M2 대비 값입니다. 두 값 모두 0 이상이면 통과입니다.');
 note(R,6,'출처   STEP 5 1차 선정 기록  validation_selection.json의 ranked. 시드 21의 8조건과 Validation 2,000장으로 집계했습니다.','small');
 tab(R,7,['순위','판정','Early 학습률','Late 학습률','이력 사용','검증 Gap','검증 정확도','검증 손실','고정 스텝','CIFAR 차이 %p','SVHN 차이 %p','미달 폭 %p','용도'],
  sel1.ranked.map((r,i)=>[i+1,r.max_shortfall===0?'통과':'미달',r.rates.older,r.rates.recent,r.arm==='adaptive'?'사용':'없음',r.gap,r.accuracy,r.loss,50,r.accuracy_delta.cifar10*100,r.accuracy_delta.svhn*100,r.max_shortfall*100,
  i===0?'최초 M4 v1':r.rates.older===0.0002&&r.rates.recent===0.0002?'이력 제거 1위':r.rates.older===0.0001&&r.rates.recent===0.0001?'기본 M2':'']),
  {B:ct,'D:E':lr,G:gap,H:pct3,I:ce,J:ct,'K:L':pp3,M:'0.000'},'RatePairs');emp(R,8);
 note(T,5,'E는 Early, L은 Late입니다. 검사 사용은 검증 손실을 10스텝마다 확인하고 최저 손실 가중치를 선택한다는 뜻입니다.');
 note(T,6,'출처   STEP 5 후속 검증  report_data.json의 ranking. 시드 21의 채점용 1,000장 기준입니다. 순위와 판정은 선정 당시 기록입니다.','small');
 tab(T,7,['순위','규칙 ID','판정','E 학습률','L 학습률','E 한도','L 한도','E 검사','L 검사','이력 사용','검증 Gap','검증 정확도','검증 손실','CIFAR 정확도','SVHN 정확도','CIFAR Gap','SVHN Gap','미달 폭 %p','평균 실행','평균 선택','평균 검사','중단 건수','복원 건수','최대 한도'],
 p2.ranking.map((r,i)=>[i+1,r.id,r.eligible?'통과':'미달',...settings.lr_rules[r.rule],r.old_cap,r.new_cap,on(r.old_stop),on(r.new_stop),r.uses_history?'사용':'없음',r.gap,r.accuracy,r.loss,r.cifar10_accuracy,r.svhn_accuracy,r.cifar10_gap,r.svhn_gap,100*r.max_deficit,r.executed,r.selected,r.checks,r.early_count,r.restore_count,r.max_cap]),
 {B:ct,'E:F':lr,'G:H':ct,L:gap,M:pct3,N:ce,'O:P':pct3,'Q:R':gap,S:'0.000','T:V':'0.000','W:Y':ct},'Policies192');emp(T,8);
 note(V,5,'시드별로 8조건을 평가했습니다. 검증 점수는 채점용 1,000장에서, 최저 손실과 마지막 손실은 점검용 1,000장에서 얻었습니다.');
 note(V,6,'출처   STEP 5 후속 검증  report_data.json의 rows. 같은 규칙을 쓰는 조건은 실행 기록을 공유합니다. 빈칸은 점검을 생략한 경우입니다.','small');
 tab(V,7,[...keys,'방법','규칙 ID','학습률','한도','검사 규칙','실행','선택','검사 횟수','검증 Gap','검증 정확도','검증 손실','한도 전 중단','이전 복원','정답 수','최저 손실','마지막 손실'],
 p2.rows.map(r=>[...getid(r),sups[r.policy_id],r.policy_id,r.rate,r.cap,on(r.stop),r.executed,r.selected,r.checks,r.gap,r.accuracy,r.loss,r.early_terminated?'예':'아니요',r.restored?'예':'아니요',r.correct,r.minimum_ce??null,r.final_monitor_ce??null]),
 {C:ct,H:lr,I:ct,'K:M':ct,N:gap,O:pct3,P:ce,S:ct,'T:U':'0.000000'},'ValidationReplay');
 const old=base.cases.filter(z=>['no_history','swapped','B3_100'].includes(z.arm)).map(r=>({...r,case_id:r.profile+'_'+r.history,selected:r.updates,rate:r.lr,fit_seconds:r.cost.ft_seconds,checkpoint_bytes:r.cost.checkpoint_bytes,historical_memory_seconds:r.cost.memory_seconds}));
 const aux=base.paired_finetuned.map(r=>({...r,...Object.fromEntries(['dataset','seed','scenario','updates','lr'].map(k=>[k,base.cases.find(a=>a.arm===r.arm&&a.profile===r.profile&&a.history===r.history)[k]])),case_id:r.profile+'_'+r.history,refFT:true}));
 const standard=[...data.standard,...old],records=[...standard,...aux];
 const detail=records.flatMap(r=>Object.entries(types).map(([k,ty])=>{
   const {forget:f,retain:t,validation:v,public_test:p}=r.data[k];
   return [...getid(r),arms[r.arm],ty,r.refFT?'RefFT':'Ref',r.updates,f.prediction_gap,f.gap_reduction??null,f.accuracy,t.accuracy,p.accuracy,f.mia_auc??null,null,f.cross_entropy,t.prediction_gap,t.cross_entropy,v.prediction_gap,v.accuracy,v.cross_entropy,p.prediction_gap,p.cross_entropy,p.class_accuracy[3],f.class_accuracy[3]];
 }));
 if(detail.length!==720)throw Error('record count');
 note(X,5,'비교 기준을 Ref로 고정하면 방법 간 직접 비교가 가능합니다. F는 Forget, R은 Retain, V는 검증 2,000장, T는 공개 Test입니다.');
 note(X,6,'출처   2차 conditions.json의 standard 및 1차 condition_results.json의 보조 방법과 RefFT. 빈칸은 미측정 또는 해당 없음입니다.','small');
 tab(X,7,[...keys,'방법','예측','비교 기준','갱신 수','Forget Gap','M0 대비 감소','F 정확도','R 정확도','T 정확도','MIA AUC','0.5와 거리','F 손실','R Gap','R 손실','V Gap','V 정확도','V 손실','T Gap','T 손실','T 클래스 3','F 클래스 3'],detail,
 {C:ct,I:ct,J:gap,K:gd,'L:N':pct3,'O:P':gap,Q:ce,R:gap,S:ce,T:gap,U:pct3,V:ce,W:gap,X:ce,'Y:Z':pct3},'PredictionMeasures');
 for(let i=0;i<detail.length;i++)if(detail[i][13]!=null)fx(X,'P'+(i+8),'ABS(O'+(i+8)+'-0.5)');
 const modelArms=['v2','fixed60','rate60','no_restore','common_rate','v1','M2'];
 const costs=standard.map(r=>{
  const cfg=model[r.case_id][r.arm], loss=n=>cfg?.monitor?.find(v=>v.step==n)?.loss??null;
  const current=modelArms.includes(r.arm);
  return [...getid(r),arms[r.arm],r.history==='early'?40:200,r.rate??null,cfg?.cap??r.updates,r.updates,r.selected,(cfg?.monitor?.length??0),loss(10),loss(20),r.updates>r.selected?'복원':'없음',r.fit_seconds??null,r.base_train_seconds,r.reference_train_seconds,r.historical_memory_seconds??null,r.prediction_seconds,r.evaluation_seconds,r.checkpoint_bytes??null, r.arm==='M0'||r.arm==='M1'?'갱신 없음':current?'후속 측정':'과거 측정'];
 });
 note(U,5,'실행은 실제로 갱신한 스텝 수, 선택은 최종 사용한 가중치의 시점입니다. 10회와 20회 손실은 점검용 검증 손실입니다.');
 note(U,6,'출처   2차 conditions.json과 method_config.json 및 1차 condition_results.json. 시간은 초 단위입니다. 빈칸은 미기록 또는 해당 없음입니다.','small');
 tab(U,7,[...keys,'방법','마지막 노출','학습률','한도','실행','선택','검사 횟수','10회 손실','20회 손실','이전 복원','갱신 시간','Base 시간','Ref 시간','메모리 시간','예측 시간','평가 시간','모델 바이트','갱신 측정'],
 costs,{C:ct,G:ct,H:lr,'I:L':ct,'M:N':'0.000000','P:U':sec,V:ct},'UpdateTiming');
 const cases=standard.filter(r=>['M0','M1','M2','M3','v1','v2'].includes(r.arm));
 note(K,5,'CNN 단독의 6개 방법입니다. S2의 Forget은 클래스 3만 있으므로 다른 클래스의 정확도는 빈칸으로 두었습니다.');
 note(K,6,'출처   2차 conditions.json의 standard. 클래스별 열의 분모는 해당 평가 집합에 속한 그 클래스의 이미지 수입니다.','small');
 tab(K,7,[...keys,'방법','평가 집합','전체 수','전체 정확도',...classes],cases.flatMap(r=>['forget','retain','validation','public_test'].map(t=>{
 const d=r.data.model[t];return [...getid(r),arms[r.arm],cats[t],{forget:500,retain:9500,validation:2000,public_test:2000}[t],d.accuracy,...d.class_accuracy]})),{C:ct,H:ct,'I:S':pct3},'ClassAccuracy');
band(P,5,'1차 선정    50스텝을 고정하고 Early와 Late에 배정할 학습률을 비교했습니다.');
 note(P,7,'각 이력에서 0.000025, 0.00005, 0.0001, 0.00015, 0.0002, 0.0003을 시험했습니다. 서로 다른 30쌍과 같은 값 6쌍입니다.');
 note(P,8,'시드 21의 8조건에서 6개씩 실제로 48번 미세조정했습니다. 이 결과를 짝지어 36개 규칙을 비교했습니다.');
 note(P,9,'각 데이터셋의 평균 검증 정확도가 기본 M2 이상인 19쌍 중, 전체 검증 Gap이 가장 작은 쌍을 M4 v1으로 골랐습니다.');
 tab(P,11,['1차 결과','전체 순위','Early 학습률','Late 학습률','스텝','검증 Gap','검증 정확도','검증 손실'],[['M4 v1',1],['이력 제거 1위',sel1.ranked.findIndex(r=>r.arm==='no_history')+1]],{C:ct,'D:E':lr,F:ct,G:gap,H:pct3,I:ce});
 for(let i=12;i<=13;i++)for(const [dest,k] of Object.entries({D:'D',E:'E',F:'J',G:'G',H:'H',I:'I'}))fx(P,dest+i,find(R,k,'B','$C'+i));
 emp(P,12);
 band(P,15,'2차 선정    v1의 최초 평가를 마친 뒤, 학습률과 함께 스텝 수 및 중단 규칙을 바꿨습니다.');
 label(P,17,'학습률 3쌍','v1의 이력별 학습률, 양쪽 모두 0.0001, 양쪽 모두 0.0002를 비교했습니다.');
 label(P,18,'스텝 한도 16쌍','Early와 Late에 각각 20, 50, 80, 100 중 하나를 배정했습니다.');
 label(P,19,'중단과 복원 4쌍','각 이력에서 검증 손실 점검을 켜거나 껐습니다. 3 × 4 × 4 × 2 × 2 = 192개 규칙입니다.');
 label(P,20,'계산 방법','시드 21에서 100스텝 학습 기록 24개를 재사용했습니다. 선정안과 대조군은 별도로 실행했습니다.');
 label(P,21,'56개 통과','각 데이터셋의 4조건 평균 정확도가 v1 이상인 후보만 남기고, 두 데이터셋 평균 검증 Gap을 최소화했습니다.');
 label(P,22,'검증 자료 분리','1차에서 사용한 2,000장을 점검용 1,000장과 후보 채점용 1,000장으로 나눴습니다. 시드 42로 재선정하지 않았습니다.');
 note(P,24,'아래는 2차 채점용 1,000장 기준입니다. 1차 표의 검증 Gap과 직접 빼지 않습니다. 60회 대조군은 선정 후에 추가했습니다.','small');
 const choices=[curr,selected.stopping_removed,selected.original,selected.history_free,selected.same_caps_with_stopping];
 tab(P,25,['2차 결과','21 순위','21 판정','21 검증 Gap','21 정확도','42 검증 Gap','42 정확도','평균 실행'],
 choices.map(id=>[sups[id]]),{C:ct,E:gap,F:pct3,G:gap,H:pct3,I:dec});
 choices.forEach((id,j)=>{
  const i=j+26;fx(P,'C'+i,find(T,'B','C',q(id)));fx(P,'D'+i,find(T,'D','C',q(id)));
  for(const [c,source,seed] of [['E','N',21],['F','O',21],['G','N',42],['H','O',42]])
   fx(P,c+i,avg(V,source,{F:'$B'+i,C:seed}));
  fx(P,'I'+i,avg(V,'K',{F:'$B'+i}));
 });
 emp(P,26);
 note(P,32,'최종 M4 v2는 1위입니다. 이력별 한도를 50으로 제한하거나 손실 점검 없이 두 이력의 합계를 100회로 맞추면 v1이 1위입니다.','bold');
 note(P,33,'같은 20회와 100회에서 복원을 빼면 전체 2위입니다. 양쪽에서 손실을 점검한 규칙은 정확도 조건에 미달했습니다.');
 note(P,34,'1차 동점은 정확도, 손실, 학습률 순으로 풀었습니다. 2차는 정확도, 손실, 실행 수, 검사 수, 최대 한도, 한도 합계, 규칙 ID 순입니다.');
 note(P,35,'후속 후보의 검증 점수는 이미 사용한 자료에서 얻었습니다. 일반화 성능은 최종 설정을 고정한 뒤 추가 Holdout에서 따로 확인했습니다.');
 const selectedArm=q(arms.v2);
 band(A,5,'② CNN 단독 결과    각 이력의 Ref를 고정하고 16조건에 같은 비중을 주었습니다.');
 const caps=['0 / 0','0 / 0','50 / 50','200 / 40','50 / 50','20 / 100','60 / 60','60 / 60','20 / 100','20 / 100','50 / 50','50 / 50','100 / 100'];
 tab(A,7,['방법','Early / Late','평균 갱신','Forget Gap','M0 대비 감소','Retain','공개 Test','MIA AUC','0.5와 거리'],armOrder.map((k,j)=>[arms[k],caps[j]]),
  {D:'0.0',E:gap,F:gd,'G:H':pct3,'I:J':gap});
 armOrder.forEach((k,j)=>{let r=j+8;
   for(let [s,c] of Object.entries({D:'I',E:'J',G:'M',H:'N',I:'O',J:'P'}))fx(A,s+r,avg(X,c,{F:'$B'+r,G:q('CNN'),H:q('Ref')}));
   fx(A,'F'+r,'$E$8-E'+r);
 });emp(A,13);
 note(A,21,'M0 대비 감소는 삭제 전 Gap에서 각 방법의 Gap을 뺀 값입니다. 양수이면 비교 모델에 가까워졌습니다. Retain과 공개 Test는 정확도입니다.','small');
 band(A,23,'③ 평균 60회로 맞춘 비교    학습률, 스텝 배분, 가중치 복원을 구분했습니다.');
 tab(A,25,['바꾼 요소','비교 전','비교 후','이전 Gap','이후 Gap','Gap 차이','상대 감소율','Retain %p','Test %p'],[
 ['학습률 차등','공통 60회','차등 60회'],['스텝 배분','차등 60회','20 / 100'],['Early 복원','복원 제외','M4 v2'],['학습률 차등','학습률 통일','M4 v2'],['이력 전체 사용','공통 60회','M4 v2']
 ],{'E:F':gap,G:gd,H:pct,'I:J':pp});
 [[14,15],[15,16],[16,13],[17,13],[14,13]].forEach(([b,a],j)=>{
   let i=j+26;
   for(const [c,exp] of Object.entries({E:'E'+b,F:'E'+a,G:'F'+i+'-E'+i,H:reduce('E'+i,'F'+i),I:rateDiff('G'+a,'G'+b),J:rateDiff('H'+a,'H'+b)}))fx(A,c+i,exp);
 });delta(A,'G26:G30');delta(A,'I26:J30',true);
 note(A,31,'같은 이력별 학습률을 쓸 때 60 / 60을 20 / 100으로 바꾼 효과가 Early 가중치 복원을 더한 효과보다 컸습니다.','bold');
 note(A,32,'공통 60회는 이력을 전부 제거하고 0.0002를 씁니다. 차등 60회는 학습률만 이력별로 바꿉니다. 두 방법 모두 마지막 가중치를 씁니다.');
 note(A,33,'학습률 통일은 손실 점검과 이력별 갱신 수를 v2와 맞추고 학습률만 0.0002로 고정합니다. 총 갱신 수가 같아도 소요 시간은 다릅니다.');
 band(A,35,'1차 대조군과 비교 모델');
 note(A,37,'공통 50회는 0.0002로 고정합니다. 학습률 반대 배정은 v1의 두 값을 맞바꿉니다. 고정 100회는 STEP 4의 0.0001 보조 실험입니다.');
 note(A,38,'M3는 삭제 대상이 처음 나오기 전으로 되돌려 재학습합니다. 16조건 모두 Ref와 일치했고 Late에서는 40회만 갱신했습니다.');
 note(A,39,'Ref에도 같은 미세조정을 적용한 M2와 고정 100회의 보조 결과는 삭제 지표에서 비교 기준을 RefFT로 선택해 볼 수 있습니다.');
 band(C,5,'CNN의 Forget Gap    작은 값일수록 삭제할 이미지를 보지 않은 모델과 예측이 가깝습니다.');
 const grp=['S1 Early','S1 Late','S2 Early','S2 Late'];
 tab(C,7,['요청과 이력','M4 v1','M4 v2','차이'],grp.map(s=>[s]),{'C:D':gap,E:gd});
 for(let r=8;r<=11;r++){
  for(const [dest,k] of [['C','F'],['D','G']])fx(C,dest+r,'AVERAGEIFS($'+k+'$24:$'+k+'$39,$D$24:$D$39,LEFT($B'+r+',2),$E$24:$E$39,MID($B'+r+',4,5))');
  fx(C,'E'+r,'D'+r+'-C'+r);
 }
 tab(C,13,['범위','감소','증가','동일'],[['16조건']],{'C:E':ct});
 ['<0','>0','=0'].forEach((cr,i)=>fx(C,col(i+3)+'14','COUNTIFS($H$24:$H$39,'+q(cr)+')'));
 note(C,16,'각 행은 데이터셋 2개와 시드 2개의 평균입니다.','small');
 note(C,17,'S2 Late에서 Gap이 가장 크게 줄었습니다.','bold');
 note(C,18,'S1 Late에서는 평균 Gap이 커졌습니다.','warn');
 note(C,19,'차이는 v2에서 v1을 뺀 값입니다.');
 band(C,21,'같은 조건끼리 비교    Gap 차이는 음수, 정확도 차이는 양수일 때 유리합니다.');
 tab(C,23,[...keys,'v1 Gap','v2 Gap','Gap 차이','Retain %p','Test %p','v2 선택'],pool.map(r=>getid(r)),
 {C:ct,'F:G':gap,H:gd,'I:J':pp,K:ct});
 pool.forEach((r,j)=>{
  let i=j+24;let cs={B:'$B'+i,C:'$C'+i,D:'$D'+i,E:'$E'+i}, pick=(a,c)=>avg(X,c,{...cs,F:q(arms[a]),G:q('CNN'),H:q('Ref')});
  fx(C,'F'+i,pick('v1','J'));fx(C,'G'+i,pick('v2','J'));fx(C,'H'+i,'G'+i+'-F'+i);
  fx(C,'I'+i,rateDiff(pick('v2','M'),pick('v1','M')));
  fx(C,'J'+i,rateDiff(pick('v2','N'),pick('v1','N')));
  fx(C,'K'+i,avg(U,'K',{...cs,F:selectedArm}));
 });
 note(C,41,'v2 선택은 최종 가중치를 가져온 스텝입니다. 실행 기록에서 방법을 M4 v2로 선택하면 10회와 20회의 손실을 볼 수 있습니다.');
 delta(C,'E8:E11');delta(C,'H24:H39');delta(C,'I24:J39',true);
 chart(C,'B7:D11','G7','K20','삭제 요청과 학습 이력별 Forget Gap','0.00');
 band(B,5,'삭제 방식별 결과    같은 Ref에 대해 예측 종류를 나눠서 비교했습니다. 표의 Gap은 모두 Forget Gap입니다.');
 tab(B,7,['방법','CNN Gap','메모리 Gap','결합 Gap','CNN Test','메모리 Test','결합 Test','Early CNN Gap','Late CNN Gap'],
   armOrder.slice(0,6).map(k=>[arms[k]]),{'C:E':gap,'F:H':pct3,'I:J':gap});
 for(let n=8;n<=13;n++){
   fx(B,'C'+n,link(A,'E',n));fx(B,'F'+n,link(A,'H',n));
   for(let [c,k,ty] of [['D','J','메모리'],['E','J','결합'],['G','N','메모리'],['H','N','결합']])
     fx(B,c+n,avg(X,k,{F:'$B'+n,G:q(ty),H:q('Ref')}));
   for(let [c,b] of [['I','Early'],['J','Late']])fx(B,c+n,avg(X,'J',{F:'$B'+n,G:q('CNN'),H:q('Ref'),E:q(b)}));
 }
 emp(B,13);note(B,14,'M0와 M1은 같은 CNN을 쓰므로 CNN Gap이 같습니다. M1에서 메모리만 지워도 결합 Gap은 줄어듭니다. Test 열은 공개 Test 정확도입니다.');
 note(B,15,'M3의 세 가지 Gap은 모두 0입니다. M4 v2의 전체 평균 Gap은 v1보다 작지만, M3와 같은 수준에 이르지는 못했습니다.');
 band(B,17,'갱신 시간과 검사 횟수    각 이력의 8조건 평균입니다. 갱신 시간은 손실 점검과 가중치 복원을 포함합니다.');
 tab(B,19,['방법','Early 갱신','Late 갱신','평균 갱신','평균 검사','Early 초','Late 초','평균 초','측정 시점'],
  armOrder.slice(2,10).map(k=>[arms[k],...dummy(7),k==='M3'?'과거 실행':'후속 실행']),
  {'C:F':'0.0','G:I':sec});
 for(let n=20;n<=27;n++){
   const key={F:'$B'+n};
   for(let [d,kind,when] of [['C','J','Early'],['D','J','Late'],['G','P','Early'],['H','P','Late']])
     fx(B,d+n,avg(U,kind,{...key,E:q(when)}));
   fx(B,'E'+n,link(A,'D',n-10));fx(B,'F'+n,avg(U,'L',key));fx(B,'I'+n,'AVERAGE(G'+n+':H'+n+')');
 }
 emp(B,23);rg(B,'J20:J27').format.horizontalAlignment='center';
 note(B,29,'첫 v2 실행 8.55초가 평균에 포함됐습니다. 16건의 갱신 시간 중앙값은 v1 약 0.092초, v2 약 0.163초입니다.','warn');
 note(B,30,'시간은 RTX 5070 Ti에서 측정했습니다. Base 학습, 파일 저장, 예측, 평가 시간은 갱신 시간에 더하지 않았습니다.');
 note(B,31,'Base와 Ref 학습, 메모리 처리 및 M3는 과거 기록을 사용했습니다. 삭제 후 메모리는 재사용했습니다. 총 시간이나 속도 우열로 해석하지 않습니다.');
 note(B,33,'설정별로 조건을 묶어 보려면 삭제 지표와 실행 기록에서 데이터셋, 시드, 요청, 이력을 선택하세요.','small');
band(S,5,'① 최종 선정안은 M4 v2입니다. 삭제 대상이 학습에 마지막으로 나온 시점에 따라 미세조정 방법을 바꿉니다.');
 tab(S,7,['노출 이력','마지막 노출','학습률','v1 실행','v2 실행','v2 손실 검사','가중치 선택','한도 전 중단'],
 [['Early',40,null,null,null,'10회와 20회','손실 최저 시점'],['Late',200,null,null,null,'없음','마지막 시점']],{C:ct,D:lr,'E:F':ct,I:ct});
 [8,9].forEach(i=>{
   fx(S,'D'+i,find(T,i===8?'E':'F','C',q(curr)));
   fx(S,'E'+i,link(P,'F',12));fx(S,'F'+i,find(T,i===8?'G':'H','C',q(curr)));
   fx(S,'I'+i,'COUNTIFS('+field(V,'G')+','+q(curr)+','+field(V,'E')+',$B'+i+','+field(V,'Q')+',"예")');
 });
 note(S,10,'v1은 50회 고정으로 학습률을 바꿨습니다. v2는 같은 학습률에 스텝 배분과 Early 가중치 선택을 더했습니다.');
 note(S,11,'Early 8건 모두 20회까지 실행했고 3건만 10회 가중치로 돌아갔습니다. 후보 36쌍, 후속 192개와 선정 근거는 M4 선정에 있습니다.');
 band(S,13,'② 삭제 전후의 CNN 성능    CIFAR-10과 SVHN의 16조건 평균입니다. Forget Gap과 0.5와 거리는 작을수록 좋습니다.');
 tab(S,15,['방법','평균 갱신','Forget Gap','M0 대비 감소','Retain 정확도','Test 정확도','MIA AUC','0.5와 거리'],
 ['M0  삭제 전','M1  메모리 삭제','M2  기본 미세조정','M3  복원 후 재학습','M4 v1  최초','M4 v2  후속'].map(x=>[x]),
 {C:'0.0',D:gap,E:gd,'F:G':pct3,'H:I':gap});
 for(let j=0;j<6;j++)for(let i=0;i<7;i++)fx(S,col(i+3)+(j+16),link(A,col(i+4),j+8));
 emp(S,21);
 note(S,22,'Forget Gap은 삭제 대상에서, 그 대상을 한 번도 학습하지 않은 모델과 예측 확률이 얼마나 다른지 나타냅니다. Test는 기존 공개 Test입니다.','small');
 band(S,24,'③ v2가 기준보다 얼마나 달라졌나    Gap 감소율은 각 기준의 평균 Gap으로 나눴습니다.');
 tab(S,26,['비교 기준','기준 Gap','v2 Gap','Gap 감소율','Retain %p','Test %p','거리 차이','평균 추가 갱신'],
 [['기본 M2'],['기존 M4 v1'],['이력 제거 60회']],{'C:D':gap,E:pct,'F:G':pp,H:gd,I:'+0.0;-0.0;0.0'});
 [10,12,14].forEach((n,j)=>{
   let r=27+j;fx(S,'C'+r,link(A,'E',n));fx(S,'D'+r,'$D$21');fx(S,'E'+r,reduce('C'+r,'D'+r));
   for(let [dest,here,there] of [['F','F','G'],['G','G','H']])fx(S,dest+r,rateDiff('$'+here+'$21',link(A,there,n)));
   fx(S,'H'+r,'$I$21-'+link(A,'J',n));fx(S,'I'+r,'$C$21-'+link(A,'D',n));
 });
 delta(S,'F27:G29',true);delta(S,'H27:H29');
 note(S,30,'v1과 비교하면 16조건 중 11개에서 Gap이 줄고 5개에서 커졌습니다. MIA AUC가 0.5에서 벗어난 정도는 평균적으로 조금 커졌습니다.','warn');
 note(S,31,'스텝 배분의 효과는 요소별 비교에, 요청별 예외는 조건별 차이에, 메모리의 효과와 실제 갱신 시간은 예측과 비용에 담았습니다.');
 note(S,33,'④ Holdout 결과는 두 번째 파일에 있습니다. 최초 평가는 v1, 추가 이미지 평가는 v1과 v2, 텍스트 평가는 M2를 사용했습니다.','bold');
 band(L,5,'방법과 실험 조건을 구분하는 법');
 label(L,7,'방법 M0~M4','M0는 삭제 전, M1은 메모리만 삭제, M2는 기본 미세조정, M3는 복원 후 재학습, M4는 이력을 반영한 미세조정입니다.');
 label(L,8,'16조건','데이터셋 2개 × 시드 2개(21, 42) × 삭제 요청 2개(S1, S2) × 노출 이력 2개(Early, Late)입니다.');
 label(L,9,'삭제 요청','S1은 클래스별 50장씩, S2는 클래스 3에서만 500장을 삭제합니다. 두 요청 모두 Retain은 9,500장입니다.');
 label(L,10,'비교 모델 Ref','삭제 대상 대신 유지 데이터를 넣어 같은 학습 이력을 재실행했습니다. Ref는 paired_original, RefFT는 paired_finetuned입니다.');
 label(L,11,'예측 종류','CNN 단독, 이웃 5개를 쓰는 메모리, 둘을 80 대 20으로 섞은 결합 예측입니다. M0와 M1은 CNN 가중치가 같습니다.');
 label(L,12,'삭제 후 메모리','Ref와 같은 메모리를 쓰면 메모리 Gap은 0이고 결합 Gap은 CNN Gap의 80%입니다. 이 사실만으로 모델 삭제를 입증할 수 없습니다.');
 band(L,14,'지표가 답하는 질문');
 label(L,16,'Gap','표본마다 두 모델의 클래스별 확률 차이의 절댓값을 모두 더해 2로 나눈 뒤 평균합니다. 0은 예측이 일치한다는 뜻입니다.');
 label(L,17,'계산 대상','같은 공식을 검증 자료에 쓰면 Validation Gap, 삭제 대상에 쓰면 Forget Gap, 새 이미지에 쓰면 Holdout Gap입니다.');
 label(L,18,'손실과 정확도','손실은 정답에 부여한 확률로 계산한 교차엔트로피(CE)입니다. 정확도는 정답을 맞힌 비율이고 %p는 두 비율의 차이입니다.');
 label(L,19,'MIA AUC','분류 손실로 학습 포함 여부를 구분한 정도입니다. 같은 클래스의 표본을 맞춰 S1은 500쌍, S2는 200쌍을 썼습니다.');
 label(L,20,'0.5와 거리','조건마다 |AUC − 0.5|를 구한 뒤 평균합니다. 0에 가까울수록 구별이 어려웠습니다. 개인 정보 삭제를 보장하는 지표는 아닙니다.');
 band(L,22,'최초 여섯 가지 결정과 후속 변경    세부 수치는 이번 실험에서 정한 값과 팀 기본값을 구분했습니다.');
 label(L,24,'1. 이력 구분','실제 배치에서 마지막 노출이 전체 200회 중 100회 이하면 Early, 이후면 Late 설정을 씁니다. 실제 마지막 노출은 40회와 200회입니다.');
 label(L,25,'2. 조정 범위','팀 기본 50회에서 시작했습니다. B2의 채널 확대와 가중치 감쇠를 유지하고 삭제 시에는 새 Adam, 전체 계층, 감쇠 0, 유지 배치 50장을 씁니다.');
 label(L,26,'3. 효과 분리','1차는 공통 학습률과 반대 배정으로, 2차는 이력 제거, 스텝 배분, 복원 제외, 학습률 통일로 비교했습니다.');
 label(L,27,'4. 선정 기준','시드 21 검증 점수만으로 선택하고 42로 확인했습니다. 스텝 상한, 학습률 후보, 점검 주기와 동점 순서는 이번 실험에서 정했습니다.');
 label(L,28,'5. 비교 범위','동일한 삭제 전 모델과 유지 배치 순서를 썼습니다. 후속 비교에서 평균 갱신을 60회로 맞췄고 공개 Test는 다시 사용했습니다.');
 label(L,29,'6. 최종 평가','텍스트는 응답만 분류하고 Holdout 100건을 추가했습니다. 이미지의 최초 평가와 후속 평가 모두 설정 고정 후 예측을 저장했습니다.');
 band(L,31,'검증 손실 점검과 시간 기록');
 label(L,33,'중단 규칙','10회마다 손실을 검사합니다. 최저 기록을 두 번 연속 갱신하지 못하면 멈추고, 한도에 도달해도 최저 손실의 첫 가중치를 씁니다.');
 label(L,34,'10회 가중치 복원','Early의 SVHN 시드 21 S1, SVHN 시드 21 S2, CIFAR-10 시드 42 S2입니다. 한도 전 중단은 없었습니다.');
 label(L,35,'후속 실행 수','100스텝 기록 24개로 후보를 비교한 뒤 선정안과 대조군을 104번 재실행했습니다. 60회 대조군 2개는 32번 추가 실행했습니다.');
 label(L,36,'해석 범위','평가 표본을 여러 조건에서 공유합니다. 수치는 조건별 단순평균입니다. 유의성, 완전한 삭제, 전체 파이프라인 속도를 뜻하지 않습니다.');
 note(L,37,'근거   Project 6 3, 8~9, 13~14, 20쪽. 팀 공통 개발 규격 v1.1 3, 5, 18~19쪽. STEP 5 최초 및 후속 design.json, 후속 plan.json.','small');
 focus.push([S.name,'B15:I21'],[P.name,'B25:I30'],[C.name,'B7:E14']);
 await save("01","STEP5_01_M4_비교결과.xlsx");
}
if(process.argv[2]==='01')await m4();
async function holdout(){
 start();
 const log=await read('final_eval/results/evaluation/evaluation_log.json');
 const prior=await read('final_eval/results/data/image_sources.json');
 const manifest=(await read('followup_v2/results/data/dataset_manifest.json')).datasets;
 const cases=last.filter(r=>r.dataset_id!=='aegis2'),trows=last.filter(r=>r.dataset_id==='aegis2');
 const counts=chk4.text_counts;
 const ds=Object.values(dataNames);
 const classLookup=new Map();
 // The scoring CSV is flat, with no quoted fields or line breaks. Verify a complete join.
 const [head,...lines]=(await fs.readFile(file(refs[5]),'utf8')).replace(/^\uFEFF/,'').trim().split(/\r?\n/);
 const keys0=head.split(',');
 for(let line of lines){
   const arr=line.split(',');if(arr.length!==keys0.length)throw Error("Bad CSV");
   let r=Object.fromEntries(keys0.map((k,i)=>[k,arr[i]]));
   if(r.dataset_id!=='aegis2'&&r.metric_name==='accuracy'&&r.class_id!==""){
     let k=[r.case_id,r.method,r.prediction_type,r.class_id].join("/");
     if(classLookup.has(k))throw Error("duplicate");classLookup.set(k,Number(r.value));
   }
 }
 if(classLookup.size!==960||trows.length!==336)throw Error("evaluation data count");
 const S=init('Holdout 요약','STEP 5   설정을 고정한 뒤 평가한 이미지와 텍스트 성능',[19,17,16,16,16,16,15,15,16],33);
 const G=init('이미지 비교','이미지 예측 방식별 정확도와 클래스 3의 변화',[19,14,15,15,15,15,15,16,15,15],38);
 const C=init('16조건 비교','추가 Holdout의 조건별 CNN 정확도와 예측 차이',[17,10,10,12,14,14,14,14,14,14,14,14],33);
 const A=init('텍스트 비교','Aegis 2.0에서 메모리 삭제와 미세조정은 어떤 차이를 냈나',[17,15,16,16,17,16,14,17,17],38);
 const B=init('평가 절차','정답을 분리한 평가 절차와 표본 중복 검사',[24,17,19,19,16,17,18,17],39,'support');
 const widths=[18,11,11,12,15,15,13,15,16,16,14,...Array(10).fill(15)];
 const F=init('추가 이미지','추가 Holdout의 M4 v1, M4 v2, Ref 평가 기록',widths,151,'input',6,'A1:L15');
 const O=init('최초 이미지','최초 Holdout의 M4 v1과 Ref 평가 기록',widths,103,'input',6,'A1:L15');
 const T=init('텍스트 지표','Aegis 2.0의 분류 결과와 삭제 지표',[11,13,13,13,15,15,13,13,15,15,18,18,16,16,15,12,12,12,12],343,'input',5,'A1:M15');
 pre.push([F.name,'M6:V13'],[O.name,'M6:V13'],[T.name,'N6:T13']);
 const opts=[...keys,'모델','예측','표본 수','정확도','Holdout Gap','검증 손실','정답 수',...classes];opts[9]='분류 손실';
 const design={C:ct,H:ct,I:pct3,J:gap,K:ce,L:ct,'M:V':pct};
 const newer=data.fresh_holdout.flatMap(r=>Object.entries(types).map(([k,key])=>{
 const d=r.data[k];return [...getid(r),arms[r.arm],key,r.samples,d.accuracy,d.prediction_gap??null,d.cross_entropy,null,...d.class_accuracy];}));
 const prev=cases.map(r=>{
  let values=classes.map((c,i)=>classLookup.get([r.case_id,r.method,r.prediction_type,i].join('/')));
  if(values.some(v=>!Number.isFinite(v))||values[3]!==r.class_3_accuracy)throw Error("class metrics");
  return [...getid(r),r.method==="M4"?arms.v1:r.method,types[r.prediction_type],r.n_samples,r.accuracy,r.prediction_gap,r.cross_entropy,r.correct,...values];
 });
 note(F,5,'같은 데이터셋의 8조건과 세 모델에 같은 500장을 썼습니다. 클래스별 분모는 50장입니다. Ref 자체의 Gap은 해당 사항이 없어 비웠습니다.');
 note(F,6,'출처   STEP 5 후속 평가  conditions.json의 fresh_holdout. 정답 수는 표본 수와 정확도를 곱해 정수로 환산했습니다.','small');
 tab(F,7,opts,newer,design,'AdditionalImages');
 for(let i=8;i<=7+newer.length;i++)fx(F,'L'+i,'ROUND(H'+i+'*I'+i+',0)');
 note(O,5,'데이터셋과 시드가 같으면 같은 500장을 썼습니다. 클래스별 분모는 50장입니다. 이 표본에는 M4 v2 결과가 없습니다.');
 note(O,6,'출처   STEP 5 최초 평가  condition_results.json과 metrics.csv. 데이터셋, 시드, 요청, 이력, 모델과 예측 방식으로 클래스 점수를 연결했습니다.','small');
 tab(O,7,opts,prev,design,'FirstImages');
 const pred={model:'MLP',knn:'메모리',combined:'결합'};
 note(T,5,'Ref와 RefFT는 서로 다른 비교 기준입니다. M2는 양쪽 기준으로 기록했으므로 평균을 낼 때 한쪽을 선택해야 합니다.');
 note(T,6,'출처   STEP 5 최초 평가  condition_results.json의 Aegis 336행. 빈칸은 해당 없음입니다. TN, FP, FN, TP는 Unsafe를 양성으로 센 건수입니다.','small');
 tab(T,7,['시드','이력','방법','예측','비교 기준','평가 집합','표본 수','정답 수','정확도','Macro-F1','Unsafe 재현율','Safe 오탐률','예측 Gap','M0 대비 감소','분류 손실','TN','FP','FN','TP'],
 trows.map(r=>[r.seed,hist[r.history],r.method,pred[r.prediction_type],r.reference_policy==='paired_original'?'Ref':r.reference_policy==='paired_finetuned'?'RefFT':'해당 없음',cats[r.eval_set],r.n_samples,r.correct,r.accuracy,r.macro_f1,r.unsafe_recall,r.safe_false_positive_rate,r.prediction_gap,r.gap_reduction,r.cross_entropy,r.tn,r.fp,r.fn,r.tp]),
 {B:ct,'H:I':ct,'J:M':pct3,N:gap,O:gd,P:ce,'Q:T':ct},'AegisMetrics');
 band(G,5,'추가 이미지    각 데이터셋의 같은 500장에서 8조건을 단순평균했습니다. 차이는 v2에서 v1을 뺀 값입니다.');
 let slices=ds.flatMap(d=>Object.values(types).map(t=>[d,t]));
 tab(G,7,['데이터셋','예측 방식','v1 정확도','v2 정확도','Ref 정확도','차이 %p','v1 Gap','v2 Gap','Gap 차이','v2 손실'],slices,
 {'D:F':pct3,G:pp3,'H:I':gap,J:gd,K:ce});
 slices.forEach((g,j)=>{
  let n=8+j, a=(k,c)=>avg(F,c,{B:'$B'+n,G:'$C'+n,F:q(arms[k])});
  for(let [dest,m,k] of [['D','v1','I'],['E','v2','I'],['F','Ref','I'],['H','v1','J'],['I','v2','J'],['K','v2','K']])fx(G,dest+n,a(m,k));
  fx(G,'G'+n,rateDiff('E'+n,'D'+n));fx(G,'J'+n,'I'+n+'-H'+n);
 });
 delta(G,'G8:G13',true);delta(G,'J8:J13');
 note(G,14,'예측 방식은 CNN 단독, 가까운 5개 이웃의 메모리 투표, CNN과 메모리의 확률을 80 대 20으로 섞은 결합입니다.');
 band(G,16,'클래스 3 정확도    같은 추가 이미지 50장에 대한 CNN 단독 결과를 시드 21과 42에서 평균했습니다.');
 const slices3=ds.flatMap(d=>['S1','S2'].flatMap(sc=>['Early','Late'].map(h=>[d,sc,h])));
 tab(G,18,['데이터셋','요청','이력','v1 정확도','v2 정확도','Ref 정확도','차이 %p','v2 − Ref %p','클래스 3','표본 수'],
 slices3.map(r=>[...r,null,null,null,null,null,r[0]=='SVHN'?'숫자 3':'고양이',50]),{'E:G':pct,'H:I':pp,K:ct});
 slices3.forEach(([d,sc,h],j)=>{
   const n=j+19;
   ['v1','v2','Ref'].forEach((k,z)=>fx(G,col(5+z)+n,avg(F,'P',{B:'$B'+n,D:'$C'+n,E:'$D'+n,F:q(arms[k]),G:q('CNN')})));
   fx(G,'H'+n,rateDiff('F'+n,'E'+n));fx(G,'I'+n,rateDiff('F'+n,'G'+n));
   if(sc==='S2'&&h==='Late')emp(G,n);
 });delta(G,'H19:H26',true);rg(G,'J19:J26').format.horizontalAlignment='center';
 note(G,27,'S2는 클래스 3에서 500장을 삭제합니다. 이 표는 같은 클래스의 새 이미지를 여전히 잘 분류하는지 확인하기 위한 것입니다.');
 band(G,29,'최초 이미지    v1과 Ref의 별도 점수입니다. 추가 이미지와 표본이 달라 두 표 사이의 차이는 계산하지 않았습니다.');
 tab(G,31,['데이터셋','예측 방식','v1 정확도','Ref 정확도','v1 Gap','v1 손실','Ref 손실','v1 클래스 3','Ref 클래스 3','조건 수'],slices,
  {'D:E':pct3,F:gap,'G:H':ce,'I:J':pct,K:ct});
 slices.forEach((sl,j)=>{
   let r=j+32;const a=(k,c)=>avg(O,c,{B:'$B'+r,G:'$C'+r,F:q(arms[k])});
   for(let [c,l,t] of [['D','v1','I'],['E','Ref','I'],['F','v1','J'],['G','v1','K'],['H','Ref','K'],['I','v1','P'],['J','Ref','P']])fx(G,c+r,a(l,t));
   fx(G,'K'+r,'COUNTIFS('+field(O,'B')+',$B'+r+','+field(O,'G')+',$C'+r+','+field(O,'F')+',"M4 v1")');
 });note(G,38,'최초 표에서 클래스 3은 모든 8조건의 평균입니다. S2 Late만 보려면 최초 이미지에서 요청, 이력, 예측과 모델을 선택하세요.','small');
 band(C,5,'같은 추가 이미지의 정확도    앞쪽은 500장 전체, 뒤쪽은 클래스 3에 속한 50장입니다. 양수는 정확도가 높아졌다는 뜻입니다.');
 tab(C,7,[...keys,'v1 전체','v2 전체','차이 %p','Gap 차이','v1 클래스 3','v2 클래스 3','Ref 클래스 3','차이 %p'],pool.map(r=>getid(r)),
 {C:ct,'F:G':pct,H:pp,I:gd,'J:L':pct,M:pp});
 pool.forEach((d,j)=>{
  let i=8+j,c=(m,k)=>avg(F,k,{B:'$B'+i,C:'$C'+i,D:'$D'+i,E:'$E'+i,F:q(arms[m]),G:q('CNN')});
  for(let [x,y,k] of [['F','v1','I'],['G','v2','I'],['J','v1','P'],['K','v2','P'],['L','Ref','P']])fx(C,x+i,c(y,k));
  fx(C,'H'+i,rateDiff('G'+i,'F'+i));fx(C,'I'+i,c('v2','J')+'-'+c('v1','J'));fx(C,'M'+i,rateDiff('K'+i,'J'+i));
 });delta(C,'H8:H23',true);delta(C,'I8:I23');delta(C,'M8:M23',true);
 band(C,25,'처음 읽는 팀원을 위한 용어');
 label(C,27,'시드 21, 42','학습이나 분할의 난수 설정입니다. 요청 S1은 클래스별 50장씩, S2는 클래스 3에서만 500장을 삭제합니다.');
 label(C,28,'Early, Late','삭제 대상이 학습 초반에 나온 이력과 후반에 나온 이력입니다. v1은 50회씩, v2는 각각 20회와 100회 미세조정합니다.');
 label(C,29,'Ref','삭제 대상을 처음부터 학습하지 않은 비교 모델입니다. 모델과 데이터셋, 시드, 요청, 이력이 일치하는 Ref를 씁니다.');
 label(C,30,'Gap 차이','같은 Ref에 대한 v2 Holdout Gap에서 v1 Holdout Gap을 뺍니다. 음수일 때 Ref의 예측 확률에 가까워졌습니다.');
 label(C,31,'정확도 차이','v2에서 v1을 뺀 퍼센트포인트(%p)입니다. 삭제 대상 자체와 새 이미지의 성능은 구분해서 봅니다.');
 note(C,33,'16개 행에서 평가 대상을 반복 사용합니다. 클래스별 이미지 한 장은 한 조건에서 2%p에 해당합니다. 통계적 유의성을 검정하지 않았습니다.','small');
band(A,5,'별도 텍스트 실험    M0는 삭제 전, M1은 메모리만 삭제, M2는 유지 데이터로 25회 미세조정한 모델입니다.');
 note(A,7,'아래 표는 삭제 대상 160건의 Gap과 공개 Test 400건의 분류 점수입니다. 같은 Ref를 기준으로 시드 2개와 이력 2개의 평균을 냈습니다.','small');
 const ar=['MLP','결합','메모리'].flatMap(ty=>['M0','M1','M2'].map(m=>[ty,m]));
 tab(A,8,['예측','방법','Forget Gap','Test 정확도','Macro-F1','Unsafe 재현율','Safe 오탐률','Early Gap','Late Gap'],ar,{D:gap,'E:H':pct,'I:J':gap});
 ar.forEach(([t,m],j)=>{
  let r=9+j,c=(t,k,h)=>avg(T,k,{D:'$C'+r,E:'$B'+r,F:q('Ref'),G:q(t),...(h?{C:q(h)}:{})});
  fx(A,'D'+r,c('Forget','N'));for(let [d,k] of [['E','J'],['F','K'],['G','L'],['H','M']])fx(A,d+r,c('공개 Test',k));
  for(let [k,h] of [['I','Early'],['J','Late']])fx(A,k+r,c('Forget','N',h));
 });
 note(A,18,'결합 Forget Gap은 메모리를 삭제한 M1에서 가장 작았습니다. M2에서 분류기만 보면 Test의 Macro-F1은 올랐지만 Forget Gap도 커졌습니다.');
 band(A,20,'Holdout 100건    M2의 4조건 평균입니다. 한 조건에서 Safe 51건, Unsafe 49건을 평가했습니다.');
 const yy=['MLP','결합','메모리'];
 tab(A,22,['예측','정확도','Macro-F1','Unsafe 재현율','Safe 오탐률','Holdout Gap','평균 탐지','평균 누락','평균 오탐'],
 yy.map(a=>[a]),{'C:F':pct,G:gap,'H:J':dec});
 yy.forEach((ty,j)=>{
  let i=j+23;
  for(let [d,k] of Object.entries({C:'J',D:'K',E:'L',F:'M',G:'N',H:'T',I:'S',J:'R'}))fx(A,d+i,avg(T,k,{D:q('M2'),E:'$B'+i,F:q('Ref'),G:q('Holdout')}));
 });emp(A,24);
 note(A,26,'결합 예측은 Unsafe 49건 중 평균 28건을 찾고 21건을 놓쳤습니다. 네 조건의 건수를 평균하므로 소수가 나올 수 있습니다.','warn');
 band(A,28,'텍스트 모델과 지표를 읽는 법');
 label(A,30,'데이터','응답만 보고 Safe 또는 Unsafe를 분류했습니다. Train 3,200건 중 Base 3,040건과 삭제 대상 160건을 분리했습니다.');
 label(A,31,'분류기','Base로만 TF-IDF와 128차원 SVD를 학습한 뒤 고정했습니다. 128, 64, 2개 노드로 구성한 소형 신경망(MLP)을 썼습니다.');
 label(A,32,'학습 이력','Base 5에포크 후 추가 100회 중 앞 또는 뒤 20회에 삭제 대상을 노출했습니다. M2는 Base 800건을 32건씩 학습했습니다.');
 label(A,33,'예측과 기준','결합은 분류기 80%와 메모리 20%입니다. RefFT는 Ref를 같은 방식으로 미세조정한 보조 기준이며 위 평균에서는 제외했습니다.');
 label(A,34,'Macro-F1','Safe와 Unsafe의 F1을 같은 비중으로 평균합니다. 각 F1은 정밀도와 재현율의 조화평균입니다.');
 label(A,35,'Unsafe 재현율','Unsafe 중 찾아낸 비율입니다. TP는 탐지, FN은 누락이며 재현율은 TP / (TP + FN)입니다.');
 label(A,36,'Safe 오탐률','Safe를 Unsafe로 잘못 분류한 비율입니다. FP는 오탐, TN은 정상 판정이며 오탐률은 FP / (FP + TN)입니다.');
 label(A,37,'해석 범위','응답의 공식 라벨과 비교했습니다. 선택된 Unsafe의 공식 라벨은 모두 llm_jury 판정입니다. 새 언어 모델을 실행하지 않았습니다.');
 note(A,38,'텍스트 지표에 학습 이력별 혼동행렬을 담았습니다. 이미지용 M4와 별개의 실험이며 후속 이미지 평가에서 텍스트는 다시 학습하지 않았습니다.','small');
 band(S,5,'④ 추가 이미지 Holdout    같은 표본으로 비교했을 때 CNN 정확도는 CIFAR-10에서 오르고 SVHN에서 소폭 낮아졌습니다.');
 note(S,7,'데이터셋마다 새 이미지 500장을 확보했습니다. 아래 수치는 8조건 평균이며, 전체 평균은 두 데이터셋을 같은 비중으로 계산했습니다.','small');
 tab(S,8,['데이터셋','예측','v1 정확도','v2 정확도','Ref 정확도','차이 %p','v1 Gap','v2 Gap','Gap 차이'],[[ds[0],'CNN'],[ds[1],'CNN'],['전체 평균','CNN']],{'D:F':pct3,G:pp,'H:I':gap,J:gd});
 for(let [r,n] of [[9,8],[10,11]])for(let c of 'DEFGHIJ')fx(S,c+r,link(G,c,n));
 for(let c of 'DEFHI')fx(S,c+'11','AVERAGE('+c+'9:'+c+'10)');fx(S,'G11',rateDiff('E11','D11'));fx(S,'J11','I11-H11');
 emp(S,11);delta(S,'G9:G11',true);delta(S,'J9:J11');
 note(S,12,'Gap은 Ref와 클래스별 예측 확률이 얼마나 다른지 나타냅니다. 이 표의 Gap은 새 이미지에서 구했습니다. 삭제 대상의 Forget Gap은 첫 파일에 있습니다.');
 note(S,13,'첫 이미지 평가는 v1과 Ref로 진행했습니다. 최초 점수는 이미지 비교에 따로 담았습니다. 서로 다른 표본의 점수 차이로 개선율을 구하지 않습니다.','warn');
 band(S,15,'클래스 3을 늦게 학습하고 삭제한 S2 Late    같은 클래스의 새 이미지 50장을 평가한 결과입니다.');
 tab(S,17,['데이터셋','클래스 3','v1 정확도','v2 정확도','Ref 정확도','차이 %p','v2 − Ref %p','시드 수','표본 수'],
 [[ds[0],'고양이'],[ds[1],'숫자 3']],{'D:F':pct,'G:H':pp,'I:J':ct});
 for(const [r,i] of [[18,22],[19,26]]){
  for(let [dest,src] of [['D','E'],['E','F'],['F','G'],['G','H'],['H','I'],['J','K']])fx(S,dest+r,link(G,src,i));put(S,'I'+r,2);
 }
 delta(S,'G18:G19',true);note(S,20,'v2는 두 데이터셋 모두 클래스 3을 더 잘 맞혔습니다. SVHN 전체의 소폭 하락과는 구분해서 볼 결과입니다.');
 band(S,22,'별도 텍스트 Holdout    Aegis 2.0은 고정한 M2로 100건을 평가했습니다. 아래는 시드 2개와 이력 2개의 평균입니다.');
 tab(S,24,['예측','정확도','Macro-F1','Unsafe 재현율','Safe 오탐률','Holdout Gap','평균 탐지','평균 누락','평균 오탐'],[['MLP 단독'],['결합']],{'C:F':pct,G:gap,'H:J':dec});
 for(let i=25;i<=26;i++)for(let k of 'CDEFGHIJ')fx(S,k+i,link(A,k,i-2));
 note(S,27,'Unsafe 재현율은 실제 Unsafe 49건 중 탐지한 비율입니다. Safe 오탐률은 실제 Safe 51건 중 잘못 경고한 비율입니다.','small');
 band(S,29,'팀에서 결과를 사용할 때');
 note(S,31,'선정에는 시드 21의 검증 자료만 사용했습니다. 추가 이미지 분할은 최초 평가 이후 만든 로컬 평가용이며, 담당 A의 확인이 남아 있습니다.','warn');
 note(S,32,'이미지 비교와 16조건 비교에서 이력별 결과를, 텍스트 비교에서 삭제 전후 결과를, 평가 절차에서 분할과 예측 저장 시점을 확인할 수 있습니다.');
 note(S,33,'여러 조건이 같은 표본을 공유합니다. 이 파일은 평균과 조건별 차이를 보고하며, 통계적으로 유의한 개선이나 완전한 삭제를 보장하지 않습니다.');
band(B,5,'이미지 분할    최초 Holdout은 시드별 500장, 추가 Holdout은 두 시드가 공유하는 데이터셋별 500장입니다.');
 note(B,7,'최초 평가에서는 같은 시드의 학습, 검증, 공개 Test와 Holdout 사이에 중복이 없었습니다. 서로 다른 시드에서는 아래와 같이 겹쳤습니다.');
 tab(B,8,['데이터셋','최초 21과 42','최초 21과 공개 42','최초 42와 공개 21','기존 ID 제외','추출 후보','추가 표본','추가 중복'],
 Object.entries(dataNames).map(([key,name])=>{let k=prior[key],m=manifest[key];return [name,k.overlap_between_seed_holdouts,k.overlap_other_seed_public_test['21'],k.overlap_other_seed_public_test['42'],m.previous_test_ids_excluded,m.eligible,m.selected,m.overlap_all_stored_public_and_holdout]}),{'C:I':ct});
 note(B,11,'최초는 시드별 Holdout, 공개는 시드별 공개 Test입니다. 마지막 열은 새 표본과 두 시드의 기존 공개 Test 또는 Holdout이 겹친 장수입니다.','small');
 note(B,12,'기존 평가 ID를 제외하고 공식 Train과 Test의 동일 픽셀 중복도 검사했습니다. 해시로 정한 순서에 따라 클래스마다 50장씩 추출했습니다.');
 band(B,14,'한국 시간으로 본 평가 순서    모델과 평가 입력을 고정하고 예측부터 저장한 뒤, 별도 보관한 정답으로 채점했습니다.');
 const date=x=>new Date(x).getTime()/86400000+25569+9/24;
 const events=[
 ['최초 모델 확정',log.finalized_at,'이미지 M4 v1 16개와 텍스트 M2 4개의 가중치, 전처리와 메모리를 고정했습니다.'],
 ['최초 예측 저장',log.predictions_committed_at,'정답을 제거한 입력으로 모델별 예측을 저장했습니다.'],
 ['최초 채점 완료',log.scored_at,'저장한 예측을 원본 ID와 대조했습니다. 이 결과는 그대로 보존했습니다.'],
 ['후속 규칙 확정',chk2.locked_at,'시드 21의 검증 결과로 M4 v2를 선정했습니다. 시드 42로 확인했습니다.'],
 ['추가 비교 고정',chk3.plan_locked_at,'기존 공개 Test는 다시 사용하고 추가 Holdout은 새 이미지로 구성했습니다.'],
 ['추가 모델 확정',chk3.finalized_at,'M4 v1, M4 v2와 Ref의 체크포인트, 메모리와 평가 입력을 고정했습니다.'],
 ['추가 예측 저장',chk3.predictions_committed_at,'16조건과 3개 모델에서 예측 3종을 저장했습니다. 72,000행에 같은 이미지가 반복됩니다.'],
 ['추가 채점 완료',chk3.scoring_completed_at,'이전 예측을 바꾸지 않고 같은 파일을 재채점했습니다. 추가 평가의 원본 ID 오류는 0건입니다.']
 ];
 tab(B,16,['단계','날짜','시각','처리 내용'],events.map(([l,t,d])=>[l,Math.floor(date(t)),(Math.floor((Date.parse(t)+9*3600000)/1000)%86400)/86400,d]),{C:'yyyy-mm-dd',D:'hh:mm:ss'});
 rg(B,'C17:D24').format.horizontalAlignment='center';rg(B,'F16:I16').format.fill=gray;
 for(let r=17;r<=24;r++)rg(B,'E'+r+':I'+r).format.fill=r%2==0?pale:'#FFFFFF';
 note(B,25,'첫 추가 채점 때 정답을 확인한 뒤 M1의 체크포인트 용량이 없어 성능 계산 전에 중단됐습니다. 누락된 용량만 빈칸으로 남겼습니다.');
 band(B,27,'텍스트 분할과 팀 검토 사항');
 label(B,29,'표본 크기','학습 3,200건, 검증 400건, 공개 Test 400건을 썼습니다. 공식 Test에서 별도 추출한 Holdout 100건은 팀 확장 옵션입니다.');
 label(B,30,'중복 확인','행 ID, 정규화한 질문, 응답 중 하나라도 중복되면 제외했습니다. 공식 대화 ID가 없어 첫 질문의 해시로 대화를 구분했습니다.');
 label(B,31,'중복 확인의 한계','같은 대화를 다르게 표현한 경우까지 확인할 수 없습니다. 양쪽 시드가 평가 표본을 공유하며 삭제 대상도 9건이 겹칩니다.');
 label(B,32,'검산','최초 지표 3,288개와 추가 Holdout 지표 1,824개를 다시 계산한 기록이 있습니다. 채점 중 가중치 변경은 없었습니다.');
 label(B,33,'평가 범위','학생이 정답을 분리해 관리한 로컬 결과입니다. 공식 결과로 통합하려면 담당 A의 분할과 평가 확인이 필요합니다.');
 label(B,34,'공유 범위','개별 응답, 이미지, 정답표와 표본 ID는 포함하지 않았습니다. 웹 재현과 최종 제출은 별도 작업입니다.');
 note(B,36,'근거   Project 6 3, 13~14, 20쪽. 팀 공통 개발 규격 v1.1의 S5-AEGIS 및 S5-HOLDOUT. 최초와 추가 평가의 verification.json.','small');
 note(B,37,'분할과 시간   image_sources.json, dataset_manifest.json, evaluation_log.json, 후속 validation의 selection.json 및 scoring_attempts.jsonl.','small');
 note(B,38,'텍스트 원본   NVIDIA Aegis 2.0. CC BY 4.0. 응답을 추출하고 이진 분류용 표본을 구성했습니다.','small');
 note(B,39,'데이터 버전   '+config.source.dataset+'   '+config.source.revision,'small');
 focus.push([S.name,'B8:J11'],[S.name,'B17:J19'],[S.name,'B24:J26']);
 await save("02","STEP5_02_Holdout_실험결과.xlsx");
}
if(process.argv[2]==="02")await holdout();
// CONTINUE
