"""Audit completed B3 jobs and assemble the team guide's A, B, B-2 and C tables."""
import argparse
import csv
import math
import sys
from pathlib import Path
from statistics import fmean

import numpy as np

from run import (B, CHANGES, DEFAULT, EXPECTED_PROFILES, NAMES, OUT, PARENT, PILOT, ROOT, SETTINGS,
                 WORK, check, file_sha256, job_dir, read_json, recorded, update_json)

sys.path.insert(0,str(B))
from collect import GROUPS, KINDS, auc_on_fixed_sample, metric_map, prob_table, read_csv


REPORT = ROOT / 'report'
SOURCE_NAME = '채널 확대 + 가중치 감쇠'
POLICIES = ('paired_original','paired_finetuned')
HISTORIES = ('early','late')


def fit_detail(folder, key, parameter_count):
    method = read_json(folder/'method_config.json')
    cost = read_json(folder/'cost.json')
    manifest, = read_csv(folder/'checkpoint_manifest.csv')
    check(read_json(folder/'checkpoints/reload_checks.json')['checks'][0]['status']=='PASS','reload')
    steps = cost['gradient_updates']
    if key=='default':
        check(method['params']=={'optimizer':'Adam','reset_optimizer':True,'batch_size':50,'steps':50,'learning_rate':0.0001},'B2 FT default')
    else:
        check(steps==method['executed'] and manifest['checkpoint_id'] and
              all(method['params'][k]==v for k,v in {**DEFAULT,**CHANGES[key]}.items()),'changed FT recipe')
    return dict(planned=method['params']['steps'],actual=steps,selected=method.get('selected',steps),
                ft=cost.get('ft_seconds',cost['unlearn_seconds']-cost['memory_seconds']),memory=cost['memory_seconds'],
                select=cost.get('selection_seconds',0),val=method.get('validation_seconds',0),unlearn=cost['unlearn_seconds'],
                reload=cost['evaluation_seconds'],bytes=cost['checkpoint_bytes'],trainable=method.get('trainable_parameters',parameter_count),
                id=manifest['checkpoint_id'],model=manifest['model_id'],sha=manifest['sha256'],source=method['source_checkpoint_id'],
                source_sha=method['source_checkpoint_sha256'],exp=manifest['experiment_id'],checks=method.get('validation_checks',[]))


def ref_accuracy(path, labels):
    ids,probs=prob_table(path)
    pos={sid:i for i,sid in enumerate(ids)}
    take=[pos[s] for s in labels]
    forget={k:a[take].astype(np.float64) for k,a in probs.items()}
    return {k:float(np.mean(a.argmax(axis=1)==list(labels.values()))) for k,a in forget.items()},forget


def inspect_run(root,profile):
    idx=read_json(root/'indexes'/(profile+'.json'))
    check(idx['status']=='PASS' and idx['research_verified'] and idx['run_mode']=='research','missing PASS '+profile)
    return idx


def formatted_tables(data):
    tables={}
    for name,items in data.items():
        headers=list(items[0]); check(all(set(row)==set(headers) for row in items),name+' columns')
        tables[name]={'headers':headers,'rows':[[row[c] for c in headers] for row in items]}
    return tables


def collect(profiles,keys,preview, *, campaign=OUT, expected_candidates=None, report_root=REPORT):
    old_tables=read_json(B/'report/pairs/tables.json')
    old={k:[d for a in t['rows'] if (d:=dict(zip(t['headers'],a,strict=True)))['후보']==SOURCE_NAME and d['조건'] in profiles]
         for k,t in old_tables.items() if k in ('A','B-2','B','C')}
    selection=read_json(campaign/'validation_selection.json'); protocol=read_json(campaign/'protocol.json')
    chosen=selection['selected_candidate']; preference=selection['validation_preference']
    locked=file_sha256(campaign/'validation_selection.json')
    check(not selection['public_test_used_for_selection'] and not selection['holdout_used_for_selection'] and
          file_sha256(campaign/'protocol.json') and read_json(OUT/'default_parity.json')['parameter_max_difference']==0,'pilot')
    if not preview:
        done=read_json(campaign/'completion.json')
        recipes=CHANGES if expected_candidates is None else expected_candidates
        expected={(p,k) for p in profiles for k in recipes}
        check(done['status']=='PASS' and done['protocol_sha256']==file_sha256(campaign/'protocol.json') and
              done['selection_sha256']==locked and {(c['profile'],c['candidate']) for c in done['cases']}==expected
              and len(done['cases'])==len(expected),'completed grid')
    data={k:[] for k in ('A','B','cost','C','validation','stops','common','controls')}
    validation_keys=[k for k in NAMES if k in selection['candidates']]
    check(set(validation_keys)==set(selection['candidates']),'registered validation candidates')
    for k in validation_keys:
        entry=selection['candidates'][k]
        for c in entry['comparisons']:
            data['validation'].append({'후보':NAMES[k],'바꾼 설정':SETTINGS[k],'시점':c['history'].title(),'조건':PILOT,
                 'Val Acc':c['accuracy'],'Val Δ(pp)':100*c['accuracy_delta'],'Val Gap':c['gap'],'Val Gap Δ':c['gap_delta'],
                 'Val Loss':c['loss'],'Val Loss Δ':c['loss_delta'],'양쪽 정확도 유지': '충족' if entry['meets_accuracy_floor'] else '미충족',
                 '평균 Val Acc':entry['mean_accuracy'],'평균 Val Gap':entry['mean_gap'],'평균 Val Loss':entry['mean_loss'],
                 '판정':'B2 기준' if k=='default' else '비교 후보 선정' if k==chosen else '비선정',
                 'Validation 선호':'예' if k==preference else '','평가 실험 ID':c['evaluation_experiment_id'],
                 '삭제 전 체크포인트 ID':c['before_checkpoint_id'],'공통 Reference 예측 SHA256':c['reference_prediction_sha256'],
                 '지표 SHA256':c['metrics_sha256']})
    for profile in profiles:
        idx=inspect_run(PARENT,profile); source=idx['source']; prep=read_json(Path(source['preparation_dir'])/'data_preparation.json')
        eval_labels=read_csv(Path(source['preparation_dir'])/'evaluation_labels.csv')
        by_set={name:{r['sample_id']:int(r['label']) for r in eval_labels if r['eval_set']==name} for name in GROUPS}
        labels=by_set['forget']
        check(len(labels)==500 and all(source['eval_counts'][k]==n for k,n in {'forget':500,'retain':9500,'validation':2000,'public_test':2000}.items()),'cohort size')
        base,= [r for r in old['A'] if r['조건']==profile]; shared,=[r for r in old['B-2'] if r['조건']==profile]
        check(base['체크포인트 SHA256']==source['checkpoint_sha256'] and len(prep['class_names'])==10,'fixed B2')
        context={f:base[f] for f in ('조건','데이터셋','시드','시나리오')}
        common_ids={f:base[f] for f in ('Base 모델 ID','분할 ID','삭제 요청 ID')}
        data['A'].append({**context,'후보':SOURCE_NAME,'B':'B2','바꾼 설정':base['바꾼 설정'],
             **{f:base[f] for f in ('Val Acc','Val Loss','Base Test Acc','Base 학습(초)','선택 에포크','실행 에포크','파라미터 수','체크포인트(MB)','Train Acc','Base 업데이트')},
             '선택 여부':'B2 확정 · 전 후보 공용','Base 실험 ID':base['Base 실험 ID'],**common_ids,'체크포인트 SHA256':source['checkpoint_sha256']})
        data['common'].append({**context,'B2 실험 그룹 ID':idx['comparison_group_id'],**common_ids,
             **{f:shared[f] for f in ('Base 학습(초)','Early 학습(초)','Late 학습(초)','R_early 학습(초)','R_late 학습(초)','이력 학습 합계(초)','장비','PyTorch','CUDA','이력·FT 일정 해시')},
             'B3 공유 예측 캐시(초)':None,'공용 Retain Bank SHA256':file_sha256(job_dir(PARENT,idx,'retain_bank')/'memory_bank/retain_bank.json'),
             '검증 리포트':shared['검증 리포트']})
        for row in old['B']:
            if row['조건']==profile and row['방법']!='M2':
                fields=('시점','방법','예측 기준','Reference 정책','Forget Acc','Retain Acc','Test Acc','Forget Loss','Retain Loss','Test Loss','Forget Gap','Retain Gap','Test Gap','Gap 감소(M0 대비)','MIA AUC','FT·Replay(초)','삭제 작업(초)','Grad Update','방법 체크포인트(MB)','Rollback 일치','최대 확률차','평가 실험 ID','비교 모델 ID','모델 ID')
                classes,=[c for c in old['C'] if c['평가 실험 ID']==row['평가 실험 ID'] and c['예측 기준']==row['예측 기준']]
                class_fields=[str(i) for i in range(10)]+['매크로 평균','최저 클래스']
                data['controls'].append({**context,**{f:row[f] for f in fields},**{f:classes[f] for f in class_fields},
                     'B2 실험 그룹 ID':idx['comparison_group_id'],**common_ids})
        default_values={}; default_hashes={}; common_ref_acc={}; baseline_classes={}
        for key in keys:
            default=key=='default'; eroot=PARENT if default else campaign/'formal'/key; troot=PARENT if default else campaign/'models'/key
            ei=idx if default else inspect_run(eroot,profile); ti=idx if default else inspect_run(troot,profile)
            check(ei['source']==ti['source']==source,'lineage')
            pairs=[]; predictions_seconds=metrics_seconds=0; evaluated=[]
            for h in HISTORIES:
                head={**context,'후보':NAMES[key],'B':'B2' if default else 'B3','시점':h.title(),'방법':'M2','FT 설정':SETTINGS[key]}
                original_name='unlearn_'+h+'_M2' if default else 'original_'+h
                ref_name='reference_ft_'+h if default else 'reference_'+h
                actual=fit_detail(job_dir(troot,ti,original_name),key,base['파라미터 수']); ref=fit_detail(job_dir(troot,ti,ref_name),key,base['파라미터 수'])
                check(all(actual[k]==ref[k] for k in ('planned','actual','selected','trainable')),'Reference FT budget')
                pairs.append((actual,ref))
                if key=='stop':
                    best=float('inf'); strikes=0
                    for val in actual['checks']:
                        better=val['loss']<best; best=min(best,val['loss']); strikes=0 if better else strikes+1
                        data['stops'].append({**context,'시점':h.title(),'확인 Step':val['step'],'Val Loss':val['loss'],'Val Acc':val['accuracy'],
                            '연속 비개선':strikes,'복원 지점':'선택' if val['step']==actual['selected'] else '',
                            '계획 Step':actual['planned'],'실행 Step':actual['actual'],'채택 Step':actual['selected'],
                            '조기 종료':'예' if actual['actual']<actual['planned'] else '아니오','학습 실험 ID':actual['exp']})
                    check(actual['selected']==min(actual['checks'],key=lambda x:x['loss'])['step'],'best restore')
                pname='predict_'+h+('_M2' if default else ''); rname='predict_r_'+h+('_ft' if default else '')
                pred=recorded(eroot,ei,pname,'predictions/model_predictions.parquet'); pref=recorded(eroot,ei,rname,'predictions/model_predictions.parquet')
                ids,probs=prob_table(pred)
                pos={sid:i for i,sid in enumerate(ids)}
                take={s:np.array([pos[sid] for sid in group]) for s,group in by_set.items()}
                targets={s:np.fromiter(group.values(),dtype=int) for s,group in by_set.items()}
                for n in (pname,rname):
                    d=job_dir(eroot,ei,n); predictions_seconds+=read_json(d/'cost.json')['evaluation_seconds']
                    if not default:
                        prov=read_json(d/'prediction_provenance.json'); cache=prov['cache_seconds']
                        if data['common'][-1]['B3 공유 예측 캐시(초)'] is None: data['common'][-1]['B3 공유 예측 캐시(초)']=cache
                        check(cache==data['common'][-1]['B3 공유 예측 캐시(초)'] and not prov['holdout_accessed'],'frozen shared cache')
                for policy in POLICIES:
                    ename='evaluate_'+h+('_M2'+('' if policy=='paired_original' else '_paired_finetuned') if default else '_'+policy)
                    d=job_dir(eroot,ei,ename)
                    er=read_json(recorded(eroot,ei,ename,'metrics/evaluation_report.json'))
                    recorded(eroot,ei,ename,'metrics/metrics.csv'); recorded(eroot,ei,ename,'metrics/mia_samples.csv')
                    metrics_seconds+=read_json(d/'cost.json')['evaluation_seconds']; evaluated.append(er['experiment_id'])
                    check(er['run_mode']=='research' and not er['holdout_accessed'] and er['prediction_rows']==14000 and
                          er['reference_policy']==policy and er['gap_reduction_fixed_reference'] and
                          er['context']['checkpoint_id']==actual['id'] and er['context']['base_model_id']==source['base_model_id'] and
                          er['context']['step']==200+actual['selected'] and er['context']['history']==h and er['context']['method']=='M2','evaluation source')
                    if not default: check(read_json(d/'config.json')['locked_settings_sha256']==locked,'selection locked')
                    fixed=(er['before_prediction_sha256'],er['before_bank_sha256'],er['current_bank_sha256'],er['mia']['selection_sha256'],actual['source_sha'],ref['source_sha'])
                    if default: default_hashes[h,policy]=fixed
                    check(fixed==default_hashes[h,policy],'different exposed split, MIA sample or M0 source')
                    if policy=='paired_original':
                        if default:
                            default_hashes[h,'ref']=er['reference_prediction_sha256']; common_ref_acc[h]=ref_accuracy(job_dir(PARENT,idx,'predict_r_'+h+'_step200')/'predictions/model_predictions.parquet',labels)
                        check(er['reference_prediction_sha256']==default_hashes[h,'ref'],'common reference')
                        ref_acc,ref_forget=common_ref_acc[h]
                    else:
                        check(er['reference']['checkpoint_id']==ref['id'] and er['reference']['step']==200+ref['selected'],'matched reference')
                        ref_acc,ref_forget=ref_accuracy(pref,labels)
                    m=metric_map(d); auc=auc_on_fixed_sample(ids,probs,d/'metrics/mia_samples.csv')
                    check(math.isclose(auc['model'],m['forget','model','mia_auc',''],abs_tol=1e-10),'independent MIA')
                    for kind,label in KINDS.items():
                        get=lambda s,n:m[s,kind,n,'']
                        metrics={f'{g} {label_}':get(s,field) for label_,field in [('Acc','accuracy'),('Loss','cross_entropy'),('Gap','prediction_gap')] for s,g in GROUPS.items()}
                        gap=float(np.abs(probs[kind][take['forget']].astype(np.float64)-ref_forget[kind]).sum(axis=1).mean()/2)
                        check(abs(gap-metrics['Forget Gap'])<1e-8,'independent Forget Gap')
                        for cohort,positions in take.items():
                            scores=probs[kind][positions]; truth=targets[cohort]
                            correct=np.mean(scores.argmax(axis=1)==truth)
                            loss=-np.log(scores[np.arange(len(truth)),truth].astype(np.float64).clip(1.e-12)).mean()
                            check(abs(correct-get(cohort,'accuracy'))<1e-12 and abs(loss-get(cohort,'cross_entropy'))<1e-7,'independent accuracy/loss')
                        if default: default_values[h,policy,kind]=metrics,auc[kind]
                        initial,baseline_auc=default_values[h,policy,kind]; lookup=er['reference']
                        data['B'].append({**head,'예측 기준':label,'Reference 정책':policy,**metrics,'Gap 감소(M0 대비)':get('forget','gap_reduction'),
                             'Δ Gap(기본 M2 대비)':metrics['Forget Gap']-initial['Forget Gap'], 'Retain Δ(pp)':100*(metrics['Retain Acc']-initial['Retain Acc']),
                             'Test Δ(pp)':100*(metrics['Test Acc']-initial['Test Acc']), 'MIA AUC':auc[kind],
                             'MIA 거리 Δ':abs(auc[kind]-.5)-abs(baseline_auc-.5),'MIA 종류':'팀 기본 CNN' if kind=='model' else '결합 확률 보조',
                             'MIA 멤버 수':er['mia']['member_count'],'MIA 비멤버 수':er['mia']['nonmember_count'],
                             '계획 Step':actual['planned'],'실행 Step':actual['actual'],'채택 Step':actual['selected'],'Grad Update':actual['actual'],
                             '조기 종료':'예' if actual['actual']<actual['planned'] else '아니오','FT·Replay(초)':actual['ft'],'삭제 작업(초)':actual['unlearn'],
                             '방법 체크포인트(MB)':actual['bytes']/1e6,'학습 파라미터':actual['trainable'],'Reference Forget Acc':ref_acc[kind],
                             'Forget Acc−Reference(pp)':100*(metrics['Forget Acc']-ref_acc[kind]),'Val Acc':get('validation','accuracy'),
                             'Val Loss':get('validation','cross_entropy'),'Val Gap':get('validation','prediction_gap'),'평가 실험 ID':er['experiment_id'],
                             '학습 실험 ID':actual['exp'],'모델 ID':actual['model'],'B2 Original 체크포인트 ID':actual['source'],
                             'Reference 모델 ID':lookup['model_id'],'실험 그룹 ID':ei['comparison_group_id'],**common_ids})
                        if policy=='paired_original':
                            accs=[m['public_test',kind,'accuracy',str(i)] for i in range(10)]
                            if default: baseline_classes[h,kind]=accs
                            changes=[100*(a-b) for a,b in zip(accs,baseline_classes[h,kind],strict=True)]
                            low=min(changes)
                            data['C'].append({**head,'예측 기준':label,**{str(i):v for i,v in enumerate(accs)},'매크로 평균':fmean(accs),
                                '전체 Test Acc':metrics['Test Acc'],'최저 클래스':', '.join(str(prep['class_names'][i]) for i,a in enumerate(accs) if a==min(accs)),
                                '최저 변화 클래스(B2 대비)':'기준' if default else ', '.join(str(prep['class_names'][i]) for i,diff in enumerate(changes) if abs(diff-low)<1e-10),
                                '최저 클래스 변화(pp)':low,'클래스 3 변화(pp)':changes[3],
                                '평가 실험 ID':er['experiment_id'],'실험 그룹 ID':ei['comparison_group_id']})
            all_fits=[s for pair in pairs for s in pair]; e,l=pairs
            data['cost'].append({**context,'후보':NAMES[key],'B':'B2' if default else 'B3','실험 그룹 ID':ei['comparison_group_id'],
               **common_ids,'기록 출처':'B2 기존 결과' if default else 'B3 신규 실행','Base 학습(초·공통)':shared['Base 학습(초)'],
               '이력 학습(초·공통)':shared['이력 학습 합계(초)'],'추가 Base 학습 횟수':0,'추가 이력 학습 횟수':0,
               'Original Early FT(초)':e[0]['ft'],'Original Late FT(초)':l[0]['ft'],'Reference Early FT(초)':e[1]['ft'],'Reference Late FT(초)':l[1]['ft'],
               '계획 Step(E/L)':str(e[0]['planned'])+' / '+str(l[0]['planned']),'실행 Step(E/L)':str(e[0]['actual'])+' / '+str(l[0]['actual']),
               '채택 Step(E/L)':str(e[0]['selected'])+' / '+str(l[0]['selected']),'학습 파라미터':e[0]['trainable'],
               'Memory Bank 처리(초)':sum(x['memory'] for x in all_fits),'Retain 배치 준비(초)':None if default else sum(x['select'] for x in all_fits),
               '조기 종료 검증(초·FT에 포함)':sum(x['val'] for x in all_fits),'예측(초)':predictions_seconds,'지표 계산(초)':metrics_seconds,
               '평가 실행(초)':predictions_seconds+metrics_seconds,'체크포인트 재로딩 검증(초)':sum(x['reload'] for x in all_fits),
               'FT 체크포인트 합계(MB)':sum(x['bytes'] for x in all_fits)/1e6,'장비':protocol['runtime']['gpu'],'PyTorch':protocol['runtime']['torch'],
               'CUDA':protocol['runtime']['cuda'],'학습 그룹 ID':ti['comparison_group_id'],'Early 학습 실험 ID':e[0]['exp'],'Late 학습 실험 ID':l[0]['exp'],
               'Early 평가 실험 ID':evaluated[0],'Late 평가 실험 ID':evaluated[2]})
        print('Audited',profile,flush=True)
    for table,expected in [('A',len(profiles)),('B',len(profiles)*len(keys)*8),('cost',len(profiles)*len(keys)),('C',len(profiles)*len(keys)*4),
                           ('common',len(profiles)),('controls',len(profiles)*12),('validation',2*len(validation_keys))]:
        check(len(data[table])==expected,f'{table}: incomplete matrix, {len(data[table])} vs {expected}')
    if not data['stops']: del data['stops']
    source_rows=old['B']; default_rows=[r for r in data['B'] if r['B']=='B2']
    for r in default_rows:
        match,=[s for s in source_rows if s['조건']==r['조건'] and s['방법']=='M2' and all(s[f]==r[f] for f in ('시점','예측 기준','Reference 정책'))]
        check(all(abs(r[f]-match[f])<1.e-10 for f in ('Test Acc','Retain Acc','Forget Gap','MIA AUC','FT·Replay(초)')),'B2 workbook parity')
    parts=summarize_comparison(data['B'],keys)
    out={'tables':formatted_tables(data),'keys':keys,'names':NAMES,'settings':SETTINGS,'chosen':chosen,'preference':preference,
         'summaries':parts,'protocol_sha256':file_sha256(campaign/'protocol.json'),'selection_sha256':locked,'profiles':profiles}
    if report_root is None:
        return out
    dest=report_root/('preview' if preview else 'final');dest.mkdir(parents=True,exist_ok=True)
    update_json(dest/'tables.json',out)
    if not preview:
        table=out['tables']['B']
        with (dest/'M2_comparison.csv').open('w',newline='',encoding='utf-8-sig') as stream:
            writer=csv.writer(stream);writer.writerow(table['headers']);writer.writerows(table['rows'])
    print(dest,flush=True)


def summarize_comparison(metric_rows,keys):
    parts={}
    for key in keys:
        rows=[r for r in metric_rows if r['후보']==NAMES[key] and r['예측 기준']=='CNN' and r['Reference 정책']==POLICIES[0]]
        parts[key]={}
        slices=[('전체',rows)]
        for field,values in [('시점',('Early','Late')),('데이터셋',('CIFAR-10','SVHN')),('시나리오',('S1','S2'))]:
            slices.extend((v,[r for r in rows if r[field]==v]) for v in values)
        for group,ranges in slices:
            if not ranges: continue
            parts[key][group]={s:fmean(r[s] for r in ranges) for s in ('Forget Acc','Retain Acc','Test Acc','Forget Gap','Δ Gap(기본 M2 대비)','Retain Δ(pp)','Test Δ(pp)',
                                         'MIA AUC','MIA 거리 Δ','FT·Replay(초)','계획 Step','실행 Step','채택 Step','Gap 감소(M0 대비)')}
            parts[key][group]['Gap 개선 수']=sum(r['Δ Gap(기본 M2 대비)']<-1e-12 for r in ranges)
            parts[key][group]['세 지표 동시 충족 수']=sum(r['Δ Gap(기본 M2 대비)']<-1e-12 and r['Retain Δ(pp)']>=0 and r['Test Δ(pp)']>=0 for r in ranges)
    return parts


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preview',action='store_true'); args=p.parse_args()
    available=[k for k in CHANGES if (OUT/'formal'/k/'indexes'/(PILOT+'.json')).is_file() and
               read_json(OUT/'formal'/k/'indexes'/(PILOT+'.json'))['status']=='PASS'] if args.preview else list(CHANGES)
    collect([PILOT] if args.preview else EXPECTED_PROFILES,['default',*available],args.preview)
