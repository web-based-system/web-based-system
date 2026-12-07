"""Join the verified new cell to the three previously measured factorial controls."""
import argparse
import csv
from statistics import fmean

from run_pair import (CELLS, EXPECTED_PROFILES, HERE, HISTORIES, KEY, OUTPUT, PILOT,
                      PREVIOUS, file_sha256, ft, load_index, original, read_json, register_recipe)
import report


def records(table):
    return [dict(zip(table['headers'], row, strict=True)) for row in table['rows']]


def verify_fixed_targets(profile, data):
    """Compare the reference probabilities, M0, deletion, MIA samples and memory across all four cells."""
    fixed = {}
    for key in CELLS:
        root = original.PARENT if key=='default' else (OUTPUT if key==KEY else PREVIOUS)/'formal'/key
        idx = report.inspect_run(root, profile)
        for h in HISTORIES:
            job = 'evaluate_'+h+('_M2' if key=='default' else '_paired_original')
            evaluation = read_json(original.recorded(root, idx, job, 'metrics/evaluation_report.json'))
            signature = (idx['source']['split_hash'], idx['source']['deletion_request_hash'],
                         evaluation['context']['base_checkpoint_sha256'], evaluation['current_bank_sha256'],
                         evaluation['before_prediction_sha256'], evaluation['reference_prediction_sha256'],
                         evaluation['mia']['selection_sha256'])
            if key=='default':
                fixed[h] = signature
            ft.check(signature==fixed[h], 'four-cell fixed comparison '+profile+' '+h)
            csv_path=original.recorded(root,idx,job,'metrics/metrics.csv')
            ft.check(csv_path.parent.parent==original.job_dir(root,idx,job), 'recorded metrics location')
            lookup=report.metric_map(csv_path.parent.parent)
            for kind,display in report.KINDS.items():
                row=data[profile,h.title(),display,ft.NAMES[key]]
                ft.check(row['평가 실험 ID']==evaluation['experiment_id'] and
                         all(abs(row[field]-lookup[subset,kind,metric,''])<1.e-10 for field,subset,metric in (
                             ('Forget Gap','forget','prediction_gap'),('Retain Acc','retain','accuracy'),
                             ('Test Acc','public_test','accuracy'))), 'published values and original evaluator disagree')


def pair_differences(metric_rows):
    keyed={(r['조건'],r['시점'],r['예측 기준'],r['후보']):r for r in metric_rows if r['Reference 정책']=='paired_original'}
    profiles=sorted({p for p,h,kind,k in keyed})
    for p in profiles:
        verify_fixed_targets(p,keyed)
    deltas={}
    paired_rows=[]
    for control in CELLS[:-1]:
        for kind in ('CNN','결합'):
            rows=[]
            for p in profiles:
                for h in HISTORIES:
                    combo=keyed[p,h.title(),kind,ft.NAMES[KEY]]
                    other=keyed[p,h.title(),kind,ft.NAMES[control]]
                    difference={field:combo[field]-other[field] for field in ('Forget Gap','Retain Acc','Test Acc','MIA AUC','FT·Replay(초)')}
                    difference['MIA 거리']=abs(combo['MIA AUC']-.5)-abs(other['MIA AUC']-.5)
                    rows.append({'조건':p,'시점':h.title(),'데이터셋':combo['데이터셋'],'시나리오':combo['시나리오'],**difference})
                    paired_rows.append({'조건':p,'데이터셋':combo['데이터셋'],'시드':combo['시드'],'시나리오':combo['시나리오'],
                        '시점':h.title(),'예측 기준':kind,'비교 설정':ft.NAMES[control],'Forget Gap Δ':difference['Forget Gap'],
                        'Retain Δ(pp)':100*difference['Retain Acc'],'Test Δ(pp)':100*difference['Test Acc'],
                        'MIA AUC Δ':difference['MIA AUC'],'FT 시간 Δ(초)':difference['FT·Replay(초)'],
                        '추가 Step':combo['실행 Step']-other['실행 Step'],'조합 평가 실험 ID':combo['평가 실험 ID'],'비교 평가 실험 ID':other['평가 실험 ID']})
            groups={'전체':rows}
            for field in ('시점','데이터셋','시나리오'):
                for tag in {r[field] for r in rows}:
                    groups[tag]=[r for r in rows if r[field]==tag]
            comparison={}
            for tag,part in groups.items():
                smaller=[r for r in part if r['Forget Gap'] < -1.e-12]
                comparison[tag]={f:fmean(r[f] for r in part) for f in ('Forget Gap','Retain Acc','Test Acc','MIA AUC','MIA 거리','FT·Replay(초)')}
                comparison[tag].update(n=len(part),gap_wins=len(smaller),three_wins=sum(r['Test Acc']>=0 and r['Retain Acc']>=0 for r in smaller))
            deltas.setdefault(control,{})[kind]=comparison
    return deltas,paired_rows


def collect(preview):
    register_recipe()
    profiles=[PILOT] if preview else list(EXPECTED_PROFILES)
    spec=read_json(OUTPUT/'protocol.json')
    previous_path=original.ROOT/'report/final/tables.json'
    ft.check(file_sha256(previous_path)==spec['previous_report_sha256'] and file_sha256(PREVIOUS/'completion.json')==spec['prior_completion_sha256'], 'original results changed')
    prior=read_json(previous_path)
    ft.check(prior['selection_sha256']==spec['prior_selection_sha256'] and prior['chosen']=='steps','previous single-factor selection')
    new=report.collect(profiles,['default',KEY],preview,campaign=OUTPUT,expected_candidates=(KEY,),report_root=None)
    tables={t:records(table) for t,table in new['tables'].items()}
    for t,multiplier in [('B',8),('cost',1),('C',4)]:
        source=[r for r in records(prior['tables'][t]) if r['조건'] in profiles]
        default=[r for r in source if r['후보']==ft.NAMES['default']]
        ft.check(default==[r for r in tables[t] if r['후보']==ft.NAMES['default']], 'reused default mismatch: '+t)
        single=[r for r in source if r['후보'] in (ft.NAMES['lr'],ft.NAMES['steps'])]
        if t=='cost':
            for row in single: row['기록 출처']='기존 단일 변경 결과'
            for row in tables[t]:
                if row['후보']==ft.NAMES[KEY]:row['기록 출처']='조합 신규 실행'
        tables[t].extend(single)
        ft.check(len(tables[t])==len(profiles)*len(CELLS)*multiplier,'four-cell table '+t)
    original_cache={r['조건']:r['B3 공유 예측 캐시(초)'] for r in records(prior['tables']['common'])}
    for row in tables['common']:
        row['조합 예측 캐시(초)']=row.pop('B3 공유 예측 캐시(초)')
        row['단일 변경 공유 캐시(초)']=original_cache[row['조건']]
    all_summaries=report.summarize_comparison(tables['B'],CELLS)
    if not preview:
        for k in CELLS[:-1]:
            ft.check(all_summaries[k]==prior['summaries'][k],'three historical cell means: '+k)
    contrasts,tables['pairs']=pair_differences(tables['B'])
    new.update(design='learning_rate_by_steps',keys=list(CELLS),names={k:ft.NAMES[k] for k in CELLS},
               settings=spec['cells'],previous_chosen=prior['chosen'],tables=report.formatted_tables(tables),
               summaries=all_summaries, contrasts=contrasts)
    dest=HERE/'report'/('preview' if preview else 'final');dest.mkdir(exist_ok=True,parents=True)
    report.update_json(dest/'tables.json',new)
    if not preview:
        table=new['tables']['B']
        with (dest/'M2_comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(table['headers']);writer.writerows(table['rows'])
    print('Four matched settings and both reference policies verified:',dest,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--preview',action='store_true')
    collect(parser.parse_args().preview)
