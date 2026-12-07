"""Read the exported Excel file back, compare cached values with measured jobs, and publish."""
import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter


ROOT=Path(__file__).resolve().parent
FILES={'pairs':'조합 차이','validation':'Validation 선정','A':'표 A 고정 CNN','B':'표 B 삭제 결과','cost':'표 B-2 실험 비용',
       'C':'표 C 클래스별','stops':'조기 종료 이력','common':'공통 학습 비용','controls':'공통 M0 M1 M3'}
MAIN=['Test Acc','Test Δ(pp)','Retain Acc','Retain Δ(pp)','Forget Gap','Δ Gap(기본 M2 대비)','MIA AUC','실행 Step','FT·Replay(초)']


def require(value,reason):
    if not value: raise ValueError(reason)


def equals(actual,wanted):
    if isinstance(wanted,(float,int)):
        return isinstance(actual,(int,float)) and math.isfinite(actual) and abs(actual-wanted)<1e-8
    return (actual is None and wanted in ('',None)) or actual==wanted


def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def verify(folder,full,combination=False):
    spec=json.loads((folder/'tables.json').read_text(encoding='utf8'))
    data=spec['tables'];path=folder/'staged.xlsx'
    with ZipFile(path) as z:require(z.testzip() is None,'invalid XLSX container')
    values=load_workbook(path,data_only=True);expressions=load_workbook(path,data_only=False)
    keys=spec['keys'];n=len(spec['profiles']);facts=[]; formula_count=0
    require(combination==(spec.get('design')=='learning_rate_by_steps'),'wrong workbook design')
    require(values.sheetnames[:3]==['비교 요약','조건별 비교','조합 차이' if combination else 'Validation 선정'],'first tabs')
    if full:require(len(keys)==(4 if combination else 6) and n==8 and len(values.sheetnames)==10,'full experiment')
    for k,t in data.items():
        s=values[FILES[k]];w=len(t['headers']);total=len(t['rows']);require(s.max_row==total+4 and s.max_column==w and s.freeze_panes=='A5','sheet bounds or panes '+k)
        require(len(s.tables)==1 and next(iter(s.tables.values())).ref==f'A4:{get_column_letter(w)}{total+4}','filter range '+k)
        require([c.value for c in s[4]]==t['headers'],'column names '+k)
        for row,row_cells in zip(t['rows'],s.iter_rows(min_row=5),strict=True):
            for expected,cell in zip(row,row_cells,strict=True):
                require(equals(cell.value,expected),f'{s.title} {cell.coordinate}: {cell.value!r} versus {expected!r}')
        facts.append((s.title,total))
    raw=[dict(zip(data['B']['headers'],row,strict=True)) for row in data['B']['rows']]
    for i,rec in enumerate(keys):
        for offset,mode in [(5,'CNN'),(8+len(keys),'결합')]:
            rows=[r for r in raw if r['후보']==spec['names'][rec] and r['예측 기준']==mode and r['Reference 정책']=='paired_original']
            require(len(rows)==2*n,'unbalanced workbook case');r=offset+i
            for j,metric in enumerate(MAIN,3):
                expect=sum(row[metric] for row in rows)/len(rows)
                require(equals(values.worksheets[0].cell(r,j).value,expect),'wrong summary average')
                require(expressions.worksheets[0].cell(r,j).data_type=='f','missing summary formula')
    if combination:
        first=11+2*len(keys)
        require(len(data['pairs']['rows'])==n*2*2*3,'incomplete contrasts')
        for kind in ('CNN','결합'):
            for key in ('default','lr','steps'):
                diff=spec['contrasts'][key][kind]['전체']; combo=spec['summaries']['lr_steps']['전체']; control=spec['summaries'][key]['전체']
                expected=[spec['names'][key],kind,diff['Forget Gap'],100*diff['Retain Acc'],100*diff['Test Acc'],diff['MIA AUC'],
                          diff['FT·Replay(초)'],combo['실행 Step']-control['실행 Step'],diff['gap_wins'],diff['three_wins'],diff['n']]
                for cell,wanted in zip(values.worksheets[0][first],expected,strict=True):
                    require(equals(cell.value,wanted),'incorrect paired summary '+cell.coordinate)
                first+=1
    grouped=list(values.worksheets[1].values)[4:]
    for r in grouped:
        name,mode,section,level=r[:4];field={'데이터셋':'데이터셋','이력':'시점','시나리오':'시나리오'}.get(section)
        rows=[v for v in raw if v['후보']==name and v['예측 기준']==mode and v['Reference 정책']=='paired_original' and (not field or v[field]==level)]
        require(len(rows)==r[4] and all(equals(x,sum(s[k] for s in rows)/len(rows)) for x,k in zip(r[5:11],MAIN[:6],strict=True)),'group summaries')
        good=[s for s in rows if s[MAIN[5]]<0]
        require(r[11]==len(good) and r[12]==sum(s[MAIN[1]]>=0 and s[MAIN[3]]>=0 for s in good),'group direction counts')
    for s in expressions:
        for line in s.iter_rows():
            for c in line:
                require(c.data_type!='e' and values[s.title][c.coordinate].data_type!='e','Excel error '+s.title+'!'+c.coordinate)
                if c.data_type=='f':
                    v=values[s.title][c.coordinate].value
                    require(isinstance(v,(int,float)) and math.isfinite(v),'formula cache '+s.title+'!'+c.coordinate)
                    formula_count+=1
    values.close();expressions.close()
    print('Tables',facts,'valid cached formulas',formula_count,flush=True)
    return path


def publish(staged,combination=False):
    filename='B_STEP4_C_학습률_스텝수_조합비교.xlsx' if combination else 'B_STEP4_C_미세조정_5항목_실험기록.xlsx'
    output=ROOT.parent/'outputs/step4_b_comparison'/filename
    if output.exists():
        require(sha(output)==sha(staged),f'Existing published file differs: {output}')
    else:
        with tempfile.NamedTemporaryFile(dir=output.parent,delete=False,suffix='.tmp') as tmp:
            with staged.open('rb') as src: shutil.copyfileobj(src,tmp)
            name=Path(tmp.name)
        try:
            require(sha(name)==sha(staged),'staging copy')
            os.rename(name,output)
        finally:
            name.unlink(missing_ok=True)
    print('Published',output,sha(output),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preview',action='store_true');p.add_argument('--publish',action='store_true')
    p.add_argument('--combination',action='store_true')
    args=p.parse_args();require(not(args.preview and args.publish),'preview cannot be delivered')
    root=ROOT/'combination' if args.combination else ROOT
    staged=verify(root/'report'/('preview' if args.preview else 'final'),not args.preview,args.combination)
    if args.publish:publish(staged,args.combination)
