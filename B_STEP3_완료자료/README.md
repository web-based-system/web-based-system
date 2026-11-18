# B STEP3 주요 결과 - GitHub 공유본

B의 STEP3 정식 연구 8/8 조건, S3-01~S3-12 총 96개 PASS다. C·D의 S3-13 웹·API 통합은 NOT_RUN이다. 기준은 팀 공통 개발 규격 v1.1이다.

## 먼저 볼 자료

- [결과 분석 PDF](B_STEP3_결과분석.pdf) / [텍스트](B_STEP3_결과분석.txt)
- [최종 실행·인계 기록](B_STEP3_최종실행_인계기록.txt)
- [실행 완료 정리본 노트북](B_Step3_실행완료_정리본.ipynb)
- [통합 검증 요약](B_STEP3_검증결과_통합.csv) / [완료 상태](completion_status.json)
- [방법별 최종 비교](tables/step3_final_comparisons.csv)
- [M2의 FT Reference 별도 비교](tables/step3_reference_ft_comparisons.csv)
- [학습 타임라인](tables/step3_history_timeline.csv)
- [분석 재생성 안내](reproduce_analysis/분석_재생성_안내.txt)

## 이 폴더의 포함 범위

분석 문서, 주요 비교표 8개, 그래프 3개, 정리된 노트북, 검증·상태 요약과 분석 코드를 제공한다. 상세 원자료·중복 소스 ZIP·전체 장형 지표는 전체 보존본에 유지한다.

분석 PDF/TXT는 전체 보존본 기준의 원본 문서를 그대로 복사했다. 문서 안의 `evidence/`, `source/`, `tables/step3_metrics_all.csv`, `step3_classwise_final.csv`, `step3_costs.csv`는 이 간소본에는 없으며 전체 보존본에 있다. 실제 결과 수치와 PDF를 수정하지 않았다.

주요 표는 0~1 비율·초·바이트 등 원래 정밀도를 유지한다. `paired_original`과 `paired_finetuned`를 구분하고 방법 시간 비교는 `method_elapsed_seconds`를 사용한다. 두 Reference 정책을 섞거나 측정 범위가 다른 원시 시간을 단순 비교하지 않는다.

## 상세 원자료와 전체 보존본

[preserved_artifacts.json](preserved_artifacts.json)에 파일 소유자 PC의 전체 완료 폴더·최종 인계 ZIP·원본 소스 ZIP과 기존 Drive 연구 결과를 구분해 기록했다. 전체 ZIP은 이 작업에서 Drive나 GitHub에 올리지 않았다. 다른 팀원이 전체 분석을 다시 생성하려면 소유자로부터 전체 보존 ZIP을 별도로 받아야 한다.

기존 Drive의 약 3.71GB 연구 결과는 [원본 폴더](https://drive.google.com/drive/folders/1mNbJM9rVBlckFgCF3d7dB5-XfX5VYkKU)와 [export_manifest.json](export_manifest.json)으로 찾는다. 접근 권한은 소유자가 관리한다.

`reproduce_analysis/`는 전체 보존본의 raw/evidence/base-cost 입력을 별도로 받아 TXT·표·그림을 다시 만드는 코드다. 이 폴더만으로 상세 원자료를 재집계할 수 있다는 뜻은 아니다. 모델 재실행에는 [코드 README](../B_Step3/README.md)에 적힌 STEP2 입력과 공식 이미지가 추가로 필요하다.

## 파일 명세

[LOCAL_FILES_MANIFEST.json](LOCAL_FILES_MANIFEST.json)은 **이 폴더에 실제 포함한 파일만** 기록한다. 명세 자체는 자기 참조 해시를 피하기 위해 목록에서 제외한다. [코드 명세](../B_Step3/BUNDLE_MANIFEST.json)는 코드 폴더를 대상으로 한다. `export_manifest.json`의 3,666개는 외부 연구 결과이며 이 GitHub 폴더의 파일 수가 아니다.
