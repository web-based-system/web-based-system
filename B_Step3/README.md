# B STEP3 코드와 주요 결과 - GitHub 공유본

기준은 팀 공통 개발 규격 v1.1이다. B의 모델·Unlearning 코드와 주요 실험 결과를 함께 제공한다. 웹 API·DB·화면 연동은 C·D 담당이다.

## 완료 상태 (2026-11-18)

실제 연구 실행일은 2026-11-17이다. CIFAR-10/SVHN × seed 21/42 × S1/S2의 **8/8 조건 PASS**, **S3-01~S3-12 총 96개 검증 PASS**다. 결과 분석과 최종 실행·인계 기록, 노트북 출력 정리를 완료했다. C·D의 **S3-13 API·DB·작업·화면 통합은 NOT_RUN**으로 별도 관리한다.

## 함께 제공하는 주요 결과

- [공유본 README와 포함 범위](../B_STEP3_완료자료/README.md)
- [결과 분석 PDF](../B_STEP3_완료자료/B_STEP3_결과분석.pdf) / [텍스트](../B_STEP3_완료자료/B_STEP3_결과분석.txt)
- [최종 실행·인계 기록](../B_STEP3_완료자료/B_STEP3_최종실행_인계기록.txt)
- [실행 완료 정리본 노트북](../B_STEP3_완료자료/B_Step3_실행완료_정리본.ipynb)
- [검증 요약](../B_STEP3_완료자료/B_STEP3_검증결과_통합.csv) / [완료 상태](../B_STEP3_완료자료/completion_status.json)
- [최종 방법 비교](../B_STEP3_완료자료/tables/step3_final_comparisons.csv) / [학습 타임라인](../B_STEP3_완료자료/tables/step3_history_timeline.csv)
- [상세 원자료와 전체 보존본 위치](../B_STEP3_완료자료/preserved_artifacts.json)

이 공유본에는 상세 evidence 폴더, 중복 소스 ZIP과 전체 장형 지표를 넣지 않았다. 전체 보존 자료는 파일 소유자의 로컬 완료 폴더·최종 인계 ZIP과 [기존 Drive의 정식 연구 결과](https://drive.google.com/drive/folders/1mNbJM9rVBlckFgCF3d7dB5-XfX5VYkKU)에 보존한다. 두 위치의 범위는 `preserved_artifacts.json`에 구분했다. 로컬 인계 ZIP을 Drive에 새로 올리거나 접근 권한을 변경하지 않았다.

## 코드와 실행 진입점

`ml/`, `contracts/`, `data_pipeline/`, `evaluation/`, `validation/`, `scripts/`, `configs/`, `tests/`, `vendor/`를 함께 유지한다. Python 연구 코드와 실험 설정은 실제 실행 원본과 동일하다. 의존성은 `requirements-B.txt`, 테스트 의존성은 `requirements-test.txt`를 사용한다. Colab에서는 기존 PyTorch·torchvision·CUDA 조합을 유지한다. 팀 공용 requirements와 저장소 루트 설정을 이 폴더로 덮어쓰지 않는다.

모델 진입점은 `from ml import train, predict, unlearn`이고 각 함수는 `(config, inputs, output_dir, on_progress=None)`를 받는다. C가 내부 경로를 해석하고 반환된 RunResult·상대 경로·진행 콜백을 API와 연결한다.

Colab에서는 위의 **실행 완료 정리본**을 먼저 연다. 저장된 결과 조회에는 학습 재실행이 필요하지 않다. `notebooks/B_Step3_Colab.ipynb`는 테스트가 참조하는 준비 당시 원본으로 유지했다. 준비 단계의 `validation_reports/` 6개 출력은 전체 보존본의 원본 소스 ZIP에만 남겨 두었다.

새 GPU 실행에는 STEP2의 Base 체크포인트·준비 자료, 공식 이미지와 원본 `B_STEP3_Source.zip`이 필요하다. 실제 실행 소스 ZIP은 전체 보존본의 `source/B_STEP3_Source.zip`이며 이 간소본에는 없다. `preserved_artifacts.json`에서 위치·해시를 확인하고 파일 소유자로부터 받아 사용한다. 입력이 빠지면 임의 분할·모델로 대체하지 않는다.

## 분석 재생성과 파일 명세

주요 표·그래프·분석 문서는 바로 열 수 있다. `reproduce_analysis/`의 분석 코드를 다시 실행하려면 **별도로 보존한 전체 인계 자료의 원자료**를 입력해야 한다. [분석 재생성 안내](../B_STEP3_완료자료/reproduce_analysis/분석_재생성_안내.txt)에 경로 지정 예가 있다. 이 공유본만으로 원자료 재집계나 학습 재현을 완료할 수 있다고 주장하지 않는다.

`BUNDLE_MANIFEST.json`은 이 코드 폴더에 실제로 있는 파일의 SHA-256·크기를 기록한다. 결과 폴더의 `LOCAL_FILES_MANIFEST.json`은 그 폴더에 실제 포함한 파일만 기록한다. `export_manifest.json`은 외부 Drive 연구 결과 3,666개에 대한 명세이며 GitHub에 그 바이트가 포함됐다는 뜻은 아니다.

분석 PDF/TXT는 수치·문장을 바꾸지 않은 원본이다. 그 안에 언급된 `evidence/`, `source/`, 전체 지표·클래스별 표·전체 작업 비용표는 **전체 보존본 기준 경로**다. 간소본 README와 `preserved_artifacts.json`으로 포함 범위를 확인한다.

프로젝트 설명서의 필수 요구사항을 우선 적용한다. `TEAM_DEVELOPMENT_SPEC_v1.1.txt`는 인터페이스·저장·실행 계약, `STEP_CHECKLIST_v1.1.txt`는 단계별 검증 기준이다.

## 터미널 실행

현재 작업 폴더를 `B_Step3/`로 지정한다. 아래 경로는 실제 압축 해제 위치나 기존 Drive 위치에 맞춘다.

```bash
python scripts/reproduce.py \
  --step2-root /content/B_Step2 \
  --raw-dir /content/B_Step3/data/raw \
  --output-root /content/drive/MyDrive/Project6/B/step3/artifacts \
  --dataset cifar10 --seed 21 --scenario S1 --device cuda \
  --check-inputs
```

입력이 정상일 때 동일 명령에서 `--check-inputs`를 빼면 실제 한 조건을 실행한다. 전체 조건은 `--dataset`·`--seed`·`--scenario`를 제거하고 `--all`로 바꾼다. 원본이 없을 때는 `--download-raw --check-inputs`로 원본 확보와 사전 검증을 먼저 수행한다. 다운로드 옵션은 공식 이미지 원본만 확보하며 Base를 재학습하거나 준비된 분할을 대체하지 않는다.

`--step2-root`는 `artifacts/prepared/`와 `artifacts/runs/`를 포함하는 폴더다. `--raw-dir`는 CIFAR-10의 `cifar-10-batches-py/`를 포함하는 상위 폴더와 SVHN의 공식 `.mat` 파일 저장 위치다. 원본·준비 자료·체크포인트의 ID와 해시가 일치해야 한다.

## 고정된 실험 조건

| 항목 | 실행 규칙 |
| --- | --- |
| Base | 같은 조건의 STEP 2 Base 가중치를 네 추가 학습 모델에서 공유 |
| 추가 학습 | 새 Adam, lr 0.0003, batch 50, 총 200 Step |
| 배치 묶음 | B_core 160배치, B_fill 40배치, E 40배치 |
| Early / Late | E→B_core / B_core→E. 동일한 묶음과 내부 순서 사용 |
| Reference | R_early=B_fill→B_core, R_late=B_core→B_fill. Episode 노출 0회 |
| Episode 노출 | 각 이미지 정확히 4회 |
| 중간 저장·예측 | 추가 학습 Step 0·40·100·160·200 |
| M1 | Episode 메모리만 제거, CNN 가중치 유지 |
| M2 | 동일 Original에서 Base로 50 Step, lr 0.0001, 새 Adam. 대응 Reference에도 같은 FT 수행 |
| M3 | Early는 Step 0에서 200 Step 재실행, Late는 Step 160에서 B_fill 40 Step 실행 |
| 복원 판정 | 같은 환경에서 확률 기준 atol=1e-6, rtol=1e-5 |
| 예측 | 모델·k-NN·결합 확률을 원래 정밀도로 저장 |
| 평가 | Accuracy·Cross-Entropy·Prediction Gap·MIA·시간·업데이트·체크포인트 용량 |

M1~M3와 삭제 후 Reference 비교는 같은 retain-only 메모리 스냅샷을 사용한다. 특징 추출기는 STEP 2 Base의 128차원 추출기로 고정한다. 설정 선택에 Public Test/Holdout 결과를 사용하지 않는다. M2의 `paired_finetuned` Reference와 방법 간 공통 비교용 `paired_original` Reference 지표를 구분한다.

## 결과 파일과 완료 판정

출력 루트의 `run_index.json`은 조건별 실험 ID·검증 보고서 위치·연구 검증 여부를 연결한다. `research_summary.json`은 전체 상태와 통과한 조건 수를 기록한다. 각 실험은 `artifacts`로 지정한 출력 루트 아래 `exp_<UUID>/`에 독립적으로 저장된다.

주요 산출물은 다음과 같다.

- 확정 설정·환경·입력 해시와 공개 코드 출처
- 배치 일정·실제 노출 로그·학습 이력
- 모델·Optimizer·Python/NumPy/PyTorch CPU/CUDA 난수 상태·Step·배치 일정이 포함된 체크포인트
- 중간 Step과 삭제 전후 샘플별 Parquet 예측
- Reference 정책을 구분한 지표·MIA 표본 ID·점수·비용
- 체크리스트별 상태와 증거 경로를 담은 검증 결과

원본 상태를 보존하고 변경 실행은 새 실험 ID로 기록한다. 실제 검증에 실패한 경우 실패 증거를 남기며, 허용 오차나 실험 수량을 낮춰 통과시키지 않는다.

## 팀 전달 시 확인할 사항

B는 코드·체크포인트·메모리·예측·설정·로그·검증 보고서를 전달한다. C는 반환된 상대 경로를 자원 ID와 작업 상태에 연결하고, D는 파일과 같은 수치를 표시한다. 실험 자료를 일반 Git에 직접 추가하기보다 팀이 정한 파일 저장소와 해시 명세를 사용한다. 팀 공용 requirements와 웹 코드를 이 패키지로 덮어쓰지 않는다.

팀 main 코드에서 유지한 부분과 변경한 경계는 `docs/CHANGES_FROM_TEAM_MAIN.md`에 기록한다. 이전 STEP 2 파일과 팀원의 코드는 그대로 보존한다.
