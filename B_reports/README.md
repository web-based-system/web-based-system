# B 담당 STEP 4·5 실험 결과

**이미지의 최종 조합은 채널을 확대한 CNN에 가중치 감쇠를 적용한 B2와 이력별로 미세조정하는 M4 v2다.** Aegis 2.0 텍스트 실험에서는 별도의 MLP와 M2를 사용했다. 이미지와 텍스트의 Holdout 결과도 각각 읽어야 한다.

이 기록은 팀의 `B-STEP4` 브랜치(`0069c7e`)에 추가한 후속 실험이다. 기존 `B_Step4`와 `step4_results`의 PDF·설정은 초기 B0~B3 실험 기록으로 보존했다. 이후의 모델 선정 근거와 비교 결과는 아래 자료에 있다.

## 엑셀 6개에서 확인할 내용

| 단계 | 파일 | 읽을 내용 |
|---|---|---|
| STEP 4 · 모델 | [전체 실험 기록](step4/B_STEP4_B_전체실험기록.xlsx) | B1 기준, 단일 변경 5개, 채널 확대를 포함한 조합 2개 |
| STEP 4 · 모델 | [가중치 감쇠 고정 비교](step4/B_STEP4_B_가중치감쇠_고정_4조합_비교.xlsx) | 기존 채널 확대 조합과 추가 조합 3개. 학습 중단 시 실행한 에포크와 복원한 에포크 |
| STEP 4 · 미세조정 | [5개 항목 비교](step4/B_STEP4_C_미세조정_5항목_실험기록.xlsx) | 학습률, 스텝 수, 조기 종료, 갱신할 계층, Retain 선택 방법을 각각 바꾼 결과 |
| STEP 4 · 미세조정 | [학습률과 스텝 수 조합](step4/B_STEP4_C_학습률_스텝수_조합비교.xlsx) | 기본 설정, 각 단일 변경과 두 항목 동시 변경 |
| STEP 5 · 방법 | [M4 비교 결과](step5/STEP5_01_M4_비교결과.xlsx) | 방향 A 후보 선정, M0~M4 비교, 구성 요소를 제거한 실험, Aegis 2.0 |
| STEP 5 · 평가 | [Holdout 실험 결과](step5/STEP5_02_Holdout_실험결과.xlsx) | 최초 이미지·텍스트 평가와 추가 이미지 평가. 동일한 추가 표본으로 비교한 M4 v1·v2 |

## 설정을 고른 과정

**B1~B3는 모델과 미세조정의 실험 설정, M0~M4는 삭제 요청을 처리하는 방법이다.** 이미지 조건은 CIFAR-10·SVHN × 시드 21·42 × 요청 S1·S2의 8가지다. 각각을 삭제 대상이 앞에서 등장하는 Early와 뒤에서 등장하는 Late로 나눠 총 16개 이력을 비교했다.

1. **STEP 4 B2**는 단일 변경 5개와 초기 조합 2개를 비교해 [채널 확대 64/128 + Base 가중치 감쇠 0.0001](step4/pairs/validation_selection.json)을 골랐다. 대표 조건 CIFAR-10·21·S1의 Base Validation 정확도는 60.90%였다. [감쇠 고정 추가 비교](step4/decay/validation_selection.json)는 별도로 기록했다.
2. **STEP 4 B3**의 [Validation 선정값](step4/ft_pair/validation_selection.json)은 학습률 0.0001, 100스텝이다. 학습률 0.0002와 100스텝을 동시에 적용한 후보도 따로 평가했다. 선정은 모든 지표에서 우세하다는 뜻을 갖지 않는다.
3. **STEP 5 M4 v1**은 같은 B2에서 삭제 대상의 마지막 등장 시점에 따라 학습률을 바꾸고 50스텝을 고정했다. [최초 설계에서 정한 6가지](../step5/design.json)와 [선정 기록](step5/v1/validation_selection.json)을 남겼다. 기본 M2는 0.0001·50스텝, STEP 4 B3는 100스텝 보조 비교다.
4. **STEP 5 M4 v2**는 최초 평가 후 [후속 설계](../step5/supplement_v1/design.json)에 따라 스텝 수와 검증 손실 확인 규칙까지 비교했다. 시드 21의 Validation에서 [규칙 192개](step5/selection/ranked_rules.csv) 중 두 데이터셋 모두 v1 이상의 평균 정확도를 얻은 56개를 추리고, 그중 평균 Validation Gap이 가장 작은 [M4_20on_100off](step5/selection/selection.json)를 골랐다. 후보 탐색은 실제 학습 경로 24개를 재사용했고, 선정 규칙은 다시 실행했다. 시드 42에서는 순위를 바꾸지 않았다.

| 삭제 대상의 마지막 등장 시점 | 미세조정 학습률 | 실행 스텝 | 최종 가중치 |
|---|---:|---:|---|
| 추가 학습 200스텝 중 1~100, 이 실험의 Early | 0.000025 | 20 | 10·20스텝 중 검증 손실이 작은 시점. 8개 중 3개에서 10스텝으로 복원 |
| 101~200, 이 실험의 Late | 0.0003 | 100 | 100스텝 |

Early에서는 8개 모두 20스텝까지 실행했다. 복원한 시점과 계산을 멈춘 시점은 구별한다. [개별 실행 기록](step5/followup/method_config.json)에 두 값이 있다.

## 이미지 결과를 읽는 기준

Forget Gap은 삭제 대상에 대해 모델이 예측한 클래스별 확률과, 해당 대상을 학습에서 제외한 기준 모델(Reference)의 예측 확률 사이의 평균 거리다. 아래는 각 이력의 CNN 결과에 같은 비중을 준 평균이다. 갱신 횟수는 삭제 처리 시점의 값이며 Base 학습과 평가 비용을 포함하지 않는다.

| 방법 | 평균 Forget Gap ↓ | Early / Late 갱신 횟수 |
|---|---:|---:|
| M2 기본 미세조정 | 0.19150 | 50 / 50 |
| M3 체크포인트 복원 후 재학습 | 0.00000 | 200 / 40 |
| M4 v1 | 0.11559 | 50 / 50 |
| M4 v2 | 0.09002 | 20 / 100 |

M4 v2는 v1보다 평균 Gap을 약 22.1% 낮췄지만 16개 중 5개에서는 Gap이 커졌다. 평균 갱신 횟수는 50회에서 60회로 늘었다. M3는 이번 학습 이력에서 기준 모델의 예측을 재현했다. Late에서는 M3가 M4 v2보다 갱신 횟수도 적었다. 한 모델에 소량의 삭제 요청을 누적하는 방식은 이 실험에서 검증하지 않았다.

- [조건별 결과](step5/followup/conditions.json)에서 CNN 단독, 메모리 단독, 결합 결과를 구분한다. 정확도, 손실, MIA 및 비용을 함께 살펴본다. [요소별 비교](step5/followup/ablation_results.csv)에는 학습률 공통화, 복원 제외, 두 이력의 갱신 횟수를 맞춘 조건이 있다.
- [최초 Holdout](step5/first_holdout/verification.json)은 이미지 M4 v1과 텍스트 M2를 평가했다. 텍스트 설정은 [Aegis 2.0 실험 설정](../step5/final_eval/config.json)에 있다.
- [추가 이미지 Holdout](step5/followup/dataset_manifest.json)은 기존 Public Test·Holdout과 겹치지 않는 500장씩을 데이터셋별로 확보했다. 같은 표본에서 CNN 정확도는 v1 → v2 순으로 CIFAR-10 62.975% → 63.775%, SVHN 78.275% → 78.175%였다. 두 차례 Holdout의 표본은 서로 다르다. Aegis는 추가 평가에서 다시 실행하지 않았다.
- 설정은 Validation으로 선택했다. 후속 실험에서 Public Test는 재사용했다. Holdout은 학생이 정답을 분리해 로컬에서 채점한 결과이며 담당 A의 확인과 팀 공식 승인은 별도다. 추가 채점의 첫 시도에서 비용 필드 누락으로 중단한 경위와 재시도는 [채점 기록](step5/followup/scoring_attempts.jsonl)에 있다. 웹 연동·재현 제출은 이 자료의 범위 밖이다.

## 공유 파일 검증

저장소 최상위 폴더에서 Python 3으로 아래 명령을 실행한다. GPU나 비공개 입력이 필요하지 않다.

    python B_reports/check.py

[파일 목록](manifest.json)의 SHA-256과 엑셀 6개의 압축 구조, 선정 기록, 16개 이력의 누락 여부 및 일부 평균을 검사한다. 원본에서 위치를 바꿔 복사한 파일은 목록의 `source_path`를 보면 된다. 기록에 남은 실험 ID와 경로 중 일부는 별도 보관 자료를 가리킨다. [후속 설계 요약](step5/followup/plan_summary.json)은 개인 PC 경로를 제외한 발췌본이며 원본의 해시를 담았다.

## 실험을 다시 실행할 때

위 검사는 저장된 결과를 확인한다. **전체 학습을 재현하려면 Git 밖의 입력과 이전 실행 기록이 필요하다.** 기존 결과를 보존하고 재현용 작업 폴더를 따로 만든다.

- 원래 환경은 Python 3.12.16, PyTorch 2.8.0+cu128, CUDA 12.8, RTX 5070 Ti다. [의존성](../step4_b_comparison/source/requirements-B.txt)과 [실행 환경](step5/followup/environment.json)을 참고한다.
- 원본 데이터 `raw/`, STEP 2의 `B_Step2/artifacts/`, STEP 4의 전체 작업 인덱스·예측·가중치가 필요하다. 명세 해시 확인에는 `output/reference/Project 6.pdf`와 `output/reference/팀_공통_개발_규격_v1.1.pdf`를 사용한다. 다른 PC로 옮길 때 경로가 달라지면 인덱스를 새 실행에서 생성해야 한다.
- [별도 보관 목록](external_artifacts.csv)에 주요 모델·예측·기존 STEP 4 묶음 등의 상대 경로, 크기, SHA-256을 기록했다. 실험의 모든 중간 파일을 열거한 목록은 아니다. 원본과 체크포인트는 팀이 승인한 비공개 저장소에서 관리하며, Holdout 정답은 데이터 담당자가 별도로 관리한다.
- 실행 순서는 아래 표를 따른다. 각 코드는 작업 폴더의 원래 위치에 결과를 쓴다. `B_reports/`는 공유용 사본이다. 초기 선택 이후의 코드는 앞 단계에서 생성한 기록의 해시를 대조한다.

| 실험 | 폴더와 실행 순서 |
|---|---|
| STEP 4 B | [실행 안내](../step4_b_comparison/README.md)에서 단일 변경과 두 항목 조합을 확인한다. 이후 `run_decay_pairs.py` → `complete_decay_pairs.py` → `collect_decay_pairs.py`를 사용했다. 기존 검증기가 중단 규칙을 인식하지 못한 경우 [검증 변경 기록](step4/decay/verification_revision.json)에 따라 재검증했다. |
| STEP 4 C | `step4_c_comparison/`의 `run.py` → `report.py` → `combination/run_pair.py` → `combination/compare.py` |
| STEP 5 최초 이미지 | [재현 스크립트](../step5/scripts/reproduce.py)가 M4 v1 선정·비교·검증을 수행한다. |
| 최초 Holdout·텍스트 | `step5/final_eval/`의 `prepare.py` → `train_text.py` → `freeze.py` → `predict.py` → `score.py` → `audit.py` |
| M4 추가 후보 | `step5/supplement_v1/`의 `compare.py select` → `compare.py confirm` → `equal_budget.py` → `verify.py` |
| M4 v2 결과 | `step5/followup_v2/`의 [학습 및 비교 코드](../step5/followup_v2/train.py) → `data.py` → `predict.py` → `score.py` |

Holdout 입력 준비와 채점은 데이터 담당자가 관리한다. 모델과 설정을 고정하고 정답을 가린 상태에서 예측을 저장한 후 별도 채점한다. 결과 엑셀 열람에는 별도 개발 도구가 필요하지 않다. 엑셀 작성용 `.mjs` 스크립트를 다시 쓰려면 각 단계의 원래 출력 경로와 전용 Node 모듈 `@oai/artifact-tool`이 필요하다.
