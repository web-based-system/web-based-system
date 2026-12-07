# 팀 main 대비 STEP 3 변경 기록

이 기록은 팀 저장소 main의 모델·학습 이력 코드를 참고하여 B의 STEP 3 파일 기반 실행을 준비한 내역이다. 실험 설정 변경이나 정식 실행 완료를 의미하지 않는다.

기준 저장소는 `https://github.com/web-based-system/web-based-system`이며, 확인한 main commit은 `d9da9375fe74eb03b9352dd030f53bee6f80a8a9`다. 참고 원본 `backend/cnn.py`, `backend/history.py`, `backend/memory_bank.py`는 `vendor/team_main/backend/`에 보존한다. A의 준비 자료·로더 출처는 별도 `A_SOURCE_MANIFEST.json`에 기록한다.

## 유지한 조건

- 팀 main의 NumPy 기반 B_core·B_fill·E·retain 배치 선택 절차와 순서를 유지한다.
- 기본 CNN 구조, Cross-Entropy, 추가 학습 200 Step·batch 50·Adam lr 0.0003을 유지한다.
- Episode 각 4회, Early/Late 및 대응 Reference 순서, 중간 저장 Step 0·40·100·160·200을 유지한다.
- M1, M2 50 Step·lr 0.0001, M3 Early 200 Step·Late 40 Step의 실행 조건을 유지한다.
- 같은 삭제 요청·평가 집합·Base 가중치와 대응 Reference를 사용한다.

## 연결·기록·검증 보강

| 항목 | 변경 내용과 이유 |
| --- | --- |
| 입력 데이터 | 실제 A의 준비 파일과 ImageBatchLoader를 사용한다. canonical ID 매핑과 이미 정규화된 float32 NCHW 텐서를 유지해 ID 추측·중복 정규화를 방지한다. |
| Base 재사용 | STEP 2의 실제 전체 체크포인트와 JSON Memory Bank를 읽는다. 새 분할·Episode를 임의 생성하거나 Base를 재학습하지 않는다. |
| 함수 경계 | B의 실행을 Flask·DB와 분리한 파일 기반 인터페이스로 제공한다. 웹 자원 ID·작업 큐·화면은 C·D가 연결한다. |
| 체크포인트 | v1.1에 따라 Python·NumPy·PyTorch CPU/CUDA 난수, Optimizer, 실제 Step·일정과 모델·설정의 대응을 기록한다. |
| 노출 로그 | 계획된 일정과 구분하여 실제 수행한 학습 배치의 ID·순서를 기록하고 대조한다. |
| 평가 집합 | retain 9,500장 전체와 forget·Validation·Public Test의 고정 ID 집합을 사용한다. Holdout 정답은 전달하지 않는다. |
| 복원 검증 | 팀 main의 단일 rollback_tolerance 값 대신 v1.1의 확률 비교 atol=1e-6·rtol=1e-5를 적용한다. 실패 시 원인을 조사하며 오차를 묵시적으로 완화하지 않는다. |
| M2 Reference | 같은 FT를 적용한 대응 Reference 모델·확률·지표를 보존한다. paired_finetuned와 paired_original 결과를 별도로 기록한다. |
| 예측 저장 | 반올림하지 않은 모델·k-NN·결합 확률과 샘플·모델·체크포인트·메모리 ID를 Parquet로 보존한다. |
| 평가 자료 | 정책을 구분한 장형 지표, MIA 표본 ID·점수·ROC-AUC, 시간·업데이트·체크포인트 용량을 파일로 남긴다. |
| 재현 진입점 | scripts/reproduce.py와 Colab 노트북에서 사전 입력 검증·한 조건 실행·전체 조건 실행을 구분한다. 누락된 연구 입력은 오류로 알린다. |
| 전체 상태 | 실제 8개 조건의 검증을 집계하며, 한 조건 통과를 전체 완료로 표시하지 않는다. 로컬 mock 검증과 정식 research 결과를 구분한다. |

코드 경계와 저장·검증을 보강하며, 학습률·Step 수·배치 수·Episode 사용 횟수 등 연구 조건은 바꾸지 않는다. 이후 새 설정을 비교할 경우 별도 실험 ID와 설정 변경 기록을 추가한다.

## 실행 및 검증 상태

이 소스 준비 시점의 전체 정식 연구 상태는 `NOT_RUN`이다. Colab에서 실제 데이터와 체크포인트로 실행한 뒤 생성된 보고서에 근거해 조건별·전체 상태를 갱신한다. 로컬 CPU의 축소 mock 검증은 인터페이스·알고리즘 오류를 확인하기 위한 자료이며 정식 CIFAR-10/SVHN 결과를 대신하지 않는다.

B의 모델·학습·복원·파일 검증과 C·D의 웹 통합 S3-13은 별도 범위로 기록한다. 이 패키지를 작성하면서 GitHub 업로드, 팀 공유, 웹 시스템 수정은 수행하지 않는다.
