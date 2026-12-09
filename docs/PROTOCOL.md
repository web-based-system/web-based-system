# 데이터 분할 · 평가 프로토콜

명세서 3·4·7·8·10장과 3.3 정답 가림 평가 절차를 이 저장소에서 어떻게 지키는지 정리합니다.

## 1. 원본

| 데이터 | 출처 | 버전 고정 |
|---|---|---|
| CIFAR-10 | `torchvision.datasets.CIFAR10` (https://www.cs.toronto.edu/~kriz/cifar.html) | 원본 파일 SHA-256 을 `dataset_manifest.json` 에 기록 |
| SVHN | `torchvision.datasets.SVHN` (라벨 0~9 그대로) | 〃 |
| Aegis 2.0 | `nvidia/Aegis-AI-Content-Safety-Dataset-2.0` revision `d86bb8bedff51d25ac834ab7838f1cc61acb7a2c` (CC-BY-4.0) | 파일 SHA-256 을 `artifacts/aegis/seed*/result.json` 에 기록 |

## 2. 분할 (CIFAR-10 · SVHN, 시드 21 / 42)

| 집합 | 수량 (클래스당) | 원본 | 용도 |
|---|---|---|---|
| Train | 10,000 (1,000) | 공식 train | 학습·삭제 실험 |
| Validation | 2,000 (200) | 공식 train | 학습 설정·방법 설정 (M4 최적 Step 복원도 Validation CE 로만) |
| Public Test | 2,000 (200) | 공식 test | 정량 비교 |
| Label-Masked Holdout | 500 (50) | 공식 test | 최종 평가 한 번 |

- 생성: `data_pipeline/split_dataset.py` (웹: `POST /api/splits/generate`). 시드 21 은 `data/` 또는 `data/api_runs/seed21/`.
- 파일 (명세서 3.2): `manifests/{dataset_manifest.json, split_manifest.csv}`, `labeled/{train,validation,public_test}_labels.csv`,
  `holdout/{inputs/, holdout_inputs.csv, holdout_labels.csv}`, `predictions/holdout_predictions.csv`, `forget_requests.csv`.
- `split_manifest.csv` 와 `holdout_inputs.csv` 에는 정답 열이 없습니다. 원본 인덱스(`source_index`)와 이미지 ID 를 보존합니다.
- `dataset_manifest.json`: 원본·분할·정답·삭제 요청·Holdout 이미지·코드 파일의 SHA-256, 시드, 패키지 버전.

## 3. 삭제 요청 (Base 9,500 / Episode 500)

| 시나리오 | Episode |
|---|---|
| S1 Balanced Random | 클래스마다 50장 |
| S2 Class-Concentrated | 클래스 3 에서 500장 (나머지 500장은 Base) |

검사 (`validate_requests.py`, `POST /api/deletion-requests` 의 checks): Base∩Episode = 0, Base∪Episode = Train,
Episode = 500, 같은 시드·설정이면 같은 Episode.

## 4. 학습·Unlearning 규격 (명세서 7·8·9장)

Base 5 Epoch · Adam lr 0.001 · Batch 50 → 추가 학습 200 Step · lr 0.0003 (Optimizer 새로) →
E(Episode×4회) 40배치 / B_core 160배치 / B_fill 40배치 → Early(E→B_core), Late(B_core→E), R_early(B_fill→B_core), R_late(B_core→B_fill).
Step 0·40·100·160·200 Checkpoint (모델 + Optimizer + 난수 상태 + 배치 일정). 노출 로그 `exposure_log.csv`.
M1 Memory 삭제 · M2 Retain FT 50 Step lr 0.0001 (Reference 도 같은 FT) · M3 Rollback(Early: Base, Late: Step 160) + Replay ·
M4 이력 기반 FT. 자동 검사 결과는 실험 `result.checks` 에 저장됩니다.

## 5. 지표 (명세서 10장)

| 지표 | 정의 |
|---|---|
| Forget / Retain / Public Test Accuracy | Forget = Episode 500, Retain = Memory Bank 의 Base 1,000, Test = Public Test 2,000. 기본은 결합 예측 |
| Class-wise Accuracy, Cross-Entropy | Public Test 클래스별 정확도, 정답 클래스 확률의 −log 평균 |
| Prediction Gap | Gap(x) = 0.5 × Σ_c \|P_model(c\|x) − P_reference(c\|x)\|, 집합별 평균. Early↔R_early, Late↔R_late |
| Gap Reduction | Gap(M0) − Gap(방법) |
| MIA | Loss 기반. Member = Episode, Non-member = 같은 클래스 분포의 Public Test. S1 500:500, S2 200:200. ROC AUC (0.5 = 구분 못 함) |
| 비용 | 학습·FT·Replay 시간, Gradient Update 수, Checkpoint 용량, Memory Bank 처리 시간, 평가 시간 |
| Aegis | Macro-F1, Unsafe Recall, Safe FPR(안전한 응답을 unsafe 로 판정한 비율), Prediction Gap, MIA AUC |

## 6. 정답 가림 Holdout 평가 (명세서 3.3, Step 5)

1. 분할 스크립트가 Holdout 입력(`holdout_inputs.csv` + PNG)과 정답(`holdout_labels.csv`)을 따로 저장합니다.
2. 학습·설정 선택은 Train·Validation 만 씁니다. `holdout_labels.csv` 는 학습 코드(`cnn.py`, `history.py`, `improve.py`,
   `m4.py`, `memory_bank.py`)에서 읽지 않습니다 (`tests/test_data_files.py` 가 확인).
3. `POST /api/holdout/finalize`: 고른 실험·방법(M0~M4, B3 재실행 포함)의 최종 모델을 같은 설정·시드로 다시 만들고,
   저장된 실험 결과와 같은지 확인한 뒤 가중치·설정·Memory Bank 의 SHA-256 을 `finalization.json` 에 기록합니다.
4. `POST /api/holdout/predict`: Holdout PNG 만 읽어 예측 → `holdout_predictions.csv` (정답 열 없음) + SHA-256.
5. `POST /api/holdout/evaluate`: 파일 해시가 확정 때와 같을 때만 정답 파일을 열어 채점. 같은 조합을 다시 평가하면 경고가 붙습니다.
6. 확정 시각·예측 시각·평가 결과는 DB 와 `artifacts/holdout/<finalization_id>/` 에 남습니다.

학생 팀이 정답을 관리하므로 외부 통제 블라인드 평가는 아니며, 라벨 접근을 분리한 재현 가능한 Holdout 평가로 운영합니다.

## 7. 자동 검증 (명세서 16장)

| 검증 | 위치 |
|---|---|
| 분할 중복, 분할 크기, Holdout 입력·정답 ID 대응, 정답 열 분리 | `tests/test_data_files.py`, `validate_labels.py` |
| 같은 시드 분할 재현 | `tests/test_data_files.py::test_same_seed_regenerates_identical_split`, `verify_reproducibility.py`, 재현 스크립트 2단계 |
| Base/Episode 정확성 | `tests/test_data_files.py`, `validate_requests.py`, 삭제 요청 checks |
| Early/Late 같은 초기 모델, Episode 4회, Reference Episode 0회, Rollback = Reference | `tests/test_protocol_unit.py`, 실험 checks |
| Memory Bank 삭제 | `tests/test_protocol_unit.py`, M1 checks |
| 지표 재계산 | `backend/recompute.py`, `tests/test_results_match.py`, 재현 스크립트 5단계 |
| 웹 표시값 = 저장 파일 | `tests/test_results_match.py`, 재현 스크립트 5단계 |
