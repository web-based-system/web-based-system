# 모델 · Unlearning 방법 설명

## 1. CNN (명세서 6.1) — `backend/cnn.py`

`Conv(3→32,3,p1)-ReLU-MaxPool → Conv(32→64,3,p1)-ReLU-MaxPool → Flatten(4096) → Linear(4096→128)-ReLU → Linear(128→10)`.
128차원 특징이 Memory Bank 에 쓰입니다. 전처리: ToTensor + 채널별 평균·표준편차 0.5 정규화. 손실: Cross-Entropy.

| 모델 | 내용 | 코드 |
|---|---|---|
| B0 | 공개 구현(PyTorch 튜토리얼 CNN + Starting Kit Retain FT)을 프로젝트 분할에 맞춘 기준선. 결과는 `public_baseline` 에 분리 저장 | `step4_api.py`, [OPEN_SOURCE.md](OPEN_SOURCE.md) |
| B1 | 학생이 직접 처음부터 학습한 기본 CNN (위 구조) | `cnn.py` |
| B2 | 학생이 개선한 CNN (채널 확대 64→128 등, Validation 으로 선택) | `improve.py` |
| B3 | 같은 학생 CNN + 개선한 Fine-tuning (Step 수·lr·계층 범위·Retain 선택·조기 종료) | `improve.py`, `/unlearning-improve` |

## 2. Memory Bank (명세서 6.2·6.3) — `backend/memory_bank.py`

Base Checkpoint 특징으로 Base 1,000장(클래스당 100) + Episode 500장 = 1,500개 항목(이미지 ID, 클래스, 128차원 특징,
base/episode). Cosine Distance k-NN(k=5), 질의가 Bank 안에 있으면 자기 자신 제외. 특징은 이후 학습에서 바뀌지 않습니다.
결합 예측 `P = 0.8·P_CNN + 0.2·P_kNN`. CNN / k-NN / 결합 확률을 모두 저장합니다.

## 3. Unlearning 방법 (명세서 9장) — `backend/history.py`, `backend/m4.py`

| 방법 | 내용 | 비교 대상 |
|---|---|---|
| M0 Original | Early/Late Step 200 모델 + Episode 가 있는 Memory Bank | — |
| M1 Memory Deletion | Memory Bank 에서 Episode 500개 제거 (Base 1,000개 남음, CNN 그대로) | 저장 데이터만 삭제한 효과 |
| M2 Retain Fine-tuning | M1 + Base 배치로 50 Step, lr 0.0001, 새 Adam. Reference 에도 같은 FT | 기본 Fine-tuning |
| M3 Rollback + Replay | Early: Base(Step 0) 복원 후 B_fill→B_core / Late: Step 160 복원(Optimizer·난수 포함) 후 B_fill 40배치. Reference 와 확률 차 ≤ 1e-4 이면 통과 | 정확한 복원 (비용 큼) |
| **M4 History-aware Retain FT** (개선 방향 A) | 아래 | M2 · M3 |

### M4 — 학습 이력 기반 Adaptive Fine-tuning (명세서 Step 5 방향 A)

- **입력 정보**: 노출 로그에서 Episode 이미지가 마지막으로 학습된 Step (`m4.exposure_timing`). 데이터셋·정답·성능은 보지 않습니다.
- **판단 규칙**: 마지막 노출 Step ≤ 100 (전체 200 의 앞쪽 절반) → `older`, 아니면 `recent`.
- **실행 절차**: Step 200 Checkpoint 에서 새 Adam 으로 Retain(Base) 배치만 Fine-tuning. 설정은 bin 마다 다릅니다.

| 프리셋 | older (Early 처럼 오래전에 본 경우) | recent (Late 처럼 최근에 본 경우) |
|---|---|---|
| baseline (= M2) | lr 1e-4 · 50 Update | lr 1e-4 · 50 Update |
| v1 | lr 2.5e-5 · 50 Update | lr 3e-4 · 50 Update (Update 예산 M2 와 같음) |
| **v2 (최종)** | lr 2.5e-5 · 20 Update + 최적 Step 복원 (10 Update 마다 Validation CE, 2번 연속 개선 없으면 중단) | lr 3e-4 · 100 Update |

- **근거**: 오래전에 본 Episode 는 이미 B_core 160배치에 희석되어 기억이 약하므로 적게·약하게 조정해 Retain 손상을 줄이고,
  최근에 본 Episode 는 기억이 강하므로 크게 조정합니다.
- **계산 비용**: Update 수 = 설정한 steps (복원 시 조기 중단 가능) + Validation CE 평가 시간. 체크포인트 추가 저장 없음.
- **Ablation** (`backend/ablation.py`, `/ablation`): `no_history`(이력 제거: 공통 lr 1e-4, Update 수 같음),
  `swapped`(older↔recent 배정 뒤집기), `equal_steps`(Update 50 균등 = 같은 계산 예산), `no_restore`(최적 Step 복원 끔).

## 4. Aegis 2.0 응용 — `backend/aegis.py`

응답 텍스트 → TF-IDF(1~2gram, Base 로만 fit) → TruncatedSVD 128차원 → MLP(128→64→2). Memory Bank = Base 320 + Episode 160
(SVD 특징), k=5, 결합 0.8/0.2. 배치 16 으로 이미지 실험과 같은 Early/Late/Reference 200 Step 일정, M0~M4 (M4 는 v2 규칙).
Train 3,200(Base 3,040 · Episode 160) · Validation 400 · Test 400 (분할 안 중복·분할 간 같은 대화 혼입 제거).
