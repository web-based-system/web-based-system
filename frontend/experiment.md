# 학습 이력과 Unlearning 결과 비교 화면 설명

`/experiments` 화면(`frontend/templates/experiments.html`)에 있는 각 창이 무엇을 하는지, 어떻게 읽으면 되는지 정리한 문서입니다.
Project 6 명세서 11장 Step 3 의 "학습 타임라인 및 결과 비교 화면"과 14장 V2(학습 이력), V3(Unlearning 결과 비교)에 해당합니다.

화면은 위에서 아래로 다섯 구역입니다 (2 구역 "실험 전 미리 보기"는 예전 Step 2 화면에서 옮겨 온 것으로, [README.md](README.md) 참고).

| 구역 | 하는 일 | 부르는 API |
| --- | --- | --- |
| 1. 실험 실행 / 불러오기 | 실험을 실행하거나 이미 끝난 실험을 불러옵니다 | `POST /api/experiments/`, `GET /api/experiments/{id}`, `GET /api/jobs/{id}` |
| 2. 실험 전 미리 보기 | 실험 전에 삭제 대상 이미지와 Base 모델의 CNN · k-NN · 결합 예측을 봅니다 | `GET /api/deletion-requests/{id}`, `GET /api/predictions/{sample_id}` |
| 3. 학습 이력 (Early / Late) | Episode 를 언제 학습했는지에 따라 모델이 어떻게 변하는지 봅니다 | `GET /api/experiments/{id}/history` |
| 4. Unlearning 결과 비교 | M0~M3 방법의 결과를 지표별로 비교합니다 | `GET /api/experiments/{id}/metrics` |
| 5. 개별 이미지 예측 변화 | 이미지 한 장 단위로 예측이 어떻게 바뀌었는지 봅니다 | `GET /api/experiments/{id}/samples`, `GET /api/samples/{id}/image` |

> 아래 그림은 mock 모드로 실행한 예시입니다. 숫자 자체는 정식 결과가 아니고, 읽는 방법을 보여 주기 위한 것입니다.

---

## 먼저 알아 둘 용어

| 용어 | 뜻 |
| --- | --- |
| Base | 남겨 둘 학습 데이터 (9,500장) |
| Episode | 삭제 요청 대상 데이터 (500장) |
| Forget / Retain / Public Test | 평가 집합. Forget = Episode, Retain = Base, Public Test = 학습에 쓰지 않은 공개 테스트 이미지 |
| Early | 추가 학습 200 Step 중 **처음** 40 Step 에서 Episode 를 학습한 모델 (E → B_core) |
| Late | 추가 학습 200 Step 중 **마지막** 40 Step 에서 Episode 를 학습한 모델 (B_core → E) |
| R_early / R_late | Episode 를 한 번도 보지 않은 비교 기준(Reference) 모델. Episode 자리에 Base 데이터(B_fill)를 넣어 학습합니다 |
| E / B_core / B_fill | 배치 묶음. E = Episode 40배치, B_core = Base 160배치, B_fill = Base 40배치 |
| M0 | Original. 아무것도 지우지 않은 상태 |
| M1 | Memory Deletion. Memory Bank 에서 Episode 항목만 지움 (CNN 은 그대로) |
| M2 | Retain Fine-tuning. M1 뒤에 Base 데이터로 CNN 을 50 Step 더 학습 |
| M3 | Rollback + Replay. Episode 를 보기 전 체크포인트로 되돌린 뒤 Base 데이터로 다시 학습 |
| Prediction Gap | 이 모델과 Reference 모델의 클래스 확률 차이. `0.5 × Σ|P_model − P_reference|`. **0 에 가까울수록 Episode 를 한 번도 안 본 모델과 비슷하다**는 뜻 |
| MIA AUC | Loss 로 "이 이미지가 학습에 쓰였는가"를 맞히는 공격의 성공률. **0.5 에 가까울수록 Episode 를 구별하지 못한다**(잘 잊었다)는 뜻 |
| 예측 기준 | 결합 예측(CNN 0.8 + Memory Bank 0.2) 또는 CNN 만. 3, 4 구역에 있고 둘 중 하나를 바꾸면 같이 바뀝니다 |

---

## 1. 실험 실행 / 불러오기

![실험 실행 / 불러오기](images/experiments/1_run.png)

새 실험을 실행하거나, 예전에 실행한 실험을 ID 로 불러오는 곳입니다.

**입력 칸**

| 칸 | 설명 |
| --- | --- |
| 분할 ID | Step 1 화면(`/`)에서 만든 분할 ID (`split_...`) |
| 삭제 요청 ID | Step 1 화면에서 만든 삭제 요청 ID (예: `cifar10_seed21_S1`) |
| Base 모델 ID (선택) | 학습이 끝난 M0 모델 ID 를 넣으면 그 체크포인트를 Base 로 씁니다. 비우면 Base 부터 새로 학습합니다 |
| 시드 | 21 또는 42 (명세서 7장) |
| 실행 모드 | `mock` 은 빠른 확인용(짧게 학습), `research` 는 정식 결과용. mock 결과는 정식 결과에 섞지 않습니다 |

**버튼**

- **실험 실행**: 실험을 요청하고, 끝날 때까지 진행 막대와 작업 상태(`queued` → `running` → `succeeded`)를 보여 줍니다. 끝나면 아래 3~5 구역이 나타납니다.
- **ID로 불러오기**: 실험 ID 를 넣고 누르면 저장된 결과를 다시 봅니다. 최근에 쓴 실험 ID 는 입력 칸에서 고를 수 있습니다. 주소에 `/experiments?id=exp_...` 를 붙여 열어도 바로 불러옵니다.

**요약 카드**: 실험 ID, 상태, 분할, 삭제 요청, Base 모델, 시드, 실행 모드를 보여 줍니다. 상태가 `succeeded` 여야 아래 결과가 나옵니다.

한 실험 안에서 같은 Base Checkpoint 로부터 Early · Late · R_early · R_late 4개를 학습하고, Early 와 Late 각각에 M1 · M2 · M3 를 적용합니다. 그래서 모든 결과가 같은 데이터 · 같은 설정에서 비교됩니다.

---

## 2. 실험 전 미리 보기 (이미지 고르기 · 예측 결과)

예전 Step 2 화면(`/predictions`)에서 옮겨 온 구역입니다. 1 구역의 삭제 요청 ID 로 **이미지 불러오기**를 누르면 삭제 대상(Episode) 이미지가 나오고, 이미지를 누르면 Base(M0) 모델의 CNN / Memory Bank k-NN(k=5) / 결합(0.8·CNN + 0.2·k-NN) 예측 확률이 막대로 나옵니다 (★ = 정답 클래스). 예측에 쓰는 모델은 1 구역의 Base 모델 ID, 없으면 불러온 실험의 Base 모델입니다. 둘 다 없으면 이미지만 보입니다.

---

## 3. 학습 이력 (Early / Late)

![학습 이력](images/experiments/2_history.png)

명세서 14장 V2 에 해당합니다. Episode 를 **언제** 학습했는지에 따라 모델이 Episode 를 얼마나 기억하는지 봅니다.

**위쪽 선택**

- **비교할 학습**: Early, Late, R_early, R_late 중 그래프와 표에 보일 것을 고릅니다.
- **지표**: 아래 선 그래프에 그릴 값. 학습 Loss, Forget / Retain / Public Test Accuracy, Prediction Gap (Forget / Retain / Public Test).
- **예측 기준**: 결합 예측 또는 CNN 만.

### 학습 타임라인 · 구간별 배치 구성 (Training Timeline)

학습마다 한 줄씩, 200 Step 동안 어떤 배치를 썼는지 색으로 보여 줍니다.

- 빨강 **E** = Episode, 파랑 **B_core** = Base, 노랑 **B_fill** = Reference 용 Base.
- Early 는 처음 40 Step 이 E, Late 는 마지막 40 Step(160~200)이 E 입니다.
- R_early / R_late 는 E 자리에 B_fill 이 들어가 있어서 Episode 를 한 번도 보지 않습니다.
- ▼ 표시는 체크포인트를 저장한 Step(0, 40, 100, 160, 200)입니다.
- 검은 세로선은 지금 고른 Step 입니다.

이 그림으로 "Early 와 Late 가 Episode 를 같은 횟수만큼, 다른 시점에 학습했다"는 실험 조건을 확인할 수 있습니다.

### Step 별 지표 (Line Chart)

고른 지표를 Step 에 따라 선으로 그립니다. 실선은 Early(주황) / Late(파랑), 점선은 Reference 입니다. 세로 점선은 체크포인트 위치입니다.

**읽는 법 (예: Prediction Gap (Forget))**

- Early 선은 Episode 를 학습한 Step 40 에서 Gap 이 가장 크고, 그 뒤 Base 만 학습하면서 점점 내려갑니다. 학습한 지 오래될수록 Episode 의 영향이 옅어진다는 뜻입니다.
- Late 선은 Step 160 까지 평평하다가 Episode 를 학습하는 마지막 40 Step 에서 크게 올라갑니다.
- 그래서 **최종(Step 200) Gap 은 Late 가 Early 보다 큽니다.** 위 그림에서는 Early 0.063, Late 0.104 입니다. 최근에 학습한 데이터일수록 모델이 더 강하게 기억하고, 지우기도 더 어렵다는 뜻입니다.
- Reference 는 Gap 의 기준이라 Gap 선이 없습니다. Loss · Accuracy 를 고르면 Reference 선도 같이 보입니다.

### Step 선택과 체크포인트 조회

- 슬라이더를 움직이거나, 선 그래프를 누르거나, **체크포인트** 버튼(0 / 40 / 100 / 160 / 200)을 누르면 그 Step 을 고릅니다.
- 아래 표에 고른 Step 에서 각 학습의 값이 나옵니다.

| 열 | 설명 |
| --- | --- |
| 학습 | Early / Late / R_early / R_late |
| Step | 고른 Step (기록된 가장 가까운 Step) |
| 이 구간 배치 | 그 Step 에서 학습하던 배치 묶음 (E / B_core / B_fill) |
| Loss | 학습 Loss |
| Forget / Retain / Test Acc | 각 평가 집합의 정확도 |
| Gap F / R / T | Reference 와의 Prediction Gap (Forget / Retain / Public Test). Reference 자신은 `–` |
| 체크포인트 | 그 Step 에 체크포인트가 저장됐으면 "저장됨"과 파일 크기 |

---

## 4. Unlearning 결과 비교

![Unlearning 결과 비교](images/experiments/3_compare.png)

명세서 14장 V3 에 해당합니다. 방법(M0~M3)과 학습 시점(Early / Late)별로 지운 결과를 비교합니다.

**위쪽 선택**

| 선택 | 설명 |
| --- | --- |
| 학습 시점 | Early, Late 중 보일 것 |
| 방법 | M0, M1, M2, M3 중 보일 것 |
| Gap · MIA 기준 집합 | 산점도의 Gap 을 Forget / Retain / Public Test 중 어느 집합으로 볼지 |
| 비용 축 | 산점도 가로축. 실행 시간(초), Gradient Update 수, Checkpoint 용량 |
| 예측 기준 | 결합 예측 또는 CNN 만 |

막대, 점, 곡선, 표의 줄 중 하나를 누르면 그 결과(예: Early · M2)가 선택되어 모든 그림에서 강조되고, 아래 "클래스별 정확도"와 5 구역 표가 그 결과로 바뀝니다. 다시 누르면 선택이 풀립니다.

### Accuracy (Grouped Bar Chart)

결과마다 막대 3개: 빨강 Forget, 하늘색 Retain, 회색 Public Test 정확도.

**읽는 법**

- 잘 지운 모델은 **Forget 정확도가 Retain · Public Test 수준으로 내려오고**, Retain · Public Test 정확도는 **떨어지지 않아야** 합니다.
- Forget 막대만 유독 높으면 Episode 를 아직 기억하고 있는 것입니다. 보통 Late · M0 가 가장 높습니다.

### 계산 비용 vs Prediction Gap (Scatter Plot)

점 하나가 결과 하나입니다. 가로축 = 비용, 세로축 = Reference 와의 Prediction Gap. 색은 방법, 모양은 학습 시점(● Early, ◆ Late), 글자는 `E-M2`(Early · M2)처럼 붙습니다.

**읽는 법**

- **왼쪽 아래**일수록 좋습니다: 적은 비용으로 Reference 에 가깝게 만든 것입니다.
- M1 은 CNN 을 고치지 않아서 비용이 거의 없지만 Gap 이 M0 와 거의 같습니다. Memory Bank 만 지워서는 CNN 이 기억하는 Episode 영향이 남는다는 뜻입니다.
- M3 는 Gap 이 거의 0 입니다. Reference 와 같은 과정을 다시 밟기 때문입니다. 대신 Early 는 Base Checkpoint 부터 200 Step 을 다시 학습해야 해서 비용이 크고, Late 는 Step 160 체크포인트에서 40 Step 만 다시 하면 되어 비용이 작습니다.
- M2 는 그 사이(중간 비용, 중간 Gap)에 놓이는 경우가 많습니다.

### MIA ROC 곡선 (Loss 기반)

Loss 기반 Membership Inference Attack 의 ROC 곡선입니다. 가로축 FPR(학습에 안 쓴 이미지를 썼다고 잘못 판단한 비율), 세로축 TPR(Episode 를 맞게 찾아낸 비율). 실선은 Early, 점선은 Late, 회색 대각선은 AUC 0.5(아무렇게나 찍은 것)입니다.

**읽는 법**

- 곡선이 **대각선에 붙을수록**(AUC ≈ 0.5) 공격자가 Episode 를 구별하지 못합니다. 잘 지운 것입니다.
- 곡선이 왼쪽 위로 불룩할수록(AUC 가 1 에 가까울수록) Episode 가 학습에 쓰였다는 흔적이 남아 있습니다.
- 아래 범례에 결과별 AUC 값이 있습니다. "CNN 만"을 고르면 곡선은 결합 예측 기준 그대로이고, CNN AUC 는 표에서 봅니다.

### 모델 · 실험 조건별 지표 (Comparison Table)

모든 지표를 한 표로 봅니다. Gap 은 각 학습의 Reference(Early → R_early, Late → R_late) 기준입니다.

| 열 | 설명 | 좋은 방향 |
| --- | --- | --- |
| 학습 · 방법 | 예: Early · M2 Retain Fine-tuning. 따로 실행한 Unlearning 은 `unl_...` 표시가 붙습니다 | |
| Forget Acc | Episode 정확도 | Retain · Test 수준으로 내려옴 |
| Retain Acc | Base 정확도 | 유지 |
| Test Acc | Public Test 정확도 | 유지 |
| Gap F / R / T | Reference 와의 Prediction Gap | 0 에 가까움 |
| Gap 감소 (F) | M0 의 Forget Gap − 이 방법의 Forget Gap. 초록 + 는 M0 보다 Reference 에 가까워졌다는 뜻 | 클수록 |
| MIA AUC | 위 ROC 곡선의 넓이 | 0.5 에 가까움 |
| 시간 (초) | 이 방법에 걸린 시간 | 작을수록 |
| Grad Update | Gradient Update 수 (추가 학습 Step 수). M0 는 200, M1 은 0, M2 는 50, M3 는 Early 200 / Late 40 | 작을수록 |
| Rollback = Reference | M3 만: 되돌린 뒤 다시 학습한 결과가 Reference 와 허용 오차 안에서 같은지. "일치"면 복원 구현이 맞다는 검증입니다 | 일치 |

### 클래스별 Public Test Accuracy

표나 그림에서 결과 하나를 고르면 나타납니다. 클래스(airplane ~ truck)마다 그 방법의 정확도(색)를 같은 학습 시점의 M0(회색)와 나란히 보여 줍니다. 지우는 과정에서 특정 클래스만 크게 망가지지 않았는지 확인합니다. 특히 S2(한 클래스에서 500장 삭제) 시나리오에서는 그 클래스 막대를 눈여겨봅니다.

### 비교표 CSV 저장

지금 화면에 보이는 비교표(고른 학습 시점 · 방법 · 예측 기준)를 CSV 파일로 내려받습니다. 보고서 표나 그래프를 만들 때 씁니다.

---

## 5. 개별 이미지 예측 변화

![개별 이미지 예측 변화](images/experiments/4_samples.png)

명세서 Step 3 산출물 "개별 이미지 예측 원자료"를 보는 곳입니다. M0 와 고른 방법을 이미지 한 장 단위로 비교합니다.

**선택**

| 선택 | 설명 |
| --- | --- |
| 학습 시점 | Early / Late |
| 방법 (M0 대비) | M1 / M2 / M3. 4 구역에서 결과를 누르면 자동으로 맞춰집니다 |
| 집합 | Forget / Retain / Public Test |
| 정렬 | Gap 이 많이 줄어든 순(개선), Gap 이 늘어난 순(악화), Reference 와 가장 다른 순, sample_id 순 |

**불러오기**를 누르면 20장씩 보여 주고, 아래 **이전 / 다음** 으로 넘깁니다.

| 열 | 설명 |
| --- | --- |
| 이미지 | 원본 32×32 이미지 |
| sample_id | 데이터 ID |
| 정답 | 실제 클래스 |
| M0 예측 | 지우기 전 예측. 초록 = 정답, 빨강 = 오답 |
| 적용 후 예측 | 고른 방법을 적용한 뒤 예측 |
| Gap 전 / Gap 후 | M0 / 적용 후 각각의 Reference 와의 Prediction Gap |
| 변화 | Gap 후 − Gap 전. **초록(−)은 Reference 에 가까워진 것(개선)**, 빨강(+)은 멀어진 것(악화) |

**읽는 법**

- "Gap 이 많이 줄어든 순"은 지우기가 가장 잘 된 이미지부터 보여 줍니다. "Gap 이 늘어난 순"은 오히려 나빠진 실패 사례를 찾을 때 씁니다.
- Forget 집합에서 M0 는 정답(초록)인데 적용 후 오답(빨강)으로 바뀐 이미지는, Episode 로 외웠던 내용을 잊은 경우로 볼 수 있습니다. Reference 도 그 이미지를 틀린다면 그 결과가 맞는 것입니다.
- Retain · Public Test 집합에서 Gap 이 크게 늘어난 이미지가 많다면, 지우는 과정에서 남겨야 할 지식까지 손상된 것입니다.

---

## 함께 보면 좋은 순서

1. **3 구역**에서 Prediction Gap (Forget) 을 골라 Early 와 Late 의 최종 Gap 차이를 확인합니다 (최근에 배운 것을 더 강하게 기억하는지).
2. **4 구역** 산점도에서 방법별로 비용과 Gap 을 비교합니다 (M1 < M2 < M3 순으로 Reference 에 가까워지는지, 비용은 어떤지).
3. **4 구역** 표에서 Retain · Test 정확도가 유지됐는지, MIA AUC 가 0.5 에 가까워졌는지, M3 의 Rollback 검증이 "일치"인지 확인합니다.
4. **5 구역**에서 개선 · 악화된 이미지를 직접 보고 실패 사례를 찾습니다.
