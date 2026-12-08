# 개별 이미지 예측 화면 설명

`/predictions` 화면(`frontend/templates/predictions.html`)에 있는 각 창이 무엇을 하는지, 어떻게 읽으면 되는지 정리한 문서입니다.
Project 6 명세서 11장 Step 2 의 완료 기준 "웹에서 이미지를 선택해 CNN·Memory Bank·결합 예측을 확인하고 삭제 전후 차이를 볼 수 있다"와 14장 V4(개별 이미지)에 해당합니다.

화면은 위에서 아래로 다섯 구역입니다.

| 구역 | 하는 일 | 부르는 API |
| --- | --- | --- |
| 1. 모델과 Memory Bank | 예측에 쓸 모델을 학습하거나 불러오고, Memory Bank 상태를 봅니다 | `POST /api/models/train`, `GET /api/models/{id}`, `GET /api/deletion-requests/{id}`, `GET /api/jobs/{id}` |
| 2. 이미지 고르기 | 예측해 볼 이미지를 고릅니다 | `GET /api/samples/{id}/image` |
| 3. 예측 결과 | 고른 이미지의 CNN · Memory Bank · 결합 예측을 봅니다 | `GET /api/predictions/{sample_id}?model_id=...` |
| 4. Memory Bank 최근접 이웃 5개 | Memory Bank 예측의 근거가 된 이미지 5장을 봅니다 | (3 과 같은 응답), `GET /api/samples/{id}/image` |
| 5. M1 Memory Deletion | Memory Bank 에서 Episode 를 지우고, 삭제 전후를 비교합니다 | `POST /api/unlearning`, `GET /api/jobs/{id}` |

> 아래 그림은 가짜 데이터(클래스별 색 + 노이즈 이미지)로 실행한 예시입니다. 숫자 자체는 정식 결과가 아니고, 읽는 방법을 보여 주기 위한 것입니다.

---

## 먼저 알아 둘 용어

| 용어 | 뜻 |
| --- | --- |
| Base | 남겨 둘 학습 데이터 (9,500장) |
| Episode | 삭제 요청 대상 데이터 (500장) |
| M0 | Original. Base 로 학습한 CNN + Episode 가 들어 있는 Memory Bank. 아무것도 지우지 않은 상태 |
| Memory Bank | 이미지마다 CNN 이 뽑은 128차원 특징 벡터를 저장해 둔 목록. Base 1,000장(클래스당 100장) + Episode 500장 = 1,500개 (명세서 6.2) |
| CNN 예측 | CNN 이 이미지만 보고 낸 클래스 확률 |
| Memory Bank 예측 (k-NN) | Memory Bank 에서 특징이 가장 가까운 5개(k = 5)를 찾고, 그 5개의 클래스 비율을 확률로 씁니다. 예: 5개 중 4개가 cat 이면 cat 80% |
| 결합 예측 | `0.8 × CNN 확률 + 0.2 × k-NN 확률` (명세서 6.3) |
| Cosine Distance | 두 특징 벡터의 방향 차이. 0 에 가까울수록 비슷한 이미지입니다 |
| M1 | Memory Deletion. Memory Bank 에서 Episode 항목만 지웁니다. CNN 은 그대로 둡니다 |

---

## 1. 모델과 Memory Bank

![모델과 Memory Bank](images/predictions/1_model.png)

예측에 쓸 모델을 준비하는 곳입니다. 방법은 두 가지입니다.

**새로 학습하기**

| 칸 | 설명 |
| --- | --- |
| 삭제 요청 ID | Step 1 화면(`/`)에서 만든 삭제 요청 ID (예: `cifar10_seed21_S1`). 이 요청의 분할을 자동으로 찾아 씁니다 |
| epochs | 학습 횟수. 기본 5 (명세서 7장) |

**M0 학습 시작**을 누르면 Base 9,500장으로 CNN 을 학습하고, 끝나면 그 CNN 으로 Memory Bank 1,500개를 만듭니다. 진행 막대와 작업 상태(`queued` → `running` → `succeeded`)가 1.5초마다 갱신됩니다. 끝나면 아래 요약 카드가 나오고 2 구역 이미지가 채워집니다.

**이미 학습한 모델 불러오기**: 모델 ID(`model_...`)를 넣고 **불러오기**. 마지막에 본 모델 ID 는 브라우저에 기억돼서 다음에 화면을 열면 자동으로 불러옵니다.

**요약 카드**

| 카드 | 설명 | 정상 값 |
| --- | --- | --- |
| 모델 ID / 학습 상태 | 지금 보고 있는 모델과 상태 | `succeeded` |
| Base 항목 | Memory Bank 안의 Base 개수 | 1,000 (M1 뒤에도 1,000) |
| Episode 항목 | Memory Bank 안의 Episode 개수 | M1 전 500, M1 뒤 0 (초록) |
| 전체 | Memory Bank 전체 개수 | M1 전 1,500, M1 뒤 1,000 |
| M1 삭제 | M1 을 실행했는지 | 전 / 완료 |

삭제 요청 없이 학습한 모델은 Memory Bank 가 없어서 이 화면을 쓸 수 없습니다. 그때는 안내 문구가 나오니 삭제 요청 ID 를 넣어 다시 학습하세요.

---

## 2. 이미지 고르기

![이미지 고르기](images/predictions/2_pick.png)

예측해 볼 이미지를 고르는 곳입니다 (명세서 14장 V4 의 Image Grid, Forget/Retain 선택).

| 선택 | 설명 |
| --- | --- |
| **Episode (삭제 대상)** | 삭제 요청 500장. "잊어야 하는" 이미지입니다 (Forget). M1 뒤에도 목록은 그대로 보입니다 |
| **Base (남는 데이터)** | Memory Bank 의 Base 1,000장. "남겨야 하는" 이미지입니다 (Retain) |
| **sample_id 직접 입력** | Memory Bank 밖의 이미지(예: Public Test `cifar10_test_000012`)를 보고 싶을 때 ID 를 넣고 **예측 보기** (또는 Enter) |

- 썸네일은 40장씩 나오고 **더 보기**로 이어서 봅니다.
- 썸네일을 누르면 바로 3, 4 구역에 결과가 나옵니다. 고른 이미지는 파란 테두리가 됩니다.

---

## 3. 예측 결과 (CNN · Memory Bank k-NN · 결합)

M1 전:

![예측 결과 (M1 전)](images/predictions/3_prediction_before.png)

고른 이미지 한 장에 대한 예측 세 가지를 나란히 보여 줍니다 (명세서 6.3, 14장 V4 의 Probability Bar Chart).

**왼쪽 정보**: 확대한 이미지, sample_id, 정답 클래스, 그리고 이 이미지가 Memory Bank 안에서 어떤 항목인지(Base / Episode (삭제 대상) / Memory Bank 밖).

**카드 3개**

| 카드 | 무엇을 보나 |
| --- | --- |
| CNN 예측 | CNN 이 이미지만 보고 낸 확률 |
| Memory Bank 예측 (k-NN, k=5) | 4 구역의 이웃 5개가 어느 클래스인지 센 비율. 그래서 값이 0%, 20%, 40%, ... 100% 중 하나입니다 |
| 결합 예측 (0.8·CNN + 0.2·k-NN) | 최종 예측. 위 두 확률을 8:2 로 섞은 값 |

각 카드 맨 위 줄은 가장 높은 확률의 클래스와 그 확률, 그리고 정답 여부(✔ 정답 / ✘ 오답)입니다. 아래 막대는 클래스 10개의 확률이고, ★ 가 붙은 줄이 정답 클래스입니다.

**읽는 법**

- 세 예측이 모두 같으면 CNN 과 Memory Bank 가 같은 판단을 한 것입니다.
- k-NN 만 다르면, 특징이 비슷한 저장 이미지들이 다른 클래스라는 뜻입니다. 결합 예측에서는 k-NN 비중이 0.2 라서 CNN 이 아주 애매할 때만 결과를 바꿉니다.
- Episode 이미지를 고르면 Memory Bank 에 자기 자신은 빠져 있지만(자기 자신 검색 방지), 같은 Episode 의 다른 이미지가 이웃으로 잡힐 수 있습니다.

M1 뒤:

![예측 결과 (M1 뒤)](images/predictions/3_prediction_after.png)

5 구역에서 M1 을 실행하면 각 카드에 **삭제 전 / 삭제 후** 두 줄이 나오고, 막대도 두 개(회색 = 삭제 전, 파랑 = 삭제 후)가 됩니다 (명세서 14장 V4 의 Prediction Difference).

- 막대 오른쪽 첫 숫자는 **삭제 후** 확률, 두 번째 숫자는 **변화(%p)** 입니다. 초록 + 는 올라간 것, 빨강 − 는 내려간 것입니다.
- **CNN 카드는 변화가 항상 +0.0** 이어야 합니다. M1 은 CNN 을 건드리지 않기 때문입니다.
- 변화는 k-NN 카드에서 생기고, 결합 카드에는 그 변화의 0.2 배만큼 반영됩니다.
- Episode 이미지인데 삭제 후 k-NN 확률이 크게 바뀌었다면, 그 이미지의 판단이 지워진 Episode 이웃에 기대고 있었다는 뜻입니다.

M1 전에는 카드 아래에 "M1을 실행하면 삭제 후 결과가 함께 나옵니다" 안내가 나옵니다.

---

## 4. Memory Bank 최근접 이웃 5개

![Memory Bank 최근접 이웃 5개](images/predictions/4_neighbors.png)

3 구역의 Memory Bank 예측이 **어떤 이미지들 때문에** 나왔는지 보여 줍니다 (명세서 14장 V4 의 Nearest-neighbor Gallery).

각 칸은 이웃 하나입니다.

| 표시 | 설명 |
| --- | --- |
| 번호. 클래스 | 가까운 순서(1 이 가장 가까움)와 그 이미지의 클래스 |
| 거리 | 고른 이미지와의 Cosine Distance. 작을수록 비슷합니다 |
| Base / Episode | 그 이웃이 Memory Bank 의 어느 항목인지. **빨간 테두리 = Episode** (삭제 대상) |

- M1 전에는 "현재 Memory Bank" 한 줄, M1 뒤에는 **삭제 전 / 삭제 후 (Episode 제거)** 두 줄이 나옵니다.
- 이웃 5개의 클래스를 세면 3 구역 k-NN 확률과 같습니다 (예: airplane 5개 → airplane 100%).
- 고른 이미지 자신은 Memory Bank 안에 있어도 후보에서 뺍니다 (명세서 6.2 자기 자신 검색 방지).

**읽는 법**

- 삭제 전 줄에 빨간 테두리(Episode) 이웃이 있으면, 그 이미지의 Memory Bank 예측이 지워야 할 데이터에 영향을 받고 있다는 뜻입니다.
- 삭제 후 줄에는 **Episode 가 하나도 없어야** 합니다. 빠진 자리는 그다음으로 가까운 Base 이미지가 채웁니다.
- 삭제 후 이웃의 클래스 구성이 바뀌면 3 구역의 k-NN 확률도 그만큼 바뀝니다.

---

## 5. M1 Memory Deletion (삭제 전후 비교)

![M1 Memory Deletion](images/predictions/5_m1.png)

Memory Bank 에서 Episode 500개를 지우는 곳입니다 (명세서 9장 M1). CNN 은 그대로 둡니다.

**M1 실행 (Episode 삭제)** 를 누르면 작업이 시작되고 진행 막대가 나옵니다. 끝나면 1 구역 카드가 갱신되고(Episode 0), 고른 이미지가 있으면 3, 4 구역이 자동으로 삭제 전후 비교로 바뀝니다. M1 은 모델마다 **한 번만** 실행할 수 있어서, 이미 실행한 모델이면 버튼이 꺼지고 "이 모델은 이미 M1 을 실행했습니다"가 나옵니다.

**결과 요약**

- "삭제 완료: Base 1000개, Episode 0개 남음." — 명세서 필수 프로토콜 "Memory Deletion 후 Episode 항목 0개"와 "삭제 후 Base 항목 1,000개"를 확인합니다.
- 검증 태그 (모두 `true` 여야 합니다)

| 태그 | 뜻 |
| --- | --- |
| `episode_items_after_is_0` | 삭제 후 Episode 항목이 0개 |
| `base_items_after_is_1000` | 삭제 후 Base 항목이 1,000개 |
| `base_features_unchanged` | 남은 Base 항목의 특징 벡터가 삭제 전과 같음 (특징 추출기 고정) |
| `cnn_unchanged` | CNN 체크포인트 파일이 삭제 전과 같음 (CNN 파라미터 불변) |

**정확도 표**: Episode 500장과 Public Test 전체에 대해 예측 세 가지의 정확도를 삭제 전 / 삭제 후 / 변화로 보여 줍니다.

| 행 | 기대하는 모습 |
| --- | --- |
| episode · cnn | 변화 0.0%p (CNN 은 그대로) |
| episode · knn | Episode 이웃이 사라지면서 내려갈 수 있음. 많이 내려갈수록 Memory Bank 가 Episode 를 "외우고" 있었다는 뜻 |
| episode · combined | knn 변화의 일부만 반영되어 조금만 바뀜 |
| public_test · cnn | 변화 0.0%p |
| public_test · knn / combined | 거의 그대로여야 함. 크게 떨어지면 Episode 를 지운 탓에 일반 성능까지 손상된 것 |

표 아래의 **예측 원자료** 경로(`artifacts/unlearning/unl_.../predictions.npz`)에는 이미지별 삭제 전후 확률이 저장되어 있습니다 (명세서 Step 2 산출물 "이미지별 예측 파일").

**이 결과로 알 수 있는 것**: M1 은 CNN 을 고치지 않으므로 CNN 예측과 결합 예측의 80% 는 그대로 남습니다. 즉 Memory Bank 만 지워서는 CNN 이 학습 중에 기억한 Episode 의 영향은 지워지지 않습니다. 이 한계를 CNN 을 다시 학습하는 M2, M3 와 비교하는 것이 Step 3 화면(`/experiments`, [experiment.md](experiment.md))입니다.

---

## 함께 보면 좋은 순서

1. **1 구역**에서 모델을 학습하거나 불러와 Memory Bank 가 1,500개(Base 1,000 + Episode 500)인지 확인합니다.
2. **2 구역** Episode 탭에서 이미지를 하나 골라 **3 구역**의 세 예측과 **4 구역**의 이웃을 봅니다. 빨간 테두리(Episode) 이웃이 있는 이미지를 찾아 두면 좋습니다.
3. **5 구역**에서 M1 을 실행하고 검증 태그가 모두 `true` 인지, Episode 0개인지 확인합니다.
4. 같은 이미지에서 **3 구역** CNN 변화가 0 인지, k-NN · 결합이 어떻게 바뀌었는지, **4 구역** 삭제 후 이웃에서 Episode 가 빠졌는지 확인합니다.
5. Base 탭이나 Public Test 이미지도 골라, 남겨야 할 데이터의 예측은 거의 바뀌지 않았는지 비교합니다.
