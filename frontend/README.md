# 프론트엔드 (Flask render_template 화면)

화면은 `backend/app.py`가 `render_template(...)`으로 보여 줍니다. 따로 켤 서버나 설치, 빌드가 없습니다.
각 화면은 `templates/` 안의 HTML 파일 하나에 HTML, CSS, 자바스크립트가 모두 들어 있고, 자바스크립트가 같은 서버의 `/api`를 부릅니다.
그래프 라이브러리도 쓰지 않아서(막대는 CSS로 그림) 인터넷 없이 동작합니다.

| 주소 | 파일 | 화면 |
|---|---|---|
| `/` | `templates/index.html` | Step 1 · 데이터 및 삭제 요청 (데이터셋 → 분할 → 삭제 요청) |
| `/predictions` | `templates/predictions.html` | Step 2 · 개별 이미지 예측 (CNN / Memory Bank / 결합 예측, M1 삭제 전후 비교) |
| `/experiments` | `templates/experiments.html` | Step 3 · 학습 이력과 Unlearning 결과 비교 |

Step 1 화면 위쪽에 다른 화면으로 가는 링크가 있습니다.

## Step 2 화면 (`/predictions`)

명세서 11장 Step 2의 완료 기준 **"웹에서 이미지를 선택해 CNN·Memory Bank·결합 예측을 확인하고 삭제 전후 차이를 볼 수 있다"** 를 화면으로 만든 것입니다.
14장 V4(개별 이미지)의 Image Grid, Probability Bar Chart, Prediction Difference, Nearest-neighbor Gallery를 담았습니다.

### 사용 순서

1. **Step 1 화면(`/`)** 에서 분할과 삭제 요청을 만들고, 삭제 요청 ID(예: `cifar10_seed21_S1`)를 확인합니다.
2. **① 모델과 Memory Bank**: 삭제 요청 ID와 epochs를 넣고 "M0 학습 시작"
   → 진행 막대가 1.5초마다 올라가고, 끝나면 Base 1000 / Episode 500 / 전체 1500 카드가 나옵니다.
   이미 학습한 모델은 "모델 ID"에 넣고 "불러오기"로 다시 볼 수 있습니다.
3. **② 이미지 고르기**: "Episode (삭제 대상)" 또는 "Base (남는 데이터)" 썸네일을 누릅니다. 40장씩 "더 보기".
   Memory Bank 밖의 이미지(예: public_test)는 sample_id(예: `cifar10_test_000012`)를 직접 넣고 "예측 보기".
4. **③ 예측 결과**: 큰 이미지, 정답, Base/Episode 여부, 그리고 CNN / k-NN / 결합 예측의 클래스별 확률 막대 (★ = 정답 클래스)
5. **④ 최근접 이웃 5개**: Memory Bank에서 가장 가까운 이미지 5장 (빨간 테두리 = Episode 항목)
6. **⑤ M1 실행**: Memory Bank에서 Episode 500개를 지웁니다. 끝나면
   - 남은 항목 수와 필수 검증(`episode_items_after_is_0`, `cnn_unchanged` 등)
   - Episode / Public Test 정확도의 삭제 전후 표
   - ③에 삭제 전(회색)/후(파랑) 막대와 변화(%p), ④에 삭제 전/후 이웃 갤러리가 나란히 나옵니다.

M1은 모델마다 한 번만 실행됩니다. 이미 M1을 한 모델을 불러오면 처음부터 삭제 전후가 함께 보입니다.
마지막에 본 모델 ID는 브라우저에 기억돼서 다음에 열면 자동으로 불러옵니다.

### 코드 읽는 법 (`predictions.html`의 `<script>`)

위에서 아래로, 화면 순서와 같은 순서로 쓰여 있습니다. `api()`, `setMsg()`, `run()`, `card()`는 `index.html`과 같은 함수입니다.

| 화면 | 함수 | 부르는 API | 하는 일 |
|---|---|---|---|
| 공통 | `api(method, url, body)` | – | `fetch`로 서버 호출. 실패하면 서버의 `message`를 에러로 던짐 |
|   | `waitJob(jobId, ...)` | `GET /api/jobs/<id>` | 학습·M1이 끝날 때까지 1.5초마다 진행률 확인 |
| ① | `btn-train` 클릭 | `GET /api/deletion-requests/<id>`, `POST /api/models/train` | 삭제 요청의 분할로 M0 학습 + Memory Bank 생성 |
|   | `loadModel(id)` | `GET /api/models/<id>`, `GET /api/deletion-requests/<id>` | Memory Bank 개수, Base 목록, 삭제 대상 목록 |
| ② | `selectTab()`, `showMore()` | `GET /api/samples/<sample_id>/image` | 썸네일 그리드 (이미지 주소를 `<img>`에 넣기만 함) |
| ③④ | `predict()` | `GET /api/predictions/<sample_id>?model_id=...` | 예측 받아오기 |
|   | `drawPrediction(p)`, `probBars()` | – | 3가지 예측의 확률 막대 (삭제 후가 있으면 전/후 둘 다) |
|   | `drawNeighbors(p)` | – | 최근접 이웃 5개 갤러리 |
| ⑤ | `btn-m1` 클릭 | `POST /api/unlearning {"method": "M1"}` | M1 시작 (202 + job_id) |
|   | `drawM1Result(r)` | – | 남은 개수, 검증, 정확도 전후 표 |

`GET /api/predictions/...` 응답에서 화면이 쓰는 부분은 이것뿐입니다.

```json
{ "sample_id": "cifar10_train_000327", "label": 9, "role": "episode",
  "class_names": ["airplane", "..."],
  "before": { "cnn": {"probs": [10개], "pred": 9},
              "knn": {"probs": [10개], "pred": 9, "neighbors": [{"sample_id", "label", "role", "distance"} x5]},
              "combined": {"probs": [10개], "pred": 9} },
  "after": null }
```
`after`는 M1 전에는 `null`, M1 뒤에는 `before`와 같은 모양입니다.

### 화면을 하나 더 만들 때

1. `templates/새화면.html`을 만들고 (`predictions.html`을 복사해서 시작하면 편함)
2. `backend/app.py`의 화면 부분에 함수 하나를 추가합니다.

```python
@app.route("/새주소")
def new_page():
    return render_template("새화면.html")
```

---

## Step 3 화면 (`/experiments`)

명세서 11장 Step 3 **"학습 타임라인 및 결과 비교 화면"** 과 14장 V2(학습 이력), V3(Unlearning 결과 비교)에 해당합니다.
화면은 위에서 아래로 1~4 구역이고(5 구역은 Step 4에서 추가, 아래 참고), 각 그림을 읽는 자세한 방법과 용어(Early/Late, Prediction Gap, MIA AUC 등)는 [experiment.md](experiment.md)에 정리돼 있습니다.
여기서는 **"이걸 누르면 무엇이 나오고, 그게 무엇을 보여 주는지"** 순서로 설명합니다.

### ① 실험 실행 / 불러오기

| 누르는 것 | 나오는 것 | 무엇을 설명하나 |
|---|---|---|
| 분할 ID, 삭제 요청 ID, (선택) Base 모델 ID, 시드, 실행 모드를 넣고 **"실험 실행"** | 진행 막대와 작업 상태(`queued` → `running` → `succeeded`), 끝나면 요약 카드와 아래 2~4 구역 | 같은 Base Checkpoint에서 Early · Late · R_early · R_late 4개를 학습하고, Early/Late 각각에 M1 · M2 · M3를 적용한 **한 번의 실험**. 모든 결과가 같은 데이터·같은 설정에서 나왔다는 것을 보여 줍니다 |
| 실험 ID를 넣고 **"ID로 불러오기"** | 저장된 실험의 요약 카드와 2~4 구역 | 이미 끝난 실험을 다시 보기. 입력 칸에서 최근 실험 ID를 고를 수 있고, `/experiments?id=exp_...`로 열어도 바로 불러옵니다 |

실행 모드 `mock`은 빠른 확인용, `research`는 정식 결과용입니다. Base 모델 ID에 Step 4에서 학습한 B1/B2 모델을 넣으면 그 모델로 실험이 돌아갑니다.

### ② 학습 이력 (Early / Late) — V2

| 누르는 것 | 나오는 것 | 무엇을 설명하나 |
|---|---|---|
| **"비교할 학습"** 체크박스 (Early, Late, R_early, R_late) | 아래 타임라인 · 선 그래프 · 표에 고른 학습만 나옴 | 보고 싶은 학습만 골라서 비교 |
| (자동으로 보임) **학습 타임라인 · 구간별 배치 구성** | 학습마다 한 줄, 200 Step을 빨강 E / 파랑 B_core / 노랑 B_fill 색으로 칠한 띠, ▼ = 체크포인트 | Early는 처음 40 Step, Late는 마지막 40 Step에 Episode를 학습했고, Reference는 Episode를 한 번도 안 봤다는 **실험 조건** |
| **"지표"** 선택 (학습 Loss, Forget/Retain/Public Test Accuracy, Prediction Gap 3가지) | **Step 별 지표** 선 그래프 (실선 = Early 주황 / Late 파랑, 점선 = Reference) | Episode를 **언제** 학습했는지에 따라 기억이 어떻게 남는지. 예: Prediction Gap (Forget)에서 최종 Gap이 Late > Early면 "최근에 배운 걸 더 강하게 기억한다"는 뜻 |
| **"예측 기준"** (결합 / CNN 만) | 그래프와 표 값이 결합 예측(CNN 0.8 + Memory 0.2) 또는 CNN만 기준으로 바뀜 | Memory Bank가 결과에 얼마나 영향을 주는지 (3 구역의 같은 선택과 함께 바뀜) |
| 슬라이더를 움직이거나, 선 그래프를 누르거나, **체크포인트 버튼**(0 / 40 / 100 / 160 / 200) | 타임라인에 검은 세로선, 아래 표에 그 Step의 값 | 그 시점의 Loss, Forget/Retain/Test 정확도, Reference와의 Gap, 체크포인트 저장 여부(파일 크기) |

### ③ Unlearning 결과 비교 — V3

| 누르는 것 | 나오는 것 | 무엇을 설명하나 |
|---|---|---|
| **학습 시점**(Early/Late) · **방법**(M0~M3) 체크박스 | 아래 모든 그림·표에 고른 결과만 나옴 | 비교할 조합 고르기 |
| (자동으로 보임) **Accuracy (Forget / Retain / Public Test)** 막대 | 결과마다 빨강 Forget · 하늘색 Retain · 회색 Test 막대 | 잘 지웠으면 Forget 정확도가 Retain·Test 수준으로 내려오고, Retain·Test는 유지돼야 함 |
| **"비용 축"** 선택 (실행 시간 / Gradient Update 수 / Checkpoint 용량) | **계산 비용 vs Prediction Gap** 산점도 (색 = 방법, ● Early / ◆ Late) | **왼쪽 아래일수록 좋음**: 적은 비용으로 Reference에 가까워진 방법. 보통 M1은 비용 0이지만 Gap이 그대로, M3는 Gap ≈ 0 대신 비용 큼, M2는 그 사이 |
| **"Gap · MIA 기준 집합"** (Forget / Retain / Public Test) | 산점도의 세로축과 표의 Gap 기준이 바뀜 | 어느 집합에서 Reference와 얼마나 다른지 |
| (자동으로 보임) **MIA ROC 곡선 (Loss 기반)** | 결과별 ROC 곡선과 AUC 범례, 회색 대각선 = AUC 0.5 | 곡선이 대각선에 붙을수록(AUC ≈ 0.5) 공격자가 Episode를 못 알아봄 = 잘 지움 |
| (자동으로 보임) **비교표** | 학습·방법별 Forget/Retain/Test Acc, Gap F/R/T, Gap 감소(F), MIA AUC, 시간, Grad Update, Rollback = Reference | 모든 지표를 한눈에. Gap 감소가 초록 +면 M0보다 Reference에 가까워진 것, M3의 "일치"는 되돌리기 구현이 맞다는 검증 |
| 막대 · 점 · 곡선 · 표의 줄 중 하나를 **클릭** | 그 결과(예: Early · M2)가 모든 그림에서 강조되고 **클래스별 Public Test Accuracy** 막대가 나옴, 4 구역도 그 결과로 맞춰짐 | 그 방법이 특정 클래스만 망가뜨리지 않았는지 (같은 시점 M0 회색 막대와 비교). 다시 누르면 선택 해제 |
| **"비교표 CSV 저장"** | 지금 보이는 비교표가 CSV 파일로 내려받아짐 | 보고서 표·그래프 만들 때 사용 |

### ④ 개별 이미지 예측 변화

| 누르는 것 | 나오는 것 | 무엇을 설명하나 |
|---|---|---|
| 학습 시점 · 방법(M1/M2/M3) · 집합(Forget/Retain/Public Test) · 정렬을 고르고 **"불러오기"** | 이미지 20장씩 표: 이미지, sample_id, 정답, M0 예측, 적용 후 예측, Gap 전/후, 변화 | 이미지 한 장 단위로 지우기 전후 예측이 어떻게 바뀌었는지. 초록 = 정답 / 빨강 = 오답, 변화가 초록(−)이면 Reference에 가까워진 것(개선), 빨강(+)이면 멀어진 것(악화) |
| 정렬 **"Gap 이 많이 줄어든 순 (개선)"** / **"Gap 이 늘어난 순 (악화)"** | 가장 잘 지워진 이미지부터 / 오히려 나빠진 이미지부터 | 성공 사례와 **실패 사례** 찾기 |
| **"이전" / "다음"** | 다음 20장 | 페이지 넘기기 |

---

## Step 4 화면 (`/improve`) + `/experiments` 5 구역

명세서 Step 4(모델 개선)와 14장 V5에 해당합니다. 새 화면 `/improve`(`templates/improve.html`)와, Step 3 화면 맨 아래에 추가된 **5 구역 "여러 실험 함께 비교"** 두 곳입니다.
`/experiments` 위쪽의 **"Step 4 모델 개선 실험 →"** 링크로 들어갈 수 있습니다.

먼저 모델 구분(태그)의 뜻입니다. 화면 곳곳에서 이 색으로 표시됩니다.

| 구분 | 색 | 뜻 |
|---|---|---|
| B0 | 회색 | 공개 Baseline (팀원이 NeurIPS Starting Kit로 얻은 결과를 직접 등록) |
| B1 | 주황 | 직접 학습한 기본 CNN (명세서 7장 기본 설정) |
| B2 | 파랑 | 학습 설정(구조·Optimizer·학습률·정규화·증강·조기 종료)을 바꾼 CNN |
| B3 | 초록 | B1/B2 실험에서 Fine-tuning 설정을 바꿔 **M2를 다시 실행**한 결과 |

### 사용 순서

1. `/improve` ①에서 B1, B2 모델을 학습합니다 (같은 분할·삭제 요청으로).
2. ②에서 두 모델의 학습 곡선과 Validation 정확도를 비교합니다.
3. `/experiments` ①의 **"Base 모델 ID"** 에 B1, B2 모델 ID를 각각 넣고 실험을 실행합니다.
4. `/improve` ③에 두 실험 ID를 넣고 B0~B3를 비교합니다. ④에서 M2 설정을 바꿔 B3를 만들고, ⑤에서 B0를 등록합니다.

### `/improve` ① CNN 학습 설정과 실행

| 누르는 것 | 나오는 것 | 무엇을 설명하나 |
|---|---|---|
| **"미리 채우기"** → `B1 기본 (명세서 7장)` | 아래 칸이 spec 구조, Adam, lr 0.001, 증강 없음, 에폭 5, Batch 50으로 채워짐 | 명세서 기본 설정 = B1 |
| **"미리 채우기"** → `B2 개선 예시` | wide 구조 + BatchNorm + Dropout 0.3, AdamW, Cosine 감소, Weight decay 0.0005, Label smoothing 0.05, 자르기 + 뒤집기, 에폭 15, Batch 64, 조기 종료(Validation 정확도, 3 에폭) | 개선 설정의 한 예. 칸을 직접 바꿔도 됨 |
| 아무 설정 칸이나 바꿈 | "학습 시작" 버튼 옆에 **"기본값과 다른 설정: ..."** 문구 | 명세서 기본값에서 무엇을 바꿨는지 (아무것도 안 바꿨으면 "명세서 7장 기본 설정 (B1)") |
| **"모델 구분"** | 자동 / B1 / B2 | 자동이면 구조·Optimizer·학습률·정규화·증강·조기 종료 중 하나라도 바꿨을 때 B2. 에폭이나 Batch만 바꾸면 B1으로 남음 |
| 설정 칸 3묶음: **CNN 계층 · 채널** / **학습률 · Optimizer · Regularization** / **데이터 증강 · 학습 설정 · 학습 중단 조건** | – | 구조(spec Conv 32→64, wide 64→128, deep 32→64→128), BatchNorm, Dropout / Optimizer, 학습률, 학습률 일정, Weight decay, Label smoothing / 증강, 에폭, Batch, 조기 종료 기준(Validation 정확도 또는 Loss)과 참는 에폭 |
| **"학습 시작"** | 진행 막대, 끝나면 "`model_...` (B2) 학습 완료 · 걸린 시간 · Val Acc" (조기 종료면 몇 에폭에서 멈췄고 최고 에폭이 언제인지) | 학습 시간과 Validation 정확도. 설정은 **Validation 결과로만** 고르고 Public Test는 기록용 |

SVHN(숫자)은 좌우 뒤집기를 하면 다른 숫자처럼 보일 수 있어 "자르기"만 권합니다.

### `/improve` ② 학습한 모델 · 에폭별 학습 곡선

| 누르는 것 | 나오는 것 | 무엇을 설명하나 |
|---|---|---|
| **"이 분할의 모델 불러오기"** | 모델 표: 구분(B1/B2), 모델 ID, 설정 요약, 에폭(최고, ⏹ = 조기 종료), 학습 시간, Val Acc, Test Acc(회색), 파라미터 수, 상태 | 같은 분할에서 학습한 모델들을 나란히 비교. 파라미터 수로 모델 크기도 비교 |
| 표의 **"곡선"** 칸 체크박스 | **에폭별 학습 곡선** 선 그래프. 모델마다 색 하나, 실선 = Validation, 점선 = Train, ★ = 가장 좋았던 Validation 에폭 | 학습이 잘 됐는지, 과적합인지. Train 점선은 계속 오르는데 Validation 실선이 꺾이면 과적합. 조기 종료는 ★ 근처에서 멈춤. 점에 마우스를 올리면 에폭별 값과 시간 |
| **"곡선 지표"** (Accuracy / Loss) | 같은 그래프가 정확도 또는 Loss로 바뀜 | 두 관점에서 학습 곡선 확인 |

### `/improve` ③ B0 ~ B3 모델 비교

| 누르는 것 | 나오는 것 | 무엇을 설명하나 |
|---|---|---|
| 실험 ID를 쉼표로 여러 개 넣고 **"비교 불러오기"** | "실험 N개 · B0 N개" 문구와 아래 그림·표 (mock 실험이 섞이면 경고) | B1/B2 모델로 돌린 실험들과 등록한 B0를 한 곳에 모음. `/improve?experiment_ids=a,b`로 열어도 바로 불러옴 |
| (자동으로 보임) **Accuracy · Prediction Gap · MIA AUC** 막대 | 행마다 Forget/Retain/Test 정확도 막대 + ◆ Prediction Gap + ● MIA AUC (오른쪽 축), 아래에 B0~B3 태그 | 모델을 바꿨을 때 **정확도와 지우기 성능이 함께** 좋아졌는지 |
| (자동으로 보임) **비교표** | 구분, 실험/결과, 방법·설정, Forget/Retain/Test Acc, Gap, MIA AUC, Unlearning 시간, Grad Update, CNN 학습 시간 | **B1 행과 비교해서 좋아진 값은 초록, 나빠진 값은 빨강**. 개선·악화를 모두 보고하기 위한 표 |
| **"학습 시점"** (Early / Late) · **"방법 (B1·B2 행)"** (M0~M3, 기본 M2) | B1/B2 행이 고른 시점·방법의 결과로 바뀜 (B3 행은 항상 다시 실행한 M2) | 같은 조건끼리 비교 |
| **"Gap · 비용 기준 집합"** · **"예측 기준"** | Gap 값과 그림이 Forget/Retain/Test, 결합/CNN 만 기준으로 바뀜 | Step 3 화면과 같은 의미 |
| **학습 시간 대비 성능**의 **"x 축"** (CNN 학습 시간 / Unlearning 시간 / Gradient Update 수) · **"y 축"** (Public Test Accuracy / Prediction Gap / MIA AUC) | 산점도, 점 색 = 모델 구분 | 개선한 모델이 **시간을 더 쓴 만큼** 성능이 올랐는지 (학습 시간 대비 성능 변화) |

### `/improve` ④ Fine-tuning 설정별 비교 (B3)

| 누르는 것 | 나오는 것 | 무엇을 설명하나 |
|---|---|---|
| 실험 ID · 학습 시점을 고르고 Step 수, 학습률, **계층 범위**(전체 / 마지막 특징 층 + 분류기 / 분류기만), **Retain 선택**(무작위 / 클래스 균형 / Episode 클래스 절반), **조기 종료**(확인 간격, 참는 횟수)를 바꾼 뒤 **"M2 다시 실행"** | 진행 막대, 끝나면 "`unl_...` 완료 · 아래 표에 추가되었습니다." ③ 비교도 자동으로 다시 불러옴 | 같은 Original 모델에 Fine-tuning 설정만 바꿔 M2를 다시 실행 = **B3** |
| (자동으로 보임) 설정별 표 | M0(Unlearning 전), 실험 기본 M2, 다시 실행한 M2들. Forget/Test Acc, Gap (F), MIA AUC, Step(계획), 시간, 조기 종료 결과("Step N 로 되돌림" 또는 "끝까지") | Fine-tuning 설정마다 지우기 성능과 비용이 어떻게 달라지는지. 조기 종료면 Validation이 가장 좋았던 Step으로 되돌린 것 |
| (자동으로 보임) **설정별 Forget Gap · Public Test Accuracy** 막대 | 설정마다 빨강 Forget Gap(왼쪽 축, 낮을수록 좋음)과 회색 Test Accuracy(오른쪽 축, 높을수록 좋음) | Gap은 줄이면서 Test 정확도는 지키는 설정이 좋은 설정 |

③에서 실험을 먼저 불러와야 표가 채워집니다 ("위 3번에서 이 실험을 불러오면…" 안내가 나옴).

### `/improve` ⑤ 공개 Baseline(B0) 결과 등록

| 누르는 것 | 나오는 것 | 무엇을 설명하나 |
|---|---|---|
| 이름, 데이터셋, 시나리오, 학습 시점, 공개 코드 URL, commit hash, 지표(Forget/Retain/Test Acc, Gap (F), MIA AUC, Unlearning 초, 학습 초)를 넣고 **"B0 등록"** | "`b0_...` 를 B0 로 등록했습니다." ③ 비교에 회색 B0 행이 추가됨 | 팀원의 Starting Kit 결과를 학생 모델과 **따로 저장**하고, 같은 표·그림에서 비교 |

### `/experiments` ⑤ 여러 실험 함께 비교 (Baseline · 개선 모델)

Step 3 화면 맨 아래 구역입니다. `/improve` ③과 같은 API를 쓰지만, 고른 시점의 **M0~M3 모든 방법**을 한 번에 펼쳐 봅니다.

| 누르는 것 | 나오는 것 | 무엇을 설명하나 |
|---|---|---|
| **"지금 실험 추가"** | ①에서 불러온 실험 ID가 입력 칸에 덧붙음 | 실험을 하나씩 보면서 비교 목록 만들기 |
| 실험 ID를 쉼표로 넣고 **"비교 불러오기"** | "실험 N개 · B0 N개" 문구, 막대 그래프, 표 | 여러 실험(예: B1 실험 vs B2 실험, CIFAR-10 vs SVHN)을 한 화면에서 비교 |
| **"학습 시점"** (Early / Late) | 그 시점의 행만 보임 | 같은 시점끼리 비교 |
| **"지표"** (Prediction Gap (Forget) ↓ / Forget Accuracy / Public Test Accuracy ↑ / MIA AUC / 실행 시간 ↓) | 행마다 막대 하나, 막대 색 = 모델 구분(B0 회색 · B1 주황 · B2 파랑 · B3 초록), 아래 글자 = 방법과 구분 | 고른 지표 하나로 모든 모델·방법을 줄 세워 비교 (↓는 낮을수록, ↑는 높을수록 좋음) |
| (자동으로 보임) 표 | 모델 구분, 실험(mock 표시), 데이터셋·시나리오, 방법, Forget/Retain/Test Acc, Gap (F), MIA AUC, 시간 | 그래프 값의 원자료 |

### Step 4 코드 읽는 법 (`improve.html`의 `<script>`)

| 화면 | 함수 | 부르는 API |
|---|---|---|
| ① | `fillForm()`, `readForm()`, `showPreview()`, `startTraining()` | `POST /api/models/train`, `GET /api/jobs/<id>` |
| ② | `loadModels()`, `drawModelTable()`, `drawCurve()` | `GET /api/models/?split_id=...`, `GET /api/models/<id>` |
| ③ | `loadCompare()`, `compareRows()`, `drawCompareBars()`, `drawCompareTable()`, `drawScatter()` | `GET /api/improvements/compare?experiment_ids=...` |
| ④ | `readFt()`, `runFineTuning()`, `drawFineTuning()` | `POST /api/unlearning {"method": "M2", "config": {...}}` |
| ⑤ | `registerB0()` | `POST /api/baselines/` |
| `/experiments` ⑤ | `loadMulti()`, `multiRows()`, `drawMulti()` (`experiments.html`) | `GET /api/improvements/compare?experiment_ids=...` |
