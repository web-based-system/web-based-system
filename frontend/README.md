# 프론트엔드 (Flask render_template 화면)

화면은 `backend/app.py`가 `render_template(...)`으로 보여 줍니다. 따로 켤 서버나 설치, 빌드가 없습니다.
각 화면은 `templates/` 안의 HTML 파일 하나에 HTML, CSS, 자바스크립트가 모두 들어 있고, 자바스크립트가 같은 서버의 `/api`를 부릅니다.
그래프 라이브러리도 쓰지 않아서(막대는 CSS로 그림) 인터넷 없이 동작합니다.

| 주소 | 파일 | 화면 |
|---|---|---|
| `/` | `templates/index.html` | 1 · 데이터 및 삭제 요청 (데이터셋 → 분할 → 삭제 요청) |
| `/improve` | `templates/improve.html` | 2 · 모델 · 설정 (Base 모델 B1, CNN 개선 B2, Fine-tuning 설정 B3 저장) |
| `/experiments` | `templates/experiments.html` | 3 · 실험 · 결과 비교 (실험 실행, 학습 이력, Unlearning 결과, 여러 실험 B0~B3 비교, B0 등록) |

**순서는 `/` → `/improve` → `/experiments`** 입니다. 각 화면 위쪽에 다른 화면으로 가는 링크가 있습니다.

**ID 입력 칸의 최근 후보**: 분할 ID · 삭제 요청 ID · 실험 ID 칸을 누르면 아래에 후보가 최대 8개 나오고, 누르면(또는 ↑↓ + Enter) 그 값이 들어갑니다.
순서는 이 브라우저에서 최근에 쓴 ID(“최근 사용”) → 서버에서 최근에 만든 ID(`GET /api/recent/{kind}`)입니다. 쉼표로 여러 개 넣는 칸(⑦ 여러 실험 비교)은 고른 값을 뒤에 덧붙입니다.
같은 코드가 세 화면의 `<script>` 맨 앞(“ID 입력 칸의 최근 후보”)에 들어 있고, 칸마다 `attachRecent("split-id", "split")`처럼 붙입니다.

## 화면을 하나 더 만들 때

1. `templates/새화면.html`을 만들고 (`index.html`을 복사해서 시작하면 편함)
2. `backend/app.py`의 화면 부분에 함수 하나를 추가합니다.

```python
@app.route("/새주소")
def new_page():
    return render_template("새화면.html")
```

---

## 2 · 모델 · 설정 화면 (`/improve`)

명세서 Step 4(모델 개선)와 14장 V5에 해당합니다. 실험에 쓸 **Base 모델**(B1 기본 CNN / B2 학습 설정을 바꾼 CNN)을 학습하고,
**Fine-tuning(M2) 설정**(B3 방식)을 이름을 붙여 저장합니다. 여기서 만든 모델과 설정을 `/experiments`에서 골라 실험합니다.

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
3. ③에서 Fine-tuning 설정을 하나 이상 저장합니다.
4. `/experiments` ②에서 **"모델 · 설정 불러오기"** → Base 모델(B1/B2)과 Fine-tuning 설정을 골라 **"실험 실행"**. 끝나면 ⑦ 여러 실험 비교에 자동으로 들어갑니다.

### `/improve` ① Base 모델 · CNN 학습 설정 (B1 / B2)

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

### `/improve` ③ Fine-tuning 설정 저장 (B3 방식)

| 누르는 것 | 나오는 것 | 무엇을 설명하나 |
|---|---|---|
| 이름, Step 수, 학습률, **계층 범위**(전체 / 마지막 특징 층 + 분류기 / 분류기만), **Retain 선택**(무작위 / 클래스 균형 / Episode 클래스 절반), **조기 종료**(확인 간격, 참는 횟수)를 넣고 **"설정 저장"** | "`ft_...` 로 저장했습니다. (기본과 다름 → B3)" 와 아래 설정 표에 한 줄 추가 | M2를 어떻게 할지 미리 정해 두는 곳. 학습은 하지 않고 설정만 저장합니다 (`POST /api/ft-presets/`) |
| (자동으로 보임) 설정 표 | 구분(B3 / 기본), 이름, 설정 ID, 설정 요약, 저장 시각 | 명세서 7장 기본값(50 Step, lr 0.0001, 전체 층, 무작위 Retain)과 다르면 B3, 같으면 "기본" |

### `/improve` 코드 읽는 법 (`improve.html`의 `<script>`)

| 화면 | 함수 | 부르는 API |
|---|---|---|
| ① | `fillForm()`, `readForm()`, `showPreview()`, `startTraining()` | `POST /api/models/train`, `GET /api/jobs/<id>` |
| ② | `loadModels()`, `drawModelTable()`, `drawCurve()` | `GET /api/models/?split_id=...`, `GET /api/models/<id>` |
| ③ | `readFt()`, `savePreset()`, `loadPresets()` | `POST /api/ft-presets/`, `GET /api/ft-presets/` |

---

## 3 · 실험 · 결과 비교 화면 (`/experiments`)

명세서 11장 Step 3 **"학습 타임라인 및 결과 비교 화면"**, 14장 V2(학습 이력), V3(Unlearning 결과 비교 · 여러 실험 비교)와 Step 4의 B0~B3 비교에 해당합니다.
화면은 위에서 아래로 1~7 구역입니다. 3~5 구역 그림을 읽는 자세한 방법과 용어(Early/Late, Prediction Gap, MIA AUC 등)는 [experiment.md](experiment.md)에 정리돼 있습니다.

### `/experiments` ① 공개 Baseline(B0) 결과 등록

| 누르는 것 | 나오는 것 | 무엇을 설명하나 |
|---|---|---|
| 이름, 데이터셋, 시나리오, 학습 시점, 공개 코드 URL, commit hash, 지표(Forget/Retain/Test Acc, Gap (F), MIA AUC, Unlearning 초, 학습 초)를 넣고 **"B0 등록"** | "`b0_...` 를 B0 로 등록했습니다." ⑦ 비교에 회색 B0 행이 추가됨 | 팀원의 Starting Kit 결과를 학생 모델과 **따로 저장**하고, 같은 표·그림에서 비교 |

### ② 실험 실행 / 불러오기

| 누르는 것 | 나오는 것 | 무엇을 설명하나 |
|---|---|---|
| **"모델 · 설정 불러오기"** (화면을 열 때도 자동) | **Base 모델** 목록: 학습한 모든 모델(B1/B2, Val Acc). 지금 분할 · 삭제 요청의 모델이 맨 위, 다른 것은 아래에 분할 / 삭제 요청과 함께. 학습 중 · 실패 · Train 전체로 학습(Memory Bank 없음)한 모델은 이유와 함께 회색. **Fine-tuning 설정** 목록(`/improve` ③에서 저장한 것) | 원하는 모델을 골라 실험. 다른 분할 · 삭제 요청의 모델을 고르면 위 두 칸이 그 모델의 값으로 바뀜 (실험은 Base 모델을 학습한 삭제 요청으로만 돌릴 수 있음) |
| Base 모델, Fine-tuning 설정, 시드, 실행 모드를 고르고 **"실험 실행"** | 진행 막대와 작업 상태(`queued` → `running` → `succeeded`), 끝나면 요약 카드와 아래 3~5 구역. Fine-tuning 설정을 골랐으면 이어서 Early · Late M2를 그 설정으로 다시 실행 | 같은 Base Checkpoint에서 Early · Late · R_early · R_late 4개를 학습하고, Early/Late 각각에 M1 · M2 · M3를 적용한 **한 번의 실험** + (고른 경우) B3. 끝난 실험은 ⑦에 자동으로 더해짐 |
| 실험 ID를 넣고 **"ID로 불러오기"** | 저장된 실험의 요약 카드와 3~5 구역 | 이미 끝난 실험을 다시 보기. 입력 칸에서 최근 실험 ID를 고를 수 있고, `/experiments?id=exp_...`로 열어도 바로 불러옵니다 |

Base 모델을 "새로 학습 (B1 기본)"으로 두면 실험 앞에 기본 CNN을 먼저 학습합니다. 실행 모드 `mock`은 빠른 확인용, `research`는 정식 결과용입니다.

### ③ 학습 이력 (Early / Late) — V2

| 누르는 것 | 나오는 것 | 무엇을 설명하나 |
|---|---|---|
| **"비교할 학습"** 체크박스 (Early, Late, R_early, R_late) | 아래 타임라인 · 선 그래프 · 표에 고른 학습만 나옴 | 보고 싶은 학습만 골라서 비교 |
| (자동으로 보임) **학습 타임라인 · 구간별 배치 구성** | 학습마다 한 줄, 200 Step을 빨강 E / 파랑 B_core / 노랑 B_fill 색으로 칠한 띠, ▼ = 체크포인트 | Early는 처음 40 Step, Late는 마지막 40 Step에 Episode를 학습했고, Reference는 Episode를 한 번도 안 봤다는 **실험 조건** |
| **"지표"** 선택 (학습 Loss, Forget/Retain/Public Test Accuracy, Prediction Gap 3가지) | **Step 별 지표** 선 그래프 (실선 = Early 주황 / Late 파랑, 점선 = Reference) | Episode를 **언제** 학습했는지에 따라 기억이 어떻게 남는지. 예: Prediction Gap (Forget)에서 최종 Gap이 Late > Early면 "최근에 배운 걸 더 강하게 기억한다"는 뜻 |
| **"예측 기준"** (결합 / CNN 만) | 그래프와 표 값이 결합 예측(CNN 0.8 + Memory 0.2) 또는 CNN만 기준으로 바뀜 | Memory Bank가 결과에 얼마나 영향을 주는지 (4 구역의 같은 선택과 함께 바뀜) |
| 슬라이더를 움직이거나, 선 그래프를 누르거나, **체크포인트 버튼**(0 / 40 / 100 / 160 / 200) | 타임라인에 검은 세로선, 아래 표에 그 Step의 값 | 그 시점의 Loss, Forget/Retain/Test 정확도, Reference와의 Gap, 체크포인트 저장 여부(파일 크기) |

### ④ Unlearning 결과 비교 — V3

| 누르는 것 | 나오는 것 | 무엇을 설명하나 |
|---|---|---|
| **학습 시점**(Early/Late) · **방법**(M0~M3) 체크박스 | 아래 모든 그림·표에 고른 결과만 나옴 | 비교할 조합 고르기 |
| (자동으로 보임) **Accuracy (Forget / Retain / Public Test)** 막대 | 결과마다 빨강 Forget · 하늘색 Retain · 회색 Test 막대 | 잘 지웠으면 Forget 정확도가 Retain·Test 수준으로 내려오고, Retain·Test는 유지돼야 함 |
| **"비용 축"** 선택 (실행 시간 / Gradient Update 수 / Checkpoint 용량) | **계산 비용 vs Prediction Gap** 산점도 (색 = 방법, ● Early / ◆ Late) | **왼쪽 아래일수록 좋음**: 적은 비용으로 Reference에 가까워진 방법. 보통 M1은 비용 0이지만 Gap이 그대로, M3는 Gap ≈ 0 대신 비용 큼, M2는 그 사이 |
| **"Gap · MIA 기준 집합"** (Forget / Retain / Public Test) | 산점도의 세로축과 표의 Gap 기준이 바뀜 | 어느 집합에서 Reference와 얼마나 다른지 |
| (자동으로 보임) **MIA ROC 곡선 (Loss 기반)** | 결과별 ROC 곡선과 AUC 범례, 회색 대각선 = AUC 0.5 | 곡선이 대각선에 붙을수록(AUC ≈ 0.5) 공격자가 Episode를 못 알아봄 = 잘 지움 |
| (자동으로 보임) **비교표** | 학습·방법별 Forget/Retain/Test Acc, Gap F/R/T, Gap 감소(F), MIA AUC, 시간, Grad Update, Rollback = Reference | 모든 지표를 한눈에. Gap 감소가 초록 +면 M0보다 Reference에 가까워진 것, M3의 "일치"는 되돌리기 구현이 맞다는 검증 |
| 막대 · 점 · 곡선 · 표의 줄 중 하나를 **클릭** | 그 결과(예: Early · M2)가 모든 그림에서 강조되고 **클래스별 Public Test Accuracy** 막대가 나옴, 5 구역도 그 결과로 맞춰짐 | 그 방법이 특정 클래스만 망가뜨리지 않았는지 (같은 시점 M0 회색 막대와 비교). 다시 누르면 선택 해제 |
| **"비교표 CSV 저장"** | 지금 보이는 비교표가 CSV 파일로 내려받아짐 | 보고서 표·그래프 만들 때 사용 |

### ⑤ 개별 이미지 예측 변화

| 누르는 것 | 나오는 것 | 무엇을 설명하나 |
|---|---|---|
| 학습 시점 · 방법(M1/M2/M3) · 집합(Forget/Retain/Public Test) · 정렬을 고르고 **"불러오기"** | 이미지 20장씩 표: 이미지, sample_id, 정답, M0 예측, 적용 후 예측, Gap 전/후, 변화 | 이미지 한 장 단위로 지우기 전후 예측이 어떻게 바뀌었는지. 초록 = 정답 / 빨강 = 오답, 변화가 초록(−)이면 Reference에 가까워진 것(개선), 빨강(+)이면 멀어진 것(악화) |
| 정렬 **"Gap 이 많이 줄어든 순 (개선)"** / **"Gap 이 늘어난 순 (악화)"** | 가장 잘 지워진 이미지부터 / 오히려 나빠진 이미지부터 | 성공 사례와 **실패 사례** 찾기 |
| **"이전" / "다음"** | 다음 20장 | 페이지 넘기기 |

### `/experiments` ⑥ Fine-tuning 설정별 비교 (B3)

| 누르는 것 | 나오는 것 | 무엇을 설명하나 |
|---|---|---|
| 실험 ID · 학습 시점을 고르고, **"저장한 설정"**(모델 · 설정 화면 ③에서 저장한 것)을 고르거나 직접 Step 수, 학습률, **계층 범위**(전체 / 마지막 특징 층 + 분류기 / 분류기만), **Retain 선택**(무작위 / 클래스 균형 / Episode 클래스 절반), **조기 종료**(확인 간격, 참는 횟수)를 바꾼 뒤 **"M2 다시 실행"** | 진행 막대, 끝나면 "`unl_...` 완료 · 아래 표에 추가되었습니다." ⑦ 비교도 자동으로 다시 불러옴 | 같은 Original 모델에 Fine-tuning 설정만 바꿔 M2를 다시 실행 = **B3** |
| (자동으로 보임) 설정별 표 | M0(Unlearning 전), 실험 기본 M2, 다시 실행한 M2들. Forget/Test Acc, Gap (F), MIA AUC, Step(계획), 시간, 조기 종료 결과("Step N 로 되돌림" 또는 "끝까지") | Fine-tuning 설정마다 지우기 성능과 비용이 어떻게 달라지는지. 조기 종료면 Validation이 가장 좋았던 Step으로 되돌린 것 |
| (자동으로 보임) **설정별 Forget Gap · Public Test Accuracy** 막대 | 설정마다 빨강 Forget Gap(왼쪽 축, 낮을수록 좋음)과 회색 Test Accuracy(오른쪽 축, 높을수록 좋음) | Gap은 줄이면서 Test 정확도는 지키는 설정이 좋은 설정 |

⑦에서 실험을 먼저 불러와야 표가 채워집니다 ("⑦에서 이 실험을 불러오면…" 안내가 나옴).

### `/experiments` ⑦ 여러 실험 비교 (B0 ~ B3)

| 누르는 것 | 나오는 것 | 무엇을 설명하나 |
|---|---|---|
| 실험 ID를 쉼표로 여러 개 넣고 **"비교 불러오기"** | "실험 N개 · B0 N개" 문구와 아래 그림·표 (mock 실험이 섞이면 경고) | B1/B2 모델로 돌린 실험들(② 에서 실행한 실험은 자동으로 들어감)과 등록한 B0를 한 곳에 모음. `/experiments?experiment_ids=a,b`로 열어도 바로 불러옴 |
| (자동으로 보임) **Accuracy · Prediction Gap · MIA AUC** 막대 | 행마다 Forget/Retain/Test 정확도 막대 + ◆ Prediction Gap + ● MIA AUC (오른쪽 축), 아래에 B0~B3 태그 | 모델을 바꿨을 때 **정확도와 지우기 성능이 함께** 좋아졌는지 |
| (자동으로 보임) **비교표** | 구분, 실험/결과, 방법·설정, Forget/Retain/Test Acc, Gap, MIA AUC, Unlearning 시간, Grad Update, CNN 학습 시간 | **B1 행과 비교해서 좋아진 값은 초록, 나빠진 값은 빨강**. 개선·악화를 모두 보고하기 위한 표 |
| **"학습 시점"** (Early / Late) · **"방법 (B1·B2 행)"** (M0~M3, 기본 M2) | B1/B2 행이 고른 시점·방법의 결과로 바뀜 (B3 행은 항상 다시 실행한 M2) | 같은 조건끼리 비교 |
| **"Gap · 비용 기준 집합"** · **"예측 기준"** | Gap 값과 그림이 Forget/Retain/Test, 결합/CNN 만 기준으로 바뀜 | ④ 구역과 같은 의미 |
| **학습 시간 대비 성능**의 **"x 축"** (CNN 학습 시간 / Unlearning 시간 / Gradient Update 수) · **"y 축"** (Public Test Accuracy / Prediction Gap / MIA AUC) | 산점도, 점 색 = 모델 구분 | 개선한 모델이 **시간을 더 쓴 만큼** 성능이 올랐는지 (학습 시간 대비 성능 변화) |

### `/experiments` 코드 읽는 법 (`experiments.html`의 `<script>`)

2~5 구역과 1 · 6 · 7 구역은 `<script>` 두 개로 나뉘어 있습니다 (1 · 6 · 7 구역은 이름이 겹치지 않게 함수 하나로 감쌈).

| 화면 | 함수 | 부르는 API |
|---|---|---|
| ① | `registerB0()` | `POST /api/baselines/` |
| ② | `loadChoices()`, `createExperiment()`, `loadExperiment()` | `GET /api/models/?split_id=...`, `GET /api/ft-presets/`, `POST /api/experiments/`, `POST /api/unlearning {"method": "M2"}`, `GET /api/jobs/<id>` |
| ③~⑤ | `setupHistory()`, `drawCompare()`, `loadSamples()` | `GET /api/experiments/<id>/history`, `/metrics`, `/samples` |
| ⑥ | `readFt()`, `runFineTuning()`, `drawFineTuning()` | `POST /api/unlearning {"method": "M2", "config": {...}}` |
| ⑦ | `loadCompare()`, `compareRows()`, `drawCompareBars()`, `drawCompareTable()`, `drawScatter()` | `GET /api/improvements/compare?experiment_ids=...` |
