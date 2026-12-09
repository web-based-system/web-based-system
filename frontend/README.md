# 프론트엔드 (Flask render_template 화면)

화면은 `backend/app.py`가 `render_template(...)`으로 보여 줍니다. 따로 켤 서버나 설치, 빌드가 없습니다.
각 화면은 `templates/` 안의 HTML 파일 하나에 HTML, CSS, 자바스크립트가 모두 들어 있고, 자바스크립트가 같은 서버의 `/api`를 부릅니다.
그래프 라이브러리도 쓰지 않아서(막대는 CSS로 그림) 인터넷 없이 동작합니다.

| 주소 | 파일 | 화면 |
|---|---|---|
| `/` | `templates/index.html` | Step 1 · 데이터 및 삭제 요청 (데이터셋 → 분할 → 삭제 요청) |
| `/experiments` | `templates/experiments.html` | 삭제 실험 · 실험 실행(M0~M3 한 번에), 학습 이력과 삭제 방법별 결과 |
| `/compare` | `templates/compare.html` | 결과 비교 · 여러 실험(B0~B3, CIFAR-10/SVHN)을 한 표와 막대 그래프로 비교 (`/compare?ids=exp_a,exp_b`) |

Step 1 화면 위쪽에 다른 화면으로 가는 링크가 있습니다.

## 등록 기록과 결과 파일 삭제

만든 분할과 삭제 요청은 DB에 등록되며, 저장소 선택 목록에서 불러올 수 있습니다. 삭제하려는 ID를 확인하고 각 화면의 삭제 버튼을 누릅니다.

| 화면 | 삭제 대상 | 동작 |
|---|---|---|
| 데이터 준비 (`/`) | 분할 또는 삭제 요청 | DB 등록을 삭제합니다. 공용 CSV와 원본 이미지는 보관합니다. |
| 삭제 실험 (`/experiments`) | 실험 | 실험의 DB 기록, 전용 결과 파일과 연결된 재실행을 함께 삭제합니다. |
| 모델 개선 (`/improve`) | 학습한 모델 | 모델 목록의 삭제 버튼이나 모델 ID 입력으로 DB 기록, 전용 결과 파일과 연결된 M1 실행을 삭제합니다. |
| 모델 개선 ④ (`/improve#sec-b3-config`) | B3 재실행 | ④에서 실험 결과를 불러오고 해당 행의 삭제 버튼으로 재실행 기록과 전용 파일을 삭제합니다. 삭제 후 ③ 비교도 자동으로 새로 불러옵니다. |

확인창에는 대상 ID와 삭제 범위가 표시됩니다. 실행 중인 작업이나 다른 항목이 참조하는 기록은 서버가 삭제를 거절하고 화면에 이유를 표시합니다. DB 기록을 지운 뒤 파일 정리가 지연되면 완료 메시지에 파일 정리 안내가 표시됩니다.

**Unlearning 방법(M4)**은 **저장소**와 **Unlearning 개선 → 만든 방법**에서 삭제할 수 있습니다. 방법 설정과 별명, 이 방법으로 별도 실행한 M4 재실행과 Ablation의 DB 기록 및 전용 결과 파일을 함께 삭제합니다. 원본 실험에 이 방법의 결과가 포함돼 있거나, 재실행을 Holdout이 사용 중이거나, 연결 작업이 대기 또는 실행 중이면 관련 ID와 삭제를 거절한 이유가 표시됩니다.

## Step 2 화면 → `/experiments` 로 합침

예전에 따로 있던 Step 2 화면(`/predictions`)은 없앴습니다.
- **M0 학습**과 **M1 Memory Deletion**은 `/experiments` ①의 **"실험 실행"** 한 번에 같이 됩니다 (Base 모델 ID 를 비우면 Base(M0 + Memory Bank)부터 학습, Early/Late 각각에 M1 · M2 · M3 적용).
- 이미지 고르기와 예측 보기는 `/experiments` 에서도 뺐습니다. 이미지별 결과는 `/cases` 화면에서 봅니다.
- 삭제 전후 차이는 실험 뒤 ③(방법별 지표)와 ④(이미지별 예측 변화)에서 봅니다.

### 화면을 하나 더 만들 때

1. `templates/새화면.html`을 만들고 (`index.html`을 복사해서 시작하면 편함)
2. `backend/app.py`의 화면 부분에 함수 하나를 추가합니다.

```python
@app.route("/새주소")
def new_page():
    return render_template("새화면.html")
```

---

## Step 3 화면 (`/experiments`)

명세서 11장 Step 3 **"학습 타임라인 및 결과 비교 화면"** 과 14장 V2(학습 이력), V3(Unlearning 결과 비교)에 해당하고.
화면은 위에서 아래로 1~4 구역이고(여러 실험 비교는 `/compare` 화면으로 따로 뺐습니다, 아래 참고), 각 그림을 읽는 자세한 방법과 용어(Early/Late, Prediction Gap, MIA AUC 등)는 [experiment.md](experiment.md)에 정리돼 있습니다.
여기서는 **"이걸 누르면 무엇이 나오고, 그게 무엇을 보여 주는지"** 순서로 설명합니다.

### ① 실험 실행 / 불러오기

| 누르는 것 | 나오는 것 | 무엇을 설명하나 |
|---|---|---|
| 분할 ID, 삭제 요청 ID, (선택) Base 모델 ID, 시드, 실행 모드를 넣고 **"실험 실행"** | 진행 막대와 작업 상태(`queued` → `running` → `succeeded`), 끝나면 요약 카드와 아래 2~4 구역 | Base 모델 ID 를 비우면 Base(M0 CNN + Memory Bank)부터 학습하고, 같은 Base Checkpoint에서 Early · Late · R_early · R_late 4개를 학습하고, Early/Late 각각에 M1 · M2 · M3를 적용한 **한 번의 실험**. 모든 결과가 같은 데이터·같은 설정에서 나왔다는 것을 보여 줍니다 |
| 실험 ID를 넣고 **"ID로 불러오기"** | 저장된 실험의 요약 카드와 2~4 구역 | 이미 끝난 실험을 다시 보기. 입력 칸에서 최근 실험 ID를 고를 수 있고, `/experiments?id=exp_...`로 열어도 바로 불러옵니다 |

실행 모드 `mock`은 빠른 확인용, `research`는 정식 결과용입니다. Base 모델 ID에 Step 4에서 학습한 B1/B2 모델을 넣으면 그 모델로 실험이 돌아갑니다.
분할 또는 삭제 요청을 고르면 **Base 모델 ID**의 저장소 목록에 선택한 조건으로 학습한 모델만 표시됩니다. 분할과 요청을 모두 고른 경우 두 조건이 모두 일치해야 합니다.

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

## Step 4 화면 (`/improve`) + `/compare` (여러 실험 한눈에 비교)

명세서 Step 4(모델 개선)와 14장 V5에 해당합니다. 새 화면 `/improve`(`templates/improve.html`)와, `/compare` 의 **"여러 실험 한눈에 비교"** 두 곳입니다.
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
4. `/improve` ③에 두 실험 ID를 넣고 B0~B3를 비교합니다. 같은 화면 ④에서 M2 설정을 바꿔 B3를 만듭니다 (③에서 고른 실험과 학습 시점이 ④에 자동으로 채워집니다). (B0 등록 구역은 화면에서 뺐습니다. 이미 등록된 B0는 ③ 비교에 계속 나옵니다.)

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
| 분할·삭제 요청 선택 또는 **"선택한 조건의 모델 불러오기"** | 모델 표: 구분(B1/B2), 모델 ID, 설정 요약, 에폭(최고, ⏹ = 조기 종료), 학습 시간, Val Acc, Test Acc(회색), 파라미터 수, 상태 | 선택한 분할과 삭제 요청으로 학습한 모델을 표시합니다. 분할만 선택하면 해당 분할의 모든 모델을 표시합니다. |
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

### `/improve` ④ 재학습(M2) 설정 바꿔 보기 (B3)

B3 설정 · 실행 · 결과표 · 그래프가 `/improve` ④에 있습니다 (`/unlearning-improve` 는 M4 만 남았습니다. 예전 `?mode=b3` 주소는 `/improve#sec-b3-config` 로 자동 이동합니다). ③에서 **Gap · MIA 보기**로 고른 실험, 학습 시점, 예측 기준이 ④에 자동으로 채워지고, ④에서 학습 시점 · 예측 기준을 바꾸면 ③도 같이 바뀝니다. 실험 ID 를 직접 고치면 ③이 바뀌어도 덮어쓰지 않으며, **③에서 고른 실험 가져오기** 로 다시 맞출 수 있습니다. B3 를 실행하거나 삭제하면 `loadCompare()` 가 자동으로 ③ 비교표 · 그래프를 새로 불러옵니다. 같은 `POST /api/unlearning`, `method: "M2"` + `ft_*` 설정이라 결과는 전과 똑같이 B3 행으로 저장되어 ③ 비교, `/compare`, 저장소, 내보내기에서 그대로 보입니다.

| 누르는 것 | 나오는 것 | 무엇을 설명하나 |
|---|---|---|
| 실험 ID · 학습 시점을 고르고 Step 수, 학습률, **계층 범위**(전체 / 마지막 특징 층 + 분류기 / 분류기만), **Retain 선택**(무작위 / 클래스 균형 / Episode 클래스 절반), **조기 종료**(확인 간격, 참는 횟수)를 바꾼 뒤 **"이 설정으로 재학습"** | 진행 막대, 끝나면 "재학습을 마쳤습니다 (`unl_...`). 아래 표에 B3 행으로 추가했습니다." | 같은 Original 모델에 Fine-tuning 설정만 바꿔 M2를 다시 실행 = **B3** |
| **"이 실험의 결과 불러오기"** | 설정별 표 | 이미 한 B3 결과를 다시 보기 |
| (자동으로 보임) 설정별 표 | M0(Unlearning 전), 실험 기본 M2, 다시 실행한 M2들. Forget/Test Acc, Gap (F), MIA AUC, Step(계획), 시간, 조기 종료 결과 | Fine-tuning 설정마다 지우기 성능과 비용이 어떻게 달라지는지 |
| (자동으로 보임) **설정별 Forget Gap · Public Test Accuracy** 막대 | 설정마다 빨강 Forget Gap(낮을수록 좋음)과 회색 Test Accuracy(높을수록 좋음) | Gap은 줄이면서 Test 정확도는 지키는 설정이 좋은 설정 |
| **"예측 기준"** | 결합 / CNN 만 | 표와 그림의 기준 바꾸기 |

### `/compare` 여러 실험 함께 비교 (Baseline · 개선 모델)

`/compare` 화면입니다 (예전에는 Step 3 화면 맨 아래 구역이었습니다). `/improve` ③과 같은 API를 쓰지만, 고른 시점의 **M0~M3 모든 방법**을 한 번에 펼쳐 봅니다.

| 누르는 것 | 나오는 것 | 무엇을 설명하나 |
|---|---|---|
| **"최근에 연 실험 추가"** | `/experiments` 에서 가장 최근에 연 실험 ID가 입력 칸에 덧붙음 | 실험을 하나씩 보면서 비교 목록 만들기 |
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
| ④ | `syncB3FromCompare()`, `readB3()`, `loadB3()`, `runB3()`, `deleteB3Run()`, `drawB3()`, `refreshCompareAfterB3()` | `POST /api/unlearning {"method": "M2", "config": {...}}` |
| `/compare` | `loadMulti()`, `multiRows()`, `drawMulti()` (`compare.html`) | `GET /api/improvements/compare?experiment_ids=...` |
